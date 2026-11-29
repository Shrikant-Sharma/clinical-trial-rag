"""
Clinical Trial RAG: the LLM client the evaluation uses.

rag.py and agent.py call `client.chat.completions.create(...)`. This module
wraps the real client in an object with that same one method, so nothing in
those files changes, and adds what a long evaluation run needs:

  Rate limits.  A 429 reply means too many requests. The wrapper waits as
                long as the service says (its Retry-After header), or a
                little longer each time if it says nothing, and asks again.
                A wait of more than two minutes means a daily limit: the run
                stops with DailyLimit, and the same command continues later,
                because every finished question is already on disk.
  Counting.     Calls, tokens in, tokens out and seconds, so a run's cost
                can be worked out.
  Reasoning.    Some hosts put the model's reasoning inside the reply as
                <reasoning>...</reasoning>. It is removed before the caller
                sees the reply, so one-word answers stay one word.
  Tracing.      With a tracer (src/tracing.py), each call becomes a span.

    from src.llm import evaluation_client
    client = evaluation_client()            # Groq by default; see eval/README.md for Bedrock
"""
import random
import re
import time

from src import rag

MAX_TRIES = 8
DAILY_LIMIT_SECONDS = 120
REASONING = re.compile(r"<(reasoning|think)>.*?</\1>", re.S)


class DailyLimit(RuntimeError):
    """The service asked for a wait too long to sit through. Run the same command again later."""


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **request):
        owner = self.owner
        if owner.tracer is not None:
            with owner.tracer.llm_span(request) as span:
                response = owner._create(request)
                owner.tracer.finish_llm_span(span, response)
                return response
        return owner._create(request)


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class CountingClient:
    """Looks like the SDK client to its callers. See the module docstring for what it adds."""

    def __init__(self, inner, tracer=None, sleep=time.sleep):
        self.inner, self.tracer, self.sleep = inner, tracer, sleep
        self.chat = _Chat(self)
        self.calls = self.tokens_in = self.tokens_out = self.waits = 0
        self.seconds = 0.0

    def usage(self):
        return {"calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "waits": self.waits, "seconds": round(self.seconds, 1)}

    def _create(self, request):
        for attempt in range(1, MAX_TRIES + 1):
            t0 = time.time()
            try:
                response = self.inner.chat.completions.create(**request)
            except Exception as error:                      # the SDK raises typed errors; go by the HTTP status
                status = getattr(error, "status_code", None)
                retry_after = _retry_after(error)
                if status == 429 or (status is not None and status >= 500) or status is None and ("Connection" in type(error).__name__ or "Timeout" in type(error).__name__):
                    wait = retry_after if retry_after is not None else min(60, 2 ** attempt) + random.random()
                    if wait > DAILY_LIMIT_SECONDS:
                        raise DailyLimit(f"The service asked for a wait of {wait:.0f} seconds. That is a daily limit. "
                                         "Run the same command again later: it continues where it stopped.") from error
                    if attempt == MAX_TRIES:
                        raise
                    self.waits += 1
                    self.sleep(wait)
                    continue
                raise
            self.calls += 1
            self.seconds += time.time() - t0
            usage = getattr(response, "usage", None)
            self.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
            self.tokens_out += getattr(usage, "completion_tokens", 0) or 0
            message = response.choices[0].message
            if message.content and "<" in message.content:
                message.content = REASONING.sub("", message.content).strip()
            return response


def _retry_after(error):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def evaluation_client(tracer=None):
    """The client for evaluation runs: the SDK client with its own retries off, inside the counting wrapper."""
    return CountingClient(rag.make_groq_client(max_retries=0), tracer=tracer)
