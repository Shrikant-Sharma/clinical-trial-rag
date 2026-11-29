"""
Clinical Trial RAG: optional run tracing with MLflow.

A trace is one question from start to finish. A span is one step inside it:
a retrieval, a call to the language model, a tool call. The evaluation
scripts take --trace; without it MLflow is never imported.

Traces go to a local file, mlflow.db, and a folder, mlruns, both in the project folder
and both left out of the repository. To look at them, from the project folder:

    mlflow ui --backend-store-uri sqlite:///mlflow.db        then open http://127.0.0.1:5000
"""
import contextlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = "clinical-trial-rag"


class Tracer:
    def __init__(self, run):
        import mlflow
        from mlflow.entities import SpanType
        from mlflow.tracing.constant import SpanAttributeKey
        self.mlflow, self.types, self.keys, self.run = mlflow, SpanType, SpanAttributeKey, run
        uri = os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///" + (ROOT / "mlflow.db").as_posix()
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            # Keep the trace files next to the database, wherever the command is run from.
            home = Path(uri[len("sqlite:///"):]).parent if uri.startswith("sqlite:///") else ROOT
            mlflow.create_experiment(EXPERIMENT, artifact_location=(home / "mlruns").resolve().as_uri())
        mlflow.set_experiment(experiment_name=EXPERIMENT)

    @contextlib.contextmanager
    def question(self, item_id, question, kind="AGENT"):
        """The root span of one question. Set .outputs on the yielded dict to record the result."""
        with self.mlflow.start_span(name=item_id, span_type=getattr(self.types, kind)) as span:
            span.set_inputs({"question": question})
            self.mlflow.update_current_trace(tags={"run": self.run, "item": item_id}, request_preview=question[:200])
            holder = {}
            yield holder
            if "outputs" in holder:
                span.set_outputs(holder["outputs"])
                self.mlflow.update_current_trace(response_preview=str(holder["outputs"].get("answer", holder["outputs"]))[:200])

    @contextlib.contextmanager
    def step(self, name, inputs, kind="RETRIEVER"):
        """A span for one step that is not a model call: a retrieval, a tool call."""
        with self.mlflow.start_span(name=name, span_type=getattr(self.types, kind)) as span:
            span.set_inputs(inputs)
            holder = {}
            yield holder
            if "outputs" in holder:
                span.set_outputs(holder["outputs"])

    def llm_span(self, request):
        span = self.mlflow.start_span(name="model call", span_type=self.types.CHAT_MODEL)
        return _Entered(span, request, self)

    def finish_llm_span(self, span, response):
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        message = response.choices[0].message
        span.set_outputs({"content": message.content, "tool_calls": [c.function.name for c in (getattr(message, "tool_calls", None) or [])]})
        span.set_attribute(self.keys.CHAT_USAGE, {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out})

    def flush(self):
        self.mlflow.flush_trace_async_logging()


class _Entered:
    """Enters the MLflow span and records the request on it."""

    def __init__(self, manager, request, tracer):
        self.manager, self.request, self.tracer = manager, request, tracer

    def __enter__(self):
        span = self.manager.__enter__()
        span.set_inputs({"messages": self.request.get("messages"), "max_tokens": self.request.get("max_tokens")})
        span.set_attribute(self.tracer.keys.MODEL, self.request.get("model"))
        return span

    def __exit__(self, *exc):
        return self.manager.__exit__(*exc)
