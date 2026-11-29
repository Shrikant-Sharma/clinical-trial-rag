"""
Three small requests to the language-model host, before any stored run. Needs the key in this window. Stores nothing.

    python eval/check_host.py

  1. A plain reply: does the route work at all?
  2. A reply that must be one JSON object: does the host put anything in front of it, and can it still be read?
  3. A request with the two tools: does the model answer with a native tool call?

The first two must work, or it ends with an error. The third is reported, and decides where the 20 tool tasks run.
It prints the host and the model. It never prints the key.
"""
import os
import sys

from common import ROOT  # noqa: F401  (puts the project folder on the path)
from scoring import first_json_object
from src import rag
from src.llm import evaluation_client
from src.tools_agent import GET_TRIAL, SEARCH_TRIALS


def main():
    host = os.getenv("LLM_BASE_URL") or "https://api.groq.com (the default: no LLM_BASE_URL is set in this window)"
    print(f"host:  {host}\nmodel: {rag.LLM_MODEL}\nextra: {rag.LLM_EXTRA_BODY}")
    if not (os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")):
        sys.exit("No key in this window: set LLM_API_KEY first.")
    client = evaluation_client()

    def ask(messages, **more):
        return client.chat.completions.create(model=rag.LLM_MODEL, messages=messages, temperature=0.0, max_tokens=400,
                                              extra_body=rag.LLM_EXTRA_BODY, **more)

    try:
        reply = ask([{"role": "user", "content": "Reply with the one word: ready"}])
    except Exception as error:
        sys.exit(f"1. FAILED: {type(error).__name__}, status {getattr(error, 'status_code', None)}: {str(error)[:400]}")
    print(f"1. plain reply:  {reply.choices[0].message.content!r}")

    reply = ask([{"role": "user", "content": 'Reply with one JSON object and nothing else:\n{"verdict": "approve", "problem": ""}'}])
    text = reply.choices[0].message.content or ""
    obj = first_json_object(text)
    clean = text.strip().startswith("{") and text.strip().endswith("}") and text.strip().count("{") == 1
    print(f"2. JSON reply:   {text!r}")
    print(f"   read as:      {obj}   ({'clean' if clean else 'the host or the model added something around it'})")
    if not obj or obj.get("verdict") != "approve":
        sys.exit("2. FAILED: the JSON reply could not be read.")

    try:
        reply = ask([{"role": "user", "content": "Use the get_trial tool to look up NCT05486988."}], tools=[SEARCH_TRIALS, GET_TRIAL], tool_choice="auto")
        message = reply.choices[0].message
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            print(f"3. TOOL CALLS: native. {calls[0].function.name}({calls[0].function.arguments})")
        else:
            print(f"3. TOOL CALLS: NOT native. The model answered in text: {(message.content or '')[:200]!r}")
    except Exception as error:
        print(f"3. TOOL CALLS: ERROR. {type(error).__name__}, status {getattr(error, 'status_code', None)}: {str(error)[:300]}")
    print("usage:", client.usage())
    print("HOST CHECK DONE")


if __name__ == "__main__":
    main()
