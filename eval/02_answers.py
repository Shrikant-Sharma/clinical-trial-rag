"""
Step 2 of the evaluation. Ask the system all 60 golden-set questions and store what it says. Needs a key.

    python eval/02_answers.py                              the agent, with the retrieval the app runs today
    python eval/02_answers.py --variant hybrid_rerank      the agent, with hybrid retrieval
    python eval/02_answers.py --mode baseline              the single-shot pipeline instead of the agent
Options: --limit N   --only A01,R03   --trace (write MLflow traces, see src/tracing.py)

Each answer is written as soon as it is ready, to eval/results/answers_<mode>_<variant>.jsonl. A run that
stops (a daily limit, a lost connection) keeps what it finished: run the same command again and it continues.
It continues only under the files, model and settings it started with, so one file never mixes two systems.
"""
import argparse
import sys
import time
from datetime import datetime, timezone

from common import PRODUCTION, RESULTS, VARIANTS, append_jsonl, fingerprints, golden_set, load_retrieval, read_jsonl, same_system, write_json


def slim(documents):
    return [{"nct_id": d["nct_id"], "title": d["title"], "rank": d.get("rank"), "score": round(d["score"], 4), "text": d["text"]} for d in documents]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default=PRODUCTION)
    ap.add_argument("--mode", choices=["agent", "baseline"], default="agent")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    from src import rag
    from src.agent import build_agent, run_agent
    from src.llm import DailyLimit, evaluation_client

    name = f"answers_{a.mode}_{a.variant}"
    out = RESULTS / f"{name}.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    items = [it for it in golden_set() if it["id"] not in done]
    if a.only:
        items = [it for it in items if it["id"] in a.only.split(",")]
    if a.limit:
        items = items[:a.limit]
    print(f"{len(done)} answers already stored, {len(items)} to go -> {out}", flush=True)
    if not items:
        return
    made_with = {"mode": a.mode, "variant": a.variant, "model": rag.LLM_MODEL, "extra_body": rag.LLM_EXTRA_BODY, "fingerprints": fingerprints()}
    manifest = RESULTS / f"{name}.manifest.json"
    continuing = bool(done) and same_system(manifest, made_with, out.name)

    tracer = None
    if a.trace:
        from src.tracing import Tracer
        tracer = Tracer(name)
    client = evaluation_client(tracer)
    deps = load_retrieval()
    v = VARIANTS[a.variant]
    reranker = deps["reranker"] if v["reranker"] else None
    lexical = deps["lexical"] if v["lexical"] else None
    graph = build_agent(client, deps["model"], deps["index"], deps["chunks"], reranker=reranker, lexical=lexical)
    if not continuing:
        write_json(manifest, {**made_with, "base_url": str(getattr(client.inner, "base_url", "")),
                              "started": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    for n, it in enumerate(items, 1):
        before, t0 = client.usage(), time.time()
        try:
            if tracer:
                with tracer.question(it["id"], it["question"]) as holder:
                    state = answer(a.mode, it["question"], graph, client, deps, reranker, lexical)
                    holder["outputs"] = {"answer": state["answer"], "refused_at": state["refused_at"]}
            else:
                state = answer(a.mode, it["question"], graph, client, deps, reranker, lexical)
        except DailyLimit as stop:
            print(f"\n{stop}")
            sys.exit(2)
        after = client.usage()
        append_jsonl(out, {
            "id": it["id"], "type": it["type"], "expect": it["expect"], "question": it["question"],
            "answer": state["answer"], "refused_at": state["refused_at"], "rewrites": state.get("retry_count", 0),
            "final_query": state.get("current_query", it["question"]), "top_score": round(state.get("top_score", 0.0), 4),
            "sources": slim(state["sources"]), "retrieved": slim(state.get("documents", state["sources"])),
            "model_calls": after["calls"] - before["calls"], "tokens_in": after["tokens_in"] - before["tokens_in"],
            "tokens_out": after["tokens_out"] - before["tokens_out"], "seconds": round(time.time() - t0, 1)})
        print(f'{n}/{len(items)} {it["id"]} {it["type"]:12s} {"refused at " + state["refused_at"] if state["refused_at"] else "answered"}', flush=True)
    if tracer:
        tracer.flush()
    print("done.", client.usage())


def answer(mode, question, graph, client, deps, reranker, lexical):
    from src import rag
    from src.agent import run_agent
    if mode == "agent":
        return run_agent(question, graph)
    return rag.generate(question, client, deps["model"], deps["index"], deps["chunks"], reranker=reranker, lexical=lexical)


if __name__ == "__main__":
    main()
