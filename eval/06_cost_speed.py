"""
Step 6 of the evaluation. What one answer costs and how long it takes, from runs already stored.

    python eval/06_cost_speed.py                 tokens, cost and time per answer, from the stored runs. No key, no model
    python eval/06_cost_speed.py --retrieval     also time the retrieval alone, on this machine (loads the two retrieval models)

Every stored answer records its model calls, tokens in, tokens out and seconds (step 2). This step reads
the five runs of the retrieval the app ships (eval/results and eval/results/repeats/run2 to run5), so a
figure is a spread over 350 answers, not one draw. Cost is tokens times the list price in
eval/prices.json, a dated number to update when the price changes: the Credits page is the record.

The seconds of a stored answer are the whole answer: retrieval, every model call over the network, and the
agent's own steps. --retrieval times the retrieval alone for the 70 questions, so the rest can be read as
the model's share.

Writes eval/results/cost_speed.json and eval/results/cost_speed.md.
"""
import argparse
import json
import statistics
import time
from datetime import datetime, timezone

from common import EVAL, PRODUCTION, RESULTS, golden_set, read_jsonl, write_json

PRICES = EVAL / "prices.json"


def percentile(values, q):
    """The q-th percentile (0 to 100) by linear interpolation, numpy's default rule."""
    ordered = sorted(values)
    if not ordered:
        return None
    k = (len(ordered) - 1) * q / 100
    low = int(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def spread(values, digits=1):
    if not values:
        return None
    return {"median": round(statistics.median(values), digits), "p95": round(percentile(values, 95), digits),
            "max": round(max(values), digits), "mean": round(statistics.fmean(values), digits)}


def cost(row, price):
    return row["tokens_in"] / 1e6 * price["input_per_million"] + row["tokens_out"] / 1e6 * price["output_per_million"]


def runs(variant):
    """The stored answer files of one retrieval: the main run first, then the repeats."""
    files = [RESULTS / f"answers_agent_{variant}.jsonl"]
    files += sorted((RESULTS / "repeats").glob(f"run*/answers_agent_{variant}.jsonl"))
    return [(f.parent.name if f.parent.name.startswith("run") else "run1", read_jsonl(f)) for f in files if f.exists()]


def summarize(rows, price):
    answered = [r for r in rows if not r.get("refused_at")]
    refused = [r for r in rows if r.get("refused_at")]

    def part(group):
        return {"answers": len(group),
                "seconds": spread([r["seconds"] for r in group]),
                "model_calls": spread([r["model_calls"] for r in group]),
                "tokens_in": spread([r["tokens_in"] for r in group], 0),
                "tokens_out": spread([r["tokens_out"] for r in group], 0),
                "cost_usd": spread([cost(r, price) for r in group], 6)}
    total = sum(cost(r, price) for r in rows)
    return {"all": part(rows), "answered": part(answered), "refused": part(refused),
            "total_cost_usd": round(total, 4),
            "cost_per_1000_answers_usd": round(total / len(rows) * 1000, 2) if rows else None}


def time_retrieval(variant):
    """Retrieval alone for each of the 70 questions, after one warm-up, in milliseconds."""
    from common import VARIANTS, load_retrieval
    from src import rag
    deps = load_retrieval()
    v = VARIANTS[variant]
    reranker = deps["reranker"] if v["reranker"] else None
    lexical = deps["lexical"] if v["lexical"] else None
    questions = [it["question"] for it in golden_set()]
    rag.retrieve(questions[0], deps["model"], deps["index"], deps["chunks"], reranker=reranker, lexical=lexical)
    times = []
    for q in questions:
        t0 = time.perf_counter()
        rag.retrieve(q, deps["model"], deps["index"], deps["chunks"], reranker=reranker, lexical=lexical)
        times.append((time.perf_counter() - t0) * 1000)
    return spread(times)


def money(x):
    return f"${x:.4f}" if x < 0.01 else f"${x:.3f}"


def report(result):
    s, p = result["summary"], result["price"]
    lines = [
        "# Cost and speed per answer",
        "",
        f"Read from {result['answers']} stored answers: {result['runs']} runs of the 70 golden-set questions, "
        f"retrieval `{result['variant']}`, model `{result['model']}` on Bedrock. Price: ${p['input_per_million']:.2f} per million "
        f"tokens in and ${p['output_per_million']:.2f} out (read on {p['read_on']} from {p['source']}).",
        "",
        "| | Answers | Model calls (median) | Tokens in (median) | Tokens out (median) | Seconds, median | Seconds, 95th percentile | Seconds, slowest | Cost, median |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("all", "Every answer"), ("answered", "Answered"), ("refused", "Refused")):
        g = s[key]
        if not g["answers"]:
            continue
        lines.append(f"| {label} | {g['answers']} | {g['model_calls']['median']:g} | {g['tokens_in']['median']:,.0f} | "
                     f"{g['tokens_out']['median']:,.0f} | {g['seconds']['median']} | {g['seconds']['p95']} | "
                     f"{g['seconds']['max']} | {money(g['cost_usd']['median'])} |")
    lines += ["", f"At that price, 1,000 answers cost about ${s['cost_per_1000_answers_usd']:.2f}. "
                  f"The {result['answers']} stored answers cost about ${s['total_cost_usd']:.2f} in the model calls that "
                  "wrote them (the judge is not counted here)."]
    if result.get("retrieval_ms"):
        r = result["retrieval_ms"]
        lines += ["", f"Retrieval alone, timed on {result['retrieval_machine']}: median {r['median']} ms, "
                      f"95th percentile {r['p95']} ms, slowest {r['max']} ms, for the 70 questions. "
                      "The rest of an answer's time is the model calls over the network and the agent's own steps."]
    lines += ["", "Seconds are measured from this machine to Bedrock in us-east-1, one question at a time. "
                  "The live app runs the same open model on Groq, so its times differ."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=PRODUCTION)
    ap.add_argument("--retrieval", action="store_true")
    a = ap.parse_args()

    price = json.loads(PRICES.read_text(encoding="utf-8"))
    found = runs(a.variant)
    if not found:
        raise SystemExit(f"No stored answers for {a.variant}. Run step 2 first.")
    rows = [r for _, rs in found for r in rs]
    manifest = json.loads((RESULTS / f"answers_agent_{a.variant}.manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model") != price["model"]:
        raise SystemExit(f"The stored answers are from {manifest.get('model')}, the price is for {price['model']}. Update eval/prices.json.")
    result = {"made": datetime.now(timezone.utc).isoformat(timespec="seconds"), "variant": a.variant,
              "model": manifest.get("model"), "runs": len(found), "answers": len(rows), "price": price,
              "per_run_cost_usd": {name: round(sum(cost(r, price) for r in rs), 4) for name, rs in found},
              "summary": summarize(rows, price)}
    if a.retrieval:
        import platform
        print("timing retrieval alone for the 70 questions (loads the models first) ...", flush=True)
        result["retrieval_ms"] = time_retrieval(a.variant)
        result["retrieval_machine"] = f"{platform.system()} {platform.release()}, {platform.processor() or platform.machine()}"
    write_json(RESULTS / "cost_speed.json", result)
    text = report(result)
    (RESULTS / "cost_speed.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
