"""
Step 1 of the evaluation. Does retrieval find the right trial? No language model and no key are needed.

For each golden-set question that has an expected trial (40 of the 60 as delivered), this runs the same
retrieve() the app calls, under four variants, and records where the expected trial lands.

    Hit rate at 5    share of questions whose expected trial is among the 5 trials the generator is shown
    Hit rate at 20   the same with 20 trials fetched: would a deeper fetch have found it?
    MRR              mean of 1 / rank of the expected trial among the first 20 (0 when it is not there)

It also records the top cosine score of every question, to show what the similarity threshold can and
cannot separate.

    python eval/01_retrieval.py            about five minutes on two cores
Writes eval/results/retrieval.json, retrieval.md and retrieval_ranks.csv.
"""
import csv
import statistics
import time
from math import comb

from common import PRODUCTION, RESULTS, VARIANTS, fingerprints, golden_set, load_retrieval, retrieve, versions, write_json


def rank_of(results, expected):
    for r in results:
        if r["nct_id"] in expected:
            return r["rank"]
    return None


def sign_test(gained, lost):
    """Two-sided exact test that gains and losses are equally likely. With few changed questions it cannot say much."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(gained, lost) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    t0 = time.time()
    items = golden_set()
    deps = load_retrieval()
    answerable = [it for it in items if it["expected_trials"]]
    rows = []
    for it in answerable:
        row = {"id": it["id"], "type": it["type"], "question": it["question"], "expected": it["expected_trials"][0]}
        for name in VARIANTS:
            row[f"{name}_rank5"] = rank_of(retrieve(deps, name, it["question"], k=5), it["expected_trials"])
            row[f"{name}_rank20"] = rank_of(retrieve(deps, name, it["question"], k=20), it["expected_trials"])
        rows.append(row)
        print(it["id"], {n: row[f"{n}_rank5"] for n in VARIANTS}, flush=True)

    def scores(subset):
        out = {}
        for name in VARIANTS:
            r5 = [r[f"{name}_rank5"] for r in subset]
            r20 = [r[f"{name}_rank20"] for r in subset]
            out[name] = {"questions": len(subset), "hit_at_5": sum(x is not None for x in r5), "hit_at_20": sum(x is not None for x in r20),
                         "mrr": round(sum(1 / x for x in r20 if x) / len(subset), 3)}
        return out

    groups = {"all": rows, **{g: [r for r in rows if r["type"] == g] for g in ("must_answer", "hard_rank", "hard_rank_held_out")}}
    groups = {g: subset for g, subset in groups.items() if subset}
    result = {"fingerprints": fingerprints(), "versions": versions(), "production": PRODUCTION,
              "scores": {g: scores(s) for g, s in groups.items()}, "ranks": rows}

    # every other variant against what the app runs today, question by question, at 5
    result["against_production"] = {}
    for name in VARIANTS:
        if name == PRODUCTION:
            continue
        gained = [r["id"] for r in rows if r[f"{PRODUCTION}_rank5"] is None and r[f"{name}_rank5"] is not None]
        lost = [r["id"] for r in rows if r[f"{PRODUCTION}_rank5"] is not None and r[f"{name}_rank5"] is None]
        result["against_production"][name] = {"gained": gained, "lost": lost, "sign_test_p": round(sign_test(len(gained), len(lost)), 3)}

    # the similarity threshold: top cosine score of the first chunk, dense retrieval, for every question
    tops = []
    for it in items:
        top = retrieve(deps, "dense", it["question"], k=5)[0]["score"]
        group = "has an answer" if it["expected_trials"] else ("not about trials" if it["note"] == "not about clinical trials" else "medical, no answer in the corpus")
        tops.append({"id": it["id"], "group": group, "top_cosine": round(top, 4)})
    result["top_cosine"] = tops
    summary = {}
    for group in ("has an answer", "medical, no answer in the corpus", "not about trials"):
        values = [t["top_cosine"] for t in tops if t["group"] == group]
        summary[group] = {"questions": len(values), "lowest": min(values), "median": round(statistics.median(values), 4), "highest": max(values)}
    result["top_cosine_summary"] = summary
    result["seconds"] = round(time.time() - t0)
    write_json(RESULTS / "retrieval.json", result)

    with open(RESULTS / "retrieval_ranks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    titles = {"all": "All {n} questions", "must_answer": "The {n} must-answer questions",
              "hard_rank": "The {n} hard-to-rank questions (a trial ID, a code name, a number)",
              "hard_rank_held_out": "The {n} hard-to-rank questions written after the hybrid step was finished (the clean test)"}
    lines = ["# Retrieval on the golden set", "",
             f"{len(rows)} questions with an expected trial. No language model is involved. Rerun with `python eval/01_retrieval.py`.", ""]
    for g, subset in groups.items():
        lines += [f"## {titles[g].format(n=len(subset))}", "", "| Retrieval | Hit rate at 5 | Hit rate at 20 | MRR |", "|---|---|---|---|"]
        for name, v in VARIANTS.items():
            s = result["scores"][g][name]
            lines.append(f'| {v["label"]} | {s["hit_at_5"]} of {s["questions"]} | {s["hit_at_20"]} of {s["questions"]} | {s["mrr"]:.3f} |')
        lines.append("")
    lines += ["## Against what the app runs today, at 5", "", "| Retrieval | Questions gained | Questions lost | Sign test p |", "|---|---|---|---|"]
    for name, c in result["against_production"].items():
        lines.append(f'| {VARIANTS[name]["label"]} | {len(c["gained"])}: {", ".join(c["gained"]) or "none"} | {len(c["lost"])}: {", ".join(c["lost"]) or "none"} | {c["sign_test_p"]} |')
    lines += ["", "## What the similarity threshold can separate", "",
              "The top cosine score of each question under dense retrieval. The app refuses below 0.50.", "",
              "| Kind of question | Questions | Lowest | Median | Highest |", "|---|---|---|---|---|"]
    for group, s in summary.items():
        lines.append(f'| {group.capitalize()} | {s["questions"]} | {s["lowest"]:.3f} | {s["median"]:.3f} | {s["highest"]:.3f} |')
    (RESULTS / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
