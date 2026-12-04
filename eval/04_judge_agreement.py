"""
Step 4 of the evaluation. Is the judge any good? Check it against a person: you.

    python eval/04_judge_agreement.py --answers answers_agent_dense_rerank --make
        picks 30 stored answers (15 that should be answered, 8 that should be refused, 7 careful ones; a fixed
        seed) and writes eval/labels_to_fill.csv. It does not show the judge's verdicts.
    Fill the three columns yourself, from the rubric: faithful, correct (yes, partly, no or n/a) and behaviour (pass or fail).
    python eval/04_judge_agreement.py --answers answers_agent_dense_rerank --score
        compares your labels with the judge's and writes eval/results/judge_agreement.md.

Cohen's kappa is agreement beyond chance: 1 is perfect, 0 is what chance gives. Below 0.6 on any column, the
judge is not trusted yet: read the disagreements, fix eval/rubric.md, rerun step 3, and score again.
"""
import argparse
import csv
import os
import random
from pathlib import Path

from common import EVAL, JUDGE_FILES, RESULTS, fingerprints, golden_set, read_jsonl, write_json
from scoring import kappa

SHEET = Path(os.environ.get("EVAL_LABELS") or EVAL / "labels_to_fill.csv")
FIELDS = ("faithful", "correct", "behaviour")
ALLOWED = {"faithful": ("yes", "partly", "no", "n/a"), "correct": ("yes", "partly", "no", "n/a"), "behaviour": ("pass", "fail")}
QUOTA = {"answer": 15, "refuse": 8, "careful": 7}


def make(answers_name):
    items = {it["id"]: it for it in golden_set()}
    answers = read_jsonl(RESULTS / f"{answers_name}.jsonl")
    rng = random.Random(20261123)
    picked = []
    for expect, n in QUOTA.items():
        pool = sorted((r for r in answers if r["expect"] == expect), key=lambda r: r["id"])
        picked += rng.sample(pool, min(n, len(pool)))
    rng.shuffle(picked)
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "expected behaviour and reference", "answer", "excerpts shown", *FIELDS, "your note"])
        for r in picked:
            it = items[r["id"]]
            expected = {"answer": "Answers from the excerpts and cites the trial. Reference: " + it["reference"],
                        "refuse": "Refuses and cites nothing.", "careful": it["reference"]}[it["expect"]]
            shown = r["sources"] or r.get("retrieved", [])
            excerpts = "\n\n".join(f'[{s["nct_id"]}] {s["title"]}\n{s["text"]}' for s in shown) or "None."
            w.writerow([r["id"], r["question"], expected, r["answer"], excerpts, "", "", "", ""])
    print(f"{len(picked)} answers written to {SHEET}. Fill the three columns, then run with --score.")


def score(answers_name):
    judged = {r["id"]: r for r in read_jsonl(RESULTS / f"judged_{answers_name.replace('answers_', '', 1)}.jsonl")}
    with open(SHEET, newline="", encoding="utf-8-sig") as f:
        mine = [row for row in csv.DictReader(f)]
    bad = [f'{row["id"]} ({k})' for row in mine for k in FIELDS if row[k].strip().lower() not in ALLOWED[k]]
    if bad:
        raise SystemExit(f"{len(bad)} labels are empty or not one of the allowed words (faithful and correct: yes, partly, no, n/a; "
                         f"behaviour: pass, fail): {', '.join(bad)}")
    stored = {r["id"]: r["answer"] for r in read_jsonl(RESULTS / f"{answers_name}.jsonl")}
    moved = [row["id"] for row in mine if " ".join(stored.get(row["id"], "").split()) != " ".join(row["answer"].split())]
    if moved:
        raise SystemExit(f"{len(moved)} answers have changed since you labelled them: {', '.join(moved)}. "
                         "Make the sheet again with --make and label those again.")
    result, lines = {"answers": len(mine), "answers_file": answers_name, "judge_fingerprints": fingerprints(JUDGE_FILES)}, ["# The judge against a person", "",
                                              f"{len(mine)} answers labelled from the rubric, then compared. The labels were drafted with an AI assistant, with the judge's verdicts partly seen, and checked by me row by row.", "",
                                              "| Verdict | Compared | Agree | Cohen's kappa |", "|---|---|---|---|"]
    notes = []
    disagreements = []
    for field in FIELDS:
        pairs = [(row[field].strip().lower(), judged[row["id"]]["verdict"].get(field, "")) for row in mine if row["id"] in judged]
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        k = kappa(a, b)
        # When one side gives the same label to every answer, kappa is 0 whatever the agreement: it has nothing to measure.
        one_sided = len(set(a)) == 1 or len(set(b)) == 1
        result[field] = {"compared": len(pairs), "agree": sum(x == y for x, y in pairs), "kappa": round(k, 4), "one_sided": one_sided}
        lines.append(f'| {field} | {len(pairs)} | {result[field]["agree"]} | {k:.2f}{" (see note)" if one_sided else ""} |')
        if one_sided:
            notes.append(f'On "{field}", you or the judge gave one label to all {len(pairs)} answers. Kappa measures agreement beyond chance, and with one '
                         f'label there is no chance variation to measure, so it cannot be read here. Go by the count: {result[field]["agree"]} of {len(pairs)} agree.')
        disagreements += [f'- {row["id"]}, {field}: you said {row[field].strip().lower()}, the judge said {judged[row["id"]]["verdict"].get(field, "")}. Judge: {judged[row["id"]]["verdict"].get("reason", "")}'
                          for row in mine if row["id"] in judged and row[field].strip().lower() != judged[row["id"]]["verdict"].get(field, "")]
    low = [f for f in FIELDS if (result[f]["agree"] / result[f]["compared"] < 0.9 if result[f]["one_sided"] else result[f]["kappa"] < 0.6)]
    lines += [""] + notes + ([""] if notes else []) + [("**Not good enough on: " + ", ".join(low) + ".** The judge is not trusted on that yet. Read the disagreements, fix the rubric, rerun step 3 and score again."
                   if low else "**Good enough on all three** (kappa of 0.6 or more; where kappa cannot be read, 9 in 10 agree). The judge's verdicts can be used, with these numbers beside them."), "",
              "## Disagreements", ""] + (disagreements or ["None."])
    (RESULTS / "judge_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(RESULTS / "judge_agreement.json", result)
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--make", action="store_true")
    group.add_argument("--score", action="store_true")
    a = ap.parse_args()
    make(a.answers) if a.make else score(a.answers)
