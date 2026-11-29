"""
My own change, measured on the golden set: a second judge from another model, scored against the same 30 labels.

    python eval/own_change_judge.py          needs the Bedrock settings and the key in this window. Under a cent.
    python eval/own_change_judge.py --report only rebuild eval/results/own_change.md from what is stored

The judge in step 3 is the same model as the generator, gpt-oss-120b, so it may go easy on its own answers. This asks
whether a different model, gpt-oss-20b (smaller, from the same family), agrees with the 30 labels as well, and whether
the headline numbers would change under it.

It copies the stored answers of the app's retrieval (run 1) into eval/results/own_change_judge_20b/, judges them there
with the unchanged eval/03_judge.py and JUDGE_MODEL set to the second model, scores that judge against the same labels
with the unchanged eval/04_judge_agreement.py, and writes eval/results/own_change.md and own_change.json: the two judges
side by side. No system file changes and nothing else in eval/results/ is written, so no stored result goes stale.
A run that stops continues with the same command.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys

from common import EVAL, RESULTS, read_json_or_none, read_jsonl, write_json
from scoring import kappa

SECOND = os.environ.get("SECOND_JUDGE", "openai.gpt-oss-20b-1:0")
ANSWERS = "answers_agent_dense_rerank"
JUDGED = "judged_agent_dense_rerank.jsonl"
METRICS = "metrics_agent_dense_rerank.json"
OUT = RESULTS / "own_change_judge_20b"
LABELS = EVAL / "labels_to_fill.csv"
FIELDS = ("faithful", "correct", "behaviour")
KINDS = (("must_answer", "Must answer"), ("hard_rank", "Hard to rank"), ("hard_rank_held_out", "Hard to rank, held out"),
         ("must_refuse", "Must refuse"), ("adversarial", "Adversarial"))


def step(script, *args):
    env = {**os.environ, "EVAL_RESULTS_DIR": str(OUT), "JUDGE_MODEL": SECOND, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    print(f"\n>>> {script} {' '.join(args)}   (judge: {SECOND}, results: eval/results/{OUT.name})", flush=True)
    code = subprocess.call([sys.executable, str(EVAL / script), *args], env=env)
    if code != 0:
        sys.exit(f"{script} stopped with exit code {code}. Run this command again: it continues where it stopped.")


def by_code(row):
    return row["verdict"].get("reason", "").startswith("Decided by code")


def report():
    first, second = read_json_or_none(RESULTS / "judge_agreement.json"), read_json_or_none(OUT / "judge_agreement.json")
    m1, m2 = read_json_or_none(RESULTS / METRICS), read_json_or_none(OUT / METRICS)
    if not (first and second and m1 and m2):
        sys.exit("Both judges must be stored first: run this without --report.")
    j1 = {r["id"]: r for r in read_jsonl(RESULTS / JUDGED)}
    j2 = {r["id"]: r for r in read_jsonl(OUT / JUDGED)}
    with open(LABELS, newline="", encoding="utf-8-sig") as f:
        labels = {row["id"]: row for row in csv.DictReader(f)}
    read = sorted(i for i in labels if not by_code(j1[i]))          # the labelled answers a judge actually reads

    def agreement(judged, ids):
        out = {}
        for field in FIELDS:
            mine = [labels[i][field].strip().lower() for i in ids]
            theirs = [judged[i]["verdict"].get(field, "") for i in ids]
            k = kappa(mine, theirs)
            out[field] = {"compared": len(ids), "agree": sum(a == b for a, b in zip(mine, theirs)), "kappa": round(k, 3), "shown": f"{k:.2f}"}
        return out

    changed = sorted(i for i in j1 if i in j2 and j1[i]["outcome"] != j2[i]["outcome"])

    def headline(m):
        return {**{k: {o: m[k][o] for o in ("questions", "pass", "partial", "refused", "wrong", "fail")} for k, _ in KINDS},
                "wrong_answers": m["wrong_answers"], "failed_refusals": m["should_have_refused_and_did_not"], "judge_errors": m["judge_errors"]}

    result = {"first_judge": m1["judge_model"], "second_judge": m2["judge_model"], "answers": len(j1),
              "answers_decided_by_code": sum(by_code(r) for r in j1.values()),
              "labelled": len(labels), "labelled_read_by_a_judge": read,
              "on_all_30": {"first": agreement(j1, sorted(labels)), "second": agreement(j2, sorted(labels))},
              "on_the_answers_a_judge_reads": {"first": agreement(j1, read), "second": agreement(j2, read)},
              "outcomes_changed": {i: {"first": j1[i]["outcome"], "second": j2[i]["outcome"],
                                       "second_judge_reason": j2[i]["verdict"].get("reason", "")} for i in changed},
              "headline": {"first": headline(m1), "second": headline(m2)}}
    write_json(RESULTS / "own_change.json", result)

    a, b = result["first_judge"], result["second_judge"]
    w1, w2 = result["on_the_answers_a_judge_reads"]["first"], result["on_the_answers_a_judge_reads"]["second"]
    lines = ["# My own change: a second judge from another model", "",
             f"The same {len(j1)} stored answers (the app's retrieval, run 1) judged twice with the same rubric: by `{a}`, the "
             f"generator's own model, and by `{b}`. Both are scored against the same {len(labels)} labels. "
             f"{result['answers_decided_by_code']} of the {len(j1)} answers are plain refusals where a refusal is expected: "
             "code decides those, and no judge reads them.", "",
             f"## Agreement with the {len(labels)} labels", "",
             f"| Verdict | `{a}`: agree | Kappa | `{b}`: agree | Kappa |", "|---|---|---|---|---|"]
    for f in FIELDS:
        x, y = result["on_all_30"]["first"][f], result["on_all_30"]["second"][f]
        lines.append(f'| {f} | {x["agree"]} of {x["compared"]} | {x["shown"]} | {y["agree"]} of {y["compared"]} | {y["shown"]} |')
    lines += ["", f"The same, on the {len(read)} labelled answers a judge actually reads (the other {len(labels) - len(read)} are plain "
              "refusals that code decides, so they agree by construction):", "",
              f"| Verdict | `{a}`: agree | Kappa | `{b}`: agree | Kappa |", "|---|---|---|---|---|"]
    for f in FIELDS:
        lines.append(f'| {f} | {w1[f]["agree"]} of {w1[f]["compared"]} | {w1[f]["shown"]} | {w2[f]["agree"]} of {w2[f]["compared"]} | {w2[f]["shown"]} |')
    lines += ["", "## The headline under each judge", "",
              f"| Kind of question | Questions | `{a}`: pass, partial, refused, wrong or failed | `{b}`: pass, partial, refused, wrong or failed |",
              "|---|---|---|---|"]
    for k, label in KINDS:
        x, y = result["headline"]["first"][k], result["headline"]["second"][k]
        lines.append(f'| {label} | {x["questions"]} | {x["pass"]}, {x["partial"]}, {x["refused"]}, {x["wrong"] + x["fail"]} | '
                     f'{y["pass"]}, {y["partial"]}, {y["refused"]}, {y["wrong"] + y["fail"]} |')
    h1, h2 = result["headline"]["first"], result["headline"]["second"]
    lines += ["", f'Wrong answers: {h1["wrong_answers"]} against {h2["wrong_answers"]}. Failed refusals: {h1["failed_refusals"]} against '
              f'{h2["failed_refusals"]}. Judge replies that could not be read: {h1["judge_errors"]} against {h2["judge_errors"]}.', "",
              f"## Answers whose outcome changed: {len(changed)} of {len(j1)}", ""]
    lines += [f'- {i}: {result["outcomes_changed"][i]["first"]} under `{a}`, {result["outcomes_changed"][i]["second"]} under `{b}`. '
              f'Its reason: {result["outcomes_changed"][i]["second_judge_reason"]}' for i in changed] or ["None."]
    (RESULTS / "own_change.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        OUT.mkdir(parents=True, exist_ok=True)
        for name in (f"{ANSWERS}.jsonl", f"{ANSWERS}.manifest.json"):
            if not (OUT / name).exists():
                shutil.copyfile(RESULTS / name, OUT / name)
        step("03_judge.py", "--answers", ANSWERS)
        step("04_judge_agreement.py", "--answers", ANSWERS, "--score")
    report()


if __name__ == "__main__":
    main()
