"""
One command for the whole evaluation.

    python eval/harness.py                              retrieval, then the gate. No key. About five minutes.
    python eval/harness.py --answers                    retrieval, the 60 answers, the judge, then the gate. Needs a key.
    python eval/harness.py --answers --variant hybrid_rerank
    python eval/harness.py --tasks                      also the 20 tool tasks, one agent and two. Needs a key.
    python eval/harness.py --report                     only rebuild eval/results/report.md from what is stored

Each step is its own script (01 to 05) and can be run alone. A step that stops at a daily limit ends the
harness with exit code 2: run the same command again later and it continues from what is stored.
The exit code is otherwise the gate's: 0 when it passes, 1 when it fails.
"""
import argparse
import subprocess
import sys
from datetime import date

import yaml

from common import EVAL, PRODUCTION, RESULTS, VARIANTS, read_json_or_none


def run(*command):
    print("\n>>> python " + " ".join(command), flush=True)
    code = subprocess.call([sys.executable, str(EVAL / command[0]), *command[1:]])
    if code == 2:
        sys.exit(2)
    return code


def build_report():
    import gate
    lines = ["# Evaluation report", "", f"Built on {date.today().isoformat()} from the results stored in `eval/results/`. "
             "Rebuild with `python eval/harness.py --report`.", ""]

    r = read_json_or_none(RESULTS / "retrieval.json")
    lines += ["## 1. Does retrieval find the right trial? (no language model)", ""]
    if r is None:
        lines += ["Not run yet. `python eval/01_retrieval.py`", ""]
    else:
        held = "hard_rank_held_out" in r["scores"]
        lines += ["| Retrieval | Must-answer, top 5 | Hard-to-rank, top 5 |" + (" Hard-to-rank held out, top 5 |" if held else "") + " All, top 5 | All, MRR |",
                  "|---|---|---|---|---|" + ("---|" if held else "")]
        for name, v in VARIANTS.items():
            m, h, a = (r["scores"][g][name] for g in ("must_answer", "hard_rank", "all"))
            extra = f' {r["scores"]["hard_rank_held_out"][name]["hit_at_5"]} of {r["scores"]["hard_rank_held_out"][name]["questions"]} |' if held else ""
            lines.append(f'| {v["label"]} | {m["hit_at_5"]} of {m["questions"]} | {h["hit_at_5"]} of {h["questions"]} |{extra} {a["hit_at_5"]} of {a["questions"]} | {a["mrr"]:.3f} |')
        lines += ["", "Details: `retrieval.md`, and the rank of every question under every variant in `retrieval_ranks.csv`.", ""]

    lines += ["## 2. Are the answers right, and does it refuse when it should? (a language model answers, a judge with a rubric scores)", ""]
    found = False
    for name, v in VARIANTS.items():
        m = read_json_or_none(RESULTS / f"metrics_agent_{name}.json")
        if m is None:
            continue
        found = True
        lines += [f'**{v["label"]}.** Generator: {m["generator_model"]}. Judge: {m["judge_model"]}.', "",
                  "| Kind of question | Questions | Pass | Partial | Refused | Wrong or failed |", "|---|---|---|---|---|---|"]
        for kind, label in (("must_answer", "Must answer"), ("hard_rank", "Hard to rank"), ("hard_rank_held_out", "Hard to rank, held out"),
                            ("must_refuse", "Must refuse"), ("adversarial", "Adversarial")):
            k = m.get(kind) or {"questions": 0}
            if not k["questions"]:
                continue
            lines.append(f'| {label} | {k["questions"]} | {k["pass"]} | {k["partial"]} | {k["refused"]} | {k["wrong"] + k["fail"]} |')
        lines += ["", f'Wrong answers: {m["wrong_answers"]}. Answered when it should not have: {m["should_have_refused_and_did_not"]}. '
                      f'Answers that cite only what was shown: {m["citations_valid"]} of {m["answers"]}. '
                      f'Refusals: {m["refusals"]}, of which {m["refusals_with_more_text"]} say more than the refusal sentence. '
                      f'Of the {m["answered_of_answerable"]} answerable questions it answered, the judge found {m["faithful"]["yes"]} fully faithful to the excerpts '
                      f'and {m["correct"]["yes"]} in full agreement with the reference.', ""]
    if not found:
        lines += ["Not run yet. `python eval/harness.py --answers` (needs a key).", ""]

    j = read_json_or_none(RESULTS / "judge_agreement.json")
    lines += ["## 3. Can the judge be trusted? (the judge against a person)", ""]
    if j is None:
        lines += ["Not done yet. `python eval/04_judge_agreement.py --answers answers_agent_<variant> --make`, label the 30 answers, then `--score`.", ""]
    else:
        lines += [f'{j["answers"]} answers labelled from the rubric, then compared. The labels were drafted with an AI assistant, with the judge\'s verdicts partly seen, and checked by me row by row. Cohen\'s kappa: '
                  + ", ".join(f'{f} {j[f]["kappa"]:.2f} ({j[f]["agree"]} of {j[f]["compared"]} agree)' for f in ("faithful", "correct", "behaviour"))
                  + ". Details: `judge_agreement.md`.", ""]

    t = read_json_or_none(RESULTS / "tasks.json")
    lines += ["## 4. The tool-calling agent, alone and with a checker (20 tasks scored by code)", ""]
    if t is None:
        lines += ["Not run yet. `python eval/05_tasks.py` (needs a key). Without a key, `python eval/05_tasks.py --check-tools` "
                  "checks that every task can be answered from the tools.", ""]
    else:
        s, d = t["single"], t["two_agent"]
        lines += [f'One agent: {s["right"]} of {t["tasks"]} right in {s["model_calls"]} model calls and {s["tokens_in"] + s["tokens_out"]:,} tokens. '
                  f'Two agents: {d["right"]} of {t["tasks"]} right in {d["model_calls"]} model calls and {d["tokens_in"] + d["tokens_out"]:,} tokens. '
                  "Details: `tasks.md`.", ""]

    rows = gate.evaluate(yaml.safe_load((EVAL / "gate.yaml").read_text(encoding="utf-8")))
    failed = [what for _, what, ok, _ in rows if ok is False]
    lines += ["## 5. The release gate", "",
              ("**Passes.**" if not failed else "**Fails:** " + "; ".join(failed) + ".") + " Details: `gate.md`. Limits: `eval/gate.yaml`."]
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote eval/results/report.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default=PRODUCTION)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--tasks", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        steps = [("01_retrieval.py",)]
        if a.answers:
            steps += [("02_answers.py", "--variant", a.variant), ("03_judge.py", "--answers", f"answers_agent_{a.variant}")]
        if a.tasks:
            steps += [("05_tasks.py", "--variant", a.variant)]
        for step in steps:
            if run(*step) != 0:
                sys.exit(f"Stopped: {step[0]} did not finish.")
    build_report()
    sys.exit(run("gate.py"))


if __name__ == "__main__":
    main()
