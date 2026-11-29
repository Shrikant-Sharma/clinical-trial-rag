"""
The repeat check. A language model does not give the same answer twice, so one run of each set-up cannot say whether
a difference between two set-ups is real. This runs every compared set-up again, from scratch, and reports each
count as a range over the runs. Needs the key in the window.

    python eval/repeat_check.py              runs 2 to 5 of the three retrievals (answers and judge) and of the 20 tool tasks
    python eval/repeat_check.py --report     only rebuild eval/results/repeats.md from what is stored

Run 1 is the stored run in eval/results/. Runs 2 to 5 go to eval/results/repeats/run2 ... run5, through the same
scripts (02, 03 and 05) with EVAL_RESULTS_DIR pointing there. A run that stopped continues with the same command.
A gain of one set-up over another is quoted only as these ranges.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from common import EVAL, RESULTS, VARIANTS, read_json_or_none, read_jsonl, write_json

RUNS = 5
COMPARED = ["dense_rerank", "hybrid_rerank", "dense"]
GROUPS = ("must_answer", "hard_rank", "hard_rank_held_out")


def folder(run):
    return RESULTS if run == 1 else RESULTS / "repeats" / f"run{run}"


def job(run, kind):
    """One set-up, one run: its commands in order, with what they print kept in a log file beside the results."""
    out = folder(run)
    out.mkdir(parents=True, exist_ok=True)
    commands = [["05_tasks.py"]] if kind == "tasks" else [["02_answers.py", "--variant", kind], ["03_judge.py", "--answers", f"answers_agent_{kind}"]]
    started = time.time()
    with open(out / f"log_{kind}.txt", "a", encoding="utf-8") as log:
        for command in commands:
            code = subprocess.call([sys.executable, str(EVAL / command[0]), *command[1:]], stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "EVAL_RESULTS_DIR": str(out), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
            if code != 0:
                return run, kind, code, time.time() - started
    return run, kind, 0, time.time() - started


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return "not run"
    return str(values[0]) if min(values) == max(values) else f"{min(values)} to {max(values)}"


def report():
    result, lines = {"runs": RUNS, "answers": {}, "tasks": {}}, [
        "# The repeat check", "",
        f"Every compared set-up was run {RUNS} times from scratch on the same questions and tasks. Run 1 is the stored run in `eval/results/`. "
        "A count is given as its lowest and highest value over the runs. One number means every run gave it.", "",
        "## The answer-level runs", ""]
    head = "| Retrieval | Runs | Must-answer passed (30) | Hard-to-rank passed (10) | Held-out passed (10) | Answerable passed (50) | Answerable refused | Wrong answers | Failed refusals (20) |"
    lines += [head, "|---|---|---|---|---|---|---|---|---|"]
    for name in COMPARED:
        metrics = [read_json_or_none(folder(r) / f"metrics_agent_{name}.json") for r in range(1, RUNS + 1)]
        have = [m for m in metrics if m]
        row = {"runs": len(have), "per_run": [None if m is None else {
            **{g: m[g]["pass"] for g in GROUPS}, "answerable_passed": sum(m[g]["pass"] for g in GROUPS),
            "answerable_refused": sum(m[g]["refused"] for g in GROUPS), "wrong_answers": m["wrong_answers"],
            "failed_refusals": m["should_have_refused_and_did_not"], "judge_errors": m["judge_errors"]} for m in metrics]}
        per = [p for p in row["per_run"] if p]
        outcomes = {}
        for r in range(1, RUNS + 1):
            for judged in read_jsonl(folder(r) / f"judged_agent_{name}.jsonl"):
                outcomes.setdefault(judged["id"], []).append(judged["outcome"])
        row["questions_whose_outcome_changed"] = sorted(i for i, seen in outcomes.items() if len(set(seen)) > 1)
        row["outcomes_of_those"] = {i: outcomes[i] for i in row["questions_whose_outcome_changed"]}
        result["answers"][name] = row
        cells = [spread([p[k] for p in per]) for k in (*GROUPS, "answerable_passed", "answerable_refused", "wrong_answers", "failed_refusals")]
        lines.append(f'| {VARIANTS[name]["label"]} | {len(have)} | ' + " | ".join(cells) + " |")
    lines += ["", "Questions whose outcome was not the same in every run:", ""]
    for name in COMPARED:
        changed = result["answers"][name]["outcomes_of_those"]
        lines.append(f'- {VARIANTS[name]["label"]}: {len(changed)}' + ("" if not changed else ". " + "; ".join(f'{i} ({", ".join(seen)})' for i, seen in changed.items())))

    tasks = [read_json_or_none(folder(r) / "tasks.json") for r in range(1, RUNS + 1)]
    have = [t for t in tasks if t]
    result["tasks"] = {"runs": len(have), "per_run": [None if t is None else {
        "one_agent_right": t["single"]["right"], "two_agents_right": t["two_agent"]["right"], "one_agent_model_calls": t["single"]["model_calls"],
        "two_agents_model_calls": t["two_agent"]["model_calls"], "sent_back": t["checker"]["sent_back"], "fixed": t["checker"]["fixed"],
        "broke": t["checker"]["broke"]} for t in tasks]}
    per = [p for p in result["tasks"]["per_run"] if p]
    lines += ["", "## The 20 tool tasks", "", "| Set-up | Runs | Tasks right (20) | Model calls |", "|---|---|---|---|",
              f'| One agent | {len(have)} | {spread([p["one_agent_right"] for p in per])} | {spread([p["one_agent_model_calls"] for p in per])} |',
              f'| Two agents (researcher and checker) | {len(have)} | {spread([p["two_agents_right"] for p in per])} | {spread([p["two_agents_model_calls"] for p in per])} |', "",
              f'The checker sent back {spread([p["sent_back"] for p in per])} answers a run. Tasks it turned from wrong to right, over all runs: '
              f'{sum(len(p["fixed"]) for p in per)}. From right to wrong: {sum(len(p["broke"]) for p in per)}.']
    (RESULTS / "repeats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(RESULTS / "repeats.json", result)
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=3, help="set-ups run side by side")
    args = parser.parse_args()
    failed = []
    if not args.report:
        jobs = [(run, kind) for run in range(2, RUNS + 1) for kind in (*COMPARED, "tasks")]
        print(f"{len(jobs)} jobs: runs 2 to {RUNS} of {', '.join(COMPARED)} and the tasks, {args.workers} side by side.", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, (run, kind, code, seconds) in enumerate(pool.map(lambda j: job(*j), jobs), 1):
                print(f"{n}/{len(jobs)} run {run} {kind:14s} {'ok' if code == 0 else f'EXIT CODE {code}: see repeats/run{run}/log_{kind}.txt'} in {seconds:.0f} seconds", flush=True)
                if code != 0:
                    failed.append((run, kind, code))
    report()
    if failed:
        sys.exit(f"{len(failed)} jobs did not finish: {failed}. Run the same command again: it continues from what is stored.")


if __name__ == "__main__":
    main()
