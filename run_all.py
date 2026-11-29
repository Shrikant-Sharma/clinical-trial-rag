"""
One command for the steps of the run that need no key, no account and no decision.

    python run_all.py              the stage "free": see the list below
    python run_all.py --list       show the steps of every stage and stop
    python run_all.py --from 7     start at step 7 (after a failure has been fixed)
    python run_all.py answers      the first stage with a language model: needs the key in the window
    python run_all.py more         the two other retrievals, the 20 tool tasks and the repeat check: needs the key
    python run_all.py finish       my own change (needs the key), then the checks before the push

The stage "free", in this order:
    the review sheet for the golden set and the candidates for held-out questions (so the reading can start at once),
    the add-on's patients table, the offline checks of the upgrade (154) and of the add-on (40),
    retrieval on the golden set and the release gate, the tool-task check under both retrievals,
    then the matching add-on: five rankings (the long step), the scores, the groups, and my run beside the reference.

It runs each command with the Python that runs this file (the .venv's), prints each step's name and how long it
took, stops at the first failure and shows the error, and saves everything it prints to eval/results/run_log.txt.
Step times are kept in eval/results/run_times.json.
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval" / "results"
LOG = RESULTS / "run_log.txt"
TIMES = RESULTS / "run_times.json"
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
       "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def keep_reference():
    """The retrieval result that came in the zip is the reference run (November 23, 2026, Linux). Step 1 writes
    over it, so a copy is kept first, once, for the comparison of my numbers with the reference."""
    stored, kept = RESULTS / "retrieval.json", RESULTS / "history" / "retrieval_reference_2026-11-23.json"
    if kept.exists():
        return "The reference result was already kept: eval/results/history/" + kept.name
    if not stored.exists():
        return "No stored retrieval result to keep."
    system = json.loads(stored.read_text(encoding="utf-8")).get("versions", {}).get("system")
    if system != "Linux":
        return f"eval/results/retrieval.json was made on {system}, so it is not the reference run. Nothing kept."
    shutil.copyfile(stored, kept)
    return "Kept the reference result as eval/results/history/" + kept.name


def keep_my_first_run():
    """My own retrieval run on the 60 questions as delivered, kept before the golden set is edited and step 1 is run again."""
    stored, kept = RESULTS / "retrieval.json", RESULTS / "history" / "retrieval_my_run_as_delivered.json"
    shutil.copyfile(stored, kept)
    return "Kept my run on the set as delivered as eval/results/history/" + kept.name


# A step is (name, what to run, options). What to run is a list of arguments for Python, or a function.
# Options: "save" keeps the step's own output in a file as well.
STAGES = {
    "free": [
        ("Keep the reference retrieval result", keep_reference, {}),
        ("Review sheet for the golden set (step 4)", ["eval/make_review_sheet.py"], {}),
        ("Records with a code name the golden set does not use yet (step 5)", ["eval/find_trials.py", "--codes"], {"save": "eval/held_out_candidates.txt"}),
        ("Matching: the patients table against its rules (step M1)", ["matching/01_patients.py"], {}),
        ("Offline checks of the upgrade: 154 expected (step 2)", ["tests/test_offline.py"], {}),
        ("Matching: offline checks, 40 expected (step M0)", ["-m", "pytest", "matching/tests", "-q"], {}),
        ("Matching: the stored data (step M0)", ["matching/00_get_data.py"], {}),
        ("Retrieval on the golden set, the report and the gate (step 3)", ["eval/harness.py"], {}),
        ("Keep my retrieval run on the set as delivered", keep_my_first_run, {}),
        ("Every tool task can be answered from the tools, with the app's retrieval (step 10)", ["eval/05_tasks.py", "--check-tools"], {}),
        ("The same with hybrid retrieval behind search_trials", ["eval/05_tasks.py", "--check-tools", "--variant", "hybrid_rerank"], {}),
        ("Matching: five rankings for 75 patients. The long step: one vector for each of 26,162 trials (step M0)", ["matching/02_rank.py"], {}),
        ("Matching: the scores (step M2)", ["matching/03_score.py"], {}),
        ("Matching: the groups (step M3)", ["matching/04_groups.py"], {}),
        ("Matching: my run beside the reference run (step M3)", ["matching/05_compare.py"], {}),
    ],
    # Needs the Bedrock settings and the key in this window. The golden set is final before this stage starts.
    "answers": [
        ("Offline checks again, after the change to how a JSON reply is read: 154 expected", ["tests/test_offline.py"], {}),
        ("Three small requests to the host: a plain reply, a JSON reply, a tool call (step 6)", ["eval/check_host.py"], {}),
        ("Two questions first (step 6)", ["eval/02_answers.py", "--limit", "2"], {}),
        ("Retrieval with the held-out row, all 70 answers, the judge, the report and the gate (steps 5, 6 and 7)", ["eval/harness.py", "--answers"], {"ok": (0, 1)}),
        ("The sheet of 30 answers to label, without the judge's verdicts (step 8)", ["eval/04_judge_agreement.py", "--answers", "answers_agent_dense_rerank", "--make"], {}),
    ],    # Needs the key in the window. Runs while the 30 answers are being labelled.
    "more": [
        ("The same 70 questions under hybrid retrieval (step 9)", ["eval/02_answers.py", "--variant", "hybrid_rerank"], {}),
        ("The judge on those answers", ["eval/03_judge.py", "--answers", "answers_agent_hybrid_rerank"], {}),
        ("The same 70 questions without the reranker (step 9)", ["eval/02_answers.py", "--variant", "dense"], {}),
        ("The judge on those answers", ["eval/03_judge.py", "--answers", "answers_agent_dense"], {}),
        ("The 20 tool tasks, one agent and two, with an MLflow trace for each (step 10)", ["eval/05_tasks.py", "--trace"], {}),
        ("The report, rebuilt", ["eval/harness.py", "--report"], {"ok": (0, 1)}),
        ("The repeat check: runs 2 to 5 of every compared set-up (the seed rule)", ["eval/repeat_check.py"], {}),
    ],
    # The key is needed for the first step only. Everything after it is the check before the push.
    "finish": [
        ("My own change: the 70 answers judged again by gpt-oss-20b and scored against the same 30 labels (step 12)", ["eval/own_change_judge.py"], {}),
        ("Offline checks of the upgrade: 154 expected", ["tests/test_offline.py"], {}),
        ("The report and the release gate, with the answer and judge checks now required (step 11)", ["eval/harness.py", "--report"], {}),
        ("Matching: offline checks, 40 expected", ["-m", "pytest", "matching/tests", "-q"], {}),
    ],
}


class Log:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")

    def say(self, text=""):
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()


def run_python(arguments, log, save=None):
    """Run one Python command, show its output as it comes, and say so when it has been quiet for a while."""
    proc = subprocess.Popen([sys.executable, *arguments], cwd=str(ROOT), env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    started = last = time.time()
    kept = []
    while True:
        try:
            line = lines.get(timeout=20)
        except queue.Empty:
            if time.time() - last >= 120:
                log.say(f"    ... still running, {(time.time() - started) / 60:.0f} minutes so far")
                last = time.time()
            continue
        if line is None:
            break
        last = time.time()
        line = line.rstrip("\r\n")
        kept.append(line)
        log.say("    " + line)
    code = proc.wait()
    if save:
        (ROOT / save).write_text("\n".join(kept) + "\n", encoding="utf-8")
    return code


def main():
    parser = argparse.ArgumentParser(description="Runs the steps that need no key, no account and no decision.")
    parser.add_argument("stage", nargs="?", default="free", choices=list(STAGES))
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    parser.add_argument("--from", dest="start", type=int, default=1, help="start at this step")
    args = parser.parse_args()
    steps = STAGES[args.stage]
    if args.list:
        for stage, its_steps in STAGES.items():
            print(f"Stage {stage}:")
            for n, (name, what, _) in enumerate(its_steps, 1):
                print(f"  {n:2d}. {name}" + ("" if callable(what) else "\n        python " + " ".join(what)))
        return

    log = Log(LOG)
    log.say("=" * 100)
    log.say(f"run_all.py, stage {args.stage}, started {time.strftime('%Y-%m-%d %H:%M:%S')}, Python {sys.version.split()[0]} at {sys.executable}")
    if ".venv" not in str(Path(sys.executable)).replace("\\", "/").split("/"):
        log.say("NOTE: this Python is not the one in .venv. Activate the .venv first:  .\\.venv\\Scripts\\Activate.ps1")
    times = json.loads(TIMES.read_text(encoding="utf-8")) if TIMES.exists() else []
    began, done = time.time(), []
    for n, (name, what, options) in enumerate(steps, 1):
        if n < args.start:
            continue
        log.say("")
        log.say(f"[{n}/{len(steps)}] {name}")
        t0 = time.time()
        if callable(what):
            try:
                log.say("    " + what())
                code = 0
            except Exception as error:                       # show it and stop, like any failed step
                log.say(f"    {type(error).__name__}: {error}")
                code = 1
        else:
            log.say("    > python " + " ".join(what))
            code = run_python(what, log, save=options.get("save"))
        seconds = round(time.time() - t0, 1)
        times.append({"stage": args.stage, "step": n, "name": name, "seconds": seconds, "exit_code": code,
                      "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        TIMES.write_text(json.dumps(times, indent=1) + "\n", encoding="utf-8")
        done.append((n, name, seconds, code))
        if code != 0 and code in options.get("ok", (0,)):
            log.say(f"    Exit code {code}: the release gate did not pass. That is a result to read, not a failed step, so the run goes on.")
        elif code != 0:
            log.say(f"[{n}/{len(steps)}] FAILED with exit code {code} after {seconds:.0f} seconds: {name}")
            log.say("")
            log.say(f"STOPPED at step {n}. The error is just above, and in eval/results/run_log.txt.")
            log.say(f"After the fix, go on with:  python run_all.py {args.stage} --from {n}")
            sys.exit(1)
        log.say(f"[{n}/{len(steps)}] ok in {seconds:.0f} seconds")

    log.say("")
    log.say("-" * 100)
    for n, name, seconds, _ in done:
        log.say(f"  {n:2d}. {seconds:8.0f} s   {name}")
    log.say(f"ALL {len(done)} STEPS PASSED in {(time.time() - began) / 60:.1f} minutes. Stage {args.stage} is done.")


if __name__ == "__main__":
    main()
