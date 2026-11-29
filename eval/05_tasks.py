"""
Step 5 of the evaluation. The tool-calling agent on 20 tasks, alone and with a checker agent.

The tasks (eval/tasks.jsonl) have answers that code can check: trial IDs and listed conditions, worked
out from the records by eval/make_tasks.py. Each task is run once by the single agent. The checker agent
then looks at that same answer and may send it back once. So the two set-ups differ only in what the
checker changes, and the extra model calls it costs are counted separately.

    python eval/05_tasks.py --check-tools      no language model and no key: run each task's plan through
                                               the real tools and check the answer can be read from them
    python eval/05_tasks.py                    both set-ups on all 20 tasks. Needs a key.
Options: --variant (which retrieval search_trials uses)   --limit N   --only T01,T19   --trace

Each task is written as soon as it is done, to eval/results/tasks_<variant>.jsonl. A run that stops
continues with the same command. Writes eval/results/tasks.md and tasks.json when all 20 are done.
"""
import argparse
import json
import pickle
import re
import sys
import time
from datetime import datetime, timezone

from common import EVAL, PRODUCTION, RESULTS, ROOT, VARIANTS, append_jsonl, fingerprints, load_retrieval, read_jsonl, retrieve, same_system, write_json
from scoring import score_task, sign_test

TASK_FILES = ["src/tools_agent.py", "eval/tasks.jsonl", "data/trials.pkl"]
KINDS = {"conditions_of": "A trial ID to its conditions", "id_of_title": "A title to its ID", "find_then_read": "A title to its ID and conditions",
         "shared_conditions": "Conditions two trials share", "which_list": "Which of three trials list a condition", "unknown_id": "An ID that is not there"}


def reference_answer(task, outputs):
    """What a careful reader would answer from the tool results alone. Used by --check-tools."""
    records = [o for o in outputs if isinstance(o, dict)]
    found = [o for o in records if o.get("found")]
    answer = {"nct_ids": [], "conditions": [], "not_found": any(o.get("found") is False for o in records)}
    if answer["not_found"]:
        return answer
    quoted = re.findall(r'"([^"]+)"', task["task"])
    if task["kind"] in ("id_of_title", "find_then_read"):
        hits = [r for o in outputs if isinstance(o, list) for r in o]
        answer["nct_ids"] = [r["nct_id"] for r in hits if r["title"] == quoted[0]][:1]
    if task["kind"] in ("conditions_of", "find_then_read"):
        answer["conditions"] = found[0]["conditions"] if found else []
    if task["kind"] == "shared_conditions":
        second = {" ".join(c.lower().split()) for c in found[1]["conditions"]}
        answer["conditions"] = [c for c in found[0]["conditions"] if " ".join(c.lower().split()) in second]
    if task["kind"] == "which_list":
        answer["nct_ids"] = [o["nct_id"] for o in found if quoted[0] in o["conditions"]]
    return answer


def check_tools(tasks, toolbox, variant):
    right = []
    for task in tasks:
        outputs = []
        for step in task["plan"]:
            text, usable = toolbox.call(step["tool"], json.dumps(step["arguments"]), {"search_trials", "get_trial"})
            assert usable, (task["id"], step, text)
            outputs.append(json.loads(text))
        ok, wrong = score_task(task, reference_answer(task, outputs))
        right.append(ok)
        print(f'{task["id"]} {task["kind"]:18s} {"ok" if ok else "NOT answerable from this plan: " + ", ".join(wrong)}', flush=True)
    print(f'\n{sum(right)} of {len(tasks)} tasks can be answered from the tools with the plan in the task file, with {VARIANTS[variant]["label"]} behind search_trials.')
    return right


def report(tasks, rows, manifest):
    by_id = {r["id"]: r for r in rows}
    n = len(tasks)

    def total(setup, key):
        return sum(by_id[t["id"]][setup][key] for t in tasks)

    single_right = [t["id"] for t in tasks if by_id[t["id"]]["single"]["right"]]
    two_right = [t["id"] for t in tasks if by_id[t["id"]]["two_agent"]["right"]]
    gained = [i for i in two_right if i not in single_right]
    lost = [i for i in single_right if i not in two_right]
    verdicts = [by_id[t["id"]]["two_agent"]["verdict"] for t in tasks]
    sent_back = [t["id"] for t in tasks if by_id[t["id"]]["two_agent"]["verdict"] == "revise"]
    single_wrong = [t["id"] for t in tasks if t["id"] not in single_right]
    result = {
        **manifest, "tasks": n,
        "single": {"right": len(single_right), **{k: total("single", k) for k in ("model_calls", "tokens_in", "tokens_out")}, "seconds": round(total("single", "seconds"), 1)},
        "two_agent": {"right": len(two_right), **{k: total("single", k) + total("two_agent", k) for k in ("model_calls", "tokens_in", "tokens_out")},
                      "seconds": round(total("single", "seconds") + total("two_agent", "seconds"), 1)},
        "checker": {"approved": verdicts.count("approve"), "sent_back": len(sent_back), "unreadable": verdicts.count("unreadable"),
                    "wrong_answers_it_was_shown": len(single_wrong), "wrong_answers_it_sent_back": len([i for i in sent_back if i in single_wrong]),
                    "right_answers_it_sent_back": len([i for i in sent_back if i in single_right]), "fixed": gained, "broke": lost},
        "sign_test_p": round(sign_test(len(gained), len(lost)), 3),
        "loop": {"tool_calls": sum(len(by_id[t["id"]]["single"]["tool_calls"]) for t in tasks),
                 "calls_answered_with_a_message": total("single", "tool_errors"), "unreadable_calls": total("single", "unreadable_calls"),
                 "tasks_that_hit_the_step_limit": sum(by_id[t["id"]]["single"]["hit_step_limit"] for t in tasks),
                 "format_repairs": total("single", "format_repairs")},
        "by_kind": {k: {"tasks": sum(t["kind"] == k for t in tasks), "single": sum(t["kind"] == k and t["id"] in single_right for t in tasks),
                        "two_agent": sum(t["kind"] == k and t["id"] in two_right for t in tasks)} for k in KINDS},
    }
    write_json(RESULTS / "tasks.json", result)
    s, d, c = result["single"], result["two_agent"], result["checker"]
    lines = ["# The tool-calling agent on 20 tasks", "",
             f'Model: {manifest["model"]}. Retrieval behind `search_trials`: {VARIANTS[manifest["variant"]]["label"]}. Run on {manifest["started"][:10]}.', "",
             "Each task was run once by the single agent. The checker agent then looked at that same answer. "
             "So the second row is the first row plus whatever the checker changed, and plus what it cost.", "",
             "| Set-up | Tasks right | Model calls | Tokens in | Tokens out | Seconds |", "|---|---|---|---|---|---|",
             f'| One agent | {s["right"]} of {n} | {s["model_calls"]} | {s["tokens_in"]:,} | {s["tokens_out"]:,} | {s["seconds"]:,.0f} |',
             f'| Two agents (researcher and checker) | {d["right"]} of {n} | {d["model_calls"]} | {d["tokens_in"]:,} | {d["tokens_out"]:,} | {d["seconds"]:,.0f} |', "",
             "## What the checker did", "",
             f'- It approved {c["approved"]} answers and sent {c["sent_back"]} back' + (f', and {c["unreadable"]} of its replies could not be read (the first answer stood)' if c["unreadable"] else "") + ".",
             f'- The single agent got {c["wrong_answers_it_was_shown"]} tasks wrong. The checker sent back {c["wrong_answers_it_sent_back"]} of those, and {c["right_answers_it_sent_back"]} answers that were right.',
             f'- Tasks it turned from wrong to right: {", ".join(gained) or "none"}. From right to wrong: {", ".join(lost) or "none"}.',
             f'- Sign test on the tasks that changed: p = {result["sign_test_p"]}. With {len(gained) + len(lost)} changed task{"" if len(gained) + len(lost) == 1 else "s"} this cannot show much either way.', "",
             "## By kind of task", "", "| Kind of task | Tasks | One agent | Two agents |", "|---|---|---|---|"]
    for k, label in KINDS.items():
        b = result["by_kind"][k]
        lines.append(f'| {label} | {b["tasks"]} | {b["single"]} | {b["two_agent"]} |')
    lo = result["loop"]
    lines += ["", "## How the loop held up (the single agent)", "",
              f'- {lo["tool_calls"]} tool calls. {lo["calls_answered_with_a_message"]} could not be run as written (an unknown tool, bad arguments) and were answered with a message saying why.',
              f'- {lo["unreadable_calls"]} calls the service could not read. {lo["tasks_that_hit_the_step_limit"]} tasks hit the limit of steps. '
              f'{lo["format_repairs"]} answers had to be asked for again in the right format.', "",
              "The decision this feeds is in DECISIONS.md: the two-agent set-up stays only if it gets more tasks right than one agent does."]
    (RESULTS / "tasks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default=PRODUCTION)
    ap.add_argument("--check-tools", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    from src import rag
    from src.tools_agent import Toolbox, check_and_revise, solve

    tasks = read_jsonl(EVAL / "tasks.jsonl")
    trials = pickle.load(open(ROOT / "data" / "trials.pkl", "rb"))
    deps = load_retrieval()
    tracer = None
    if a.trace and not a.check_tools:
        from src.tracing import Tracer
        tracer = Tracer(f"tasks_{a.variant}")
    toolbox = Toolbox(trials, lambda query: retrieve(deps, a.variant, query, k=5), tracer=tracer)
    if a.check_tools:
        right = check_tools(tasks, toolbox, a.variant)
        sys.exit(0 if all(right) else 1)

    from src.llm import DailyLimit, evaluation_client
    out = RESULTS / f"tasks_{a.variant}.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    todo = [t for t in tasks if t["id"] not in done]
    if a.only:
        todo = [t for t in todo if t["id"] in a.only.split(",")]
    todo = todo[: a.limit or None]
    print(f"{len(done)} tasks already stored, {len(todo)} to go -> {out}", flush=True)
    manifest_path = RESULTS / f"tasks_{a.variant}.manifest.json"
    if todo:
        made_with = {"variant": a.variant, "model": rag.LLM_MODEL, "extra_body": rag.LLM_EXTRA_BODY,
                     "fingerprints": fingerprints(), "task_fingerprints": fingerprints(TASK_FILES)}
        if not (done and same_system(manifest_path, made_with, out.name)):
            write_json(manifest_path, {**made_with, "started": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        client = evaluation_client(tracer)

        def stage(run):
            before, t0 = client.usage(), time.time()
            result = run()
            after = client.usage()
            return result, {"model_calls": after["calls"] - before["calls"], "tokens_in": after["tokens_in"] - before["tokens_in"],
                            "tokens_out": after["tokens_out"] - before["tokens_out"], "seconds": round(time.time() - t0, 1)}

        def one(task):
            first, used = stage(lambda: solve(client, task["task"], toolbox))
            right, wrong = score_task(task, first["answer"])
            log = first["log"]
            row = {"id": task["id"], "kind": task["kind"], "single": {
                "answer": first["answer"], "text": first["text"], "right": right, "wrong_fields": wrong, **used,
                "tool_calls": [{k: c[k] for k in ("name", "arguments", "usable")} for c in log["tool_calls"]],
                "tool_errors": log["tool_errors"], "unreadable_calls": log["unreadable_calls"],
                "hit_step_limit": log["hit_step_limit"], "format_repairs": log["format_repairs"]}}
            second, used = stage(lambda: check_and_revise(client, task["task"], first, toolbox))
            right, wrong = score_task(task, second["answer"])
            row["two_agent"] = {"answer": second["answer"], "right": right, "wrong_fields": wrong, "verdict": second["verdict"],
                                "problem": second["problem"], "revised": second["revised"], **used,
                                "checker_tool_calls": len(second["log"]["tool_calls"])}
            return row

        for n, task in enumerate(todo, 1):
            try:
                if tracer:
                    with tracer.question(task["id"], task["task"]) as holder:
                        row = one(task)
                        holder["outputs"] = {"answer": json.dumps(row["two_agent"]["answer"]), "single_right": row["single"]["right"], "two_agent_right": row["two_agent"]["right"]}
                else:
                    row = one(task)
            except DailyLimit as stop:
                print(f"\n{stop}")
                sys.exit(2)
            append_jsonl(out, row)
            print(f'{n}/{len(todo)} {task["id"]} {task["kind"]:18s} one agent: {"right" if row["single"]["right"] else "wrong"}   '
                  f'checker: {row["two_agent"]["verdict"]}   two agents: {"right" if row["two_agent"]["right"] else "wrong"}', flush=True)
        if tracer:
            tracer.flush()

    rows = read_jsonl(out)
    if len(rows) < len(tasks):
        print("Not every task has run yet. Run the same command again.")
        return
    report(tasks, rows, json.loads(manifest_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
