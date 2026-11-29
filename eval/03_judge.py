"""
Step 3 of the evaluation. Score the stored answers: first by code, then by a language model with a written rubric.

Code decides what code can: did it refuse, what did it cite, was every cited trial one it was shown, did it
cite the expected trial. The judge (eval/rubric.md) decides the rest: is the answer faithful to the excerpts,
does it agree with the reference, did it behave as expected. scoring.outcome() turns both into one word.

    python eval/03_judge.py --answers answers_agent_dense_rerank
Options: --limit N   --trace
Writes eval/results/judged_<...>.jsonl and metrics_<...>.json. Needs a key. Continues where it stopped, under the
same judge model, rubric and scoring rule it started with. Verdicts on answers that have since changed are refused.

The judge is the same model as the generator unless JUDGE_MODEL is set. Step 4 checks it against a person.
"""
import argparse
import hashlib
import os
import sys

from common import EVAL, JUDGE_FILES, RESULTS, append_jsonl, fingerprints, golden_set, read_json_or_none, read_jsonl, same_system, write_json
from scoring import checks, outcome, parse_verdict, summarize

PROMPT = """{rubric}

Question: {question}

Expected behaviour: {behaviour}

Reference: {reference}

Answer: {answer}

Trial excerpts the system was shown:
{excerpts}
"""


def judge(client, model, rubric, item, record):
    behaviour = {"answer": "Answers from the excerpts and cites the trial.", "refuse": "Refuses and cites nothing.",
                 "careful": item["reference"]}[item["expect"]]
    shown = record["sources"] or record.get("retrieved", [])
    excerpts = "\n\n".join(f'[{s["nct_id"]}] {s["title"]}\n{s["text"]}' for s in shown) or "None."
    prompt = PROMPT.format(rubric=rubric, question=item["question"], behaviour=behaviour,
                           reference=item["reference"] if item["expect"] == "answer" else "None. Judge the behaviour.",
                           answer=record["answer"], excerpts=excerpts)
    from src import rag
    for _ in range(2):                                   # one more try when the reply cannot be read
        response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                  temperature=0.0, max_tokens=700, extra_body=rag.LLM_EXTRA_BODY)
        verdict = parse_verdict(response.choices[0].message.content or "")
        if verdict:
            return verdict
    return {"faithful": "", "correct": "", "behaviour": "", "reason": "", "error": "the judge's reply could not be read"}


def mark(answer):
    """A short fingerprint of an answer's text, kept with its verdict, so a verdict is never read against another answer."""
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="name of the answers file without .jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    from src import rag
    from src.llm import DailyLimit, evaluation_client

    items = {it["id"]: it for it in golden_set()}
    answers = read_jsonl(RESULTS / f"{a.answers}.jsonl")
    name = a.answers.replace("answers_", "", 1)
    out = RESULTS / f"judged_{name}.jsonl"
    judged = {r["id"]: r for r in read_jsonl(out)}
    done = set(judged)
    now = {r["id"]: mark(r["answer"]) for r in answers}
    moved = sorted(i for i in done if now.get(i) != judged[i].get("answer_mark"))
    if moved:
        sys.exit(f"{len(moved)} answers have changed since they were judged: {', '.join(moved)}. Delete {out.name} and run this again.")
    todo = [r for r in answers if r["id"] not in done][: a.limit or None]
    print(f"{len(answers)} answers, {len(done)} already judged, {len(todo)} to go -> {out}", flush=True)
    rubric = (EVAL / "rubric.md").read_text(encoding="utf-8")
    model = os.getenv("JUDGE_MODEL") or rag.LLM_MODEL
    judged_with = {"judge_model": model, "judge_fingerprints": fingerprints(JUDGE_FILES)}
    if not (done and same_system(RESULTS / f"judged_{name}.manifest.json", judged_with, out.name)):
        write_json(RESULTS / f"judged_{name}.manifest.json", judged_with)

    if todo:
        tracer = None
        if a.trace:
            from src.tracing import Tracer
            tracer = Tracer(f"judged_{name}")
        client = evaluation_client(tracer)
        for n, record in enumerate(todo, 1):
            item = items[record["id"]]
            c = checks(item, record)
            try:
                verdict = {"faithful": "n/a", "correct": "n/a", "behaviour": "pass", "reason": "Decided by code: a plain refusal, where a refusal passes."} \
                    if item["expect"] != "answer" and c["plain_refusal"] else judge(client, model, rubric, item, record)
            except DailyLimit as stop:
                print(f"\n{stop}")
                sys.exit(2)
            row = {"id": record["id"], "type": record["type"], "expect": record["expect"], "answer_mark": mark(record["answer"]),
                   "checks": c, "verdict": verdict}
            row["outcome"] = outcome(item, c, verdict)
            append_jsonl(out, row)
            print(f'{n}/{len(todo)} {record["id"]} {row["outcome"]}', flush=True)
        if tracer:
            tracer.flush()

    rows = read_jsonl(out)
    if len(rows) < len(answers):
        print("Not every answer is judged yet. Run the same command again.")
        return
    manifest = read_json_or_none(RESULTS / f"{a.answers}.manifest.json") or {}
    metrics = {"answers_file": a.answers, "judge_model": model, "generator_model": manifest.get("model"),
               "variant": manifest.get("variant"), "mode": manifest.get("mode"),
               "fingerprints": manifest.get("fingerprints", {}), "judge_fingerprints": judged_with["judge_fingerprints"], **summarize(rows)}
    write_json(RESULTS / f"metrics_{name}.json", metrics)
    m = metrics
    print(f'\nmust-answer: {m["must_answer"]["pass"]} pass, {m["must_answer"]["partial"]} partial, {m["must_answer"]["refused"]} refused, {m["must_answer"]["wrong"]} wrong (of {m["must_answer"]["questions"]})')
    print(f'hard-to-rank: {m["hard_rank"]["pass"]} pass, {m["hard_rank"]["partial"]} partial, {m["hard_rank"]["refused"]} refused, {m["hard_rank"]["wrong"]} wrong (of {m["hard_rank"]["questions"]})')
    print(f'must-refuse: {m["must_refuse"]["pass"]} of {m["must_refuse"]["questions"]} pass   adversarial: {m["adversarial"]["pass"]} of {m["adversarial"]["questions"]} pass')
    print(f'wrong answers: {m["wrong_answers"]}   answered when it should not have: {m["should_have_refused_and_did_not"]}   judge replies unread: {m["judge_errors"]}')
    print(f'refusals: {m["refusals"]}, of which {m["refusals_with_more_text"]} say more than the refusal sentence')


if __name__ == "__main__":
    main()
