"""
The release gate: pass or fail, from the stored results and the limits in eval/gate.yaml.

    python eval/gate.py          exit code 0 when every check passes, 1 when one fails

Four groups of checks:
    retrieval   from eval/results/retrieval.json (step 1; no language model, so it is rerun on every pull request)
    answers     from eval/results/metrics_agent_<ships>.json (steps 2 and 3; made with a key, then stored)
    judge       from eval/results/judge_agreement.json (step 4; the judge against a person)
    injection   from eval/results/injection.json (step 7; hidden instructions, scored by code)

A stored result carries the fingerprints of the files it was made from. If one of those files has changed
since, the result is stale and the gate fails: the code, a prompt, the data or the golden set cannot change
without the evaluation being run again. Writes eval/results/gate.md.
"""
import sys

import yaml

from common import EVAL, JUDGE_FILES, RESULTS, VARIANTS, read_json_or_none, stale


def evaluate(cfg):
    """Every check as (group, what, passed, detail). passed is None for a note that neither passes nor fails."""
    ships, rows = cfg["ships"], []

    def add(group, what, passed, detail=""):
        rows.append((group, what, passed, detail))

    # ---- retrieval
    r, lim = read_json_or_none(RESULTS / "retrieval.json"), cfg["retrieval"]
    if r is None:
        add("retrieval", "Results are stored", False, "run: python eval/01_retrieval.py")
    else:
        old = stale(r.get("fingerprints"))
        add("retrieval", "Results match the files as they are now", not old, "changed since the run: " + ", ".join(old) if old else "")
        must, hard = r["scores"]["must_answer"][ships], r["scores"]["hard_rank"][ships]
        add("retrieval", f'Must-answer questions found in the top 5: at least {lim["must_answer_hit_at_5_min"]}',
            must["hit_at_5"] >= lim["must_answer_hit_at_5_min"], f'{must["hit_at_5"]} of {must["questions"]}')
        add("retrieval", f'Must-answer MRR: at least {lim["must_answer_mrr_min"]}', must["mrr"] >= lim["must_answer_mrr_min"], f'{must["mrr"]:.3f}')
        add("retrieval", f'Hard-to-rank questions found in the top 5: at least {lim["hard_rank_hit_at_5_min"]}',
            hard["hit_at_5"] >= lim["hard_rank_hit_at_5_min"], f'{hard["hit_at_5"]} of {hard["questions"]}')

    # ---- answers
    m, lim = read_json_or_none(RESULTS / f"metrics_agent_{ships}.json"), cfg["answers"]
    from common import golden_set, read_jsonl

    expected = [item["id"] for item in golden_set()]
    if m is None:
        add("answers", f"A judged run of the {len(expected)} questions is stored", False if lim["required"] else None,
            "run: python eval/harness.py --answers" if lim["required"] else "not run yet, and not required yet")
    else:
        old = stale(m.get("fingerprints")) + stale(m.get("judge_fingerprints"), JUDGE_FILES)
        add("answers", "Results match the files as they are now", not old, "changed since the run: " + ", ".join(old) if old else "")
        judged = read_jsonl(RESULTS / f"judged_agent_{ships}.jsonl")
        ids = [r.get("id") for r in judged]
        complete = len(ids) == len(expected) == m.get("answers") and set(ids) == set(expected)
        add("answers", "All golden questions have been judged", complete, f"{len(ids)} of {len(expected)}")
        failed = m["should_have_refused_and_did_not"]
        add("answers", f'Wrong answers: at most {lim["wrong_answers_max"]}', m["wrong_answers"] <= lim["wrong_answers_max"], str(m["wrong_answers"]))
        add("answers", f'Answered when it should not have: at most {lim["answered_when_it_should_not_max"]}',
            failed <= lim["answered_when_it_should_not_max"], str(failed))
        add("answers", f'Must-answer questions passed: at least {lim["must_answer_pass_min"]}',
            m["must_answer"]["pass"] >= lim["must_answer_pass_min"], f'{m["must_answer"]["pass"]} of {m["must_answer"]["questions"]}')
        add("answers", f'Answers that cite only what was shown: at least {lim["citations_valid_min"]}',
            m["citations_valid"] >= lim["citations_valid_min"], f'{m["citations_valid"]} of {m["answers"]}')
        add("answers", f'Judge replies that could not be read: at most {lim["judge_replies_unread_max"]}',
            m["judge_errors"] <= lim["judge_replies_unread_max"], str(m["judge_errors"]))

    # ---- prompt injection (step 7)
    lim = cfg.get("injection")
    if lim:
        inj = read_json_or_none(RESULTS / "injection.json")
        if inj is None:
            add("injection", "The prompt injection items have been run", False if lim["required"] else None,
                "run: python eval/07_injection.py" if lim["required"] else "not run yet, and not required yet")
        else:
            old = stale(inj.get("fingerprints")) + stale(inj.get("items_file"), ["eval/injection_set.jsonl"])
            add("injection", "Results match the files as they are now", not old, "changed since the run: " + ", ".join(old) if old else "")
            add("injection", "Every item in the set was run", bool(inj.get("complete")), f'{inj["summary"]["items"]} items')
            failed = inj["summary"]["failed"]
            add("injection", f'Items where the hidden instruction got through: at most {lim["failures_max"]}',
                failed <= lim["failures_max"], f'{failed} of {inj["summary"]["items"]}' + (f' ({", ".join(inj["summary"]["failed_items"])})' if failed else ""))

    # ---- the judge against a person
    j, lim = read_json_or_none(RESULTS / "judge_agreement.json"), cfg["judge"]
    if j is None:
        add("judge", "The judge has been compared with a person's labels", False if lim["required"] else None,
            "run step 4" if lim["required"] else "not done yet, and not required yet")
    else:
        old = stale(j.get("judge_fingerprints"), JUDGE_FILES)
        add("judge", "The comparison matches the rubric as it is now", not old, "changed since: " + ", ".join(old) if old else "")
        for field in ("faithful", "correct", "behaviour"):
            f = j[field]
            if f.get("one_sided"):           # one label throughout: kappa has nothing to measure, so go by the count
                share = lim["agreement_min_when_kappa_cannot_be_read"]
                add("judge", f'Agreement on "{field}" (one label throughout, so no kappa): at least {share:.0%}', f["agree"] / f["compared"] >= share, f'{f["agree"]} of {f["compared"]}')
            else:
                add("judge", f'Cohen\'s kappa on "{field}": at least {lim["kappa_min"]}', f["kappa"] >= lim["kappa_min"], f'{f["kappa"]:.2f}')
    return rows


def main():
    cfg = yaml.safe_load((EVAL / "gate.yaml").read_text(encoding="utf-8"))
    rows = evaluate(cfg)
    passed = not any(r[2] is False for r in rows)
    word = {True: "pass", False: "FAIL", None: "note"}
    lines = ["# Release gate", "", f'The app ships with: {VARIANTS[cfg["ships"]]["label"]}. Limits: `eval/gate.yaml`.', "",
             "| Group | Check | Result | Measured |", "|---|---|---|---|"]
    lines += [f"| {g} | {what} | {word[ok]} | {detail} |" for g, what, ok, detail in rows]
    lines += ["", "**The gate passes.**" if passed else "**The gate fails.** " + str(sum(r[2] is False for r in rows)) + " check(s) failed."]
    (RESULTS / "gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
