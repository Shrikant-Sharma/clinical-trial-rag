"""
Finds trial records by a word or a pattern, to help write new golden-set questions from real records.

    python eval/find_trials.py "mg/kg"            records whose text contains this (letter case ignored)
    python eval/find_trials.py --codes            records that mention a code name like ABC-1234, not yet used in the golden set
    python eval/find_trials.py --trial NCT01227889   one record in full

Prints the trial ID, the title and the sentence around each match.
"""
import pickle
import re
import sys

from common import ROOT, golden_set

CODE = re.compile(r"\b[A-Z]{2,6}-?\d{3,7}\b")


def main():
    trials = sorted(pickle.load(open(ROOT / "data" / "trials.pkl", "rb")), key=lambda t: t["nct_id"])
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    if args[0] == "--trial":
        record = next((t for t in trials if t["nct_id"] == args[1].upper()), None)
        sys.exit(f"{args[1]} is not in the corpus.") if record is None else print(f'{record["nct_id"]}\n{record["text"]}')
        return
    used = {t for it in golden_set() for t in it["expected_trials"]}
    pattern = CODE if args[0] == "--codes" else re.compile(re.escape(args[0]), re.I)
    shown = 0
    for t in trials:
        if args[0] == "--codes" and t["nct_id"] in used:
            continue
        matches = [m for m in pattern.finditer(t["text"]) if not m.group().startswith("NCT")]
        if not matches:
            continue
        m = matches[0]
        around = " ".join(t["text"][max(0, m.start() - 110): m.end() + 110].split())
        print(f'{t["nct_id"]}  {t["title"][:90]}\n    {m.group()}: ...{around}...\n')
        shown += 1
    print(f"{shown} records.")


if __name__ == "__main__":
    main()
