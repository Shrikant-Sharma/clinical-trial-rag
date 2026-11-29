"""
Writes eval/golden_set_review.csv: every golden-set question beside the record it was written from, for a
person to check before the first answer-level run. A golden set is only as good as its references.

    python eval/make_review_sheet.py

For each question, read the record and decide: is the expected trial the right one, and does the reference
say what the record says? Put ok or change in the "ok or change" column, with a note for every change.
Fix what you change in eval/golden_set.jsonl, and commit the sheet with it: it is the record of the review.
"""
import csv
import pickle

from common import EVAL, ROOT, golden_set

OUT = EVAL / "golden_set_review.csv"


def main():
    records = {t["nct_id"]: t for t in pickle.load(open(ROOT / "data" / "trials.pkl", "rb"))}
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "expect", "question", "expected trial", "reference", "the record", "link", "ok or change", "note"])
        for it in golden_set():
            trial = it["expected_trials"][0] if it["expected_trials"] else ""
            record = records.get(trial)
            text = f'{record["title"]}\nConditions: {"; ".join(record["conditions"])}\n\n{record["text"][:2500]}' if record else ""
            w.writerow([it["id"], it["type"], it["expect"], it["question"], trial, it["reference"], text,
                        f"https://clinicaltrials.gov/study/{trial}" if trial else "", "", ""])
    print(f"Wrote {OUT}. One row per question; fill the last two columns.")


if __name__ == "__main__":
    main()
