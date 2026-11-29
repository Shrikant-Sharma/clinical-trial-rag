"""Step 5. My run beside the reference run, number by number. Also the check that runs on every change.

    python matching/05_compare.py              every table of my run against reference/
    python matching/05_compare.py --keyword    the keyword-only run against the reference. Stops with an error if a number moved

The keyword search uses no model: with the same data and code its numbers must come out the same on any machine.
The other four rankings go through two models. Their arithmetic can differ in the last digits between machines and
library versions, and that can swap two trials whose scores are almost equal. So their numbers may move a little.
--keyword is what the GitHub workflow runs: it needs no model, takes seconds, and fails when a change to the code
or the data moves the keyword numbers.
"""
import argparse
import json
import os
import sys

import pandas as pd

from matchlib import HERE, RESULTS, md_table, write

REFERENCE = os.path.join(HERE, "reference")
TABLES = ["scores_overall.csv", "scores_judged_only.csv", "scores_unjudged.csv", "scores_steps.csv", "scores_steps_judged_only.csv",
          "groups.csv", "group_gaps.csv", "groups_barred.csv", "rule_against_labels.csv", "rule_by_age_band.csv", "label_agreement.csv"]
NO_MODEL_TABLES = ("rule_against_labels.csv", "rule_by_age_band.csv", "label_agreement.csv")
KEYWORD = "Keyword search (BM25)"
TOLERANCE = 0.0005


def compare_tables(reference, mine, name="", tolerance=TOLERANCE):
    """One line for every number of two tables with the same rows and columns. Rows are matched by their text columns."""
    keys = [c for c in reference.columns if reference[c].dtype == object]
    numbers = [c for c in reference.columns if c not in keys]
    both = reference.merge(mine, on=keys, how="outer", suffixes=("_reference", "_mine"), indicator=True)
    lines = []
    for _, row in both.iterrows():
        label = ", ".join(str(row[k]) for k in keys)
        no_model = name in NO_MODEL_TABLES or str(row.get("method", "")) == KEYWORD
        for c in numbers:
            ref, new = row.get(f"{c}_reference"), row.get(f"{c}_mine")
            if pd.isna(ref) and pd.isna(new):
                continue
            missing = row["_merge"] != "both" or pd.isna(ref) or pd.isna(new)
            moved = not missing and abs(float(new) - float(ref)) > tolerance
            lines.append({"table": name, "row": label, "column": c, "reference": ref, "mine": new,
                          "difference": None if missing else float(new) - float(ref),
                          "verdict": "missing" if missing else "same" if not moved else "moved, no model" if no_model else "moved, model"})
    return pd.DataFrame(lines, columns=["table", "row", "column", "reference", "mine", "difference", "verdict"])


def run_line(folder, label, name="run_info.json"):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return f"{label}: no {name}."
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    versions = ", ".join(f"{k} {v}" for k, v in info.get("versions", {}).items() if v)
    return (f"{label}: run on {info.get('run_date')}, Python {info.get('python')}, {info.get('cpu_threads')} CPU threads, {info.get('machine')}. "
            f"{info.get('minutes')} minutes. {versions}.")


def keyword_gate():
    """The keyword-only run against the keyword rows of the reference. Returns the lines that are not the same."""
    parts = []
    for mine_name, ref_name in (("scores_overall_keyword.csv", "scores_overall.csv"), ("scores_judged_only_keyword.csv", "scores_judged_only.csv")):
        reference = pd.read_csv(os.path.join(REFERENCE, ref_name))
        parts.append(compare_tables(reference[reference["method"] == KEYWORD], pd.read_csv(os.path.join(RESULTS, mine_name)), ref_name))
    lines = pd.concat(parts, ignore_index=True)
    return lines, lines[lines["verdict"] != "same"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword", action="store_true", help="check the keyword-only run and stop with an error if a number moved")
    args = parser.parse_args()
    if args.keyword:
        lines, moved = keyword_gate()
        print(f"keyword search: {len(lines)} numbers checked against the reference, {len(lines) - len(moved)} the same")
        if len(moved):
            print(moved.to_string(index=False))
            sys.exit("The keyword numbers moved. The code or the data changed what the keyword search returns.")
        return
    parts, counts = [], []
    for name in TABLES:
        ref_path, my_path = os.path.join(REFERENCE, name), os.path.join(RESULTS, name)
        if not (os.path.exists(ref_path) and os.path.exists(my_path)):
            counts.append({"table": name, "numbers": 0, "same": 0, "moved_model": 0, "moved_no_model": 0, "missing": 0, "note": "not in both folders"})
            continue
        lines = compare_tables(pd.read_csv(ref_path), pd.read_csv(my_path), name)
        parts.append(lines)
        verdicts = lines["verdict"].value_counts()
        counts.append({"table": name, "numbers": len(lines), "same": int(verdicts.get("same", 0)), "moved_model": int(verdicts.get("moved, model", 0)),
                       "moved_no_model": int(verdicts.get("moved, no model", 0)), "missing": int(verdicts.get("missing", 0)), "note": ""})
    summary = pd.DataFrame(counts)
    every = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["table", "row", "column", "reference", "mine", "difference", "verdict"])
    every.to_csv(os.path.join(RESULTS, "compare.csv"), index=False)
    moved = every[every["verdict"] != "same"]
    write("compare.md", [
        "# My run beside the reference run", run_line(RESULTS, "My run"), run_line(REFERENCE, "The reference run"),
        f"A number counts as the same when it differs by {TOLERANCE} or less. \"Moved, no model\" should not happen with the same data and code: "
        "find the cause before going on. \"Moved, model\" can happen on another machine or with other library versions: look at how far it "
        "moved. A swap of two near-equal trials moves a mean by about 0.001.",
        md_table(summary), "## Every number that is not the same", md_table(moved, digits=4) if len(moved) else "None. Every number is the same."])
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
