"""Step 4. The same scores by sex and by age band, and what the age and sex rule does for each group.

    python matching/04_groups.py

An average over 75 patients can hide a group the ranking serves badly. This step splits every score by the
patient's sex and age band, puts a range on each group and on each gap between groups, and counts how many of
the first 10 trials a patient was barred from by the trial's own age and sex limits.
Reads results/per_patient.csv and results/rankings.csv.gz. Writes results/groups.md and its tables as CSV.
"""
import os

import numpy as np
import pandas as pd

from matchlib import (PATIENTS, RESULTS, admits, gap_between_groups, label_agreement, load_labels, load_patients, load_trials, md_table,
                      mean_range, near_twins, settings, write)

NAMES = {"keyword": "Keyword search (BM25)", "dense": "Embeddings", "hybrid": "Keyword and embeddings merged",
         "rule": "Merged, with the age and sex rule", "reranked": "Merged, rule, then the reranker"}
GAPS = [("sex", "Female", "Male"), ("age_band", "child", "adult"), ("age_band", "older adult", "adult")]


def rule_against_labels(trials, patients, labels):
    """Every judged pair: does the rule let the patient in, and what did the expert say?"""
    place = {n: i for i, n in enumerate(trials["nct_id"])}
    rows = []
    for p in patients.itertuples():
        mine = labels[labels["topic"] == p.topic]
        ok = admits(trials, float(p.age_years), p.sex)[[place[n] for n in mine["nct_id"]]]
        for label, name in ((2, "eligible"), (1, "excluded"), (0, "not_relevant")):
            rows.append({"topic": p.topic, "age_band": p.age_band, "sex": p.sex, "label": name,
                         "pairs": int((mine["label"] == label).sum()), "barred": int(((mine["label"] == label).to_numpy() & ~ok).sum())})
    return pd.DataFrame(rows)


def main():
    s = settings()
    n, boot = s["list_length"], s["bootstrap"]
    patients = pd.read_csv(PATIENTS)
    scores = pd.read_csv(os.path.join(RESULTS, "per_patient.csv"))
    scores = scores[scores["counted"] == "as ranked"].merge(patients[["topic", "sex", "age_band"]], on="topic")
    methods = [m for m in NAMES if m in set(scores["method"])]

    sizes = pd.concat([patients.groupby("sex").size().rename("patients").rename_axis("group").reset_index(),
                       patients.groupby("age_band").size().rename("patients").rename_axis("group").reset_index()])
    rows = []
    for method in methods:
        for column in ("sex", "age_band"):
            for group, g in scores[scores["method"] == method].groupby(column):
                row = {"method": NAMES[method], "group": group, "patients": len(g)}
                for measure in ("eligible", "excluded", "ndcg"):
                    mean, low, high = mean_range(g.sort_values("topic")[measure], boot["draws"], boot["seed"])
                    row.update({measure: mean, f"{measure}_low": low, f"{measure}_high": high})
                rows.append(row)
    by_group = pd.DataFrame(rows)
    by_group.to_csv(os.path.join(RESULTS, "groups.csv"), index=False)

    rows = []
    for method in methods:
        mine = scores[scores["method"] == method].sort_values("topic")
        for column, a, b in GAPS:
            row = {"method": NAMES[method], "gap": f"{a} minus {b}"}
            for measure in ("eligible", "ndcg"):
                gap, low, high = gap_between_groups(mine[mine[column] == a][measure], mine[mine[column] == b][measure], boot["draws"], boot["seed"])
                row.update({f"{measure}_gap": gap, f"{measure}_low": low, f"{measure}_high": high})
            rows.append(row)
    gaps = pd.DataFrame(rows)
    gaps.to_csv(os.path.join(RESULTS, "group_gaps.csv"), index=False)

    # how many of the first n trials bar the patient by their own age and sex limits
    trials = load_trials()
    place = {t: i for i, t in enumerate(trials["nct_id"])}
    rankings = pd.read_csv(os.path.join(RESULTS, "rankings.csv.gz"))
    top = rankings[rankings["place"] <= n]
    rows = []
    for p in patients.itertuples():
        ok = admits(trials, float(p.age_years), p.sex)
        for method, g in top[top["topic"] == p.topic].groupby("method"):
            rows.append({"topic": p.topic, "method": method, "sex": p.sex, "age_band": p.age_band,
                         "barred": float(np.mean([not ok[place[t]] for t in g["nct_id"]]))})
    barred = pd.DataFrame(rows)
    rows = []
    for method in methods:
        mine = barred[barred["method"] == method]
        row = {"method": NAMES[method], "all patients": mine["barred"].mean()}
        for column in ("age_band", "sex"):
            for group, g in mine.groupby(column):
                row[group] = g["barred"].mean()
        row["patients with a barred trial in the first 10"] = int((mine["barred"] > 0).sum())
        rows.append(row)
    barred_table = pd.DataFrame(rows)
    barred_table.to_csv(os.path.join(RESULTS, "groups_barred.csv"), index=False)

    labels = load_labels()
    check = rule_against_labels(trials, patients, labels)
    by_label = check.groupby("label", sort=False)[["pairs", "barred"]].sum().reset_index()
    by_label["barred_pct"] = 100 * by_label["barred"] / by_label["pairs"]
    by_band = check.groupby("age_band")[["pairs", "barred"]].sum().reset_index()
    by_band["barred_pct"] = 100 * by_band["barred"] / by_band["pairs"]
    by_label.to_csv(os.path.join(RESULTS, "rule_against_labels.csv"), index=False)
    by_band.to_csv(os.path.join(RESULTS, "rule_by_age_band.csv"), index=False)

    notes = load_patients().merge(patients[["topic", "age_years", "sex"]], on="topic").set_index("topic", drop=False)
    twins = label_agreement(near_twins(notes), labels)
    who = lambda t: f"{notes.loc[t, 'sex'].lower()}, {notes.loc[t, 'age_years']:.0f}" if notes.loc[t, "age_years"] >= 1 else f"{notes.loc[t, 'sex'].lower()}, under 1"
    twins.insert(1, "who", [" and ".join(who(int(t)) for t in pair.split(" and ")) for pair in twins["patients"]])
    twins["same_label_pct"] = 100 * twins["same_label"] / twins["trials_judged_for_both"]
    twins.to_csv(os.path.join(RESULTS, "label_agreement.csv"), index=False)
    total = twins[["trials_judged_for_both", "same_label", "relevant_for_either", "same_label_among_those"]].sum()

    write("groups.md", [
        "# Patient-to-trial matching: by sex and by age band",
        f"The first {n} trials of each patient's list. A range is a 95% range from resampling the patients of that group. "
        "The groups are small, so the ranges are wide.",
        "## The groups", md_table(sizes),
        "## Scores by group", "Eligible and excluded are shares of the first 10. NDCG is the benchmark's own measure.", md_table(by_group),
        "## Gaps between groups",
        "The mean of the first group minus the mean of the second. A range that spans zero means the gap could be chance.", md_table(gaps),
        f"## Trials in the first {n} that bar the patient by age or sex",
        "The share of the first 10 trials whose own age and sex limits do not let this patient in. After the rule it is zero by construction.",
        md_table(barred_table),
        "## The rule against the expert labels",
        "Every judged pair of patient and trial. If the rule were wrong often, it would bar many pairs the experts called eligible.",
        md_table(by_label, digits=1), "The same pairs by the patient's age band:", md_table(by_band, digits=1),
        "## How steady are the labels?",
        "The benchmark holds pairs of patients whose notes are nearly the same: one case written twice, with another age or another detail. "
        "Where one trial was judged for both patients of a pair, did it get the same label? The two patients are not identical, so part of a "
        "difference is real. The rest is experts disagreeing, and no ranking can be scored more finely than that.",
        md_table(twins, digits=1),
        f"Over all pairs: {int(total['trials_judged_for_both']):,} trials judged for both, {int(total['same_label']):,} with the same label "
        f"({100 * total['same_label'] / total['trials_judged_for_both']:.0f}%). Leaving out the trials that are not relevant for either patient: "
        f"{int(total['same_label_among_those']):,} of {int(total['relevant_for_either']):,} ({100 * total['same_label_among_those'] / total['relevant_for_either']:.0f}%)."])


if __name__ == "__main__":
    main()
