"""Step 3. Score every ranking against the expert labels, at a fixed list length.

    python matching/03_score.py                 the full run of step 2
    python matching/03_score.py --keyword       the keyword-only run of step 2

Reads results/rankings.csv.gz and writes results/scores.md, with its tables as CSV and results/per_patient.csv.
Every number is a mean over the 75 patients, and its range comes from resampling those 75 patients.
"""
import argparse
import os

import numpy as np
import pandas as pd

from matchlib import RESULTS, judged_only, load_labels, md_table, mean_range, score_list, settings, write

NAMES = {"keyword": "Keyword search (BM25)", "dense": "Embeddings", "hybrid": "Keyword and embeddings merged",
         "rule": "Merged, with the age and sex rule", "reranked": "Merged, rule, then the reranker"}
STEPS = [("dense", "keyword"), ("hybrid", "keyword"), ("rule", "hybrid"), ("rule", "keyword"), ("reranked", "rule"), ("reranked", "keyword")]
MEASURES = ["eligible", "excluded", "not_relevant", "unjudged", "ndcg", "recall", "first"]


def per_patient(rankings, labels, n, deep):
    """One row for each patient, method and way of counting ('as ranked' or 'judged only')."""
    by_topic = {t: dict(zip(g["nct_id"], g["label"])) for t, g in labels.groupby("topic")}
    rows = []
    for (topic, method), g in rankings.groupby(["topic", "method"], sort=False):
        ranked = list(g.sort_values("place")["nct_id"])
        for counted, the_list in (("as ranked", ranked), ("judged only", judged_only(ranked, by_topic[topic]))):
            rows.append({"topic": topic, "method": method, "counted": counted, **score_list(the_list, by_topic[topic], n, deep)})
    return pd.DataFrame(rows)


def overall(scores, counted, boot):
    rows = []
    for method in [m for m in NAMES if m in set(scores["method"])]:
        g = scores[(scores["method"] == method) & (scores["counted"] == counted)].sort_values("topic")
        row = {"method": NAMES[method]}
        for measure in MEASURES:
            mean, low, high = mean_range(g[measure], boot["draws"], boot["seed"])
            row[measure] = mean
            if measure in ("eligible", "ndcg"):
                row[f"{measure}_low"], row[f"{measure}_high"] = low, high
        rows.append(row)
    return pd.DataFrame(rows)


def steps(scores, boot, counted="as ranked"):
    """Each step against the one before it, patient by patient."""
    present, rows = set(scores["method"]), []
    table = scores[scores["counted"] == counted].set_index(["method", "topic"])
    for new, old in STEPS:
        if new not in present or old not in present:
            continue
        row = {"step": f"{NAMES[new]} against {NAMES[old]}"}
        for measure in ("eligible", "excluded", "ndcg"):
            gain = (table.loc[new, measure] - table.loc[old, measure]).sort_index().to_numpy()
            mean, low, high = mean_range(gain, boot["draws"], boot["seed"])
            row.update({f"{measure}_gain": mean, f"{measure}_low": low, f"{measure}_high": high})
            if measure == "eligible":
                row.update({"patients_better": int((gain > 1e-12).sum()), "patients_worse": int((gain < -1e-12).sum()),
                            "patients_same": int((np.abs(gain) <= 1e-12).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyword", action="store_true", help="score the keyword-only run")
    args = parser.parse_args()
    s = settings()
    n, deep, boot = s["list_length"], s["candidates"], s["bootstrap"]
    suffix = "_keyword" if args.keyword else ""
    rankings = pd.read_csv(os.path.join(RESULTS, f"rankings{suffix}.csv.gz"))
    labels = load_labels()
    scores = per_patient(rankings, labels, n, deep)
    scores.to_csv(os.path.join(RESULTS, f"per_patient{suffix}.csv"), index=False)
    ranked, judged = overall(scores, "as ranked", boot), overall(scores, "judged only", boot)
    ranked.to_csv(os.path.join(RESULTS, f"scores_overall{suffix}.csv"), index=False)
    judged.to_csv(os.path.join(RESULTS, f"scores_judged_only{suffix}.csv"), index=False)
    parts = ["# Patient-to-trial matching: the scores",
             f"{scores['topic'].nunique()} patients, {labels['nct_id'].nunique():,} trials, {len(labels):,} expert labels. Every column but the last "
             f"two is about the first {n} trials of a patient's list, as a share of {n}. A range is a 95% range from resampling the patients.",
             f"## The first {n} trials, as ranked", "A trial no expert judged for this patient counts as not relevant.", md_table(ranked),
             f"## The first {n} trials, judged trials only",
             "The same lists with the unjudged trials taken out first. It shows how much the table above leans on counting them as not relevant.",
             md_table(judged)]
    places = scores[scores["counted"] == "as ranked"].groupby("method", sort=False)["unjudged"].agg(lambda u: int(round(u.sum() * n)))
    unjudged = pd.DataFrame({"method": [NAMES[m] for m in places.index], "places_with_an_unjudged_trial": places.to_numpy(),
                             "of_places": scores["topic"].nunique() * n})
    unjudged.to_csv(os.path.join(RESULTS, f"scores_unjudged{suffix}.csv"), index=False)
    parts += [f"## How many of the first {n} places hold a trial no expert judged",
              "The labels came from trials that the track's own systems found. A method that finds other trials gets no credit for them.",
              md_table(unjudged)]
    gains, gains_judged = steps(scores, boot), steps(scores, boot, "judged only")
    if len(gains):
        gains.to_csv(os.path.join(RESULTS, f"scores_steps{suffix}.csv"), index=False)
        gains_judged.to_csv(os.path.join(RESULTS, f"scores_steps_judged_only{suffix}.csv"), index=False)
        parts += ["## Step by step, patient by patient",
                  f"The gain is the mean change for one patient, with its range. Eligible and excluded are shares of the first {n}: "
                  "0.100 is one trial more in ten. For excluded, below zero is better.", md_table(gains),
                  "## Step by step, judged trials only", "The same steps with the unjudged trials taken out of every list first.", md_table(gains_judged)]
    write(f"scores{suffix}.md", parts)


if __name__ == "__main__":
    main()
