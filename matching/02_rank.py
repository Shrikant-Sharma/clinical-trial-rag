"""Step 2. Rank trials for every patient, five ways.

    python matching/02_rank.py                     every stage. The first run computes one vector for each trial
    python matching/02_rank.py --stages keyword    the keyword search only: no model, a few seconds

keyword   BM25 over everything a trial record says
dense     the embedding model: the note's vector against one vector for each trial
hybrid    the keyword and the dense ranking merged by place (reciprocal rank fusion)
rule      hybrid, after the trials whose own age and sex limits bar this patient are taken out
reranked  the first 100 of rule, put in a new order by a cross-encoder that reads note and trial together

Writes results/rankings.csv.gz (the first 100 trials of every patient and method) and results/run_info.json.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd

from matchlib import (PATIENTS, RESULTS, Keyword, admits, best_first, fuse, keyword_text, load_patients, load_trials, model_text, settings,
                      today)

METHODS = ["keyword", "dense", "hybrid", "rule", "reranked"]


def rank_all(trials, patients, s, stages=("keyword", "models"), log=print):
    """{method: {topic: positions of trials, best first}} and a dictionary of what was done."""
    records = trials.to_dict("records")
    info, out = {"seconds": {}}, {m: {} for m in METHODS}
    started = time.time()
    keyword = Keyword([keyword_text(r) for r in records], **s["bm25"])
    keyword_scores = {p.topic: keyword.scores(p.note) for p in patients.itertuples()}
    info["seconds"]["keyword"] = round(time.time() - started, 1)
    info["words_in_the_index"] = len(keyword.vocab)
    for p in patients.itertuples():
        out["keyword"][p.topic] = best_first(keyword_scores[p.topic])
    if "models" not in stages:
        return {"keyword": out["keyword"]}, info

    import models

    texts = [model_text(r) for r in records]
    started = time.time()
    trial_vectors, made = models.embed(texts, s["embedding_model"], s["embedding_max_tokens"], name="trials", log=log)
    note_vectors, _ = models.embed(list(patients["note"]), s["embedding_model"], s["embedding_max_tokens"], name="notes", log=log)
    info["seconds"]["dense"] = round(time.time() - started, 1)
    info["trial_vectors"] = made
    dense_scores = note_vectors @ trial_vectors.T                                    # patients by trials
    pairs, shortlist = [], {}
    for i, p in enumerate(patients.itertuples()):
        age = None if pd.isna(p.age_years) else float(p.age_years)
        allowed = admits(trials, age, p.sex if isinstance(p.sex, str) else None)
        out["dense"][p.topic] = best_first(dense_scores[i])
        out["hybrid"][p.topic] = fuse([out["keyword"][p.topic], out["dense"][p.topic]], s["rrf_k"], s["fusion_depth"])
        out["rule"][p.topic] = fuse([best_first(keyword_scores[p.topic], allowed), best_first(dense_scores[i], allowed)], s["rrf_k"], s["fusion_depth"])
        shortlist[p.topic] = out["rule"][p.topic][:s["candidates"]]
        pairs += [(p.note, texts[j]) for j in shortlist[p.topic]]
    started = time.time()
    scores, made = models.rerank(pairs, s["reranker_model"], s["reranker_max_tokens"], name="reranker", log=log)
    info["seconds"]["reranker"] = round(time.time() - started, 1)
    info["reranker"] = made
    at = 0
    for p in patients.itertuples():
        mine = scores[at:at + len(shortlist[p.topic])]
        at += len(shortlist[p.topic])
        out["reranked"][p.topic] = shortlist[p.topic][best_first(mine)]
    return out, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", choices=["keyword", "all"], default="all")
    args = parser.parse_args()
    s = settings()
    trials = load_trials()
    patients = load_patients().merge(pd.read_csv(PATIENTS)[["topic", "age_years", "sex", "age_band"]], on="topic")
    print(f"{len(trials):,} trials, {len(patients)} patients")
    started = time.time()
    ranked, info = rank_all(trials, patients, s, ("keyword",) if args.stages == "keyword" else ("keyword", "models"))
    ids = trials["nct_id"].to_numpy()
    rows = [(topic, method, place, ids[j]) for method, by_topic in ranked.items() for topic, order in by_topic.items()
            for place, j in enumerate(order[:s["candidates"]], start=1)]
    os.makedirs(RESULTS, exist_ok=True)
    name = "rankings.csv.gz" if args.stages == "all" else "rankings_keyword.csv.gz"
    pd.DataFrame(rows, columns=["topic", "method", "place", "nct_id"]).to_csv(os.path.join(RESULTS, name), index=False)
    versions = {}
    for package in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "sentence_transformers"):
        try:
            versions[package] = __import__(package).__version__
        except Exception:                 # the keyword stage needs no model library
            versions[package] = None
    info.update({"stages": args.stages, "methods": list(ranked), "trials": int(len(trials)), "patients": int(len(patients)),
                 "minutes": round((time.time() - started) / 60, 1), "run_date": today(), "python": platform.python_version(),
                 "machine": platform.platform(), "cpu_threads": os.cpu_count(), "versions": versions})
    with open(os.path.join(RESULTS, "run_info.json" if args.stages == "all" else "run_info_keyword.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(f"{len(rows):,} places in {info['minutes']} minutes -> results/{name}")


if __name__ == "__main__":
    main()
