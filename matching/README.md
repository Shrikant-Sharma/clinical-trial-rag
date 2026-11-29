# Patient-to-trial matching

Part of the Clinical Trial Intelligence System. The app answers questions about trial records. This part asks the question a recruiter asks: **given one patient, which trials should be looked at first?**

It ranks trials for a written patient description and scores the ranking against expert labels, on a public benchmark: the TREC 2021 Clinical Trials track. 75 patient descriptions, 35,832 labels, 26,162 trials. For each patient and trial an expert said: eligible, excluded (the right condition, but a criterion rules the patient out), or not relevant.

## Status

The numbers below are from the reference run of November 25, 2026: Python 3.12 on Linux with 2 CPU cores. It was run in full twice, the second time from a fresh unzip of the zip, and every result file was identical. It was built with Claude as the coding assistant. No language model is called, nothing is trained, and nothing needs a key, an account or money. It is not part of the app.

My own run: November 29, 2026, on Windows 11 with 16 CPU threads and Python 3.13.13, with the same library versions as the reference. All 707 numbers in `results/compare.md` are the same as the reference run's, the model rankings included. The five rankings took 83.8 minutes: 76.4 for the trial vectors and 7.0 for the reranker. Every number below is now mine. I read the 75 lines of `data/patients.csv` against the notes first.

## What it found

1. **Keyword search alone puts more excluded trials than eligible ones in the first 10.** 2.6 eligible and 3.6 excluded, on average. It finds the right condition and cannot tell who is let in.
2. **One rule did more than either model.** Taking out the trials whose own age and sex limits bar the patient added 0.6 eligible trials to a list of 10 (0.3 to 0.9). It made no patient's list worse, and it holds however the unjudged trials are counted.
3. **Keyword search and embeddings merged, with the rule, is the best list here.** 3.4 eligible trials in the first 10 against 2.6 for keyword search: 0.9 more (0.4 to 1.4), better for 41 patients and worse for 13.
4. **Whether embeddings beat keyword search depends on how the unjudged trials are counted.** Embeddings put a trial no expert judged in 175 of the 750 first-10 places, keyword search in 27. Counted as misses, the two tie: +0.1 (-0.4 to +0.6). Taken out, embeddings win: +0.7 (+0.2 to +1.2). These labels cannot say which is right.
5. **The reranker did not earn its place.** It was trained on web search questions, not on eligibility. It found no more eligible trials: -0.5 (-1.0 to 0.0) as ranked and -0.1 (-0.5 to +0.4) on judged trials only. It did take excluded trials out of the first 10: 0.9 fewer as ranked, and a little over 0.5 fewer on judged trials only.
6. **Children were served worst by keyword search, and the rule closed the gap.** For a child, 6.3 of the first 10 keyword results were trials that do not take children. Children got 1.5 eligible trials against 2.9 for adults: a gap of -1.4 (-2.5 to -0.2). With the rule it is 4.2 against 3.4: +0.8 (-0.9 to +2.5).
7. **The rule and the experts disagree 69 times in 5,570.** That is how many pairs the experts called eligible although the trial's own age or sex limit bars the patient: 1.2%.
8. **The labels are soft.** On ten pairs of near-identical patients, a trial judged for both got the same label 72% of the time. Small differences between rankings are inside that noise.

**Five ways to rank: the first 10 trials of a patient's list**

Means over the 75 patients. Eligible, excluded, not relevant and not judged are numbers of trials in the first 10, and they add up to 10. The 95% range comes from resampling the patients.

| Ranking | Eligible | Excluded | Not relevant | Not judged | NDCG at 10 | Found in 100 | First eligible |
|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | 2.56 (1.99 to 3.16) | 3.61 | 3.47 | 0.36 | 0.449 (0.391 to 0.508) | 25.5% | 0.449 |
| Embeddings | 2.67 (2.16 to 3.19) | 3.09 | 1.91 | 2.33 | 0.439 (0.391 to 0.487) | 26.2% | 0.496 |
| Keyword and embeddings merged | 2.84 (2.33 to 3.36) | 3.93 | 2.56 | 0.67 | 0.493 (0.445 to 0.538) | 29.7% | 0.474 |
| Merged, with the age and sex rule | 3.44 (2.87 to 4.01) | 3.47 | 2.48 | 0.61 | 0.530 (0.480 to 0.579) | 34.2% | 0.548 |
| Merged, rule, then the reranker | 2.93 (2.40 to 3.49) | 2.59 | 2.64 | 1.84 | 0.432 (0.375 to 0.489) | 34.2% | 0.483 |

NDCG at 10 is the benchmark's own measure: an eligible trial counts 2, an excluded one 1, and a place lower in the list counts less. "Found in 100" is the share of all the patient's eligible trials that are in the first 100. "First eligible" is 1 over the place of the first eligible trial.

**Step by step, patient by patient**

Each row sets one ranking against another on the same patients. The gain is in trials per list of 10, with its 95% range. It is shown twice: with an unjudged trial counted as not relevant (as ranked), and with the unjudged trials taken out of every list first (judged only). For excluded, below zero is better.

| Step | Eligible, as ranked | Patients better / worse / same | Excluded, as ranked | Eligible, judged only | Excluded, judged only |
|---|---|---|---|---|---|
| Embeddings against Keyword search (BM25) | +0.11 (-0.37 to +0.59) | 32 / 26 / 17 | -0.52 (-1.01 to -0.03) | +0.72 (+0.21 to +1.23) | +0.27 (-0.23 to +0.77) |
| Keyword and embeddings merged against Keyword search (BM25) | +0.28 (-0.11 to +0.65) | 33 / 16 / 26 | +0.32 (-0.09 to +0.75) | +0.35 (-0.03 to +0.73) | +0.49 (+0.11 to +0.89) |
| Merged, with the age and sex rule against Keyword and embeddings merged | +0.60 (+0.33 to +0.93) | 24 / 0 / 51 | -0.47 (-0.79 to -0.19) | +0.59 (+0.32 to +0.92) | -0.44 (-0.79 to -0.13) |
| Merged, with the age and sex rule against Keyword search (BM25) | +0.88 (+0.37 to +1.39) | 41 / 13 / 21 | -0.15 (-0.67 to +0.37) | +0.93 (+0.45 to +1.45) | +0.05 (-0.45 to +0.55) |
| Merged, rule, then the reranker against Merged, with the age and sex rule | -0.51 (-1.01 to +0.01) | 21 / 35 / 19 | -0.88 (-1.27 to -0.51) | -0.08 (-0.53 to +0.37) | -0.55 (-0.93 to -0.17) |
| Merged, rule, then the reranker against Keyword search (BM25) | +0.37 (-0.24 to +1.00) | 29 / 31 / 15 | -1.03 (-1.63 to -0.45) | +0.85 (+0.29 to +1.44) | -0.49 (-1.11 to +0.11) |

**The same lists with the unjudged trials taken out**

A trial no expert judged for a patient is counted as not relevant in the first table. Here it is removed first. The order of the rankings changes, so the first table leans on that assumption. The labels came from the trials the track's own systems found, and a method that finds other trials gets no credit for them.

| Ranking | Places with an unjudged trial, of 750 | Eligible | Excluded | Not relevant | NDCG at 10 |
|---|---|---|---|---|---|
| Keyword search (BM25) | 27 | 2.65 (2.07 to 3.27) | 3.67 | 3.68 | 0.459 |
| Embeddings | 175 | 3.37 (2.80 to 3.95) | 3.93 | 2.69 | 0.548 |
| Keyword and embeddings merged | 50 | 3.00 (2.48 to 3.53) | 4.16 | 2.84 | 0.515 |
| Merged, with the age and sex rule | 46 | 3.59 (3.01 to 4.17) | 3.72 | 2.69 | 0.552 |
| Merged, rule, then the reranker | 138 | 3.51 (2.95 to 4.09) | 3.17 | 3.32 | 0.512 |

**By sex and by age band**

Eligible trials in the first 10, as ranked, with a 95% range. The number of patients is in brackets. The groups are small, so the ranges are wide.

| Ranking | Female (37) | Male (38) | Child (11) | Adult (56) | Older adult (8) |
|---|---|---|---|---|---|
| Keyword search (BM25) | 2.27 (1.59 to 3.00) | 2.84 (2.00 to 3.76) | 1.45 (0.64 to 2.45) | 2.88 (2.18 to 3.59) | 1.88 (0.50 to 3.38) |
| Embeddings | 2.35 (1.70 to 3.08) | 2.97 (2.26 to 3.74) | 2.55 (1.45 to 3.82) | 2.86 (2.25 to 3.48) | 1.50 (0.50 to 2.62) |
| Keyword and embeddings merged | 2.38 (1.78 to 3.03) | 3.29 (2.53 to 4.08) | 2.45 (1.45 to 3.45) | 3.04 (2.43 to 3.66) | 2.00 (0.88 to 3.25) |
| Merged, with the age and sex rule | 3.30 (2.54 to 4.14) | 3.58 (2.79 to 4.39) | 4.18 (2.64 to 5.73) | 3.38 (2.73 to 4.04) | 2.88 (1.25 to 4.62) |
| Merged, rule, then the reranker | 3.11 (2.30 to 4.00) | 2.76 (2.08 to 3.47) | 3.64 (1.91 to 5.55) | 2.96 (2.39 to 3.57) | 1.75 (0.62 to 2.88) |

**Gaps between groups**

The mean of the first group minus the mean of the second, in eligible trials per list of 10. A range that spans zero means the gap could be chance.

| Ranking | Female minus male | Child minus adult | Older adult minus adult |
|---|---|---|---|
| Keyword search (BM25) | -0.57 (-1.73 to +0.59) | -1.42 (-2.54 to -0.23) | -1.00 (-2.52 to +0.64) |
| Embeddings | -0.62 (-1.62 to +0.42) | -0.31 (-1.60 to +1.12) | -1.36 (-2.52 to -0.09) |
| Keyword and embeddings merged | -0.91 (-1.86 to +0.09) | -0.58 (-1.73 to +0.60) | -1.04 (-2.32 to +0.34) |
| Merged, with the age and sex rule | -0.28 (-1.40 to +0.87) | +0.81 (-0.85 to +2.50) | -0.50 (-2.25 to +1.30) |
| Merged, rule, then the reranker | +0.34 (-0.76 to +1.44) | +0.67 (-1.16 to +2.64) | -1.21 (-2.48 to +0.07) |

**Trials in the first 10 that bar the patient by age or sex**

Before the rule: how many of the first 10 trials have age or sex limits that do not let this patient in. After the rule it is none, by construction.

| Ranking | All patients | Child | Adult | Older adult | Female | Male | Patients with at least one |
|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | 2.31 | 6.27 | 1.57 | 2.00 | 2.84 | 1.79 | 51 |
| Embeddings | 1.47 | 4.27 | 0.86 | 1.88 | 1.86 | 1.08 | 48 |
| Keyword and embeddings merged | 1.71 | 4.91 | 1.04 | 2.00 | 2.16 | 1.26 | 46 |

**The rule against the expert labels**

Every judged pair of patient and trial: how many the rule would bar.

| Expert label | Pairs | Barred by the rule | Share |
|---|---|---|---|
| Eligible | 5,570 | 69 | 1.2% |
| Excluded | 6,019 | 1,055 | 17.5% |
| Not relevant | 24,243 | 4,043 | 16.7% |

| Patient's age band | Pairs | Barred by the rule | Share |
|---|---|---|---|
| Adult | 27,214 | 2,650 | 9.7% |
| Child | 4,744 | 2,006 | 42.3% |
| Older adult | 3,874 | 511 | 13.2% |

**How steady are the labels?**

The benchmark holds ten pairs of patients whose notes are nearly the same: one case written twice, with another age or another detail. Where one trial was judged for both patients of a pair, did it get the same label? The two patients are not identical, so part of a difference is real. The rest is experts disagreeing, and no ranking can be scored more finely than that.

| Patients | Who | Trials judged for both | Same label | Share |
|---|---|---|---|---|
| 24 and 60 | male, 55 and male, 63 | 163 | 121 | 74% |
| 26 and 63 | female, 45 and female, 54 | 195 | 145 | 74% |
| 27 and 64 | male, 53 and male, 55 | 251 | 135 | 54% |
| 33 and 69 | female, 42 and female, 67 | 205 | 122 | 60% |
| 34 and 70 | female, 47 and female, 46 | 215 | 160 | 74% |
| 36 and 71 | female, 32 and female, 34 | 277 | 174 | 63% |
| 38 and 72 | female, 35 and female, 16 | 136 | 94 | 69% |
| 39 and 73 | female, under 1 and female, under 1 | 278 | 240 | 86% |
| 40 and 74 | male, 60 and male, 53 | 251 | 248 | 99% |
| 41 and 75 | male, 57 and male, 55 | 265 | 179 | 68% |
| All ten pairs |  | 2,236 | 1,618 | 72% |

Leaving out the trials that are not relevant for either patient of a pair: 342 of 960 got the same label (36%).

## How it works

| Step | File | What it gives |
|---|---|---|
| 0 | `00_get_data.py` | Checks the three stored files. With `--rebuild` it builds the trials file again from the source, a 1.8 GB download |
| 1 | `01_patients.py` | Age and sex for each patient, read from the note by rules, and checked against the stored table |
| 2 | `02_rank.py` | Five rankings for every patient. The first run computes one vector for each of the 26,162 trials |
| 3 | `03_score.py` | The scores at a list length of 10, with ranges, step-by-step gains, and the judged-only table |
| 4 | `04_groups.py` | The scores by sex and age band, the gaps, the barred trials, the rule against the labels, and the label check |
| 5 | `05_compare.py` | My run beside the reference run in `reference/`, number by number |
| | `matchlib.py` | The data, the texts, keyword search, fusion, the age and sex rule, the scores. No model |
| | `models.py` | The two models and their cache |
| | `tests/test_matching.py` | 40 offline checks: no model and no network |
| | `.github/workflows/matching.yml` | On every change to `matching/`: the 40 checks, then the keyword search again from scratch against its stored numbers |
| | `DECISIONS.md` | The open decision, the built-in choices and the lessons |

## The five rankings

**Keyword search (BM25).** Scores a trial by the words it shares with the note. A rare word counts more, a repeated word counts less each time, and a long record is not favoured. It reads everything in the record. No model.

**Embeddings.** A model turns the note into one vector and each trial into one vector, and trials are ranked by how closely the vectors point the same way. It finds by meaning, not by shared words. The model is `pritamdeka/S-PubMedBert-MS-MARCO`, the one the app uses. It reads the first 350 tokens of a trial: the title, the conditions, the start of the summary, then the eligibility criteria.

**Keyword and embeddings merged.** Reciprocal rank fusion: a trial gets 1 over 60 plus its place in each of the two lists, and the sums are sorted. Only places are used, so the two kinds of score never have to be on one scale.

**Merged, with the age and sex rule.** Before merging, every trial whose own age and sex limits bar this patient is taken out. The limits are fields of the registry record. The patient's age and sex come from the note.

**Merged, rule, then the reranker.** The first 100 trials of the list above are put in a new order by a cross-encoder, `cross-encoder/ms-marco-MiniLM-L-6-v2`, the one the app uses. It reads the note and the trial together, 512 tokens at most.

Nothing was tuned. BM25, the fusion constant and both models run on their usual settings, because the 75 patients are the test and there is no second set to tune on.

## Run it

In PowerShell, from the repository's root, in the project's own `.venv`. The add-on uses the packages the app already has. It adds one, for the checks.

```powershell
pip install -r matching/requirements.txt
python -m pytest matching/tests -q
python matching/00_get_data.py
python matching/01_patients.py
python matching/02_rank.py
python matching/03_score.py
python matching/04_groups.py
python matching/05_compare.py
```

| Command | On the reference machine, 2 CPU cores | Writes |
|---|---|---|
| `pytest` | 4 seconds, 40 passed | |
| `00_get_data.py`, `01_patients.py` | Seconds | Nothing. They check the stored files |
| `02_rank.py` | About 94 minutes the first time: about 85 minutes for the trial vectors and about 9 minutes for the reranker. Seconds after that, from `cache/` | `results/rankings.csv.gz`, `run_info.json` |
| `03_score.py`, `04_groups.py` | Seconds | `results/scores.md`, `results/groups.md` and their tables |
| `05_compare.py` | A second | `results/compare.md` |

- The first run downloads the two models from Hugging Face if they are not on the machine yet: under 1 GB together. A machine that has run the app has them.
- `python matching/02_rank.py --stages keyword` runs the keyword search alone in a few seconds, with no model. `python matching/03_score.py --keyword` scores it, and `python matching/05_compare.py --keyword` checks it against the reference. That is what the GitHub workflow does.
- Read `data/patients.csv` against the notes once: 75 lines, ten minutes. Every group number depends on it.

## Reading the result on another machine

`05_compare.py` sets every number of a run beside the reference run.

- The keyword search, the rule and the label counts use no model. Their numbers should be the same anywhere, given the same data and code.
- The other four rankings go through two models. Their arithmetic can differ in the last digits between machines and library versions, and that can swap two trials whose scores are almost equal. One swap moves a mean by about 0.001.

## Limits

- Written patient descriptions, not patient records, and 75 of them.
- It ranks trials for a patient. It does not rank patients for a trial.
- Only the 26,162 trials that were judged for somebody are ranked, not the registry snapshot of 375,580. That is an easier task than the track's, and these scores cannot be set beside the track's.
- The labels came from the trials the track's own systems found. What a ranking finds beyond those is unjudged, so the verdict on embeddings and on the reranker depends on how unjudged trials are counted.
- Nothing was trained or tuned. The embedding model was trained for medical search and the reranker for web search. Neither was trained to read eligibility criteria.
- The embedding model reads 350 tokens of a trial and the reranker 512 for note and trial together. About 45% of the trial texts are cut short for the embedding model.
- The rule reads two fields, age and sex. Every other criterion, such as a lab value or an earlier treatment, is left to the ranking.
- The patient's age and sex come from rules on the note. The stored table was read against all 75 notes.
- The groups are small: 11 children and 8 older adults. Fifteen gaps were looked at, so one could exclude zero by chance alone.
- Ten pairs of patients are near-twins, so the 75 are not fully separate cases and the ranges are somewhat too narrow.
- No language model reads the criteria. That is the natural next step, and it is not built.
- It is not part of the app, and no schedule runs it.
- An independent project on public data, presented on its own, and never described as work done for an employer.

## Source and credit

- The patient descriptions and the labels are the public files of the TREC 2021 Clinical Trials track, from trec.nist.gov.
- The trial records are ClinicalTrials.gov records, courtesy of the U.S. National Library of Medicine, as they stood in the snapshot of April 27, 2021 that the track distributed. They are not the current records: an entry may have changed since. Only the fields listed in `00_get_data.py` are kept.
- Neither NLM nor NIST has endorsed this project.
