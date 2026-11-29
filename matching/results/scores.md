# Patient-to-trial matching: the scores

75 patients, 26,162 trials, 35,832 expert labels. Every column but the last two is about the first 10 trials of a patient's list, as a share of 10. A range is a 95% range from resampling the patients.

## The first 10 trials, as ranked

A trial no expert judged for this patient counts as not relevant.

| method | eligible | eligible_low | eligible_high | excluded | not_relevant | unjudged | ndcg | ndcg_low | ndcg_high | recall | first |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | 0.256 | 0.199 | 0.316 | 0.361 | 0.347 | 0.036 | 0.449 | 0.391 | 0.508 | 0.255 | 0.449 |
| Embeddings | 0.267 | 0.216 | 0.319 | 0.309 | 0.191 | 0.233 | 0.439 | 0.391 | 0.487 | 0.262 | 0.496 |
| Keyword and embeddings merged | 0.284 | 0.233 | 0.336 | 0.393 | 0.256 | 0.067 | 0.493 | 0.445 | 0.538 | 0.297 | 0.474 |
| Merged, with the age and sex rule | 0.344 | 0.287 | 0.401 | 0.347 | 0.248 | 0.061 | 0.530 | 0.480 | 0.579 | 0.342 | 0.548 |
| Merged, rule, then the reranker | 0.293 | 0.240 | 0.349 | 0.259 | 0.264 | 0.184 | 0.432 | 0.375 | 0.489 | 0.342 | 0.483 |

## The first 10 trials, judged trials only

The same lists with the unjudged trials taken out first. It shows how much the table above leans on counting them as not relevant.

| method | eligible | eligible_low | eligible_high | excluded | not_relevant | unjudged | ndcg | ndcg_low | ndcg_high | recall | first |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | 0.265 | 0.207 | 0.327 | 0.367 | 0.368 | 0.000 | 0.459 | 0.400 | 0.518 | 0.255 | 0.452 |
| Embeddings | 0.337 | 0.280 | 0.395 | 0.393 | 0.269 | 0.000 | 0.548 | 0.499 | 0.596 | 0.262 | 0.557 |
| Keyword and embeddings merged | 0.300 | 0.248 | 0.353 | 0.416 | 0.284 | 0.000 | 0.515 | 0.468 | 0.561 | 0.297 | 0.479 |
| Merged, with the age and sex rule | 0.359 | 0.301 | 0.417 | 0.372 | 0.269 | 0.000 | 0.552 | 0.502 | 0.600 | 0.342 | 0.553 |
| Merged, rule, then the reranker | 0.351 | 0.295 | 0.409 | 0.317 | 0.332 | 0.000 | 0.512 | 0.456 | 0.569 | 0.342 | 0.530 |

## How many of the first 10 places hold a trial no expert judged

The labels came from trials that the track's own systems found. A method that finds other trials gets no credit for them.

| method | places_with_an_unjudged_trial | of_places |
|---|---|---|
| Keyword search (BM25) | 27 | 750 |
| Embeddings | 175 | 750 |
| Keyword and embeddings merged | 50 | 750 |
| Merged, with the age and sex rule | 46 | 750 |
| Merged, rule, then the reranker | 138 | 750 |

## Step by step, patient by patient

The gain is the mean change for one patient, with its range. Eligible and excluded are shares of the first 10: 0.100 is one trial more in ten. For excluded, below zero is better.

| step | eligible_gain | eligible_low | eligible_high | patients_better | patients_worse | patients_same | excluded_gain | excluded_low | excluded_high | ndcg_gain | ndcg_low | ndcg_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embeddings against Keyword search (BM25) | 0.011 | -0.037 | 0.059 | 32 | 26 | 17 | -0.052 | -0.101 | -0.003 | -0.011 | -0.069 | 0.047 |
| Keyword and embeddings merged against Keyword search (BM25) | 0.028 | -0.011 | 0.065 | 33 | 16 | 26 | 0.032 | -0.009 | 0.075 | 0.043 | 0.003 | 0.084 |
| Merged, with the age and sex rule against Keyword and embeddings merged | 0.060 | 0.033 | 0.093 | 24 | 0 | 51 | -0.047 | -0.079 | -0.019 | 0.037 | 0.020 | 0.058 |
| Merged, with the age and sex rule against Keyword search (BM25) | 0.088 | 0.037 | 0.139 | 41 | 13 | 21 | -0.015 | -0.067 | 0.037 | 0.081 | 0.034 | 0.127 |
| Merged, rule, then the reranker against Merged, with the age and sex rule | -0.051 | -0.101 | 0.001 | 21 | 35 | 19 | -0.088 | -0.127 | -0.051 | -0.098 | -0.148 | -0.050 |
| Merged, rule, then the reranker against Keyword search (BM25) | 0.037 | -0.024 | 0.100 | 29 | 31 | 15 | -0.103 | -0.163 | -0.045 | -0.018 | -0.083 | 0.048 |

## Step by step, judged trials only

The same steps with the unjudged trials taken out of every list first.

| step | eligible_gain | eligible_low | eligible_high | patients_better | patients_worse | patients_same | excluded_gain | excluded_low | excluded_high | ndcg_gain | ndcg_low | ndcg_high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embeddings against Keyword search (BM25) | 0.072 | 0.021 | 0.123 | 38 | 20 | 17 | 0.027 | -0.023 | 0.077 | 0.089 | 0.030 | 0.146 |
| Keyword and embeddings merged against Keyword search (BM25) | 0.035 | -0.003 | 0.073 | 34 | 18 | 23 | 0.049 | 0.011 | 0.089 | 0.056 | 0.016 | 0.095 |
| Merged, with the age and sex rule against Keyword and embeddings merged | 0.059 | 0.032 | 0.092 | 23 | 0 | 52 | -0.044 | -0.079 | -0.013 | 0.037 | 0.020 | 0.056 |
| Merged, with the age and sex rule against Keyword search (BM25) | 0.093 | 0.045 | 0.145 | 41 | 15 | 19 | 0.005 | -0.045 | 0.055 | 0.093 | 0.048 | 0.138 |
| Merged, rule, then the reranker against Merged, with the age and sex rule | -0.008 | -0.053 | 0.037 | 25 | 30 | 20 | -0.055 | -0.093 | -0.017 | -0.040 | -0.085 | 0.004 |
| Merged, rule, then the reranker against Keyword search (BM25) | 0.085 | 0.029 | 0.144 | 35 | 22 | 18 | -0.049 | -0.111 | 0.011 | 0.053 | -0.006 | 0.112 |
