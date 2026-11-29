# Patient-to-trial matching: by sex and by age band

The first 10 trials of each patient's list. A range is a 95% range from resampling the patients of that group. The groups are small, so the ranges are wide.

## The groups

| group | patients |
|---|---|
| Female | 37 |
| Male | 38 |
| adult | 56 |
| child | 11 |
| older adult | 8 |

## Scores by group

Eligible and excluded are shares of the first 10. NDCG is the benchmark's own measure.

| method | group | patients | eligible | eligible_low | eligible_high | excluded | excluded_low | excluded_high | ndcg | ndcg_low | ndcg_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | Female | 37 | 0.227 | 0.159 | 0.300 | 0.305 | 0.238 | 0.376 | 0.389 | 0.305 | 0.474 |
| Keyword search (BM25) | Male | 38 | 0.284 | 0.200 | 0.376 | 0.416 | 0.321 | 0.511 | 0.508 | 0.433 | 0.584 |
| Keyword search (BM25) | adult | 56 | 0.288 | 0.218 | 0.359 | 0.352 | 0.282 | 0.425 | 0.476 | 0.408 | 0.544 |
| Keyword search (BM25) | child | 11 | 0.145 | 0.064 | 0.245 | 0.373 | 0.209 | 0.536 | 0.344 | 0.201 | 0.492 |
| Keyword search (BM25) | older adult | 8 | 0.188 | 0.050 | 0.338 | 0.412 | 0.275 | 0.562 | 0.410 | 0.260 | 0.555 |
| Embeddings | Female | 37 | 0.235 | 0.170 | 0.308 | 0.292 | 0.230 | 0.357 | 0.388 | 0.323 | 0.456 |
| Embeddings | Male | 38 | 0.297 | 0.226 | 0.374 | 0.326 | 0.247 | 0.408 | 0.488 | 0.421 | 0.554 |
| Embeddings | adult | 56 | 0.286 | 0.225 | 0.348 | 0.271 | 0.216 | 0.329 | 0.434 | 0.373 | 0.494 |
| Embeddings | child | 11 | 0.255 | 0.145 | 0.382 | 0.427 | 0.264 | 0.582 | 0.499 | 0.421 | 0.575 |
| Embeddings | older adult | 8 | 0.150 | 0.050 | 0.262 | 0.412 | 0.312 | 0.500 | 0.389 | 0.290 | 0.491 |
| Keyword and embeddings merged | Female | 37 | 0.238 | 0.178 | 0.303 | 0.376 | 0.300 | 0.454 | 0.430 | 0.364 | 0.498 |
| Keyword and embeddings merged | Male | 38 | 0.329 | 0.253 | 0.408 | 0.411 | 0.324 | 0.497 | 0.554 | 0.496 | 0.610 |
| Keyword and embeddings merged | adult | 56 | 0.304 | 0.243 | 0.366 | 0.348 | 0.284 | 0.414 | 0.489 | 0.429 | 0.547 |
| Keyword and embeddings merged | child | 11 | 0.245 | 0.145 | 0.345 | 0.509 | 0.355 | 0.655 | 0.511 | 0.440 | 0.585 |
| Keyword and embeddings merged | older adult | 8 | 0.200 | 0.088 | 0.325 | 0.550 | 0.412 | 0.700 | 0.496 | 0.383 | 0.600 |
| Merged, with the age and sex rule | Female | 37 | 0.330 | 0.254 | 0.414 | 0.305 | 0.232 | 0.384 | 0.487 | 0.412 | 0.563 |
| Merged, with the age and sex rule | Male | 38 | 0.358 | 0.279 | 0.439 | 0.387 | 0.297 | 0.479 | 0.572 | 0.513 | 0.631 |
| Merged, with the age and sex rule | adult | 56 | 0.338 | 0.273 | 0.404 | 0.329 | 0.268 | 0.393 | 0.511 | 0.451 | 0.571 |
| Merged, with the age and sex rule | child | 11 | 0.418 | 0.264 | 0.573 | 0.355 | 0.173 | 0.555 | 0.631 | 0.533 | 0.732 |
| Merged, with the age and sex rule | older adult | 8 | 0.288 | 0.125 | 0.462 | 0.463 | 0.263 | 0.663 | 0.523 | 0.402 | 0.627 |
| Merged, rule, then the reranker | Female | 37 | 0.311 | 0.230 | 0.400 | 0.214 | 0.154 | 0.281 | 0.412 | 0.327 | 0.502 |
| Merged, rule, then the reranker | Male | 38 | 0.276 | 0.208 | 0.347 | 0.303 | 0.226 | 0.382 | 0.450 | 0.375 | 0.525 |
| Merged, rule, then the reranker | adult | 56 | 0.296 | 0.239 | 0.357 | 0.227 | 0.177 | 0.279 | 0.413 | 0.349 | 0.480 |
| Merged, rule, then the reranker | child | 11 | 0.364 | 0.191 | 0.555 | 0.300 | 0.136 | 0.482 | 0.527 | 0.346 | 0.696 |
| Merged, rule, then the reranker | older adult | 8 | 0.175 | 0.062 | 0.287 | 0.425 | 0.275 | 0.588 | 0.429 | 0.306 | 0.555 |

## Gaps between groups

The mean of the first group minus the mean of the second. A range that spans zero means the gap could be chance.

| method | gap | eligible_gap | eligible_low | eligible_high | ndcg_gap | ndcg_low | ndcg_high |
|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | Female minus Male | -0.057 | -0.173 | 0.059 | -0.120 | -0.235 | -0.004 |
| Keyword search (BM25) | child minus adult | -0.142 | -0.254 | -0.023 | -0.132 | -0.293 | 0.029 |
| Keyword search (BM25) | older adult minus adult | -0.100 | -0.252 | 0.064 | -0.065 | -0.230 | 0.093 |
| Embeddings | Female minus Male | -0.062 | -0.162 | 0.042 | -0.099 | -0.192 | -0.004 |
| Embeddings | child minus adult | -0.031 | -0.160 | 0.112 | 0.065 | -0.032 | 0.163 |
| Embeddings | older adult minus adult | -0.136 | -0.252 | -0.009 | -0.045 | -0.162 | 0.076 |
| Keyword and embeddings merged | Female minus Male | -0.091 | -0.186 | 0.009 | -0.123 | -0.212 | -0.034 |
| Keyword and embeddings merged | child minus adult | -0.058 | -0.173 | 0.060 | 0.022 | -0.070 | 0.115 |
| Keyword and embeddings merged | older adult minus adult | -0.104 | -0.232 | 0.034 | 0.007 | -0.120 | 0.127 |
| Merged, with the age and sex rule | Female minus Male | -0.028 | -0.140 | 0.087 | -0.085 | -0.182 | 0.012 |
| Merged, with the age and sex rule | child minus adult | 0.081 | -0.085 | 0.250 | 0.120 | 0.007 | 0.240 |
| Merged, with the age and sex rule | older adult minus adult | -0.050 | -0.225 | 0.130 | 0.012 | -0.121 | 0.131 |
| Merged, rule, then the reranker | Female minus Male | 0.034 | -0.076 | 0.144 | -0.038 | -0.152 | 0.078 |
| Merged, rule, then the reranker | child minus adult | 0.067 | -0.116 | 0.264 | 0.114 | -0.077 | 0.296 |
| Merged, rule, then the reranker | older adult minus adult | -0.121 | -0.248 | 0.007 | 0.016 | -0.124 | 0.159 |

## Trials in the first 10 that bar the patient by age or sex

The share of the first 10 trials whose own age and sex limits do not let this patient in. After the rule it is zero by construction.

| method | all patients | adult | child | older adult | Female | Male | patients with a barred trial in the first 10 |
|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | 0.231 | 0.157 | 0.627 | 0.200 | 0.284 | 0.179 | 51 |
| Embeddings | 0.147 | 0.086 | 0.427 | 0.188 | 0.186 | 0.108 | 48 |
| Keyword and embeddings merged | 0.171 | 0.104 | 0.491 | 0.200 | 0.216 | 0.126 | 46 |
| Merged, with the age and sex rule | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| Merged, rule, then the reranker | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |

## The rule against the expert labels

Every judged pair of patient and trial. If the rule were wrong often, it would bar many pairs the experts called eligible.

| label | pairs | barred | barred_pct |
|---|---|---|---|
| eligible | 5,570 | 69 | 1.2 |
| excluded | 6,019 | 1,055 | 17.5 |
| not_relevant | 24,243 | 4,043 | 16.7 |

The same pairs by the patient's age band:

| age_band | pairs | barred | barred_pct |
|---|---|---|---|
| adult | 27,214 | 2,650 | 9.7 |
| child | 4,744 | 2,006 | 42.3 |
| older adult | 3,874 | 511 | 13.2 |

## How steady are the labels?

The benchmark holds pairs of patients whose notes are nearly the same: one case written twice, with another age or another detail. Where one trial was judged for both patients of a pair, did it get the same label? The two patients are not identical, so part of a difference is real. The rest is experts disagreeing, and no ranking can be scored more finely than that.

| patients | who | trials_judged_for_both | same_label | relevant_for_either | same_label_among_those | same_label_pct |
|---|---|---|---|---|---|---|
| 24 and 60 | male, 55 and male, 63 | 163 | 121 | 91 | 49 | 74.2 |
| 26 and 63 | female, 45 and female, 54 | 195 | 145 | 63 | 13 | 74.4 |
| 27 and 64 | male, 53 and male, 55 | 251 | 135 | 159 | 43 | 53.8 |
| 33 and 69 | female, 42 and female, 67 | 205 | 122 | 90 | 7 | 59.5 |
| 34 and 70 | female, 47 and female, 46 | 215 | 160 | 86 | 31 | 74.4 |
| 36 and 71 | female, 32 and female, 34 | 277 | 174 | 153 | 50 | 62.8 |
| 38 and 72 | female, 35 and female, 16 | 136 | 94 | 67 | 25 | 69.1 |
| 39 and 73 | female, under 1 and female, under 1 | 278 | 240 | 57 | 19 | 86.3 |
| 40 and 74 | male, 60 and male, 53 | 251 | 248 | 14 | 11 | 98.8 |
| 41 and 75 | male, 57 and male, 55 | 265 | 179 | 180 | 94 | 67.5 |

Over all pairs: 2,236 trials judged for both, 1,618 with the same label (72%). Leaving out the trials that are not relevant for either patient: 342 of 960 (36%).
