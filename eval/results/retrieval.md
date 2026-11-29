# Retrieval on the golden set

50 questions with an expected trial. No language model is involved. Rerun with `python eval/01_retrieval.py`.

## All 50 questions

| Retrieval | Hit rate at 5 | Hit rate at 20 | MRR |
|---|---|---|---|
| Dense only | 39 of 50 | 41 of 50 | 0.748 |
| Dense + reranker (the app today) | 40 of 50 | 43 of 50 | 0.782 |
| Hybrid (dense + BM25) | 48 of 50 | 48 of 50 | 0.895 |
| Hybrid + reranker | 48 of 50 | 50 of 50 | 0.939 |

## The 30 must-answer questions

| Retrieval | Hit rate at 5 | Hit rate at 20 | MRR |
|---|---|---|---|
| Dense only | 27 of 30 | 29 of 30 | 0.846 |
| Dense + reranker (the app today) | 28 of 30 | 30 of 30 | 0.898 |
| Hybrid (dense + BM25) | 28 of 30 | 28 of 30 | 0.878 |
| Hybrid + reranker | 28 of 30 | 30 of 30 | 0.898 |

## The 10 hard-to-rank questions (a trial ID, a code name, a number)

| Retrieval | Hit rate at 5 | Hit rate at 20 | MRR |
|---|---|---|---|
| Dense only | 5 of 10 | 5 of 10 | 0.500 |
| Dense + reranker (the app today) | 5 of 10 | 6 of 10 | 0.517 |
| Hybrid (dense + BM25) | 10 of 10 | 10 of 10 | 0.840 |
| Hybrid + reranker | 10 of 10 | 10 of 10 | 1.000 |

## The 10 hard-to-rank questions written after the hybrid step was finished (the clean test)

| Retrieval | Hit rate at 5 | Hit rate at 20 | MRR |
|---|---|---|---|
| Dense only | 7 of 10 | 7 of 10 | 0.700 |
| Dense + reranker (the app today) | 7 of 10 | 7 of 10 | 0.700 |
| Hybrid (dense + BM25) | 10 of 10 | 10 of 10 | 1.000 |
| Hybrid + reranker | 10 of 10 | 10 of 10 | 1.000 |

## Against what the app runs today, at 5

| Retrieval | Questions gained | Questions lost | Sign test p |
|---|---|---|---|
| Dense only | 0: none | 1: A18 | 1.0 |
| Hybrid (dense + BM25) | 8: H01, H02, H03, H07, H10, HO01, HO02, HO03 | 0: none | 0.008 |
| Hybrid + reranker | 8: H01, H02, H03, H07, H10, HO01, HO02, HO03 | 0: none | 0.008 |

## What the similarity threshold can separate

The top cosine score of each question under dense retrieval. The app refuses below 0.50.

| Kind of question | Questions | Lowest | Median | Highest |
|---|---|---|---|---|
| Has an answer | 50 | 0.869 | 0.937 | 0.976 |
| Medical, no answer in the corpus | 17 | 0.852 | 0.910 | 0.964 |
| Not about trials | 3 | 0.847 | 0.874 | 0.878 |
