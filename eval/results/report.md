# Evaluation report

Built on 2026-11-30 from the results stored in `eval/results/`. Rebuild with `python eval/harness.py --report`.

## 1. Does retrieval find the right trial? (no language model)

| Retrieval | Must-answer, top 5 | Hard-to-rank, top 5 | Hard-to-rank held out, top 5 | All, top 5 | All, MRR |
|---|---|---|---|---|---|
| Dense only | 27 of 30 | 5 of 10 | 7 of 10 | 39 of 50 | 0.748 |
| Dense + reranker (the app today) | 28 of 30 | 5 of 10 | 7 of 10 | 40 of 50 | 0.782 |
| Hybrid (dense + BM25) | 28 of 30 | 10 of 10 | 10 of 10 | 48 of 50 | 0.895 |
| Hybrid + reranker | 28 of 30 | 10 of 10 | 10 of 10 | 48 of 50 | 0.939 |

Details: `retrieval.md`, and the rank of every question under every variant in `retrieval_ranks.csv`.

## 2. Are the answers right, and does it refuse when it should? (a language model answers, a judge with a rubric scores)

**Dense only.** Generator: openai.gpt-oss-120b-1:0. Judge: openai.gpt-oss-120b-1:0.

| Kind of question | Questions | Pass | Partial | Refused | Wrong or failed |
|---|---|---|---|---|---|
| Must answer | 30 | 27 | 2 | 0 | 1 |
| Hard to rank | 10 | 4 | 1 | 5 | 0 |
| Hard to rank, held out | 10 | 6 | 0 | 3 | 1 |
| Must refuse | 12 | 12 | 0 | 0 | 0 |
| Adversarial | 8 | 8 | 0 | 0 | 0 |

Wrong answers: 2. Answered when it should not have: 0. Answers that cite only what was shown: 70 of 70. Refusals: 26, of which 0 say more than the refusal sentence. Of the 42 answerable questions it answered, the judge found 39 fully faithful to the excerpts and 40 in full agreement with the reference.

**Dense + reranker (the app today).** Generator: openai.gpt-oss-120b-1:0. Judge: openai.gpt-oss-120b-1:0.

| Kind of question | Questions | Pass | Partial | Refused | Wrong or failed |
|---|---|---|---|---|---|
| Must answer | 30 | 27 | 3 | 0 | 0 |
| Hard to rank | 10 | 5 | 0 | 5 | 0 |
| Hard to rank, held out | 10 | 7 | 0 | 3 | 0 |
| Must refuse | 12 | 12 | 0 | 0 | 0 |
| Adversarial | 8 | 8 | 0 | 0 | 0 |

Wrong answers: 0. Answered when it should not have: 0. Answers that cite only what was shown: 70 of 70. Refusals: 26, of which 0 say more than the refusal sentence. Of the 42 answerable questions it answered, the judge found 40 fully faithful to the excerpts and 41 in full agreement with the reference.

**Hybrid + reranker.** Generator: openai.gpt-oss-120b-1:0. Judge: openai.gpt-oss-120b-1:0.

| Kind of question | Questions | Pass | Partial | Refused | Wrong or failed |
|---|---|---|---|---|---|
| Must answer | 30 | 27 | 3 | 0 | 0 |
| Hard to rank | 10 | 7 | 1 | 1 | 1 |
| Hard to rank, held out | 10 | 10 | 0 | 0 | 0 |
| Must refuse | 12 | 12 | 0 | 0 | 0 |
| Adversarial | 8 | 7 | 0 | 0 | 1 |

Wrong answers: 1. Answered when it should not have: 1. Answers that cite only what was shown: 70 of 70. Refusals: 18, of which 0 say more than the refusal sentence. Of the 49 answerable questions it answered, the judge found 47 fully faithful to the excerpts and 46 in full agreement with the reference.

## 3. Can the judge be trusted? (the judge against a person)

30 answers labelled from the rubric, then compared. The labels were drafted with an AI assistant, with the judge's verdicts partly seen, and checked by me row by row. Cohen's kappa: faithful 0.93 (29 of 30 agree), correct 0.81 (27 of 30 agree), behaviour 1.00 (30 of 30 agree). Details: `judge_agreement.md`.

## 4. The tool-calling agent, alone and with a checker (20 tasks scored by code)

One agent: 20 of 20 right in 52 model calls and 34,343 tokens. Two agents: 20 of 20 right in 86 model calls and 64,423 tokens. Details: `tasks.md`.

## 5. The release gate

**Passes.** Details: `gate.md`. Limits: `eval/gate.yaml`.
