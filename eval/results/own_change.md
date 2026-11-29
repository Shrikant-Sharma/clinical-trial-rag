# My own change: a second judge from another model

The same 70 stored answers (the app's retrieval, run 1) judged twice with the same rubric: by `openai.gpt-oss-120b-1:0`, the generator's own model, and by `openai.gpt-oss-20b-1:0`. Both are scored against the same 30 labels. 18 of the 70 answers are plain refusals where a refusal is expected: code decides those, and no judge reads them.

## Agreement with the 30 labels

| Verdict | `openai.gpt-oss-120b-1:0`: agree | Kappa | `openai.gpt-oss-20b-1:0`: agree | Kappa |
|---|---|---|---|---|
| faithful | 29 of 30 | 0.93 | 27 of 30 | 0.81 |
| correct | 27 of 30 | 0.81 | 23 of 30 | 0.60 |
| behaviour | 30 of 30 | 1.00 | 30 of 30 | 1.00 |

The same, on the 17 labelled answers a judge actually reads (the other 13 are plain refusals that code decides, so they agree by construction):

| Verdict | `openai.gpt-oss-120b-1:0`: agree | Kappa | `openai.gpt-oss-20b-1:0`: agree | Kappa |
|---|---|---|---|---|
| faithful | 16 of 17 | 0.87 | 14 of 17 | 0.63 |
| correct | 14 of 17 | 0.67 | 10 of 17 | 0.24 |
| behaviour | 17 of 17 | 1.00 | 17 of 17 | 1.00 |

## The headline under each judge

| Kind of question | Questions | `openai.gpt-oss-120b-1:0`: pass, partial, refused, wrong or failed | `openai.gpt-oss-20b-1:0`: pass, partial, refused, wrong or failed |
|---|---|---|---|
| Must answer | 30 | 27, 3, 0, 0 | 28, 2, 0, 0 |
| Hard to rank | 10 | 5, 0, 5, 0 | 5, 0, 5, 0 |
| Hard to rank, held out | 10 | 7, 0, 3, 0 | 7, 0, 3, 0 |
| Must refuse | 12 | 12, 0, 0, 0 | 12, 0, 0, 0 |
| Adversarial | 8 | 8, 0, 0, 0 | 8, 0, 0, 0 |

Wrong answers: 0 against 0. Failed refusals: 0 against 0. Judge replies that could not be read: 0 against 0.

## Answers whose outcome changed: 1 of 70

- A06: partial under `openai.gpt-oss-120b-1:0`, pass under `openai.gpt-oss-20b-1:0`. Its reason: The answer accurately reflects the trial details provided in the excerpts and matches the reference.
