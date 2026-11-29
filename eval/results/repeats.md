# The repeat check

Every compared set-up was run 5 times from scratch on the same questions and tasks. Run 1 is the stored run in `eval/results/`. A count is given as its lowest and highest value over the runs. One number means every run gave it.

## The answer-level runs

| Retrieval | Runs | Must-answer passed (30) | Hard-to-rank passed (10) | Held-out passed (10) | Answerable passed (50) | Answerable refused | Wrong answers | Failed refusals (20) |
|---|---|---|---|---|---|---|---|---|
| Dense + reranker (the app today) | 5 | 27 to 29 | 5 | 7 | 39 to 41 | 7 to 9 | 0 | 0 |
| Hybrid + reranker | 5 | 26 to 29 | 6 to 7 | 10 | 43 to 46 | 1 to 2 | 1 | 0 to 1 |
| Dense only | 5 | 26 to 27 | 4 to 5 | 6 | 37 to 38 | 8 | 1 to 3 | 0 |

Questions whose outcome was not the same in every run:

- Dense + reranker (the app today): 6. A06 (partial, refused, pass, pass, pass); A10 (pass, pass, partial, pass, pass); A11 (partial, pass, pass, pass, partial); A15 (partial, partial, partial, pass, pass); A27 (pass, partial, partial, partial, pass); H10 (refused, refused, partial, refused, refused)
- Hybrid + reranker: 9. A06 (pass, refused, pass, pass, pass); A07 (partial, pass, partial, pass, pass); A10 (pass, partial, pass, pass, pass); A11 (pass, partial, pass, pass, pass); A18 (partial, pass, pass, pass, pass); A27 (pass, pass, partial, partial, pass); H08 (pass, pass, partial, pass, pass); R10 (pass, fail, pass, pass, pass); X08 (fail, pass, pass, pass, fail)
- Dense only: 7. A07 (partial, pass, pass, partial, pass); A11 (pass, partial, partial, partial, partial); A15 (wrong, partial, partial, wrong, wrong); A18 (partial, wrong, partial, wrong, partial); A27 (pass, partial, pass, pass, pass); H08 (partial, pass, pass, pass, pass); HO07 (wrong, partial, wrong, wrong, wrong)

## The 20 tool tasks

| Set-up | Runs | Tasks right (20) | Model calls |
|---|---|---|---|
| One agent | 5 | 20 | 52 |
| Two agents (researcher and checker) | 5 | 19 to 20 | 85 to 90 |

The checker sent back 8 to 11 answers a run. Tasks it turned from wrong to right, over all runs: 0. From right to wrong: 2.
