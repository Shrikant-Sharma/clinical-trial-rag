# Run summary: my run beside the reference run

My run: November 28 and 29, 2026, on my own machine. Windows 11, 16 CPU threads, Python 3.13.13.
torch 2.15.0, transformers 4.57.6, sentence-transformers 3.2.1, faiss-cpu 1.9.0.post1, numpy 2.1.0, pandas 2.2.3, scipy 1.18.1, mlflow 3.18.0.

The reference runs: the upgrade on November 23, 2026 (Linux, Python 3.13) and the matching add-on on November 25, 2026 (Linux, Python 3.12, 2 CPU cores).
Numbers are compared as parsed numbers, not as bytes. This file covers the steps that need no language model. Those steps come after it.

## Every step that needs no key

All 15 steps of `python run_all.py` passed, in 89.4 minutes. The log is `eval/results/run_log.txt`.

| What | Reference | Mine | Verdict |
|---|---|---|---|
| Offline checks of the upgrade | 154 passed | 154 passed | same |
| Offline checks of the add-on | 40 passed | 40 passed | same |
| The add-on's three data files | as stored | as stored | same |
| Tool tasks that can be answered from the tools, the app's retrieval | 20 of 20 | 20 of 20 | same |
| Tool tasks that can be answered from the tools, hybrid | 20 of 20 | 20 of 20 | same |
| The release gate on retrieval | passes | passes | same |

## Retrieval on the 60 questions as delivered

320 ranks were compared (40 questions, 4 retrievals, at 5 and at 20): 0 differ. The 60 top cosine scores: 0 differ, to four decimals.
My result is kept as `eval/results/history/retrieval_my_run_as_delivered.json`, and the reference as `retrieval_reference_2026-11-23.json`.

| Retrieval | Must-answer (30), top 5 | Hard-to-rank (10), top 5 | All 40, top 5 | All 40, top 20 | All 40, MRR | Verdict |
|---|---|---|---|---|---|---|
| Dense only | 27 | 5 | 32 | 34 | 0.760 | same |
| Dense + reranker, the app today | 28 | 5 | 33 | 36 | 0.803 | same |
| Hybrid | 28 | 10 | 38 | 38 | 0.868 | same |
| Hybrid + reranker | 28 | 10 | 38 | 40 | 0.923 | same |

Questions gained and lost against the app's retrieval, and the sign test (p = 0.062 for hybrid): same.
Retrieval took 249 seconds on my machine.

## The matching add-on

`matching/results/compare.md` sets every number of my run beside the reference: 707 numbers in 11 tables, 707 the same, 0 moved.
That includes the rankings that go through the two models.

| What | Reference | Mine |
|---|---|---|
| The five rankings, in all | 93.9 minutes on 2 CPU cores | 83.8 minutes on 16 CPU threads |
| One vector for each of 26,162 trials | about 85 minutes | 76.4 minutes |
| The reranker on 7,500 pairs | about 9 minutes | 7.0 minutes |

## Differences

None. No number of a keyless step differs from the reference, so there was nothing to explain or fix.

## The golden set after this comparison

After the comparison the golden set was changed, before any answer was generated:

- A12: the reference said only "Cryoablation". It now names serplulimab combined with cryoablation, as the record does.
- Ten held-out hard-to-rank questions, HO01 to HO10, were added. The assistant drafted them at my word, from records the set did not use, before any held-out result existed. I read and approved them.
- I read the 60 questions against their records and the 75 patient lines against their notes. The assistant also checked the 40 references against the records: 39 matched, and A12 was the one change.

## The steps that call a language model

There is no reference run for these: nothing that calls a language model had been run before mine. Host: Amazon Bedrock, `openai.gpt-oss-120b-1:0`, low reasoning effort, November 29, 2026.

| What | Mine |
|---|---|
| The host check | a plain reply, a clean JSON reply, a native tool call |
| The 70 answers, the app's retrieval, five runs | 39 to 41 of 50 answerable passed, 7 to 9 refused, 0 wrong, 0 failed refusals |
| The same under hybrid with the reranker | 43 to 46 passed, 1 to 2 refused, 1 wrong in every run, 0 to 1 failed refusals |
| The same without the reranker | 37 to 38 passed, 8 refused, 1 to 3 wrong, 0 failed refusals |
| The judge against the 30 labels | kappa 0.93, 0.81 and 1.00; on the 17 the judge read, 0.87, 0.67 and 1.00 |
| My own change, a second judge (gpt-oss-20b) | kappa 0.81, 0.60 and 1.00; on the 17, 0.63, 0.24 and 1.00. One outcome of 70 changed |
| The 20 tool tasks, five runs | one agent 20 of 20 in 52 calls; two agents 19 to 20 in 85 to 90 calls |
| The release gate, answer and judge checks required | passes |
| Tokens and cost | about 4.1 million in and 0.3 million out: about 80 cents at $0.15 and $0.60 per million. The judge's share is estimated from its prompts. The Credits page is the record |

## What had to be changed on my machine

1. Before the first stored run, the replies of the judge and of the two agents are read from the first complete JSON object (`eval/scoring.py`, `src/tools_agent.py`). Bedrock had put a stray brace in front of the JSON in another project of mine. Here the replies came back clean, so it changed no result.
2. Request timeouts are now retried like dropped connections (`src/llm.py`, one line). Four of the sixteen repeat jobs had stopped on a timeout. They were run again and finished.
3. New files for the run: `run_all.py`, `eval/check_host.py`, `eval/repeat_check.py`, `eval/own_change_judge.py`, and the three filled sheets.
