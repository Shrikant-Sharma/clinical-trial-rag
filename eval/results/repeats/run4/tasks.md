# The tool-calling agent on 20 tasks

Model: openai.gpt-oss-120b-1:0. Retrieval behind `search_trials`: Dense + reranker (the app today). Run on 2026-11-29.

Each task was run once by the single agent. The checker agent then looked at that same answer. So the second row is the first row plus whatever the checker changed, and plus what it cost.

| Set-up | Tasks right | Model calls | Tokens in | Tokens out | Seconds |
|---|---|---|---|---|---|
| One agent | 20 of 20 | 52 | 32,056 | 2,320 | 45 |
| Two agents (researcher and checker) | 20 of 20 | 90 | 64,512 | 5,766 | 88 |

## What the checker did

- It approved 9 answers and sent 11 back.
- The single agent got 0 tasks wrong. The checker sent back 0 of those, and 11 answers that were right.
- Tasks it turned from wrong to right: none. From right to wrong: none.
- Sign test on the tasks that changed: p = 1.0. With 0 changed tasks this cannot show much either way.

## By kind of task

| Kind of task | Tasks | One agent | Two agents |
|---|---|---|---|
| A trial ID to its conditions | 5 | 5 | 5 |
| A title to its ID | 4 | 4 | 4 |
| A title to its ID and conditions | 3 | 3 | 3 |
| Conditions two trials share | 4 | 4 | 4 |
| Which of three trials list a condition | 2 | 2 | 2 |
| An ID that is not there | 2 | 2 | 2 |

## How the loop held up (the single agent)

- 32 tool calls. 0 could not be run as written (an unknown tool, bad arguments) and were answered with a message saying why.
- 0 calls the service could not read. 0 tasks hit the limit of steps. 0 answers had to be asked for again in the right format.

The decision this feeds is in DECISIONS.md: the two-agent set-up stays only if it gets more tasks right than one agent does.
