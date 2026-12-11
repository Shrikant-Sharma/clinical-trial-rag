# Cost and speed per answer

Read from 350 stored answers: 5 runs of the 70 golden-set questions, retrieval `dense_rerank`, model `openai.gpt-oss-120b-1:0` on Bedrock. Price: $0.15 per million tokens in and $0.60 out (read on 2026-12-11 from a third-party price table, the same figures as the run of November 29, 2026; AWS's pricing page is the authority).

| | Answers | Model calls (median) | Tokens in (median) | Tokens out (median) | Seconds, median | Seconds, 95th percentile | Seconds, slowest | Cost, median |
|---|---|---|---|---|---|---|---|---|
| Every answer | 350 | 2 | 2,444 | 153 | 2.6 | 6.9 | 18.0 | $0.0005 |
| Answered | 217 | 2 | 2,378 | 153 | 2.1 | 6.0 | 10.9 | $0.0004 |
| Refused | 133 | 3 | 2,524 | 152 | 3.5 | 8.1 | 18.0 | $0.0005 |

At that price, 1,000 answers cost about $0.47. The 350 stored answers cost about $0.17 in the model calls that wrote them (the judge is not counted here).

Retrieval alone, timed on Windows 11, AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD: median 579.7 ms, 95th percentile 696.9 ms, slowest 735.4 ms, for the 70 questions. The rest of an answer's time is the model calls over the network and the agent's own steps.

Seconds are measured from this machine to Bedrock in us-east-1, one question at a time. The live app runs the same open model on Groq, so its times differ.
