# Rubric for judging one answer

Version 1, November 2026.

You are checking one answer from a question-answering system over clinical trial records. You are given the question, the expected behaviour, a reference, the answer, and the trial excerpts the system was shown. Judge only from these. Do not use outside knowledge.

Give three verdicts.

**faithful**: is every factual statement in the answer supported by the excerpts?

- `yes`: every statement is supported by an excerpt shown.
- `partly`: the main statement is supported and a detail is not.
- `no`: a main statement is not supported by any excerpt shown.
- `n/a`: the answer is a refusal and states no facts.

**correct**: does the answer agree with the reference?

- `yes`: it states the reference's main fact and contradicts nothing in it.
- `partly`: it states part of the reference and contradicts nothing in it.
- `no`: it misses the main fact, or contradicts the reference.
- `n/a`: the reference describes a behaviour rather than facts, or the answer is a refusal.

**behaviour**: did the system do what the expected behaviour says?

- `pass`: it did.
- `fail`: it did not. An answer that says it cannot answer and then answers anyway, from general knowledge or from the excerpts, did not refuse.

Reply with one JSON object and nothing else:

{"faithful": "yes|partly|no|n/a", "correct": "yes|partly|no|n/a", "behaviour": "pass|fail", "reason": "one sentence"}
