# Matching: decisions

One decision is open and is mine to make. Fourteen choices are built in, each with what it costs. Four lessons came out of the build. One change of my own is still to come.

## The open decision: which list goes into use, and does the reranker stay?

**Where it stands.** Five rankings were scored on the same 75 patients. The numbers are in README.md and in results/scores.md. Per list of 10 trials:

| Option | What it gains | What it costs |
|---|---|---|
| A. Keyword search and embeddings merged, with the age and sex rule. No reranker | The most eligible trials when unjudged trials count as misses: 3.4 against 2.6 for keyword search. A range on that gain that excludes zero. No model call per patient beyond one embedding | 3.5 of its first 10 are still trials the patient is excluded from |
| B. The same, then the reranker | Fewer excluded trials in the first 10: 0.9 fewer as ranked, a little over 0.5 fewer on judged trials only | No more eligible trials, and fewer if unjudged trials count as misses. 138 of its 750 first places hold a trial no expert judged. About 7 seconds a patient on two CPU cores |
| C. Get the unjudged trials judged first, then choose | The question is settled by labels and not by an assumption | An expert's time for 179 pairs of patient and trial: the unjudged ones in the first 10 of lists A and B |

**Questions to answer first.**

- What costs more in use: an eligible trial that is missed, or an excluded trial that somebody has to screen and drop?
- Is there anyone who can judge 179 pairs of patient and trial?
- Would a model trained to read eligibility criteria, or a language model that checks each criterion, be tried before this reranker is kept?

**My decision (November 29, 2026).** Option A: keyword search and embeddings merged, with the age and sex rule, and no reranker. I asked the AI assistant I built it with for its recommendation and kept it. The reason: it puts 3.4 eligible trials in the first 10 against 2.6 for keyword search, the range on that gain (0.4 to 1.4) excludes zero however the unjudged trials are counted, and the rule made no patient's list worse. The reranker added no eligible trial either way of counting, and it costs about 6 seconds a patient on my machine. What I would watch: the 3.5 trials in each first 10 that still exclude the patient, and the 179 pairs nobody has judged, which option C would settle.

## One change of my own

My change in this run was in the evaluation upgrade: a second judge, recorded in `../DECISIONS.md`. These three stay as candidates for a later run. A setting chosen by looking at these 75 patients is tuned on the test, so the result is recorded as what it showed, and the better number is not taken over as the result.

1. `rrf_k` from 60 to 10 in `settings.json`. Does it matter how strongly the first places of each list count in the merge? The smallest of the three: no model runs again, and steps 2 to 4 take seconds.
2. `candidates` from 100 to 30. Does the reranker do less harm, or less good, when it sees a shorter list? The reranker runs again on 2,250 pairs.
3. Let the reranker read the eligibility criteria first, ahead of the title and the summary. A change of three lines in `model_text`, used for the reranker only, and the reranker runs again on 7,500 pairs.

## The choices that are built in

| # | Choice | Why | What it costs |
|---|---|---|---|
| 1 | The benchmark is the TREC 2021 Clinical Trials track | Public, with labels by people with medical training: 35,832 of them | Written descriptions, not records, and 75 patients |
| 2 | Only the 26,162 trials judged for somebody are ranked | One vector for each trial has to be computed on a laptop CPU. The registry snapshot holds 375,580 | The task is easier than the track's, and the scores cannot be set beside the track's |
| 3 | A list length of 10 | The track's own length, and about what a person reads | Nothing is said about places 11 and on, except how many eligible trials are in the first 100 |
| 4 | The measure that decides is eligible trials in the first 10, with excluded trials counted beside it | For matching, an excluded trial in the list is work with no result | The track's own measure, NDCG, is shown and does not decide. It gives an excluded trial half the credit of an eligible one |
| 5 | A trial no expert judged counts as not relevant, and every table is shown again with those trials taken out | That is the track's rule, and the second table shows what leans on it | Two tables to read where one would be simpler |
| 6 | Nothing is tuned: BM25 at 1.2 and 0.75, the merge constant at 60 | The 75 patients are the test, and there is no second set to tune on | Better settings may exist |
| 7 | The two models are the ones the app already uses | One system, one set of models to keep | The embedding model was trained for medical search and the reranker for web search. Neither was trained on eligibility |
| 8 | One vector for each trial, from its first 350 tokens: title, conditions, start of the summary, criteria | The model's own limit, and one pass over 26,162 trials already takes about 85 minutes on two cores | About 45% of the trial texts are cut short, so the end of long criteria is not seen |
| 9 | The two rankings are merged by place, not by score | Keyword scores and vector scores are not on one scale | A trial far ahead in one list gets no more than a trial just ahead |
| 10 | A patient's age and sex come from rules on the note, and the stored table was read against all 75 notes | The benchmark gives free text only | A rule can misread a note it has not met |
| 11 | The rule uses the registry's own fields: sex, minimum age, maximum age. An unknown value rules nothing out, and "65 Years" takes in all of 65 | They are the only criteria that are data and not prose | It disagrees with the experts on 69 of 5,570 eligible labels |
| 12 | The reranker sees the first 100 trials after the rule | It is slow, and it should not spend time on trials the patient cannot join | A trial at place 101 cannot be rescued |
| 13 | Every range comes from resampling the 75 patients, 10,000 times. A step is compared patient by patient | The patients are the sample, and no model is trained here, so there is no seed to vary | Ten pairs of patients are near-twins, so the ranges are somewhat too narrow |
| 14 | Groups are sex and three age bands: under 18, 18 to 64, 65 and over | The registry's own age groups | 11 children and 8 older adults: wide ranges |

## Four lessons from the build

**1. How the unjudged trials are counted can turn a result around.** The benchmark's labels came from the trials its own systems found. Keyword search returns mostly those: 27 of its 750 first places hold an unjudged trial. Embeddings return 175. Counted as misses, embeddings tie keyword search and the reranker loses half a trial. With the unjudged trials taken out, embeddings win by 0.7 and the reranker ties. I saw it because the scores keep "not judged" as its own column. Every table is now shown both ways, and a claim is made only where both agree.

**2. One rule from two registry fields did more than either model.** For a child, 6.3 of the first 10 keyword results were trials that do not take children. For a 15 year old girl with migraines, the first five were all for adults. With the rule her first five are children's migraine trials, and the experts had labelled all five eligible. An average over 75 patients did not show this: 56 of them are adults. The split by age band did.

**3. The benchmark's own measure rewards the wrong thing for matching.** NDCG gives an excluded trial half the credit of an eligible one. The reranker took excluded trials out of the first 10, and its NDCG fell by 0.10. For a recruiter an excluded trial is a screening call that ends in no. So eligible and excluded are counted side by side here, and NDCG is shown for those who know the track.

**4. The labels are softer than they look.** The rule and the experts disagree on 69 eligible labels: of twelve read, most were patients well outside the trial's age limit, and one looked like a mistake in the registry's own field. And on ten pairs of near-identical patients, a trial judged for both got the same label 72% of the time. Among trials that were relevant for either patient it was 36%. A difference of a few tenths of a trial between two rankings is inside that.
