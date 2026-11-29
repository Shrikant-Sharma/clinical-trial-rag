# My run beside the reference run

My run: run on 2026-11-29, Python 3.13.13, 16 CPU threads, Windows-11-10.0.26320-SP0. 83.8 minutes. numpy 2.1.0, pandas 2.2.3, scipy 1.18.1, sklearn 1.9.1, torch 2.15.0+cpu, transformers 4.57.6, sentence_transformers 3.2.1.

The reference run: run on 2026-11-25 (US Eastern; 2026-11-26 UTC), Python 3.12.3, 2 CPU threads, Linux-6.18.44-fc-v880-x86_64-with-glibc2.39. 93.9 minutes. numpy 2.1.0, pandas 2.2.3, scipy 1.18.1, sklearn 1.9.1, torch 2.15.0+cpu, transformers 4.57.6, sentence_transformers 3.2.1.

A number counts as the same when it differs by 0.0005 or less. "Moved, no model" should not happen with the same data and code: find the cause before going on. "Moved, model" can happen on another machine or with other library versions: look at how far it moved. A swap of two near-equal trials moves a mean by about 0.001.

| table | numbers | same | moved_model | moved_no_model | missing | note |
|---|---|---|---|---|---|---|
| scores_overall.csv | 55 | 55 | 0 | 0 | 0 |  |
| scores_judged_only.csv | 55 | 55 | 0 | 0 | 0 |  |
| scores_unjudged.csv | 10 | 10 | 0 | 0 | 0 |  |
| scores_steps.csv | 72 | 72 | 0 | 0 | 0 |  |
| scores_steps_judged_only.csv | 72 | 72 | 0 | 0 | 0 |  |
| groups.csv | 250 | 250 | 0 | 0 | 0 |  |
| group_gaps.csv | 90 | 90 | 0 | 0 | 0 |  |
| groups_barred.csv | 35 | 35 | 0 | 0 | 0 |  |
| rule_against_labels.csv | 9 | 9 | 0 | 0 | 0 |  |
| rule_by_age_band.csv | 9 | 9 | 0 | 0 | 0 |  |
| label_agreement.csv | 50 | 50 | 0 | 0 | 0 |  |

## Every number that is not the same

None. Every number is the same.
