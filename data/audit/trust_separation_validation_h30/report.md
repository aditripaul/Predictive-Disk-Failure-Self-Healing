# Trust-score separation on validation decisions

Snapshot dates: 2026-05-21, 2026-05-24, 2026-05-27, 2026-05-30, 2026-06-02, 2026-06-05, 2026-06-08, 2026-06-11, 2026-06-14 (9 runs, 26924 decisions); horizon 30 days; outcomes from `data/gold/labels/part.parquet`. First test day 2026-07-17: nothing on or after it was read.

## Decisions by class

| Class | Decisions | Drives | Provisional mean | Provisional p50 | Final mean |
|---|---:|---:|---:|---:|---:|
| correct_action | 1035 | 299 | 0.506 | 0.495 | 1.000 |
| unnecessary_action | 5698 | 1425 | 0.492 | 0.491 | 0.300 |
| missed | 698 | 143 | 0.471 | 0.472 | 0.600 |
| correct_no_action | 19374 | 2721 | 0.470 | 0.470 | 1.000 |
| blocked | 119 | 49 | 0.000 | 0.000 | 0.000 |
| safety_violating | 0 | 0 | n/a | n/a | n/a |

Censored (outcome unknown): 0. Blocked outcomes: {'healthy': 119}. Safety-violating decisions: 0 (never pooled).

## Correct against unnecessary actions

| Score | AUROC | 95% CI (drives resampled) | Actions |
|---|---:|---|---:|
| Provisional trust score | 0.682 | [0.646, 0.715] | 6733 |
| p_fail alone | 0.682 | [0.646, 0.715] | 6733 |
| Final trust score (sanity check) | 1.000 | [1.000, 1.000] | 6733 |

KS statistic, provisional: 0.274.

The provisional score is p_fail times the safety and guardrail multipliers, so on actions that passed every guardrail it equals p_fail: its AUROC here is the model's ranking among the drives the agent acted on, not evidence of a separate signal. The final score is computed from the outcome and separates by construction.
