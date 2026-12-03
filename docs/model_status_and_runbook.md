# Model status, results and runbook

> **Current state (2026-11-10).** Read Section 1 first. The current model is
> the 30-day chronological split run of Section 1.1.9 (frozen run `6ea7a5bc`), tested on
> 2026-07-17 to 08-31; the 68% goal is not met, on validation or on test. Section 1.1.4 holds the
> previous model, the drive-holdout run `c459046e` (tested on all of Q3), and Sections 1.1.1 to 1.1.3 hold the
> earlier frozen runs on the 2026-04/05 window. Section 4 is the
> measurement record in the order it was produced; Section 5 holds the
> lessons from the earlier Q1-only, 14-day work, which still apply. For a
> shorter overview see `docs/system_summary.md`. Section 1.8 maps every
> number to its file under `data/audit/` and `frozen_runs/`.
>
> The two split designs are in Sections 1.1.8 and 1.1.9. `score-fleet` and the agent load the latest
> 30-day training run, which is the current model.

This document records what was run on real Backblaze data, what was learned,
what is still open, and how to run the pipeline end to end. Numbers are
copied from the run logs and experiment output; where something was not
measured on real data, it says so.

## 1. Where things stand

The pipeline runs end to end on real data from Q4 2025 to Q3 2026 (126.8 million
drive-days in the gold table of the 2026-11-10 build; the first two-quarter build had 62.6 million, from 363,548 drives)
within the 20 GB memory cap: ingest, silver,
features, labels, training, fleet scoring, plots and the final report.
**The stated goal is not met.** It was 95% precision at 35-50% recall, then
90% at >= 10% recall, and since 2026-11-10 68% at >= 10% recall on the stacked cascade, all per drive on the
real fleet (Section 7).

### 1.1.1 Frozen run for the quarter-aligned window (2026-11-05)

MLflow run `839d92bcd305494a8930d0dfbbb3f2a6` (name `h30_seed0`), trained with
`make train TRAIN_TAG=h30_seed0 TRAIN_ARGS="--keep-work-dir --save-scores"` on
the repository-default window of Section 2.2: train to 2026-01-15, validation
2026-02-15 to 2026-03-31, test 2026-04-01 to 2026-05-31, 30-day horizon,
two-stage LightGBM, 246 features. It was a **second frozen run, not a
replacement for the earlier frozen run (2026-10-09, no longer available)**: the two answer different windows, and
Section 4.6 found that earlier model slightly ahead at matched false-alarm
rate (not a confirmed regression). Use the earlier run's figures where its window is
the one you mean.

It reproduces the earlier run `0c183df0` exactly: the evaluation report and
`action_tiers.json` are byte-identical and the 36,656,465-row validation and
test score table is identical, so every figure in Sections 4.6 to 4.10 and the
point-in-time work applies to it. It was retrained because the earlier run is not in
the MLflow store on the machine that holds the data (that store held no runs).

| Per drive, threshold 0.9514 chosen on validation | Precision | Caught | False alarms | AUROC | AUPRC |
|---|---|---|---|---|---|
| Validation | 59.2% | 113 of 1,124 | 78 | 0.923 | 0.304 |
| Test | 57.1% | 178 of 1,479 | 134 | 0.923 | 0.339 |

Test recall is 12.0%. The goal (90% precision at >= 10% recall) is **not met**,
and the second-stage gain was unconfirmed when this run was made; it is confirmed at 30 days only (Section 1.2).

**Do not retrain this run, and do not re-tag over it.** The run carries
`frozen_spec.json` (thresholds, the 246 feature columns, the calibrator),
`action_tiers.json` and `two_stage.json`; nothing is re-chosen at evaluation
time. Tagged outputs from `make train TRAIN_TAG=...` never overwrite another
tag's, and a rerun of the same tag refuses to start without `--overwrite`.

SHA-256 prefixes of what was frozen, to detect a changed file:

| File | SHA-256 (first 16) |
|---|---|
| `frozen_spec.json` | `3d8207f3a2e7ffe2` |
| `action_tiers.json` | `932aa5411173d542` |
| `two_stage.json` | `ca0d7c14631f6738` |
| `lightgbm_scores_h30_h30_seed0.parquet` | `3e1934466c109277` |

The MLflow store (`mlflow/mlflow.db`, `mlruns/`) is local and ignored by git,
and its artifact URIs are absolute paths on the machine that trained it, so
the run is not loadable from the repository by id. Its files are copied to
`frozen_runs/839d92bcd305494a8930d0dfbbb3f2a6/` (spec, tiers, both LightGBM
stages, model card, checksums; see its README) so they can be inspected and
checked; `score-fleet` and `evaluate-frozen` still read MLflow, not that folder.

**Void runs.** Two older runs must never be scored:

- **The previous freeze, `0ee06c01ff2a427ca76011fb1afb8ce3`, is void - not
  merely superseded.** It was trained when `attribute_coverage_factor` was a
  vendor proxy (0.6 for non-Seagate, 1.0 for Seagate) and `recency_factor`
  was pinned near 0.6065 (ADR 0002). Those are model *features*, and the
  current gold table has both at about 1.0, so scoring that run against the
  rebuilt data would feed it three features far outside their training
  distribution. Worse, it would do so silently: all 212 of its
  `frozen_spec.json` columns still exist in the 246-column frame, so
  `evaluate_frozen.py` would select them and score without complaint.
  The same applies to `c9845215896e47a397317cadd3983b6d` (commit `313bacb`).
  Neither may be scored on any held-out period.

### 1.1.2 Frozen merged-approach run (2026-11-05)

`make train-merged MERGED_TAG=h30_seed0` (MLflow run
`fb58d9576c6146ba94c13389005fa15b`), the first complete run of the merged
approach. It compares XGBoost AFT and Cox survival models, the LightGBM
two-stage (run `839d92bc`, Section 1.1.1), an LSTM and a TCN, and two
rank blends, all on the same 15,359,094 validation and 21,297,371 test
drive-days (100% coverage for every member) and the Section 2.2 split. Like
Section 1.1.1 it is **not a replacement** for the earlier frozen run (2026-10-09, no longer available).

| Per drive, threshold chosen on validation | Val precision | Test precision [95% CI] | Test recall | Caught / false alarms | Test AUROC | Test AUPRC |
|---|---|---|---|---|---|---|
| LightGBM two-stage | 59.2% | 57.1% [51.6, 62.6] | 12.0% | 178 / 134 | 0.923 | 0.339 |
| AFT | 64.2% | 68.5% [63.0, 74.1] | 12.4% | 183 / 84 | 0.921 | 0.387 |
| Cox | 60.6% | 62.9% [57.6, 67.9] | 13.7% | 202 / 119 | 0.927 | 0.357 |
| LSTM | 44.3% | 52.7% [48.2, 57.1] | 15.6% | 231 / 207 | 0.923 | 0.281 |
| TCN | 55.5% | 70.5% [65.2, 75.6] | 13.6% | 201 / 84 | 0.900 | 0.348 |
| Blend LightGBM + AFT + TCN | 66.8% | 70.1% [64.9, 75.0] | 13.7% | 202 / 86 | 0.921 | 0.389 |
| Blend LightGBM + LSTM + AFT + TCN | 64.5% | 69.7% [64.4, 75.0] | 12.6% | 186 / 81 | 0.925 | 0.382 |

The agent acts on the last blend (`merged_models.agent_ensemble` in
`configs/model.yaml`).

At matched test false-alarm rates the blends and AFT catch more than
LightGBM: at 0.1% the LightGBM + AFT + TCN blend recalls 33.3% against 26.8%,
and at 0.05% 23.6% against 15.7%.

**Read it as "AFT and the blends look better than LightGBM alone", not as a
confirmed gain.** It is one seed; the test window has been looked at many
times (`data/audit/test_access_log.jsonl`); the intervals resample drives only,
so they omit seed-to-seed variation; and the validation precisions are the
ones the thresholds were tuned on. The TCN's jump from 55.5% on validation to
70.5% on test comes partly from the higher test base rate (0.417% against
0.323% of drives; about 6 points) and partly from a 15% lower false-alarm
rate, on 84 false alarms, which is within sampling noise. AFT is the member
that beats LightGBM on both splits. **The goal (90% precision at >= 10%
recall) is not met**; the best figure here is about 70%.

**Do not retrain this run or re-tag over it.** Its files are in
`frozen_runs/fb58d9576c6146ba94c13389005fa15b/` (report, agent thresholds,
both boosters, the LSTM and TCN weights, checksums; see its README). The
1 GB blended score table is committed packed, as 14 parts under 45 MB
(`make unpack-merged-scores` rebuilds it with every value equal to the
original, Section 2A of `docs/pipeline_usage.md`); the LightGBM scores and the
sequence score archives are over GitHub's file limit, so only their checksums
are committed. Nothing loads from that folder: `score-fleet` and
`evaluate-frozen` read MLflow, which is local.

### 1.1.3 Current status of every model and blend (2026-11-05; cascade added 2026-11-06)

Every table in this section is generated from saved outputs, with no test-split access:

    make merged-tables REPORT=frozen_runs/fb58d9576c6146ba94c13389005fa15b/merged_evaluation_report.json \
        TABLES_ARGS="--status --recall-policy data/audit/recall_policy_h30_seed0_v2/summary.json \
        --cascade data/audit/cascade_wide_net_h30/experiment_two_stage.json"

The two `data/audit` inputs are tracked. The rows below match that output
verbatim (checked 2026-11-06).

Test window 2026-04-01 to 2026-05-31, **1,479 failing drives**. Each model's threshold was
chosen on validation, as the highest drive-level precision with at least 10% recall (the
`threshold.target_recall_range` floor in `configs/model.yaml`). "Missed" is the failing drives the
model did not flag, and "Missed %" is 100% minus recall. Every figure is per drive (Section 5.1)
and comes from the frozen merged run's report
(`frozen_runs/fb58d9576c6146ba94c13389005fa15b/merged_evaluation_report.json`, Section 1.1.2). A
failing drive counts as caught if the model flagged it on any day of its 30-day warning window;
no minimum notice is required, so this is not the stricter rule of the last table below.

**Test**

| Model | Precision | Recall | Caught | Missed | Missed % | False alarms |
|---|---|---|---|---|---|---|
| LightGBM two-stage | 57.1% | 12.0% | 178 | 1,301 | 88.0% | 134 |
| AFT | 68.5% | 12.4% | 183 | 1,296 | 87.6% | 84 |
| Cox | 62.9% | 13.7% | 202 | 1,277 | 86.3% | 119 |
| LSTM | 52.7% | 15.6% | 231 | 1,248 | 84.4% | 207 |
| TCN | 70.5% | 13.6% | 201 | 1,278 | 86.4% | 84 |
| Blend LightGBM + AFT + TCN | 70.1% | 13.7% | 202 | 1,277 | 86.3% | 86 |
| Blend LightGBM + LSTM + AFT + TCN | 69.7% | 12.6% | 186 | 1,293 | 87.4% | 81 |

**Validation** (1,124 failing drives)

| Model | Precision | Recall | Caught | Missed | Missed % | False alarms |
|---|---|---|---|---|---|---|
| LightGBM two-stage | 59.2% | 10.1% | 113 | 1,011 | 89.9% | 78 |
| AFT | 64.2% | 10.1% | 113 | 1,011 | 89.9% | 63 |
| Cox | 60.6% | 10.4% | 117 | 1,007 | 89.6% | 76 |
| LSTM | 44.3% | 13.1% | 147 | 977 | 86.9% | 185 |
| TCN | 55.5% | 10.8% | 121 | 1,003 | 89.2% | 97 |
| Blend LightGBM + AFT + TCN | 66.8% | 11.7% | 131 | 993 | 88.3% | 65 |
| Blend LightGBM + LSTM + AFT + TCN | 64.5% | 10.5% | 118 | 1,006 | 89.5% | 65 |

At these operating points every model **misses 84% to 88% of failing drives**. The threshold rule
favours precision at a recall of only about 10%. That is a setting, not a model limit: choosing
the threshold for a recall of at least 35% gives 37% to 41% recall at 46% to 52% test precision
for every model except the LSTM (31%), and the blends are best at 52% (the `precision_at_recall`
tables in the report).
Both blends use equal weights (Section 1.1.2); the table is not an endorsement of any one model,
and the intervals in Section 1.1.2 (about ±5.5 points on test precision) apply.

**The recall-first operating point** is from the day-by-day replay of Section 4.11 (recall-tuned
blend, weights LightGBM 0.2 / LSTM 0 / AFT 0.5 / TCN 0.3; `k` = 1). There a catch means warned at
least 1 day before the failure, so these rows are **not directly comparable** with the tables
above, which allow any flag inside the warning window.

| Tier (test) | Precision | Recall | Caught | Missed | Missed % | False alarms |
|---|---|---|---|---|---|---|
| Warn | 27.0% | 62.5% | 925 | 554 | 37.5% | 2,506 |
| Cordon | 33.5% | 56.6% | 837 | 642 | 43.4% | 1,662 |
| Migrate | 54.8% | 35.1% | 519 | 960 | 64.9% | 428 |
| Drain | 75.8% | 3.2% | 47 | 1,432 | 96.8% | 15 |

The tiers nest: a cordon drive is always a warn drive. Warn is non-disruptive, so its 2,506 false
alarms cost a watchlist entry each; the 1,662 false cordons are real actions. The goal (90%
precision at 10% or more recall) is still not met at any operating point in this section.

**The cascade with a wider Stage 1 net** (2026-11-06, Section 4.12 and
`docs/cascade_wide_net.md`, MLflow `c05a109a`). Test, means over 3 seeds. Stage 1 is refitted
in each seed rather than taken from the frozen model, so its 10% row (59.4%, 171 caught) differs
slightly from the production LightGBM row above. Compare these rows with each other, not with the
first table. **No net was adopted by that rule**: it kept the 50% net (`candidate_recall: 0.5`),
because every wider net caught slightly fewer drives at 60% recall, and the decision rule fixed
before the run required recall not to drop. On 2026-11-06 the 80% net was adopted anyway, post
hoc, and run on Q3 2026 (Section 1.1.4), where its gain is weaker and it is not confirmed; the
rows below labelled "production setting" are the 50% net as it was then.

| Model | Recall level | Precision | Recall | Caught | Missed % | False alarms |
|---|---|---|---|---|---|---|
| Stage 1 alone | 10% | 59.4% | 11.5% | 171 | 88.5% | 117 |
| Cascade, 50% net (production setting) | 10% | 61.7% | 14.2% | 210 | 85.8% | 131 |
| Cascade, 70% net | 10% | 64.5% | 13.0% | 192 | 87.0% | 106 |
| Cascade, 80% net | 10% | 64.3% | 11.9% | 177 | 88.1% | 99 |
| Cascade, 90% net | 10% | 64.0% | 12.5% | 185 | 87.5% | 104 |
| Stage 1 alone (= 50% net) | 60% | 22.8% | 64.5% | 953 | 35.5% | 3,228 |
| Cascade, 70% net | 60% | 23.8% | 64.2% | 950 | 35.8% | 3,038 |
| Cascade, 80% net | 60% | 24.8% | 64.3% | 951 | 35.7% | 2,894 |
| Cascade, 90% net | 60% | 24.7% | 63.8% | 943 | 36.2% | 2,873 |

- At 60% recall, the 80% net removes about 330 false alarms per test window for 2 fewer drives
  caught. It is the candidate for a confirmatory run on unused data.
- A failing drive here counts as caught if it is flagged inside its 30-day window. As in the
  first table, positive rows run from 1 to 30 days before failure, so every catch had at least a
  day's notice.

### 1.1.4 Q1+Q2 2026 to Q3 2026: three horizons, cascade and survival Stage 2 (2026-11-06)

Three LightGBM two-stage runs trained on identical rows (80% of drives,
2026-01-01 to 05-01; the other 20% of drives are the validation holdout over the
same dates) and tested on Q3 2026, a quarter nothing in the pipeline had seen.
Each horizon tests up to the last day its label is observed (`observation_end`
minus the horizon). The method was written before the runs
(`docs/q3_horizon_and_cascade_run.md`, sections 1-6); the results below are its
section 7. The three runs are frozen in `frozen_runs/<run id>/` with spec,
tiers, both stages, figures and checksums.

**Training reports** (test, per drive, thresholds chosen on validation; each
model against its own labels, so the columns are not a like-for-like comparison):

| | 30-day (`c459046e`) | 44-day (`a2cd06d5`) | 60-day (`804a20ce`) |
|---|---|---|---|
| Test window (Q3 2026) | 07-01 .. 08-31 (62 d) | 07-01 .. 08-17 (48 d) | 07-01 .. 08-01 (32 d) |
| Failing / healthy test drives | 1,105 / 367,583 | 1,106 / 363,685 | 1,117 / 359,895 |
| **Primary threshold: precision** [95% CI] | **59.0%** [52.3, 65.5] | **62.6%** [55.3, 69.4] | **63.3%** [55.7, 70.6] |
| **Primary threshold: recall** [95% CI] | **12.5%** [10.5, 14.3] | **9.9%** [8.2, 11.7] | **9.0%** [7.4, 10.7] |
| Caught / missed / false alarms | 138 / 967 / 96 | 109 / 997 / 65 | 100 / 1,017 / 58 |
| Validation precision / recall (same point) | 75.0% / 10.0% | 81.3% / 11.5% | 83.6% / 10.6% |
| Drive AUROC / AUPRC | 0.926 / 0.288 | 0.925 / 0.298 | 0.919 / 0.300 |
| Recall at 0.1% false-alarm rate | 30.4% | 31.0% | 29.5% |
| Warn tier: precision / recall | 17.3% / 60.9% | 20.2% / 58.0% | 23.7% / 53.4% |
| Cordon tier: precision / recall | 34.8% / 42.4% | 38.8% / 40.1% | 45.0% / 33.6% |
| Migrate = drain tier: precision / recall (drives) | 33.3% / 0.2% (6) | 70.3% / 2.4% (37) | 80.0% / 0.7% (10) |
| Stage 1 (0.8 net) recall on test / drives passed | 79.9% / 6.3% | 81.7% / 6.2% | 78.5% / 5.2% |
| Stage 2 gain at the primary point [95% CI] | +4.2 [-0.1, +8.5] | +1.1 [-5.0, +6.9] | -3.8 [-10.5, +3.0] |
| Median warning lead time | 20 days | 22.5 days | 20 days |
| Trees: Stage 1 / Stage 2 | 310 / 74 | 225 / 201 | 281 / 54 |

- The stated goal (90% precision at >= 10% recall) is **not met**: 59-63% at
  9-12.5% recall. The 30-day run was the model `score-fleet` and the agent used
  (`primary_horizon_days: 30`, latest run for the horizon) until the chronological run of Section 1.1.9.
- Validation shows 15-20 points more precision than test in every run. That is
  **the base rate, not overfitting** (Section 1.1.5): validation spans 121 days
  in which 0.59% of drives fail, test 62 days with 0.30%. The ranking
  transferred intact (AUROC 0.922 on validation, 0.926 on test; the same
  recall at a matched false-alarm rate), and test precision restated at the
  validation base rate is 73.9% against validation's 75.0%.
- Precision at the strict operating points rises with the horizon, but the
  paired comparison below shows that is the base rate, not the model.
- The 0.8 Stage 1 net kept 79-82% of failing Q3 drives, as it did on
  validation; it passes 5-6% of drives to Stage 2 (the drift signal recorded in
  `frozen_spec.json`).

**Figures** from the frozen runs (`frozen_runs/<run id>/figures/`; every run
also has train, in-sample and optimistic, and validation versions). Per drive,
Q3 2026 test. The precision-recall curve is the drive-level curve (solid) and
the drive-day curve (dashed), with the primary threshold, the action tiers and
the top-K points marked; the dotted line is the base rate. The confusion
matrices show drive counts and the share of failing and of healthy drives in
each cell at the primary threshold and each tier. Curves are thinned to about
2,000 points before drawing, which smooths the steep high-precision tip, so a
marker there (e.g. the primary point on the validation curve below) can sit a
few points off the line; the marker values, which come from the report, are
exact.

*30-day model, run `c459046e`*

| Precision-recall (test) | Confusion matrices (test) |
|---|---|
| ![30-day model: test precision-recall](figures/q3_2026/model_h30_test_precision_recall.png) | ![30-day model: test confusion matrices](figures/q3_2026/model_h30_test_confusion.png) |

*44-day model, run `a2cd06d5`*

| Precision-recall (test) | Confusion matrices (test) |
|---|---|
| ![44-day model: test precision-recall](figures/q3_2026/model_h44_test_precision_recall.png) | ![44-day model: test confusion matrices](figures/q3_2026/model_h44_test_confusion.png) |

*60-day model, run `804a20ce`*

| Precision-recall (test) | Confusion matrices (test) |
|---|---|
| ![60-day model: test precision-recall](figures/q3_2026/model_h60_test_precision_recall.png) | ![60-day model: test confusion matrices](figures/q3_2026/model_h60_test_confusion.png) |

Validation curves and matrices (the same thresholds on the holdout that chose
them) sit beside these in each bundle; the precision gap between the two is
mostly the higher validation base rate (above and Section 1.1.5). For
example, the 30-day model on validation:

| Precision-recall (validation) | Confusion matrices (validation) |
|---|---|
| ![30-day model: validation precision-recall](figures/q3_2026/model_h30_validation_precision_recall.png) | ![30-day model: validation confusion matrices](figures/q3_2026/model_h30_validation_confusion.png) |

**Horizon comparison, paired** (`scripts/compare_horizons.py`; every model
scored on the same 361,012 drives in 2026-07-01 .. 08-01, 1,000 drive
resamples; `data/audit/horizon_q3/`). Scored against the 30-day labels,
777 failing drives:

| Model | AUROC [gap vs 30-day, 95%] | Recall at 0.1% false alarms [gap] | Recall at 0.5% false alarms [gap] | Median lead at 0.1% |
|---|---|---|---|---|
| 30-day | 0.916 | 30.6% | 51.7% | 14 days |
| 44-day | 0.918 [-0.001, +0.006] | 30.9% [-1.4, +1.9] | 52.1% [-0.9, +1.7] | 15 days |
| 60-day | 0.919 [-0.001, +0.008] | 29.6% [-2.9, +0.6] | 52.9% [-0.3, +2.8] | 15 days |

The same holds against the 44- and 60-day labels (AUROC gaps +0.002 to
+0.003, recall gaps within 1.3 points, all intervals including 0). Precision
moves with the label definition, not the model:

| 30-day model scored against | Base rate | Precision at 0.1% false alarms | Recall |
|---|---|---|---|
| 30-day labels | 0.215% | 40.1% | 30.6% |
| 44-day labels | 0.264% | 44.8% | 30.1% |
| 60-day labels | 0.309% | 49.0% | 30.9% |

Figures (drive precision-recall curves for the three models on the same
drives, and confusion matrices at the 0.1% false-alarm rate; `docs/figures/q3_2026/`).
The curves overlap: no horizon dominates.

*Scored against the 30-day labels (777 failing drives)*

| Precision-recall | Confusion matrices at 0.1% false alarms |
|---|---|
| ![All three models against the 30-day labels: precision-recall](figures/q3_2026/horizon_labels_30d_precision_recall.png) | ![Confusion matrices against the 30-day labels](figures/q3_2026/horizon_labels_30d_confusion.png) |

*Scored against the 44-day labels (952 failing drives)*

| Precision-recall | Confusion matrices at 0.1% false alarms |
|---|---|
| ![All three models against the 44-day labels: precision-recall](figures/q3_2026/horizon_labels_44d_precision_recall.png) | ![Confusion matrices against the 44-day labels](figures/q3_2026/horizon_labels_44d_confusion.png) |

*Scored against the 60-day labels (1,117 failing drives)*

| Precision-recall | Confusion matrices at 0.1% false alarms |
|---|---|
| ![All three models against the 60-day labels: precision-recall](figures/q3_2026/horizon_labels_60d_precision_recall.png) | ![Confusion matrices against the 60-day labels](figures/q3_2026/horizon_labels_60d_confusion.png) |

**Decision: 30 days stays the primary horizon.** No longer horizon ranks
drives better, catches more at a matched false-alarm rate, or warns earlier
(14-15 days median lead for all three). Section 2.4's hypothesis is answered.

**Cascade and survival Stage 2** (`make experiment-model ... --two-stage
--stage2-kinds lightgbm cox aft`, 3 seeds per horizon, paired drive
bootstrap; `data/audit/cascade_q3_h<horizon>/`, MLflow `f760b06d`,
`a4f74561`, `cabc3023`). Cascade minus Stage 1 alone, test precision points,
mean over seeds, with the number of seeds whose 95% interval lies above / below
0:

| Horizon | Stage 2 variant (net) | 10% recall | 35% | 60% | 70% |
|---|---|---|---|---|---|
| 30 | LightGBM (0.5, the old net) | +3.8 (1 / 0) | -2.5 (0 / 3) | not reached | not reached |
| 30 | **LightGBM (0.8)** | **+5.1** (1 / 0) | +0.6 (0 / 0) | -0.2 (1 / 2) | +0.2 (2 / 1) |
| 30 | Cox (0.8) | +4.5 (0 / 0) | -0.9 (0 / 1) | +0.2 (1 / 1) | +0.5 (2 / 0) |
| 30 | AFT (0.8) | -6.5 (0 / 2) | -6.6 (0 / 3) | -2.8 (0 / 3) | -1.7 (0 / 3) |
| 44 | LightGBM (0.8) | -0.5 (0 / 0) | +0.6 (1 / 0) | -0.1 (1 / 1) | -0.8 (0 / 2) |
| 44 | Cox (0.8) | +4.2 (1 / 0) | -0.1 (0 / 0) | -0.3 (1 / 1) | -0.1 (0 / 1) |
| 44 | AFT (0.8) | -2.3 (0 / 0) | -7.6 (0 / 3) | -3.2 (0 / 3) | -1.7 (0 / 3) |
| 60 | LightGBM (0.8) | -1.3 (0 / 1) | +1.8 (2 / 0) | +1.3 (3 / 0) | -0.8 (0 / 2) |
| 60 | Cox (0.8) | +0.9 (0 / 0) | +0.6 (1 / 1) | -0.1 (0 / 1) | -0.3 (0 / 2) |
| 60 | AFT (0.8) | -5.8 (0 / 1) | -6.7 (0 / 3) | -3.3 (0 / 3) | -1.8 (0 / 3) |

- **Above 20% recall no Stage 2 beats Stage 1 alone by more than about 1
  point**, in any horizon. The precision-recall curves lie on top of each other
  past 30% recall. The 60-day LightGBM's +1.3 at 60% (3/3 seeds) loses 0.8 at
  70% (2/3 below 0).
- **The 0.8 net is not confirmed.** Its strict-end gain is +5.1 points at 10%
  recall for 30 days with only 1 of 3 seeds above 0, and absent for 44 and 60
  days. It is not worse than the 0.5 net, which loses 2.5 points at 35% recall
  in 3 of 3 seeds. `candidate_recall` stays 0.8 (section 6 of the run document
  gives the rule any future untouched data must apply).
- **Cox matches the LightGBM Stage 2** within about 1 point everywhere, with no
  consistent sign; its C-index on the test candidates equals Stage 1's (0.90).
- **AFT is worse at every level in every horizon** (2-8 points, 3/3 seeds): its
  validation thresholds do not carry to test. Not a candidate.
- The ceiling held: Stage 1 at the 0.8 cutoff keeps 79-81% of failing test
  drives, and nothing above it changes.

Generated tables (same command as Section 1.1.3, `--cascade` with each
horizon's `experiment_two_stage.json`; 10%, 35% and 60% levels):

30-day:

| Model | Recall level | Precision | Recall | Caught | Missed % | False alarms |
|---|---|---|---|---|---|---|
| Stage 1 alone | 10% | 56.5% | 11.2% | 123 | 88.8% | 97 |
| Cascade, 50% net | 10% | 60.3% | 9.7% | 107 | 90.3% | 72 |
| Cascade, 80% net (production setting) | 10% | 61.7% | 10.4% | 115 | 89.6% | 72 |
| Cascade, 80% net, Cox Stage 2 | 10% | 61.0% | 15.7% | 173 | 84.3% | 113 |
| Cascade, 80% net, AFT Stage 2 | 10% | 50.0% | 20.5% | 227 | 79.5% | 246 |
| Stage 1 alone | 35% | 41.6% | 37.5% | 414 | 62.5% | 582 |
| Cascade, 50% net | 35% | 39.1% | 34.8% | 384 | 65.2% | 599 |
| Cascade, 80% net (production setting) | 35% | 42.3% | 36.3% | 401 | 63.7% | 548 |
| Cascade, 80% net, Cox Stage 2 | 35% | 40.7% | 37.0% | 408 | 63.0% | 594 |
| Cascade, 80% net, AFT Stage 2 | 35% | 35.0% | 41.4% | 457 | 58.6% | 849 |
| Stage 1 alone (= 50% net) | 60% | 20.1% | 59.2% | 654 | 40.8% | 2,600 |
| Cascade, 80% net (production setting) | 60% | 19.9% | 58.6% | 648 | 41.4% | 2,605 |
| Cascade, 80% net, Cox Stage 2 | 60% | 20.3% | 58.3% | 644 | 41.7% | 2,528 |
| Cascade, 80% net, AFT Stage 2 | 60% | 17.3% | 61.6% | 681 | 38.4% | 3,260 |

44-day:

| Model | Recall level | Precision | Recall | Caught | Missed % | False alarms |
|---|---|---|---|---|---|---|
| Stage 1 alone | 10% | 59.0% | 9.9% | 110 | 90.1% | 77 |
| Cascade, 50% net | 10% | 61.7% | 7.8% | 87 | 92.2% | 54 |
| Cascade, 80% net (production setting) | 10% | 58.4% | 15.4% | 171 | 84.6% | 121 |
| Cascade, 80% net, Cox Stage 2 | 10% | 63.2% | 16.1% | 178 | 83.9% | 115 |
| Cascade, 80% net, AFT Stage 2 | 10% | 56.7% | 15.6% | 173 | 84.4% | 133 |
| Stage 1 alone | 35% | 45.2% | 33.1% | 366 | 66.9% | 443 |
| Cascade, 50% net | 35% | 45.7% | 30.2% | 334 | 69.8% | 399 |
| Cascade, 80% net (production setting) | 35% | 45.9% | 32.7% | 361 | 67.3% | 427 |
| Cascade, 80% net, Cox Stage 2 | 35% | 45.1% | 35.1% | 388 | 64.9% | 472 |
| Cascade, 80% net, AFT Stage 2 | 35% | 37.7% | 41.6% | 460 | 58.4% | 761 |
| Stage 1 alone (= 50% net) | 60% | 23.2% | 56.2% | 622 | 43.8% | 2,062 |
| Cascade, 80% net (production setting) | 60% | 23.1% | 55.7% | 616 | 44.3% | 2,056 |
| Cascade, 80% net, Cox Stage 2 | 60% | 22.9% | 56.5% | 625 | 43.5% | 2,109 |
| Cascade, 80% net, AFT Stage 2 | 60% | 20.0% | 58.7% | 650 | 41.3% | 2,603 |

60-day:

| Model | Recall level | Precision | Recall | Caught | Missed % | False alarms |
|---|---|---|---|---|---|---|
| Stage 1 alone | 10% | 69.6% | 8.4% | 94 | 91.6% | 41 |
| Cascade, 50% net | 10% | 68.5% | 10.2% | 114 | 89.8% | 52 |
| Cascade, 80% net (production setting) | 10% | 68.4% | 11.4% | 127 | 88.6% | 59 |
| Cascade, 80% net, Cox Stage 2 | 10% | 70.6% | 13.4% | 150 | 86.6% | 63 |
| Cascade, 80% net, AFT Stage 2 | 10% | 63.8% | 16.7% | 186 | 83.3% | 113 |
| Stage 1 alone | 35% | 49.6% | 28.7% | 320 | 71.3% | 327 |
| Cascade, 50% net | 35% | 49.2% | 28.6% | 320 | 71.4% | 332 |
| Cascade, 80% net (production setting) | 35% | 51.5% | 28.0% | 312 | 72.0% | 296 |
| Cascade, 80% net, Cox Stage 2 | 35% | 50.3% | 31.2% | 349 | 68.8% | 346 |
| Cascade, 80% net, AFT Stage 2 | 35% | 43.0% | 35.8% | 399 | 64.2% | 530 |
| Stage 1 alone (= 50% net) | 60% | 26.6% | 50.9% | 568 | 49.1% | 1,570 |
| Cascade, 80% net (production setting) | 60% | 27.9% | 49.6% | 554 | 50.4% | 1,431 |
| Cascade, 80% net, Cox Stage 2 | 60% | 26.5% | 51.5% | 575 | 48.5% | 1,600 |
| Cascade, 80% net, AFT Stage 2 | 60% | 23.2% | 54.7% | 611 | 45.3% | 2,019 |

Figures (seed 0 of each experiment; the tables above average three seeds;
`docs/figures/q3_2026/`). The curves of Stage 1 alone and every Stage 2 kind
coincide above about 30% recall; the markers are the 10% and 60% recall levels
(thresholds from validation, so a survival model's marker lands at a different
recall on test). The confusion matrices give the counts behind each marker.

| 30-day | 44-day | 60-day |
|---|---|---|
| ![Cascade precision-recall, 30-day](figures/q3_2026/cascade_h30_precision_recall.png) | ![Cascade precision-recall, 44-day](figures/q3_2026/cascade_h44_precision_recall.png) | ![Cascade precision-recall, 60-day](figures/q3_2026/cascade_h60_precision_recall.png) |

*30-day, confusion matrices at the 10% and 60% recall levels*

![Cascade confusion matrices, 30-day](figures/q3_2026/cascade_h30_confusion.png)

*44-day, confusion matrices at the 10% and 60% recall levels*

![Cascade confusion matrices, 44-day](figures/q3_2026/cascade_h44_confusion.png)

*60-day, confusion matrices at the 10% and 60% recall levels*

![Cascade confusion matrices, 60-day](figures/q3_2026/cascade_h60_confusion.png)

**Commands that produced Section 1.1.4** (all from the repository root, 2026-11-06;
times are IST, the access-log and log-file times are UTC; `ARGS`-style options are
passed through `make` as shown). Each step names the code commit it ran at.

*Data refresh to include Q3 2026.* Bronze, silver and gold from before the ingest
were first copied to `data/tmp/backup_pre_q3_20261106/` (local, not committed).

| # | Command | Code | What it did |
|---|---|---|---|
| 1 | `make download-backblaze ARGS="--quarters Q3_2026"` | `e226bdb` | Downloaded the Q3 2026 archive |
| 2 | `make ingest-backblaze ARGS="--start-date 2026-07-01 --end-date 2026-09-30"` | `e226bdb` | Bronze for July to September (92 days) |
| 3 | `make build-silver` | `5a93d86` | Silver; `build_drive_metadata` in 8 hash partitions (`resource_limits.drive_metadata_partitions`) to stay under the 20 GB cap |
| 4 | `make build-features` | `f8bab86` | Gold features, rebuilt after the fix that computes the model-family z-score statistics and each model's expected attributes on rows before `sealed_start` only (the first build, before the fix, was replaced; the code was committed after the rebuild started) |
| 5 | `make build-labels` | `edeb1b3` | Labels for horizons 30, 44, 60 with a 20% drive holdout, at 14:49 |

*Training* (`data/audit/q3_logs/run_q3.sh` in this order; code `edeb1b3`, the two
later runs also saw the docs-only commits `b81a0ff` and `9dbadd8`, which is why
access-log lines 115 and 116 show `9dbadd8`):

```bash
make train TRAIN_TAG=h30_q1q2_q3 TRAIN_ARGS="--horizon-days 30 --keep-work-dir --save-scores"   # line 114, run c459046e
make train TRAIN_TAG=h44_q1q2_q3 TRAIN_ARGS="--horizon-days 44 --keep-work-dir --save-scores"   # line 115, run a2cd06d5
make train TRAIN_TAG=h60_q1q2_q3 TRAIN_ARGS="--horizon-days 60 --keep-work-dir --save-scores"   # line 116, run 804a20ce
```

Kept work directories (`data/tmp/`, local): `train_model_frame_fag3o60h` is the 30-day
run, `train_model_frame_ff5ejt7a` the 44-day, `train_model_frame_xjxdieoe` the 60-day.
Score tables: `data/tmp/lightgbm_scores_h<H>_h<H>_q1q2_q3.parquet`.

*Horizon comparison* (code `6c61e35`, line 117):

```bash
uv run python scripts/compare_horizons.py \
    --scores 30=data/tmp/lightgbm_scores_h30_h30_q1q2_q3.parquet \
             44=data/tmp/lightgbm_scores_h44_h44_q1q2_q3.parquet \
             60=data/tmp/lightgbm_scores_h60_h60_q1q2_q3.parquet
```

*Cascade and survival Stage 2* (`data/audit/q3_logs/run_cascade.sh`, 3 seeds each, lines
118-126; code `6c61e35` for the 30-day seeds 0-1 and `3bfe609` after, which changed only
config comments, docs and a docstring; nets, Stage 2 kinds, survival parameters and
seeds come from `configs/model.yaml` `model.two_stage.experiment`):

```bash
make experiment-model EXPERIMENT_ARGS="--work-dir data/tmp/train_model_frame_fag3o60h --variants --skip-baseline --two-stage --two-stage-out data/audit/cascade_q3_h30"
make experiment-model EXPERIMENT_ARGS="--work-dir data/tmp/train_model_frame_ff5ejt7a --variants --skip-baseline --two-stage --two-stage-out data/audit/cascade_q3_h44"
make experiment-model EXPERIMENT_ARGS="--work-dir data/tmp/train_model_frame_xjxdieoe --variants --skip-baseline --two-stage --two-stage-out data/audit/cascade_q3_h60"
```

*Tables and figures in this section:*

```bash
# generated cascade tables (10%, 35% and 60% levels), one per horizon
make merged-tables REPORT=frozen_runs/fb58d9576c6146ba94c13389005fa15b/merged_evaluation_report.json \
    TABLES_ARGS="--cascade data/audit/cascade_q3_h30/experiment_two_stage.json --cascade-levels 0.10 0.35 0.60"
# (repeat with cascade_q3_h44 and cascade_q3_h60)
# figures embedded above: copies of the seed-0 cascade and horizon-comparison figures
cp data/audit/cascade_q3_h<H>/figures/cascade_{precision_recall,confusion}_seed0.png docs/figures/q3_2026/   # renamed cascade_h<H>_*.png
cp data/audit/horizon_q3/figures/labels_<H>d_{precision_recall,confusion}.png docs/figures/q3_2026/horizon_labels_<H>d_*.png
```

*Frozen bundles.* `frozen_runs/<run id>/` were assembled by following the steps in
`frozen_runs/README.md` ("Adding a run") with an inline script that is not kept in the
repository; every file is checked by `cd frozen_runs/<run id> && sha256sum -c SHA256SUMS`.

*Test looks:* `data/audit/test_access_log.jsonl` lines 114-126 (3 training runs, 1
horizon comparison, 9 cascade seeds).

**More figures from the Q3 runs.** The funnel of the 30-day model from the fleet to each operating point:
failing drives reached (left), healthy drives flagged (centre, log scale) and precision (right) at the Stage 1
net and at each threshold of the combined score. It is drawn by `scripts/plot_cascade_funnel.py` from the counts
of Sections 1.1.4, 1.1.5 and 1.9; no data is read.

![The two-stage funnel of the 30-day model on Q3 2026](figures/q3_2026/cascade_funnel_h30.png)

The validation and train figures of the other runs, for completeness (the 30-day validation figures are above).
**Train is in-sample and optimistic**: the model saw those rows. The curve is the drive-level curve (solid) and the
drive-day curve (dashed), with the primary threshold, the tiers and the top-K points marked.

*44-day model, run `a2cd06d5`*

| Precision-recall | Confusion matrices |
|---|---|
| ![44-day model: validation precision-recall](figures/q3_2026/model_h44_validation_precision_recall.png) | ![44-day model: validation confusion matrices](figures/q3_2026/model_h44_validation_confusion.png) |

| Precision-recall (train, in-sample) | Confusion matrices (train, in-sample) |
|---|---|
| ![44-day model: train precision-recall (in-sample)](figures/q3_2026/model_h44_train_precision_recall.png) | ![44-day model: train confusion matrices (in-sample)](figures/q3_2026/model_h44_train_confusion.png) |

*60-day model, run `804a20ce`*

| Precision-recall | Confusion matrices |
|---|---|
| ![60-day model: validation precision-recall](figures/q3_2026/model_h60_validation_precision_recall.png) | ![60-day model: validation confusion matrices](figures/q3_2026/model_h60_validation_confusion.png) |

| Precision-recall (train, in-sample) | Confusion matrices (train, in-sample) |
|---|---|
| ![60-day model: train precision-recall (in-sample)](figures/q3_2026/model_h60_train_precision_recall.png) | ![60-day model: train confusion matrices (in-sample)](figures/q3_2026/model_h60_train_confusion.png) |

*30-day model, run `c459046e`: train (in-sample)*

| Precision-recall (train, in-sample) | Confusion matrices (train, in-sample) |
|---|---|
| ![30-day model: train precision-recall (in-sample)](figures/q3_2026/model_h30_train_precision_recall.png) | ![30-day model: train confusion matrices (in-sample)](figures/q3_2026/model_h30_train_confusion.png) |

### 1.1.4a A stacked Stage 2: LightGBM + Cox (run 2026-11-06, small strict-end gain, not confirmed, outputs frozen)

Question: does a blend of the LightGBM and Cox Stage 2 re-rank the Stage 1
candidates better than either alone? Section 1.1.4 found Cox matches LightGBM
within about 1 point at every level, so any gain would sit at the strict end.

**Method.** A new Stage 2 kind, `stack` (`src/models/stacking.py`), blends the
two Stage 2 models already fitted for the same net; nothing is retrained. Each
member's score becomes its rank against that member's validation candidate
scores (`src/models/ensemble.py::validation_rank`, so test is not used), and
the weights are searched on a 0.1 simplex grid for drive-level average
precision on the validation candidates. The members early-stopped on the same
validation rows, so the blend's validation score is optimistic; only the paired
test comparison counts. A stack is compared, not deployed (`log_two_stage`
accepts a LightGBM Stage 2 only). Same settings as Section 1.1.4: nets 0.5 and
0.8, survival nets 0.8, 3 seeds, paired drive bootstrap against Stage 1 alone
and against the LightGBM Stage 2 (`paired_vs_lightgbm`).

**Commands.** The Q3 runs below read the kept work directories of the three
Q1+Q2 -> Q3 training runs (`data/tmp/train_model_frame_fag3o60h` for 30 days,
`ff5ejt7a` for 44, `xjxdieoe` for 60). Run from the repository root:

```bash
# 1. The runs this one repeats (Section 1.1.4); scripts as run on 2026-11-06:
bash data/audit/q3_logs/run_q3.sh        # build-labels, then make train per horizon
                                         #   TRAIN_ARGS="--horizon-days H --keep-work-dir --save-scores"
bash data/audit/q3_logs/run_cascade.sh   # make experiment-model ... --two-stage, kinds from config

# 2. The stacked run: lightgbm + cox + stack, per horizon
bash data/audit/stack_q3_logs/run_stack.sh "$PWD"
#   which runs, for H in 30 (fag3o60h), 44 (ff5ejt7a), 60 (xjxdieoe):
make experiment-model EXPERIMENT_ARGS="--work-dir data/tmp/train_model_frame_<dir> \
  --variants --skip-baseline --two-stage --stage2-kinds lightgbm cox stack \
  --two-stage-out data/audit/stack_q3_h<H>"

# 3. Tests of the new code
uv run pytest tests/unit/test_two_stage.py
```

The three horizons are the three frozen runs of Section 1.1.4. The experiment
reads the data and kept work directory of each and refits Stage 1 and the Stage 2
models per seed; it does not load the frozen models (`frozen_runs/README.md`).

| Horizon | Frozen run folder (`frozen_runs/<id>/`) | Tag | Kept work dir | Stack output |
|---|---|---|---|---|
| 30 days | `c459046e4f1645169151e7be25ff064d` (the previous model) | `h30_q1q2_q3` | `fag3o60h` | `data/audit/stack_q3_h30/` |
| 44 days | `a2cd06d53e624c09b0d12f81076def8a` | `h44_q1q2_q3` | `ff5ejt7a` | `data/audit/stack_q3_h44/` |
| 60 days | `804a20cec10048abb1bc3ccf510f96e1` | `h60_q1q2_q3` | `xjxdieoe` | `data/audit/stack_q3_h60/` |

Each run appends a line to `data/audit/test_access_log.jsonl` and writes
`experiment_results.json` into the work directory, as the Section 1.1.4 run
did. Outputs: `data/audit/stack_q3_h30/`, `_h44/`, `_h60/` (`tables.md`,
`experiment_two_stage.json`, `figures/`, `code.patch` = the uncommitted diff at
launch) and `data/audit/stack_q3_logs/` (the launcher and one log per horizon).
The table headed "Survival Stage 2 against the LightGBM Stage 2" also lists the
stack; the numbers are right, the heading predates the stack kind.

**Results** (Q3 2026 test, per drive, 0.8 net, mean of 3 seeds, thresholds from
validation; run 2026-11-06 20:12-21:37 IST; the LightGBM and Cox rows reproduce
the Section 1.1.4 tables exactly, so the repeat is consistent with that run).
Precision / recall at each recall level; the last column is the stack minus
the LightGBM Stage 2 in **precision points only**, with how many of the 3 seeds
have the paired 95% interval above / below 0. Read it with the recall columns
beside it and with the two tables below: each model's threshold is set on
validation for a recall target, so on test the models land at different recall
and flag different numbers of drives, and precision alone is not a fair
comparison between them (the 60-day 10% row is the clearest case):

| Horizon | Level | Stage 1 alone | LightGBM Stage 2 | Cox | Stack | Stack minus LightGBM |
|---|---|---|---|---|---|---|
| 30 | 10% | 56.5% | 61.7% / 10.4% | 61.0% / 15.7% | **64.9% / 11.6%** | +3.2 (1 / 0) |
| 30 | 35% | 41.6% | 42.3% / 36.3% | 40.7% / 37.0% | 41.7% / 37.2% | -0.5 (0 / 0) |
| 30 | 60% | 20.1% | 19.9% / 58.6% | 20.3% / 58.3% | 19.9% / 58.9% | 0.0 (0 / 0) |
| 44 | 10% | 59.0% | 58.4% / 15.4% | 63.2% / 16.1% | **64.6% / 14.1%** | +6.1 (3 / 0) |
| 44 | 35% | 45.2% | 45.9% / 32.7% | 45.1% / 35.1% | 45.9% / 34.2% | 0.0 (0 / 0) |
| 44 | 60% | 23.2% | 23.1% / 55.7% | 22.9% / 56.5% | 23.4% / 56.2% | +0.3 (1 / 1) |
| 60 | 10% | 69.6% | 68.4% / 11.4% | 70.6% / 13.4% | 68.0% / 15.5% | -0.4 (0 / 0) |
| 60 | 35% | 49.6% | 51.5% / 28.0% | 50.3% / 31.2% | 52.0% / 29.8% | +0.6 (1 / 0) |
| 60 | 60% | 26.6% | 27.9% / 49.6% | 26.5% / 51.5% | 27.0% / 50.5% | -0.9 (0 / 3) |

**Both axes at the 10% level, per seed** (stack minus LightGBM Stage 2, points,
paired 95% interval in brackets; **bold** = interval entirely above 0, *italic*
= entirely below 0):

| Horizon | Seed | Precision | Recall | Drives caught, LightGBM / Cox / stack |
|---|---|---|---|---|
| 30 | 0 | +2.4 [-1.7, +6.6] | **+1.9** [+0.5, +3.2] | 120 / 221 / 141 |
| 30 | 1 | **+5.3** [+1.2, +9.8] | +0.5 [-0.6, +1.6] | 119 / 159 / 124 |
| 30 | 2 | +1.9 [-2.5, +6.0] | **+1.1** [+0.2, +2.0] | 107 / 140 / 119 |
| 44 | 0 | **+5.3** [+2.5, +8.4] | -0.8 [-1.7, +0.1] | 164 / 259 / 155 |
| 44 | 1 | **+8.8** [+4.6, +13.3] | -1.0 [-2.2, +0.2] | 142 / 148 / 131 |
| 44 | 2 | **+4.3** [+1.4, +7.6] | *-2.2* [-3.5, -0.9] | 206 / 126 / 182 |
| 60 | 0 | +3.5 [-0.4, +7.7] | **+3.8** [+2.5, +5.0] | 124 / 200 / 166 |
| 60 | 1 | -2.0 [-7.7, +3.5] | **+6.4** [+4.8, +8.0] | 123 / 123 / 194 |
| 60 | 2 | -2.8 [-7.1, +1.7] | **+2.1** [+1.1, +3.3] | 135 / 126 / 159 |

- 30 and 60 days: in every seed the stack is better on at least one axis and
  significantly worse on none. At 60 days it catches more drives in 3 / 3 seeds
  at a precision whose interval includes 0, which a precision-only reading (-0.4)
  hid. 44 days is a trade: higher precision in 3 / 3 seeds, but fewer drives
  caught in all three (significantly so in one).

**Matched budget: failing drives caught when exactly K drives are flagged**
(mean of 3 seeds; no thresholds involved; "seeds" = in how many of the 3 seeds
the stack catches more than that model):

| Horizon | K | LightGBM | Cox | Stack | Stack > LightGBM | Stack > Cox |
|---|---|---|---|---|---|---|
| 30 | 100 | 64.7 | 70.7 | 69.0 | 3 / 3 | 0 / 3 |
| 30 | 250 | 146.3 | 156.7 | 153.7 | 3 / 3 | 0 / 3 |
| 30 | 500 | 266.0 | 267.3 | 270.3 | 3 / 3 | 3 / 3 |
| 30 | 1,000 | 413.0 | 408.0 | 415.0 | 2 / 3 | 3 / 3 |
| 44 | 100 | 67.3 | 73.0 | 72.7 | 3 / 3 | 1 / 3 |
| 44 | 250 | 149.0 | 162.7 | 159.3 | 3 / 3 | 1 / 3 |
| 44 | 500 | 267.3 | 271.7 | 274.0 | 3 / 3 | 3 / 3 |
| 44 | 1,000 | 415.7 | 419.3 | 417.3 | 1 / 3 | 0 / 3 |
| 60 | 100 | 70.7 | 76.3 | 75.0 | 3 / 3 | 1 / 3 |
| 60 | 250 | 161.3 | 174.7 | 167.7 | 3 / 3 | 0 / 3 |
| 60 | 500 | 276.0 | 284.7 | 287.3 | 3 / 3 | 3 / 3 |
| 60 | 1,000 | 413.3 | 409.3 | 414.3 | 1 / 3 | 1 / 3 |

![Failing drives caught at the same number of drives flagged, Cox and the stack against the LightGBM Stage 2, three seeds per horizon](figures/q3_2026/stack_topk_caught.png)

*Q3 2026 test, 0.8 net. Each dot is one seed, the difference being taken within
the seed against the LightGBM Stage 2; the line is the mean over the 3 seeds. The
K drives are the highest-scored of each model, so no threshold is involved.
Drawn by `scripts/plot_stack_topk.py` from the saved `top_k` results of the three
stack folders; no new look at the test set.* Up to K = 500 the stack is above zero
in every seed in all three horizons (9 of 9 seed-and-K points each, +1 to +14);
Cox is above zero in 25 of 27, with a larger spread (up to +26 in a seed); from
K = 1,000 the differences are mixed in sign (stack -6 to +13, Cox -21 to +13).

**Reading.**
- **A small, consistent strict-end gain over LightGBM.** Flagging the same
  number of drives, the stack catches more failing drives than LightGBM at K =
  100, 250 and 500 in 3 / 3 seeds in all three horizons: about 4 to 11 more
  drives out of about 1,100 failing (0.4 to 1 point of recall). From K = 1,000
  there is no consistent difference, and above about 35% recall the curves
  coincide (the figures below).
- **At K = 100 and 250 the gain is Cox's, not the blend's.** Cox alone catches
  as many or more than the stack there (the stack beats Cox in 0 to 1 seeds). At
  K = 500 the stack beats both LightGBM and Cox in 3 / 3 seeds in every horizon,
  the only place a blend adds something over its better member.
- **The same applies to the 44-day precision gain:** Cox alone reaches 63.2% at
  the 10% level against 58.4% for LightGBM, so the stack's +6.1 is +1.4 over
  Cox.
- **Not confirmed, because the evidence is weaker than "3 / 3" sounds.** (1)
  The matched-K counts have no confidence intervals. (2) The three seeds share
  the same test drives, so they are not independent samples of the test set.
  (3) This is a second look at the same data after the precision-only reading
  and the rule suggested before the run (interval above 0 in at least 2 of 3
  seeds at both 10% and 35% recall, met by no horizon, written in conversation
  and not in a file) disagreed, so which view is "the" result was not fixed in
  advance. (4) Q3 is already a test set. Treat the K <= 500 gain as a lead.
- **The weights are not stable:** LightGBM / Cox 0.4 / 0.6, 0.5 / 0.5 and 0.6 /
  0.4 at 30 days; 0.5 / 0.5, 0.4 / 0.6 and 0.3 / 0.7 at 44; 0.5 / 0.5, 0.3 /
  0.7 and 0.5 / 0.5 at 60. Validation drive-level average precision of the
  stack is 0.544-0.547 (30), 0.573-0.581 (44), 0.587-0.596 (60), within about
  0.01 of either member and partly optimistic (members early-stopped on the
  same rows).
- **Not adopted.** The production Stage 2 stays the LightGBM at the 0.8 net
  (`c459046e` and the 44- and 60-day runs). A confirmation needs an untouched
  quarter, one stated metric (caught drives at a fixed number flagged, with a
  paired interval), Cox alone as a third arm, and the rules of
  `docs/q3_horizon_and_cascade_run.md` section 6.

**Figures** (seed 0 only; the table above averages three seeds; copies of
`data/audit/stack_q3_h<H>/figures/cascade_*_seed0.png` in `docs/figures/q3_2026/`,
named `stack_h<H>_*.png`). The precision-recall curves of Stage 1 alone, the 0.5
and 0.8 LightGBM nets, Cox and the stack coincide above about 35% recall; the
markers are the 10% and 60% recall levels, with thresholds from validation, so
each model's marker lands at a different test recall. The confusion matrices
give the counts behind each marker, and are exact.

**These curves cannot show the strict end, where the stack differs.** The figure
code draws about 2,000 of the roughly 360,000 points of each drive-level curve,
evenly spaced, so the highest-scored 500 drives, the region of the matched-budget
table below, are drawn with about three points and appear as straight segments
(the 60-day 0.8 LightGBM curve is one: its own 10% marker lies about 25 points
below it). Do not read differences below about 30% recall from them. Marker colours
follow matplotlib's cycle, not the curve they belong to (a green marker is not on
the green curve). Redrawing them needs the per-drive scores, which these runs did
not save. The matched-budget figure after the table uses the saved top-K counts
instead.

| 30-day | 44-day | 60-day |
|---|---|---|
| ![Stack precision-recall, 30-day](figures/q3_2026/stack_h30_precision_recall.png) | ![Stack precision-recall, 44-day](figures/q3_2026/stack_h44_precision_recall.png) | ![Stack precision-recall, 60-day](figures/q3_2026/stack_h60_precision_recall.png) |

![Stack confusion matrices, 30-day](figures/q3_2026/stack_h30_confusion.png)

![Stack confusion matrices, 44-day](figures/q3_2026/stack_h44_confusion.png)

![Stack confusion matrices, 60-day](figures/q3_2026/stack_h60_confusion.png)

**Frozen outputs.** Do not re-run into these folders (the runner refuses to
overwrite) and do not edit them. SHA-256 prefixes (first 16), full list in
`data/audit/stack_q3_logs/CHECKSUMS.sha256`; verify from the repository root
with `sha256sum -c data/audit/stack_q3_logs/CHECKSUMS.sha256`:

| File | SHA-256 (first 16) |
|---|---|
| `stack_q3_h30/experiment_two_stage.json` | `28e34940a6c1a904` |
| `stack_q3_h44/experiment_two_stage.json` | `2cebafd0a4210cac` |
| `stack_q3_h60/experiment_two_stage.json` | `38ec83854ab4e699` |
| `stack_q3_h30/tables.md`, `_h44/`, `_h60/` | `c4c275ba13058c8a`, `ffc7bfb976d6240d`, `34344e99f016b60c` |
| `stack_q3_logs/run_stack.sh` | `b44c437016a87086` |

These folders are tracked (`.gitignore`, `data/audit/README.md`); the checksums
let a later reader detect a changed file. MLflow runs: `5ab8f0bb` (30 days), `7a568b77` (44), `47d8ff0c` (60).

**Overlap check, not yet reproducible.** A drive-level comparison of the
`cox` and `lightgbm` columns of `data/tmp/merged/merged_scores_h30_h30_seed0.parquet`
(April-May test window, Cox as a standalone model, not as a Stage 2) found
Spearman 0.90 and, at a false-alarm rate of 1e-4, 22 failing drives shared of
54 (LightGBM) and 92 (Cox); at 1e-3, 322 shared of 397 and 415. That script
was a one-off in a scratch directory and is not in the repository.

### 1.1.5 Deep dive into the 30-day Q3 run (2026-11-06)

What sits under the 30-day numbers of Section 1.1.4: which failing drives are
missed and why, who the false alarms are, how stable Q3 was week by week, and
why validation precision runs above test. Frozen run `c459046e`, its own
thresholds (Stage 1 0.235, warn 0.653, cordon 0.836, primary 0.919), per drive
on Q3 2026 (1,105 failing and 367,583 healthy drives). Script
`scripts/deep_dive_q3.py`; outputs `data/audit/deep_dive_q3_h30/` (`tables.md`
holds every table, including the full week-by-week one). Test looks: lines
127 and 129 of the access log; line 128 is a run stopped before it computed
anything (it used the unfixed age column).

Commands (code `f2e1805`; line 129 also had the power-on-hours age fix that commit
`42c2a89` contains):

```bash
uv run python scripts/deep_dive_q3.py --run-dir frozen_runs/c459046e4f1645169151e7be25ff064d \
    --scores data/tmp/lightgbm_scores_h30_h30_q1q2_q3.parquet \
    --test-ids data/tmp/train_model_frame_fag3o60h/test_ids.parquet           # line 127 (age column unfixed)
# the same with --overwrite after the age fix                                 # line 129 (line 128: stopped early)
uv run python scripts/deep_dive_q3.py --run-dir x --scores x --test-ids x --figures-only   # redraw figures from the JSON, no test look
```

**Missed failures.** Each failing drive placed at the strictest point that
catches it. "Core counter" = the six priority SMART counters; "warned before
window" = flagged at warn more than 30 days before failing; lead = days from the
first alert at the group's own point to failure.

| Group | Drives | Share | Any core counter > 0 | Counter rose in window | Active defects (median) | Telemetry coverage | Power-on age (years, median) | Warned before window | Median lead (days) |
|---|---|---|---|---|---|---|---|---|---|
| caught at primary | 138 | 12.5% | 92.0% | 75.4% | 4324 | 0.83 | 5.5 | 42.8% | 14 |
| caught at cordon only | 331 | 30.0% | 96.7% | 72.2% | 1866 | 0.81 | 5.5 | 42.6% | 16 |
| caught at warn only | 204 | 18.5% | 99.5% | 66.7% | 703 | 0.95 | 5.2 | 43.1% | 21 |
| passed Stage 1, below warn | 210 | 19.0% | 82.4% | 38.6% | 40 | 0.99 | 3.6 | 12.9% | 26 |
| never passed Stage 1 | 222 | 20.1% | 21.6% | 1.4% | 0 | 0.96 | 2.9 | 0.0% | - |

![Where each failing drive stops, and its SMART evidence](figures/q3_2026/deep_dive_missed_failures.png)

- **The roughly 20% that Stage 1 never passes are silent.** 98.6% of them show
  no rise in any core counter in the 30 days before failing, with complete
  telemetry (coverage 0.96), so it is not missing data. Overall 21.2% of
  failing drives have every core counter at zero throughout; Stage 1 passes
  25.6% of them and 94.5% of the rest. That is the recall ceiling, and only new
  information can move it.
- **They are young:** median power-on age 2.9 years against 5.5 for drives
  caught at the primary threshold. Silent failures are mostly early-life ones.
- **Many catches come early:** 43% of caught drives were already flagged at
  warn more than 30 days before failing, which the 30-day label does not count.
- By family, the primary point is mostly Seagate; Western Digital reaches 78%
  at Stage 1 but 1.2% at primary, HGST 92% at Stage 1 and 82% at warn but 7% at
  primary:

| Family | Failing | Stage 1 recall | Warn recall | Primary recall | No core signal |
|---|---|---|---|---|---|
| Seagate HDD | 537 | 80.8% | 63.7% | 18.4% | 23.6% |
| Toshiba HDD | 247 | 71.7% | 54.7% | 10.5% | 26.7% |
| Western Digital HDD | 165 | 78.2% | 42.4% | 1.2% | 17.6% |
| HGST HDD | 153 | 92.2% | 82.4% | 7.2% | 5.9% |
| WUH721816ALE6L4 | 3 | 66.7% | 0.0% | 0.0% | 100.0% |

**False alarms.** The healthy drives flagged at each point. "Failed later" is
limited by the data, which ends 2026-09-30.

| Point | Flagged healthy | Still active | Removed without failure | Failed later | Any core counter > 0 (fleet) | Counter rose | Power-on age, years (fleet) |
|---|---|---|---|---|---|---|---|
| stage1 | 22,463 | 97.6% | 2.3% | 23 | 59.8% (8.9%) | 39.6% | 3.9 (3.5) |
| warn | 3,208 | 90.4% | 9.0% | 20 | 99.8% (8.9%) | 87.5% | 5.4 (3.5) |
| cordon | 877 | 79.6% | 18.5% | 17 | 99.3% (8.9%) | 86.7% | 5.7 (3.5) |
| primary | 96 | 60.4% | 35.4% | 4 | 97.9% (8.9%) | 81.2% | 5.5 (3.5) |

![What the false alarms are, by operating point](figures/q3_2026/deep_dive_false_alarm_outcomes.png)

- **False alarms are damaged drives, not noise:** 98-99.8% of those at warn and
  above have a non-zero core counter, against 8.9% of the healthy fleet, and
  they are older (median 5.4-5.7 years against 3.5).
- **The stricter the point, the more of its false alarms were removed from
  service anyway:** 2.3% at Stage 1, 9.0% at warn, 18.5% at cordon, 35.4% at
  primary. Counting removals as correct would take primary precision from 59%
  to about 74%; that is a definition to decide, not a result.
- **HGST is 4.2 times over-represented among warn false alarms**, Seagate 2.2
  times among primary ones:

| Family | Flagged | Share | Fleet share | Lift |
|---|---|---|---|---|
| HGST HDD | 925 | 28.8% | 6.9% | 4.2 |
| Seagate HDD | 884 | 27.6% | 30.3% | 0.9 |
| Toshiba HDD | 793 | 24.7% | 36.1% | 0.7 |
| Western Digital HDD | 604 | 18.8% | 25.7% | 0.7 |
| WUH721816ALE6L4 | 2 | 0.1% | 0.2% | 0.4 |

| Family | Flagged | Share | Fleet share | Lift |
|---|---|---|---|---|
| Seagate HDD | 64 | 66.7% | 30.3% | 2.2 |
| Toshiba HDD | 24 | 25.0% | 36.1% | 0.7 |
| HGST HDD | 8 | 8.3% | 6.9% | 1.2 |

**Week by week** (thresholds fixed; a drive is failing in a week if it has a
positive row in it; full table in `data/audit/deep_dive_q3_h30/tables.md`).
Primary recall stays at 6-8% and warn recall at 45-53% in all nine Q3 weeks;
primary precision is 36-43% in most weeks and 57-58% in the last two, as
failing drives per week fell from 461 to 352. Weekly figures are below the
62-day ones because each week is a shorter window with a lower base rate. The
share of drives passing Stage 1 rises from 3.4% to 3.8% across Q3 and is above
every validation week (2.0-3.4%) with no matching rise in failures: SMART
counters only accumulate, so more healthy drives look suspicious over time. A
2x drift threshold would never fire on this; a weekly trend check would.

![Week by week on Q3 and on validation](figures/q3_2026/deep_dive_weekly_stability.png)

**Validation against test.** The 15-20 point precision gap is the base rate,
not overfitting:

| | Window | Drives | Failing | Base rate | AUROC | Recall at 0.01% / 0.1% false alarms | Primary P / R / false-alarm rate | Warn P / R |
|---|---|---|---|---|---|---|---|---|
| validation | 121 d | 70,977 | 418 | 0.589% | 0.922 | 3.8% / 30.6% | 75.0% / 10.0% / 0.020% | 33.3% / 63.6% |
| validation, last 62 days | 62 d | 70,638 | 295 | 0.418% | 0.947 | 4.1% / 36.6% | 68.3% / 9.5% / 0.018% | 30.1% / 69.2% |
| test | 62 d | 368,688 | 1,105 | 0.300% | 0.926 | 4.2% / 30.4% | 59.0% / 12.5% / 0.026% | 17.3% / 60.9% |

| Point | Validation precision | Test precision | Test restated at the validation base rate | Validation restated at the test base rate |
|---|---|---|---|---|
| warn | 33.3% | 17.3% | 29.2% | 20.2% |
| cordon | 55.7% | 34.8% | 51.3% | 38.9% |
| primary | 75.0% | 59.0% | 73.9% | 60.4% |

![Validation against test, restated at the validation base rate](figures/q3_2026/deep_dive_validation_vs_test.png)

- **The ranking transferred intact:** AUROC 0.922 on validation and 0.926 on
  test, the same recall at matched false-alarm rates.
- **The base rate explains about 90% of the primary gap.** Validation spans
  121 days with 0.59% failing drives, test 62 days with 0.30%. At the
  validation base rate, test precision would be 73.9% (validation 75.0%).
- **Drives first seen after training** (18,698, 33 failing) have the same
  precision but lower recall (9% at primary and 52% at warn, against 13% and
  61%), probably because their features have less history. Suggestive only, on
  33 failing drives.

**Candidates these findings point to** (untested): a separate warn threshold
for HGST; reporting removed-without-failure drives as their own outcome when
judging alerts; a weekly trend monitor on the Stage 1 pass share; features that
could see early-life failures, the one group SMART does not reach.

### 1.1.6 Cluster-based action policy (2026-11-06; rule not passed)

Method, rule and results: `docs/cluster_action_policy.md`; outputs
`data/audit/cluster_policy_h30/`. The idea: cluster the Stage 1 suspects by SMART
signature (never the score or the vendor) and let the agent's action depend on
(tier, cluster) instead of the tier alone, judged on Q3 against the tier-only policy
with the rule written down before the Q3 look.

**Clusters** (GMM, 4 clusters, chosen on validation from a 35-candidate ablation by
stability and failure-rate separation within band; `tables.md`):

| Cluster | Name | Share of suspects (Q3) | Failure rate validation / Q3 | Action kind |
|---|---|---|---|---|
| C0 | no clear damage | 53.5% (49.6%) | 1.1% / 0.7% | watch |
| C1 | reallocated sectors rising, defect acceleration | 14.9% (14.3%) | 4.7% / 2.7% | replace |
| C2 | pending sectors, pending vs reallocated | 22.1% (23.6%) | 11.7% / 4.5% | migrate data |
| C3 | reallocated sectors rising, defect velocity | 9.6% (12.4%) | 33.4% / 16.1% | replace |

![What each cluster is](figures/q3_2026/cluster_signatures.png)

The clusters are stable (Q3 shares within a factor of 2 of validation, refit ARI
0.87) and separate risk from 1% to 33%. The action map, fixed on validation, moved
three cells, all down (C1 and C2 at warn, C2 at cordon):

![Failure rate per cluster and band on validation, moved cells outlined](figures/q3_2026/cluster_tier_cluster_matrix_validation.png)

**Q3 result** (one look, test-access log line 133; cumulative tiers, 1,105 failing
drives):

| Tier | Tier-only P / R | Cluster policy P / R | Precision gap [95%] | Recall gap [95%] | Cost 20:1 |
|---|---|---|---|---|---|
| warn | 17.3% / 60.9% | 25.3% / 52.1% | +8.0% [+7.1, +8.9] | **-8.8% [-10.5, -7.1]** | 11,848 -> 12,279 |
| cordon | 34.8% / 42.4% | 39.4% / 36.2% | +4.6% [+3.1, +5.9] | **-6.2% [-7.7, -4.9]** | 13,597 -> 14,715 |

| Policy comparison | Where each policy operates on the score's curve |
|---|---|
| ![Precision, recall and moved drives per tier](figures/q3_2026/cluster_policy_comparison.png) | ![Operating points against the drive curve](figures/q3_2026/cluster_policy_precision_recall.png) |

- **Rule not passed:** precision is up but recall is lower at warn and cordon, so the
  agent integration was not built and the agent is unchanged.
- **The precision gain is not a gain:** at the recall the cluster policy reaches, a
  plain stricter threshold gives 26.0% (warn) and 42.5% (cordon) against its 25.3% and
  39.4%: its points lie on or below the curve.
- Demoting at warn avoided 1,509 false alarms for 97 lost failing drives, which pays
  only if a missed failure costs under about 16 false alarms.
- The clusters stay useful as a description and a watch list (C3: 12% of suspects,
  16% failing on Q3), not as a policy.

![Q3 failure rate per cluster and band](figures/q3_2026/cluster_tier_cluster_matrix_test.png)

**Commands** (code `8dcca9b`; the first ablation run, stopped after 39 minutes
because spectral clustering with an RBF kernel did not converge, produced nothing):

```bash
# validation only: suspects, signatures, 35-candidate ablation, map; reads no test row
uv run python scripts/cluster_action_policy.py --run-dir frozen_runs/c459046e4f1645169151e7be25ff064d \
    --scores data/tmp/lightgbm_scores_h30_h30_q1q2_q3.parquet --validation-only
# the Q3 step with the committed map (one test look, access-log line 133)
uv run python scripts/cluster_action_policy.py --run-dir frozen_runs/c459046e4f1645169151e7be25ff064d \
    --scores data/tmp/lightgbm_scores_h30_h30_q1q2_q3.parquet
# redraw the tables and figures from the saved JSON, no data read
uv run python scripts/cluster_action_policy.py --run-dir x --scores x --figures-only
```

The validation step resumes from `ablation_partial.json` if interrupted (and was
rerun once with `--overwrite` after a naming fix, resuming all 35 candidates).

**More figures of the cluster policy** (`data/audit/cluster_policy_h30/figures/`, redrawn from the saved JSON
without reading data; `scripts/cluster_action_policy.py`).

![Clustering ablation on the validation suspects: failure-rate separation, stability and silhouette for five methods at 3 to 10 clusters](figures/q3_2026/cluster_clustering_ablation.png)

*The clustering ablation on the validation suspects (chosen: Gaussian mixture, 4 clusters). Left, failure-rate
separation within a score band, cross-half; centre, stability as the adjusted Rand index of one half of the suspects
against the other, with the 0.7 floor; right, silhouette. Five methods (agglomerative, Gaussian mixture, HDBSCAN,
k-means, spectral) at 3 to 10 clusters; the star is the chosen one.*

![Drive family per cluster](figures/q3_2026/cluster_families.png)

*The drive-family mix of each cluster beside all suspects. C1 is almost all Seagate and C2 has almost none (mostly
HGST, Western Digital and Toshiba); C0 and C3 are mixed.*

![Share of suspects and failure rate per cluster, validation against Q3](figures/q3_2026/cluster_stability.png)

*Left, the share of suspects in each cluster on validation and on Q3. Right, the failure rate per cluster: it falls
by about half on Q3 (C3 33.4% to 16.1%, C2 11.7% to 4.5%) with the order C3 > C2 > C1 > C0 intact.*

![Days from decision to failure for the failing drives in the warn and cordon bands, by cluster](figures/q3_2026/cluster_lead_time_by_cell.png)

*Days from the decision to the failure of the failing drives in the warn band (left) and the cordon band (right),
by cluster, with the number of failing drives per cluster in the label.*

![Outcome of every flagged drive, tier-only against the cluster policy](figures/q3_2026/cluster_action_outcomes_by_cell.png)

*The outcome of every flagged drive at warn and above, cordon and above, migrate and above and drain and above, for
the tier-only policy and the cluster policy: correct, early (failed in days 31 to 60), later (failed after that),
removed (left service with no recorded failure) or still active. Most drives the policy dropped were still running; migrate and drain are the
same 6 drives under both.*

### 1.1.7 A Knowledge component for the agent (2026-11-07; no rule passed, outputs frozen)

Design, rule, results and provenance: `docs/agent_knowledge_base.md`. The question: can a
knowledge base learned from Q1+Q2 2026 and kept up to date one day at a time make the agent's
actions more precise in Q3 2026 without losing catches? The MAPE-K loop had no K: no outcome
ever fed back into a decision. The work built the K (a time-indexed store, wired into the
loop as read-only context) and screened knowledge rules on validation under a rule fixed
before any screening (design section 8, with a dated Amendment 1 made before any code
existed). **No rule passed, so there was no Q3 look, and the agent's decisions are
unchanged.** Everything ran on validation; the test-access log stayed at 139 lines.

**Scorer: the 60-day stacked Stage 2** (user's choice; 1.1.4a), refitted from the `804a20ce`
work dir without opening the test matrix and frozen in `frozen_runs/stack_h60_seed0/`. The
refit reproduces the 1.1.4a seed-0 run in 14 of 14 checks (weights 0.5 / 0.5, validation AP
0.5959, every count and tree number), and reloading the folder gives the saved scores exactly.
New tiers on validation, lift and cost-based (`tune_cost_tiers`; the cost ratios are
placeholders, an operations decision): at warn and cordon the stack, its LightGBM and Cox
members are nearly identical (38.5% / ~63%, ~64% / 42-44%), and at equal cost they are worth
the same (ratio 20: 5,724 / 5,725 / 5,753; frozen cascade 5,729).

**Validation point-in-time baseline** (9 weekly snapshots 2026-01-05..03-02, 60-day horizon,
validation drives only, base rate 0.196%): the four arms are indistinguishable.

| Arm | >= warn P / R | >= cordon P [95% CI] / R |
|---|---|---|
| Stack | 28.3% / 31.2% | 53.7% [44, 64] / 13.4% |
| LightGBM Stage 2 | 28.2% / 31.0% | 49.5% [40, 60] / 12.3% |
| Cox Stage 2 | 28.6% / 30.8% | 56.2% [46, 67] / 12.9% |
| Cascade `804a20ce` | 28.6% / 29.8% | 49.6% [40, 60] / 11.6% |

**The knowledge store** (`src/agent/knowledge/`): only dated facts (candidate days, weekly
presence, failure days, cohort counts, outcomes, decisions); episodes, contexts and outcomes are
derived for the requested date, so a day-by-day build equals a one-pass build and a view never
sees a later fact; columns computed over the whole data range (`event_type`, `feature_maturity`,
the broadcast `failure_date`) are never read. Built from the stack's validation scores
(234,275 candidate days, exactly the stack run's validation candidates) and silver presence to
2026-06-30, in 193 s. **Every self-check passes:** incremental equals batch, as-of replay (500
drives, 26 dates), 234,034 outcomes with 0 disagreements against the gold labels, idempotence,
model-versus-table scores. Checks found and fixed three flaws before the result: episodes need
their own outcome rule (a drive is usually still flagged on its failure day), "censored" is not
final (930 rows of 112 drives came back after a telemetry gap longer than a week), and a store
reopened with default settings was refused.

What the store shows: 1,419 episodes on 797 drives as of 2026-06-30; **of the 222 with 7 or more
days above cordon, 138 failed and 83 survived**. A long episode is mostly a real failure.

**The screen** (confirm half 2026-02-16..03-02, 1,013,502 drive-days):

| Rule | Verdict |
|---|---|
| R1 cohort prior (shrink toward the drive model's rate) | Failed: warn precision -0.2 [-2.2, +1.8], cordon +1.9 [-2.5, +6.3]; not better than a plain threshold at matched false-alarm rate (the 4.10 result again) |
| R2 demote chronic cordon drives | Failed at selection (no value beat "no rule") |
| R2b promote a first near-cordon flag | Failed at selection |
| R3 one band lower after a survived episode | Not screenable at 60 days (no validation episode resolves in time) |

The selection criterion (recall at the tier's own false-alarm rate) compares rankings, and a
pure tier rule keeps a demoted drive above the rest of its new tier, so R2 and R2b could not win
there whatever their merit. A descriptive look outside the verdict (`--describe-tier-rules`)
settles R2 anyway: at the fixed cordon threshold it **lowers recall at every N** (N = 7: -10.2
points [-14.1, -6.3]; N = 28: -4.1 [-7.0, -1.7]) and raises no precision, because more than half
the drive-days it demotes belong to drives that failed. R2b changes 2 drive-days.

**Reading.** ADR 0003 said re-filtering the model's flags would not help and that only evidence
the model has not seen could; 60-180 days of a drive's own history was the candidate, and it
points the wrong way (chronic means failing). The plumbing stays: outcomes and final trust
scores can now be resolved from recorded decisions (`build_agent_knowledge.py resolve`), a drift
report on the daily Stage 1, warn and cordon shares exists (it flags the rise from 2.71% to
3.17% of drives at Stage 1 between Q1 and April), and the loop can carry a rule if a future one
passes. `configs/agent.yaml knowledge.backend` and `knowledge.rule` stay `none`.

Commands (in order; each launcher is beside its log):

```bash
# Phase S: freeze the 60-day stack as a scorer (validation only)
bash data/audit/stack_scorer_h60_logs/run_freeze.sh "$PWD"
#   = uv run python scripts/freeze_stack_scorer.py --work-dir data/tmp/train_model_frame_xjxdieoe
# Phase 0: point-in-time baseline on validation drives, four arms
bash data/audit/agent_pit_validation_h60_logs/run_pit.sh "$PWD"     # = make agent-pit-validation
# Phase 1: build and check the knowledge store, coverage, drift
bash data/audit/agent_knowledge_h60_logs/run_build.sh "$PWD"
#   = scripts/build_agent_knowledge.py build --overwrite; check; coverage --as-of 2026-03-02;
#     coverage --as-of 2026-05-01; drift --reference 2026-01-01:2026-03-31 --current 2026-04-01:2026-05-01
# Phase 2: the pre-registered screen, and the descriptive tier-rule table
bash data/audit/agent_knowledge_h60_logs/run_screen.sh "$PWD"     # = scripts/screen_agent_knowledge.py
uv run python scripts/screen_agent_knowledge.py --describe-tier-rules
# The store: pack it into the tracked gzip, or restore and verify the tracked one
make pack-knowledge       # data/audit/agent_knowledge.sqlite -> agent_knowledge_h60/agent_knowledge.sqlite.gz
make unpack-knowledge     # the reverse; checks the SHA-256, then the content fingerprint
# Tests
uv run pytest tests/unit/test_stack_scorer.py tests/unit/test_threshold_cost_tiers.py \
  tests/unit/test_run_point_in_time.py tests/unit/test_agent_knowledge_*.py
```

Outputs, all frozen with a README and `CHECKSUMS.sha256`: `frozen_runs/stack_h60_seed0/`
(scorer, tiers, cost-sensitivity table; `stack.json` SHA-256 starts `5b587b964b67e8c2`),
`data/audit/agent_pit_validation_h60/` (`stack.json` `55bea04b297820a3`),
`data/audit/agent_knowledge_h60/` (`knowledge_checks.json` `aa9a3f80f019bd71`, `validation.json`
`a637496d70e35ebd`). The store is tracked compressed as
`data/audit/agent_knowledge_h60/agent_knowledge.sqlite.gz` (24.1 MB from 100.5 MB, over GitHub's
file limit uncompressed; SHA-256 `8e39368aa8d75a3c`, content fingerprint `662ab2647de72126`, both
in `agent_knowledge_pack.json`); `make unpack-knowledge` restores and verifies it. The score
table `data/tmp/stack_scores/scores_h60_seed0.parquet` is local and rebuilt by the commands above.

### 1.1.8 The split designs: drive holdout with a Q3 test (the runs of 1.1.4 to 1.1.7), and a chronological split with gaps (the config since 2026-11-10; run the same day, goal not met)

Every result in Sections 1.1.4 to 1.1.7 comes from one split design. This section records it
as it was, what it costs, and the stricter chronological split that replaced it. That split was designed
on 2026-11-10 and built and run the same day: its settings, checks and tests exist, `configs/model.yaml`
holds it, and the run and its result are Section 1.1.9. The failing-drive
counts below were taken from the 30-day label table (`data/gold/labels/part.parquet`) on
2026-11-10: a drive counts as failing in a window if any of its rows in the window has label 1.

#### The drive-holdout design (the runs of Sections 1.1.4 to 1.1.7)

| Role | Rows | Used for |
|---|---|---|
| Train | 80% of drives, 2026-01-01 to 05-01 | Stage 1, Stage 2 (out-of-fold Stage 1 scores, folds by drive), Cox |
| Validation | the other 20% of drives, same dates (`splits.holdout_fraction: 0.2`, seed 42, drawn from drives first seen before 07-01) | Early stopping, the candidate cutoff, tier thresholds, the primary threshold, the stack's blend weights |
| Unused | 2026-05-02 to 06-30 | Their 60-day labels depend on Q3 outcomes |
| Test | all drives, Q3 from 07-01, cut at the last row whose label is observed (data ends 09-30): 08-31 for 30 days (62 days), 08-17 for 44 (48 days), 08-01 for 60 (32 days) | Scored after thresholds are fixed |

Config that produced it (`configs/model.yaml` until 2026-11-10; the values are kept in the comment of its `splits` block): `train_end` and `validation_end` 2026-05-01,
`purge_label_window: false`, `validation_after_train_only: false`, `test_split: sealed`,
`sealed_start: 2026-07-01`, `test_end: 2026-08-31`, `observation_end: 2026-09-30`. Q4 2025 is
feature history only. The fleet-wide feature statistics (model-family z-scores, expected SMART
attributes) are computed on rows before `sealed_start`.

Section 1.1.4a uses the same frames: it reads the kept work directory of each 1.1.4 training run
(`fag3o60h`, `ff5ejt7a`, `xjxdieoe`) and refits Stage 1 and the Stage 2 models per seed, with nets
0.5 and 0.8, survival nets at 0.8, 3 seeds, the stack's weights searched on validation candidate
rows, and paired drive bootstraps on test.

**Why it was chosen** (`docs/q3_horizon_and_cascade_run.md`): all three horizons train on identical
rows, so only the label differs; it needs one gap (60 days, 05-01 to 07-01) because validation
shares the training dates; a later validation period would either read June labels that depend on
Q3 or shorten training to Q1; and 20% of drives gives about twice as many failing validation
drives as the earlier 10% (the config comment says about 500; the 30-day label table has 418 failing
drives among 70,977 validation drives, measured 2026-11-10).

**What it costs**

- **Validation and test sit at different base rates.** Validation spans 121 days with 0.59% of
  drives failing, test 62 days with 0.30% (re-derived from the 30-day label table on 2026-11-10:
  418 of 70,977 validation drives, 0.589%; 1,105 of 368,688 test drives, 0.300%). At the 30-day primary threshold validation reads
  75.0% precision and test 59.0%, with AUROC 0.922 and 0.926 (Section 1.1.5: the base rate, not
  overfitting). A threshold tuned on validation to reach a given precision therefore lands lower
  on test. For a goal stated as precision (68% at >= 10% recall, Section 7), the threshold would
  be tuned to the validation rate and measured at about half of it.
- **Validation is not later in time than training.** The drives differ, the dates do not.
  `_split_period_predicate` in `pipelines/train_model.py` records that thresholds chosen on a
  held-out-drive validation "carried over to test worse than ones chosen on a later period".
- **Q3 is not a fresh test set.** `data/audit/test_access_log.jsonl` had 139 entries on
  2026-11-10, and the 30-day horizon, the 0.8 net, the stack and the 68% goal were chosen or
  evaluated while looking at Q3 (Section 1.4). It is a held-out quarter, not a prospective one.
- **The same boundary gap was missing in the quarter-aligned window** (Section 2.2): validation ended
  03-31 and test began 04-01, so its validation labels for the last 30 days (to 04-30) reach into the
  test period. Measured on 2026-11-10 over every drive with a validation-window row (02-15 to 03-31):
  615 of the 1,124 failing drives (55%) failed on or after 04-01, inside the test window, and they are
  41.6% of that window's 1,479 failing test drives. Thresholds and weights fitted on those validation
  labels therefore used outcomes the test then scored. How much this moved the Section 4.6 to 4.8
  numbers was **not measured**: that needs a re-run of that window, and only the extent of the overlap
  is known. If validation used only a subset of those drives, the counts apply to that subset. The drive-holdout design avoids that by construction, since validation shares the
  training dates and 60 days stay unused before Q3.
- **Feature statistics reach past the train boundary.** They use every row before 07-01, which
  includes validation and the unused months; test rows are excluded.

**What it is good for.** Identical rows across 30, 44 and 60 days (the horizon comparison of
Section 1.1.4 and the paired stack comparison of Section 1.1.4a), the largest test window (1,105
failing drives at 30 days), and continuity with every frozen run.

#### The alternative: a chronological split with gaps (the config since 2026-11-10; run in Section 1.1.9)

![The chronological split with 30-day gaps on a date axis: train, gap, validation, gap, test](figures/chrono_split/chrono_split_timeline.png)

Train, validation and test are consecutive periods, with a gap of one label horizon at each
boundary. A row's 30-day label is decided by events up to 30 days later, so a boundary is clean only
if the later period starts at least 30 days after the earlier period's last labelled row.

| Split | Row dates | Days | Failing drives (30-day label) |
|---|---|---|---|
| Train | 01-01 to 04-20 | 110 | 2,018 |
| Gap (train labels run to 05-20) | 04-21 to 05-20 | 30 | not used |
| Validation | 05-21 to 06-16 | 27 | 684 |
| Gap (validation labels run to 07-16) | 06-17 to 07-16 | 30 | not used |
| Test | 07-17 to 08-31 | 46 | 864 |

A variant with a longer train (01-01 to 04-30, validation 05-31 to 06-30, test 07-31 to 08-31) gives
2,158, 755 and 684 failing drives. Rows from 09-01 have no observable 30-day label, so the last test
row is 08-31. Confirmed failures by month (distinct drives, 30-day label table): 2025-10 467, 11 326,
12 152, 2026-01 306, 02 320, 03 404, 04 660, 05 522, 06 340, 07 451, 08 371, 09 351; the failure rate
falls from the April and May peak into the test months, so test precision carries a lower base rate
and is always quoted with it (Section 1.7).

A plain 50/5/45 calendar division of Q1 and Q2 (train 01-01 to 03-31, validation 04-01 to 04-09, test
04-10 to 06-30) was also checked and rejected: without the label purge, train labels run into the
validation and test periods, and validation labels (to 05-09) run into the test window, so thresholds
would be tuned on test-period outcomes. A strict version of that split needs both gaps: train 01-01 to
03-01 (974 failing drives), validation 04-01 to 04-09 (777), test 05-10 to 06-30 (1,070; 636 if labels
may not be read past 05-31).

**What strict separation needs, and what is built (2026-11-10, branch `chrono_split`)**

1. **Label purge on:** `purge_label_window: true` and `validation_after_train_only: true`. Already
   supported.
2. **An embargo between validation and test:** `splits.test_embargo_days` (default 0). Test rows must
   fall more than that many days after `validation_end`; `split_period_predicate` applies it. Built.
3. **A feature-statistics cutoff at the train boundary:** `splits.feature_stats_end` (default `null`,
   falling back to `sealed_start`), used by `pipelines/build_gold_features.py` through
   `feature_stats_cutoff`. Built; the gold features must be rebuilt for it to take effect. Rolling
   windows look backward only and are unaffected.
4. **Checks that fail the run:** `splits.strict_separation: true` makes `make train` run
   `check_split_config` and `check_label_table_separation` (`src/labels/split_checks.py`) before any
   work, and `make check-splits` runs them on demand (`scripts/check_split_separation.py`; exit 1
   when strict and a check fails, informational otherwise). They check the purge and holdout flags,
   the embargo against the horizon, the statistics cutoff against the last train row, and, on the
   label table, that each role's first row is more than one horizon after the previous role's last
   row. The label table's `split` column holds one value per drive-day, so a drive-day cannot be in
   two splits; that is not a separate check. Built; 24 unit tests (`tests/unit/test_split_checks.py`).
5. **A frozen record before the test look:** thresholds, blend weights and model hashes committed
   before the test scorer runs, with the test access log counting every look. **Not built.**

**What it changes.** Validation and test base rates get close (about 0.19% and 0.23% of drives in
the built layout, against 0.59% and 0.30%; each is failing drives over drives in the window, the
same definition that reproduces Section 1.1.4's 0.59% and 0.30% from the label table), which should let a
threshold tuned to 68% on validation transfer to test. That transfer was an expectation when this was written; Section 1.1.9 measured it (validation 51.5%
against test 59.9% at base rates 0.19% and 0.23%: it transferred, and the goal still failed on validation). The costs: training stops at 04-20 and keeps 2,018 failing drives (the failing-drive count of the
old design's training set was not recounted for this comparison), the test
window shrinks from 62 days (1,105 failing drives) to 46 (864), and Q3 stays a looked-at test set.

![Base rate and precision at the primary threshold, validation against test, for the two split designs (measured in Section 1.1.9)](figures/chrono_split/chrono_base_rate_transfer.png)

**Horizons do not carry over.** A 44- or 60-day label needs gaps of 44 or 60 days at both
boundaries and its last row is 08-17 or 08-01. Keeping the same 60/15/25 shares gives, for 44 days,
train 01-01 to 03-26, validation 05-10 to 05-30, test 07-14 to 08-17 (35 days); for 60 days, train 01-01
to 02-25, validation 04-27 to 05-10, test 07-10 to 08-01 (23 days). Failing drives for these two
layouts were not counted. The three horizons would no longer share training rows, which was the point
of Section 1.1.4. The horizon question is already answered there (longer horizons rank no better once
the base rate is removed; 30 days stays primary), so the chronological split is used for the
30-day goal only. A repeat of the horizon comparison would keep the drive-holdout design above and
compare in ROC space.

**Run time of the chronological design for 30 days, measured on 2026-11-10:** `build-features` 27 min,
`build-labels` 2.4 min, `make train` 20.5 min, the Stage 2 experiment 27 min: 77 minutes in all (the
estimate before the run, from the 2026-11-06 logs, was about 2 hours). Freezing a seed's stack as a scorer
took 6 minutes, and the experiment run again to save the models about 30 minutes.

**Keeping both designs runnable.** The new settings are opt-in with defaults equal to the old
behaviour: an embargo of 0 days, a statistics cutoff that falls back to `sealed_start`, and
`strict_separation: false`. The checks run in `make train` only when `strict_separation` is on, because
the drive-holdout design shares dates by construction. Tests pin the old split predicates, the
per-horizon test end and the old cutoff (`test_without_an_embargo_the_test_predicate_is_what_it_was`
and its neighbours), and `holdout_fraction: 0` now holds no drive out. The frozen runs are files on
disk and are untouched. Switching designs means rebuilding the labels (about 3 min) and the gold
features (about 29 min), because the label `split` column and the feature statistics depend on the
config; unless the pipelines can write to separate output folders (not checked), the two designs share
`data/gold/`. A re-run of the old design would reproduce the method, not the same files.

**Status: built and run (2026-11-10).** The settings, the checks and their tests are built (items 2 to 4
above; the full test suite passes), `configs/model.yaml` was switched to the chronological split, and the
run was made (Section 1.1.9 has the data split, the intent, the run and its result). It is the split for the
68% goal (Section 7), for the base-rate reason above. The drive-holdout design stays the record for Sections
1.1.4 to 1.1.7 and the one to use for the horizon comparison; its values are in the `splits` comment of
`configs/model.yaml`. Only item 5, the frozen record before the test look, is not built.

### 1.1.9 The chronological split run: design intent, data split, how to run it and the result (run 2026-11-10; goal not met)

`configs/model.yaml` has held the chronological split with gaps since 2026-11-10, and the run below was
made the same day. The intent, split and decisions below were written before it; the result, the frozen
scorers and the discussion were added after. The run is frozen as `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744` (2026-11-10). The numbers of Sections
1.1.4 to 1.1.7 are from the drive-holdout design (`c459046e`, also frozen), and the numbers elsewhere in this
document are from that design or an earlier one unless a line says otherwise.

#### Design intent

- **The question.** Does the stacked cascade (Stage 1 LightGBM; Stage 2 a rank-blend stack of
  LightGBM and Cox) reach 68% precision at >= 10% recall per drive at the 30-day horizon
  (`threshold.target_precision`, Section 7), when its thresholds are tuned on a validation period that
  comes after training and its test period comes after both?
- **Why a different split from Sections 1.1.4 to 1.1.7.** There, thresholds were tuned on held-out
  drives from the training dates, where 0.59% of drives fail, and applied to a test quarter where 0.30%
  do, so validation read 15 to 20 points more precision than test (Section 1.1.5). A goal stated as
  precision cannot be tuned that way. Here validation and test sit at about 0.19% and 0.23% (counted
  2026-11-10, Section 1.1.8), so a threshold tuned for 68% on validation should land near it on test.
  That was the expectation; the outcome is under "What it shows".
- **Strict separation.** A gap of one label horizon (30 days) at each boundary; feature statistics that
  stop at the last training row; no drive holdout. Nothing fitted or tuned on an earlier period can
  have seen an outcome or a row of a later one. `make check-splits`, and `make train` when
  `splits.strict_separation` is on, fail if that is not so (`src/labels/split_checks.py`).
- **Scope.** The 30-day horizon only. The 44- and 60-day horizons need gaps of 44 and 60 days, and
  `make train` refuses them under this config (the embargo and the statistics cutoff are too short for
  them). The horizon comparison of Sections 1.1.4 and 1.1.4a stands as the record, and a repeat would use
  the drive-holdout design.
- **What it cannot show.** Q3 is not a fresh test: 139 test looks were logged before this run (146 after it), and the
  horizon, the 0.8 net, the stack and the 68% goal were chosen or evaluated while looking at it
  (Section 1.4). Passing here would show the goal is reachable on a later period under strict
  separation, not that it holds prospectively. The first Q4 2026 download is the clean test.

**Outcome against this intent** (details under "What it shows"). The question: no. The 68% goal is not met, on
validation (the stack's 10% level, 52.5% at 12.1% recall) or on test (55.4% at 16.2%; the LightGBM two-stage's
primary threshold, 59.9% at 13.3%). The expectation: a threshold tuned on validation did transfer (51.5% on
validation, 59.9% on test), and that did not rescue the goal. Strict separation held: the checks passed before
training and no test row was read by any freeze.

#### The data split

Row dates; a row's 30-day label looks 30 days ahead. Failing drives are drives with any positive 30-day
label in the window, counted from the label table on 2026-11-10.

![The chronological split with 30-day gaps on a date axis: train, gap, validation, gap, test](figures/chrono_split/chrono_split_timeline.png)

| Role | Row dates | Days | Drives | Failing drives | Used for |
|---|---|---|---|---|---|
| Feature history | 2025-10-01 to 2025-12-31 | 92 | | | Rolling windows of early January only |
| Train | 2026-01-01 to 04-20 | 110 | 353,011 | 2,018 | Stage 1, Stage 2 (out-of-fold, folds by drive), Cox |
| Gap | 04-21 to 05-20 | 30 | | | Train labels resolve; no row used |
| Validation | 05-21 to 06-16 | 27 | 356,811 | 684 | Early stopping, candidate cutoff, tier and primary thresholds, stack weights |
| Gap | 06-17 to 07-16 | 30 | | | Validation labels resolve; no row used |
| Test | 07-17 to 08-31 | 46 | 368,124 | 864 | Scored once, after everything is frozen |
| No label yet | 09-01 to 09-30 | 30 | | | Their 30-day labels are not observed by the data's end |

Configuration (`configs/model.yaml` `splits`):

| Key | Value | Effect |
|---|---|---|
| `train_start` / `train_end` | 2026-01-01 / 2026-05-20 | With the purge, train rows end 04-20 |
| `validation_end` | 2026-06-16 | Validation rows are after `train_end` |
| `test_embargo_days` | 30 | No test row before 07-17 |
| `test_end` / `observation_end` | 2026-08-31 / 2026-09-30 | Test stops at the last row with an observed label |
| `test_split` / `sealed_start` | sealed / 2026-07-01 | Test reads the sealed-labelled rows (07-01 on), cut by the embargo |
| `feature_stats_end` | 2026-04-21 | Feature statistics use rows before it, so train rows only |
| `holdout_fraction` | 0 | No drive is held out; all drives appear in every period |
| `purge_label_window` / `validation_after_train_only` | true / true | Train stops a horizon before `train_end`; validation starts after it |
| `strict_separation` | true | `make train` runs the checks first |

**Decisions fixed before the run.** The primary threshold is the highest-recall validation threshold with
precision >= 68% at recall >= 10% (`src/models/threshold.py`; `target_met: false` is recorded if
unreachable, and the goal stays 68%). Nothing is re-tuned after the test look. The result is
reported with its test base rate, a drive-bootstrap interval, and the number of test looks it took.

#### How to run it

From the repository root, with the pinned Python (`.python-version`). Every step is a Makefile target, and
`make chrono-run` runs them all and logs each one (about 105 minutes; the section "How to reproduce it" at
the end of the result has the variables and what each step overwrites).

```bash
make chrono-run                                                     # everything below
# or a step at a time, in order (do not use make -j):
make chrono-data                                                    # build-features, build-labels, check-splits; must print "OK: ..."
make chrono-train                                                   # Stage 1 + LightGBM Stage 2, 30 days; prints work_dir_kept
make chrono-stack CHRONO_WORK_DIR=data/tmp/train_model_frame_<id>   # LightGBM, Cox and stack Stage 2; saves each seed's stack
make chrono-freeze CHRONO_WORK_DIR=data/tmp/train_model_frame_<id> CHRONO_SEED=<0|1|2>   # freeze one seed's stack as a scorer
make plot-chrono-split                                              # the five figures of docs/figures/chrono_split/
make chrono-pit-validation                                          # point-in-time snapshots on validation, four arms (about 3 minutes; in chrono-run)
make chrono-cost-tiers                                              # lift against cost tiers, validation only (about 2 minutes; not in chrono-run; Section 1.9)
make chrono-knowledge                                               # build, check, coverage and drift of the knowledge store (about 8 minutes; in chrono-run)
make chrono-pack-knowledge                                          # optional: the deterministic gzip of the store (42 MB)
```

`make build-features` and `make build-labels` replace `data/gold/`, which the drive-holdout design also
reads; to go back to that design, restore the values listed in the comment of `configs/model.yaml`
`splits` and run the same two steps. `chrono-freeze` runs `scripts/freeze_stack_scorer.py` for one seed on
validation rows only (the test matrix is never opened) and refuses unless the refit reproduces the experiment's
report; its results are under "The frozen stack scorers" below.

Other tools under this config:

- **Agent loop and point-in-time scripts.** `make agent-fleet`, `agent-pit` and `agent-models` start their
  default window after the embargo (`first_date_after_validation`), and the sealed-window guard in
  `src/agent/fleet.py` uses the test start (07-17). The knowledge store and the validation point-in-time
  baseline were built on drive-holdout validation drives for the 60-day model (`make agent-knowledge`,
  `agent-pit-validation`; their `validation` split is now a later period of all drives, so do not run them
  here). The chronological versions are `make chrono-pit-validation` and `make chrono-knowledge`, run on
  2026-11-10: "The agent's evidence on this split" below.
- **Merged approach.** `train_merged_models` takes its test start from the embargo; the LSTM, TCN and AFT
  blends were not re-run.
- **Synthetic stub and tests.** Both derive their dates from the same config and pass under it; the
  point-in-time tests pin their own embargo of 0.

#### Result (run 2026-11-10, 13:27 to 14:44 IST)

**The 68% goal is not met on the chronological split, by any Stage 2 model, on validation or on test.**
Everything below is per drive, 30-day horizon, test period 07-17 to 08-31 (864 failing and 367,260 healthy drives,
368,124 in all) unless a line says validation (684 failing and 356,127 healthy, 356,811 in all).

| At a glance (test) | Precision | Recall | Caught | False alarms |
|---|---|---|---|---|
| Stage 1 net (cutoff 0.1431) | 2.2% | 85.0% | 734 | 32,579 |
| LightGBM two-stage, primary threshold (`make train`, frozen) | 59.9% [52.5, 66.3] | 13.3% [11.1, 15.6] | 115 | 77 |
| Stack, the 10% recall level (mean of 3 seeds) | 55.4% | 16.2% | 140 | 113 |
| **The goal** | **68%** | **>= 10%** | | |

The run is frozen as `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744` (2026-11-10, checksummed, both stages
load from it); the Cox Stage 2 and the stack are frozen as scorers in `frozen_runs/stack_chrono_h30_seed{0,1,2}/` (separate fits from this run's models). `score-fleet` and the agent take the
latest training run for the horizon by MLflow start time, which is now this run, not `c459046e`: freezing
does not change that, and no one chose it (`frozen_runs/README.md`).

![Precision against recall of Stage 1 and the three Stage 2 variants on the test period, with the goal region and a zoom on it](figures/chrono_split/chrono_precision_recall.png)

##### The run

| Step | Make target | Command it runs | Time | Output |
|---|---|---|---|---|
| Gold features | `make build-features` | `pipelines/build_gold_features.py` | 27 min | `data/gold/features/`, statistics on rows before 2026-04-21 |
| Labels | `make build-labels` | `pipelines/build_labels.py` | 2.4 min | `data/gold/labels/` (380,478,465 rows), `data/audit/dataset_versions/20261110T082656102066Z.json` |
| Separation check | `make check-splits` | `scripts/check_split_separation.py` | instant | `OK: train, validation and test are separate` |
| Stage 1 and LightGBM Stage 2 | `make chrono-train` | `make train TRAIN_TAG=chrono_h30 TRAIN_ARGS="--horizon-days 30 --keep-work-dir --save-scores"` | 20.5 min | MLflow `6ea7a5bcfb954deeb4a4208e4d802744`; frozen as `frozen_runs/6ea7a5bc…`; report, tiers and model card tagged `chrono_h30`; work dir `data/tmp/train_model_frame_4pf36rc4` (local) |
| Stage 2 variants and the stack | `make chrono-stack CHRONO_WORK_DIR=data/tmp/train_model_frame_4pf36rc4` | `make experiment-model EXPERIMENT_ARGS="--work-dir <work dir> --variants --skip-baseline --two-stage --stage2-kinds lightgbm cox stack --two-stage-out data/audit/stack_chrono_h30"` | 27 min | `data/audit/stack_chrono_h30/` (nets 0.5 and 0.8, 3 seeds; MLflow `08aedf53015243a3a12b467468421163`). This first run predates the experiment's model saving, so it saved no models; the re-run below did |
| Stage 2 variants again, models saved | `make chrono-stack CHRONO_WORK_DIR=data/tmp/train_model_frame_4pf36rc4 CHRONO_OUT=data/audit/stack_chrono_h30_rerun` | the same experiment, now saving each seed's stack | about 30 min | `data/audit/stack_chrono_h30_rerun/`: reproduces the first run to 2e-8; `models/seed<k>_net0.80/` for seeds 0, 1, 2 |
| Freeze each seed's stack | `make chrono-freeze CHRONO_WORK_DIR=data/tmp/train_model_frame_4pf36rc4 CHRONO_SEED=<k>` | `scripts/freeze_stack_scorer.py` | 6 min per seed | `frozen_runs/stack_chrono_h30_seed<k>/` |
| Figures | `make plot-chrono-split` | `scripts/plot_chrono_split.py` | seconds | `docs/figures/chrono_split/` |

All of it is `make chrono-run` (Section "How to reproduce it" below); the first four steps took 77 minutes
(13:27 to 14:44 IST). Code at git `4e37458` for those steps. The launcher
of this run and its logs are in `data/audit/chrono_logs/` (`run_chrono.sh`, `progress.log`). Test looks: 4
(139 to 143 entries in `data/audit/test_access_log.jsonl`: one for `make train`, one per seed for the experiment),
and 3 more for the re-run that saved the models (146).

##### Stage 1: the wide net

The net is the validation threshold 0.1431 that keeps 80% of failing validation drives. It behaves as
designed: about 80% recall at about 2% precision, passing 7 to 9% of drives to Stage 2.

| Stage 1 net (per drive) | Validation | Test |
|---|---|---|
| Recall (failing drives kept) | 80.3% (549 of 684) | 85.0% (734 of 864) |
| Precision | 2.13% | 2.20% |
| Drives passed to Stage 2 | 25,817 (7.2%) | 33,313 (9.0%) |
| Base rate | 0.19% | 0.23% |

The recall and precision are computed from the saved scores (`data/tmp/lightgbm_scores_h30_chrono_h30.parquet`,
local); the report has the pass counts only. The method reproduces the report's validation pass count
exactly. The candidate pools of the experiment (means over seeds; the 0.5 net is the earlier net, for
comparison):

| Net (Stage 2) | Seeds trained | Train candidate rows | Positive share | Validation candidate rows | Test candidate rows | Ceiling (test recall at T1) | Ceiling with lead | Test drives passing Stage 1 |
|---|---|---|---|---|---|---|---|---|
| 50% | 3/3 | 17,550 | 71.1% | 21,762 | 41,085 | 56.8% | 56.8% | 0.8% |
| 80% | 3/3 | 203,028 | 14.5% | 502,589 | 922,119 | 85.1% | 85.1% | 9.5% |
| 80% cox | 3/3 | 203,028 | 14.5% | 502,589 | 922,119 | 85.1% | 85.1% | 9.5% |
| 80% stack | 3/3 | 203,028 | 14.5% | 502,589 | 922,119 | 85.1% | 85.1% | 9.5% |

The ceiling column is the share of failing test drives the net passes, so no Stage 2 model can catch more:
85.1% at the 0.8 net, 56.8% at the 0.5 net. The roughly 15% it never passes are the silent failures of
Section 1.1.5.

##### The LightGBM two-stage model (`make train`)

Stage 1 (339 trees) and a LightGBM Stage 2 (103 trees) trained on 29,667 positive of 201,052 candidate train
rows (14.8%). The primary threshold (0.943) is the highest-recall validation threshold with precision >= 68%
at recall >= 10%; it was unreachable, so the report fell back to the highest-precision threshold with
recall >= 10% and recorded `target_met: false` (gap 16.5 points).

| Per drive | Validation | Test |
|---|---|---|
| Failing / healthy drives | 684 / 356,127 | 864 / 367,260 |
| **Primary threshold: precision** | 51.5% | **59.9%** [52.5, 66.3] |
| **Primary threshold: recall** | 10.2% | **13.3%** [11.1, 15.6] |
| Caught / false alarms | 70 / 66 | 115 / 77 |
| Drive AUROC / AUPRC | 0.906 / 0.223 | 0.923 / 0.269 |
| Lift / positive likelihood ratio | 268 / 552 | 255 / 635 |
| Stage 2 gain at the primary point against Stage 1 alone (matched recall 13.3%) | | +5.1 points [+0.9, +9.4]; Stage 1 alone 54.8% |

**The action tiers.** Each tier is a threshold chosen on validation for a lift target
(`threshold.action_tier_lift`). A lift converts to precision at the validation base rate, 0.19% here, so the
targets are 10.9, 18.1, 28.9 and 43.4%. Every tier is reachable and the four thresholds differ, where on the
drive-holdout model (0.59% base rate) migrate and drain needed 88.9% and 133% and shared one cutoff
(Section 1.9).

| Tier | Threshold | Lift target | Validation P / R (caught, false alarms) | Test P / R (caught, false alarms) | Test drives flagged |
|---|---|---|---|---|---|
| Stage 1 net | 0.1431 | | 2.1% / 80.3% (549, 25,268) | 2.2% / 85.0% (734, 32,579) | 33,313 |
| Warn | 0.530 | 56.6 | 10.9% / 59.9% (410, 3,368) | 10.8% / 65.2% (563, 4,661) | 5,224 |
| Cordon | 0.734 | 94.3 | 18.1% / 49.4% (338, 1,531) | 18.1% / 56.1% (485, 2,192) | 2,677 |
| Migrate | 0.857 | 151.0 | 29.0% / 38.0% (260, 638) | 28.0% / 44.4% (384, 987) | 1,371 |
| Drain | 0.935 | 226.4 | 43.6% / 15.4% (105, 136) | 52.4% / 20.4% (176, 160) | 336 |
| Primary | 0.943 | | 51.5% / 10.2% (70, 66) | 59.9% / 13.3% (115, 77) | 192 |

The tiers' thresholds are frozen in `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/` (`action_tiers.json` and
`frozen_spec.json`) and written to `data/audit/data_quality_reports/action_tiers_chrono_h30.json`.

| Precision-recall (test) | Confusion matrices (test) |
|---|---|
| ![LightGBM two-stage on the chronological test: precision-recall](figures/chrono_split/model_h30_chrono_test_precision_recall.png) | ![LightGBM two-stage on the chronological test: confusion matrices](figures/chrono_split/model_h30_chrono_test_confusion.png) |

| Precision-recall (validation) | Confusion matrices (validation) |
|---|---|
| ![LightGBM two-stage on the chronological validation: precision-recall](figures/chrono_split/model_h30_chrono_validation_precision_recall.png) | ![LightGBM two-stage on the chronological validation: confusion matrices](figures/chrono_split/model_h30_chrono_validation_confusion.png) |

##### Stage 2 variants: LightGBM, Cox and their stack

The same Stage 1 net with a LightGBM Stage 2, a Cox Stage 2 (survival, on censored time to failure) and a
rank-blend stack of the two, as in Section 1.1.4a. Test, per drive (864 failing and 367,260 healthy drives), mean of
3 seeds; each level's threshold is set on validation for that recall. Each cell reads precision / recall (drives
caught / false alarms, where a false alarm is a healthy drive flagged and flagged is caught plus false alarms; the
counts are means over the seeds, rounded).

| Recall level | Stage 1 alone | LightGBM Stage 2 | Cox Stage 2 | Stack (LightGBM + Cox) |
|---|---|---|---|---|
| 5% | 57.3% / 8.7% (75 / 55) | 62.1% / 8.3% (72 / 43) | 61.1% / 9.3% (80 / 51) | 64.0% / 8.3% (71 / 40) |
| 10% | 55.8% / 13.0% (112 / 89) | 56.8% / 13.7% (118 / 89) | 52.6% / 17.6% (152 / 137) | 55.4% / 16.2% (140 / 113) |
| 20% | 44.3% / 26.0% (225 / 283) | 44.6% / 25.6% (221 / 275) | 45.2% / 26.5% (229 / 277) | 46.7% / 25.9% (224 / 256) |
| 35% | 31.5% / 42.0% (363 / 788) | 30.9% / 41.0% (355 / 794) | 32.5% / 41.0% (355 / 738) | 32.0% / 41.4% (357 / 762) |
| 50% | 17.4% / 56.8% (491 / 2,338) | 16.9% / 56.1% (485 / 2,377) | 17.8% / 57.3% (495 / 2,293) | 17.3% / 57.1% (493 / 2,354) |
| 60% | 10.8% / 65.4% (565 / 4,667) | 10.4% / 66.0% (570 / 4,917) | 10.9% / 65.7% (567 / 4,625) | 10.7% / 65.9% (569 / 4,759) |
| 70% | 5.0% / 74.2% (641 / 12,118) | 5.1% / 74.1% (640 / 11,847) | 5.9% / 74.1% (640 / 10,315) | 5.4% / 74.4% (643 / 11,178) |
| 80% | 2.1% / 85.1% (735 / 34,143) | 2.2% / 85.0% (735 / 33,316) | 2.1% / 84.8% (733 / 33,654) | 2.1% / 85.0% (734 / 33,658) |

The four curves coincide above about 30% recall (first figure of this section), because the net sets the
pool and Stage 2 only re-ranks it. The differences are all at the strict end, in the zoom. At the goal's
10% level, with each seed (three seeds is a small sample, and the spread between seeds is as large as the
gap between models):

| Stage 2 | Seed | 5% level: test P / R | 10% level: validation P / R | 10% level: test P / R | 20% level: test P / R |
|---|---|---|---|---|---|
| LightGBM | 0 | 66.0% / 11.5% | 48.6% / 10.2% | 61.0% / 15.0% | 46.2% / 25.3% |
| LightGBM | 1 | 55.4% / 6.5% | 54.8% / 10.1% | 53.1% / 12.0% | 43.5% / 24.7% |
| LightGBM | 2 | 64.9% / 7.1% | 50.4% / 10.1% | 56.3% / 13.9% | 44.2% / 26.7% |
| Cox | 0 | 63.3% / 10.2% | 49.8% / 15.2% | 53.2% / 20.0% | 46.5% / 25.5% |
| Cox | 1 | 59.7% / 9.3% | 50.6% / 13.3% | 50.3% / 17.6% | 44.4% / 26.4% |
| Cox | 2 | 60.3% / 8.4% | 50.4% / 10.1% | 54.4% / 15.2% | 44.8% / 27.5% |
| Stack | 0 | 69.0% / 9.0% | 52.8% / 12.6% | 58.6% / 16.2% | 49.4% / 25.8% |
| Stack | 1 | 60.8% / 6.8% | 52.8% / 11.1% | 50.6% / 14.1% | 45.7% / 24.4% |
| Stack | 2 | 62.1% / 8.9% | 51.8% / 12.7% | 57.0% / 18.4% | 45.1% / 27.5% |

![Precision at the 10% recall level on validation and test, per Stage 2 variant, with each seed](figures/chrono_split/chrono_goal_validation_vs_test.png)

**Precision against the LightGBM Stage 2**, paired over the same drives; "seeds above / below 0" counts the
seeds whose 95% interval lies entirely above or below zero:

| Level | Cox minus LightGBM, precision | Seeds above 0 / below 0 | Stack minus LightGBM, precision | Seeds above 0 / below 0 |
|---|---|---|---|---|
| 5% | -1.0% | 0 / 0 | +1.9% | 0 / 0 |
| 10% | -4.2% | 0 / 1 | -1.4% | 0 / 0 |
| 20% | +0.6% | 0 / 0 | +2.1% | 1 / 0 |
| 35% | +1.6% | 3 / 0 | +1.1% | 2 / 0 |
| 50% | +0.8% | 2 / 0 | +0.4% | 1 / 1 |
| 60% | +0.5% | 3 / 0 | +0.3% | 2 / 0 |
| 70% | +0.7% | 3 / 0 | +0.3% | 3 / 0 |
| 80% | -0.0% | 0 / 2 | -0.0% | 0 / 2 |

Cox beats LightGBM at 35 to 70% recall in 2 to 3 of 3 seeds, by 0.5 to 1.6 points, which is far above the
goal's recall. At the goal's 10% level it is 4.2 points lower and the stack 1.4 points lower, with no seed's
interval excluding zero in the stack's case.

**Top K drives flagged over the test window** (no threshold involved: the K highest-scored drives of each
model; mean P / R):

| K drives flagged | Stage 1 alone (P / R) | LightGBM Stage 2 | Cox Stage 2 | Stack |
|---|---|---|---|---|
| 100 | 58.7% / 6.8% | 61.7% / 7.1% | 64.3% / 7.4% | 64.3% / 7.4% |
| 250 | 53.6% / 15.5% | 55.6% / 16.1% | 53.7% / 15.5% | 54.8% / 15.9% |
| 500 | 44.5% / 25.8% | 44.5% / 25.8% | 45.3% / 26.2% | 45.9% / 26.6% |
| 1,000 | 34.2% / 39.6% | 33.1% / 38.3% | 33.8% / 39.2% | 34.2% / 39.5% |
| 2,500 | 19.0% / 54.9% | 18.6% / 53.7% | 19.1% / 55.3% | 18.9% / 54.7% |
| 5,000 | 11.2% / 65.1% | 11.2% / 64.8% | 11.3% / 65.3% | 11.3% / 65.2% |

**C-index on the test candidates** (per drive, latest candidate row; 0.5 is chance):

| Net | Stage 1 | Cascade |
|---|---|---|
| 50% | 0.792 | 0.746 |
| 80% | 0.889 | 0.883 |
| 80% cox | 0.889 | 0.882 |
| 80% stack | 0.889 | 0.883 |

The 0.5 net's cascade ranks its candidates worse than Stage 1 does (0.746 against 0.792); the 0.8 net's
three variants all lose about 0.006 to Stage 2.

| Precision-recall, seed 0 | Confusion matrices at the 10% and 60% levels, seed 0 |
|---|---|
| ![Stage 1 and every Stage 2 variant, test, seed 0: precision-recall](figures/chrono_split/stack_chrono_precision_recall.png) | ![Stage 1 and every Stage 2 variant, test, seed 0: confusion matrices](figures/chrono_split/stack_chrono_confusion.png) |

##### How many failing drives each stage isolates

![Failing test drives isolated by the Stage 1 net, Stage 1 alone, the LightGBM and Cox Stage 2 and the stack at the 10, 20 and 35% recall levels, as counts and shares](figures/chrono_split/chrono_true_positives_isolated.png)

The same numbers as counts and shares (test, mean of 3 seeds, 864 failing drives). "Of the pool" is the
share of the failing drives the Stage 1 net passes (735 on average; 734 for the seed that scored the
training run), the most any Stage 2 model could isolate. The thresholds are set on validation for each
recall target, so the models land at different test recall and different false alarms; read the counts
beside the precision of the levels table above.

Drives isolated (share of all 864 failing drives / share of the Stage 1 pool):

| Recall level | Stage 1 alone | LightGBM Stage 2 | Cox Stage 2 | Stack (LightGBM + Cox) |
|---|---|---|---|---|
| Stage 1 net (pool) | 735 (85.1% / 100%) | | | |
| 10% | 112 (13.0% / 15.2%) | 118 (13.7% / 16.0%) | 152 (17.6% / 20.7%) | 140 (16.2% / 19.1%) |
| 20% | 225 (26.0% / 30.6%) | 221 (25.6% / 30.1%) | 229 (26.5% / 31.1%) | 224 (25.9% / 30.5%) |
| 35% | 363 (42.0% / 49.4%) | 355 (41.0% / 48.2%) | 355 (41.0% / 48.2%) | 357 (41.4% / 48.6%) |

- **Stage 1 does the filtering.** The net isolates 735 of the 864 failing drives (85.1%) and passes 9.0% of
  the fleet to do it. Everything after it can only choose among those 735.
- **Stage 2 isolates a minority of the pool at the goal's level.** At the 10% level the LightGBM Stage 2
  flags 118 of the 735 (16.0%), the stack 140 (19.1%) and Cox 152 (20.7%). About four in five of the failing
  drives the net found stay below the threshold, because they look like the 32,600 healthy drives it also
  passed.
- **At the 10% level Cox and the stack isolate more drives than Stage 1 alone, and pay for them.** Stage 1
  alone flags 112 failing drives (13.0%), Cox 152 and the stack 140, against 89, 137 and 113 false alarms
  (Stage 1 and LightGBM share 89). The extra 28 to 40 drives cost 24 to 48 more false alarms, which is why
  the precision column is flat (55.8%, 52.6%, 55.4%) while the count moves.
- **From the 20% level up Stage 2 adds no failing drives.** All four models isolate 221 to 229 drives at
  20% and 355 to 363 at 35%, within about 4% of one another. The ranking inside the pool is no better than
  Stage 1's, as the C-index above says (0.889 against 0.883).
- **The stack sits between its parts.** It isolates 140 where LightGBM isolates 118 and Cox 152 at the 10%
  level, and 224 and 357 at 20% and 35%, never the most of the four. Its edge is precision at the 5% and 20% levels
  (64.0% and 46.7%), not the number of drives isolated.

##### The frozen stack scorers

The stack and its LightGBM and Cox members are frozen for each seed (`make chrono-freeze`), refitted on validation
rows only. Each reproduces the experiment's report for that seed in 14 of 14 checks, opens no test data (the
access log stays at 146 entries), and scores identically (at most 4e-15 apart) to the stack the re-run saved.
They are **separate fits from the `make train` models** (a 396-, 401- or 400-tree Stage 1 against 339), so their
thresholds differ from that run's.

| Seed | Stage 1 trees | Candidate threshold | LightGBM / Cox Stage 2 trees | Blend weights (LightGBM / Cox) | Validation primary: stack P / R (flagged) | Test, 10% level: stack P / R |
|---|---|---|---|---|---|---|
| 0 | 396 | 0.1340 | 142 / 272 | 0.6 / 0.4 | 52.8% / 12.6% (163) | 58.6% / 16.2% |
| 1 | 401 | 0.1467 | 354 / 355 | 0.4 / 0.6 | 52.8% / 11.1% (144) | 50.6% / 14.1% |
| 2 | 400 | 0.1358 | 199 / 268 | 0.3 / 0.7 | 51.8% / 12.7% (168) | 57.0% / 18.4% |

All four lift tiers fire for every arm of every seed (each folder's README has the tiers of the stack, LightGBM and
Cox, and the cost-tier table). The validation primary threshold is the highest-precision point with recall of at
least 10%, since 68% was unreachable; for the stack no seed gets above 53% (the LightGBM arm of seed 1 reaches
54.8% at 10.1% recall, 126 drives). Which seed, if any, an agent should use is not
decided (Section 8).

##### The agent's evidence on this split: point-in-time snapshots and the knowledge store

Run 2026-11-10, 18:59 to 19:10 IST (`data/audit/chrono_logs/run_agent_evidence.sh`: `make chrono-pit-validation`,
then `make chrono-knowledge`), at code commit `553770b` plus the uncommitted Makefile targets and the test
guard of `scripts/build_agent_knowledge.py` described below. Both read the **seed-0 stack scorer**
(`frozen_runs/stack_chrono_h30_seed0/`, its score table `data/tmp/stack_scores/scores_chrono_h30_seed0.parquet`
and lift tiers) and **validation rows only**: the last snapshot, 06-16, has a 30-day horizon that ends 07-16,
the day before the test starts, so no test row is read and the test-access log stayed at 146 entries. These
are the 30-day, chronological counterparts of Sections 1.1.7's 60-day baseline and store, which were built on
drive-holdout validation drives.

**Point-in-time baseline.** Nine snapshots three days apart (2026-05-23 to 06-16), every drive that reports on
the day (351,867 to 355,035 a day, 311 to 329 failing inside the next 30 days), 3,182,259 drive-snapshots of
356,768 drives, 2,819 of them failing, base rate 0.089%. Four arms, each with its own validation-tuned lift
tiers. **Precision and recall are per drive-snapshot** (a failing drive counts on every snapshot inside its
30-day window), so they are lower than the per-drive figures above: the stack's cordon tier reads 14.9% here and
the stack's primary threshold about 52% per drive on validation.

| Arm | Warn precision / recall | Cordon precision [95% CI] / recall | Migrate precision / recall | Drain precision / recall |
|---|---|---|---|---|
| Stack (seed 0) | 8.1% / 48.5% | 14.9% [13, 17] / 35.7% | 22.2% / 23.3% | 34.8% / 11.1% |
| LightGBM Stage 2 | 8.2% / 47.9% | 15.0% [13, 17] / 35.4% | 23.2% / 22.6% | 32.7% / 9.2% |
| Cox Stage 2 | 8.0% / 49.2% | 14.8% [13, 17] / 35.4% | 23.4% / 23.1% | 35.3% / 11.2% |
| Cascade `6ea7a5bc` (LightGBM two-stage) | 8.2% / 48.6% | 14.9% [13, 17] / 35.7% | 22.0% / 22.4% | 32.6% / 7.2% |

- **The arms are indistinguishable** within their intervals (cordon 14.8% to 15.0% for all four), as on the
  60-day baseline.
- **All four tiers fire for every arm,** which the 60-day model's migrate and drain did not (flagged drive-snapshots
  for the stack: 16,768 warn, 6,756 cordon, 2,966 migrate, 899 drain).
- **A second look does not help.** Flagging only drives that score above threshold at both T-3 and T, at a matched
  false-alarm rate (2.8 million drive-pairs), changes recall by +0.1 points at a 0.01% false-alarm rate and by
  -1.2, -1.5, -1.6 and -0.9 points at 0.02%, 0.05%, 0.1% and 0.3%; the intervals exclude zero at the middle three
  budgets. It is a stricter threshold, not new information, as in Section 4.8.
- **Cross-check:** on 2026-06-04 the stack's model and its score table score the same 353,133 drives with a
  maximum difference of 0.0.

**The knowledge store** (`data/audit/agent_knowledge_chrono_h30.sqlite`, 194 MB, local): candidate days
2026-05-21 to 06-16, presence and failures from the silver `drive_day` table to 07-16, so all of the 30-day outcomes
resolve. The builder's test guard now uses the first test day (07-17) instead of `sealed_start` (07-01), which on
this split falls inside the unused gap; the unit test pins its own value.

| Table | Rows |
|---|---|
| candidate_days | 511,170 (= the stack run's validation candidate rows) |
| presence_weeks | 3,195,699 |
| drive_info | 356,811 |
| failure_days | 704 |
| cohort_daily | 6,042 |
| outcomes (final) | 510,183 (504,001 zeros, 6,182 ones) |

**Self-checks (`knowledge_checks.json`): all five pass.** Incremental equals batch (2026-05-28..06-10, 262,818
candidate days, 161 failures, 1,484 cohort rows, forward and reverse); as-of replay (500 fixed drives at 9
dates); outcomes against the gold labels (510,183 compared, 0 disagreements; 987 unresolved candidate days, all
gold 0, none a failure); idempotence (re-ingesting 06-16 changes nothing); the score agreement above.

**What the store shows, and what it cannot.**

- **Episodes:** 4,170 on 3,756 drives, median 9 days flagged, 90th percentile 27.
  Resolved to 07-16: 421 failed, 3,687 survived, 59 pending, 3 censored. Of the 1,055 episodes with 7 or more
  days above cordon, 221 failed and 798 survived (21.7% of the resolved, against 10.2% of all resolved episodes, 2.1
  times as often). The 60-day store had 138 of 222 (62%, against 30.6% of its resolved episodes, 2.0 times). The
  absolute share is lower here because a 30-day outcome is stricter than a 60-day one, and a 27-day window cuts
  episodes short; the relative lift is the same. Episodes are not drives scored at a threshold, so this does not
  say whether promoting persistent drives would raise drive-level precision. **The knowledge-rule screen (Phase 2)
  was not run on this store**, and no rule is enabled.
- **History is 27 days.** Coverage as of 06-16: all 354,852 reporting drives have some history, none has 60 days,
  all were first seen within 30 days, and 3,404 have an episode. Scores before 05-21 are in-sample, so the store
  cannot be started earlier; any rule that needs weeks of history is limited by that.
- **The drift report's `retrain_recommended: true` is an artifact of the window.** It compares 13 and 14 daily
  values (reference 05-21..06-03, current 06-04..06-16): PSI is 8.1, 7.3 and 5.7 on the candidate, warn and
  cordon shares, while the mean shares are the same (candidates 5.36% against 5.36%, warn 0.525% against 0.533%,
  cordon 0.214% against 0.214%) and the candidate score shows no shift (PSI 0.009). Do not read it as drift.

| What | Where |
|---|---|
| Point-in-time reports, four arms | `data/audit/agent_pit_validation_chrono_h30/` (`stack.json`, `lightgbm.json`, `cox.json`, `cascade.json`; the merged `*_observations.parquet` files, 53 MB each, and the per-date partitions stay local) |
| Knowledge store reports | `data/audit/agent_knowledge_chrono_h30/` (`build.json`, `knowledge_checks.json`, `coverage_2026-06-16.json`, `drift_2026-06-04_2026-06-16.json`); the store itself is gitignored, `make chrono-pack-knowledge` writes a 42 MB deterministic gzip with its SHA-256 and content fingerprint |
| Launcher and logs | `data/audit/chrono_logs/` (`run_agent_evidence.sh`, `pit.log`, `knowledge.log`) |

**How to reproduce it.** From the repository root, after `make chrono-freeze` has produced the seed-0 scorer and its
score table (`CHRONO_SEED=0` is the default; the commands read `frozen_runs/stack_chrono_h30_seed0/`,
`data/tmp/stack_scores/scores_chrono_h30_seed0.parquet` and `data/tmp/lightgbm_scores_h30_chrono_h30.parquet`):

```bash
# both steps, in order, with logs (what was run on 2026-11-10); takes about 11 minutes
bash data/audit/chrono_logs/run_agent_evidence.sh "$PWD"
# or one at a time (do not use make -j):
make chrono-pit-validation          # 4 arms x 9 snapshots; about 3 minutes; rewrites data/audit/agent_pit_validation_chrono_h30/
make chrono-cost-tiers             # lift against cost tiers on the same arms, validation only; rewrites data/audit/cost_tiers_chrono_h30/ (Section 1.9)
make chrono-knowledge               # build (overwrites the store), check, coverage, drift; about 8 minutes
make chrono-pack-knowledge          # optional: data/audit/agent_knowledge_chrono_h30/agent_knowledge.sqlite.gz and its hashes (42 MB)
make chrono-unpack-knowledge        # restore the packed store without rebuilding; ARGS=--overwrite to replace one
sha256sum -c CHECKSUMS.sha256       # run in each of the two folders above
```

`chrono-knowledge` needs the report that `chrono-pit-validation` writes (its cross-check is one of the five checks),
so run them in that order. Neither opens the test matrix or a test-window file; `CHRONO_SEED=<k>` runs another
seed's scorer into the same folders, so move the folders first if you want to keep seed 0's. The per-date
partitions under the point-in-time folder are reused on a rerun; delete them to re-score.

##### Train figures (in-sample)

The train figures of the frozen run `6ea7a5bc`, for completeness: **in-sample and optimistic**, since the model saw
those rows. They are not evidence of performance; the validation and test figures above are.

| Precision-recall (train, in-sample) | Confusion matrices (train, in-sample) |
|---|---|
| ![Chronological run: train precision-recall (in-sample)](figures/chrono_split/model_h30_chrono_train_precision_recall.png) | ![Chronological run: train confusion matrices (in-sample)](figures/chrono_split/model_h30_chrono_train_confusion.png) |

##### What it shows

- **Strict separation did not move the result.** Test AUROC is 0.923 here against 0.926 in Section 1.1.4,
  and the LightGBM two-stage gives 59.9% at 13.3% against 59.0% at 12.5% there: the ranking is as good as
  before and the ceiling is the same.
- **The base-rate mismatch is fixed, and it was not what kept the goal out of reach.** Validation no longer
  overstates test (51.5% against 59.9%, base rates 0.19% against 0.23%), so a threshold tuned on validation
  transfers. But the goal fails on validation itself: no threshold at >= 10% recall gets near 68% there.
  The expectation of this section held for the transfer and does not rescue the goal.
- **The stack does not help at the goal's operating point.** Its gains are at 5% and 20% recall, as in
  Section 1.1.4a; at 10% it is 1.4 points below LightGBM Stage 2.
- **The seeds differ by several points, and none is near the goal.** The stack's test precision at the 10% level
  is 58.6%, 50.6% and 57.0% (recall 16.2%, 14.1%, 18.4%), and its validation primary threshold gives 52.8%, 52.8%
  and 51.8%. Three seeds is a small sample; the spread between seeds is as large as the gap between models.
- **In counts, at the goal's 10% level every model flags 200 to 290 drives to catch 112 to 152 of the 864 failing
  drives.** Stage 1 alone flags 201 (112 caught), LightGBM 207 (118), Cox 289 (152) and the stack 253 (140); the
  rest are false alarms. To reach 68% precision with the same 140 caught, the stack would have to flag about 206
  drives, 66 of them false alarms, against 113 now.
- **Stage 1 works as designed,** and the agent's four tiers all fire on this split.
- **What would change it.** The silent failures Stage 1 never passes (Section 1.1.5; about 15% of failing test
  drives here) cap recall, and the failing drives it passes look like the 9% of healthy drives beside them. A
  threshold or a split cannot move that; it needs signal the 246 features do not carry.
- **Limits.** Three seeds, one test period, and Q3 is not a fresh test (146 logged looks). A recall of 10 to
  18% rests on 115 caught drives, and the test interval on the primary threshold is 52.5 to 66.3%.

##### How to reproduce it

From the repository root, with the pinned Python (`.python-version`). **This replaces `data/gold/`**, which
the drive-holdout design also reads; back it up first if you want to return to that design without a
rebuild (`cp -a data/gold data/tmp/gold_drive_holdout_backup`, 6.2 GB), or restore the values in the
comment of `configs/model.yaml` `splits` and run the same steps. The first four steps took 77 minutes;
freezing three seeds adds about 18 and the agent's point-in-time baseline and knowledge store about 11, so `make chrono-run` takes about 105.

```bash
make chrono-run            # everything below, one log per step in data/audit/chrono_logs/ (CHRONO_LOGS=<dir> to move them)
```

The same, a step at a time (do not use `make -j`; each step needs the one before):

```bash
make chrono-data           # build-features (27 min), build-labels (2.4 min), check-splits; must print "OK: ..."
make chrono-train          # Stage 1 + LightGBM Stage 2, 30 days, tag chrono_h30 (20 min); prints work_dir_kept
make chrono-stack CHRONO_WORK_DIR=data/tmp/train_model_frame_<id>   # LightGBM, Cox and stack Stage 2 (27 min); saves each seed's stack
make chrono-freeze CHRONO_WORK_DIR=data/tmp/train_model_frame_<id> CHRONO_SEED=<k>   # one seed's stack as a scorer (6 min)
make plot-chrono-split     # the five new figures, from the files above; scores nothing
```

`<id>` is the `work_dir_kept` path `make chrono-train` printed (`chrono-run` reads it from the log). The
variables are `CHRONO_TAG` (default `chrono_h30`, the tag of the `make train` files), `CHRONO_OUT`
(default `data/audit/stack_chrono_h30`), `CHRONO_WORK_DIR` (required by `chrono-stack` and `chrono-freeze`),
`CHRONO_SEED` (0, 1 or 2, default 0; `chrono-freeze` only) and `CHRONO_FREEZE` (default
`frozen_runs/stack_chrono_h30_seed<CHRONO_SEED>`). `chrono-stack` saves what it fits: each
seed's stack, with Stage 1 and the LightGBM and Cox Stage 2 it blends, goes to
`$CHRONO_OUT/models/seed<k>_net0.80/` (`pipelines/experiment_model.py`; `--no-save-models` skips it, and it
refuses to start if `models/` exists). `chrono-freeze` refits one seed on validation only, checks it against
the experiment's report, and freezes it as a scorer with its tiers; it never overwrites. `chrono-run`
freezes seeds 0, 1 and 2 (`CHRONO_SEEDS="0 1 2"`), skipping any folder that exists. A tagged
`make train` refuses to overwrite a run with the same tag (`TRAIN_ARGS="... --overwrite"` replaces it), and
every run adds test looks to `data/audit/test_access_log.jsonl` (`chrono-train` one, `chrono-stack` one per
seed, so three). The launcher of the 2026-11-10 run is `data/audit/chrono_logs/run_chrono.sh`; `chrono-run` runs
`scripts/run_chrono_split.sh`, the same sequence through the Makefile targets.

##### Files

| What | Where |
|---|---|
| Training report, tiers, model card | `data/audit/data_quality_reports/model_evaluation_report_chrono_h30.json`, `action_tiers_chrono_h30.json`; `data/audit/model_cards/v1_h30d_chrono_h30.json` and `.md` |
| Stage 2 variants | `data/audit/stack_chrono_h30/` (`tables.md`, `experiment_two_stage.json`, `figures/`, `mlflow_run.json`): the results quoted here. `data/audit/stack_chrono_h30_rerun/`: the same experiment run again with the saving on, same results to 2e-8 (README), and `models/seed<k>_net0.80/` for seeds 0, 1 and 2 |
| Stage 2 variants and the stack as scorers | `frozen_runs/stack_chrono_h30_seed0/`, `_seed1/`, `_seed2/` (`make chrono-freeze CHRONO_SEED=<k>`: Stage 1, the LightGBM and Cox Stage 2, the stack, validation tiers; each reproduces the experiment's report in 14 of 14 checks) |
| The LightGBM two-stage run, frozen | `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/` (both stages, spec, tiers, model card, figures, checksums) |
| Run launcher and logs | `data/audit/chrono_logs/` (`run_chrono.sh`, `progress.log`, one log per step, including `freeze_stack*.log` and `stack_rerun.log`) |
| Figures | `docs/figures/chrono_split/` (its README lists each source); `make plot-chrono-split` redraws the five new ones |
| Every look at test | `data/audit/test_access_log.jsonl` |

### 1.2 The two-stage gain: small, and confirmed only at the 30-day horizon

Stage 2's gain over Stage 1 alone, at the same recall, per drive, with a paired 95% interval over the same resampled
drives (the "Stage 2 gain at the primary point" rows of Sections 1.1.4 and 1.1.9):

| Run | Horizon | Stage 2 gain at the primary point [95% CI] |
|---|---|---|
| Chronological run `6ea7a5bc` (Section 1.1.9) | 30 days | **+5.1 points [+0.9, +9.4]** (Stage 1 alone 54.8%, two-stage 59.9%, recall 13.3%) |
| Drive-holdout run `c459046e` (Section 1.1.4) | 30 days | +4.2 [-0.1, +8.5] |
| Drive-holdout run `a2cd06d5` | 44 days | +1.1 [-5.0, +6.9] |
| Drive-holdout run `804a20ce` | 60 days | -3.8 [-10.5, +3.0] |

- **At 30 days the gain is about 4 to 5 points in both designs, and on the chronological split its interval excludes
  zero** (the lower end is 0.9, so it is small and rests on one test period). On the drive-holdout test it only
  just included zero (-0.1).
- **At 44 and 60 days no gain is shown:** both intervals include zero and the 60-day point estimate is negative.
- **The variants do not add to it at the goal's level.** The LightGBM + Cox stack gains at 5% and 20% recall, but at
  the 10% level it is 1.4 points below the LightGBM Stage 2 (Section 1.1.9).
- **Earlier evidence, kept as history.** Two paired bootstraps on the old quarter-aligned runs disagreed: `0ee06c01`
  (212 features) gave a gap of 0.107 [0.032, 0.185] and an earlier frozen run (2026-10-09, 246 features) 0.036
  [-0.055, 0.128] at matched recall. A five-seed repeat (Section 4.5) showed a gain in every seed (42.4% to 47.7%,
  about 5 points). The five-seed paired comparison this section once proposed (`make full-experiment ...
  --two-stage-seeds 5`) was never run as written; the intervals above replace it.

The second stage stays the default for the 30-day model on that evidence. It is not shown to help at 44 and 60 days.

### 1.3 Calibration

The raw score is class-weighted and is not a failure probability: a score of
0.9 does not mean 90% of such drive-days fail. A monotone isotonic
calibrator fitted on validation (`src/models/calibration.py`) reports
calibrated test metrics beside the raw ones (`test_calibrated_*` in MLflow)
and is stored in `frozen_spec.json`. Decisions are unchanged, because a
monotone map preserves ranking. Calibration is per drive-day, the grain the
model scores; the drive-level precision and recall of Section 1.1.9 are a
different quantity.

On the current model (frozen run `6ea7a5bc`, Section 1.1.9; `model_evaluation_report_chrono_h30.json`):

| Per drive-day | Validation | Test |
|---|---|---|
| Raw score: ECE / Brier | 0.0352 / 0.00642 | 0.0373 / 0.00696 |
| Raw score 0.9 to 1.0: share of drive-days that fail | 28.1% (4,762 rows) | 27.2% (8,656 rows) |
| Calibrated score: ECE / Brier | | 0.0001 / 0.00078 |

**Caveat.** The calibrated test curve follows the diagonal up to about 0.4 (the 0.3 to 0.4 bin: predicted 0.34,
observed 0.38, 1,936 rows). Above that the bins are tiny and the calibrator over-predicts: the 0.4 to 0.5 bin holds
1 row, the 0.5 to 0.6 bin 124 rows (predicted 0.55, observed 0.22) and the 0.6 to 0.7 bin 146 rows (0.61 against
0.38), and no test drive-day is calibrated above 0.7. **Do not quote calibrated probabilities above 0.4.** (The
earlier run's limit was 0.5.) The raw score sits far below the diagonal on both splits, which is why it is never
read as a probability and the isotonic map is reported beside it; the previous model's raw score gave the same
picture (ECE 0.0375 on validation, drive-days scored 0.9 failing about 30% of the time on test).

![Reliability of the raw score on validation and test, and of the calibrated score on test, with the bins of fewer than 100 rows marked](figures/chrono_split/chrono_calibration.png)

`make plot-chrono-split` redraws it from the evaluation report. (`make plots` reads the untagged
`model_evaluation_report.json`, which is an earlier run's, so its calibration figures are not this model's.)

### 1.4 Sealed, and not yet measured

- **Nothing is sealed at present, and no test period is fresh.** Q3 2026 was the sealed quarter for run
  `839d92bc`; its single-shot evaluation was skipped by decision on 2026-11-06 and Q3 became the test set of
  Section 1.1.4. The current test is 2026-07-17 to 08-31 of the chronological split (Section 1.1.9), inside that
  same quarter, so the quarter has been looked at repeatedly (146 logged model-selection looks, below).
  `splits.test_split: sealed` still reads the rows from the first test day, `make evaluate-frozen` refuses a
  sealed evaluation while that is so, and rows dated on or after `splits.sealed_start` (07-01) are still labeled
  `split=sealed`, including 07-01 to 07-16, which no model uses (the 30-day gap after validation). The cutoff of
  the fleet-wide feature statistics is now `splits.feature_stats_end` (04-21), not that date. **The first Q4 2026
  download is the only clean test.** The rules a future untouched period must apply are in
  `docs/q3_horizon_and_cascade_run.md` section 6.
- **Cross-vendor result: out of scope.** SMART-Z was removed from the pipeline on 2026-12-03, with its
  split (`external_smartz`) and `make evaluate-frozen --split external_smartz`
  (`docs/adr/0006-descope-smartz-and-cross-dataset-evaluation.md`). Generalization beyond Backblaze is
  not measured.
- **Every look at test is recorded.** Each test-split computation appends a
  line to `data/audit/test_access_log.jsonl` (`src/models/access_log.py`), so
  the number of comparisons behind a reported gain is a fact rather than a
  recollection. It held 146 entries on 2026-11-10; the validation-only runs of
  Section 1.1.9 (point-in-time baseline, knowledge store, stack freeze) added none. Since 2026-12-03 the
  log also holds demo looks: the Q3 replay (`make demo-q3-scores`, `make demo-q3-replay` and its live page)
  reads the test period to show the agent acting, and chooses nothing. Each entry has a kind (`selection`,
  `demo` or `confirmatory`; entries older than the field are classified on reading, so the log is never
  rewritten). A demo caller (a `demo_replay*` variant or a `*_demo` run) is a demo look even when its
  entry says `selection`, the default kind a caller gets without choosing one. `make test-looks` counts
  them: 146 selection and 14 demo looks on 2026-12-03. The
  selection count is the one a reported gain is discounted by.

### 1.5 What moved the number, and what did not

- **Moved it:** fixing the training collapse (Section 5.2), and the 30-day
  horizon (34% to 46% near 10% recall on the same Q3 test period). The second
  stage then added about 4 to 5 points at the primary threshold at 30 days, and
  nothing shown at 44 and 60 (Section 1.2), and is the default.
- **Did not:** hyperparameters, XGBoost, per-family models, a second quarter
  of data, more SMART attributes and features, persistence rules, a survival
  model, anomaly detection (Sections 4.1 to 4.3 and 5), `smart_196`, and
  per-family action-tier thresholds.
- **Also did not move it (Section 1.1.9, chronological split):** strict train, validation and test separation
  (test AUROC 0.923 against 0.926; 59.9% at 13.3% against 59.0% at 12.5%), the Cox Stage 2 and the LightGBM + Cox
  stack at the goal's 10% recall level (the stack is 1.4 points below the LightGBM Stage 2). The goal (68% at 10% or
  more recall on the stack) is not met on validation, where the stack gives about 52%, or on test.
- **Per-family thresholds made it worse** (ADR 0002): 7 of 81 models cleared
  the 50-failing-drive gate, and against fleet-wide thresholds on the same
  test drives they lost 7 to 8 points of recall for under 1 point of
  precision at the lenient tiers. At drain they were worse on both axes (64
  caught from 173 alerts against 76 from 162). Different families sitting at
  different operating points under one threshold turns out to be what a
  calibrated score does to populations of differing risk, not a mis-set
  threshold.

### 1.6 Found by the attribute screen (2026-10-09)

- **Guardrails could not act on ANY of the fleet (both causes fixed and rebuilt
  since).** Two multiplicative factors in `feature_confidence` each pinned
  it below the 0.80 destructive-action floor. (1) `attribute_coverage_factor`
  divided by every priority attribute, including Seagate's
  `smart_187`/`smart_188` (~32% coverage), capping non-Seagate drive-days at
  0.60; it is now scored against the attributes each drive MODEL reports.
  (2) `recency_factor` charged the normal daily telemetry cadence as a full
  day of staleness, capping every drive-day at exp(-24/48) = 0.6065; it now
  charges only the time beyond `expected_cadence_days`. Measured on the
  rebuilt gold table, 0.0% of 62,565,487 drive-days cleared the floor even
  after fix (1), which is how (2) was found. `build_gold_features` now fails
  outright if no drive-day can reach the floor, and
  `scripts/check_confidence_distribution.py` reports the per-factor breakdown.
  Measured after both fixes: **86.1%** of drive-days now reach the floor
  (0.0% before), with 0.00% newly blocked. The ~13% still blocked is the
  30-day telemetry warm-up (a drive needs 24 of the trailing 30 days for
  coverage >= 0.80, so its first 23 days are below it: 23/181 = 12.7%), which
  is intended. The largest model in the fleet, `WDC WUH722222ALE6L4` at 8.1M
  drive-days, went from 0% to 87% actionable. **Re-measured on 2026-11-10** on the gold table rebuilt for the
  chronological run (126,826,155 drive-days, `scripts/check_confidence_distribution.py`): **92.8%** reach the floor
  (29.5% under the pre-fix formula), 0.0% newly blocked, and `WDC WUH722222ALE6L4` (now 16.5M drive-days) is at 92.8%.
  The share below the floor is smaller than the 13% above, which fits the table now spanning a longer history over
  which the same 30-day warm-up weighs less (not broken down further). One model, `TOSHIBA MG11ACA16TE` (12,576
  drive-days, attribute coverage 0.50), reaches the floor on none of its drive-days under either formula.
- **`smart_196` (reallocation event count) is now a priority attribute.** It
  out-separates four of the five existing ones (0.306) at double the coverage
  of `smart_187`, reaching the drives where the Seagate attributes are null.
- **No neighbour-failure features.** Failure clustering weakens at finer
  spatial grain (1.33x per chassis against 3.35x per vault), so it is a cohort
  effect from filling a vault with one drive batch, not local correlation -
  and model and age are already featurized.
- Both code changes needed a full re-ingest through train to take effect, which
  **invalidated the frozen run that preceded the earlier frozen run (2026-10-09, no longer available)**. Every run of
  Section 1.1 was trained after them. The old warning to do it before Q3 was ingested no longer applies: Q3 was
  opened (Section 1.4). Full reasoning, including the
  hypotheses the screen refuted, is in
  `docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md`.

### 1.7 Three conventions these numbers depend on

(How the action tiers are derived from the score, step by step: Section 1.9.)

- **Action tiers are set in lift, not precision.**
  `threshold.action_tier_lift` (56.6 / 94.3 / 151.0 / 226.4) replaces the
  earlier per-tier precision targets, because precision moves with the base
  rate and lift does not. On validation they reproduce the former targets
  (0.15 / 0.25 / 0.40 / 0.60, a validation base rate of about 0.265%), so the thresholds should not move. Test
  lift is reported beside test precision. At the chronological split's validation base rate of 0.19% the same lifts
  convert to 10.9, 18.1, 28.9 and 43.4% (Section 1.1.9), and the migrate and drain targets become reachable.
- **Evaluated base rates differ from the label report.** The split date
  windows (`configs/model.yaml`, `splits`) decide which rows are scored, and the last 30 days of the data are
  censored for healthy drives, so the label table keeps only the failing drives' positives there. The label
  report's rate therefore counts positives the evaluation never scores. The rate the evaluation scores is in
  `data_build.evaluated_failure_rate` of the evaluation report, per drive-day; the per-drive rate is
  `fleet_failure_rate` in `validation_drive_level` and `test_drive_level`. On the chronological split (test ends 08-31,
  30 days before the data ends) the per-drive-day rate is 0.089% on validation and 0.083% on test, and the per-drive
  rate 0.19% (684 of 356,811 drives) and 0.23% (864 of 368,124). (The retired quarter-aligned run had 0.132% and
  0.094% per drive-day.) Quote the evaluated rate at the grain of the metric, and compare models across splits
  on drive-level lift rather than on raw precision.
- **The length of the TEST WINDOW moves the base rate, so precision is not
  comparable across split dates.** A drive counts as failing if any of its
  test rows falls inside a failure's horizon, so a longer test period catches
  proportionally more failing drives while the healthy denominator stays the
  size of the fleet. Lengthening the test window from 21 to 61 days took the
  evaluated base rate from 0.175% to 0.417% and precision from 48.6% to
  57.1%, with a model that is not better (Section 4.6). Per test-day the rate
  barely moves - 0.836, 0.717 and 0.683 x 10^-4 across 21-, 45- and 61-day
  windows - which is how you can tell the jump is the window and not the
  fleet.

  The chronological split still has unequal windows (27 days of validation against 46 of test), so its two base
  rates are not matched either: 0.19% over 27 days is 0.0071% per window day, 0.23% over 46 days is 0.0051%.
  Compare validation and test in ROC space (AUROC 0.906 on validation, 0.923 on test), not on precision alone.

  This is the same mechanism as a longer label horizon (Section 2.4), which
  the project went looking for deliberately, arriving instead through a
  change nobody flagged as a base-rate change. Two different routes to the
  same inflation, so treat **any** edit to `splits` or `horizons_days` as a
  change to what precision means.

  Compare runs whose windows differ in ROC space, where neither axis depends
  on the base rate: drive-level `auroc`, `positive_likelihood_ratio`
  (= recall / false_alarm_rate) and `test_drive_recall_at_far_*`, all logged
  by `make train`. Precision may be restated at a common base rate with
  `precision_at_failure_rate`, but that is arithmetic on the measured rates,
  not a second measurement, and it does not fix a mismatch in recall.

### 1.8 Where the evidence lives

Every number in this runbook comes from a file in the repository, in one of
three places:

| Folder | What is there | Description of every file |
|---|---|---|
| [`data/audit/`](../data/audit/) | Reports and results the pipelines write: training reports, experiment outputs, horizon comparison, deep dive, agent runs, run logs, the test-access log | [`data/audit/README.md`](../data/audit/README.md) |
| [`frozen_runs/`](../frozen_runs/) | One folder per frozen training run: spec, thresholds, both model stages, model card, figures, checksums | [`frozen_runs/README.md`](../frozen_runs/README.md) |
| [`docs/figures/`](figures/) | Copies of figures embedded here (Q3 cascade and horizon comparison; the chronological split run) | [`docs/figures/q3_2026/README.md`](figures/q3_2026/README.md), [`docs/figures/chrono_split/README.md`](figures/chrono_split/README.md) |

Where each section's numbers come from:

| Section | Source |
|---|---|
| 1.1.4 (Q1+Q2 -> Q3 runs) | Training reports `data/audit/data_quality_reports/model_evaluation_report_h<H>_q1q2_q3.json` and `action_tiers_h<H>_q1q2_q3.json`; cascade and survival Stage 2 `data/audit/cascade_q3_h30/`, `_h44/`, `_h60/`; horizon comparison `data/audit/horizon_q3/`; runs `frozen_runs/c459046e.../`, `a2cd06d5.../`, `804a20ce.../` |
| 1.1.4a (stacked Stage 2, not confirmed, frozen) | `data/audit/stack_q3_h30/`, `_h44/`, `_h60/`; launcher, logs and `CHECKSUMS.sha256` in `data/audit/stack_q3_logs/` (tracked) |
| 1.1.5 (deep dive) | `data/audit/deep_dive_q3_h30/` |
| 1.1.7 and 4.13 (knowledge component) | Scorer `frozen_runs/stack_h60_seed0/`; validation baseline `data/audit/agent_pit_validation_h60/`; store checks and rule screen `data/audit/agent_knowledge_h60/`; launchers in `data/audit/{stack_scorer_h60,agent_pit_validation_h60,agent_knowledge_h60}_logs/`; design and rule `docs/agent_knowledge_base.md` |
| 1.1.6 (cluster action policy) | `data/audit/cluster_policy_h30/` |
| 1.1.1 - 1.1.3 (April-May runs) | `frozen_runs/839d92bc.../`, `frozen_runs/fb58d957.../`; `data/audit/recall_policy_h30_seed0_v2/` and `data/audit/cascade_wide_net_h30/` |
| 4.7 - 4.10 (point-in-time policy, family calibration) | `data/audit/agent_point_in_time*`, `agent_pit_validation*`, `family_calibration.json` |
| 1.1.9 (chronological split run) | Training report `data/audit/data_quality_reports/model_evaluation_report_chrono_h30.json` and `action_tiers_chrono_h30.json`; model card `data/audit/model_cards/v1_h30d_chrono_h30.md`; Stage 2 variants `data/audit/stack_chrono_h30/`; frozen runs `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/` (`make train`) and `frozen_runs/stack_chrono_h30_seed{0,1,2}/` (Stage 2 variants and stack); the agent's point-in-time baseline `data/audit/agent_pit_validation_chrono_h30/` and knowledge store `data/audit/agent_knowledge_chrono_h30/` (reports, packed store); launcher and logs `data/audit/chrono_logs/`; figures `docs/figures/chrono_split/`; reproduce with `make chrono-run` (which includes the two agent steps) |
| 2.3 (loop cycle time, trust-score separation) | `data/audit/cycle_time_validation_h30.json`, `data/audit/trust_separation_validation_h30/` |
| 8.1 (fresh Q4 2026 test, prepared) | `configs/model.yaml` `serving` and `fresh_test`; the manifest `preregistration/q4_2026/manifest.json` once written; results in `data/audit/frozen_evaluations/` |
| Every look at test | `data/audit/test_access_log.jsonl` (tracked, append-only; `make test-looks` counts by kind) |

What git tracks under `data/audit/` and what stays local is listed in its
README; the Q1+Q2 -> Q3 results are all tracked.

### 1.9 How the tiers are set

The agent's four action tiers (warn, cordon, migrate, drain) are four thresholds on
one score. Stage 2 does not create them; it produces the score, and the thresholds
are chosen on the validation window (2026-05-21 to 06-16, 356,811 drives, 684 failing; no drive holdout on
this split) to meet a precision target each. The figures are for the current model, frozen run
`6ea7a5bcfb954deeb4a4208e4d802744` (Section 1.1.9), and for the frozen seed-0 stack scorer the agent's
evidence reads. The previous drive-holdout model (frozen run `c459046e`), whose tiers behaved
differently, is given for contrast:

1. **The score.** Stage 1 scores every drive-day; at or above the candidate
   threshold (0.1431, `frozen_runs/6ea7a5bc.../two_stage.json` `candidate_threshold`;
   0.235 on the previous model) Stage 2 re-scores it and the combined score is `0.1431 + 0.8569 x stage2`;
   below, the Stage 1 score stands (`src/models/two_stage.py::TwoStageModel.final_scores`).
   Per drive, the highest score in its window: a failing drive over the 30 days
   before failure, a healthy drive over the whole period
   (`src/models/evaluation.py::drive_level_table`).
2. **Lift to precision target.** `configs/model.yaml` `threshold.action_tier_lift`
   gives a lift per tier; times the validation drive failure rate (0.19%, 684 of
   356,811 drives; 0.589% on the previous model) it is the precision the tier must earn
   (`src/models/threshold.py::precision_targets_from_lift`). Lift is used so a target
   keeps its meaning when the failure rate changes between windows (Section 1.7).
3. **Threshold per tier.** On the validation drive-level precision-recall curve,
   each tier takes the cutoff with the most recall whose precision still meets its
   target (`tune_action_tiers`). A target no cutoff meets falls back to the curve's
   most precise point:

| Tier | Lift | Target on validation | Threshold | Validation P / R (caught, false alarms) | Test P / R (caught, false alarms) | Test drives flagged |
|---|---|---|---|---|---|---|
| Stage 1 net | | | 0.1431 | 2.1% / 80.3% (549, 25,268) | 2.2% / 85.0% (734, 32,579) | 33,313 |
| warn | 56.6 | 10.9% | 0.530 | 10.9% / 59.9% (410, 3,368) | 10.8% / 65.2% (563, 4,661) | 5,224 |
| cordon | 94.3 | 18.1% | 0.734 | 18.1% / 49.4% (338, 1,531) | 18.1% / 56.1% (485, 2,192) | 2,677 |
| migrate | 151.0 | 28.9% | 0.857 | 29.0% / 38.0% (260, 638) | 28.0% / 44.4% (384, 987) | 1,371 |
| drain | 226.4 | 43.4% | 0.935 | 43.6% / 15.4% (105, 136) | 52.4% / 20.4% (176, 160) | 336 |
| primary (step 4) | | 68% | 0.943 | 51.5% / 10.2% (70, 66) | 59.9% / 13.3% (115, 77) | 192 |

   Source: `data/audit/data_quality_reports/model_evaluation_report_chrono_h30.json`
   (`action_tiers`: `threshold`, `target_lift`, `target_precision`, `validation`,
   `test`) and `action_tiers_chrono_h30.json`; the thresholds are frozen in
   `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/action_tiers.json`. Every target is reachable and the four
   thresholds differ. On test the tiers hold their validation precision within a point (warn,
   cordon, migrate) or beat it (drain, 52.4% against 43.4%), and catch 5 to 7 points more of the
   failing drives, because test fails a little more often (0.23% against 0.19%).

   **Point in time** (nine validation snapshots, 05-23 to 06-16, `make chrono-pit-validation`; per
   drive-snapshot, so lower than the per-drive figures above), the same frozen thresholds give warn
   8.2% / 48.6%, cordon 14.9% [13, 17] / 35.7%, migrate 22.0% / 22.4% and drain 32.6% / 7.2%
   (`data/audit/agent_pit_validation_chrono_h30/cascade.json`). All four tiers fire.

   **The frozen stack scorer** (`frozen_runs/stack_chrono_h30_seed0/`, the arm the agent's evidence
   reads) is a separate fit and has its own thresholds from the same lift targets
   (`agent_thresholds_stack_chrono_h30_seed0.json` `action_tiers`; validation per drive, from
   `data/audit/cost_tiers_chrono_h30/stack.md`):

   | Tier | Threshold | Validation P / R (caught, false alarms) | Point in time P / R |
   |---|---|---|---|
   | warn | 0.9141 | 10.9% / 59.4% (406, 3,335) | 8.1% / 48.5% |
   | cordon | 0.9651 | 18.1% / 49.0% (335, 1,518) | 14.9% / 35.7% |
   | migrate | 0.9844 | 29.0% / 39.0% (267, 655) | 22.2% / 23.3% |
   | drain | 0.9951 | 43.5% / 22.5% (154, 200) | 34.8% / 11.1% |

   The stack's drain tier catches more failing drives on validation than the cascade's (22.5% against
   15.4% recall at the same precision); the other three tiers sit within a point. Seeds 1 and 2 have
   their own thresholds in `frozen_runs/stack_chrono_h30_seed1/` and `..._seed2/`.

   **On the previous model** (base rate 0.589%) the same lifts converted to
   33.3%, 55.5%, 88.9% and 133%: warn (0.653) and cordon (0.836) worked (17.3% / 60.9% and
   34.8% / 42.4% on Q3), but migrate's target was met only by the top two validation drives and
   drain's not at all, so both shared 0.926 and flagged 6 drives on Q3 and were not usable tiers
   (`model_evaluation_report_h30_q1q2_q3.json`).
4. **The primary threshold is separate** (`tune_drive_level_threshold`): it aims at
   68% precision (90% until 2026-11-10) with at least 10% recall, cannot reach it, and takes the most
   precise cutoff with 10% recall: 0.943, giving 51.5% at 10.2% recall on validation and 59.9% at 13.3% on
   test (`model_evaluation_report_chrono_h30.json` `threshold`; on the previous model 0.919, 75.0% on
   validation and 59.0% on Q3).
5. **Run-time gates** (`src/models/action_tiers.py::determine_action_tier`): migrate
   and drain need feature confidence >= 0.80 (`configs/agent.yaml`
   `feature_confidence.min_confidence_for_destructive_action`), a mature drive and
   fresh telemetry, otherwise they become cordon. Then `src/agent/nodes.py::make_plan_node`
   applies hysteresis (`loop.hysteresis_cycles_required`, 1 since 2026-11-10 as ADR 0003
   recommends, so a tier takes effect on the first cycle that scores it; it was 2) and a cooldown after
   an action (3,600 s), both in `configs/agent.yaml` `loop`.
6. **Where the cluster policy enters** (`docs/cluster_action_policy.md`): between 3
   and 5, the drive's (cluster, tier) cell can move it one band up or down, by how
   often that cell failed on validation compared with each band. The clustering never
   sees the score, so Stage 2's precision shapes which drives sit in each tier, not
   the clusters.

**On the current model the thresholds transfer:** validation and test base rates are close (0.19% and
0.23%), every tier's test precision is within a point of its validation precision or above it, and the
primary threshold gives 51.5% on validation and 59.9% on test. **On the previous model they gave lower
precision on Q3** because fewer drives failed there (0.300% against 0.589%); recall held (Section 1.1.5).

| Current model: validation curve with the tiers marked | Current model: base rates and precision, both designs |
|---|---|
| ![Validation drive-level precision-recall curve of run 6ea7a5bc with the primary threshold and the four action tiers marked](figures/chrono_split/model_h30_chrono_validation_precision_recall.png) | ![Validation and test base rates and precision of the chronological and the drive-holdout designs](figures/chrono_split/chrono_base_rate_transfer.png) |

*Left, the validation precision-recall curve of `6ea7a5bc` per drive (solid) and per drive-day (dashed), with
the primary threshold, each tier at its threshold and the top-K points. Right, the base rates of validation and
test on both split designs, and the precision at the primary threshold: close on the chronological split, a
factor of two apart on the drive-holdout one, where validation overstated test.* The same curve on test is
`figures/chrono_split/model_h30_chrono_test_precision_recall.png` (Section 1.1.9).

| Previous model: how the tiers were set (validation curve, lift-derived targets) | Previous model: lift x base rate = target |
|---|---|
| ![Validation drive curve of run c459046e with tier thresholds and targets](figures/q3_2026/cluster_tier_thresholds_validation.png) | ![Lift times base rate on validation and Q3 for run c459046e](figures/q3_2026/cluster_tier_lift_targets.png) |

*For contrast, the drive-holdout model `c459046e`: at its 0.589% validation base rate the migrate and drain
targets (88.9% and 133%) sit at or beyond the top of the curve, so both tiers share one cutoff.*

The per-run curves of the current model are in `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/figures/`,
copied as `docs/figures/chrono_split/model_h30_chrono_{train,validation,test}_{precision_recall,confusion}.png`;
those of the previous model are `docs/figures/q3_2026/model_h30_{train,validation,test}_*.png`.

**Cost-based tiers (2026-11-07, Section 1.1.7).** `src/models/threshold.py::tune_cost_tiers`
places each tier where its action pays for itself on validation (`r x caught - false alarms`,
i.e. flag while marginal precision >= 1 / (1 + r)), with `r` per action in
`configs/model.yaml threshold.action_cost_ratio`. The ratios there (warn 100, cordon 20,
migrate 5, drain 2) are placeholders for an operations decision. `threshold.tier_rule: lift`
(the default) keeps the lift tiers above; `cost` makes the agent read a scorer's
`action_tiers_cost`. On the chronological seed-0 stack at r = 20, cordon would sit at 54.7%
recall (15.1% precision) instead of 49.0% (18.1%); at r = 100, warn at 68.0% (7.3%) instead of
59.4% (10.9%) (`frozen_runs/stack_chrono_h30_seed0/cost_tiers_validation.md`). On the 60-day
drive-holdout stack the same r = 20 moved cordon from 44% recall (64% precision) to 67% (30%).
The strict tiers' low recall is a choice of targets, not a property of the model. The optimum
depends on the failure rate: test fails at 0.23% against validation's 0.19% on this split (Q3 was
half its validation's on the drive-holdout one).

**What the lift tiers assume, on the chronological run (2026-11-10).** `make chrono-cost-tiers`
(`scripts/cost_tier_report.py`; outputs and README in `data/audit/cost_tiers_chrono_h30/`) asks the
inverse question on the four chronological arms, validation rows only: for which `r` is each lift tier's
threshold the cost-optimal cut? That is read off the convex hull of the validation drive curve
(`src/models/threshold.py::implied_cost_ratio`).

| Tier | Implied r (stack / LightGBM / Cox / cascade) | Marginal precision at the cut | Placeholder r |
|---|---|---|---|
| warn | 35.6 / 34.6 / 35.6 / 34.0 | 2.7-2.9% | 100 |
| cordon | 16.4 / 17.3 / 17.6 / 19.9 | 4.8-5.8% | 20 |
| migrate | 5.1 / 5.8 / 6.8 / 6.2 | 12.8-16.3% | 5 |
| drain | 3.6 / 2.2-2.6 / 3.3 / 1.9 | 21.7-33.9% | 2 |

- **The lift targets already encode a cost.** They assume one prevented failure is worth about 35
  warnings, 16-20 cordons, 5-7 migrations and 2-4 drains, the same on all four arms. The placeholder
  ratios agree for cordon, migrate and drain; for warn they are three times higher.
- **The rule matters little; the ratio is the decision.** At the placeholder ratios the cost tiers move
  warn from 59-60% to 68-69% drive recall (precision 10.9% to 6.5-7.3%; 3,741-3,778 drives flagged to
  6,405-7,296) and cordon from 49% to 51-55%; migrate and drain barely move. The net value gained is
  8-9% at warn and 2-4% at cordon, measured on the drives both rules were tuned on. Point in time, the
  cordon net is within 2% either way.
- **What operations has to supply** is now four quantities per action rather than an abstract ratio:
  `configs/model.yaml threshold.cost_model` takes `failure_cost`, and an `action_cost` and `p_save` per
  tier, and derives `r = p_save x failure_cost / action_cost - 1`
  (`src/models/threshold.py::cost_ratios_from_costs`). All null (the default) keeps the placeholder
  ratios and changes nothing; partly filled raises. `scripts/freeze_stack_scorer.py` derives its cost
  tiers through the same resolver, so a re-freeze carries them into the agent's thresholds file.
  `make chrono-cost-tiers COST_ARGS="--failure-cost ... --action-cost warn=... --p-save warn=..."`
  tries costs without editing the config.
- **Not credited:** late hits. On the chronological split days 31-60 after a validation snapshot lie in
  the test period, so the report reads no failure after 07-16.

**Where a knowledge rule would enter.** Between the score tier and hysteresis
(`src/agent/nodes.py`, `make_plan_node(knowledge_rule=...)`), so hysteresis, cooldown and the
control arm see the adjusted tier. No rule is enabled (`configs/agent.yaml knowledge.rule:
none`); none passed the screen of Section 1.1.7.

## 2. How to run the pipeline

### 2.1 Setup

```bash
make install
```

### 2.2 Q4 2025 - Q2 2026, quarter-aligned (the default until 2026-11-06)

**Superseded as the default** by the Q1+Q2 -> Q3 window of Section 1.1.4
(`configs/model.yaml` `splits`; the key table in Section 9 lists the old and
new values). The window below is kept as the record of the runs made on it.

**Run once, on 2026-10-18** - results in Section 4.6. The numbers of
the earlier frozen run (2026-10-09, no longer available) come from a narrower window, below, and this window's
precision is not comparable to them (Section 1.7).

Q4 2025 and Q1 2026 train and validate; Q2 2026 tests. `configs/data.yaml`
ingests 2025-10-01 to 2026-06-30 (273 days). `configs/model.yaml` uses a
30-day horizon with `train_end: "2026-02-14"`, `validation_end:
"2026-03-31"`, `test_end: "2026-05-31"`.

| Window | Dates | Days | Was (frozen run) |
|---|---|---|---|
| train rows | 2025-10-01 .. 2026-01-15 | 107 | 75 |
| purge gap | 2026-01-16 .. 2026-02-14 | 30 | 30 |
| validation | 2026-02-15 .. 2026-03-31 | 45 | 25 |
| test | 2026-04-01 .. 2026-05-31 | 61 | 21 |
| inference | 2026-06-01 .. 2026-06-30 | 30 | 30 |

Three things follow from it:

- **The test period roughly triples**, 21 days to 61. Test failing drives
  should go from 621 to around 1,800, which is the direct lever on the
  frozen run's precision CI of [38.9%, 58.2%] - 19 points wide, and the
  weakest part of the current measurement.
- **`train_end` splits inside Q1 rather than on the quarter boundary.** Strict
  Q4-trains / Q1-validates would leave only 62 days of training rows after the
  30-day purge, fewer than the 75 the frozen run had. Splitting at 2026-02-14
  gives 107 days of training and still 45 of validation.
- **June 2026 is not evaluated, but is scorable.** Rows after
  `validation_end` are labeled `split="test"`, and `train_model` applies
  `test_end` as a hard cap when extracting, so June stays out of every
  metric. Its 30-day labels are censored anyway (the data ends 2026-06-30).
  It is what `make score-fleet` scores.

This is **not** the frozen run's window, so its figures will not be directly
comparable to the earlier frozen run (2026-10-09, no longer available). To reproduce it instead: `sources.backblaze.start_date:
"2026-01-01"` with `2026-04-15` / `2026-05-10` / `2026-05-31`.

Bronze reflects whatever was last ingested, and `make build-silver` reads
Bronze rather than the raw CSVs, so narrowing `start_date` does not narrow
what the pipeline sees until Bronze is rebuilt. Coming from a wider window:

```bash
rm -rf data/bronze/backblaze
make clean-data clean-kept
make ingest-backblaze
make build-silver
make build-features
make build-labels
make train                     # add TRAIN_ARGS=--keep-work-dir to keep arrays
make experiment-model          # optional, see Section 6
make score-fleet
make final-report              # runs make plots first
```

Expect about 94M drive-days - 1.5x the 62,565,487 of the 2026-10-06 build,
and well under the 123,351,646 that surfaced the memory bugs in Section 3.
Changing only model or split settings needs `make train` onwards, not a
rebuild of features or labels.

### 2.3 Measuring the agent, not the model (`make agent-fleet`)

**Run on 2026-10-18** (Section 4.7: the backtest looks ahead and is not to be quoted; Section 4.8: the
point-in-time measurement over nine dates, which is). The setup below, written before those runs, is kept
as the record; its dates are those of the data at the time (to 2026-06-30). Section 1.1.1's figures -
57.1% precision at 12.0% recall - describe a threshold applied to scores. They say nothing about the agent.
Between a score and an action sit the guardrails, the 0.80 confidence
floor, two-cycle hysteresis, the per-drive cooldown, the control arm and
one-action-per-cycle. Every one can only *remove* actions. Sections 4.7 and 4.8
found that on this data they remove nothing that matters for precision: hysteresis sees identical evidence on
a fixed snapshot, cooldown never fires, the gates downgrade migrate and drain to cordon (which still acts), and
the topology guardrails are fed defaults.

`src/agent/fleet.py` binds the MAPE-K loop to the real gold features and
the trained model (`make agent-fleet`); execution stays simulated, because
there is no datacenter to cordon a drive in. `src/agent/backtest.py` scores
the decisions against the label table.

**Which window, and the horizon trap.** A row is scoreable only if the data
outlives its horizon. With data to 2026-06-30:

| Horizon | Last scoreable row | Usable June days |
|---|---|---|
| 7 days | 2026-06-23 | 23 |
| 14 days | 2026-06-16 | 16 |
| 30 days | 2026-05-31 | 0 |

So the inference window has no 30-day label, but it *does* have 7- and
14-day labels. That gives an agent-level measurement on data no model
choice has ever touched - it does not consume the test split:

```bash
make agent-fleet ARGS="--start-date 2026-06-01 --end-date 2026-06-23 \
    --cycles 200 --score --score-horizon-days 7"
```

Two things that figure is not. It is **7-day** precision and belongs in no
column beside a 30-day one (Section 1.7). And the model is trained for 30
days, so a drive that fails on day 20 is a 7-day false positive - expect
the number to be lower than Section 1.1.1's for that reason alone, before any
agent filter has removed anything.

The `--end-date` matters more than it looks: `latest_row_per_drive` keeps
each drive's *last* row, so snapshotting through 2026-06-30 yields rows
that are censored at every horizon and nothing to score. The run warns when
the window extends past the boundary.

The test-split backtest below has ground truth but **is not point-in-time**
- the maturity gate and the latest-row snapshot both look ahead - so quote
nothing from `--score`; use `make agent-pit` (Section 4.7) for any precision
or recall figure. It remains useful for exercising the loop itself, and it
records a test-split access (`src/models/access_log.py`):

```bash
make agent-fleet ARGS="--start-date 2026-04-01 --end-date 2026-05-31 \
    --cycles 500 --score"
```

**One action per cycle**, so `--cycles` bounds how many drives the agent can
reach; drives never selected are reported as attrition rather than as
policy rejections. The snapshot is fixed for the run and the candidate pool
advances as drives are acted on or found permanently blocked - without
that, the plan node's `max(drives, key=p_fail)` re-picks the same drive
every cycle forever.

**Loop cycle time (measured 2026-12-03; Phase 11).** The design target is under 5 minutes
(`configs/agent.yaml` `loop.target_cycle_time_seconds`: 300). A live loop that acts pays a snapshot refresh
(read the latest features, score every drive) and one Monitor-to-Validate cycle, so that sum is the target;
a fixed-snapshot run of many cycles is many decisions on one refresh, and its total is reported only for
information. Every `make agent-fleet` report now carries a `timing` block (`src/agent/timing.py`).
`make cycle-time-validation` measures it on the 2026-06-16 validation fleet with the frozen 30-day model
(`6ea7a5bc`), 200 cycles, and writes `data/audit/cycle_time_validation_h30.json`:

| Measure | Value |
|---|---|
| Drives scored | 354,895 (1,909 above the warn threshold) |
| Snapshot refresh (features read, every drive scored) | 44.0 s |
| One MAPE-K cycle, p50 / p95 / max | 4.9 ms / 7.3 ms / 10.7 ms |
| Refresh + p95 cycle, against 300 s | **44.0 s: within target** |
| Peak RSS | 1.86 GB |

The refresh is all of it; the graph itself (rules, guardrails, a SQLite checkpoint per node) costs
milliseconds. Not measured: a moving clock (each refresh here reads one day already on disk, not a new
day's ingest), and the API path, where a human's review time is outside the loop by design.
`make benchmark-cycle-time` (opt-in, `RUN_BENCHMARKS=1`) runs the graph on a synthetic 355,000-drive fleet
as a regression check of the cycle alone. The run reads validation dates only and logged no test look.

**Trust-score separation (measured 2026-12-03; Phase 11).** Does the trust score tell good decisions from
bad ones? `make trust-validation` runs `make agent-fleet` with every candidate decided (`--cycles 0`) on nine
validation dates (2026-05-21 to 06-14, every 3 days) with the frozen stacked scorer and its tier thresholds,
joins each decision to its 30-day gold label, and writes `data/audit/trust_separation_validation_h30/`
(`scripts/analyze_trust_separation.py`, `src/reliability/separation.py`). The latest outcome horizon ends
2026-07-14, before the first test day; the script refuses to read labels otherwise. No test look was logged.

| Class (26,924 decisions, none censored) | Decisions | Drives | Provisional mean | Final mean |
|---|---:|---:|---:|---:|
| Correct action (cordon, migrate or drain; the drive failed) | 1,035 | 299 | 0.506 | 1.000 |
| Unnecessary action (acted; the drive did not fail) | 5,698 | 1,425 | 0.492 | 0.300 |
| Not acted (warn), drive failed | 698 | 143 | 0.471 | 0.600 |
| Not acted, drive did not fail | 19,374 | 2,721 | 0.470 | 1.000 |
| Blocked by a hard guardrail | 119 | 49 | 0.000 | 0.000 |
| Safety-violating | 0 | 0 | - | - |

Correct against unnecessary actions, 6,733 actions on 1,636 drives (95% intervals resample drives):

| Score | AUROC |
|---|---|
| Provisional trust score | 0.682 [0.646, 0.715]; KS 0.274 |
| p_fail alone | 0.682 [0.646, 0.715] |
| Final trust score (sanity check) | 1.000 |

What this shows, plainly: the provisional score separates correct from unnecessary actions better than
chance, but only because it is p_fail. On an action that passes every guardrail its multipliers are all 1,
so it ranks exactly as p_fail does, and the AUROC is the model's ranking among the drives the agent chose to
act on. It adds no signal of its own until a guardrail or safety check intervenes, and on these dates none
did except the 119 blocks, whose drives all stayed healthy. The final score is computed from the outcome and
separates by construction. Safety-violating decisions come only from simulator chaos scenarios, which
`agent-fleet` does not run, so there were none to report.

### 2.4 The 60-day horizon experiment (parked 2026-10-18; run 2026-11-06, Section 1.1.4)

**Run on 2026-11-06** on the Q1+Q2 -> Q3 window, as 30 / 44 / 60 days on
identical training rows: no horizon ranks drives better or warns earlier than
30 days, and the precision gain is the base rate (Section 1.1.4). The setup
below is kept as written.

Set up, then parked before any result existed. Nothing in Sections 1 or 4
comes from it. Recorded here because the setup cost a day and the reasoning
still stands.

**Why it was worth trying.** Precision moves with the base rate, and
lengthening the label raises it directly: 14 to 30 days took precision from
about 33% to 46.3% at comparable recall (Sections 4.2 and 4.3). A 60-day label
roughly doubles the positive rate again. Holding the frozen run's measured
recall and false-alarm rate, that arithmetic implies about 65% precision -
separability degrades against it, but the 14-to-30 result shows the net can
come out positive.

**Why it needs four quarters.** The test period has to end a full horizon
before the data does (Section 5.7), and the purge window stops training a
horizon before `train_end`. On two quarters a 60-day horizon leaves too little
of either.

**To resume.** Q3/Q4 2025 are already downloaded and still listed in
`download.backblaze.quarters`, so no download is needed. Set
`sources.backblaze.start_date: "2025-07-01"`, add `60` to `horizons_days`, and
set `train_end: "2026-02-01"`, `validation_end: "2026-03-17"`, `test_end:
"2026-05-01"` - boundaries sized so the same dates serve both the 30-day
control and the 60-day treatment, which is what makes the horizon the only
variable between the two runs. Then rebuild from `make ingest-backblaze` and
train twice:

```bash
make train                                          # 30-day control
make train TRAIN_ARGS="--horizon-days 60"           # 60-day treatment
```

**What it costs.** 123,351,646 drive-days against 62,565,487, and a label
table about 2.7x larger - twice the drive-days across four horizons rather
than three. That volume is what surfaced two memory bugs, both since fixed:
Bronze profiling aggregating every column at once
(`src/ingest/profiling.py`), and two whole-table collects in
`build_silver`'s finalize stage (`src/preprocess/quality_checks.py`,
`src/preprocess/feature_maturity.py`). A third failure in the same run was
never localized - the stage was not captured in the log - so expect to
diagnose one more before the chain completes.

**How to read the result, when it is run.** Not on precision. Precision and
AUPRC both rise mechanically with the base rate, so compare in ROC space -
drive-level `auroc` and recall at a matched false-alarm rate, both logged by
`make train` (Section 1.7). Flat AUROC means the precision gain is
definitional and must be reported as such.

Three consequences to expect:

- **The drain tier breaks.** `action_tier_lift` converts at each split's own
  failure rate, so at a doubled rate the drain tier asks for 226.4 x 0.53% =
  1.20 precision and becomes unreachable. `tune_action_tiers` flags
  `target_met: false` and falls back, which is correct but reads as a
  regression.
- **The purge window is asymmetric.** At 30 days training rows run to
  2026-01-02, at 60 days only to 2025-12-03, so the 60-day model trains on
  about a month less data. If 60 days wins it wins despite that; if it loses,
  the confound is live and the clean follow-up is a 30-day run with
  `train_end` pulled back to match.
- **A 60-day claim is a weaker claim.** "Fails within 60 days" is less
  specific than "within 30". More lead time is operationally fine, but a
  precision figure earned that way does not satisfy the goal in Section 7,
  which names a 30-day horizon.

### 2.5 Q1 2026 only (the configuration of Sections 4, 4.1 and 5)

`configs/data.yaml`: `sources.backblaze.end_date: "2026-03-31"`.
`configs/model.yaml`: `primary_horizon_days: 14` and `splits` with
`train_end: "2026-02-22"`, `validation_end: "2026-03-06"`, `test_end:
"2026-03-17"`. One quarter is too short for the 30-day horizon once training
stops a horizon before `train_end`. Then the same commands as 2.2.

### 2.6 Things that go wrong, and where to look

- **Empty or tiny test split:** the split dates do not match the data. Check
  `train_model_splits_loaded` in the log.
- **`memory_limit_exceeded` (exit code 86):** the process exceeded its RSS cap.
  Lower `model.max_train_rows`, `diagnostics.baseline_max_rows` or
  `diagnostics.shap_max_rows`, or raise `resource_limits.max_memory_gb`.
- **Scratch files:** the kept work directory `data/tmp/train_model_frame_*`
  holds several GB. Delete it with `make clean-kept` when you are done.
- **Stale results after a code change:** re-run `make train` before judging
  any experiment. Runs made on older code are not comparable.
- **`make agent-fleet` exhausting RAM on a long run:** three compounding
  allocations, fixed on 2026-10-18. `apply_hysteresis` rebuilds
  `drive_risk_state` as `{**state, drive: ...}` every cycle and never removes
  an entry, so it grew one entry per drive ever decided and every copy was
  checkpointed; the checkpoint store defaulted to `:memory:`, which retains
  all history, so 10,000 cycles held ~19 GB; and `score_snapshot` built the
  whole fleet as one float64 matrix (0.7 GB at 356k x 246, copied twice on
  the way to the model). Now: scoring is batched, the runner prunes the risk
  state to the live pool each cycle (which holds it at about one entry, since
  a drive is decided twice and then leaves), and the default checkpoint is a
  temporary file deleted on exit. `peak_risk_state_entries` is in the report
  so a pruning regression shows up as a number rather than as memory growth.
- **`make agent-fleet` dying within seconds of starting, before any cycle:**
  the snapshot loader, not the loop. `chunked_inner_join` slices its left
  side with `left.slice(offset, n)`, which pushes into the Parquet reader
  only when the scan is UNFILTERED. Filtered, Polars must evaluate the
  filter across the whole scan to resolve row offsets, so each slice
  materializes the entire window at full width: 16 GB for a 23-day window at
  246 columns, 43 GB for a 61-day one. The first squeezed under the cap, the
  second did not. `load_fleet_snapshot` now applies the window to a
  two-column projection and joins those `(drive_id, date)` pairs against the
  unfiltered scan - the shape `pipelines/score_fleet.py` uses. A test asserts
  the plan reaching the join contains no FILTER.
- **`memory_limit_exceeded` at the very end of `make ingest-backblaze`,
  after every file logged successfully:** this was Bronze profiling, not the
  ingest. It ran one 16-column `null_count()` over the whole Bronze dataset,
  which materialized every column at once - about 20 GB at 365 days and
  within the cap at 181. Row and null counts now come from the Parquet
  footers and everything else is accumulated per partition
  (`src/ingest/profiling.py`). If you hit it on an older checkout, Bronze is
  already complete - profiling runs after the loop - so `make build-silver`
  can go ahead; only the audit report is missing, and nothing downstream
  reads it. `backblaze_ingest_complete` in the log marks the point where the
  ingest itself finished.

## 3. Memory: what was wrong and what fixed it

The first real runs crashed with allocation failures ("Cannot allocate memory",
Rust "memory allocation of N bytes failed") at different steps, each time one
step later after a fix.

**Root cause.** The cap was `RLIMIT_AS` (virtual address space). Polars
(jemalloc), glibc's per-thread arenas, and LightGBM/OpenMP thread pools
reserve address space they never touch, so measured resident memory was 6–10 GB
when the cap tripped at a 20 GB limit.

**Fix.** The cap is now enforced on resident memory (RSS) by a watchdog thread
in `src/resource_limits.py`. It samples `/proc/self/statm` every 0.25 s and
exits the process with code 86 and a `memory_limit_exceeded` log line when RSS
exceeds `resource_limits.max_memory_gb`. It is Linux-only.

**Pipeline shape that keeps real memory low** (`pipelines/train_model.py`):

1. Each heavy step is its own subprocess (`--stage assemble`,
   `--stage extract-split --split {train,validation,test}`), handing results to
   the next step as Parquet or `.npy` files.
2. Large Parquet files are read one row group at a time, and each slice is
   written to disk as soon as it is filtered. This avoids uncontrolled
   parallel decoding and in-memory accumulation.
3. Numpy feature matrices are built directly from the spilled parts, never via
   a combined DataFrame (combining and then converting needed about 10 GB at
   once).
4. Training rows are capped (`model.max_train_rows: 5000000`): all failure rows
   are kept, healthy rows are sampled deterministically by hash.

**Measured peaks on Q1** (from the `memory_checkpoint` logs, since removed):
about 3.0 GB during the join, 6.0 GB for the train extraction, 6.8 GB for
validation, 2.1 GB for test; training and evaluation completed under the cap.

**Scratch location.** Scratch files go to `resource_limits.scratch_dir`
(default `<gold_dir>/../tmp`), because `/tmp` was too small on the reference
machine.

### 3.1 DuckDB spike (not in the pipeline)

`pipelines/spike_duckdb_extract.py` reimplements the train-split extraction
in DuckDB to test whether it needs less memory than the Polars version. It
does the filter, the negative-row sample, the casts and the null handling in
SQL, spills to a temp directory under a memory limit, and then reads the
result into a preallocated float32 matrix.

**Status:** tested on a small synthetic table only. The uncapped output
matches the pipeline's `feature_matrix` exactly, including nulls and labels.
Nothing has been measured on real data yet.

**To measure on real data:**

```bash
make train TRAIN_ARGS=--keep-work-dir
uv run python pipelines/spike_duckdb_extract.py --work-dir data/tmp/train_model_frame_XXXX --memory-limit 8GB
```

The script prints JSON with `peak_rss_mb`, `total_seconds` and `row_count`.
Compare `peak_rss_mb` with the Polars extraction's peak of about 6.0 GB
(Section 3). Add `--compare` only on data small enough to hold twice in
memory.

**Caveats:**

- The negative-row sample uses DuckDB's hash, so the kept rows differ from
  the Polars sample. Both are deterministic, but a DuckDB run is not
  comparable row for row with a Polars run.
- It writes `x_train.duckdb.npy` and `y_train.duckdb.npy`, so the existing
  arrays are not overwritten. Delete them after the measurement.
- Delete the kept work directory with `make clean-kept` when finished.

**Decision rule:** if DuckDB's peak is clearly lower at a similar runtime,
move the other heavy steps (join, validation and test extraction, silver and
gold) to DuckDB one at a time, each checked for exact equality first. If it
is not clearly lower, keep the Polars pipeline and the RSS watchdog.

## 4. Model results, in the order they were measured

Sections 4.1 to 4.5 run chronologically, each building on the baseline
recorded immediately below; 4.5 is the most recent full breakdown, and
The earlier frozen run (2026-10-09, no longer available) superseded it.

**Q1 2026, 14-day horizon - the first working model.**
All drive-level numbers use the per-drive rule in Section 5.1. The validation
split chooses thresholds; the test split reports them.

| Run | Val drive AUPRC | Test drive AUPRC | Test drive precision at recall |
|---|---|---|---|
| Logistic regression baseline | 0.056 | 0.070 | – |
| First real run: `is_unbalance`, no regularization, no early stopping | ~0.04 | 0.028 | 25% at 0.3% |
| `is_unbalance` + regularization (early stopping on logloss, bug) | – | – | stopped at ~13 trees |
| Shipped: sqrt weight + regularization + early stopping on average precision | 0.230 | 0.158 | 23% at 30% (92/309 failing) |
| Same config, later data build (297 failing test drives) | 0.233 | 0.121 | 22% at 26% (78/297) |
| Same config, rebuilt data (2026-10-06, 309 failing test drives) | 0.212 | 0.165 | 22% at 36% (111/309) |

**Run-to-run spread is larger than first assumed.** The last two rows used
the same code but different gold and label builds, and the test drive AUPRC
moved from 0.121 to 0.165. The data changes between builds (the test split
row count moved between runs, for example 3,767,355 and 3,768,140), so this
is not pure sampling noise. Treat any single run's AUPRC as approximate to
about ±0.04 until the data build is frozen and the same build is rerun.
Compare variants only within one build.

**Action tiers** (same run as the last row): thresholds chosen on validation
for each tier's precision target:

| Tier | Target precision | Validation precision / recall | Test precision / recall |
|---|---|---|---|
| warn | 15% | 15% / 49% | 12% / 41% |
| cordon | 25% | 25% / 40% | 17% / 30% |
| migrate | 40% | 40% / 26% | 26% / 17% |
| drain | 60% | 61% / 10% | 29% / 5% |

Validation-chosen thresholds lose precision on test, and the drain tier
reaches only about 5% recall. Set tier targets with that shrinkage in mind.

### 4.1 Per drive family (2026-10-06 build, top 3 families)

Each family's own model was compared with the pooled model on the same test
drives. AUPRC does not depend on the threshold, so it is the fair comparison.

| Family | Train rows | Failing test drives | Own model AUPRC | Pooled model AUPRC |
|---|---|---|---|---|
| ST12000NM0008 | 274,779 | 32 | 0.267 | 0.303 |
| HGST HUH721212ALN604 | 143,574 | 34 | 0.128 | 0.217 |
| TOSHIBA MG08ACA16TA | 581,298 | 30 | 0.123 | 0.207 |

**Conclusion:** a separate model per family did worse than the pooled model
for all three families. The pooled model learns from more failures than any
one family has, and that outweighs whatever the family-specific signal adds.
Per-family models are not the route to the goal. The per-family report had a
bug (it counted positive rows instead of drives), fixed in `e854b63`.

### 4.2 Q1 + Q2 2026, extended features (2026-10-06, 14-day horizon)

First run on two quarters: 62,565,487 drive-days, 363,548 drives, 620 failing
drives in the test split (the Q1 runs had about 300). Splits: train to
2026-04-15, validation to 2026-05-10, test to 2026-05-31. All numbers are
drive level, on test, with thresholds chosen on validation. Source: the
`make experiment-model` output of that run.

> **Caveat found after this run.** `splits.test_end` was not applied: the
> test set ran to the last day of the data (2026-06-30), not 2026-05-31. In
> the final 14 days a healthy drive-day has no label and is dropped, while a
> failing drive-day keeps its positive label. So some of the 620 failing test
> drives were scored with no healthy rows from the same dates beside them.
> The comparisons between variants below are unaffected (all share the same
> rows); the absolute precision figures are likely somewhat flattering. Fixed
> in `pipelines/train_model.py::_split_period_predicate`. **Re-measured on
> 2026-10-06 with the test set cut at 2026-05-31** (same model: 447 trees,
> same validation; 455 failing and 353,633 healthy test drives):
>
> | Validation recall target | Test, corrected window | As first reported below |
> |---|---|---|
> | 5% | P 36.2%, R 3.7% (17 caught, 30 false alarms) | P 44.0%, R 5.3% |
> | 10% | P 33.6%, R 7.9% (36, 71) | P 39.6%, R 10.5% |
> | 20% | P 33.9%, R 13.6% (62, 121) | P 37.1%, R 15.8% |
> | 35% | P 26.8%, R 26.6% (121, 330) | P 30.2%, R 29.5% |
>
> So the 14-day figures below overstate precision by about 4 to 8 points,
> and test drive AUPRC is 0.154, not 0.192. Against this corrected baseline
> the 30-day horizon (Section 4.3: 46.3% at 9.2% recall, AUPRC 0.213) is a
> larger gain than it first appeared. Of the 330 healthy test drives alerted
> at the 35% threshold, 43 failed 15-60 days later. The two-stage model was
> again no better (33.0% at 6.6% recall for the 10% target).

**Feature ablation** (same rows, same settings, columns zeroed out):

| Variant | Columns removed | Trees | Drive AUPRC val | Drive AUPRC test | Test at val "precision >= 50%" |
|---|---|---|---|---|---|
| `reg_spw` (all features) | 0 | 447 | 0.318 | 0.192 | P 33.8%, R 25.8% (160 caught, 314 false alarms) |
| `reg_spw_old_features` | 26 | 336 | 0.328 | 0.189 | P 32.1%, R 26.9% (167, 353) |
| `reg_spw_no_lifetime` | 7 | 391 | 0.326 | 0.198 | P 31.9%, R 26.3% (163, 348) |
| `reg_spw_no_secondary` | 15 | 431 | 0.333 | 0.195 | P 32.9%, R 25.0% (155, 316) |

The four variants are within 0.01 test AUPRC of each other, well inside the
run-to-run spread seen before (about 0.04). **The new features did not improve
the model.** `active_defect_total` takes 37-45% of the split gain when present,
but it restates information the rolling counters already carried. Removing
lifetime counters (the paper's choice) made no measurable difference either.

**Precision at fixed recall** (`reg_spw`, test):

| Recall target | Stage 1 alone | Two stage |
|---|---|---|
| 5% | P 44.0%, R 5.3% (33 caught, 42 false alarms) | P 43.2%, R 5.6% (35, 46) |
| 10% | P 39.6%, R 10.5% (65, 99) | P 40.6%, R 9.4% (58, 85) |
| 20% | P 37.1%, R 15.8% (98, 166) | P 35.3%, R 18.7% (116, 213) |
| 35% | P 30.2%, R 29.5% (183, 423) | P 29.0%, R 30.8% (191, 467) |

- **The 90% at 10% recall target is not met: 39.6%.** The Q1 result at the
  same recall was about 37.5% (30 caught, 50 false alarms), so doubling the
  data confirmed the number rather than changing it.
- **The two-stage model is no better than Stage 1 alone** at any recall level.
  It stays an experiment and is not wired into training or scoring.
- At the validation threshold for 95% precision the model flags 4 test drives
  (2 right, 2 wrong); `reg_spw_no_secondary` cannot reach 95% on validation
  at all.
- Validation is consistently better than test (drive AUPRC 0.32 against 0.19).
  The split quirk in Section 8 (held-out drives' history inside validation) is
  one likely cause; it has not been isolated.

**False alarms** (`reg_spw`, threshold for 35% recall):

| | Validation | Test |
|---|---|---|
| "Healthy" drives alerted | 331 | 423 |
| ...that failed later (after the 14-day window) | 71 (53 of them 31-60 days later) | 8 |
| ...removed without a recorded failure | 23 | 45 |
| ...still active at the end of the data | 237 | 370 |

About a fifth of validation false alarms were real failures that arrived
later than 14 days. Test shows fewer only because the data ends 30 days after
the test period, so later failures cannot be seen. This is the strongest
evidence so far that the 14-day window, not the model, is cutting precision,
but even counting every later failure and removal as correct, most alerted
drives were still running when the data ended.

**Persistence rules** again did not help: every smoother lowered precision at
35% recall (raw 30.2%; best smoother 29.1%), and the best gain at the
high-precision point was median5 at 37.6% precision for 9.5% recall.

### 4.3 30-day horizon, survival model and anomaly detection (run 2026-10-06)

Two changes test whether the 14-day window is what costs precision:

- **30-day label:** `make train TRAIN_ARGS="--keep-work-dir --horizon-days 30"`.
  With `test_end` now enforced, the test set is 2026-05-11 to 2026-05-31 and
  every row in it has a full 30 days of follow-up.
- **Survival variants** `xgboost_aft` and `xgboost_aft_spw`
  (`src/models/survival.py`): XGBoost's accelerated failure time objective,
  trained on each train row's time to failure. A drive that fails after the
  label window is a failure at that time, not a negative; a drive that has
  not failed is "not failed so far". Outcomes are used only up to the last
  train date plus the horizon, the same information the binary label uses.
  The predicted time is mapped to a 0-1 risk score and evaluated on the same
  binary label and drives as every other variant.

```bash
make clean-kept
make train TRAIN_ARGS="--keep-work-dir --horizon-days 30"
make experiment-model EXPERIMENT_ARGS="--variants reg_spw xgboost xgboost_aft xgboost_aft_spw --skip-baseline --two-stage --anomaly-stage --deep-dive reg_spw" 2>&1 | tee experiment-30d.log
```

`--anomaly-stage` tests the "learn what healthy looks like" proposal: an
isolation forest fitted on healthy train rows, reported three ways against
the pooled model on the same test drives: the anomaly score alone, an
anomaly-filter-then-LightGBM cascade (keeping the most anomalous 5% and 1% of
rows, with the share of failing drives the filter keeps), and the pooled
model with the anomaly score as an extra feature.

`reg_spw` and `xgboost` give the 30-day classifier baseline on the same rows;
the two-stage table prints precision at 5/10/20/35% recall for `reg_spw`.

**Results.** Branch `adi_dev`, 30-day label, test set 2026-05-11 to 2026-05-31
(`test_end` enforced): 7,381,381 test rows, 621 failing and 353,328 healthy
test drives; 1,055 failing validation drives; 213 features; train capped at
4,998,190 of 32,139,507 rows. The run finished with the 20 GB cap in place.
Drive level, test, thresholds chosen on validation.

| Validation recall target | Pooled `reg_spw` | Two stage | Pooled + anomaly feature | Anomaly cascade (keep 5%) | Anomaly score alone |
|---|---|---|---|---|---|
| 5% | P 52.4%, R 5.3% (33 caught, 30 FA) | P 54.5%, R 5.8% (36, 30) | P 46.5%, R 3.2% (20, 23) | P 56.8%, R 3.4% (21, 16) | P 33.0%, R 4.7% (29, 59) |
| 10% | P 46.3%, R 9.2% (57, 66) | P 52.1%, R 9.8% (61, 56) | P 50.5%, R 7.9% (49, 48) | P 52.8%, R 6.1% (38, 34) | P 24.1%, R 8.4% (52, 164) |
| 20% | P 44.8%, R 12.6% (78, 96) | P 44.5%, R 15.8% (98, 122) | P 48.4%, R 14.7% (91, 97) | P 45.4%, R 11.9% (74, 89) | P 14.3%, R 16.1% (100, 599) |
| 35% | P 35.2%, R 27.7% (172, 317) | P 36.3%, R 26.9% (167, 293) | P 36.4%, R 27.7% (172, 301) | P 35.1%, R 22.9% (142, 262) | P 9.0%, R 28.5% (177, 1,786) |

| Variant | Trees | Drive AUPRC val | Drive AUPRC test | Test at val "precision >= 50%" |
|---|---|---|---|---|
| `reg_spw` (LightGBM) | 786 | 0.375 | 0.213 | P 33.3%, R 29.0% (180, 361) |
| `xgboost` | 586 | 0.369 | 0.208 | P 34.1%, R 28.3% (176, 340) |
| `xgboost_aft` (survival) | 600 | 0.367 | 0.216 | P 33.0%, R 30.8% (191, 388) |
| `xgboost_aft_spw` (survival, weighted) | 90 | 0.284 | 0.197 | P 38.7%, R 22.2% (138, 219) |

- **The target is still not met.** The pooled 30-day model gives 46.3%
  precision at 9.2% recall. The best single figure near 10% recall is the
  two-stage model at 52.1%.
- **The 30-day label helps.** On the same test window the 14-day model gives
  33.6% at 7.9% recall (Section 4.2 caveat, re-measured), against 46.3% at
  9.2% here.
- **The survival model is no better than the classifier** (test drive AUPRC
  0.216 against 0.213). Unweighted, it put 62% of its gain on drive age.
- **Anomaly detection does not beat the pooled model.** The anomaly score
  alone is much worse. The cascade is not better at matched recall, and its
  filter removes failing drives before the second model sees them: keeping
  the most anomalous 5% of rows keeps 443 of 621 failing test drives, and 1%
  keeps 295. As an extra feature the score takes 25% of the gain and changes
  the counts by a handful of drives.
- **Differences between the columns are small.** At the 10% row the columns
  differ by about 10 false alarms out of 50-65, at slightly different recall.
  None of these is a clear improvement over the pooled model.
- **Validation thresholds do not transfer to test.** Validation shows 72.5%
  precision at 13.7% recall where test shows 46.3% at 9.2%, and the "20%
  recall" threshold reaches 12.6% recall on test. Validation contains the
  held-out drives' rows from the training period (Section 8), which is the
  likely cause; not yet isolated.
- **False alarms** (35% recall threshold, test): 317 healthy drives alerted;
  284 still running at the end of the data, 31 removed without a recorded
  failure, 2 failed 31-60 days later. On validation 41 of 345 failed later.
- **Persistence rules** again lowered precision at every setting.

### 4.4 Changes after the 30-day run: the enforced split rules (2026-10-06)

Decisions taken after Section 4.3, all in `configs/model.yaml` and
`pipelines/train_model.py`. The results at the end of this section are the
first produced with them. They are for the single model; the current
figures, with the second stage, are in Section 4.5.

- **30 days is the primary horizon** (`primary_horizon_days: 30`). `make
  train`, `make score-fleet` and the agent's decision records now use it.
- **Split dates are enforced when each split is extracted**
  (`_split_period_predicate`):
  - *Train* keeps only rows dated at least 30 days before `train_end`
    (to 2026-03-16). A later row's label depends on what happens after
    `train_end`, inside the validation period. `purge_label_window: false`
    turns this off.
  - *Validation* keeps only dates after `train_end` (2026-04-16 to
    2026-05-10). It no longer includes the held-out drives' rows from the
    training period. `validation_after_train_only: false` turns this off.
  - *Test* stops at `test_end` (already in Section 4.3's run).
  The aim is that thresholds chosen on validation carry over to test. Expect
  validation figures to fall towards the test figures; test precision may
  move either way, since training loses its last 30 days.
- **Precision is also reported at stated failure rates.** Every drive-level
  result now carries `fleet_failure_rate`, `lift`, and
  `precision_at_failure_rate` for 15% and 50% failing drives
  (`src/models/evaluation.py::precision_at_failure_rate`). These restate the
  measured catch rate and false-alarm rate for a test set with more failures,
  which is how most published results are reported; they are not a separate
  measurement, and the configured target is still judged on the fleet figure.
  They appear in the training log (`precision_at_recall` lines), the
  evaluation report, the model card, the final report (`goal_status`) and
  the experiment tables (`P@15%`).

No rebuild of features or labels is needed:

```bash
make full-experiment FULL_EXPERIMENT_ARGS="--variants reg_spw --skip-baseline --two-stage --deep-dive reg_spw" 2>&1 | tee full-experiment.log
make score-fleet
make final-report
```

**Results with these changes** (`adi_dev` at `715f10d`; 30-day label; train
22,844,327 rows before the cap, 5,000,295 used; validation 8,734,540 rows and
934 failing drives; test 7,381,381 rows, 621 failing and 353,328 healthy
drives; 220 trees). Drive level, test, thresholds from validation.

| Validation recall target | Test, real fleet | Lift | Test at 15% failing | Test at 50% failing | Validation precision | Two stage, real fleet |
|---|---|---|---|---|---|---|
| 5% | P 48.9%, R 3.7% (23 caught, 24 FA) | 279 | 99.0% | 99.8% | 69.1% | P 60.9%, R 4.5% (28, 18) |
| 10% | P 41.4%, R 8.5% (53, 75) | 236 | 98.6% | 99.8% | 56.7% | P 50.8%, R 9.8% (61, 59) |
| 20% | P 37.1%, R 18.7% (116, 197) | 211 | 98.3% | 99.7% | 49.9% | P 39.6%, R 20.0% (124, 189) |
| 35% | P 28.5%, R 34.1% (212, 531) | 163 | 97.6% | 99.6% | 39.3% | P 28.2%, R 32.4% (201, 512) |

| Action tier | Validation target | Test precision | Test recall |
|---|---|---|---|
| warn | 15% | 9.9% | 62.5% |
| cordon | 25% | 17.4% | 51.2% |
| migrate | 40% | 29.5% | 32.4% |
| drain | 60% | 47.4% | 5.8% |

- **Recall now carries over from validation to test** (targets 10 / 20 / 35%
  gave 8.5 / 18.7 / 34.1% on test; before the split fix the 20% and 35%
  thresholds gave 12.6% and 27.7%).
- **Validation precision is still above test** (56.7% against 41.4% at the
  primary threshold). More drives fail in the validation period (0.265% of
  drives against 0.175%); the test alerts would show about 52% precision at
  the validation failure rate, so that accounts for roughly half of the gap.
  At a fixed 15% failure rate the two agree: 98.9% and 98.6%.
- **Test ranking is slightly lower than before the fix** (drive AUPRC 0.200
  against 0.213), the expected cost of training on one month less. The
  figures are the honest ones: no training label depends on the validation
  or test periods.
- **Two stage:** better than the single model at the 5% and 10% targets in
  both 30-day runs (here 50.8% against 41.4%, earlier 52.1% against 46.3%),
  with more drives caught and fewer false alarms each time. It showed no
  gain at 14 days and none at 35% recall, and the differences rest on about
  15 to 20 drives, so it is a candidate for the strictest tiers, not yet an
  established improvement.
- **False alarms** (35% threshold, test): 531 healthy drives alerted; 500
  still running at the end of the data, 29 removed, 2 failed later.
- **Persistence rules** did not help.
- Warning lead time at the primary threshold: median 12 days, mean 15.3.
- `make score-fleet` scored 363,548 drives and proposed an action for 3,973.
  `make final-report` passed its chaos, guardrail-latency and crash-recovery
  sections. No `memory_limit_exceeded`.

### 4.5 Two-stage model: confirmed across seeds and adopted (2026-10-06)

The second stage is now part of the pipeline as an option, and the experiment
runs the same code (`src/models/two_stage.py`; design in
`docs/developer_guide.md` section 5.13).

- `model.two_stage.enabled: true` (the default since it was adopted, below),
  or `make train TRAIN_ARGS=--two-stage` for one run. Thresholds, action tiers and reports are then built on the
  combined score, and the first model alone is reported beside it.
- `make score-fleet` uses the second stage automatically for a run trained
  with it.
- Tiers that need more than 50% recall (`candidate_recall`) behave exactly as
  with the first model alone; only the stricter tiers change.

Evidence so far (test, drive level):

| Run | Target | First model alone | Two stage |
|---|---|---|---|
| 14-day, corrected test window | 10% | P 33.6%, R 7.9% | P 33.0%, R 6.6% |
| 30-day (Section 4.3) | 5% | P 52.4%, R 5.3% | P 54.5%, R 5.8% |
| 30-day (Section 4.3) | 10% | P 46.3%, R 9.2% | P 52.1%, R 9.8% |
| 30-day, corrected splits (Section 4.4) | 5% | P 48.9%, R 3.7% | P 60.9%, R 4.5% |
| 30-day, corrected splits (Section 4.4) | 10% | P 41.4%, R 8.5% | P 50.8%, R 9.8% |

Each gain rests on about 15 to 20 drives, so it is not yet established. To
confirm it, repeat it with several seeds (fold assignment and model
sampling), then, if it holds, train the pipeline model with it:

```bash
make full-experiment FULL_EXPERIMENT_ARGS="--variants reg_spw --skip-baseline --two-stage --two-stage-seeds 5" 2>&1 | tee two-stage-seeds.log
# only if the summary shows a consistent gain:
make train TRAIN_ARGS=--two-stage
make score-fleet
make final-report
```

Read the `TWO STAGE ACROSS SEEDS` lines: the mean precision and recall of
each model, the range of the precision gain, and in how many seeds the
two-stage model was better on both. A gain that is positive in every seed at
the 5% and 10% targets is worth adopting for the strict tiers; a range that
straddles zero is chance.

The experiment's second stage now uses a fixed seed per run and gives
non-candidates their first-stage score instead of zero, so its numbers do
not match Sections 4.3 and 4.4 to the last drive.

**Five-seed result** (`adi_dev` at `4f884e0`; same data build and splits as
Section 4.4; test, drive level; each seed changes the fold assignment and
both models' sampling, not the test drives):

| Validation recall target | First model alone (mean) | Two stage (mean) | Precision gain, range over seeds | Mean caught / false alarms |
|---|---|---|---|---|
| 5% | P 48.0%, R 3.9% | P 57.4%, R 4.2% | -1.1 to +14.9 points | 24.4 / 27.4 -> 26.0 / 19.6 |
| 10% | P 42.4%, R 8.3% | P 47.7%, R 8.7% | +2.4 to +8.6 | 51.6 / 70.0 -> 54.0 / 59.4 |
| 20% | P 37.3%, R 19.2% | P 39.8%, R 19.2% | +0.5 to +4.2 | 119.2 / 200.8 -> 119.0 / 180.6 |
| 35% | P 28.3%, R 33.9% | P 28.9%, R 32.5% | -1.0 to +3.3 | 210.6 / 535.2 -> 201.8 / 495.8 |

- **The gain is real but modest.** At the 10% and 20% targets the two-stage
  model was more precise in all five seeds, catching as many or more drives
  with about 10 to 20 fewer false alarms. At 5% it was better in four of
  five (in the fifth it traded 1 point of precision for more drives caught).
  At 35% there is no gain.
- **Size:** about +9 points at the strictest setting, +5 at the primary
  threshold, +2.5 at 20% recall. It does not approach the 90% target.
- **What the seeds do and do not show.** They show the gain does not depend
  on training randomness. All five are judged on the same 621 failing test
  drives, so they do not show how it would vary on a different test period.
- The first model alone also varies by seed: 40.9% to 43.6% at the 10%
  target. Differences of that size between single runs elsewhere in this
  document should be read with that in mind.

**Adopted.** The pipeline model was then trained with the second stage
(`make train TRAIN_ARGS=--two-stage`, seed 0; 220 + 38 trees; 9,454 candidate
train rows, 5,262 positive; candidate threshold 0.830), and
`model.two_stage.enabled` is now `true`. **This run is the detailed
breakdown the reader-facing documents cite for counts, action tiers and
warning lead time**; the earlier frozen run (2026-10-09, no longer available) superseded its headline
precision and recall (test, drive level, thresholds from validation):

| Validation recall target | Two stage (the model of that run) | First model alone, same run | At 15% failing | At 50% failing | Lift |
|---|---|---|---|---|---|
| 5% | P 45.0%, R 2.9% (18 caught, 22 FA) | P 48.9%, R 3.7% (23, 24) | 98.8% | 99.8% | 256 |
| 10% (primary) | P 46.2%, R 9.7% (60, 70) | P 41.4%, R 8.5% (53, 75) | 98.9% | 99.8% | 263 |
| 20% | P 44.0%, R 20.8% (129, 164) | P 37.1%, R 18.7% (116, 197) | 98.7% | 99.8% | 251 |
| 35% | P 29.0%, R 33.3% (207, 506) | P 28.5%, R 34.1% (212, 531) | 97.6% | 99.6% | 165 |

| Action tier | Validation target | Test precision | Test recall | Single model (Section 4.4) |
|---|---|---|---|---|
| warn | 15% | 9.9% | 62.5% | identical |
| cordon | 25% | 17.4% | 51.2% | identical |
| migrate | 40% | 29.1% | 33.0% | 29.5% at 32.4% |
| drain | 60% | 46.0% | 10.3% | 47.4% at 5.8% |

- The gain is at the 10% and 20% targets, as in the seed test: more drives
  caught with fewer false alarms. At the 5% target this seed is slightly
  worse than the first model alone (18 against 23 caught), within the spread
  the seeds showed there.
- **The drain tier catches nearly twice as many failing drives at the same
  precision** (10.3% against 5.8% recall, about 46%).
- Warn and cordon are unchanged by construction: they need more recall than
  the candidate threshold allows the second stage to touch.
- Validation at the primary threshold: 60.4% precision at 10.3% recall. At
  15% failing, validation and test agree (99.0% and 98.9%).
- Warning lead time: median 14 days, mean 17.9 (65 drives warned).
- `make score-fleet` loaded the second stage (`two_stage_model_loaded`),
  scored 363,548 drives and proposed an action for 3,973. `make final-report`
  passed its chaos, guardrail-latency and crash-recovery sections.

### 4.6 Quarter-aligned splits (2026-10-18): the window moved, the model did not

> Caveat added 2026-11-10: this window had no gap between validation and test, so 55% of its
> validation failing drives failed inside the test window (Section 1.1.8). The effect on the figures
> below was not measured.

First run on the quarter-aligned window of Section 2.2 - Q4 2025 and Q1 2026
train and validate, Q2 2026 tests. 93,507,195 drive-days over 273 days, nine
Bronze partitions, 47 silver batches. Both memory fixes from Section 3 held;
nothing in the chain exceeded the 20 GB cap.

| | test days | base rate | recall | false-alarm rate | precision | PLR |
|---|---|---|---|---|---|---|
| Earlier frozen run (2026-10-09) | 21 | 0.175% | 8.70% | 1.61e-04 | 48.6% | 539 |
| This run, validation | 45 | 0.323% | 10.05% | 2.25e-04 | 59.2% | 447 |
| **This run, test** | **61** | **0.417%** | **12.04%** | **3.79e-04** | **57.1%** | **318** |

Test held 1,479 failing and 353,552 healthy drives; 178 caught, 134 alerted
in error. Drive AUPRC 0.339, AUROC 0.923.

**The 8.5-point precision gain is not a model improvement.** The evaluated
base rate rose 2.4x because the test window tripled, for the reason in
Section 1.7. Converting the frozen run's three published operating points to
ROC points and interpolating to this run's false-alarm rate:

| | false-alarm rate | recall |
|---|---|---|
| This run, test | 3.79e-04 | 12.0% |
| Frozen run, same false-alarm rate | 3.79e-04 | 15.3% (interpolated) |

**At matched false-alarm rate the frozen model catches 3.3 points more**, and
neither axis there depends on the base rate. Restating precision at a common
base rate agrees: at the frozen run's 0.175% this model gives 35.8% against
the frozen run's 48.6%.

Read as "the wider window did not improve the ranking and plausibly cost a
little", not as a confirmed regression. The interpolation spans a wide gap in
the curve, the two operating points sit at different recall (12.0% against
8.7%), and the runs saw different fleets over different calendar periods.

What the run did buy:

- **1,479 failing test drives against 621.** The drive-level bootstrap CI
  should narrow by roughly 1.5x, which was the point of the wider test
  period. The frozen run's [38.9%, 58.2%] was 19 points wide.
- **Validation AUROC 0.9232, test AUROC 0.9226** - the first AUROC this
  project has logged, and they are near-identical, so threshold selection on
  validation is not overfitting the split boundary.

**The hypothesis for why it is slightly worse: the training data is older, not
just more.** Training now ends 2026-01-15 against a test starting 2026-04-01;
the frozen run trained to 2026-03-16 for a test starting 2026-05-11. 107 days
of training instead of 75, but further from the period being predicted. If
recency beats volume here, that is worth knowing on its own, and it argues
against widening the window backwards again.

The test: pull `train_end` forward with everything else fixed and compare
`test_drive_recall_at_far_*` between the two runs. Both log it, so that is a
direct read rather than the interpolation used above. Not yet run.

Update (Section 4.7): measured point-in-time on one date, this model's ROC
sits 1.2 to 1.3 recall points below the frozen run's at matched false-alarm
rate, inside that snapshot's sampling error. That weakens the case that the
wider window cost anything real, though it does not settle it.

**Figures from `make plots` for this run** (`data/audit/plots/`; drive-day level unless a caption says drive level).

![Failed drives by drive family over the quarter-aligned window](figures/failures_by_family.png)

*Failed drives by drive family. Bar length is the count; the label is the share of that family's drives that failed.
Four hard-drive vendors account for almost every failure; the SSD families have none in this period.*

![The 20 features with the largest share of the first-stage model's gain](figures/variable_importance_quarter_aligned.png)

*The 20 features with the largest share of the first stage's total gain. The total of active defect counters carries
over a third of the gain on its own; pending-sector windows, age and the velocity of new defects follow. The ranking
is gain, not a causal claim, and it describes the first stage only.*

![ROC curves on the quarter-aligned test split](figures/roc_curves_quarter_aligned.png)

*ROC curves on the test split, per drive-day and per drive, for LightGBM and the logistic-regression sanity baseline.
The LightGBM drive-level curve (AUC 0.923) rises steeply at the very low false-alarm rates where the action tiers
operate. ROC compares runs because neither axis depends on how common failures are.*

| Failure rate by split and horizon | Validation against test metrics | Precision at the top K |
|---|---|---|
| ![Class imbalance by split and horizon](figures/class_imbalance.png) | ![Validation against test: AUPRC, precision, recall, FPR, FNR](figures/metric_comparison.png) | ![Precision at the top 1, 5 and 10 percent of drive-days on test](figures/precision_at_k_test.png) |

*Left, the failure rate (%) per split for the 7-, 14- and 30-day horizons that the config computed then (it now
computes 30, 44 and 60). Centre, the headline drive-day metrics at the chosen threshold on validation and on test.
Right, precision at the top 1%, 5% and 10% of drive-days on test, which is low because 1% of drive-days is far more
than the failing drive-days there are.*

### 4.7 The agent backtest is not point-in-time (2026-10-18): do not quote it

First run of the agent over the test window (`make agent-fleet`, Apr-May
2026, 30-day horizon, 2,173 candidates, none truncated): **61.8% precision at
48.3% recall** on 1,157 labelled actions. **Neither figure is the agent's
performance.** The per-tier breakdown (`scripts/score_agent_run.py`) shows
why:

| Tier | Drives | Labelled | Failed | Precision |
|---|---|---|---|---|
| warn | 982 | 978 | 203 | 20.8% |
| cordon (scored) | 799 | 775 | 434 | 56.0% |
| cordon (downgraded) | 321 | 311 | 281 | **90.4%** |
| migrate | 62 | 62 | 0 | **0.0%** |
| drain | 9 | 9 | 0 | **0.0%** |

The two most extreme tiers are the wrong way round: the highest-scoring
drives that passed the evidence gates were never right, and the ones the
gates distrusted nearly always were. A trustworthy gate would show the
reverse.

**Cause 1 - the maturity gate reads the outcome.** `feature_maturity` is
assigned from the dataset's last date (`src/preprocess/feature_maturity.py`):
a drive whose final row is earlier than 2026-06-30 is DECOMMISSIONED, checked
before every other state. `determine_action_tier` downgrades migrate/drain to
cordon unless the drive is MATURE. In a window ending 2026-05-31 that makes
"MATURE" mean "was still reporting a month after the snapshot", and a drive
that reports on the last day cannot have failed inside a 30-day horizon. So
migrate/drain are selected from drives that survived (0/71) and the
downgraded cordons are the drives that vanished (281/311). The model never
sees `feature_maturity`; only the gate does. Pinned in
`tests/unit/test_maturity_lookahead.py`.

**Cause 2 - "latest row" picks a dying drive's last day.** The snapshot takes
each drive's most recent in-window row. For a drive that left mid-window that
is the final row before it disappeared: maximum signal, zero lead time, and a
drive that a fleet scored at a fixed date would not contain. This is the
likelier source of the agent's recall (48.3%) beating the model's (12.0%) on
the same window and the same 1,479 failing drives, and of PLR 387 against
318. It is the same asymmetry `drive_level_table` documents, in the
opposite direction. `scripts/check_agent_lookahead.py` reports how many acted
drives left mid-window and the lead time of the ones it "caught".

What this does and does not invalidate:

- **Not invalidated:** the finding that the evidence filters remove nothing
  on this data - hysteresis sees identical evidence on a fixed snapshot,
  cooldown never fires because each drive leaves the pool once acted on, and
  the guardrails carrying information the model lacks are fed defaults. The
  gates downgrade migrate/drain to cordon, which still acts, so they never
  prevent an action. `decided_but_not_acted` measures the width of the warn
  band, not a filter's cost; an earlier claim here that 45% of drives were
  "filtered" was wrong.
- **Not invalidated:** `cordon (scored)` at 56.0% is free of Cause 1, because
  the gates only touch destructive tiers. It is still exposed to Cause 2.
- **Invalidated:** the 61.8% / 48.3% headline, the migrate/drain precision,
  and any recommendation drawn from the downgraded-cordon row. An earlier
  suggestion to return WARN instead of CORDON when the gates fail was based on
  reading that row as evidence the score is untrustworthy there; it is
  evidence of nothing, and acting on it would have been wrong.
- **Also not comparable to the June run:** the 31.25% at 9.9% recall is
  7-day, top 100, and shares Cause 2.

**What the diagnostic measured** (`scripts/check_agent_lookahead.py` on the
run above, 2,173 flagged drives):

| Maturity | Flagged | Failed | Precision |
|---|---|---|---|
| DECOMMISSIONED | 1,032 | 916 | 88.8% |
| MATURE | 1,132 | 2 | 0.2% |
| STALE | 9 | 0 | 0% |

Maturity separates the flagged list almost perfectly, and it is knowledge of
the future. 66.9% of acted drives (797 of 1,191) stopped reporting before the
data ended (89.6% failed, against 0.3% for the rest), and 708 of 1,191
(59.4%) were scored on a row that is not the window's last day - they left
the fleet mid-window, so their "latest row" is the final one before they
disappeared. Both causes are confirmed, not just argued.

Two readings to avoid. The 2 MATURE failures are consistent with drives that
failed on 2026-06-30 itself and so still reported that day. And "high-scoring
survivors are almost never right" is **not** a finding about the model: for a
drive that reports on the data's last day, failing inside the horizon is
structurally impossible, so 0.2% would appear whatever the scores were.

**A correction to the diagnostic itself.** Its first version reported a
median lead time of 13 days for caught drives, on n=108 of 715. That sample
was the easy 15%. The label definition uses `event_date > date`, strictly, so
a drive's final row - the failure day - has a NULL label (no event falls
strictly inside the horizon, and the drive is not observable to its end), and
the script filtered to labelled scored rows, silently dropping exactly the
drives caught on their last day. Lead time is now measured to the drive's
last row, over every caught drive; `tests/unit/test_check_agent_lookahead.py`
pins the label behaviour against the real labeller. The 13-day figure should
not be quoted.

**Lead time, measured over every caught drive.** 607 of the 715 "caught"
drives (84.9%) were scored on the day they died: median notice 0 days, mean
2.1. Only 108 (15.1%) had any notice at all, which is exactly the labelled
sample the first version of the diagnostic mistook for the whole. 93.3% had
14 days or less. The agent's 48.3% recall is, for the most part, drives
detected at the moment of failure. A drive caught the day it dies is not a
save.

**The clean number hiding in the run: the fleet as of 2026-05-31.** The 483
acted drives whose scored row IS the window's last day were alive at a fixed
date, so they are a legitimate snapshot - a real label at T and no
dying-drive selection. Tiers come from `p_fail` and the thresholds alone,
ignoring the maturity gate, and recall is against every drive alive at T.
352,024 drives alive and labelled, 301 failed in the next 30 days (base rate
0.086%):

| Flagged at | Drives | Failed | Precision (95% CI) | Recall (95% CI) | FAR | PLR |
|---|---|---|---|---|---|---|
| >= warn | 1,214 | 124 | 10.2% [9, 12] | 41.2% [36, 47] | 3.10e-03 | 133 |
| >= cordon | 447 | 80 | 17.9% [15, 22] | 26.6% [22, 32] | 1.04e-03 | 255 |
| >= migrate | 106 | 28 | 26.4% [19, 36] | 9.3% [7, 13] | 2.22e-04 | 419 |
| >= drain | 18 | 9 | 50.0% [29, 71] | 3.0% [2, 6] | 2.56e-05 | 1,169 |

(Section 4.8 later showed this single date had the lowest base rate of nine; pooled over nine dates the cordon figure is 23.4% at 29.3%.) This is the number the 61.8% headline was standing in for: **17.9%
precision at 26.6% recall at cordon and above**, 3.5x lower precision and
half the recall. A prediction made before running it, from the maturity
table, was about 80 caught and about 17%; the run gave 80 and 17.9%.

How it compares with the frozen run, on the base-rate-free axes (Section
1.7): at the same false-alarm rate the frozen run's published operating points
interpolate to 10.5% recall at 2.22e-04 and 27.9% at 1.04e-03, against 9.3%
and 26.6% here - gaps of 1.2 and 1.3 points, inside this snapshot's own
sampling error (+/-3.3 and +/-5.0 on 301 failures). Restated at the frozen
run's 0.175% base rate, the migrate point is 42.4% against its 48.6%. So the
model's discrimination holds up under a proper point-in-time design; what was
wrong was the evaluation, not the model.

Two caveats on that. It is one date, 301 failures, and successive days share
most of their drives, so extra dates add power slowly. And the frozen run's
points are read off a coarse three-point curve and interpolated.

This also withdraws a claim made while reading the contaminated run: that the
drive-level metric is pessimistic relative to how the model would be used,
because the agent's PLR of 387 beat the model's 318 on the same window. That
gap was the look-ahead. Measured cleanly there is no such gap.

**What the clean numbers say about the policy.** At cordon and above, 367 of
447 actions (82%) are on drives that do not fail within 30 days, to catch 80
of 301 failures. Whether that is acceptable is a cost question that precision
cannot answer. Acting is worth it when `precision x P(save) x C_failure >
C_action`. With the 17.9% above, a cordon pays for itself if it costs less
than about 18% of an unplanned failure, scaled by how often a cordon actually
prevents one; at warn and above the figure is 10%. When this was written there
was no cost model, so there was no principled place to put the thresholds -
only operating points to choose among. The inputs now have a place
(`configs/model.yaml threshold.cost_model`) but no values (Section 1.9).

**The clean measurement, built.** `make agent-pit`
(`pipelines/run_point_in_time.py`, `src/agent/point_in_time.py`) snapshots the
fleet at fixed dates: every drive with a gold-feature row ON that date,
scored once, judged on the label at that same row. Drives that had already
gone are not in it, and no maturity label is consulted. It replaces
`make agent-fleet --score` for any figure you intend to quote.

Taken at several dates it reports pooled precision and recall per tier with
**drive-cluster bootstrap intervals**, and it supports the one loop mechanism
that could add information rather than strictness: a second, independent
look. A drive is flagged only if it scores above threshold at both T-lag and
T. That is a policy over two different days' telemetry, which is not the
experiment that failed three times as a persistence *feature* inside one
row's window. The two-look score is `min(p_T-lag, p_T)`, so it is compared
with the one-look policy on the same drives at a matched false-alarm rate,
with a paired interval on the difference. Hysteresis on the old fixed
snapshot could not have done this: it looked twice at the same row.

Cautions that govern reading it. Snapshots a week apart share most of their
drives, and a failing drive is positive in about four weekly snapshots, so
observations are not independent - every interval resamples whole drives, and
pooled precision is "of flagged drive-snapshots, the share that fail within
the horizon", not a count of distinct drives. Precision still lives at the
base rate printed beside it. And these are test-window snapshots, so the run
is recorded in the test-access log.

Run a single date first to check memory before the full sweep (a date's fleet
is ~0.7 GB at 356k drives x 246 features):

```bash
/usr/bin/time -v make agent-pit ARGS="--start-date 2026-05-31 --end-date 2026-05-31 --bootstrap 200" \
    2>&1 | grep -iE "maximum resident|point_in_time_snapshot"
```

### 4.8 Point-in-time over nine dates, and the second look (2026-10-18)

`make agent-pit`, weekly snapshots 2026-04-05 to 2026-05-31, 30-day horizon,
model run `0c183df0`. 3,142,390 drive-snapshots, 3,832 of them failing, pooled
base rate 0.122%. Peak memory 5.9 GB, 62 seconds. The final date reproduces
the earlier single-date diagnostic exactly (352,024 alive, 301 failing), so
two separately written code paths agree on who was in the fleet.

**Per snapshot, flagged at cordon and above:**

| Date | Base rate | Precision | Recall | FAR | PLR | Lift |
|---|---|---|---|---|---|---|
| 04-05 | 0.150% | 26.8% | 26.3% | 1.08e-03 | 244 | 178 |
| 04-12 | 0.150% | 29.6% | 30.9% | 1.11e-03 | 279 | 197 |
| 04-19 | 0.160% | 31.3% | 30.6% | 1.07e-03 | 285 | 196 |
| 04-26 | 0.140% | 27.1% | 30.7% | 1.16e-03 | 266 | 194 |
| 05-03 | 0.114% | 20.9% | 27.1% | 1.17e-03 | 232 | 184 |
| 05-10 | 0.108% | 18.8% | 28.7% | 1.34e-03 | 214 | 174 |
| 05-17 | 0.101% | 19.7% | 32.5% | 1.34e-03 | 243 | 195 |
| 05-24 | 0.091% | 17.6% | 29.2% | 1.24e-03 | 235 | 194 |
| 05-31 | 0.086% | 17.9% | 26.6% | 1.04e-03 | 255 | 209 |

Pooled (summed from the rows above): 4,800 flagged, 1,121 caught, **23.4%
precision at 29.3% recall**, FAR 1.17e-03, PLR 250. At drain: 149 flagged, 60
caught, 40.3% precision [29, 52] at 1.6% recall. The warn, migrate and
interval rows for the other tiers are in `data/audit/agent_point_in_time.json`
and the run's log.

**Precision followed the base rate; the model did not move.** The 30-day
failure rate fell 1.76x across the nine dates, from 0.150% to 0.086%.
Precision fell 1.50x, from 26.8% to 17.9%. Recall stayed between 26.3% and
32.5% and PLR between 214 and 285, with no trend. This is Section 1.7's
warning on real data: the same model at the same thresholds gave anything from
17.6% to 31.3% precision depending on the date. It also means:

- **The single-date 17.9% in Section 4.7 was the lowest of the nine, not a
  typical value.** It is the final date, which has the lowest base rate. The
  pooled 23.4% is the better summary, and the honest statement is a range with
  its base rate.
- **There is no sign the model decays with distance from training.** Training
  ends 2026-01-15. Recall on 04-05, nearest the training period, is 26.3%; on
  05-31 it is 26.6%. That is further evidence against the staleness
  hypothesis in Section 4.6.
- **Failures per month fell about 40%** over the window (518 failing drives
  per snapshot to 301). Whether that is a cohort passing, seasonality or
  something in the data is unexplained.

**The second look hurts.** Flagging a drive only when it scores above threshold
at both T-7 and T, against flagging on T alone, on the same 2,783,355
drive-pairs, at matched false-alarm rate:

| FAR budget | One look | Two looks | Difference (95% CI) |
|---|---|---|---|
| 1e-04 | 5.0% | 4.5% | -0.5% [-1.2, +0.3] |
| 2e-04 | 9.4% | 8.6% | -0.7% [-1.7, +0.2] |
| 5e-04 | 18.5% | 16.4% | **-2.0%** [-3.1, -0.9] |
| 1e-03 | 25.8% | 23.5% | **-2.3%** [-3.6, -1.2] |
| 3e-03 | 41.9% | 38.7% | **-3.3%** [-4.4, -2.3] |

Every difference is negative, and the intervals exclude zero at three of five
budgets. A week-old reading is a weaker signal than today's for a drive that
is deteriorating, and `min` lets it veto the current one, so requiring
persistence discards true positives faster than it removes false alarms. This
is the fourth refutation of persistence - three as a feature, now one as a
decision - and the first measured at the decision level on a point-in-time
fleet. It supports changing `loop.hysteresis_cycles_required` from 2 to 1 in
`configs/agent.yaml`; not changed here because it is a policy setting.

What is and is not established. Lag 7 only: a shorter lag makes the two looks
nearly identical, so it can cost less but has less to add, and a longer lag
should cost more. Two looks combined by `min` only; `max`, a mean or a trend
were not tried, though slope and delta features already give the model the
trend. And the loop's hysteresis operates per cycle, not per week, so the
measured cost does not transfer exactly to a daily loop.

What remains. Nothing in the loop's own mechanisms (hysteresis, cooldown,
confidence and maturity gates, guardrails on defaulted topology) improves
precision on this telemetry. What can change the operating point is a cost
model that chooses it, and what can raise the ceiling is evidence the model
has not seen.

### 4.9 Can the agent remove false positives? How to find out

A policy cannot change the ranking, so the only false positives it can remove
are ones that share something the score does not account for. Whether any
such group exists is unmeasured. `make agent-pit` now saves every scored
drive-snapshot with context columns (drive model, power-on hours, the six
priority attributes) to
`data/audit/agent_point_in_time_observations.parquet`, and
`scripts/analyze_false_positives.py` profiles them without re-scoring:

1. **Late hits** - flagged, healthy for 30 days, failing in days 31-60.
   Counted only on snapshots whose days 31-60 lie inside the data. A
   measurement of what the 30-day label calls a false alarm, not a fix, and
   reported beside the 30-day figure, never instead of it.
2. **Composition** by drive model and age, largest false-alarm count first,
   with small groups folded together so a family with eight flags cannot
   pose as a target.
3. **Flag streaks** - precision of first-time flags against drives flagged in
   several consecutive snapshots that never fail.
4. **Attribute profile** - which priority attributes are non-zero among false
   positives against true ones.
5. **Other ways to combine two looks** - `max`, `mean` and `rising`
   (`p_T + (p_T - p_T-lag)`) beside the `min` that already failed.

**What it found** (nine weekly snapshots, flagged at cordon and above: 4,800
flagged, 1,121 caught, 3,679 false alarms):

- **Late hits: 12.8% of false alarms are early, not wrong.** On the four
  snapshots whose days 31-60 lie inside the data, 195 of 1,528 false alarms
  failed in days 31-60. Precision there is 28.7% by the 30-day label and
  37.8% crediting them. That matches the 61 of 510 (12%) seen on validation
  in Section 7, so it is stable. It is a fact about the label, not a fix.
- **No attribute separates false positives from true ones.** Each priority
  attribute is non-zero in nearly the same share of both: reallocated sectors
  83% / 80%, pending sectors 88% / 81%, reallocation events 82% / 81%. On
  SMART telemetry, a false positive looks like a failing drive. This is the
  informational ceiling seen directly.
- **No chronic-flag group.** Precision by consecutive weekly flags is 18.6%,
  20.6%, 22.2%, 21.9% for streaks of 0, 1, 2, 3+. Drives flagged for weeks
  without failing are not a distinct, suppressible population.
- **No combination of two looks helps.** Against one look at matched
  false-alarm rate: `max` within +/-1 point and never clear of zero, `mean`
  -0.5 to -1.6 points, `min` -0.5 to -3.3, and `rising` -3.6 to -16.8. The
  week-on-week change in score is mostly noise, so weighting it hurts.
- **The model's ranking quality varies 73-fold across drive families.**
  Measured on PLR (recall / false-alarm rate), which unlike precision and
  lift does not move with a family's failure rate: from 22 (ST24000NM002H)
  to 1,583 (WDC WUH722222ALE6L4), against 250 pooled. Six families sit below
  100 - ST24000NM002H 22, TOSHIBA MG08ACA16TEY 60, ST14000NM0138 68, WDC
  WUH721816ALE6L4 72, HGST HUH721212ALN604 78, HGST HUH721212ALE604 80. They
  hold 33% of the false alarms and 35% of the failing drive-snapshots, and
  recall inside them is 21.2% against 33.5% everywhere else. Pooled figures
  hide this. Counts are drive-snapshots without intervals, and the smallest
  families rest on a handful of failures (ST24000NM002H: 5 caught), so rank
  the families, do not quote them to a decimal.

  This corrects an earlier reading in this section. Precision alone picked
  the "worst" four families, and one of them, ST14000NM001G at 13.4%
  precision, is not weak at all: PLR 207, near the pooled 250 - it simply
  fails rarely (0.075%). Precision mistook a low base rate for a weak model,
  which is the Section 1.7 trap again. Suppressing the low-precision families
  still behaves like a threshold move (23.4% to 26.6% precision for 29.3% to
  25.3% recall, against about 26.0% from a global threshold), but the reason
  is not that the differences are illusory.

  What it implies. A score that means different things in different families
  makes one global threshold sub-optimal: the same `p_fail` carries a
  different chance of failure depending on the drive model. Per-family
  *calibration*, pooled toward the fleet so small families do not overfit,
  is the principled way to use that - it reorders flags across families
  rather than just raising the bar. Per-family *thresholds* were tried before
  and lost on test (Section 1.5), tuned on 50-100 failing drives with lift
  targets; calibration with shrinkage is a different test, and it has to be
  fitted on the validation window and judged point-in-time on test, never fit
  on the numbers above. On the model side, the six weak families are where
  better features would pay: they are mixed-vendor, so the Seagate-only
  attribute gap of ADR 0002 does not explain them by itself.

**Seeing the late hits.** `make plot-late-hits` (`scripts/plot_late_hits.py`)
draws them from the same saved snapshots: what became of every flagged
drive-snapshot, days from the alert to the failure (one bar per day, so the
30-day boundary falls between day 30 and day 31), and one row per early alert
with the alert at day 0 and the failure at day N. It reads the event date from
the label table, so on the four snapshots whose days 31-60 are observed (cordon
and above; 2,144 flagged, 1,528 false alarms by the 30-day label) it counts 227
drives that failed in days 31-60, not the 195 above. The 195 comes from
requiring the drive to still report telemetry on exactly day 30; 32 drives
failed in days 31-59 after they stopped reporting, and every one of the 195 is
among the 227. A further 66 failed after day 60 (a lower bound, seen only to the
end of the data), so 293 of the 1,528 (19.2%) went on to fail. Precision by the
30-day label is 28.7%; crediting days 31-60 it is 39.3% (37.8% by the 195
count). The 30-day figure stays the headline: the goal is pinned to it.

**Conclusion.** The loop's filters cannot reduce the model's false
positives: on SMART telemetry a false positive looks like a failing drive, and
no streak, attribute or two-look combination separates them. One structure
does exist - ranking quality differs sharply by drive family - and the only
policy-layer use of it is per-family calibration, which was untested here and had to
be validated out of sample before anyone believes it. Beyond that the levers
are outside the loop: count late hits honestly when judging cheap actions,
choose the operating point with a cost model, and add evidence the model has
not seen.

What would justify a policy change: a group carrying a large share of the
false alarms at clearly lower precision, with enough drives that the
difference survives an interval - and then the change is a targeted rule
for that group, measured point-in-time before it ships. What would not: a
small group, a one-snapshot effect, or a precision gain bought with an equal
loss of recall, which is a threshold move with extra steps.

**Figures** (`data/audit/plots/late_hits_*.png`; `scripts/plot_late_hits.py`).

![What became of every alert at cordon and above](figures/late_hits_outcomes.png)

*What became of every alert at cordon and above, each followed to the end of the data. Blue is counted correct by the
30-day label; orange (solid and hatched) is counted false, but the drive failed later.*

![Days from the alert to the failure](figures/late_hits_lead_time.png)

*Days from the alert to the failure, one bar per day, for every alert on a drive that went on to fail. The vertical
line is the 30-day label boundary.*

![Thirty alerts that were early, sampled across lead times](figures/late_hits_timelines.png)

*Thirty of the 137 drives whose alert was early, sampled evenly across lead times: the alert at day 0, the failure at
day N, the 30-day label window shaded. Labels are the drive model and a serial-number prefix.*

| Precision by tier, two horizons | False alarms against the background |
|---|---|
| ![Precision of each tier by the 30-day label and counting failures within 60 days](figures/late_hits_by_tier.png) | ![Share of each tier's false alarms that failed in days 31 to 60, against the background](figures/late_hits_vs_background.png) |

*Left, precision of each tier's alerts by the 30-day label (blue) and counting failures within 60 days (orange).
Right, the share of each tier's 30-day false alarms that failed in days 31 to 60, against the same share across every
drive the label calls healthy (0.10%, the grey line).*

![Median defect counters at the alert, by what became of the drive](figures/late_hits_profile.png)

*The median value of three defect counters at the moment of the alert, cordon and above, by what became of the drive.*

### 4.10 Per-family recalibration (built and run 2026-10-18: no gain)

Section 4.9 found ranking quality varies 73-fold by drive family, so the same
score carries a different chance of failure by family and one global
threshold cannot be optimal. `make family-calibration` tests the one
policy-layer use of that.

**The method.** A fleet-wide logistic recalibration of the score's log-odds,
plus one intercept per drive family, pulled toward zero by a Gaussian prior
of width `tau` (`src/agent/family_calibration.py`). The intercept says "in
this family a given score means k times the odds of failure"; a family with
few failures stays near the fleet unless the evidence is strong. Within a
family the map is monotone, so only the order *across* families changes.
Deliberately not a per-family slope or a per-family threshold: those fit
noise at a few dozen failures, which is how per-family thresholds lost on
test (Section 1.5).

**Out of sample, by construction.** It fits on point-in-time snapshots from
the validation window (2026-02-15 to 2026-03-31) and is judged on the test
snapshots from `make agent-pit`. `tau` is chosen by a time split inside the
fitting window - earlier dates predicting later ones, with `tau = 0` (fleet
only) always a candidate - so nothing is selected by looking at test data.
The script refuses to run if any fitting snapshot is on or after the first
evaluation snapshot, since the two files come out of the same pipeline.

**The comparison** is the raw score against the recalibrated one, on the same
test drive-snapshots, as recall at matched false-alarm rate with a paired
drive-cluster bootstrap interval. The raw score is the right baseline because
a fleet-only recalibration ranks identically. A gain whose interval clears
zero means per-family calibration is worth adopting - it would sit between
the model and the action tiers. One that straddles zero closes the last
policy-layer idea for false positives on this telemetry.

Checked on synthetic families with known offsets: it recovers them, shrinks a
60-drive family hard under a tight prior, leaves within-family ranking
unchanged, finds a gain clear of zero when a family effect exists and none
when it does not. Dropping the offsets, or the window guard, each fail a
test.

```bash
make family-calibration
```

**Result** (`data/audit/family_calibration.json`, written 2026-10-18). Fitted on
the validation snapshots 2026-02-17 to 2026-03-31, judged on the test snapshots
2026-04-05 to 2026-05-31; `tau` chosen at 0.25 by the time split inside the
fitting window (log loss 0.006016, against 0.006054 at `tau = 0`); three
families in the test window were never seen in the fit. Recall at matched
false-alarm rate, raw score against recalibrated:

| False-alarm rate | Raw | Recalibrated | Difference (95% CI, drive-cluster bootstrap) |
|---|---|---|---|
| 1e-4 | 5.11% | 4.88% | -0.23 pts [-1.26, +0.82] |
| 2e-4 | 9.19% | 9.32% | +0.13 pts [-1.40, +1.28] |
| 5e-4 | 19.65% | 18.24% | **-1.41 pts** [-2.58, -0.03] |
| 1e-3 | 28.11% | 27.92% | -0.18 pts [-0.82, +0.73] |
| 2e-3 | 37.24% | 37.87% | +0.63 pts [-0.27, +1.50] |
| 3e-3 | 43.76% | 43.87% | +0.10 pts [-0.78, +0.90] |

- **No gain.** Five of six intervals straddle zero with differences of at most
  0.6 points either way; at 5e-4 the interval excludes zero on the wrong side.
  Precision moves the same way (for example 32.4% to 30.8% at 5e-4).
- **This closes the last policy-layer idea for false positives on this
  telemetry**, as Section 4.9 said it would if the interval straddled zero. A
  family-level offset on the score does not recover the 73-fold difference in
  ranking quality between families; that difference is in how well the
  features rank drives within a family, which an intercept cannot change.
- The remaining levers are the ones Section 4.9 named: count late hits honestly
  when judging cheap actions, choose the operating point with a cost model, and
  add evidence the model has not seen (for which the LSTM blend of Sections 5.9
  to 5.12 is the only candidate measured so far, and it is a ranking change, not
  a way to classify a false positive).

### 4.11 A recall-first policy, replayed day by day (2026-11-05)

The goal: catch more than 60% of failing drives, with the agent's tiers making the
low precision affordable. `make recall-policy` (`scripts/run_recall_policy.py`,
`src/agent/recall_replay.py`) replays a policy in date order over the frozen
merged run's score table (runbook 1.1.2), using the recall-first blend weights
LightGBM 0.2, LSTM 0, AFT 0.5, TCN 0.3, taken from the validation-only search
`make tune-blend-weights` (`docs/pipeline_usage.md`); they are not adopted into
`train-merged`, which still blends with equal weights.

**Policy.** WARN (non-disruptive) the first day the score reaches a threshold set on
validation so that 60% of failing drives were warned at least 1 day before failing
(0.99579 in rank-score units). Escalate to cordon, migrate or drain when the score has
cleared that tier's threshold (the existing lift-target tiers, tuned on validation) on
`k` consecutive scored days; `k` = 1 and 2 are both shown. **A catch needs a warning in
the 30 days before the failure but not on the failure day**; a same-day flag is not a
save (Section 4.7). Precision is over drives and uses the same rule as recall; tiers
therefore nest.

**Result** (one replay of the test window 2026-04-01 to 05-31, 1,479 failing drives
judged; thresholds from validation):

| Split | k | Recall (lead >= 1 d) | Recall (lead >= 7 d) | Warn precision | Cordon precision | Migrate precision | Drain precision | Median lead |
|---|---|---|---|---|---|---|---|---|
| validation | 1 | 60.1% | 54.0% | 24.0% | 30.0% | 47.4% | 73.3% | 25 d |
| validation | 2 | 60.1% | 54.0% | 24.0% | 30.2% | 49.2% | 75.0% | 25 d |
| test | 1 | **62.5%** | 51.9% | 27.0% | 33.5% | 54.8% | 75.8% | 21 d |
| test | 2 | **62.5%** | 51.9% | 27.0% | 34.2% | 55.3% | 70.7% | 21 d |

Test volume, k = 1: 3,431 drives warned (about 1% of the fleet; 925 caught), 2,499 reached
cordon (837 caught, so 1,662 false cordons), 947 reached migrate (519 caught) and 62
reached drain (47 caught). By recall: cordon and above catches 56.6% of failing drives,
migrate and above 35.1%, drain 3.2%. About 37 new warnings a day and a watchlist of about
390 drives (peak 501), after 1,188 drives that were already above the threshold when the
window opened.

**What it shows.**

- **60% recall is reachable, at a price.** Warned drives are right 24% to 27% of the time.
  The warn tier absorbs that cheaply (a watchlist, no fleet change); it is the destructive
  tiers that need precision.
- **The tiers do not absorb the warn volume.** 73% of warned drives (2,499 of 3,431) also
  reach cordon, because the cordon threshold (0.9973) sits just above the warn threshold
  (0.9958) in rank-score space. Cordon is 34% precise, so two of three cordons are on drives
  that do not fail in time. Covering the low precision needs the destructive tiers set
  higher than the existing lift targets, which is a cost-model decision (Section 4.7), not
  something this replay settles.
- **A second look does not help here either.** k = 2 gives about the same precision (34.2%
  against 33.5% at cordon) for a 9-point lower share of caught drives that were escalated (81% against 90%),
  as in Section 4.8.
- **This does not improve the model.** It picks a looser operating point and counts the
  alerts. The chosen weights are not worse than equal weights at very low false-alarm
  rates on validation (recall at 1e-4, 2e-4, 5e-4: 7.2%, 11.3%, 20.6% against 6.6%, 10.8%,
  19.4%), but their gain is about one recall point and was picked from 287 vectors.

**Limits.** One test window and one blend; the replay spent two recorded test looks
(the first used a stricter tier-precision rule that made tiers look worse than warn, and
counted drives already warned at the window's start as new; both were fixed and the replay
re-run, so only the second is reported). The live loop's confidence, maturity and
staleness gates and topology guardrails are not modelled; daily consecutive-day hysteresis
approximates the loop's per-cycle hysteresis. Late hits (warned, failing 31 to 60 days
after the last warning) are 222 of 2,808 on validation but 12 of 1,041 on test, where only
warnings before 2026-05-01 have 60 days of follow-up, so the test figure is not comparable.

### 4.12 A wide Stage 1 net for the cascade (run 2026-11-06)

The second stage only reaches recall levels up to its net (`candidate_recall`,
0.5), so the 60% warn region has always been Stage 1 alone. This run compares
nets of 0.5, 0.7, 0.8 and 0.9 against Stage 1 alone at 5-80% recall, paired
across 3 seeds with a drive bootstrap. On validation, a 95% net would pass 56% of
healthy drives and enrich the candidate pool only 2.5x, so it was not run. The
method, the decision rule fixed before the results, reproducibility and threats
to validity are in `docs/cascade_wide_net.md`; results are in its Section 9.

**Result** (test, per drive, 3 seeds, MLflow `c05a109a`):

| Recall level | Stage 1 alone | Net 50% (current) | Net 70% | Net 80% |
|---|---|---|---|---|
| 10% | 59.4% | 61.7% (+2.3) | 64.5% (+5.1, 3/3 seeds) | 64.3% (+4.8) |
| 35% | 46.2% | 47.9% (+1.7) | 50.9% (+4.7, 3/3) | 49.7% (+3.5, 3/3) |
| 60% | 22.8%, R 64.5% | (not reached) | 23.8%, R 64.2% | 24.8%, R 64.3% (+1.9, 3/3) |

- A wider net helps both at 60% recall and at the strict levels.
- Past about 70% recall it hurts, because the pool is mostly healthy drives.
- At 60% recall every net catches slightly fewer failing drives (2-16 out of
  1,479; not significant). The decision rule fixed in advance required recall
  not to drop, so **`candidate_recall` stays 0.5**.
- The 80% net was adopted on 2026-11-06 (post hoc) and run on Q3 2026 with
  survival Stage 2 variants: Section 1.1.4. On Q3 its strict-end gain is
  weaker (1 of 3 seeds) and it is not confirmed.
- Goal still unmet.

### 4.13 A Knowledge component and a screen of knowledge rules (run 2026-11-07; no rule passed)

Recorded in Section 1.1.7 and `docs/agent_knowledge_base.md` (sections 11-13). In short: a
time-indexed knowledge store for the MAPE-K loop, built from the frozen 60-day stacked Stage 2's
validation scores, passes every self-check; wired into the loop it changes no decision. Three
knowledge rules were screened on validation under a pre-registered rule; none passed (R1 no
precision gain; R2 and R2b failed at selection, and R2 descriptively costs 4-10 points of recall
because chronic cordon drives mostly fail; R3 not screenable at 60 days). No Q3 look was taken.
This extends ADR 0003's list with a drive's own long-run history, which carries information the
30-day features do not but points toward failure, not away from it (ADR 0004).

## 5. What we learned

### 5.1 Evaluation is per drive, not per drive-day

A failing drive contributes about 14 near-identical positive rows (one per day
in its 14-day window), so row-level precision counts it many times.
`src/models/evaluation.py::drive_level_metrics` evaluates per drive:

- A **failing** drive is *caught* if any day inside its warning window scores
  at or above the threshold.
- A **healthy** drive is a *false alarm* if any of its rows does.

Row-level metrics are still reported next to these.

### 5.2 The early-stopping bug and the collapse

- **The first real run was broken:** one tree, leaf values about 1e7, and a
  SHAP additivity failure. The full negative/positive class ratio
  (`is_unbalance`) was part of the cause.
- **Fixed by regularization and early stopping on average precision.** With
  those in place, `is_unbalance` trains normally (549 trees, test drive AUPRC
  0.154), so the class-weight choice is second order.
- **A bug in our own fix:** early stopping was watching the unweighted
  `binary_logloss` as well. Class weighting makes logloss worse by design, so
  training stopped after about 13 trees (validation AUPRC 0.0005). The
  experiment script did not show this because it used sample weights. Fixed
  in commit `9cae7ca`: only average precision is monitored, and the weight is
  applied as per-row sample weights.

Lesson: an experiment must use exactly the code path the pipeline uses.

### 5.3 Which settings matter

| Factor | Effect on test drive AUPRC |
|---|---|
| Regularization + early stopping | Large (the difference between a collapsed model and a working one) |
| Positive weight power (0.25 / 0.5 / 0.75 / full ratio) | Within noise (0.148–0.161) |
| Tree size (15 / 31 / 63 leaves) | Within noise |
| Stronger regularization | Within noise (0.165) |
| Drop identity features (drive age, capacity) | Lowers AUPRC; not harmful, not helpful |
| Per-drive sample weights | No gain (0.145) |
| XGBoost, same weights/regularization/early stopping | Lower (0.096–0.109) |

The plateau is about 0.12–0.17 test drive AUPRC across all variants.

### 5.4 False alarms

On validation at the 35%-recall operating point, 296 healthy drives alerted.
Breakdown (lift = share among alerts ÷ share among all healthy drives):

- **Still active:** 239 drives, lift 0.8× (ordinary drives).
- **Removed without a recorded failure:** 36 drives, lift 21×.
- **Failed later:** 21 drives, lift 200×. Their failures came 15–60 days after
  the first alert, so these are arguably early warnings the 14-day label
  missed.

About 19% of "false alarms" are plausibly early warnings; the rest are genuine
false alarms.

### 5.5 Persistence rules did not help

Requiring the score to stay high over 3–7 days (rolling mean, min or median)
lowered precision at every recall level. The false alarms are drives whose
SMART signals stay elevated, not one-day spikes.

### 5.6 Model family does not change the ceiling

XGBoost (depth 6 and 8) did no better than LightGBM. The precision ceiling is
in the data, not the model type.

### 5.7 A horizon needs a test window that ends before the data does

A 30-day run showed validation drive AUPRC 0.37 (53% precision at 35% recall),
but its test split had only 2,862 rows, all positive. The data ends
2026-03-31, and the test window was sized for 14 days, so every healthy row
after 2026-03-01 lost its label. Treat 30 days as promising but unproven until
the splits end at least 30 days before the data does.

### 5.8 Discrimination does not depend on the horizon (run 2026-10-22)

`make train TRAIN_ARGS="--horizon-days H"` for H = 7, 14 and 30 on the
current gold tables and the current splits (`configs/model.yaml`, `splits`), default
settings, two-stage on, one seed. Drive-level, thresholds chosen on
validation:

| Horizon | Validation AUROC | Test AUROC | Test recall at 1e-4 false-alarm rate | Test recall at 2e-3 |
|---|---|---|---|---|
| 7 days | 0.9154 | 0.9246 | 2.3% | 12.5% |
| 14 days | 0.9168 | 0.9236 | 4.0% | 13.7% |
| 30 days | 0.9232 | 0.9226 | 3.7% | 15.7% |

- **Test AUROC is flat** (spread 0.002, within noise for one seed and no
  interval). The precision gain from 14 to 30 days (Sections 4.2, 4.3) is
  therefore the higher base rate, not better separation.
- **A shorter horizon does not give a high-precision alert.** At the
  threshold chosen for 10% validation recall, test precision is 46.2% at 7
  days (recall 8.4%), 53.4% at 14 days (11.5%) and 57.1% at 30 days (12.0%). Nothing here supports a 24-72 hour model reaching 90%.
- Test rows differ by horizon (1171, 1308 and 1479 failing test drives), so
  the columns are comparable in ROC space, not in precision.
- Each run adds an entry to `data/audit/test_access_log.jsonl`. The shipped
  `model_evaluation_report.json`, `action_tiers.json` and the 30-day model
  card were restored after the runs; the 7- and 14-day cards were not kept.

### 5.9 A sequence model reading the raw history does no better (run 2026-10-22)

`make train-sequence` (`pipelines/train_sequence_model.py`): a 2-layer LSTM over
each drive's raw 30 days of nine SMART attributes (log1p, with a per-attribute
"reported" flag), drive age, vendor and capacity. It is trained and scored on the
same labelled drive-days, split date rules and drive-level metrics as `make
train`, 30-day horizon, so the columns below are the same drives. One seed,
untuned; trained on a 3,000,000-row sample (LightGBM: 5,000,000).

| Test, 1,479 failing / 353,552 healthy drives | LSTM | LightGBM |
|---|---|---|
| Drive AUROC | 0.9146 | 0.9226 |
| Drive AUPRC | 0.248 | 0.339 |
| Recall at 1e-4 false-alarm rate | 3.5% | 3.7% |
| Recall at 2e-4 | 6.4% | 7.0% |
| Recall at 5e-4 | 12.8% | 15.7% |
| Recall at 1e-3 | 20.1% | 26.8% |
| Precision at 10% recall | 55.2% (95% CI 49.2-61.0%) | 57.1% (51.6-62.6%) |
| Precision at 35% recall | 29.1% | 48.8% |

- **No gain, and a loss at looser budgets.** At the strictest false-alarm rates
  the two are within noise; the gap grows as more false alarms are allowed. The
  LSTM's validation average precision peaked after epoch 1 and then fell while
  training loss kept falling, so it began memorizing training drives.
- **Not a pure architecture test.** LightGBM also has model-family z-scores,
  feature confidence and a two-stage re-ranker, and more training rows. A tuned
  LSTM would probably close part of the gap; nothing here suggests it would
  open one.
- **Not tested: whether it catches different drives.** The LightGBM runs do not
  save per-drive scores, so a blend or overlap check on the same drives was not
  possible.
- Together with Sections 4.3, 5.6 and 5.8 this is a fourth independent route
  (survival model, anomaly score, a different horizon, a different input
  representation) to the same ceiling, which points at the telemetry, not the
  model. The run adds one entry to `data/audit/test_access_log.jsonl`.

**Figure** (`data/audit/plots/sequence_training_curves.png`; `scripts/plot_sequence_comparison.py`).

![LSTM training curves](figures/sequence_training_curves.png)

*Validation average precision per epoch for all seven training runs, with the epoch whose weights were kept.*

### 5.10 The LSTM catches some different drives; a blend gains a little (run 2026-10-23)

Same rows as Section 5.9 (the 30-day horizon, 1,479 failing and 353,552 healthy
test drives). `make train TRAIN_ARGS=--save-scores` saved LightGBM's final
scores (two-stage included; it reproduced Section 5.9's figures exactly) and
`scripts/compare_sequence_vs_tree.py` matched them to the LSTM's on (drive,
date). Drive-level scores correlate at Spearman 0.65.

Failing test drives caught at a matched false-alarm rate (each model alone):

| False-alarm rate | LightGBM | LSTM | Both | Only LightGBM | Only LSTM |
|---|---|---|---|---|---|
| 1e-4 | 54 | 51 | 14 | 40 | 37 |
| 5e-4 | 232 | 189 | 121 | 111 | 68 |
| 1e-3 | 397 | 297 | 216 | 181 | 81 |

The two overlap less than their AUROCs suggest: at the strictest budget only 14
of 54 are shared. The union is not free, since each model spends its own
false-alarm budget, so it is not the gain a combined system would see.

A rank-average blend, with the LSTM's weight chosen on validation only (0.1,
by recall at a 5e-4 false-alarm rate) and applied to test:

| Test recall at false-alarm rate | LightGBM | Blend | Blend minus LightGBM, 95% bootstrap CI |
|---|---|---|---|
| 1e-4 | 3.65% | 5.00% | +1.35 pts [-0.20, +2.39] |
| 5e-4 | 15.7% | 17.4% | +1.7 pts [+0.03, +3.27] |
| 1e-3 | 26.8% | 29.4% | +2.6 pts [+0.58, +4.10] |

- **A small gain, not a break in the ceiling.** AUROC is unchanged (0.9226). The
  gain is 1.4 to 2.6 points of recall, about 10% relative at the loosest budget;
  at the strictest budget the interval includes zero. Recall at 1e-4 is still 5%.
- **Treat it as promising, not settled.** One seed, an untuned LSTM, three
  budgets compared, and the bootstrap resamples drives with the weight fixed.
  The first two intervals only just exclude zero.
- **It does not move the precision goal.** The blend is a ranking improvement
  at the margin; nothing here approaches the 95% target.
- This run added two entries to `data/audit/test_access_log.jsonl` (the
  LightGBM re-run and the comparison).

**Figures** (`data/audit/plots/`; `scripts/plot_sequence_comparison.py`).

| Which failing drives each model catches | Recall at fixed false-alarm rates |
|---|---|
| ![Failing test drives caught by LightGBM alone, the LSTM alone and both](figures/sequence_catch_overlap.png) | ![Test recall at three false-alarm rates for LightGBM, the LSTM ensemble and the blend](figures/sequence_recall_at_budgets.png) |

*Left, the failing test drives each model catches alone at the same false-alarm rate, split into those both catch,
only LightGBM catches and only the LSTM catches. Right, test recall at three false-alarm rates for LightGBM, the
LSTM ensemble alone and the blend.*

### 5.11 The blend gain holds across four LSTM seeds, but stays small (run 2026-10-23)

Four LSTM runs (the original plus seeds 1-3, same settings), each scored on the
same 1,479 failing / 353,552 healthy test drives, then blended with LightGBM by
rank-average. A short tuning pass first (`--train-only`, validation only: lower
learning rate, more dropout, a smaller network) found no setting better than
the current one by more than noise (best validation average precision 0.5276 for
the current setting, 0.5295, 0.5286 and 0.5176 for the three variants), so the
current setting was kept. Every run peaks after one or two epochs and then
overfits, whatever the regularization.

Test, drive level. `Blend` uses the LSTM weight chosen on validation for that
run (0.1, or 0.2 for seed 3 and the ensemble). `Gain` is blend minus LightGBM
recall, in points, with the 95% paired bootstrap interval.

| Run | LSTM alone AUROC | Blend AUROC | Gain at 1e-4 | Gain at 5e-4 | Gain at 1e-3 |
|---|---|---|---|---|---|
| seed 0 | 0.9146 | 0.9227 | +1.4 [-0.2, +2.4] | +1.7 [+0.0, +3.3] | +2.6 [+0.6, +4.1] |
| seed 1 | 0.9191 | 0.9230 | +1.0 [-0.3, +2.1] | +0.9 [-0.1, +2.6] | +0.9 [-0.5, +2.8] |
| seed 2 | 0.9172 | 0.9229 | +0.8 [-0.4, +2.1] | +1.4 [+0.1, +3.1] | +1.4 [-0.4, +3.7] |
| seed 3 | 0.9111 | 0.9221 | +0.8 [-0.7, +2.5] | +3.0 [+1.0, +4.6] | +3.4 [+1.7, +5.6] |
| mean-rank ensemble of the four | 0.9185 | 0.9229 | +0.5 [-0.5, +2.9] | +2.4 [+0.7, +4.1] | +2.5 [+0.8, +4.9] |

LightGBM alone: AUROC 0.9226; recall 3.65%, 15.7% and 26.8% at false-alarm
rates of 1e-4, 5e-4 and 1e-3.

- **The sign is consistent, the size is small.** All five blends beat LightGBM
  at all three budgets (+0.5 to +3.4 points), so the earlier single-seed gain
  was not a lucky seed. Only the ensemble and seed 3 have intervals clearly
  above zero at the two looser budgets; the strictest budget never does.
  AUROC is unchanged at 0.922-0.923.
- **Read the intervals as optimistic.** They resample the same test drives, so
  the four runs are not independent evidence; three budgets were compared; the
  weight was fitted per run on validation. Roughly +2 points of recall at a
  5e-4 to 1e-3 false-alarm rate (about +10% relative) is the supported claim.
- **The LSTM ensemble alone** catches 79 failing drives at a 1e-4 false-alarm
  rate against LightGBM's 54 (17 in common), ties it at 5e-4 and loses at 1e-3
  (22.6% against 26.8%). Averaging seeds helps it at the strict end only.
- **It does not change the goal status.** Recall at a 1e-4 false-alarm rate is
  still about 5%, and nothing here approaches 95% precision.
- **Test-split accesses.** `data/audit/test_access_log.jsonl` now has 46
  entries; this section added the three seed runs, a check run and the
  comparison. Any further use of these test numbers
  to choose a method (including this blend) needs a period not yet used (Q3
  2026 was spent on the LightGBM-only runs of Section 1.1.4).

**Figure** (`data/audit/plots/sequence_blend_gain.png`).

![Blend minus LightGBM recall on test for each LSTM run and the ensemble](figures/sequence_blend_gain.png)

*Blend minus LightGBM recall on test for each LSTM run and the ensemble, with the 95% paired drive-level bootstrap
interval.*

### 5.12 Precision and recall of the blend at each operating point

Sections 5.9 to 5.11 measure recall at fixed false-alarm rates, not precision.
Precision at those points follows from the counts: caught = recall x 1,479
failing drives; false alarms = the budget x 353,552 healthy drives (35, 176 and
353 at 1e-4, 5e-4 and 1e-3), so precision = caught / (caught + false alarms).
These are **derived, not separately measured**, and the false-alarm counts are
exact only to a drive or two (ties at the cut). They are test numbers, so the
sealed-quarter caveat of Section 5.11 applies.

| False-alarm rate | LightGBM recall / precision | Blend, seed 0 | Blend, four-seed ensemble |
|---|---|---|---|
| 1e-4 (about 35 alerted) | 3.7% / 60.7% | 5.0% / 67.9% | 4.2% / 63.9% |
| 5e-4 (about 176) | 15.7% / 56.9% | 17.4% / 59.4% | 18.1% / 60.4% |
| 1e-3 (about 353) | 26.8% / 52.9% | 29.4% / 55.2% | 29.3% / 55.1% |

- At the same number of false alarms the blend catches more failing drives
  (about 2 points of recall at the looser budgets) and its precision is 2 to 7
  points higher.
- **No point on this curve approaches the goal.** The best precision is about
  64 to 68% at 4 to 5% recall, falling to about 55% at 30% recall. Nothing
  reaches the 35 to 50% recall range at a high precision.
- These are at the test period's own failure rate (about 0.4% of drives). The
  same alerts restated for a test set where 15% of drives fail would score
  97 to 99% precision, the convention of most published results.
- **No deployable threshold has been set for the blend.** LightGBM's own
  operating point (threshold chosen on validation for 10% recall) gives 57.1%
  precision at 12.0% recall on test. The equivalent for the blend would be
  chosen on validation and then read once on an untouched period (the sealed
  quarter was used as a test set on 2026-11-06, Section 1.1.4).

## 6. The experiment tool

```bash
make train TRAIN_ARGS=--keep-work-dir
make experiment-model EXPERIMENT_ARGS="--variants reg_spw xgboost --skip-baseline --deep-dive reg_spw --per-model 3"
```

- `--variants`: named configurations in `pipelines/experiment_model.py`
  (`regularized`, `reg_spw`, `spw_power_0.25`, `spw_power_0.75`, `leaves_15`,
  `leaves_63`, `min_child_1000`, `strong_reg`, `xgboost`, `xgboost_deep`, and
  the feature/weighting ablations).
- `--deep-dive`: false-alarm breakdown and persistence rules.
- `--per-model N`: one model per drive family, for the N families with the most
  failing validation drives, each compared with the pooled model on the same
  test drives. Ran on real data for the first time on 2026-10-06 (Section 4.1).
- `--two-stage --stage2-kinds lightgbm cox aft stack`: Stage 2 models compared
  per net; `stack` blends the fitted LightGBM and Cox Stage 2 by
  validation-fitted rank weights and needs both (Section 1.1.4a).
- Results go to `experiment_results.json`, `experiment_deep_dive.json` and
  `experiment_per_model.json` in the kept work directory.

Thresholds are always chosen on validation and applied to test.

## 7. Goal status and what would change it

**Goal revised 2026-11-10: 68% precision at >= 10% recall, per drive, on the
stacked cascade (Stage 1 LightGBM; Stage 2 a stack of LightGBM and Cox, Section
1.1.4a), 30-day horizon** (`configs/model.yaml` `threshold.target_precision`, was
0.90). That stack is a compared model, not part of `make train`: it is not logged
to MLflow, and is frozen as a scorer at 60 days on the drive-holdout split (`frozen_runs/stack_h60_seed0`) and
at 30 days on the chronological split, one per seed (`frozen_runs/stack_chrono_h30_seed{0,1,2}`).
**Measured against the revised goal on the drive-holdout split, the 30-day stack gives 64.9% precision at
11.6% recall at the 10% recall level (3-seed mean, Q3 2026 test): below 68%, by
3 points; the three seeds give 65.6%, 66.7% and 62.3%, all below 68%. On the chronological split
(Section 1.1.9, 2026-11-10) it gives 55.4% at 16.2% recall, and the LightGBM two-stage 59.9% at 13.3%:
the goal is not met there either, on validation or on test.** The statements below that call the
goal "90%" are the record of how it stood when each result was measured.
The model `make train` ships, the LightGBM two-stage on the chronological split
(frozen run `6ea7a5bc`, test 2026-07-17 to 08-31), gives 59.9% precision [52.5, 66.3] at 13.3% recall:
**below 68% on the test set**. Its primary threshold was tuned for 68% on validation, could not reach it
(51.5% at 10.2%, `target_met: false`), and fell back to the highest-precision point with recall >= 10%
(Section 1.1.9). The previous model, the drive-holdout run `c459046e` (Q3 2026 test), gave 59.0% at 12.5%,
with 75.0% on validation at that split's higher validation failure rate (Section 1.1.5). The statuses
further down this section were measured on earlier models and were not re-measured.

The chronological run's Stage 2 variants against the goal, and the goal at its 10% recall level on both validation and test (Section 1.1.9):

| Precision against recall, test | Precision at the 10% level, validation and test |
|---|---|
| ![Precision against recall for Stage 1 and the three Stage 2 variants, with the goal region](figures/chrono_split/chrono_precision_recall.png) | ![Precision at the 10% recall level on validation and test per Stage 2 variant](figures/chrono_split/chrono_goal_validation_vs_test.png) |

**Neither goal is met on the real fleet.** The original goal was 95%
precision at 35-50% recall per drive; it was later set to 90% at >= 10%
recall (`configs/model.yaml` `threshold`). The frozen model gives 49.6% at
10.5% recall and 28.7% at 32.4% (the earlier frozen run (2026-10-09, no longer available)). At the validation threshold
for 95% precision it flags a single test drive.

**The goal is stated on the frozen run's 21-day test window too, not only its
horizon.** The quarter-aligned run of Section 4.6 shows 57.1% precision at
12.0% recall, which is *not* 8 points of progress towards 90%: its 61-day
test window carries a 0.417% base rate against the frozen run's 0.175%.
Restated at the frozen run's rate it is 35.8%, and at matched false-alarm
rate it catches 3.3 points *less*. Any precision figure quoted against this
goal needs its evaluated base rate beside it (Section 1.7).

**As the policy would actually run, the goal is further away than any figure
above suggests.** Measured point-in-time on one date (Section 4.7): 26.4%
precision at 9.3% recall at migrate and above, 17.9% at 26.6% at cordon and
above, 50% (n=18, interval 29 to 71) at 3.0% at drain. That date had the
lowest base rate of nine; pooled over nine weekly dates (Section 4.8), cordon
and above is 23.4% at 29.3%, ranging 17.6% to 31.3% by date as the base rate
moved. The agent's earlier
61.8% / 48.3% headline came from a backtest that looked ahead and is not
usable. None of these is 90%, and the evidence-gate and hysteresis stages
added nothing to precision on this data.

**On Q3 2026 the goal is still not met** (Section 1.1.4): the 30-day model
gives 59.0% precision at 12.5% recall (63.3% at 9.0% for the 60-day model, at a
higher base rate), the warn tier 17.3% at 60.9%, and above 60% recall false
alarms outnumber catches about 4 to 1. No Stage 2 kind, horizon or net moved the
curve above 20% recall by more than about a point. At 70% recall precision is
about 12%, so 80% precision there is roughly eight times beyond what the data
supports; the 20% of failing drives that show no SMART change before failure
cap recall near 80%.

**The goal is stated at a 30-day horizon, and the horizon is part of it.**
Precision moves with the base rate, so a longer label raises it mechanically:
at an identical operating point, doubling the positive rate takes precision
from 48.6% to 65.5% and *drops* lift from 277 to 187 with the model unchanged.
Lift is no escape - it is base-rate invariant only in the limit of rare
events. The invariant readings are drive-level `auroc` and recall at a matched
false-alarm rate (the positive likelihood ratio is 539 here, and holds); both
are logged by `make train`. A 60-day precision figure therefore does not
satisfy this target, belongs in no column beside a 30-day one, and changing
the horizon of the goal is a decision to record here rather than a
config edit.

The limit is how rare failures are, not the false-alarm rate: at the primary
threshold fewer than 1 healthy drive in 5,000 is alerted, but only 621 drives
fail out of 353,949. On a test set where 15% of drives fail the same alerts
are 99.0% precise (the earlier frozen run (2026-10-09, no longer available)). The paper we reviewed (Amram et al.,
2021) reports about 44% precision at a 12% false-alarm rate on one drive
model with random splits and about 15% positives, so it does not support a
95% real-fleet target either.

What was tried, in the order it was tested:

1. ~~More failing drives~~: a second quarter doubled the failing test drives
   and left precision where it was (Section 4.2).
2. ~~Per-drive-family models~~: worse than the pooled model for the three
   largest families (Section 4.1).
3. ~~Richer SMART features~~: no measurable difference (Section 4.2).
4. **A longer horizon:** done. 30 days is now the default and gave the one
   clear gain (Section 4.3).
5. ~~Survival model, anomaly detection~~: no better than the classifier
   (Section 4.3).
6. **Two-stage model:** adopted; the gain is small and confirmed only at 30 days. A five-seed repeat
   showed a gain in every seed (about +5 points at the primary threshold,
   Section 4.5); on the chronological split the paired interval at 30 days excludes 0
   (+5.1 [+0.9, +9.4]), and at 44 and 60 days it includes 0 (Section 1.2).

7. **Sequence model (LSTM):** run and recorded. Alone it is no better than
   LightGBM; blended with it, it adds a small recall gain (about 2 points at a
   5e-4 to 1e-3 false-alarm rate) that held across four seeds. Not reported as
   settled until it is read once on an untouched period (Sections 5.9 to 5.12;
Q3 2026 was used for the LightGBM runs of Section 1.1.4, not for the blend).

What could still change the picture:

- **A longer horizon again (60-90 days).** On validation, 61 of 510
  false alarms failed 31 or more days after the alert. Parked on 2026-10-18, then
  **run at 44 and 60 days on 2026-11-06** on the drive-holdout split (Sections 1.1.4 and 2.4); 90 days
  does not fit the data. The chronological split refuses horizons above 30 days (Section 1.1.9).

  Read it in ROC space, because precision and AUPRC will both rise whether or
  not anything improved. If 60-day `auroc` matches the 30-day control, the
  precision gain is definitional and should be reported as "precision rose
  because the positive rate doubled; discriminative performance unchanged."
  If `auroc` rises, the gain is real. Either answer is worth having: a flat
  AUROC is evidence that the telemetry's discriminative content does not
  depend on the horizon, which is the strongest test yet of the claim that
  the ceiling is informational rather than a modelling failure.

  Two consequences to expect. `action_tier_lift` is converted at each split's
  own failure rate, so at a doubled rate the drain tier asks for 226.4 x
  0.53% = 1.20 precision and becomes unreachable; `tune_action_tiers` will
  flag `target_met: false` and fall back, which is correct but reads as a
  regression. And a longer horizon spends drive life to buy alert accuracy -
  it retires drives with weeks of life left - so which horizon is better is a
  cost question, not a precision one, and the costs
  (`configs/model.yaml threshold.cost_model`, Section 1.9) have not been supplied.
- **Tiered goals:** keep the destructive action at a high precision target
  and let warnings accept more false alarms. The tiers exist (Section 4.4);
  their targets in `configs/model.yaml` are placeholders to be set from the
  real cost of a false alarm per action.
- **Signals beyond daily SMART** (I/O latency, error logs, drive workload).
  Not available in the Backblaze data.

## 8. Open items

**From the chronological split run (2026-11-10, Section 1.1.9; the goal was not met):**

- **The 68% goal is out of reach with these features.** The stack gives 55.4% precision at 16.2% recall and
  the LightGBM two-stage 59.9% at 13.3% on test; validation is about 52%. Choices that remain, none made
  here: lower the goal, add signal the 246 features lack (ADR 0003 names features for the weak drive
  families), or accept a warn and cordon policy with the precision above.
- **A frozen record before the test look: built (2026-12-03, ADR 0008), not yet used.**
  `scripts/preregister_fresh_test.py` writes a manifest of the pinned model's file hashes, its thresholds
  and stack weights, the guardrail and action-threshold config hashes, the metrics, success criteria and
  bootstrap plan, and the look count; `make evaluate-frozen ARGS="--split fresh ..."` refuses unless that
  manifest is committed, unchanged and still matching, and counts only `confirmatory` looks for the period.
- **Which 30-day model to serve is still your decision; pinning it is built.** `configs/model.yaml`
  `serving.pinned` names a `frozen_runs/` folder (`src/models/pinned.py`); while it is `null`,
  `score-fleet` and the agent load the latest 30-day training run (`6ea7a5bc`) and log that they are
  unpinned. The candidates are `frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744` (the LightGBM two-stage,
  59.9% at 13.3% on Q3) and the stacked scorers `frozen_runs/stack_chrono_h30_seed{0,1,2}/` (55.4% at 16.2%,
  3-seed mean; separate fits from the `6ea7a5bc` models, 400-tree Stage 1s against 339). A stack pin is
  scored with `--model-dir`; the run-id paths refuse it.
- **Not run under strict separation:** the 44- and 60-day horizons (`make train` refuses them: their gaps
  are longer than the 30-day embargo), the merged approach (LSTM, TCN, AFT blends), and a comparison with
  the drive-holdout run at a matched false-alarm rate.
- **Adapted and run, with limits (2026-11-10, Section 1.1.9):** the knowledge store and the validation
  point-in-time baseline (`make chrono-knowledge`, `chrono-pit-validation`, seed-0 stack). The store holds
  27 days of history, so the knowledge-rule screen was not run on it and no rule is enabled.
- **Q3 is not a fresh test set** (146 logged model-selection looks); the first Q4 2026 download is the clean one.

**Implemented and run on 2026-10-06 (results in Section 4.2):**

- SMART 7, 9, 194 and 199 ingested with a light feature family; active defect
  velocity, days since last increase, temperature spike, power-on days.
- Validation and test matrices memory-mapped and scored in chunks; the
  watchdog counts allocated memory only. Two-quarter runs complete under the
  20 GB cap; the training stage's peak was not recorded.
- Precision at 5/10/20/35% recall and the data build recorded in every report.
- Ablations `reg_spw_old_features`, `reg_spw_no_lifetime`,
  `reg_spw_no_secondary`, and `--two-stage`.

The command that produced Section 4.2:

```bash
make ingest-backblaze build-silver build-features build-labels
make full-experiment FULL_EXPERIMENT_ARGS="--variants reg_spw reg_spw_old_features reg_spw_no_lifetime reg_spw_no_secondary --skip-baseline --two-stage --deep-dive reg_spw"
```

The run completed end to end with the 20 GB cap in place. The training
stage's peak memory was not recorded here (the estimate was 5-7 GB).

**Data and features (not started):**

- **More attributes still.** SMART 7, 9, 194 and 199 were added and made no
  difference (Section 4.2). Not tried: 3 (spin-up time), 190, normalized
  values beside raw ones, and the other lifetime counters (4, 12, 192, 193,
  240-242). Given the result above, expect little.
- **Longer windows** (60 and 90 days) and "days since an error counter first
  became nonzero".

**Closed since (2026-10-07 to 2026-11-06):**

- **Uncertainty on the headline numbers.** `src/models/uncertainty.py`
  reports a drive-level bootstrap interval for test precision and recall, and
  a paired interval for the two-stage gap (Sections 1.1, 1.2).
- **Calibrated probabilities** beside the raw scores (Section 1.3).
- **A sealed final quarter and a single-shot frozen evaluation**
  (`pipelines/evaluate_frozen.py`, Section 1.4).
- **An append-only log of every test-split computation** (Section 1.4).
- **Action-tier targets expressed as lift** rather than precision
  (Section 1.7).
- **The multi-seed second-stage comparison and the 60-day horizon run**
  (2026-11-06, Sections 1.1.4 and 4.12): Stage 2 helps only at the strict end;
  no longer horizon ranks better.
- **The raw `failure` flag excluded from the feature list**: it marks the failure day
  itself, a label in disguise.

**Agent knowledge (2026-11-07, Section 1.1.7):**

- **Cost ratios per action** (`configs/model.yaml threshold.action_cost_ratio`) are placeholders;
  setting them is an operations decision, after which `threshold.tier_rule: cost` can be judged
  point-in-time against the lift tiers. Since 2026-11-10 they can be given as costs
  (`threshold.cost_model`), and `make chrono-cost-tiers` shows what the lift tiers already assume
  (about 35 / 16-20 / 5-7 / 2-4 from warn to drain; Section 1.9): operations can confirm those
  instead of starting from nothing.
- **Control fraction before a real executor**: recorded decisions and outcomes now exist in the
  knowledge store; set `control_arm.control_fraction` (0.03 recommended) in the same commit that
  connects a real executor, or outcomes become self-censored (ADR 0004).
- **R3 and longer-history rules** need more history than validation holds at a 60-day horizon;
  they become screenable only on an untouched later period with the store running through it.
- **The Q3 step of the screen is not built**, since no rule passed; it needs the stack's Q3
  scores and the store advanced through Q3, with one logged look.
- `GuardrailSettings.load` takes PRED_THRESHOLD from `configs/agent.yaml`
  `action_thresholds.migrate` (0.80), not from the trained tiers. Noted, not changed.

**Model and evaluation:**

- **No untouched period.** Q3 2026 was used as a test set (Section 1.1.4);
  the choices examined on it (0.8 net, survival Stage 2, horizon) are
  descriptive and unconfirmed. The rules new data must apply are in
  `docs/q3_horizon_and_cascade_run.md` section 6. The fresh Q4 2026 test is
  prepared (checklist below). `evaluate_frozen.py` now caps both the sealed and
  the fresh split at the last day of data minus the horizon (2026-12-03).
- **Stacked Stage 2 (LightGBM + Cox) was run and not adopted** (2026-11-06,
  Section 1.1.4a): at the same number of drives flagged it catches about 4 to 11
  more failing drives than LightGBM at K <= 500 in 3 / 3 seeds in every horizon,
  but Cox alone is as good at K <= 250, the intervals are not computed and the
  seeds share the test drives; nothing above about 35% recall; unstable weights.
  A lead for an untouched quarter, with Cox alone as a third arm. Outputs frozen.
- **Untested ideas for the 60-80% recall band** (2026-11-06 review): a cohort
  feature (trailing failure rate of the drive's batch or vault; screen on
  validation first) and a sequence-model third stage on the Stage 1 suspects
  (variants: a TCN blended on the suspects, or pretrained then fine-tuned on
  the pool). Expected gain is a few points at most. SVM or autoencoder stages
  and a PatchTST were judged unlikely to add information (same features, same
  signal); a longer window is the first thing to test for PatchTST.
- **Validation precision runs 15-20 points above test**, which on Q3 is almost
  all the base rate (Section 1.1.5): the ranking transfers, the failure share
  does not. Quote precision with its base rate (Section 1.7).
- **Validation precision is still above test** after the split fix (56.7%
  against 41.4%); about half is the higher failure rate in the validation
  period, the rest is unexplained (Section 4.4).
- **The held-out drives are no longer evaluated separately.** They are kept
  out of training, but their training-period rows are now unused; a separate
  "unseen drives" report would use them.
- **Per-drive-family results** are in Section 4.1. The top three families were
  tested; the other families were not scored (too few failures).
- **Tier targets** are still placeholders. They are now expressed as lift
  (56.6 / 94.3 / 151.0 / 226.4, Section 1.7), which makes them comparable
  across splits, but the numbers themselves should come from the real cost of
  a false alarm per action, not from the precisions they were converted from.
- **The live agent loop's predictor is still a fixture.** The API and
  `make agent-demo` score a hardcoded two-drive fleet; only `make agent-fleet`
  scores real drives with the trained model. The tier thresholds are no longer
  the issue: every entry point resolves the trained run's thresholds through
  `src/models/trained_thresholds.py` and falls back to `configs/agent.yaml` only
  when no run is resolvable.
- **The DuckDB spike** (Section 3.1) was never measured on real data; the
  Polars pipeline fits the memory cap, so it is no longer needed for that.

**Other:**

- **HDD vs SSD:** not analyzed. `drive_model` is in the gold table, so a
  breakdown by drive type is cheap, but we expect it to explain few of the
  false alarms.
- **Branches:** `main` and `adi_dev` pointed at the same commit on 2026-11-16; new work goes on
  `adi_dev` and is merged into `main`.
- **The earlier frozen run (2026-10-09) is not in this repository's MLflow
  store.** It was made on the data machine, and `data/audit/` holds no report
  for it. Re-running `make train` locally will not reproduce it.

### 8.1 The fresh Q4 2026 test: the order of steps (ADR 0008)

Prepared on 2026-12-03; nothing below has been run. Backblaze publishes Q4 2026 in early 2027.
Every step before 5 must happen before any Q4 data is on disk; `preregister_fresh_test.py`
refuses once the label table has a row dated 2026-10-01 or later.

1. **Choose the model.** Set `configs/model.yaml` `serving.pinned` to one `frozen_runs/` folder
   (candidates above) and commit it. The choice is the one decision this test cannot make for you.
2. **Dry run.** `uv run python scripts/preregister_fresh_test.py --period q4_2026` prints the
   manifest: check the model, thresholds, window (2026-10-01 to 12-31, capped at the last day of
   data minus 30 days) and success criteria (68% precision at >= 10% recall, per drive).
3. **Register.** Add `--write`, then commit `preregistration/q4_2026/manifest.json` on its own.
   After this, do not change the pinned folder, `configs/guardrails.yaml` or
   `configs/agent.yaml` `action_thresholds`: the evaluation refuses a mismatch.
4. **Check.** `make check-splits` passes and `make test-looks` shows 0 confirmatory looks.
5. **Add the data.** Move `Q4_2026` from `configs/data.yaml` `download.backblaze.staged_quarters`
   into `quarters`, set `sources.backblaze.end_date` to 2026-12-31, then
   `make download-backblaze ingest-backblaze build-silver build-features build-labels`. Rows from
   2026-10-01 are labelled split `fresh`; nothing that trains or selects reads them.
6. **Assemble the frame, without training.**
   `uv run python pipelines/train_model.py --stage assemble --work-dir data/tmp/fresh_frame`.
   Do not run `make train`: a new run would not be the registered model.
7. **Evaluate once.**
   `make evaluate-frozen ARGS="--split fresh --period q4_2026 --frame data/tmp/fresh_frame/frame.parquet"`.
   The model comes from the manifest. The look is logged as `confirmatory` before the result is
   written to `data/audit/frozen_evaluations/fresh_q4_2026__<model>.json`; a second call refuses.
8. **Report it as it comes out**, against the registered criteria, interval included. Choices
   examined on Q3 (net, Stage 2, horizon) are judged only by the comparative rules in
   `docs/q3_horizon_and_cascade_run.md` section 6, whose hash the manifest records.

## 9. Reference: key config values

| File | Key | Current value | Meaning |
|---|---|---|---|
| `configs/data.yaml` | `sources.backblaze.start_date` / `end_date` | 2025-10-01 / 2026-09-30 | Which raw daily CSVs `make ingest-backblaze` reads (`end_date` was 2026-06-30, and 2026-03-31 before that). Q3 2025 is downloaded but excluded (Section 2.2) |
| `configs/data.yaml` | `download.backblaze.quarters` | Q3_2025, Q4_2025, Q1_2026, Q2_2026, Q3_2026 | Quarterly archives `make download-backblaze` fetches. Wider than what is ingested, so the parked 60-day run needs no download |
| `configs/model.yaml` | `primary_horizon_days` | 30 | Horizon the shipped model is trained and scored for (was 14) |
| `configs/model.yaml` | `model.max_train_rows` | 5000000 | Training-row cap |
| `configs/model.yaml` | `model.positive_weight_power` | 0.5 | Positive weight = (neg/pos)^0.5 |
| `configs/model.yaml` | `model.early_stopping_rounds` | 50 | Early stopping patience (average precision) |
| `configs/model.yaml` | `threshold.target_precision` | 0.68 | Goal precision, at recall >= 10%, on the stacked cascade (Stage 1 LightGBM, Stage 2 LightGBM + Cox), **30-day horizon** (was 0.90 until 2026-11-10, 0.95 at 35-50% before that). See Section 7: the horizon is part of the goal |
| `configs/model.yaml` | `threshold.target_recall_range` | [0.10, 0.50] | Goal recall range |
| `configs/model.yaml` | `splits.train_start` / `train_end` / `validation_end` | 2026-01-01 / 2026-05-20 / 2026-06-16 | Chronological split with gaps (Section 1.1.9; since 2026-11-10). Was 2026-01-01 / 2026-05-01 / 2026-05-01 with validation a drive holdout (Sections 1.1.4 to 1.1.8), 2026-02-14 / 2026-03-31 with Q2 2026 as test (Section 2.2); the earliest frozen runs used 2026-04-15 / 2026-05-10 / 2026-05-31 |
| `configs/model.yaml` | `splits.test_embargo_days` / `feature_stats_end` / `holdout_fraction` | 30 / 2026-04-21 / 0 | No test row within 30 days after `validation_end`; feature statistics from train rows only; no drive holdout. Were 0 / null (sealed_start) / 0.2 in the drive-holdout design (Sections 1.1.4 to 1.1.8), and `holdout_fraction` a fixed 0.1 before that |
| `configs/model.yaml` | `splits.purge_label_window` / `validation_after_train_only` / `strict_separation` | true / true / true | The purge and validation-after-train rules on, and `make train` runs the checks first (`make check-splits`). Were false / false / false |
| `configs/model.yaml` | `splits.test_end` / `observation_end` / `test_split` | 2026-08-31 / 2026-09-30 / sealed | Test is the sealed-labeled window (Q3 2026) from the end of the embargo (07-17) up to min(test_end, observation_end - horizon) |
| `configs/model.yaml` | `splits.sealed_start` | 2026-07-01 | Rows from here on are `split=sealed`, the test set from the end of the embargo (07-17). No longer the feature-statistics cutoff: `feature_stats_end` is (Section 1.1.9) |
| `configs/model.yaml` | `horizons_days` | [30] | Label horizons `make build-labels` computes. Was [30, 44, 60] for the horizon comparison (Sections 1.1.4 and 1.1.4a); `make train` refuses 44 and 60 under the chronological split (Section 1.1.9), so restore them only with the drive-holdout design. Was [7, 14, 30] before 2026-11-06 |
| `configs/model.yaml` | `model.two_stage.candidate_recall` | 0.8 | Stage 1 net (was 0.5; Section 1.1.4) |
| `configs/model.yaml` | `evaluation.top_k` | 100 .. 5000 | Precision/recall at K drives flagged, in reports and figures |
| `configs/model.yaml` | `model.two_stage.enabled` | true | Second-stage model (Section 4.5) |
| `configs/model.yaml` | `threshold.action_tier_lift` | 56.6 / 94.3 / 151.0 / 226.4 | Per-action lift targets (= former precision 0.15 / 0.25 / 0.40 / 0.60 at the validation rate) |
| `configs/model.yaml` | `threshold.action_cost_ratio` | 100 / 20 / 5 / 2 | Placeholder `r` per action for the cost tiers (prevented failure worth r unnecessary actions); used while `cost_model` is empty |
| `configs/model.yaml` | `threshold.cost_model` | all null | `failure_cost`, and `action_cost` and `p_save` per tier; when all are set, `r = p_save x failure_cost / action_cost - 1` replaces `action_cost_ratio` (Section 1.9, ADR 0005). The lift tiers currently imply about 35 / 16-20 / 5-7 / 2-4 |
| `configs/model.yaml` | `threshold.tier_rule` | lift | Which tier set the agent reads from a precomputed scorer's thresholds file: `lift` (`action_tiers`) or `cost` (`action_tiers_cost`) |
| `configs/model.yaml` | `diagnostics.shap_enabled` | false | SHAP is slow on real data and fails its additivity check with extreme leaves |
| `configs/data.yaml` | `resource_limits.max_memory_gb` | 20 | RSS cap for every pipeline process |
| `configs/data.yaml` | `resource_limits.scratch_dir` | null | Scratch location (default `<gold_dir>/../tmp`) |

## 10. Related documents

- `docs/system_summary.md`: the short overview for a reviewer.
- `docs/q3_horizon_and_cascade_run.md`: method, results and provenance of the
  Q1+Q2 -> Q3 runs (Sections 1.1.4 and 1.1.5).
- `data/audit/README.md` and `frozen_runs/README.md`: what every output and
  frozen-run file is (Section 1.8).
- `docs/feature_engineering.md`: what the model sees, and why.
- `docs/developer_guide.md` sections 5.10 to 5.14: the memory cap, how
  `make train` fits in RAM, the model experiment workflow, the current
  evaluation rules and second stage, and the frozen-run evaluation.
- `docs/pipeline_usage.md`: every command and option.
- `docs/adr/0005-cost-based-action-tiers.md`: why the action tiers take costs as inputs, what the
  current lift targets imply, and why the agent stays on the lift tiers until costs are supplied.
- `docs/adr/0001-training-memory-isolation.md`: why `make train` runs as four
  processes, and the debugging history behind it.
- `docs/design_goal.md`, `docs/dataset_strategy.md` and
  `docs/project_plan.md`: the original goals, kept as written.
