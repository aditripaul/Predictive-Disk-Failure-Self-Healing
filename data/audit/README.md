# `data/audit/`

Everything the pipelines write about what they did and measured: data-quality
reports, model evaluation reports, experiment results, figures, run logs and the
record of every look at the test split. The data itself is in `data/bronze`,
`data/silver`, `data/gold` and `data/tmp`.

Paths in this folder are named after a **run tag** (`h30_seed0`, `h30_q1q2_q3`,
...). A tag is what `--tag` / `TRAIN_TAG` / `MERGED_TAG` / `RUN_TAG` was given,
so two runs never overwrite each other; an untagged name is the historical
fixed one. The horizon is in the name too (`h30` = 30-day label).

## What git tracks here

Everything in `data/audit/` is tracked except `sweep/` (one report per sweep
pass, every 15 minutes). The other ignored files are model binaries (`*.npz`,
`*.pkl`, `*.pt`, `*.pth`, `*.joblib`, a guard against committing a large
artifact by accident; none exist today) and `*.sqlite*`: the API's audit store
(`audit.sqlite`), the agent's checkpoints and the guardrail counters
(`guardrail_state.sqlite`) stay local. The test-access log is tracked too; `.gitattributes`
merges it with `merge=union` because it is append-only.

**Logs.** Every run log is tracked, with paths inside the repository written
repo-relative (`data/tmp/x`, `.venv/...`; the repository root itself as `./`).
Warnings, `uv` and MLflow messages print the repository's absolute location, so
on 2026-11-08 the 20 logs that had such a path (`agent_models_h30_seed0/*.log`,
`q3_logs/cascade_h*.log`, `train_h*.log`, `deep_dive*.log`,
`cluster_policy_validation.log`, `cascade_logs/cascade_wide_net_h30.log`,
`stack_scorer_h60_logs/freeze.log`, `agent_pit_validation_h60_logs/pit.log`,
`agent_knowledge_h60_logs/screen.log`) were rewritten with
`python3 scripts/scrub_paths.py --in-place`, and `build.log` beside the last was
added as it was; 104 lines changed, each only in that path, and nothing else.
The stack logs in `stack_q3_logs/` were cleaned by hand earlier (see its README).
For a new run, `configure_logging` already writes repo-relative paths; a
launcher should still pipe its output through the scrubber, which also catches
messages printed before logging is set up:
`set -o pipefail; cmd 2>&1 | python3 scripts/scrub_paths.py > run.log`.
Each run folder's per-run training plots are tracked here as well as in
`frozen_runs/<run id>/figures/`.

## Files directly in `data/audit/`

| File | What | Written by |
|---|---|---|
| `test_access_log.jsonl` | One line per computation on the test split: time, git commit, variant, purpose, extra settings (horizon, seed, nets). Append-only; it is how the number of looks behind a reported result is a fact, not a recollection. Each entry has a kind (`selection`, `demo`, `confirmatory`), classified on reading for older entries; `make test-looks` counts them. **Tracked.** | `src/models/access_log.py::record_test_access`, called by `make train`, the experiments, `evaluate-frozen`, `compare_horizons` |
| `agent_fleet_run.json` | A MAPE-K agent run over the fleet (decisions, tiers, outcomes). Uses a look-ahead backtest, so its precision is not quotable (runbook 4.7). **Tracked.** | `make agent-fleet` (`pipelines/run_agent_fleet.py`) |
| `agent_point_in_time.json`, `agent_point_in_time_observations.parquet` | The flagging policy measured the way it would run: fixed-date snapshots judged on what happens next. The JSON is the summary, the parquet the per-drive observations (53 MB). **Tracked.** | `make agent-pit` (`pipelines/run_point_in_time.py`) |
| `agent_pit_validation.json`, `agent_pit_validation_observations.parquet` | The same on validation-window snapshots, used to fit the per-family recalibration (40 MB). **Tracked.** | `make family-calibration` |
| `cycle_time_validation_h30.json` | Loop cycle time on the 2026-06-16 validation fleet: snapshot refresh 44.0 s plus a 7.3 ms p95 cycle against 300 s (runbook 2.3). **Tracked.** | `make cycle-time-validation` |
| `guardrail_state.sqlite` | The guardrail drain leases and hourly action counts, shared by the API, the sweep and any agent process on the host (`configs/guardrails.yaml` `backend: sqlite`). Local, ignored. | `src/guardrails/sqlite_operational_state.py` |
| `family_calibration.json` | Per-drive-family recalibration fitted on the validation snapshots and judged on the test ones (runbook 4.10). **Tracked.** | `scripts/evaluate_family_calibration.py` |

## Folders

### Data layers and registry

| Folder | What | Written by |
|---|---|---|
| `dataset_versions/` | One JSON per label build (`<UTC timestamp>.json`): the gold feature content hash, the gold labels' path and row count, and the feature-registry and model-config versions. It pins which data a model was trained on. | `make build-labels` (`src/labels/dataset_version.py`) |
| `feature_registry/` | `v<N>.json`: every gold feature column with its family, window and description. | `make build-features` (`src/features/registry.py`) |
| `model_cards/` | `v1_h<H>d[_<tag>].json` / `.md`: the model card of each `make train` run (data, features, metrics, limits). | `make train` |

### `data_quality_reports/`

Reports from the pipeline stages and the training runs.

| File | What |
|---|---|
| `backblaze_profile.json` | Profile of the ingested bronze data: row count, columns, null share per column, partition count. Written by `make ingest-backblaze`. |
| `silver_quality_report.json` | Pass/fail checks on silver (no null dates, no duplicate drive-day-attribute, positive capacity, failure date after date) with violation counts. Written by `make build-silver`. |
| `label_imbalance_report.json` | Positive, negative and censored row counts per horizon and split. Written by `make build-labels`. |
| `model_evaluation_report[_<tag>].json` | The full evaluation of a `make train` run: row- and drive-level metrics at the chosen threshold on validation and test, action-tier results, bootstrap intervals, calibration, top-K, two-stage report (candidates, Stage 1 flag rate, matched-recall gain), warning lead time. The source of the runbook's training tables. |
| `action_tiers[_<tag>].json` | The warn / cordon / migrate / drain thresholds a run tuned on validation, read by `score-fleet` and the agent. |
| `merged_evaluation_report_<tag>.json` | The merged-approach run (`make train-merged`): LightGBM, AFT, Cox, LSTM, TCN and the rank blends on the same drives. |
| `sequence_evaluation_report*.json` | LSTM / TCN runs (`make train-sequence`): per seed (`_s1`..`_s3`), per architecture (`_tcn_...`), and `.smoke` trial runs. |
| `sequence_tuning_t1..t3.json` | The validation-only tuning passes of the LSTM (`--train-only`). |
| `sequence_vs_tree.json`, `sequence_vs_tree_seeds.json` | The LSTM against LightGBM, and the blend, over seeds (`scripts/compare_sequence_vs_tree.py`). |

Files tagged `h30_q1q2_q3`, `h44_q1q2_q3` and `h60_q1q2_q3` belong to the
Q1+Q2 -> Q3 runs and are tracked; `h30_seed0` is the April-May window run.

### Experiments and analyses

| Folder | What | Written by |
|---|---|---|
| `cascade_q3_h30/`, `_h44/`, `_h60/` | The cascade and survival Stage 2 experiment on Q3 2026, one folder per horizon (3 seeds): `experiment_two_stage.json` (every report), `tables.md` (the tables), `code.patch` (uncommitted code at run time), `mlflow_run.json` (the MLflow run it was logged as), `figures/` (seed 0). **Tracked.** | `make experiment-model EXPERIMENT_ARGS="... --two-stage --two-stage-out data/audit/cascade_q3_h<H>"` |
| `stack_q3_h30/`, `_h44/`, `_h60/`, `stack_q3_logs/` | The stacked Stage 2 (LightGBM + Cox) on Q3 2026, same layout as `cascade_q3_h<H>/` (3 seeds), plus `stack_q3_logs/` with the launcher `run_stack.sh`, one log per horizon, `CHECKSUMS.sha256` and a README. Outputs frozen (runbook 1.1.4a). **Tracked.** | `bash data/audit/stack_q3_logs/run_stack.sh "$PWD"` |
| `agent_pit_validation_h60/`, `agent_pit_validation_h60_logs/` | Point-in-time baseline on validation drives at the 60-day horizon for the knowledge-base screen (`docs/agent_knowledge_base.md`, Phase 0): four arms (stacked Stage 2, its LightGBM and Cox members, the 60-day cascade), JSON reports and merged observations, README and checksums; per-date partitions stay local; the log is tracked. **Tracked.** | `make agent-pit-validation` |
| `../../frozen_runs/stack_h60_seed0/`, `stack_scorer_h60_logs/` | The frozen stacked Stage 2 scorer and its launcher and log (Phase S). **Tracked.** | `scripts/freeze_stack_scorer.py` |
| `agent_knowledge_h60/`, `agent_knowledge_h60_logs/` | The agent's knowledge store (`docs/agent_knowledge_base.md`, Phases 1-2): build summary, self-checks, coverage, drift, the pre-registered rule screen (`validation.json`, `tables.md`) and a descriptive look at the tier rules; README and checksums, and the store itself packed as `agent_knowledge.sqlite.gz` (24 MB; SHA-256 and content fingerprint in `agent_knowledge_pack.json`; `make unpack-knowledge` restores it to `data/audit/agent_knowledge.sqlite`, which stays local). The logs are tracked. **Tracked.** | `scripts/build_agent_knowledge.py`, `scripts/screen_agent_knowledge.py` (launchers in the logs folder); `make agent-knowledge`, `make pack-knowledge`, `make unpack-knowledge` |
| `trust_separation_validation_h30/` | Trust-score separation on nine validation dates: `report.json` (decisions per class, AUROC of the provisional score, p_fail and the final score for correct against unnecessary actions, drive-resampled intervals) and `report.md`. Per-date agent runs stay in `data/tmp/`. **Tracked.** | `make trust-validation` (`scripts/analyze_trust_separation.py`) |
| `frozen_evaluations/` | Single-shot results of `make evaluate-frozen`: `sealed__<model>.json`, or `fresh_<period>__<model>.json` for the pre-registered fresh test (ADR 0008). Empty today: neither has been run. | `pipelines/evaluate_frozen.py` |
| `sweep/` | One `sweep_<UTC>.json` per sweep pass (steps, counts, errors), plus the lock file. Ignored. | `make sweep` (`pipelines/run_sweep.py`) |
| `cascade_wide_net_h30/` | The earlier wide Stage 1 net experiment on the April-May window (`docs/cascade_wide_net.md`). **Tracked.** | same command, default output folder |
| `horizon_q3/` | The paired 30 / 44 / 60-day comparison on the same Q3 drives: `horizon_comparison.json`, `tables.md`, `figures/`. **Tracked.** | `scripts/compare_horizons.py` |
| `cluster_policy_h30/` | Cluster-based action policy (runbook 1.1.6, `docs/cluster_action_policy.md`): ablation, clusters, tier x cluster matrix, action map from validation, Q3 comparison with the tier-only policy and the pre-registered rule. `validation.json`, `cluster_model.json`, `action_map.json`, `q3_evaluation.json`, `ablation_partial.json`, `tables.md`, `figures/`. **Tracked.** | `scripts/cluster_action_policy.py` (`--validation-only`, `--figures-only`; resumes an interrupted ablation) |
| `deep_dive_q3_h30/` | Deep dive into the 30-day Q3 run (runbook 1.1.5): missed failures by where they stop and their SMART evidence, false alarms by outcome and family, week-by-week stability, validation against test. `deep_dive.json`, `tables.md`, `figures/`. **Tracked.** | `scripts/deep_dive_q3.py` (`--figures-only` redraws the figures from the JSON without reading test data) |
| `agent_models_h30_seed0/` | The agent's decisions under each merged model: `<model>.json` and `.log`, `thresholds_<model>.json`, and `tables.md`. | `make agent-models` (`scripts/run_agent_models.py`) |
| `blend_weights_h30_seed0/`, `blend_weights_recall_h30_seed0/` | Rank-blend weight searches on validation (`summary.json`, `custom.json`). | `make tune-blend-weights` |
| `recall_policy_h30_seed0/`, `recall_policy_h30_seed0_v2/` | The day-by-day recall-first alerting policy replay (`summary.json`, `table.md`; `_v2` is the later version the runbook cites). | `make recall-policy` |

### `plots/`

| Files | What | Written by |
|---|---|---|
| `calibration_*.png`, `metric_comparison.png`, `precision_at_k_test.png`, `roc_curves.png`, `variable_importance.png`, `class_imbalance.png`, `failures_by_family.png` | Performance plots from the latest untagged reports. | `make plots` (`pipelines/generate_performance_plots.py`) |
| `late_hits_*.png`, `late_hits_summary.json` | Alerts on drives that failed after the 30-day window ("late hits"): outcomes, lead time, profile, timelines. | `scripts/plot_late_hits.py` |
| `sequence_*.png` | LSTM training curves, recall at false-alarm budgets, catch overlap and blend gain. | `scripts/plot_sequence_comparison.py` |
| `train/<tag>/` | Drive precision-recall curves and confusion matrices of one `make train` run, for train (in-sample, optimistic), validation and test: `<split>_precision_recall.png`, `<split>_confusion.png`. Also logged to the run's MLflow `figures/`. | `make train` (`src/reporting/evaluation_figures.py`) |

### Logs

| Folder | What |
|---|---|
| `cascade_logs/` | Console logs of the Q3 data rebuild (download, ingest, silver, features with the pre-sealed statistics fix, labels) and of the wide-net experiment. |
| `q3_logs/` | Console logs and driver scripts (`run_q3.sh`, `run_cascade.sh`) of the three Q1+Q2 -> Q3 training runs, the horizon comparison, the three cascade experiments and the deep dive (`deep_dive*.log`); `DONE` and `CASCADE_DONE` mark completion. |

## Where the numbers in the docs come from

The runbook's Section 1.8 has the same map from its side.

| Doc section | Source here |
|---|---|
| Runbook 1.1.4 and `docs/q3_horizon_and_cascade_run.md` | `data_quality_reports/*_q1q2_q3.json`, `cascade_q3_h*/`, `horizon_q3/`; figures also in `docs/figures/q3_2026/` and `frozen_runs/<run id>/figures/` |
| Runbook 1.1.5 (deep dive) | `deep_dive_q3_h30/` |
| Runbook 1.1.6 (cluster action policy) | `cluster_policy_h30/` |
| Runbook 1.1.3 and 4.12 | `merged_evaluation_report_h30_seed0.json`, `recall_policy_h30_seed0_v2/`, `cascade_wide_net_h30/` |
| Runbook 4.7 - 4.10 | `agent_point_in_time*`, `agent_pit_validation*`, `family_calibration.json` |
| Runbook 2.3 (loop cycle time, trust-score separation) | `cycle_time_validation_h30.json`, `trust_separation_validation_h30/` |

To regenerate the runbook tables from a result folder:

```bash
# the report argument is required by the script; --cascade reads the experiment JSON
make merged-tables REPORT=frozen_runs/fb58d9576c6146ba94c13389005fa15b/merged_evaluation_report.json \
    TABLES_ARGS="--cascade data/audit/cascade_q3_h30/experiment_two_stage.json"
```
