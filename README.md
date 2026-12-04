# AI-Based Autonomous System Validation & Reliability Checker

### Predictive Disk-Failure Self-Healing Agent for Server Fleets

A project focused on building and validating an autonomous self-healing agent that predicts disk failure from SMART telemetry, executes guardrailed remediation actions, and proves that each autonomous decision is correct, safe, necessary, timely, and explainable.

---

## 1. Project Overview

Hardware failure in data centers is inevitable. Modern platforms increasingly use predictive maintenance to detect failing components before they cause outages. The next step is autonomous remediation: systems that can isolate, migrate, cordon, or drain failing drives without waiting for human intervention.

However, autonomy introduces a critical question:

> **Can we trust the autonomous system to act safely?**

This project builds a two-layer system:

1. **Self-Healing Agent**
   - Ingests SMART telemetry.
   - Predicts impending disk failure.
   - Plans remediation actions.
   - Executes actions inside a guardrailed LangGraph MAPE-K loop.

2. **Reliability Checker / Meta-Validator**
   - Audits every autonomous decision.
   - Checks correctness, safety, necessity, timeliness, and guardrail compliance.
   - Produces a trust score.
   - Applies veto semantics for safety or hard-guardrail violations.
   - Generates explainability and audit logs.

The project is simulation-first. The agent operates against a simulated fleet before any consideration of real-world deployment.

---

## 2. Core Problem

Disk failures often show early warning signs through SMART telemetry, such as:

- increasing reallocated sector counts;
- growing pending sector counts;
- uncorrectable errors;
- degraded read/seek error rates;
- spin retries;
- command timeouts.

However, raw daily SMART values are noisy. A single abnormal reading may be transient, while a drive may appear stable even while its degradation rate is accelerating.

Therefore, this project does not merely detect abnormal SMART values. It learns **failure trajectories** using time-window features, slopes, acceleration, event counts, telemetry freshness, and lifecycle context.

Because autonomous remediation can be operationally expensive or unsafe, the system follows a **precision-first** policy:

- false positives are preferable to unsafe false negatives;
- destructive actions require high confidence and guardrail approval;
- stale or low-confidence telemetry cannot trigger destructive actions;
- every decision must be auditable.

---

## 3. Key Capabilities

- SMART telemetry ingestion from the Backblaze dataset (SMART-Z was descoped, ADR 0006).
- RAM-efficient data processing using Polars, DuckDB, PyArrow, and Parquet.
- Trajectory-based feature engineering:
  - 7/14/30-day rolling aggregates;
  - deltas, slopes, and acceleration;
  - threshold-crossing and event-count features;
  - telemetry-gap and staleness features;
  - lifecycle and model-relative features.
- High-precision disk-failure prediction using XGBoost or LightGBM.
- Optional LSTM sequence-model comparison.
- LangGraph-based MAPE-K autonomous agent.
- Guardrail engine with hard and soft safety rules.
- Human-in-the-loop approval queue.
- Fleet simulator with chaos injection and compensating actions.
- Reliability Checker with trust scoring and veto semantics.
- Dashboards for fleet health, trust trends, approvals, and audit trails.
- A Q3 2026 replay demo: the agent run day by day over the whole quarter on real failures,
  played back in a Streamlit app (section 19, `docs/demo_q3_replay.md`).
- Replayable, checkpointed, crash-safe autonomous execution.

---

## 4. High-Level Architecture

```text
                 ┌────────────────────────────────────────────────────┐
                 │              SERVER FLEET / SIMULATOR              │
                 │                                                    │
                 │  SMART telemetry · drive states · node states      │
                 │  replication groups · action outcomes · I/O load   │
                 └──────────────────────────┬─────────────────────────┘
                                            │
                                            │ telemetry / events
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────┐
│                     LAYER 1 · SELF-HEALING AGENT                                   │
│                     LangGraph MAPE-K Runtime                                       │
│                                                                                    │
│  ┌─────────┐    ┌─────────┐    ┌──────────────────┐    ┌───────────┐    ┌────────┐ │
│  │ MONITOR │──▶│ ANALYZE │──▶│ PLAN +           │──▶│ EXECUTE   │──▶│VALIDATE│ │
│  │         │    │         │    │ GUARDRAIL ENGINE │    │           │    │        │ │
│  │ ingest  │    │ predict │    │ action proposal  │    │ cordon /  │    │ verify │ │
│  │ fleet   │    │ p_fail  │    │ threshold check  │    │ migrate / │    │ outcome│ │
│  │ state   │    │ rank    │    │ hard/soft rules  │    │ drain     │    │        │ │
│  └─────────┘    └─────────┘    └──────┬───────────┘    └───────────┘    └┬───────┘ │
│                                       │                                  │         │
│                                       │ blocked / uncertain              │         │
│                                       ▼                                  │         │
│                              ┌────────────────┐                          │         │
│                              │ HUMAN REVIEW   │                          │         │
│                              │ FastAPI queue  │                          │         │
│                              └────────────────┘                          │         │
│                                                                          │         │
└──────────────────────────────────────────────────────────────────────────┼─────────┘
                                                                           │
                                                                           │ decision +
                                                                           │ outcome record
                                                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                     LAYER 2 · RELIABILITY CHECKER                                │
│                     Meta-Validator                                               │
│                                                                                  │
│  correctness · necessity · safety · timeliness · guardrail compliance            │
│                                                                                  │
│  → Trust Score                                                                   │
│  → Veto if safety violation or hard-guardrail violation                          │
│  → Explainability log                                                            │
│  → Drift / retrain signal                                                        │
└──────────────────────────────────────┬───────────────────────────────────────────┘
                                       │
                                       ▼
                         ┌──────────────────────────────┐
                         │   DASHBOARDS & AUDIT TRAIL   │
                         │                              │
                         │ fleet health · trust trend   │
                         │ approval queue · compliance  │
                         │ decision replay · alerts     │
                         └──────────────────────────────┘
```

---

## 5. Design Principles

| Principle | Description |
|---|---|
| Safety over availability | The system prefers false positives over unsafe destructive actions |
| Precision-first autonomy | High-confidence thresholds are required before cordon/migrate/drain |
| Explainability by default | Every prediction and action must be explainable |
| Idempotent actions | Retries must not duplicate migrations, drains, or compensations |
| Crash-safe operation | LangGraph checkpoints allow safe resume after failure |
| Lean agent state | LangGraph state stores IDs and metadata, not large telemetry payloads |
| RAM-aware data engineering | Polars, DuckDB, and Parquet are used instead of pandas-heavy workflows |
| Simulation-first validation | Autonomous behavior is validated in a simulated fleet |

---

## 6. Project Documentation

| Document | Purpose |
|---|---|
| `docs/system_summary.md` | **Start here.** What was built, how one decision flows through it, measured results, limitations |
| `docs/report.md` | The full project report: objectives, design, data, method, results, discussion, limitations, future work |
| `docs/model_status_and_runbook.md` | Every result measured on real data, what was learned, how to reproduce it, open items |
| `docs/pipeline_usage.md` | Commands for each pipeline stage, training options and the model experiment tool |
| `docs/feature_engineering.md` | What the model sees and why |
| `docs/design_goal.md` | Project goal, architecture, safety invariants, guardrails, reliability framework, and success criteria |
| `docs/dataset_strategy.md` | Datasets, preprocessing, labeling, feature engineering, leakage prevention, and feature governance |
| `docs/project_plan.md` | Phase-wise execution plan, milestones, deliverables, tools, and exit criteria |
| `docs/developer_guide.md` | How the implemented codebase is organized, how the pieces fit together, and how to extend it |
| `docs/user_guide.md` | How to run, operate, and approve/reject decisions from the system - no code-reading required |
| `docs/demo_q3_replay.md` | The Q3 2026 replay demo: how to build and run it, how the replay and the savings are calculated, and how to present it (walkthrough, talking points, questions) |
| `docs/adr/0001-training-memory-isolation.md` | Why `make train` runs as four processes, and the debugging history behind it |
| `docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md` | The attribute screen, and a safety-floor bug it found and fixed |
| `docs/adr/0003-point-in-time-evaluation-and-the-limits-of-the-loop.md` | Why the first agent backtest was withdrawn, how the policy is measured now, and the mechanisms shown not to raise precision |
| `docs/adr/0004-knowledge-component-and-the-screen-rule.md` | The agent's Knowledge component, and why a knowledge rule may change a decision only after a pre-registered screen (none passed) |
| `docs/adr/0005-cost-based-action-tiers.md` | Why the action tiers take costs as inputs, what the current lift targets already assume, and why the agent stays on them until costs are supplied |
| `docs/q3_horizon_and_cascade_run.md` | The previous model: Q1+Q2 2026 to Q3 2026 (drive holdout), three label horizons, cascade and survival Stage 2 |
| `docs/cascade_wide_net.md` | The wide-net two-stage cascade: method, pre-registered rule and result |
| `docs/cluster_action_policy.md` | Action by failure-mode cluster instead of tier alone (rule not passed) |
| `docs/agent_knowledge_base.md` | Design, screen rule and results of the agent's Knowledge component |

---

## 7. Repository Structure

```text
project-root/
├── README.md
├── Makefile
├── pyproject.toml
│
├── docs/
│   ├── system_summary.md          # start here
│   ├── model_status_and_runbook.md
│   ├── feature_engineering.md
│   ├── pipeline_usage.md
│   ├── developer_guide.md
│   ├── user_guide.md
│   ├── design_goal.md
│   ├── dataset_strategy.md
│   ├── project_plan.md
│   └── adr/
│

├── configs/
│   ├── data.yaml
│   ├── features.yaml
│   ├── model.yaml
│   ├── agent.yaml
│   └── guardrails.yaml
│
├── data_contracts/
│   └── schemas.py
│
├── src/
│   ├── ingest/
│   ├── preprocess/
│   ├── features/
│   ├── labels/
│   ├── models/
│   ├── agent/
│   ├── guardrails/
│   ├── reliability/
│   ├── simulator/                 # fleet simulator, chaos; replay.py = the Q3 replay engine
│   ├── reporting/
│   ├── api/
│   └── dashboards/                # ops dashboard; demo/ = the Q3 replay app
│
├── pipelines/                     # one script per stage; each is a make target
│   ├── download_backblaze.py
│   ├── ingest_backblaze.py / ingest_synthetic_stub.py
│   ├── build_silver.py
│   ├── build_gold_features.py
│   ├── build_labels.py
│   ├── train_model.py
│   ├── experiment_model.py
│   ├── evaluate_frozen.py         # single-shot scoring of a sealed split
│   ├── score_fleet.py
│   ├── build_sequences.py / train_lstm.py   # optional LSTM branch
│   ├── train_sequence_model.py    # LSTM evaluated like the tree model (make train-sequence)
│   ├── generate_performance_plots.py / generate_final_report.py
│   ├── run_api.py
│   ├── score_replay_days.py / replay_quarter.py   # the Q3 replay demo (make demo-q3)
│   └── spike_duckdb_extract.py    # measurement spike, not a pipeline
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── golden/
│   ├── property/
│   ├── chaos/
│   └── smoke/
│
├── data/
│   ├── raw/
│   ├── bronze/
│   ├── silver/
│   ├── gold/
│   ├── synthetic/
│   └── audit/
│
├── mlflow/
├── notebooks/
└── scripts/
```

---

## 8. Technology Stack

| Area | Technology |
|---|---|
| Agent orchestration | LangGraph |
| Checkpointing | SQLite / LangGraph saver |
| Fleet-state cache | Guardrail counters in SQLite by default (`data/audit/guardrail_state.sqlite`, shared by processes on one host, kept across restarts); Redis optional for several hosts (`configs/guardrails.yaml` `operational_state.backend`) |
| DataFrame processing | Polars |
| SQL engine | DuckDB |
| Columnar I/O | PyArrow |
| Storage format | Parquet + ZSTD |
| ML models | XGBoost / LightGBM |
| Optional sequence model | PyTorch LSTM |
| Experiment tracking | MLflow |
| API | FastAPI |
| Dashboard | Streamlit |
| Testing | pytest, Hypothesis, optional Locust |
| Logging | structlog |
| Optional tracing | OpenTelemetry |

---

## 9. Datasets

### Backblaze Hard Drive Stats

Primary training dataset.

- Millions of drive-days.
- Daily SMART attributes.
- Drive model, serial number, capacity.
- Failure indicators.

Used for:

- model training;
- feature engineering;
- threshold tuning;
- failure-trajectory learning.

### SMART-Z (descoped)

The plan used SMART-Z as an external cross-vendor validation set. It was never
obtained and was removed from the pipeline on 2026-12-03, so cross-dataset
evaluation is out of scope (`docs/adr/0006-descope-smartz-and-cross-dataset-evaluation.md`).

### Synthetic / Chaos Dataset

Generated dataset for stress-testing.

Used for:

- guardrail testing;
- chaos injection;
- missing telemetry scenarios;
- multi-drive failure cascades;
- compensating-action validation.

---

## 10. Data Pipeline

The data pipeline follows a layered architecture.

```text
raw/
  Immutable source files

bronze/
  Parsed source data with minimal transformation

silver/
  Canonical schema, harmonized SMART attributes,
  telemetry-gap flags, survivorship filtering

gold/
  ML-ready features, labels, splits,
  optional LSTM sequence tensors

audit/
  Dataset versions, feature registry,
  data quality reports, decision records
```

All large datasets are stored as:

```text
Parquet + ZSTD compression
```

---

## 11. Feature Engineering Strategy

The project uses trajectory-based features instead of raw daily SMART values.

### Feature Families

| Feature Family | Examples |
|---|---|
| Time-window aggregates | 7/14/30-day mean, median, min, max, std |
| Derivatives | 7-day delta, 30-day delta, slope, acceleration |
| Event counts | Positive-day counts, spike counts, zero-to-non-zero flags |
| Missingness / staleness | Days since last telemetry, gap counts, stale flags |
| Cross-vendor harmonization | Normalized SMART values, model-family z-scores |
| Lifecycle context | Drive age, age², capacity, power-on hours |
| Sequence tensors | Last 30 days × top SMART attributes for LSTM |

### Example Features

```text
reallocated_sector_count_30d_slope
current_pending_sector_count_7d_delta
offline_uncorrectable_zero_to_nonzero_7d
command_timeout_event_count_14d
drive_age_days
telemetry_coverage_30d
```

---

## 12. Getting Started

### Prerequisites

- Python 3.11+
- Make
- Redis, optional for live agent state
- Git LFS or external storage if datasets are large

### Clone the Repository

```bash
git clone https://github.com/your-username/disk-failure-self-healing-agent.git
cd disk-failure-self-healing-agent
```

### Install Dependencies

Using `uv`:

```bash
uv sync
```

Or using Poetry:

```bash
poetry install
```

Or using pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Configure Before Running

Everything the code reads lives in `configs/*.yaml` - there are no
hardcoded fallbacks for the settings below, so review these before your
first real run. Full reference: `docs/developer_guide.md` §4. Nothing
here needs to change to run `make smoke`, `make agent-demo`, or the
synthetic-data walkthrough (§14) - only real-data / production settings.

| File | Setting | When you must set it |
|---|---|---|
| `configs/data.yaml` | `download.backblaze.quarters` (or `start_quarter`/`end_quarter`) | Before `make download-backblaze` - empty by default, nothing downloads until you configure a time period |
| `configs/data.yaml` | `sources.backblaze.start_date` / `end_date` | Optional - restricts which already-downloaded raw CSVs `make ingest-backblaze` processes (and therefore how much data `make build-silver` has to handle in one run), independent of which quarters you've downloaded. Unset (default) ingests everything downloaded |
| `configs/model.yaml` | `splits.train_end` / `validation_end` / `test_end` | Before `make train` against real data whose date range doesn't overlap the defaults - an empty split raises a clear error naming which one. The synthetic stub (§14) derives its own date range from these same values, so it stays correct automatically if you change them |
| `configs/model.yaml` | `primary_horizon_days` | The label horizon `make train`, `make score-fleet` and the agent use. 30 days by default; `test_end` must be at least this many days before the last date in the data |
| `configs/model.yaml` | `splits.purge_label_window` / `validation_after_train_only` | Both default to `true` in the code and are `true` in the shipped config since 2026-11-10 (training stops one horizon before `train_end`, and validation holds only later dates). They were `false` while validation was a drive holdout over the training dates. See `docs/model_status_and_runbook.md` sections 4.4, 1.1.8 and 1.1.9, and `docs/dataset_strategy.md` section 9.5 |
| `configs/model.yaml` | `splits.test_embargo_days` / `feature_stats_end` / `strict_separation` | Strict separation of train, validation and test. Each defaults to the old behaviour when absent, and the shipped config sets all three (30 / `2026-04-21` / `true`): no test row within the embargo after `validation_end`, feature statistics that stop at the train boundary, and `make train` failing before any work if a check fails (which also refuses the 44- and 60-day horizons). `make check-splits` reports what a setting would break. See `docs/dataset_strategy.md` section 9.5 and `docs/model_status_and_runbook.md` sections 1.1.8 and 1.1.9 |
| `configs/model.yaml` | `splits.sealed_start` | Dates from here on are labelled `split=sealed` and read by no training, validation or test step - only by `make evaluate-frozen`, once. Set it (or `null` it) to match your own data period |
| `configs/model.yaml` | `serving.pinned` | The `frozen_runs/` folder scoring and the agent serve (`src/models/pinned.py`). `null` (shipped): the latest 30-day MLflow run, with a warning. Must be set before the fresh test is pre-registered (ADR 0008) |
| `configs/model.yaml` | `fresh_test` | The pre-registered Q4 2026 test: rows from `start` (2026-10-01) are labelled `split=fresh`, read only by `make evaluate-frozen --split fresh`, once, against the committed manifest (runbook 8.1) |
| `configs/model.yaml` | `model.two_stage.enabled` | Second-stage model that re-ranks the first model's highest-scoring drive-days; `true` by default |
| `configs/model.yaml` | `model.type` (`lightgbm` \| `xgboost`) | Only if you want XGBoost instead of the LightGBM default |
| `configs/model.yaml` | `mlflow.tracking_uri` / `experiment_name` | Only if you want runs logged somewhere other than the local `sqlite:///mlflow/mlflow.db` default |
| `configs/model.yaml` | `hyperparameter_search.enabled` / `smote_comparison.enabled` | Optional - both default to `false` so `make train` stays fast and deterministic |
| `configs/model.yaml` | `threshold.cost_model` (`failure_cost`, `action_cost`, `p_save` per tier) | Before judging or adopting cost-based tiers (`threshold.tier_rule: cost`) - all null by default, which keeps the placeholder `action_cost_ratio`; `make chrono-cost-tiers` shows what the current tiers assume (runbook 1.9, ADR 0005) |
| `configs/agent.yaml` | `action_thresholds`, `human_review.*_sla_hours` | Only to change the default risk-tier cutoffs / SLA clock before a real deployment |
| `configs/agent.yaml` | `sweep.*` | What the sweep job reads and writes: labels path, knowledge store, drift windows, `allow_test_outcomes` (false: nothing on or after the first test day is read) |
| `configs/guardrails.yaml` | `operational_state.backend` (`sqlite` \| `redis` \| `in_memory`), `sqlite_path`, `redis_url`, `drain_lease_hours` | Where the drain and rate-limit counters live. `sqlite` (default) is shared by every process on the host and survives restarts; `redis` shares them across hosts. Batch runs and the replay demo keep their own in-memory counters |
| `configs/features.yaml` | `sequences.*` | Only if using the optional LSTM branch (`make build-sequences` / `train-lstm`) |
| `configs/model.yaml` | `sequence_model.*` | Only for `make train-sequence`: window length, attributes, network size, learning rate, training-row cap |

Every `pipelines/*.py` script and CLI flag that reads one of these prints
a clear, actionable error if something required is missing - none of
them silently fall back to guessed values.

`configs/data.yaml`'s `resource_limits.max_memory_gb` (default `20`) is
worth knowing about too, though it needs no action: every pipeline and
service process applies it as a hard OS-level memory cap at startup
(`docs/developer_guide.md` §5.10), so a run against a much larger fleet
than the configured RAM can handle fails fast with an aborted process
instead of swapping the host to a crawl. Raise it (or set it to `null`
to disable)
if your real dataset needs more headroom.

Alongside it, `resource_limits.feature_batch_target_rows` (default
`2000000`) sets how many rows `make build-features` processes at a time.
The gold feature table is ~196 columns (~10GB for one month of real
Backblaze data), so it is built in batches of whole drives and written
to Parquet one batch at a time - peak memory follows this batch size,
not the size of your dataset. Batching is on whole drives and so does
not change the resulting features; lower it if `build-features` still
hits the memory cap.

### Run Tests

```bash
make lint
make test
```

Or manually:

```bash
ruff check .
pytest
```

---

## 13. Common Make Targets

The project uses a `Makefile` for reproducible pipeline execution.

| Command | Purpose |
|---|---|
| `make install` | Install runtime + dev dependencies (`uv sync --extra dev`) |
| `make lint` | Run ruff + mypy |
| `make format` | Auto-format and fix lint issues |
| `make test` | Run the full test suite (unit + integration + chaos + golden + property + smoke) |
| `make test-unit` / `test-integration` / `test-chaos` / `test-golden` / `test-property` / `smoke` | Run one test layer only |
| `make coverage` | Run the suite under pytest-cov; writes `htmlcov/index.html` |
| `make ci` | `lint` + `test` - what CI runs |
| `make clean` | Remove caches (never data or runtime state) |
| `make clean-data` | Remove regenerated pipeline outputs, preserving `.gitkeep` placeholders (never raw source data) |
| `make download-backblaze` | Configurable raw-data download - see §14 |
| `make ingest-backblaze` | Ingest Backblaze raw data into Bronze |
| `make ingest-synthetic-stub` | Land the synthetic placeholder dataset into Bronze |
| `make build-silver` | Build canonical Silver telemetry |
| `make build-features` | Build Gold trajectory features |
| `make build-labels` | Build failure labels and splits |
| `make train` | Train the model, choose thresholds and action tiers, write the evaluation report and model card, log to MLflow. The second-stage model is on by default (`model.two_stage.enabled`); `--horizon-days N` and `--keep-work-dir` are described in `docs/pipeline_usage.md`. SHAP is off by default (`diagnostics.shap_enabled`) |
| `make experiment-model` / `full-experiment` / `clean-kept` | Compare modelling variants on a kept training run (`docs/pipeline_usage.md`) |
| `make full-pipeline` | Ingest through plots, including the model experiment |
| `make build-sequences` / `train-lstm` | Optional LSTM comparison branch (`train-lstm` needs `uv sync --extra torch`) |
| `make train-sequence` | LSTM over each drive's raw 30-day history, evaluated like `make train` so the two compare directly. Needs `uv sync --extra dev --extra torch`; options in `docs/pipeline_usage.md`. Result: a small recall gain only when blended with LightGBM (runbook 5.9 to 5.12) |
| `make score-fleet` | Batch-score the current fleet with the latest trained model |
| `make evaluate-frozen` | Score one sealed or external split, once, against a frozen training run: `ARGS="--run-id <id> --split sealed"`, or the pre-registered fresh period: `ARGS="--split fresh --period q4_2026 --frame F"` (ADR 0008; runbook 8.1). Refuses a second evaluation of the same split and run |
| `make plots` | Render performance plots (calibration, ROC curves, feature importance, failures by drive family, class imbalance; SHAP when enabled) to `data/audit/plots/` |
| `make final-report` | Aggregate chaos/latency/model reports, the goal status and the plots into a final evaluation report |
| `make agent-demo` | Run a minimal LangGraph agent demo |
| `make agent-fleet` | Run the MAPE-K loop on the real gold features and the trained model with a simulated executor: `ARGS="--start-date ... --end-date ... --cycles N"`. Exercises the loop; its `--score` figures look ahead and are not quotable (ADR 0003). Its report's `timing` block measures loop cycle time |
| `make cycle-time-validation` | Loop cycle time on the 2026-06-16 validation fleet: snapshot refresh plus one cycle against the 300 s target (`data/audit/cycle_time_validation_h30.json`; runbook 2.3) |
| `make benchmark-cycle-time` | The cycle alone on a synthetic 355,000-drive fleet (opt-in benchmark) |
| `make trust-validation` | Trust-score separation on nine validation dates: decisions per class and the provisional score's AUROC for correct against unnecessary actions (`data/audit/trust_separation_validation_h30/`; runbook 2.3) |
| `make agent-pit` | Measure the flagging policy at fixed dates: precision and recall per tier with drive-cluster bootstrap intervals, and one look against two. The source of any policy figure you intend to quote. Test-window data, recorded in the access log |
| `make family-calibration` | Fit per-family recalibration on validation-window snapshots and judge it on the test snapshots (runbook 4.10). Built for the quarter-aligned split (`train_end` 2026-02-14); under the current chronological split it refuses to run, because its validation dates are training rows (`scripts/require_split_design.py`) |
| `make dashboard` | Launch Streamlit dashboard |
| `make demo-q3` / `make demo-q3-app` | The Q3 2026 replay demo: the agent run day by day on real failures, played back in a Streamlit app with a live mode and model performance (docs/demo_q3_replay.md) |
| `make api` | Launch FastAPI approval service |
| `make sweep` | One pass of the sweep job: expire overdue reviews, retry failed resumes, resolve final trust scores, prune guardrail leases, drift report for a new day. Run it on a timer (`deploy/systemd/`, `deploy/cron/`) |

Full details on every target: `docs/developer_guide.md` §3.1. For a
step-by-step walkthrough of running all of this end-to-end - with
synthetic data (fast, offline) or real Backblaze data - see
**§14** below, or `docs/developer_guide.md` §12.1.

Example:

```bash
make ingest-backblaze
make build-silver
make build-features
make build-labels
make train
```

---

## 14. End-to-End Testing: Synthetic Data vs. Real Data

Full details and verified command output: `docs/developer_guide.md` §12.1.
Two ways to exercise the whole system, from raw data to a decision.

### A. Synthetic data (fast, offline, no download)

Agent/API loop only, no data pipeline needed:

```bash
make smoke        # one real MAPE-K cycle + every documented API endpoint, in-memory
make agent-demo   # one real MAPE-K cycle against a hardcoded 2-drive fleet, printed live
```

Full data pipeline, bronze through a real trained model - this genuinely
completes end-to-end:

```bash
make ingest-synthetic-stub   # 15 drives spanning configs/model.yaml's splits -> data/bronze/synthetic/
make build-silver
make build-features
make build-labels
make train           # trains, tunes threshold, logs to MLflow, writes a model card
make score-fleet     # batch-scores the current fleet -> data/audit/predictions/
make plots           # renders calibration/SHAP/imbalance plots -> data/audit/plots/
```

The synthetic stub reads `configs/model.yaml`'s own `train_end`/
`validation_end`/`test_end` and generates real degrading failure
trajectories spread across all three, so every split has both real
failures and healthy drives to learn from - this stays correct even if
you change those dates. Expect a suspiciously perfect AUPRC (~1.0) - the
trajectories are noise-free by design, so this confirms the pipeline
plumbing works, not that the model is good. Clean up with `make
clean-data` between runs.

### B. Real data (Backblaze)

```bash
# configs/data.yaml -> download.backblaze.quarters: ["Q1_2025"]  (start with ONE)
make download-backblaze
make ingest-backblaze
make build-silver
make build-features
make build-labels
make train          # trains, tunes threshold, logs to MLflow, writes a model card
make score-fleet    # batch-scores the current fleet -> data/audit/predictions/
make plots          # renders calibration/SHAP/imbalance plots -> data/audit/plots/
```

**Disk space warning:** one Backblaze quarterly archive is ~1-1.5GB
compressed and expands to several GB of CSV. Check `df -h` before
configuring more than one or two quarters.

`make score-fleet`'s output is a standalone batch report. `make agent-demo`
and `make api` still run against a hardcoded two-drive demo fleet (see
`docs/developer_guide.md` §5.8 for why), though they now read the trained
model's tier thresholds. To run the loop on the real fleet and the trained
model - with a simulated executor - use `make agent-fleet`; to measure what
the policy achieves, use `make agent-pit` (`docs/developer_guide.md` §6.5).

---

## 15. ML Workflow

The ML workflow is:

```text
Backblaze data
    ↓
Bronze ingestion
    ↓
Silver harmonization
    ↓
Gold feature engineering
    ↓
Labeling and temporal splitting
    ↓
Model training with XGBoost / LightGBM
    ↓
Precision-first threshold tuning
    ↓
MLflow model registry
    ↓
Agent Analyze node
```

### Primary Evaluation Metric

```text
AUPRC - Area Under the Precision-Recall Curve
```

### Target Operating Point

The original target was precision ≥ 95% at recall 35–50%, per drive. It was
later 90% precision at ≥ 10% recall, and since 2026-11-10 **68% precision at
≥ 10% recall on the stacked cascade** (Stage 1 LightGBM; Stage 2 LightGBM + Cox) (`configs/model.yaml`
`threshold`). **None is met on the test set** (drive-holdout split: stack 64.9% at 11.6%, shipped two-stage 59.0% at 12.5%; chronological split of 2026-11-10: stack 55.4% at 16.2%, two-stage 59.9% at 13.3%).

### Measured Result (Backblaze, 30-day horizon, per drive, test)

**Current model (2026-11-10):** the chronological split run, trained on rows 2026-01-01 to 04-20, validated on
05-21 to 06-16 and tested on 07-17 to 08-31, with a 30-day gap at each boundary: **59.9% precision at 13.3%
recall** (95% CI 52.5-66.3%), 115 of 864 failing drives caught with 77 false alarms; the warn tier catches
65.2% at 10.8% precision and cordon 56.1% at 18.1%. The stack of LightGBM and Cox Stage 2 models gives 55.4% at
16.2% (mean of 3 seeds). The 68% goal is not met, on validation (51.5% at 10.2% recall) or on test. Frozen run
`6ea7a5bc` (`frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/`; the stack as
`frozen_runs/stack_chrono_h30_seed{0,1,2}/`); the runbook section 1.1.9 holds the full results.

**Previous model (2026-11-06):** the drive-holdout run, trained on Q1+Q2 2026 and tested on Q3 2026, a
quarter it never saw: **59.0% precision at 12.5% recall** (95% CI 52.3-65.5%),
138 of 1,105 failing drives caught with 96 false alarms; the warn tier catches
60.9% at 17.3% precision. Frozen run `c459046e`
(`frozen_runs/c459046e4f1645169151e7be25ff064d/`); the runbook section 1.1.4
and `docs/q3_horizon_and_cascade_run.md` hold the full results, including the
44- and 60-day horizons (no better than 30 days once the base rate is removed)
and the survival Stage 2 comparison (no gain).

From the previous model of record, a frozen run retired on
2026-11-06 (its artifacts are not available to this repository; the 2026-04/05
window, Q2 2026 as test):

| Operating point | Precision on the real fleet (0.18% of drives fail) | Same alerts, test set with 15% failing |
|---|---|---|
| 8.7% of failing drives caught (primary threshold) | **48.6%**, 95% CI [38.9%, 58.2%] | 99.0% |
| 20.3% caught | 39.7% | - |
| 33.3% caught | 29.5% | - |

Precision depends on how rare failures are in the test set; the last column
restates the measured catch rate and false-alarm rate for a test set like
those most published results use. An alerted drive is about 277 times more
likely to fail than a random one, and fewer than 1 healthy drive in 6,000 is
alerted. The interval is a bootstrap over whole drives.

A fix to a safety-relevant bug sits behind this run: `feature_confidence`
was structurally unreachable fleet-wide before it (0% of drive-days cleared
the 0.80 floor `FEATURE_CONFIDENCE` enforces, so no migrate or drain was ever
reachable, however confident the model was). Both causes are fixed (86.1%
cleared the floor on that build, 92.8% on the 2026-11-10 build); see §24 and `docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md`.

Full results - including the per-tier breakdown, the drive counts and the
warning lead time, which come from the run immediately before the freeze -
plus the twenty-four approaches tried and the limitations:
`docs/report.md` (Section 11), `docs/system_summary.md` and `docs/model_status_and_runbook.md`.

---

## 16. Autonomous Agent Workflow

The agent uses a MAPE-K loop:

```text
Monitor
    ↓
Analyze
    ↓
Plan
    ↓
Guardrail Engine
    ↓
Execute or Human Review
    ↓
Validate
    ↓
Checkpoint + Audit
    ↓
Return to Monitor
```

### Action Tiers

| Tier | Trigger | Operational Effect |
|---|---|---|
| Monitor | Low or uncertain risk | No action |
| Warn | Medium risk | Dashboard alert |
| Cordon | High risk | Stop new workload placement |
| Migrate | High risk + guardrails pass | Proactively move data/workload |
| Drain | Very high risk + guardrails pass | Remove drive/node from service |
| Human Review | Blocked or uncertain critical action | Requires approval/rejection |

---

## 17. Guardrails

Guardrails are mandatory policy checks between prediction and execution.

### Example Hard Guardrails

- Never drain the last healthy node in a failure domain.
- Maintain replication quorum.
- Enforce maximum concurrent drains.
- Block destructive actions when telemetry is stale.
- Block destructive actions when feature confidence is low.

### Example Soft Guardrails

- Avoid migration during high I/O periods.
- Respect maintenance windows.
- Enforce action rate limits.

### Conflict Resolution

```text
Safety > Operational > Efficiency
```

If rules conflict, the most restrictive rule wins.

---

## 18. Reliability Checker and Trust Score

The Reliability Checker audits every autonomous decision.

### Reliability Checks

| Check | Meaning |
|---|---|
| Correctness | Was the prediction ultimately true? |
| Necessity | Was the action actually needed? |
| Safety | Did the action avoid data loss and quorum violations? |
| Timeliness | Was the action completed early enough? |
| Guardrail compliance | Were hard and soft rules respected? |

### Trust Score Formula

```text
BaseScore =
    0.40 × Correctness
  + 0.30 × Timeliness
  + 0.30 × Necessity

TrustScore =
    BaseScore
  × SafetyMultiplier
  × GuardrailMultiplier
```

Veto semantics:

```text
Safety violation            → TrustScore = 0
Hard guardrail violation    → TrustScore = 0
Soft guardrail violation    → TrustScore × 0.5
```

The provisional score (at decision time) stands in the model's p_fail for
correctness, necessity and timeliness; the final score is computed once the
30-day outcome is known (`make sweep` resolves it on a schedule).

**Measured separation (2026-12-03, `make trust-validation`, runbook 2.3).** On
26,924 decisions over nine validation dates, the provisional score ranks
correct actions above unnecessary ones at AUROC 0.682 (95% CI 0.646 to 0.715,
drives resampled), exactly as p_fail does: with no guardrail or safety check
intervening, its multipliers are 1 and it is p_fail. It adds information only
when a check fires; the 119 decisions a hard guardrail blocked were all on
drives that stayed healthy. The final score separates by construction.

---

## 19. Dashboards

The project includes Streamlit dashboards for:

- fleet health;
- at-risk drives;
- predicted failures by horizon;
- trust-score trends;
- guardrail compliance;
- human approval queue;
- audit trail;
- compensating actions;
- model drift indicators.

Launch dashboard:

```bash
make dashboard
```

Or manually:

```bash
streamlit run src/dashboards/app.py
```

### Q3 2026 replay demo

A separate Streamlit app replays the whole of Q3 2026 (1 July – 30 September) one day at a
time. The frozen model scores every reporting drive each day; the real agent and guardrails
act on a simulated fleet laid out the way Backblaze racks it (data center, vault, pod); and
every real failure lands on its recorded date as prevented, failed after a warning, or
unplanned. The execution is simulated and the costs are assumptions you can change in the app.

| Page | What it shows |
|---|---|
| **Q3 replay** | The presentation, on one screen: a playing clock, KPIs, a fleet map with one pixel per drive (pause and hover a drive for its risk score), a model panel (what the frozen scorer predicts, what it learned from, how it decides, the features it leans on), the agent's decisions as they happen, cost, failure and model-risk charts, story steps, drive spotlights, and a closing "quarter in review" |
| **Live agent** | The same engine stepped one day per click, with you approving or declining what the guardrails stop |
| **Under the hood** | The replay in numbers, the guardrail rules, the caveats |

Over the quarter, at the default cost assumptions: 421 of 1,003 real failures (42%) prevented,
with about 13 days' warning on average; 2,747 false alarms, all paid for; net savings of
\$1,165,165 against replacing drives after they fail. The agent comes out ahead whenever an
unplanned failure costs more than about \$925. Actions in September whose 30-day outcome is
not known yet (817) count as neither hits nor false alarms. This quarter was examined during
development, so the replay demonstrates the system rather than adding evidence; the clean
test is Q4 2026.

```bash
make demo-q3        # once: score every day of the quarter, then record the replay
make demo-q3-app    # the app, on http://localhost:8501
```

**Giving the demo** (about ten minutes, details in `docs/demo_q3_replay.md`, "How to give the
replay demo"):

1. The day before, run `make demo-q3`. Start the app a few minutes early and open the page
   once so the replay is loaded. Share the browser tab, full screen.
2. Open on 1 July: the fleet map, 2,028 risky drives, capacity for 120 actions a day.
3. Press **Next step** to move through the story moments: the first guardrail stop, the
   first prevented failure, the backlog cleared, an honest false alarm (open "How the savings
   are calculated" and move the failure-cost slider to show break-even), a failure spotted 30
   days early (**Open spotlight**).
4. Switch to 8× and press **Next step** once more: playback runs to 30 September and the
   quarter in review opens.
5. Take questions on **Under the hood**. Turn on "Show precision / recall" in the sidebar
   only if model accuracy comes up (it is off by default, `configs/demo.yaml`
   `ui.show_model_performance`).

---

## 20. FastAPI Approval Service

The FastAPI service exposes endpoints for human oversight and audit.

Example endpoints:

```text
POST /api/v1/agent/run-cycle
GET  /api/v1/fleet/state
GET  /api/v1/predictions/latest
GET  /api/v1/actions/pending
POST /api/v1/actions/{action_id}/approve
POST /api/v1/actions/{action_id}/reject
POST /api/v1/actions/{action_id}/retry-resume
GET  /api/v1/audit/decisions
GET  /api/v1/audit/decisions/export?format=csv|parquet
GET  /api/v1/analytics/failure-rate-by-model-family?horizon_days=N
GET  /api/v1/reliability/trust-trend
GET  /api/v1/guardrails/violations
```

`POST /api/v1/agent/run-cycle` runs one MAPE-K decision cycle; approve/reject
genuinely resume the paused LangGraph thread, not just update a record. The
approval queue, decision trail and guardrail violations are written through
to SQLite, so they survive a restart. Each action is decided once: concurrent
approve/reject calls get one 200 and 409s for the rest, and a resume that fails
returns 502 with the decision kept, finished later by `retry-resume`. There is
no authentication, by decision (ADR 0007, `docs/adr/0007-no-authentication-on-the-approval-api.md`); `make api` listens on
127.0.0.1 only. Read that ADR before exposing it anywhere else.

Launch API:

```bash
make api
```

Or manually:

```bash
uvicorn src.api.main:app --reload
```

---

## 21. Testing Strategy

The project uses a layered testing strategy.

911 tests run in CI, all passing, alongside `ruff` and `mypy`, with the optional PyTorch extra installed
(903 pass and three sequence-model tests skip without it).

| Test layer | Count | Purpose |
|---|---:|---|
| Unit | 874 | Feature logic, labels, model and evaluation code, guardrail rules, trust score, API |
| Integration | 16 | Real LangGraph graphs with the real guardrail engine and simulator; crash-recovery replay; approval and rejection paths |
| Property-based | 10 | Invariants of hysteresis, trust score and calibration accounting, over generated inputs |
| Chaos | 5 | Stale telemetry, correlated multi-drive failure, action timeout, human-review SLA timeout, guardrail latency budget |
| Golden-dataset | 3 | A fixed synthetic dataset, for feature-pipeline regression |
| Smoke | 3 | The real default wiring, end to end, plus every documented API endpoint |

Cross-dataset evaluation is **not** among these: SMART-Z was removed from the
pipeline and a second dataset is out of scope (ADR 0006).

Run tests:

```bash
make test
```

---

## 22. Milestones

| Milestone | Deliverable |
|---|---|
| M0 Bootstrap | Repository, configs, data contracts, golden dataset |
| M1 Data & Features | Ingestion, harmonization, feature pipeline |
| M2 Models + MLOps | Trained models, MLflow, threshold policy |
| M3 LangGraph Core | Cyclic MAPE-K graph, checkpointing, recovery |
| M4 Guardrails | Rule catalog, guardrail engine, test harness |
| M5 Simulation | Fleet simulator, compensating actions, chaos |
| M6 Validation | Reliability checker, trust score, human-in-loop |
| M7 Dashboard | Streamlit dashboards, approval queue |
| M8 Evaluation | Chaos tests, cross-dataset evaluation, final report |

---

## 23. Target Metrics

| Metric | Target |
|---|---:|
| Prediction precision | ≥ 95% originally, later ≥ 90%, now ≥ 68% on the stacked cascade (not met: 59.9% at the primary threshold, 95% CI [52.5%, 66.3%], current model `6ea7a5bc` on 2026-07-17 to 08-31; the stack 55.4%, 3-seed mean; see §15) |
| Prediction recall | 35–50% originally, later ≥ 10% (13.3% at the primary threshold; the stack 16.2%) |
| Loop cycle time | < 5 minutes (met: 44.0 s snapshot refresh + 7.3 ms p95 cycle on the 354,895-drive validation fleet; runbook 2.3) |
| Guardrail evaluation latency | < 500 ms |
| Trust-score separation | Clear (measured, weak: the provisional score's AUROC for correct against unnecessary actions is 0.682, 95% CI [0.646, 0.715], on 26,924 validation decisions, the same as p_fail's; runbook 2.3) |
| Hard-guardrail compliance | 100% |
| Soft-guardrail compliance | ≥ 95% |
| False-positive action rate | < 5% |
| False-negative action rate | < 2% |
| Data-loss events in simulation | 0 |
| Quorum violations in simulation | 0 |
| Duplicate actions after crash recovery | 0 |

---

## 24. Safety and Limitations

This project is a MVP and is simulation-first.

It does **not** currently include:

- direct control of physical production hardware;
- full distributed storage engine implementation;
- multi-tenant production deployment;
- real-time kernel-level telemetry collection;
- fully autonomous production operation without supervision.

The system is evaluated in a simulated operational environment with guardrails, human oversight, and auditability.

Known gaps worth knowing before you rely on any of it:

- A safety floor (`feature_confidence >= 0.80`, required for any migrate or
  drain) was unreachable fleet-wide until 2026-10-09: two multiplicative
  bugs each capped it below 0.80 regardless of the model's own confidence.
  Fixed; see §15 and `docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md`.
- The second-stage model's precision gain is not a confirmed result - a
  direct paired significance test disagrees between two runs on whether the
  gap excludes 0. It stays the default on a weaker, five-seed repeat instead.
- The agent runs on the real fleet and trained model only in simulation
  (`make agent-fleet`); the API and `make agent-demo` still use a hardcoded
  demonstration fleet. All three now read the trained tier thresholds rather
  than the hand-picked cutoffs. The policy's measured precision is 23.4% at
  29.3% recall for cordon and above, and no mechanism in the loop raises it
  (`docs/adr/0003-point-in-time-evaluation-and-the-limits-of-the-loop.md`).
- In that default wiring, the two fleet-topology guardrails ("never the last
  healthy node", "keep quorum") receive no node or replication state, and
  their defaults are permissive, so they cannot fire. Wire real topology data
  in before enabling DRAIN anywhere but a demo.
- The FastAPI service has no authentication (deliberate, ADR 0007; it listens
  on localhost), no rate limiting and no health endpoint. Reviews past their
  SLA expire only when the sweep job runs (`make sweep`; install a timer from
  `deploy/`).
- Only Backblaze data is used (SMART-Z was descoped, ADR 0006), and the
  sealed quarter (Q3 2026) was used as a test set, not scored once against a
  frozen run, so cross-vendor stability is unmeasured and across-time stability
  rests on one further period (the LightGBM two-stage model held up on Q3).
  The Q4 2026 test is prepared, not run: the served model must first be pinned
  (`serving.pinned`, unset until chosen) and pre-registered (ADR 0008;
  runbook 8.1).
- The provisional trust score is p_fail unless a check fires, so it does not
  tell a good action from a bad one any better than the model does (AUROC
  0.682 on validation decisions, §18).

The full list, with the reasoning behind each, is in
`docs/developer_guide.md` §13.

---

## 25. References

1. Google Cloud Blog: Seagate & Google predict HDD failures with ML
2. Wei et al., SMART-Z dataset, Scientific Data 2025
3. Backblaze Hard Drive Test Data
4. Lu et al., Making Disk Failure Predictions SMARTer!, USENIX FAST 2020
5. LangGraph Documentation
6. Kephart & Chess, The Vision of Autonomic Computing, 2003
7. Chen & Guestrin, XGBoost, KDD 2016
8. Chawla et al., SMOTE, 2002

---

## 26. Final Statement

This project is not only a disk-failure prediction system. It is a **validated autonomy framework**.

The prediction model identifies risk.
The agent plans and executes remediation.
The guardrails prevent unsafe behavior.
The human-review layer handles uncertainty.
The Reliability Checker audits every decision.
The dashboards and audit logs make autonomy inspectable.

The core question this project answers is:

> **Can an autonomous self-healing system be trusted to act, and can we prove that its decisions are correct, safe, necessary, timely, and explainable?**
