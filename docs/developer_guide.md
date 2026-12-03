# Developer Guide

## AI-Based Autonomous System Validation & Reliability Checker
### Predictive Disk-Failure Self-Healing Agent for Server Fleets

**Audience:** engineers reading, extending, or maintaining this codebase.
**Companion documents:** `docs/design_goal.md` (why the system is built this
way), `docs/dataset_strategy.md` (data/feature rules), `docs/project_plan.md`
(phase history). This guide is about the code as it exists today - where
things live, how the pieces fit together, and how to change them safely.
For running the system as an operator rather than modifying it, see
`docs/user_guide.md`.

---

## 1. Highlevel overview

A `FleetSimulator` (or, in production, a real fleet) reports drive state. A
LangGraph **MAPE-K agent** (Monitor → Analyze → Plan → Execute → Validate)
turns that into a p_fail-ranked action proposal. A **guardrail engine**
either lets the proposal through, blocks it (routing to human review), or
leaves it non-destructive. A **reliability checker** scores every decision
(trust score, 0–1, with hard vetoes) and explains it in plain English. A
FastAPI **orchestrator** ties all of this to a persistent approval queue and
audit trail that a Streamlit dashboard renders.

Everything downstream of "predict p_fail" is deliberately swappable: the
agent, guardrails, and reliability checker never call a real ML model or a
real fleet directly - they call whatever `AgentDependencies` you hand them.

---

## 2. Repository layout

```text
configs/            YAML settings, loaded at runtime via src/config.py - not decorative
data_contracts/     Pydantic models shared across every layer (the "wire format")
src/
  ingest/           Bronze landing: Backblaze, synthetic stub, profiling
  preprocess/       Silver harmonization: identifiers, SMART mapping, gaps, maturity, QC
  features/         Gold feature engineering: windows, derivatives, events, confidence, registry
  labels/           Failure-horizon labeling, event classification, splits, imbalance
  models/           Training, threshold tuning, evaluation, action-tier policy
  agent/            The MAPE-K LangGraph: state, nodes, graph, deps, orchestrator
  guardrails/       Rule catalog, engine, context, operational state, agent adapter
  simulator/        Fleet state machine, action execution + compensation, chaos injectors
  reliability/      Trust score, checks, multipliers, audit, batch resolution, drift
  api/              FastAPI approval/audit service + in-memory store
  dashboards/       Streamlit UI
  config.py         Typed loaders over configs/*.yaml
pipelines/          One script per pipeline stage; each is a `make <target>`
tests/
  unit/             One file per src module, mirroring its name
  integration/      Cross-module: agent+guardrails, agent+simulator, agent+API
  chaos/            Full-stack chaos scenarios + guardrail latency benchmark
  golden/           Synthetic golden dataset + regression smoke test
```

If you're looking for a specific behavior, the module names above are literal -
there's no hidden indirection layer. `src/agent/nodes.py` is exactly the
five MAPE-K node functions; `src/guardrails/rules.py` is exactly the rule
catalog from `configs/guardrails.yaml`.

---

## 3. Environment

```bash
make install      # uv sync --extra dev - installs runtime + dev deps into .venv
make lint          # ruff + mypy (both must be clean; both run in CI too)
make test          # full pytest suite
```

Python 3.11+ is declared in `pyproject.toml`; mypy is configured for 3.12
syntax (`[tool.mypy] python_version`) because some dependency stub files
(numpy) require it - this doesn't affect the actual supported runtime
version, only what mypy parses in stub files. The pinned interpreter is 3.12
(`.python-version`), and CI reads that file, so local runs and CI use the same version.

Never invoke `python`, `ruff`, `mypy`, `pytest`, `streamlit`, or `uvicorn`
directly in this repo - always through `uv run` (or a `make` target, which
already does this). The Makefile learned this the hard way twice: every
target used to call these tools bare (silently failing outside an activated
venv), and separately `install` used to run plain `uv sync` without
`--extra dev`, so a fresh clone's very first `make install && make lint`
would fail with "ruff: command not found."

### 3.1 Every `make` target

| Target | What it does |
|---|---|
| `make install` | `uv sync --extra dev` |
| `make lint` | `ruff check .` + `mypy src data_contracts` |
| `make format` | `ruff format .` then `ruff check --fix .` |
| `make test` | Full pytest suite (unit + integration + chaos + golden + property + smoke) |
| `make test-unit` | `tests/unit/` only |
| `make test-integration` | `tests/integration/` only |
| `make test-chaos` | `tests/chaos/` only |
| `make test-golden` / `make data-check` | `tests/golden/` only (same thing, two names) |
| `make test-property` | `tests/property/` only - Hypothesis property-based tests |
| `make smoke` | `tests/smoke/` only - see §12 |
| `make coverage` | Full suite under `pytest-cov`; writes `htmlcov/index.html` |
| `make ci` | `lint` + `test` - exactly what CI runs |
| `make clean` | Removes caches (`__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `htmlcov`, `.coverage`) - never touches data or runtime state |
| `make clean-data` | Removes regenerated pipeline outputs (`data/bronze`, `data/silver`, `data/gold`, `data/audit/*/*`), preserving every `.gitkeep` placeholder - never touches `data/raw/` source data |
| `make download-backblaze` | Configurable raw-data download (§5.0) |
| `make ingest-backblaze` / `ingest-synthetic-stub` | Bronze ingestion (§5) |
| `make build-silver` / `build-features` / `build-labels` | Silver/Gold pipeline stages (§5) |
| `make train` | Trains the model, chooses thresholds and action tiers, writes the evaluation report and model card (§5.12, §5.13). `TRAIN_ARGS` takes `--horizon-days N`, `--two-stage` and `--keep-work-dir`. SHAP only when `diagnostics.shap_enabled` (§5.1) |
| `make experiment-model` | Compares modelling variants on a kept training run (§5.12, §5.13; `docs/pipeline_usage.md`) |
| `make full-experiment` / `clean-kept` / `full-pipeline` | Train with kept arrays then run the experiment; remove kept work directories; ingest through plots |
| `make build-sequences` / `train-lstm` | Optional LSTM comparison branch (§5.7) - `train-lstm` requires `uv sync --extra torch` |
| `make train-sequence` | LSTM over each drive's raw 30-day history, evaluated like `make train` so the two compare directly (§5.7.1); needs the torch extra |
| `make train-merged` | AFT and Cox survival models plus validation-rank blends with the LightGBM, LSTM and TCN scores, compared on identical rows; `MERGED_TAG`, `MERGED_ARGS` (`docs/pipeline_usage.md`, "Merged approach") |
| `make train-all RUN_TAG=<tag>` | `train`, the LSTM, the TCN and `train-merged` in order under one tag (about 2.5 to 3 hours); the individual targets are unchanged |
| `make agent-models` / `merged-tables` | The agent loop once per `train-merged` model with that model's own tiers, and the per-model and agent-loop markdown tables (`src/reporting/merged_tables.py`; `docs/pipeline_usage.md`) |
| `make tune-blend-weights` | Validation-only search of a rank blend's weights, no retraining (`src/models/blend_weights.py`; `docs/pipeline_usage.md`) |
| `make recall-policy` | Daily replay of a recall-first alerting policy (warn net plus nested tiers) over a packed score table (`src/agent/recall_replay.py`; runbook 4.11) |
| `make pack-merged-scores` / `unpack-merged-scores` | Pack a `train-merged` score table into parts under 50 MB for git and rebuild it exactly (`src/models/score_pack.py`) |
| `make score-fleet` | Batch-scores the current fleet with the latest MLflow run for `primary_horizon_days` (and that run's second-stage model and tier thresholds, when it has them); writes `data/audit/predictions/` (§5.8) |
| `make evaluate-frozen` | Scores the sealed split, once, against a frozen run: `ARGS="--run-id <id> --split sealed"`; or the pre-registered fresh period: `ARGS="--split fresh --period q4_2026 --frame F"` (ADR 0008). Writes `data/audit/frozen_evaluations/` and refuses a repeat (§5.14) |
| `make plots` | Renders performance plots (calibration, ROC curves, feature importance, failures by drive family, class imbalance, metric comparison; SHAP when enabled) to `data/audit/plots/` (§5.9) |
| `make final-report` | `pipelines/generate_final_report.py` - aggregates chaos/latency/model reports, the goal status against `configs/model.yaml` and the plot list; runs `make plots` first |
| `make agent-demo` | One MAPE-K cycle against the hardcoded demo fleet (§6) |
| `make agent-fleet` | The MAPE-K loop on the real gold features and trained model, executor simulated (§6.5); the report's `timing` block is the loop cycle time |
| `make cycle-time-validation` | Loop cycle time on the 2026-06-16 validation fleet (runbook 2.3) |
| `make benchmark-cycle-time` | `RUN_BENCHMARKS=1` cycle-time benchmark on a synthetic 355,000-drive fleet (`tests/benchmarks/`) |
| `make trust-validation` | Trust-score separation on validation decisions (`scripts/analyze_trust_separation.py`; runbook 2.3). Refuses any decision whose outcome horizon reaches the test period |
| `make agent-pit` | The flagging policy measured at fixed dates, with drive-cluster intervals (§6.5) |
| `make agent-pit-validation` | The point-in-time baseline on validation drives at the 60-day horizon, four arms, from the frozen stacked scorer (`frozen_runs/stack_h60_seed0`; runbook 1.1.7). Drive-holdout split only: under the current chronological split it refuses to run (`scripts/require_split_design.py`); use `make chrono-pit-validation` |
| `make agent-knowledge` | Builds the 60-day Knowledge store (`scripts/build_agent_knowledge.py build --overwrite`) then runs its self-checks (§6.6). Drive-holdout split only: under the current chronological split it refuses to run; use `make chrono-knowledge` |
| `make pack-knowledge` / `unpack-knowledge` | Pack the store into the tracked gzip under `data/audit/agent_knowledge_h60/`, or restore and verify it (§6.6) |
| `make plot-late-hits` | Late-hit figures for flagged drives; `ARGS="--tier migrate --max-lanes 20"` |
| `make check-splits` | Checks that train, validation and test stay separate under `configs/model.yaml` `splits` (config and label table; `ARGS="--horizon-days N"` for another horizon in `horizons_days`, which is only 30 under the current split). Exits 1 only when `splits.strict_separation` is on (`src/labels/split_checks.py`; `docs/dataset_strategy.md` section 9.5) |
| `make test-looks` | Counts the logged test-split looks by kind (`scripts/report_test_looks.py`; `ARGS=--json`): `selection` looks could influence a model choice and are the count a result is discounted by, `demo` looks only show test data (the Q3 replay; `run_point_in_time.py --demo`, `record_demo_access`), `confirmatory` is a pre-registered fresh-period look (`src/models/access_log.py`) |
| `make chrono-run` | The chronological split run end to end (`scripts/run_chrono_split.sh`): `build-features`, `build-labels`, `check-splits`, the 30-day train, the Stage 2 variants, the three seed freezes, the agent's point-in-time baseline and knowledge store, the figures; one log per step in `data/audit/chrono_logs/` (`CHRONO_LOGS=<dir>`). About 105 minutes. **Replaces `data/gold/`** (runbook 1.1.9) |
| `make chrono-data` / `chrono-train` / `chrono-stack` / `plot-chrono-split` | The steps of `chrono-run` one at a time. `chrono-train` is `make train TRAIN_TAG=chrono_h30` for the 30-day horizon and prints `work_dir_kept`; `chrono-stack CHRONO_WORK_DIR=<that path>` runs the LightGBM, Cox and stack Stage 2 into `CHRONO_OUT` (default `data/audit/stack_chrono_h30`); `plot-chrono-split` draws `docs/figures/chrono_split/` from the saved results and scores nothing |
| `make chrono-cost-tiers` | Lift tiers against cost tiers on the four chronological arms, validation only (`scripts/cost_tier_report.py`; §5.13): the ratios in force, what each lift tier implies, both tier sets on the drive table and the point-in-time snapshots. `COST_ARGS` passes what-if costs. Needs the `chrono-freeze` score tables and the `chrono-pit-validation` observations |
| `make install-hooks` | Points git at `scripts/githooks/` (once per clone). The pre-commit and commit-msg hooks refuse a commit that adds an absolute path |
| `make check-paths` | Runs that absolute-path check by hand on the staged changes, or `RANGE=main..HEAD` |
| `make family-calibration` | Per-family recalibration fitted on validation snapshots, judged on test (§6.5). Built for the quarter-aligned split (`train_end` 2026-02-14); under the current chronological split it refuses to run, because its validation dates are training rows (`scripts/require_split_design.py`) |
| `make dashboard` | Streamlit UI (§10) |
| `make demo-q3` / `make demo-q3-app` | The Q3 2026 replay demo and its Streamlit app (docs/demo_q3_replay.md) |
| `make api` | FastAPI service (§10) |
| `make sweep` | One pass of the sweep job (§10, "The sweep job"); put it on a timer from `deploy/` |

`clean`/`clean-data` are intentionally split: `clean` is always safe to run
without thinking; `clean-data` deletes real (if synthetic-derived) pipeline
output, so it's separate and never invoked by anything else automatically.

---

## 4. The configuration system

**Before your first real run**, see `README.md`'s "Configure Before
Running" table for which `configs/*.yaml` settings need a real value
(e.g. `download.backblaze.quarters`) versus which ones are safe defaults.
Nothing needs to change to run `make smoke`/`make agent-demo`/the
synthetic-data walkthrough (§12.1) - this section is about how config
loading works in code, not what to set.

`src/config.py` defines three dataclasses - `AgentSettings`,
`GuardrailSettings`, `ModelSettings` - each with a `.load()` classmethod that
reads the corresponding `configs/*.yaml` file. This is the **only** correct
way to get a threshold into running code. Do not hardcode a second copy of
`configs/agent.yaml`'s `action_thresholds` somewhere else - that was a real
bug this codebase had until it was fixed (thresholds silently diverging from
the YAML).

```python
from src.config import AgentSettings, GuardrailSettings

settings = AgentSettings.load()
settings.action_thresholds        # {"warn": 0.30, "cordon": 0.60, "migrate": 0.80, "drain": 0.90}
settings.min_confidence_for_destructive_action  # 0.80
```

Functions that need config values (`make_plan_node`, `build_guardrail_evaluator`)
accept them as keyword arguments defaulting to `None`, and resolve from
`.load()` lazily inside the function body - never at import time, and never
as a mutable default argument. This keeps tests able to override individual
values without needing the YAML files present, and keeps a stale config
object from being cached across calls.

`GuardrailSettings.prediction_threshold` is deliberately sourced from
`action_thresholds["migrate"]`, not `["drain"]` - it's the lowest p_fail at
which *any* destructive tier can be proposed, and setting it any tighter
would make `PRED_THRESHOLD` block every legitimate migrate action.

---

## 5. Data pipeline (Phases 1–5)

### 5.0 Configurable raw-data download

`src/ingest/download.py` (`make download-backblaze`,
`pipelines/download_backblaze.py`): Backblaze publishes its quarterly Hard
Drive Stats archives as ZIP files at a stable URL
(`https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_<quarter>.zip`).
**No quarter is ever hardcoded as a real default anywhere in this
codebase** - the time period is entirely up to you, configured either way:

```yaml
# configs/data.yaml
download:
  backblaze:
    quarters: ["Q1_2025", "Q2_2025"]   # an explicit list, or...
    start_quarter: "Q1_2025"           # ...an inclusive range (used only
    end_quarter: "Q4_2025"             # if `quarters` is empty)
```

or per-run without touching the config file:

```bash
make download-backblaze ARGS="--quarters Q1_2025 Q2_2025"
make download-backblaze ARGS="--start-quarter Q1_2025 --end-quarter Q4_2025"
```

`--quarters`/`quarters` always wins over the range if both are given.
`generate_quarter_range`/`parse_quarter`/`format_quarter` implement the
range expansion (e.g. `("Q3_2025", "Q2_2026")` ->
`["Q3_2025", "Q4_2025", "Q1_2026", "Q2_2026"]`), and `resolve_quarters`
is the single place that merges CLI args and config, raising a clear
error if neither a list nor a range is configured, rather than silently
downloading nothing. Downloads are streamed to disk in fixed-size chunks
(never held fully in memory) and are idempotent per quarter - a
`.{quarter}.downloaded` marker file skips a quarter that's already
present, and if the ZIP itself is already on disk (e.g. an extraction
that got interrupted) it's reused rather than re-fetched over the
network. **These are multi-hundred-MB-to-multi-GB downloads that expand
to many GB uncompressed** - make sure you have disk headroom before
running this against more than one or two quarters.

Backblaze is the only data source: SMART-Z was removed from the pipeline
on 2026-12-03 (`docs/adr/0006-descope-smartz-and-cross-dataset-evaluation.md`).

`make ingest-backblaze` has an analogous, independent restriction:
`sources.backblaze.start_date`/`end_date` (or `--start-date`/`--end-date`)
limits which already-downloaded raw CSVs (named `YYYY-MM-DD.csv`) get
ingested, without touching what's on disk in `data/raw/backblaze/`. This
is separate from which quarters you've downloaded - useful for bounding
how much data a single `make build-silver` run has to handle (e.g. while
validating against a small slice before scaling up), or for re-ingesting
just a subset after a schema change. Unset (the default) ingests every
CSV `raw_glob` matches, same as before this option existed:

```yaml
# configs/data.yaml
sources:
  backblaze:
    start_date: "2026-01-01"
    end_date: "2026-01-31"
```

```bash
make ingest-backblaze ARGS="--start-date 2026-01-01 --end-date 2026-01-31"
```

```text
make ingest-backblaze / ingest-synthetic-stub                   → data/bronze/
make build-silver                                               → data/silver/
make build-features                                              → data/gold/features/
make build-labels                                                 → data/gold/labels/
make train                                                        → MLflow run + data/audit/.../model_evaluation_report.json
make build-sequences / train-lstm (optional, §5.7)              → data/gold/sequences/ + lstm_evaluation_report.json
make train-sequence (optional, §5.7.1)                          → sequence_evaluation_report.json + data/tmp/sequence_model/
```

Each stage is a thin `pipelines/*.py` script that reads YAML config, calls
into `src/<stage>/`, and writes Parquet + a JSON report under `data/audit/`.
The actual logic lives in `src/`, is unit-tested independently of the
pipeline scripts, and never touches disk paths directly (paths are passed
in) - so you can call `build_silver(...)`, `compute_labels(...)`, etc. from
a notebook or a different orchestrator without going through `pipelines/`.

**Leakage rules are enforced structurally, not by convention.** Every
rolling/window operation partitions by `drive_id` and orders by `date`
(`src/features/windows.py`, `derivatives.py`, `events.py`); labels only look
forward from `date` to `date + horizon_days` (`src/labels/labeling.py`); an
ambiguous or right-censored outcome produces `label = None`, never a
default `0` (`src/labels/labeling.py::compute_labels_for_horizon`). If
you're adding a new feature or label rule, follow the same
partition-by-drive_id / no-future-data pattern - the golden dataset test
(`tests/golden/`) and leakage-focused unit tests
(`tests/unit/test_labels.py`) are there to catch regressions, but they can't
catch a leakage bug in logic they don't exercise, so add a test alongside
any new rule.

**Gold labels schema validation** (`src/labels/schema_validation.py`,
docs/project_plan.md Phase 1 "Data validation: Pandera with Polars
backend, or native Polars schema checks + pytest"): `pandera` was a
declared but entirely unused dependency - `src/preprocess/
quality_checks.py` already covers the "native Polars checks" half of
that either/or for bronze/silver invariants (null dates, duplicate
drive-day-attribute rows, capacity, failure-date ordering), but nothing
used Pandera itself, and nothing validated the gold label table's schema
at all. `validate_gold_labels` runs a `pandera.polars.DataFrameSchema`
(dtypes, nullability, and `isin` checks for `label`/`split`/
`split_strategy`/`horizon_days`) with `lazy=True`, so a violation raises
`pandera.errors.SchemaErrors` listing every failing check at once, not
just the first. `pipelines/build_labels.py` calls it right before writing
the label Parquet file. Writing this schema caught a real, if harmless,
inconsistency: `compute_labels_for_horizon` built `horizon_days` via
`pl.lit(horizon_days)`, which Polars infers as `Int32` for a bare Python
int, while every other integer column in the table used `Int64` -
`src/labels/labeling.py` now pins it to `Int64` explicitly.

**No external-vendor split.** `pipelines/build_labels.py` runs
`add_chronological_split` → `apply_drive_level_holdout`. The SMART-Z vendor
holdout (`apply_vendor_holdout`, `split=external_smartz`) was removed with
SMART-Z (`docs/adr/0006-descope-smartz-and-cross-dataset-evaluation.md`).

**Cross-vendor SMART harmonization** (`src/preprocess/smart_mapping.py`):
SMART attribute IDs are standardized by spec (ID 5 is always "Reallocated
Sector Count"), but the *column name* a source uses for "the raw value of
attribute 5" can vary by source - Backblaze uses `smart_5_raw`
(`SOURCE_COLUMN_TEMPLATES`, which holds only Backblaze since SMART-Z was
removed). `melt_smart_attributes` melts each `source_dataset` value with its
own template before concatenating, so a frame mixing sources would harmonize
into the same canonical attribute names. A new source adds one template; the
tests inject a second one to keep that path covered.

**Feature Family E - cross-vendor ratios and model-family z-scores**
(`src/features/cross_vendor.py`, `docs/dataset_strategy.md` section 10.5):
`add_attribute_ratios` computes vendor-agnostic ratios
(`pending_to_reallocated_ratio`, `reallocated_per_capacity`,
`uncorrectable_per_power_on_hour`) that normalize away absolute-count
differences in reporting granularity across sources; each ratio is a no-op
unless both of its input columns are present, so it degrades gracefully for
whichever priority SMART attributes a given build actually has.
`add_model_family_zscores` re-expresses each attribute's `{window}d_mean`
rolling feature as a z-score relative to its own `model_family` (not the
whole fleet), because "some drive models naturally report higher error
counts" - a drive that is unremarkable for its model should not look
anomalous just because other models run cleaner. Both are wired into
`pipelines/build_gold_features.py::build_gold_features` right after
`add_lifecycle_features`, and both are registered in
`src/features/registry.py::build_registry` for auditability like every
other feature family.

**Slope is a secant approximation, not least-squares** (`src/features/derivatives.py`):
`slope_W = delta_W / W`. This is a documented, deliberate simplification for
speed; if validation ever shows it matters, replace it with a proper rolling
regression - the function signature won't need to change.

**Real data gap:** the ingestion/silver/gold/label pipelines are fully
implemented and tested against synthetic fixtures, but nobody has run them
against real Backblaze archives in this repo. `make ingest-backblaze`
prints a clear message and exits if `data/raw/backblaze/` is empty. `make train` fails with a clear
`ValueError` (not a cryptic LightGBM stack trace) if the assembled training
frame has zero non-censored rows for the primary horizon; against the
synthetic stub (`src/ingest/synthetic_stub.py`, §12.1) that no longer
happens by default - the stub now spans multiple years with real degrading
failure trajectories, so `make train` genuinely completes end-to-end
offline. The error path itself is still real and still worth knowing about
(e.g. if you narrow `configs/model.yaml`'s split boundaries against a
small real dataset and end up with an empty split).

**Model selection: LightGBM or XGBoost** (`configs/model.yaml`'s
`model.type`, docs/design_goal.md/docs/project_plan.md "ML models: XGBoost
/ LightGBM"): `xgboost` was a declared but entirely unused dependency, and
`model.type` in the config was read nowhere - `pipelines/train_model.py`
always trained LightGBM regardless of what it said. `model.type: xgboost`
now trains via `src/models/xgboost_training.py::train_xgboost`, which
computes `scale_pos_weight = negative_count / positive_count`
(docs/dataset_strategy.md section 15's XGBoost-specific imbalance
mitigation, the counterpart to LightGBM's `is_unbalance`) directly from
the training labels rather than requiring it as a param. Everything
downstream (`predict_proba_positive`, SHAP's `TreeExplainer`, MLflow
logging, the model card) works with either model type; the Optuna search
(§5.5) remains LightGBM-only and raises a clear error if enabled together
with `model.type: xgboost`, rather than silently ignoring the setting.

**Logistic Regression sanity baseline**
(`src/models/logistic_regression_baseline.py`, docs/project_plan.md Phase
6 Model Candidates: "Logistic Regression | Interpretable sanity
baseline"): `pipelines/train_model.py` always trains this alongside the
primary model (never config-gated - it's cheap and central to what a
"sanity baseline" is for) and logs its validation/test AUPRC to MLflow
and the model card. It standardizes features first via a
`StandardScaler` (logistic regression is scale-sensitive, unlike the
tree-based models, and the gold feature columns span very different raw
ranges) and uses `class_weight="balanced"` for the same imbalance the
tree models handle via `is_unbalance`/`scale_pos_weight`. It is never
used for production decisions - its only job is letting a training run
confirm the primary model is actually beating a simple linear one,
instead of assuming so.

**Subsampled SMOTE comparison** (`src/models/smote.py`,
docs/dataset_strategy.md section 15 Imbalance Mitigations #3: "SMOTE may
be used, but only on training data and only if it improves AUPRC...
apply SMOTE only to a stratified training sample; never apply SMOTE to
validation or test data; compare against class weighting; prefer class
weighting if SMOTE does not clearly improve validation performance").
`imbalanced-learn` wasn't even a declared dependency before this.
`apply_smote` stratified-subsamples the training partition (SMOTE's
nearest-neighbor search is the expensive part at scale) and then
oversamples the minority class to parity. Gated by
`configs/model.yaml`'s `smote_comparison.enabled` (default `false`):
when enabled, `pipelines/train_model.py` trains a **second, comparison-
only** model on the SMOTE-resampled data (with class weighting turned
off, since the data is already balanced) and reports both validation
AUPRCs plus a `recommendation` field side by side - it never replaces the
primary (class-weighted) model automatically, matching the docs' explicit
default-to-class-weighting guidance.

### 5.1 Explainability (SHAP)

> **Configurable, off by default.** `make train` only computes SHAP when
> `configs/model.yaml` has `diagnostics.shap_enabled: true`. On real fleet
> data it takes ~30 minutes and can fail SHAP's own additivity check when
> the model has extreme leaf values (seen with a raw score near -10,000,000).
> When disabled, no `shap_feature_importance.json` is written (a stale one
> is deleted), the model card's Explainability section says SHAP was
> skipped, and `make plots` warns that the SHAP report is missing.

`src/models/explainability.py` wraps `shap.TreeExplainer` (exact and fast
for LightGBM) around the trained model:

```python
explainer = build_explainer(model, background)         # background: a sample of training rows
shap_values = compute_shap_values(explainer, x_val)     # (n_rows, n_features)
ranking = global_feature_importance(shap_values, feature_columns)  # sorted, mean |SHAP|
explanation = top_contributing_features(shap_values[i], feature_columns, k=5)  # one row
```

`pipelines/train_model.py` calls this after training: it builds the
explainer from a 100-row random sample of the training split (fast,
representative), computes SHAP values over the validation split, and writes
the top-20 global ranking to both `data/audit/data_quality_reports/
model_evaluation_report.json` (under `shap_global_feature_importance`) and a
standalone `shap_feature_importance.json`, plus logs the latter as an MLflow
artifact. This is the *global* (training-time) explainability story.

**Not yet wired**: `top_contributing_features` (the *per-prediction*
explainer) isn't called anywhere at serving time - the agent's lean-state
design (§6.1) keeps bulk feature vectors out of `AgentState`, so a real
integration would need its own feature-vector lookup path (e.g. keyed by
`drive_id` + `as_of` timestamp against the online feature store described in
`docs/dataset_strategy.md` §20), not a field threaded through the graph.
`data_contracts.schemas.PredictionOutput.top_contributing_features` exists
and is ready to receive this once that lookup path is built.

### 5.2 Model card

`src/models/model_card.py` (docs/project_plan.md Phase 6 Key Task 7 /
Deliverables "Model card"): `build_model_card` assembles model details,
intended use/out-of-scope, training data provenance (feature registry
version, dataset version - see §5.3 below), the threshold policy and
validation/test metrics, the SHAP top-20 global ranking, and known
limitations into one dict; `render_model_card_markdown` renders it to a
human-readable Markdown file. `pipelines/train_model.py` writes both
`data/audit/model_cards/v{model_version}_h{horizon}d.{json,md}` and logs
them as MLflow artifacts on every training run, so a reviewer can read one
file to understand what a specific model version is and is not validated
for, rather than reconstructing that from scattered metrics and params.
`dataset_version` reads `"unversioned"` if `make build-labels` was never
run (no version record exists yet to read back).

### 5.3 Dataset versioning

`src/labels/dataset_version.py` (docs/dataset_strategy.md section 4,
`audit/dataset_versions/`): every `make build-labels` run writes an
immutable, timestamped record - `version_id` (a UTC timestamp), the
feature-registry and model-config versions used, and a `sha256` content
hash + row count + date range + per-split row counts for the gold
features/labels files that went into it - to
`data/audit/dataset_versions/{version_id}.json`. `latest_dataset_version`
reads the most recent one back (`version_id` sorts chronologically);
`pipelines/train_model.py` calls it to stamp the model card with the
dataset version actually used, so "what data trained this model" is
answerable from a file, not from memory of when the pipelines were last
run.

### 5.4 Secondary evaluation metrics

`src/models/evaluation.py` (docs/dataset_strategy.md section 15
"Secondary metrics"), beyond AUPRC and the confusion-matrix-derived
precision/recall:

- **Calibration** (`compute_calibration`): bins predictions into 10
  equal-width buckets over `[0, 1]` and compares each bucket's mean
  predicted probability to its observed fraction of positives.
  `expected_calibration_error` is the bin-count-weighted mean absolute
  gap; `brier_score` is the mean squared error of the raw probabilities.
  Folded into `evaluate_at_threshold`'s return dict under `"calibration"`.
- **Precision at top-K** (`precision_at_k` / `precision_at_k_fractions`):
  out of the K highest-scored drive-days, what fraction actually failed -
  a ranking-quality metric independent of the chosen operating threshold.
  `evaluate_at_threshold` includes it for the top 1%/5%/10% of whatever
  population it's called on.
- **Warning lead time** (`compute_warning_lead_time_days`): for drives
  with a genuine failure event (`event_type` in
  `src/labels/event_types.py::FAILURE_EVENT_TYPES` - `pipelines/
  train_model.py` filters the test split to these before calling), the
  number of days before the actual failure that the score first crossed
  the operating threshold, aggregated as mean/median/min/max plus
  `warning_coverage` (the fraction of failed drives that got any warning
  at all). Reported separately from `evaluate_at_threshold` because it
  needs per-drive-day `days_to_event`/`event_type`, not just
  `(y_true, y_scores)` arrays.

All three are written to `model_evaluation_report.json` and surfaced in
the model card (§5.2).

Three further pieces answer "how much should I trust this number?" rather
than "what is the number?":

- **Calibrated probabilities** (`src/models/calibration.py`). The training
  objective class-weights positives, so a raw score is a ranking, not a
  probability: 0.9 does not mean 90% of such drive-days fail.
  `IsotonicCalibrator` fits a monotone map on the validation split and
  `make train` reports calibrated test metrics beside the raw ones
  (`test_calibrated_*` in MLflow). Because the map is non-decreasing it
  never reorders anything, so **no decision changes** - thresholds and action
  tiers are still chosen on the raw ranking. The fitted knots travel with the
  run in `frozen_spec.json`. Its limit is empirical: above a calibrated 0.5
  the bins hold too few rows to read (`docs/model_status_and_runbook.md`
  section 1.3).
- **Bootstrap intervals** (`src/models/uncertainty.py`).
  `drive_level_bootstrap_ci` resamples whole **drives**, not drive-days, so a
  drive's many near-identical rows move together, matching how
  `drive_level_metrics` counts them; `make train` reports it for the headline
  test operating point. `paired_difference_ci` resamples the same drives for
  two score vectors and returns the interval of the precision *difference*,
  which is how the two-stage gain was judged - comparing two independent
  intervals would hide the shared sampling noise that cancels in a paired
  draw.
- **An append-only log of every test-split computation**
  (`src/models/access_log.py`, `data/audit/test_access_log.jsonl`). Each look
  at test is another comparison, and reporting the best of many inflates the
  apparent result. `record_test_access` writes one line per look, with the
  git SHA, so the number of comparisons is a recorded fact that a reader can
  discount for. `make train` and every `experiment_model` variant call it.

### 5.5 Optuna hyperparameter search

`src/models/hyperparameter_tuning.py` (docs/project_plan.md Phase 6
"Threshold tuning: Use Optuna. Subsample for search. Retrain best
configuration on full training partition."; RAM Practices "Use subsampled
Optuna search."): `optuna` was a declared but entirely unused dependency.
`tune_lightgbm_hyperparameters` runs a `TPESampler` study over a
configurable `search_space` (`{param: [low, high]}`; an all-int range
samples `suggest_int`, otherwise `suggest_float`), training each trial on
a random *subsample* of the training partition and scoring AUPRC on the
*full*, never-subsampled validation split, so the objective reflects real
generalization rather than a subsample artifact. It never retrains on the
full partition itself - `pipelines/train_model.py` does that with the
returned `best_params`, per the doc's explicit "retrain on full partition"
instruction. Gated by `configs/model.yaml`'s `hyperparameter_search.enabled`
(default `false`, so `make train` stays fast/deterministic); when enabled,
the search result (`best_params`, `best_value`, trial count) is written to
`model_evaluation_report.json` and the tuned params are logged to MLflow
under a `tuned_` prefix.

### 5.6 Structured logging

`src/logging_config.py` (docs/design_goal.md / docs/project_plan.md
"Logging / audit: structlog / JSON logs" - "Per-decision rationale,
guardrail status, explainability... query-friendly, append-only"):
`structlog` was a declared but entirely unused dependency - every pipeline
script and `src/agent/demo.py` used plain `print()`, which can't be
filtered, queried, or shipped to a log aggregator as structured events.
`configure_logging(json_output=False)` sets up the process-wide structlog
pipeline (console renderer by default, for interactive `make` runs;
`json_output=True` renders newline-delimited JSON, the audit-friendly
format for a real deployment); `get_logger(__name__)` returns a bound
logger. Every `pipelines/*.py` entry point calls `configure_logging()` at
the top of `main()` and replaces its `print(...)` calls with
`logger.info(event_name, **fields)` / `logger.warning(...)`; so does
`src/agent/demo.py`, and `AgentOrchestrator._handle_result`'s slow-cycle
signal (§6.4) is now `logger.warning("mapek_cycle_exceeded_target", ...)`
instead of a bare print.

### 5.7 Optional LSTM / sequence branch

docs/dataset_strategy.md section 10.7 (Feature Family G) and section 16.2
describe an **optional** deep-learning comparison branch, explicitly
"compared against the tree-based baseline, not assumed to be superior."
It is intentionally kept out of the default install and the primary
training pipeline:

- `src/features/sequences.py` (pure Polars/NumPy, no new dependency):
  `build_sequence_tensors` turns the gold wide-features table into one
  `[time_steps, features]` sequence per drive (its last `time_steps` days
  of the configured attributes, sorted by date; a drive with less history
  is left-padded with zeros rather than dropped, since a young drive is
  exactly the case early signal matters most for). `compute_time_decay_
  weights`/`apply_time_decay_weights` implement the doc's `weight_t =
  exp(-lambda * age_in_days)` formula directly on the tensor, damping
  older days before the sequence ever reaches a model.
  `write_sequence_tensors`/`load_sequence_tensors` persist it as a
  memory-mapped `.npy` file (never a large in-memory array, per the doc's
  storage recommendation) plus a small Parquet/JSON metadata sidecar.
  `make build-sequences` (`pipelines/build_sequences.py`) writes
  `data/gold/sequences/`, configured by `configs/features.yaml`'s
  `sequences:` section.
- `src/models/lstm.py` **requires `uv sync --extra torch`** (`torch` is a
  `pyproject.toml` optional extra, not part of the default install) and
  is never imported by `pipelines/train_model.py` or anything else in the
  default dependency closure - only by its own entry point. `SequenceLSTM`
  is a small `nn.LSTM` + dropout + linear classifier; `train_lstm` uses
  `BCEWithLogitsLoss(pos_weight=...)` for the same class imbalance the
  tree models handle via `is_unbalance`/`scale_pos_weight`.
- `make train-lstm` (`pipelines/train_lstm.py`) joins the sequence
  tensors back to the gold labels for the primary horizon (by
  `drive_id`+`as_of_date`), applies the time-decay weights, trains on the
  `train` split, tunes a threshold and evaluates on `validation`/`test`
  exactly like the primary pipeline, and writes
  `data/audit/data_quality_reports/lstm_evaluation_report.json` with a
  `recommendation` field comparing its test AUPRC against the primary
  model's (`model_evaluation_report.json`, if one exists) - it never
  replaces the primary model.
- `tests/unit/test_lstm.py` guards its `torch` import with
  `pytest.importorskip`, so `make test` (the default dev install) skips
  it cleanly rather than failing; it only actually runs once `torch` is
  installed. `tests/unit/test_sequences.py` has no such guard since
  `src/features/sequences.py` has no torch dependency.

### 5.7.1 The sequence model evaluated like the tree model (`make train-sequence`)

`train-lstm` above cannot be compared with `make train`: it builds one window
per drive at the drive's last observed day, where a failing drive's own label is
censored (so most failing drives drop out), and it scores per drive while the
tree model is scored per drive-day and then reduced to one score per drive. The
sequence model in `pipelines/train_sequence_model.py` is built to be compared:

- `src/features/sequence_windows.py` (numpy and polars only, no torch) holds each
  drive's whole history as one calendar-aligned float16 tensor `[drives, days,
  channels]` (about 4 GB for the 364,674-drive, 273-day fleet) and cuts a
  30-day window ending at any (drive, day) on demand with `gather_windows`.
  Channels per attribute are the log1p value (0 when not reported) and a
  "reported" flag, plus log1p drive age and a "telemetry present" flag, so a
  vendor that does not report an attribute (Seagate-only `smart_187`/`188`)
  differs from a drive that reports zero. Per-channel standardization uses
  training dates only (`fit_normalization`). `build_dense_telemetry` reads the
  gold feature table one Parquet row group at a time.
- `src/models/sequence_net.py` (**requires the torch extra**) is a 2-layer LSTM
  whose final hidden state is joined with a per-drive static vector (vendor
  one-hot, log capacity) and a small MLP head. `train_sequence_net` uses the
  tree model's recipe: positive weight `(n_neg/n_pos) ** model.positive_weight_power`,
  early stopping on validation average precision, best weights restored.
- `pipelines/train_sequence_model.py` takes the same labelled drive-days as
  `make train` (the label table for one horizon, non-null labels, the label
  table's `split`, and `_split_period_predicate` imported from
  `pipelines/train_model.py` so the purge window, validation-after-`train_end`
  and `test_end` rules cannot drift apart). Training uses every positive row and
  random negatives up to `sequence_model.max_train_rows`; validation and test
  are scored in full. Thresholds are chosen on validation only; the report uses
  `drive_level_metrics`, `precision_at_recall_table` and
  `recall_at_false_alarm_table` from `src/models/evaluation.py`. It writes
  `sequence_evaluation_report[_<tag>].json` (never `model_evaluation_report.json`,
  which `score-fleet` reads) and every score to `data/tmp/sequence_model/`.
- Torch comes from PyTorch's CPU index (`[tool.uv.sources]` in `pyproject.toml`,
  macOS excepted). Use `uv sync --extra dev --extra torch`; `make train-sequence`
  runs `uv run --extra torch` so a later plain sync does not remove it.
- `scripts/compare_sequence_vs_tree.py` aligns the saved LightGBM scores
  (`make train TRAIN_ARGS=--save-scores`) and the LSTM runs on (drive, date),
  verifying labels, and reports overlap, a validation-weighted rank blend and its
  paired bootstrap. See `docs/pipeline_usage.md` for the commands.
- Tests: `tests/unit/test_sequence_windows.py` (no torch needed),
  `tests/unit/test_sequence_net.py` (`importorskip("torch")`),
  `tests/unit/test_compare_sequence_vs_tree.py`.

What it deliberately does not have: rolling statistics, model-family z-scores,
feature confidence or the second stage, so it is a test of whether a recurrent
reading of the raw history adds anything, not an architecture benchmark (results:
runbook sections 5.9 to 5.12).

### 5.8 Batch fleet scoring - where `PredictionOutput`/`ActionProposal` are actually used

`data_contracts.schemas.PredictionOutput`, `ActionProposal`, and
`DecisionAuditRecord` were declared but never imported anywhere in real
code. The reason isn't an oversight: `PredictionOutput.feature_confidence`
is a full `FeatureConfidence` object requiring
`telemetry_coverage_30d`/`hours_since_last_telemetry`/
`attribute_coverage_factor`, and the live MAPE-K loop's `AgentState` is
*deliberately* lean (§6.1, docs/design_goal.md section 5.6) - it never
carries those fields, by design, so LangGraph checkpoints stay small.
Forcing the live loop to populate these types would mean reversing that
design decision.

Instead, `src/models/serving.py` + `pipelines/score_fleet.py`
(`make score-fleet`) is a genuinely new, standalone capability where the
full contract applies for real: an offline batch report, independent of
the live agent, that has the *entire* gold-feature row on hand (not a
lean cycle state).

- `score_latest_drive_day` takes each drive's most recent gold-feature
  row (`latest_row_per_drive`, joined with `join_feature_maturity` since
  `feature_maturity` lives only in Silver's `drive_metadata`, never the
  Gold features table) plus a trained model, and returns one validated
  `PredictionOutput` per drive - `FeatureConfidence` is built from real
  columns the gold-feature pipeline already computes
  (`src/features/confidence.py`, `src/preprocess/feature_maturity.py`),
  not fabricated data.
- `propose_actions` runs the same `determine_action_tier` policy the live
  agent uses over each `PredictionOutput`, producing an `ActionProposal`
  (with a real rationale string and the full `PredictionOutput` embedded)
  for anything above MONITOR.
- `pipelines/score_fleet.py` loads the latest MLflow run for the
  configured experiment (`mlflow.lightgbm.load_model`/
  `mlflow.xgboost.load_model`, matching whichever flavor
  `pipelines/train_model.py` logged), scores the current fleet, and
  writes both lists to `data/audit/predictions/{date}.json`.
- `DecisionAuditRecord` remains genuinely unused in the live loop - this
  is the considered decision, not an unfixed gap. Its docstring in
  `data_contracts/schemas.py` explains why and points to this section;
  `InMemoryAuditStore` (`src/api/store.py`) persists the live loop's
  equivalent information as a plain dict, and `DecisionAuditRecord`
  documents that dict's fully-specified shape as a schema reference.

### 5.9 Performance-metric plots

`src/reporting/plots.py` (`make plots`, `pipelines/generate_performance_plots.py`):
a pure visualization layer over the JSON reports `make train`/`make
build-labels` already write - it computes nothing new, it just renders
what's already in `data/audit/data_quality_reports/`. Uses matplotlib's
headless `"Agg"` backend (set before `pyplot` is imported) since this
always runs from a script, never an interactive session with a display.

| Plot | Source report | Output |
|---|---|---|
| `plot_calibration_curve` | `model_evaluation_report.json`'s `validation_metrics`/`test_metrics.calibration` | `calibration_validation.png` / `calibration_test.png` - reliability diagram (mean predicted probability vs. observed fraction of positives per bin) |
| `plot_metric_comparison` | same, `.auprc`/`.precision`/`.recall`/`.false_positive_rate`/`.false_negative_rate` | `metric_comparison.png` - validation vs. test bars |
| `plot_precision_at_k` | same, `.precision_at_top_{K}pct` | `precision_at_k_test.png` |
| `plot_shap_feature_importance` | `shap_feature_importance.json` | `shap_feature_importance.png` - top-20 global SHAP bar chart |
| `plot_class_imbalance` | `label_imbalance_report.json`'s `class_distribution` | `class_imbalance.png` - failure rate per split, grouped by horizon |

Each plot's data comes from a report `pipelines/generate_performance_plots.py`
checks for individually; a missing report (e.g. `make plots` run before
`make train`) logs a clear warning and skips just that plot rather than
failing the whole run. Plots are written to `data/audit/plots/`
(gitignored like the rest of `data/audit/*/*`) and are safe to regenerate
at any time - nothing else reads them back.

---

### 5.10 Memory: the `build_silver` peak-RAM bug, and the process-wide cap

`make build-silver` crashed with an out-of-memory kill against real
fleet-scale Backblaze data (32GB RAM), even though the same pipeline was
fine against the synthetic fixtures. Two independent things were wrong,
and both matter for anyone touching a pipeline that scans `data/bronze/`:

**The bug (fixed in `build_silver()`, `pipelines/build_silver.py`).**
The original implementation (a) read every Bronze Parquet file eagerly
with `pl.read_parquet` and concatenated them into one in-memory
`DataFrame` before doing anything else, and (b) kept every intermediate
`DataFrame` (`wide`, `drive_day`, `canonical_long`, ...) alive
simultaneously as it worked through Silver's normalize → derive → gap
detection → melt steps. Real fleet data has enough distinct
`(drive_id, date)` rows that holding two or three full copies of it in
memory at once is what actually exhausted 32GB - the synthetic fixture
(a handful of drives, ~1 year) never got big enough to expose it, and
even the fixed-up eager version still didn't survive a real ~30M-row
Backblaze export: a multi-column sort keyed partly on the string
`drive_id` (row-encoding a string column for `arg_sort_multiple` is
expensive) crashed first, and once that was fixed, just holding the
fully-materialized `drive_day` table (or `canonical_long`, ~10x bigger
after `melt_smart_attributes` unpivots to one row per
drive-day-*attribute*) in memory at fleet scale crashed next regardless
of how cheaply it was computed.

The real fix ended up being structural, not just an eager-vs-lazy
cleanup: `build_silver` now never materializes either `drive_day` or
`canonical_long` as an in-memory `DataFrame` at all, AND `canonical_long`
no longer carries every drive-day column through the melt.
- The scan → normalize → failure-date → telemetry-gap chain is built as
  one `LazyFrame` and sunk straight to Parquet (`data/silver/drive_day/`,
  now a real, persistent Silver output, not a temp file) via
  `LazyFrame.sink_parquet`, which streams the computation *and* the
  output in row-group-sized batches - unlike `.collect(engine="streaming")`,
  which still has to land the whole result in memory as one `DataFrame`
  once it's done, `sink_parquet` never does.
- `build_drive_metadata` then `scan_parquet`s that file lazily rather
  than taking `drive_day` as an in-memory argument (it now accepts either
  a `DataFrame` or a `LazyFrame` for exactly this reason).
- `melt_smart_attributes` is called with `id_columns=["drive_id", "date"]`
  explicitly (its default, `id_columns=None`, still carries every
  non-SMART column through, for callers that want that - e.g. tests).
  Carrying all ~17 of `drive_day`'s other columns (drive_model,
  capacity_gb, telemetry-gap flags, ...) through the melt would duplicate
  every one of them once per SMART attribute for no reason, since none of
  them vary by attribute - at fleet scale that's a genuinely large,
  entirely avoidable cost on top of the row expansion itself. The melt's
  output (just `drive_id`/`date`/the attribute columns) is sunk straight
  to `canonical_telemetry/part.parquet`.
- `src/features/pivot.py::pivot_badness_wide` (used by `make
  build-features`) now takes an optional `drive_day` argument and
  left-joins its other columns back in *after* pivoting - i.e. at the
  drive-day grain again, not the ~10x-larger melted one, where the join
  is cheap. It explicitly excludes the raw bronze `smart_<id>_raw`/
  `_normalized` columns from that join (`ALL_BRONZE_SMART_COLUMNS` in
  `src/preprocess/smart_mapping.py`) - `drive_day` still has them (the
  melt only reads it, never mutates it), but they're superseded there by
  the harmonized `smart_badness_value` columns the pivot itself already
  produces; a first version of this join didn't exclude them and
  silently reintroduced them into `gold`, caught only by diffing the
  final feature table against the pre-split implementation's output.
  `pipelines/build_gold_features.py` reads `drive_day/part.parquet`
  alongside `canonical_telemetry/part.parquet` and passes it through.
- Only `drive_metadata` (one row per drive) is still ever a real
  in-memory `DataFrame` - it's inherently tiny regardless of fleet size,
  so there's nothing to gain by streaming it too.
- Compute-side, `compute_telemetry_gaps` and `pivot_badness_wide` both
  sort by `date` alone now, not `[drive_id, date]` - a global sort by
  `date` alone still guarantees every drive's own rows land in
  non-decreasing date order (all `.over("drive_id")`/
  `.rolling(group_by="drive_id")` window features need), without ever
  row-encoding the string `drive_id` column into the sort key.
- Quality checks (`run_all_checks`) run against `drive_day`, not
  `canonical_long`, since `capacity_gb`/`failure_date` only exist at the
  drive-day grain now - checking `drive_day` for duplicate
  `(drive_id, date)` rows is equivalent to (and cheaper than) checking
  `canonical_long` for duplicate `(drive_id, date, smart_attribute_name)`
  rows, since a duplicate drive-day row produces duplicates for every
  melted attribute.

Every one of these changes was checked for exact output equivalence
before being kept: the new implementation's `drive_day`,
`canonical_telemetry`, `drive_metadata`, quality-check results, and
finally the full `make build-features` output (`gold`) were diffed
directly against the pre-restructure implementation on the synthetic
fixture and found identical, aside from `ingested_at` (a real wall-clock
ingestion timestamp, expected to differ between separate runs) -
`tests/unit/test_pipelines_build_silver.py`,
`tests/unit/test_preprocess.py`'s lazy/eager quality-check and
narrowed-`id_columns` tests, `tests/unit/test_features.py`'s
scrambled-input and drive_day-join-back pivot tests. There's a
regression test for the Bronze-accumulation behavior the pipeline
depends on in `tests/unit/test_ingest_common.py`; there's no dedicated
peak-memory test (polars/pytest don't make that cheap to assert), so if
`build_silver` or `pivot_badness_wide` are touched again, re-check that
no step re-introduces a full materialization of `drive_day` or
`canonical_long`, or reintroduces a column into `gold` that wasn't there
before.

**The cap (`src/resource_limits.py`, new).** Fixing the one known bug
doesn't rule out a different pipeline, a bigger fleet, or a future
regression doing the same thing - so every pipeline and service entry
point now also applies a hard, configurable ceiling on its own process's
memory at startup, as a last line of defense: a bug degrades into a clean
process abort instead of silently swapping the host to a crawl or taking
down other processes. Configured by `configs/data.yaml`:

```yaml
resource_limits:
  max_memory_gb: 20   # null (or omit the whole block) disables the cap
  feature_batch_target_rows: 2000000
```

**Batched feature computation (`make build-features`).** The gold feature
table is ~196 columns wide (as of the five-priority-attribute build; a sixth
attribute added 2026-10-09, ADR 0002, widens it by roughly another 30), which
works out to ~950 bytes per row - about 10GB for a single month of real
Backblaze data (10.46M drive-days), before counting the intermediates each
feature family allocates on top of it. No amount of join hygiene makes that
fit under the cap, so
`pipelines/build_gold_features.py` does not build it as one frame:

1. `pivot_badness_wide` produces the wide (~22 column) frame as before.
2. `_write_wide_batches` splits it into batches of whole drives - batch
   membership is `hash(drive_id) % n_batches`, so every row of a given
   drive lands in exactly one batch - and spills each batch to its own
   temp Parquet file, then frees the pivoted frame.
3. Each batch is read back and run through `build_gold_features`
   independently, and its result is written to a temp Parquet file and
   freed before the next batch starts.
4. The output file is assembled with a `pyarrow.parquet.ParquetWriter`,
   one batch per row group, so the finished table is never held in memory
   - not even once, at the end.

**Why batching alone wasn't enough, and each batch is its own process.**
Splitting into batches of whole drives bounds how much *live* data any one
step holds - but on real data, even a single ~1.75M-row batch (1/6 of the
fleet) started crashing partway through its own feature computation, well
under what that data volume should need. The reason: Polars is built on
jemalloc (confirmed via `strings` on the compiled extension -
`_rjem_je_*` symbols, from the `tikv-jemallocator` crate), which on 64-bit
Linux defaults to *retaining* freed virtual memory for reuse instead of
returning it to the OS. `madvise(MADV_DONTNEED)` drops the physical pages
(so RSS goes down), but the address-space mapping itself stays reserved.
`RLIMIT_AS` - the cap this pipeline *used to* run under (now RSS-based, see below) - constrains
mapped address space, not resident memory, so within a single process it
tracks the *high-water mark of everything that process has ever
allocated*, not what's currently live. `del` and `gc.collect()` free the
data but never lower that high-water mark. This is why every earlier
round of narrowing joins and freeing intermediates bought progress to the
next pipeline stage without ever eliminating the crash outright - the
cap wasn't tracking the size of any one step, it was accumulating across
the whole run.

The only thing that actually resets it is a process boundary: exiting a
process unconditionally unmaps its entire address space, regardless of
what the allocator inside it was retaining. So `_stage_prepare` (the
canonical_long/drive_day read + pivot + batch split) and `_stage_batch`
(one call per batch) each run in their own subprocess, invoked via
`_run_stage` - `main()` re-invokes this same script with `--stage ...`.
The top-level orchestrator (`main()` with no `--stage`) never itself
touches a large Polars frame, so its own address space stays flat
regardless of how many batches there are, and each batch subprocess
starts from a genuinely clean slate rather than inheriting whatever the
previous batch's allocator was still holding onto.

Batching on whole drives is what makes this invisible to the result:
every feature family except one is computed strictly per drive
(`.rolling(index_column="date", group_by="drive_id")` in
`src/features/windows.py` and `src/features/events.py`,
`.over("drive_id")` in `src/features/derivatives.py` and
`src/features/lifecycle.py`, row-wise arithmetic in
`src/features/confidence.py`), so a drive's features depend only on rows
that are all present in its own batch.

The exception is `add_model_family_zscores`, which compares a drive to
every other drive of the same `model_family`. That one is split in two:
`model_family_zscore_stats` aggregates the per-family mean/std off the
batch files (one row per model family, so nothing needs materializing),
and `add_model_family_zscores_from_stats` applies them per batch while
the output file is being written. It joins with `nulls_equal=True`
because `.over("model_family")` treats a null family as its own group
rather than as unmatched - `test_model_family_zscores_from_global_stats_match_the_whole_fleet_computation`
pins that equivalence, including a null family and a single-row family
(whose std is null, not `0.0`).

Verified against the pre-batching implementation on the synthetic
fixture: all 181 non-z-score columns are bit-identical, and the output is
byte-for-byte identical across different batch counts (7 batches vs 3 vs
1), i.e. the batch size genuinely does not affect the result. The 15
z-score columns differ by at most 1 ULP of float32 (~1.2e-7 relative),
because a per-family `group_by` aggregate accumulates its sum in a
different order than `.over("model_family")` does - the same 1-ULP
difference appears with a single batch, so it comes from the aggregation
form, not from batching.

`feature_batch_target_rows` (default 2,000,000 - roughly 2GB of feature
table per batch) is the knob: lower it if `make build-features` still
hits the cap, raise it for fewer, larger batches.

`apply_memory_limit_from_config()` reads this value and starts a daemon
watchdog thread that samples the process's **resident** memory (RSS, from
`/proc/self/statm`) every 0.25s and stops the process - logging
`memory_limit_exceeded`, exit code 86 - once RSS exceeds the cap. It's
called as the first thing in every pipeline's `main()` (right after
`configure_logging()`), so the limit is in force before any data is
loaded. Things to know before relying on it:

- **Why RSS and not `RLIMIT_AS`.** The cap used to be `RLIMIT_AS`
  (`ulimit -v`), which limits *virtual address space*. That turned out to
  be the wrong quantity: jemalloc (Polars) keeps freed ranges mapped,
  glibc malloc reserves a 64MB arena per thread, and LightGBM/OpenMP and
  Polars thread pools each reserve stacks - all address space that is
  never touched. On real data, `make train` aborted on allocations of a
  few hundred KB while measured peak RSS was ~6–10GB under a 20GB cap,
  and the gap grows with core count. The historical notes above about
  jemalloc "high-water marks" describe that old mechanism; the
  per-process stage split they motivated is kept because it still lowers
  real peak memory.
- **Linux-only.** Where `/proc/self/statm` is unreadable (macOS,
  Windows), `apply_memory_limit_gb` logs a warning instead of raising,
  so the pipeline still runs, just unlimited.
- **It's polled, not a hard allocation limit.** A single very fast
  allocation can overshoot the cap briefly before the watchdog notices,
  so keep the cap comfortably below physical RAM. For a strict kernel-
  enforced limit, run the target under a cgroup instead, e.g.
  `systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 make train`.
- **`src/api/main.py` deliberately does NOT call it.** FastAPI's
  `TestClient` really executes the app's `lifespan` context manager (test
  dependency overrides don't prevent that), so a call placed there would
  apply a real memory cap to the pytest process running the test suite,
  not to a real deployment. The API's entry point is
  `pipelines/run_api.py` instead (now what `make api` runs) - it applies
  the limit and then hands off to uvicorn, and it's never imported by
  tests. `src/dashboards/app.py` applies the limit directly at module
  level, since it's the opposite case: `tests/smoke/test_smoke.py` only
  `ast.parse`s that file's source to check for syntax errors and never
  imports/executes it, so a real side effect there is safe.

---

### 5.11 How `make train` fits in RAM (the resolution)

**Symptom.** On real Backblaze Q1 data (25.7M drive-days, ~200 columns,
32 Parquet row groups), `make train` kept aborting with allocation failures
("Cannot allocate memory", Rust "memory allocation of N bytes failed"),
each time one step later after every fix, and finally on ~940KB requests.

**Root cause: the cap measured the wrong thing.** The cap was `RLIMIT_AS`
(virtual address space). Polars/jemalloc keep freed ranges mapped, glibc
reserves an arena per thread, and LightGBM/OpenMP/Polars thread pools
reserve stacks - address space that is never touched. Measured peak RSS at
each crash was ~6–10GB under a 20GB cap. **Fix (`src/resource_limits.py`):
the cap is now enforced on resident memory (RSS)** by a watchdog thread
(§5.10), so only RAM actually in use counts. That alone is what made the
last crashes disappear.

**Real memory is also kept low.** Three measures in
`pipelines/train_model.py` bound the *actual* peak, so the RSS cap has
headroom:

1. *Row-group-at-a-time reads, spilled to disk.* The 25.7M-row join
   (`join_by_native_row_groups`) and each split's extraction
   (`_row_group_parts`) read one Parquet row group with pyarrow, keep only
   that split's rows, write them to a small part file and drop them.
   Measured RSS stays flat at ~2–3GB across all 32 groups.
2. *Build the numpy matrix directly.* `_build_feature_arrays`
   pre-allocates the final float32 matrix and fills it part by part.
   Combining parts into one DataFrame and then converting held both copies
   at once (~6GB + ~3.7GB).
3. *Training-row cap.* `model.max_train_rows` (5M) keeps every failure row
   and hash-subsamples the healthy rows deterministically (16.1M -> 5.0M
   train rows), because one dense float32 copy of the full train split no
   longer fits comfortably.

Each heavy step (join; train / validation / test extraction) runs as its
own subprocess (`--stage assemble`, `--stage extract-split --split X`),
communicating through `.npy`/Parquet files in a scratch dir. This keeps the
orchestrator small and frees each step's memory unconditionally on exit.

**Disk, not RAM.** Scratch files (the joined frame is tens of GB) go to
`resource_limits.scratch_dir`, default `<gold_dir>/../tmp` - not `/tmp`,
which was too small on the reference machine.

**Measured on the real run** (peak RSS per stage, from temporary checkpoints since
removed): join ~ flat; train extraction 6.0GB; validation 6.6GB; test
2.0GB; training + baseline in the orchestrator completed under the 20GB
cap.

**If it still hits the cap:** the process logs `memory_limit_exceeded`
with the RSS and exits with code 86. Lower `model.max_train_rows`,
`diagnostics.baseline_max_rows` or `diagnostics.shap_max_rows`, or raise
`resource_limits.max_memory_gb`. For a strict kernel-enforced limit run
under a cgroup: `systemd-run --user --scope -p MemoryMax=20G make train`.

**SHAP is optional and off by default** (`diagnostics.shap_enabled` in
`configs/model.yaml`, see §5.1).

---

### 5.12 Judging and improving the model: drive-level metrics and `make experiment-model`

The model goal (precision >= 95%, recall 35-50%, `configs/model.yaml`) is
stated per *drive*, but row-level metrics count a failing drive's ~14
near-identical positive rows 14 times. `src/models/evaluation.py::
drive_level_metrics` reports it per drive: a failing drive is *caught* if
any row inside its prediction window scores >= threshold, a healthy drive
is a *false alarm* if any of its rows does. `make train` now logs it
(`validation_drive_level`, `test_drive_level`), writes it to the evaluation
report and model card, and logs `*_drive_precision/recall/auprc` to MLflow.
Row-level numbers are still reported next to it.

To try modelling ideas without re-running the whole join:

```bash
make train TRAIN_ARGS=--keep-work-dir   # once; keeps x_*.npy, *_ids.parquet, test_df.parquet
make experiment-model                   # compares variants (pipelines/experiment_model.py)
```

For the precision gap specifically, add `--deep-dive`:

```bash
make experiment-model EXPERIMENT_ARGS="--variants reg_spw --deep-dive reg_spw"
```

It prints (1) what the "false alarm" drives actually are, via
`src/models/alerting.py::analyze_false_alarms` (failures just beyond the
14-day horizon, drives pulled without failing, or still-active ones, each
with a lift over its base rate - separates model error from label and
evaluation artifacts), and (2) whether a *persistence rule* helps:
`smooth_scores` replaces each drive-day's score with a causal rolling
mean / min / median over the drive's last 3-7 observations ("alert only if
it stayed high"), with thresholds chosen on validation and applied to
test. The persistence rule is not in the shipped pipeline yet; scoring
(`pipelines/score_fleet.py`) would need each drive's recent history, not
just its latest row, if it proves worthwhile.

Each variant is early-stopped on a validation subsample and scored at row
and drive level; thresholds are chosen on validation and applied to test.
Excluded features are zeroed in place and restored, so a variant costs no
extra copy of the matrices. Delete the kept `data/tmp/train_model_frame_*`
directory when finished (it holds multi-GB arrays).

**Real-data findings (Q1 2026, 14-day horizon, 345k drives, 337 failing in
validation, 309 in test).** All rows below use early stopping on average
precision only (see `train_lightgbm`); test thresholds are chosen on
validation.

| variant | trees | drive AUPRC val / test | test drive precision @ recall |
|---|---|---|---|
| logistic baseline | - | 0.056 / 0.070 | - |
| first real run: `is_unbalance`, no regularization, no early stopping | 1 | ~0.04 / 0.03 | 25% @ 0.3% |
| `is_unbalance` + regularization | 549 | 0.256 / 0.154 | 33% @ 16%; 16% @ 39% |
| **sqrt weight + regularization (shipped)** | 434 | 0.230 / 0.158 | 40% @ 13%; 17% @ 38% |
| weight power 0.25 | 453 | 0.241 / 0.161 | 35% @ 17%; 16% @ 39% |
| weight power 0.75 | 507 | 0.209 / 0.148 | 36% @ 9%; 17% @ 36% |
| 63 leaves | 303 | 0.240 / 0.158 | 38% @ 14%; 16% @ 37% |
| stronger regularization | 361 | 0.223 / 0.165 | 32% @ 10%; 18% @ 41% |

Takeaways:
- **Regularization + proper early stopping is what fixed the collapse.**
  The class-weight choice is second order: `is_unbalance` works fine once
  regularized. (An earlier table here blamed the full-ratio weight; that was
  an artifact of early stopping on unweighted logloss.)
- **Tuning has plateaued.** Every variant lands within ~0.15-0.17 test drive
  AUPRC, inside run-to-run noise at ~300 failing drives. Dropping identity
  features (age, capacity) or per-drive weighting did not help either.
- **False alarms are mostly real, persistently "sick-looking" drives.**
  `--deep-dive` at the 35%-recall operating point (validation, 296 alerting
  "healthy" drives): 239 are still running (lift 0.8x, i.e. ordinary
  drives), 36 were removed without a recorded failure (lift 21x) and 21
  failed later, 15-60 days after the first alert (lift 200x). So ~19% of
  "false alarms" are arguably early warnings, but most are not label
  artifacts.
- **Persistence rules do not help.** Rolling mean/min/median over 3-7 days
  lowered precision at every recall level; the false alarms are drives whose
  SMART signals stay elevated, not one-day spikes.

**Trying another horizon.** `make train TRAIN_ARGS="--horizon-days 30"`
trains for any horizon in `horizons_days` (now only 30; 7 and 14 were dropped
on 2026-11-06, and 44 and 60 are refused under the chronological split, so
another horizon means adding it to `horizons_days` and re-running
`build-labels`). The run is logged with its `horizon_days` and
the model card is named `v<version>_h<horizon>d`; `make score-fleet` only
loads runs whose horizon equals `primary_horizon_days`, so a trial run never
becomes the production model by accident. Metrics at different horizons are
not comparable (a longer horizon labels more rows positive); judge them by
what the agent can do with the warning.

**Model-family check (XGBoost, same weights/regularization/early stopping).**
Re-run on a slightly different data build (test: 297 failing drives):

| model | trees | drive AUPRC val / test | test precision @ recall |
|---|---|---|---|
| LightGBM (shipped) | 387 | 0.233 / 0.121 | 32% @ 11%; 14% @ 34% |
| XGBoost depth 6 | 433 | 0.226 / 0.109 | 31% @ 13%; 16% @ 30% |
| XGBoost depth 8 | 278 | 0.252 / 0.096 | 27% @ 9%; 15% @ 27% |

XGBoost is no better, so the precision ceiling is in the data (one quarter,
a few hundred failing drives, SMART signals only), not in the model family.
The same LightGBM configuration scored 0.158 test drive AUPRC on the previous
data build and 0.121 here, so differences below ~0.05 are noise at this
sample size. Per-action tiers also transfer imperfectly: thresholds tuned on
validation for 15/25/40/60% precision gave 12/17/26/29% on test (the drain
tier at 60% reaches only ~5% recall), so set tier targets with that
shrinkage in mind.

**Trial result: 30-day horizon (not yet trustworthy).** The first real run
(`--horizon-days 30`) showed validation drive AUPRC 0.37 and 53% precision
at 35% recall (vs 0.23 and ~29% at 14 days) - but the test split is
meaningless: only 2,862 rows, all positive (precision/AUPRC 1.0). The data
ends 2026-03-31 and the configured splits (test ends 03-17) were sized for a
14-day horizon; with 30 days, every healthy drive-day after 03-01 has an
unobservable label and is dropped while failing drives' rows are kept. That
also biases the last week of validation toward positives. A fair 30-day
comparison needs split dates at least 30 days before the data end
(`splits` in `configs/model.yaml`, then `make build-labels`), which shrinks
the training window.

**Action tiers.** Instead of one 95% target, `make train` derives a score
threshold per agent action (warn / cordon / migrate / drain) from the
drive-level **lift** each can tolerate (`threshold.action_tier_lift` in
`configs/model.yaml`; placeholders 56.6 / 94.3 / 151.0 / 226.4, which are the
earlier precision placeholders 15 / 25 / 40 / 60% converted at the validation
failure rate - see §5.13). It reports
validation and test precision and recall per tier (model card, log), writes
`action_tiers.json` to the MLflow run, and `make score-fleet` uses those
thresholds; a tier whose target is unreachable never fires, and older runs
fall back to the cutoffs in `configs/agent.yaml`. The live agent loop reads
the same trained thresholds: `src/agent/demo.py::live_plan_kwargs` (used by the
API and `make agent-demo`) and `make agent-fleet` resolve them through
`src/models/trained_thresholds.py`, falling back to `agent.yaml` with a logged
reason when no trained run is resolvable.

**Goal status: not met, and not reachable by tuning.** Shipped model, test,
drive level: 23% precision at 30% recall (92 of 309 failures caught, 309
healthy drives alerting out of 345k; validation chose the threshold at
29% / 36%), 40% at 13%, and >= 95% only at ~1% recall. The 95% target stays
in `configs/model.yaml` and the model card records the gap
(`target_met: false`). The remaining levers change the data or the
objective: more history (more failing drives to learn from), a longer
horizon (the 21 late failures above become hits at 30 days), and tiered
operating points per agent action instead of one 95% target.

> The paragraph above is the Q1 2026, 14-day record. Current figures (two
> quarters, 30-day horizon, corrected splits) are in
> `docs/model_status_and_runbook.md` section 4.4, and §5.13 below describes
> the code behind them.

### 5.13 Current evaluation rules, the 30-day horizon and the second stage

Added on 2026-10-06. Results for each item: `docs/model_status_and_runbook.md`
sections 4.2 to 4.4.

**Horizon.** `primary_horizon_days` is 30. `make train --horizon-days N`
trains for another horizon in `horizons_days`; `make score-fleet` only uses
runs logged with the primary horizon.

**Split dates** (`pipelines/train_model.py::_split_period_predicate`, applied
when each split is extracted, so no label rebuild is needed):

| Split | Rows kept | Why |
|---|---|---|
| train | dated at least `horizon_days` before `train_end` (`splits.purge_label_window`) | a later row's label is settled by events after `train_end`, inside validation |
| validation | dated after `train_end` (`splits.validation_after_train_only`) | the label table also files the held-out drives' training-period rows under validation; those share their dates with training rows |
| test | dated up to `test_end` | later, only failing drive-days still have a label |

`train_meta.json` records `row_count_before_cap` after the purge, and the
`data_build` record in every report carries the row and failing-drive counts.

**Precision at stated failure rates** (`src/models/evaluation.py`).
`drive_level_metrics` returns, besides precision and recall,
`fleet_failure_rate`, `lift` and `precision_at_failure_rate` for the rates in
`REFERENCE_FAILURE_RATES` (15% and 50%). `precision_at_failure_rate(recall,
false_alarm_rate, failure_rate)` restates the measured rates for a population
with more failures; it reproduces the measured precision at the fleet's own
rate. It is shown in the training log, evaluation report, model card, final
report (`goal_status`) and experiment tables (`P@15%`). The configured target
is judged on the fleet figure only.

**Second stage** (`src/models/two_stage.py`, on by default since 2026-10-06;
`model.two_stage.enabled: false` gives the single model, and
`make train TRAIN_ARGS=--two-stage` forces it on for one run):

1. Stage 1 is the ordinary model. Its candidate threshold is the validation
   threshold that still catches `candidate_recall` of failing drives (0.8 since
   2026-11-06, 0.5 before).
2. Train rows are scored out of fold by drive (`n_folds`), so Stage 2 learns
   from Stage 1 scores like those it meets in use.
3. Stage 2 is a LightGBM trained on the candidate train rows, with the Stage
   1 score as an extra feature (overrides: `stage2_params`), early-stopped on
   the validation candidates (all positives plus at most
   `early_stopping_max_negatives` negatives). `fit_second_stage` also accepts
   precomputed out-of-fold train scores (`train_stage1_scores`), so several
   nets can share one Stage 1; `make experiment-model --two-stage` does this
   (`docs/cascade_wide_net.md`). `stage2_kind="cox"` or `"aft"` fits an XGBoost
   survival model instead (`src/models/survival.py`), given the train rows'
   time-to-failure bounds (`train_survival_bounds`) and the horizon; the
   combined score keeps the same form. `stage2_kind="stack"`
   (`src/models/stacking.py::fit_stack`) blends the net's already-fitted
   LightGBM and Cox Stage 2 by validation rank (`src/models/ensemble.py::
   validation_rank`), with weights searched on a 0.1 simplex grid for
   drive-level average precision on the validation candidates; nothing is
   retrained, and because the members early-stopped on the same rows its
   validation score is optimistic. Survival kinds and the stack are compared,
   not shipped (`docs/q3_horizon_and_cascade_run.md` section 7.3, runbook
   1.1.4a): only a LightGBM Stage 2 can be logged for scoring
   (`log_two_stage`).
4. One combined score: a non-candidate keeps its Stage 1 score; a candidate
   scores `threshold + (1 - threshold) * stage2`. Tiers needing more recall
   than `candidate_recall` therefore behave exactly as with Stage 1 alone.

Thresholds, action tiers and every report are then built on the combined
score, with Stage 1 alone reported beside it (`two_stage.
stage1_precision_at_recall`, `stage1_alone_precision_at_recall` log lines).
Stage 1 is still logged as the run's `model`; Stage 2 is logged as
`model_stage2` with `two_stage.json`, and `make score-fleet` wraps both
(`load_two_stage`) for any run that has them. SHAP and gain importance
describe Stage 1. The demo and API's predictor is still a two-drive fixture
(§13), so only `make agent-fleet` scores real drives with the trained model;
the tier thresholds, however, come from the trained run on every entry point.

**Action-tier targets are lift, not precision**
(`src/models/threshold.py::precision_targets_from_lift`). Precision moves
with the base rate of whichever split it is measured on, so a per-tier
precision target does not mean the same thing on validation, on test and on
another fleet; lift (alerted-drive failure rate ÷ fleet failure rate) does.
`make train` converts each tier's lift target into a precision target at the
*validation* drive-level failure rate - where the conversion is exact - then
tunes the threshold as before, and reports test lift beside test precision.
`threshold.action_tier_lift`'s current values reproduce the former precision
targets on validation, so adopting lift was not meant to move any threshold.
A target above what any cutoff earns falls back to the curve's most precise
point (`tune_action_tiers` records `target_met: false`). On the previous model
(`c459046e`, validation failure rate 0.589%) that happened to drain (lift
226.4 -> 133%); migrate's target (151.0 -> 88.9%) was met only at the very top of
the curve (2 validation drives). Both got 0.926 and flagged 6 drives on Q3, so only warn (0.653) and cordon (0.836) acted (runbook 1.9).
On the current model (`6ea7a5bc`, validation failure rate 0.19%) the same lifts convert to 10.9%, 18.1%, 28.9% and
43.4%, every target is met and all four tiers act (runbook 1.1.9).

**Per-drive-model thresholds exist and are measured, but are not served**
(`src/models/threshold.py::tune_action_tiers_by_family`, ADR 0002). A drive
model with at least `threshold.min_family_failing_drives` (50) failing
validation drives gets its own set of tier thresholds, tuned the same way
from the same lift targets but converted at that model's own validation
failure rate; a model below the gate keeps the fleet-wide thresholds.
`resolve_family_thresholds` is the single lookup so scoring, serving and
evaluation cannot disagree about the fallback. `make train` reports the
comparison on test; it was measured 2026-10-09 and refuted (worse recall for
negligible precision at the lenient tiers, worse on both axes at drain) -
see the runbook and the ADR for the full result and why. **Nothing consumes
these thresholds**; serving and the agent apply only the fleet-wide ones,
and should not be rewired to this.

**Cost-based tiers: the same four tiers placed by cost** (`src/models/threshold.py`, ADR 0005).
The lift tiers place each tier at a precision target; the cost tiers place it where its action
pays for itself. The pieces:

- `tune_cost_tiers(drive_ids, y, scores, cost_ratios=...)` picks, per tier, the threshold that
  maximises `r x caught - false_alarms` on the validation drive table, where `r` is how many
  unnecessary actions of that kind one prevented failure is worth. That is the same as flagging
  while marginal precision >= `1 / (1 + r)`. Ratios must not increase from warn to drain.
  Thresholds are forced non-decreasing, as for the lift tiers. A tier with no cut of positive
  value gets `None` and never fires.
- `cost_ratios_from_costs(failure_cost, action_cost, p_save)` derives `r` from quantities
  operations can estimate. A true alert is worth `p_save x failure_cost - action_cost` and a
  false one costs `action_cost`, so `r = p_save x failure_cost / action_cost - 1`. It raises if an
  action never pays (`r <= 0`) or if the ratios increase towards drain.
- `resolve_cost_ratios(threshold_cfg)` is the one lookup. It uses `threshold.cost_model` when that
  is fully set, otherwise the placeholder `threshold.action_cost_ratio` (100 / 20 / 5 / 2), and
  raises if `cost_model` is partly filled. It returns `(ratios, source)`.
  `scripts/freeze_stack_scorer.py` and `scripts/cost_tier_report.py` call it. Do not read
  `action_cost_ratio` directly anywhere else, or a filled-in cost model will be ignored there.
- `implied_cost_ratio(labels, scores, threshold)` answers the inverse question: for which `r` is
  this threshold the cost-optimal cut? It takes one row per drive (`drive_level_table`). Every
  optimum lies on the upper convex hull of the (false alarms, caught) curve, and a hull vertex is
  optimal for `r` between the inverse slopes of its two hull segments. A cut strictly under a hull
  segment is optimal for no `r` (`on_hull: False`) and reports that segment's `r`. A cut at a
  vertex's false-alarm count but with fewer caught is dominated by that vertex and reports its
  range. Lift tiers usually land just off the hull, because a precision target picks a jagged
  point of the curve.

Where they are used. `make train` writes only the lift tiers (`action_tiers.json`).
`freeze_stack_scorer.py` writes both sets into a frozen scorer's thresholds file (`action_tiers`
and `action_tiers_cost`, with `cost_ratios` and `cost_ratio_source`). `threshold.tier_rule: cost`
makes the agent read `action_tiers_cost`, but only from a precomputed scorer
(`src/agent/fleet.py::load_precomputed_scores`); an MLflow run has no cost tiers.

Things that will bite you:

- **Same-drive tuning and reporting.** Tuned and reported on the same validation drives, the cost
  tiers win on net value by construction. `cost_tier_report.py` says so in every report.
- **The optimum moves with the failure rate.** A cost tier tuned at one base rate flags more than is
  optimal on a period with a lower rate, and less on one with a higher rate.
- **Late hits are not credited.** On the chronological split, days 31-60 after a validation date fall
  in the test period.


**Experiment tool additions** (`pipelines/experiment_model.py`):

| Flag / variant | What it measures |
|---|---|
| `--two-stage` | the same `two_stage` module, one report per Stage 1 net (`--candidate-recalls`), against Stage 1 alone at each recall level up to the net, with a paired drive bootstrap |
| `--two-stage-seeds N` | repeats it with N seeds and prints the mean, the spread of the precision gain, and in how many seeds it was better on both precision and recall |
| `--stage2-kinds lightgbm cox aft stack` | Stage 2 kinds compared per net; survival kinds and the stack are paired against the LightGBM Stage 2 (`paired_vs_lightgbm`), and each report adds precision/recall and caught drives at `evaluation.top_k` |
| `xgboost_aft`, `xgboost_aft_spw` | survival model (`src/models/survival.py`): XGBoost accelerated failure time on each train row's time to failure, scored on the same binary label |
| `--anomaly-stage` | isolation forest fitted on healthy rows: the anomaly score alone, an anomaly-filter-then-classify cascade, and the score as an extra feature |
| `reg_spw_old_features`, `reg_spw_no_lifetime`, `reg_spw_no_secondary` | feature-group ablations on the same rows |

---

### 5.14 The sealed split and the single-shot frozen evaluation

**Status (2026-11-06):** the sealed window (Q3 2026) was used as the test set
of the Q1+Q2 -> Q3 runs (`splits.test_split: sealed`), so nothing is sealed at
present and `make evaluate-frozen` refuses `--split sealed` while that is so.
What follows describes the mechanism for the next sealed window; note that
`evaluate_frozen.py` reads the sealed split without a date cap and needs one
(the last day of data minus the horizon) first.

Everything above chooses something on validation and reports it on test. Do
that often enough and test stops being a held-out set: the access log in
§5.4 records how often, but recording is not the same as having an untouched
period left. So one window is sealed off entirely.

**The split** (`src/labels/splits.py::add_chronological_split`). Rows dated
on or after `configs/model.yaml`'s `splits.sealed_start` get
`split="sealed"`. Nothing in training reads that split - `make train`
extracts only `train`/`validation`/`test` - and `make build-labels` assigns
it before the drive-level holdout runs. `sealed_start: null`
disables it.

**The evaluation** (`pipelines/evaluate_frozen.py`, `make evaluate-frozen`).
It re-chooses *nothing*. `make train` logs a `frozen_spec.json` artifact
carrying the model type, horizon, feature list, drive threshold, per-tier
thresholds and the fitted calibrator; `evaluate_frozen` loads that run's
model (plus its Stage 2, if it has one), rebuilds the split's matrix with
`train_model`'s own row-group reader, scores it, and reports drive-level
metrics, per-tier metrics, a bootstrap interval and the calibrated curve -
all at the thresholds training already fixed.

```bash
make evaluate-frozen ARGS="--run-id <mlflow run id> --split sealed"
```

**It is single-shot by construction.** The result is written to
`data/audit/frozen_evaluations/{split}__{run_id}.json`, and the script exits
with an error if that file already exists, because a second look at a sealed
split is a second comparison. If you genuinely need to re-run one (a bug in
the scoring path, say), delete the file deliberately - the refusal is there
to make that a decision rather than an accident.

**The fresh split** (`--split fresh --period q4_2026`; ADR 0008). Rows from
`fresh_test.start` (2026-10-01) are labelled `split="fresh"`. The evaluation
takes its model from the pre-registered manifest
(`preregistration/<period>/manifest.json`, written by
`scripts/preregister_fresh_test.py --write`), never from the command line, and
refuses unless the manifest is committed, unchanged and still matches every
file it hashes (`src/models/preregistration.py`), and unless the period has no
`confirmatory` look yet. The look is logged as `confirmatory` with the
manifest's sha256. A stacked scorer (`--model-dir`, or a stack pin) is scored
from its own folder and has no calibrator. Both splits are capped at the last
day of data minus the horizon. The steps, in order, are in
`docs/model_status_and_runbook.md` Section 8.1.

**The pinned model** (`src/models/pinned.py`). `configs/model.yaml`
`serving.pinned` names one `frozen_runs/` folder; `score-fleet`, the agent's
thresholds, `agent-fleet` and `agent-pit` then load it instead of the latest
30-day run (an explicit `--run-id` still wins; other horizons keep their own
latest run). It ships `null`, which keeps the old behaviour with a warning.

**The run must be frozen before the data it is scored on arrives.** For the
sealed split this is the part no code can enforce; for the fresh split the
manifest enforces it. `docs/model_status_and_runbook.md` section 1.4
names the run frozen for a sealed quarter, which must not be retrained; retraining and then scoring
the sealed quarter would quietly turn it into another validation set.

---

## 6. The MAPE-K agent (`src/agent/`)

### 6.1 State (`state.py`)

`AgentState` is a `TypedDict` and deliberately thin - ids, small dicts,
booleans. **Nothing in it may be a raw enum or other non-JSON-safe object**:
LangGraph checkpoints this state via a JSON/msgpack serializer, and passing
it a `FeatureMaturity` enum instance directly produces a
"will be blocked in a future version" warning today and a hard failure
later. If you write a new predictor or node that puts a Pydantic model or
enum into state, normalize it to a plain string/int/float/bool/dict/list
first - see `_normalize_prediction_summary` in `nodes.py` for the pattern.

### 6.2 Dependencies (`deps.py`)

`AgentDependencies` is the seam between the agent and everything real:

| Field | Type | Real implementation lives in |
|---|---|---|
| `fleet_state_provider` | `() -> dict` | `src/simulator/fleet.py::FleetSimulator.snapshot`, or a real fleet API client |
| `predictor` | `(dict) -> dict` | `src/agent/fleet.py::build_fleet_dependencies` scores the real fleet once, eagerly, so this is a pass-through there; the demo and the API use hardcoded drives (§6.5) |
| `guardrail_evaluator` | `(dict) -> dict` | `src/guardrails/adapter.py::build_guardrail_evaluator` |
| `post_action_guardrail_evaluator` | `(dict, dict) -> dict` | `src/guardrails/adapter.py::build_post_action_guardrail_evaluator` |
| `executor` | `(dict) -> dict` | `src/simulator/actions.py::apply_action` |
| `validator` | `(dict) -> dict` | `src/simulator/actions.py::validate_action` |
| `action_ledger` | `ActionLedger` protocol | `InMemoryActionLedger` (tests) or `SqliteActionLedger` (real use) |

**`Executor`'s contract**: its return dict *must* include `drive_id` and
`proposed_action` alongside `success`/`compensating_action_triggered`/`error` -
the post-action guardrail check needs both, and a test executor that omits
them will raise `KeyError` inside the Validate node, not silently pass.
`src/simulator/actions.py::apply_action` satisfies this contract; if you
write your own executor (e.g. to hit a real fleet API), copy its return
shape.

**Use `SqliteActionLedger`, not `InMemoryActionLedger`, for anything that
needs to survive a process restart.** The in-memory ledger is fine for a
single test or a single `.invoke()` sequence within one process, but it
defeats the entire purpose of idempotent action IDs the moment the process
restarts - there is no way to tell, from a *fresh* in-memory ledger, that an
action already ran. `src/agent/demo.py::build_demo_dependencies` and
`src/api/main.py`'s lifespan both use `SqliteActionLedger` backed by
`configs/agent.yaml`'s `checkpoint.action_ledger_path`.

### 6.3 Nodes (`nodes.py`) and graph (`graph.py`)

```text
monitor → analyze → plan ─┬─(guardrail passed, non-HUMAN_REVIEW tier)─→ execute → validate → END
                           └─(guardrail blocked, or tier == HUMAN_REVIEW)─→ human_review ─┬─(approved)─→ execute → validate → END
                                                                                            └─(rejected)──────────────────→ END
```

One `.invoke()` runs one cycle. "Return to Monitor for the next cycle" is
modeled as the *caller* re-invoking with the same `thread_id`, not an
internal graph edge - this keeps each checkpointed step small.

**`human_review` genuinely pauses the graph**, using LangGraph's native
`interrupt()`/`Command(resume=...)` mechanism (`make_human_review_node` in
`nodes.py`):

```python
first = app.invoke({}, config=config)          # {'...', '__interrupt__': [Interrupt(value={'proposal': ..., ...})]}
second = app.invoke(
    Command(resume={"approved": True, "operator_id": "op-1", "reason_code": "CONFIRMED"}),
    config=config,                              # same thread_id
)
```

`app.invoke(...)`'s mypy overload resolution is overly strict about this
exact (and LangGraph-recommended) calling pattern - see the two
`# type: ignore[call-overload]` comments in `src/agent/orchestrator.py` for
why they're there and why they're safe to keep.

**Idempotency**: `_deterministic_action_id(run_id, drive_id, tier)` hashes
those three values. `run_id` is generated once per thread (`state.get("run_id")
or str(uuid.uuid4())` in `make_monitor_node`) and persists across cycles on
that thread via the checkpoint, so re-invoking the same thread after a
"crash" reproduces the same `action_id`, and `execute` checks
`action_ledger.is_executed(action_id)` before calling the real executor.

**Hysteresis & cooldown** (`hysteresis.py`): `configs/agent.yaml`'s
`hysteresis_cycles_required`/`cooldown_seconds` are enforced here, not just
loaded and ignored. Plan tracks a per-drive `consecutive_escalation_cycles`
counter in `AgentState.drive_risk_state` (small counters, not telemetry -
still lean) and caps an escalation tier (cordon/migrate/drain) at WARN until
it's been proposed that many consecutive cycles; Execute records a
`last_action_at` timestamp after any escalation-tier action, and Plan
downgrades to WARN again if the same drive is re-proposed within the
cooldown window. `tests/unit/test_hysteresis.py` and
`tests/integration/test_agent_graph.py::test_real_hysteresis_config_caps_first_cycle_and_escalates_on_the_second`/
`::test_cooldown_prevents_re_drain_on_the_cycle_immediately_after_one` cover
this against the real `configs/agent.yaml` defaults, not just a relaxed
test override.

### 6.4 Orchestrator (`orchestrator.py`)

`AgentOrchestrator` is the only thing that should call `.invoke()` in
production code - it's the glue between the compiled graph and the API's
`InMemoryAuditStore`:

- `run_cycle(thread_id)`: invokes; if the result contains `"__interrupt__"`,
  records a `PendingAction` (with `thread_id`, so it can be resumed later)
  in the store and returns `{"status": "pending_review", ...}`. Otherwise,
  builds a provisional trust-score assessment
  (`src/reliability/audit.py::build_provisional_assessment`) and records a
  decision.
- `resume_after_decision(action_id, approve=..., ...)`: looks up the
  `PendingAction`'s `thread_id`, marks it decided in the store, then
  actually resumes the LangGraph thread via `Command(resume=...)`.

Both methods time their `.invoke()` call (`time.perf_counter()`) and surface
`cycle_duration_seconds` in the outcome dict and the decision record. The
section 26 "< 5 minutes" target is measured where the fleet is real:
`make agent-fleet` reports a `timing` block (`src/agent/timing.py`: snapshot
refresh plus the p95 cycle against the target), and `make
cycle-time-validation` records it for the validation fleet (runbook 2.3:
44.0 s). A cycle exceeding `AgentSettings.target_cycle_time_seconds`
(from `configs/agent.yaml`'s `loop.target_cycle_time_seconds`) prints a
warning; it's a soft signal, not a hard failure.

Every decision record includes `date` (the cycle's timestamp date - this
system doesn't yet track a prediction's "as of" drive-day separately from
wall-clock time, so this is an approximation), `horizon_days` (from
`ModelSettings.load().primary_horizon_days`), `safety_violation`, and
`guardrail_severity` - these four fields are what
`src/reliability/batch.py::resolve_final_trust_scores` needs to join a
decision back to its resolved label later.

---

### 6.5 Running the loop on the real fleet, and measuring the policy

Three modules and four entry points, none of which touch hardware.

| Piece | Where | Purpose |
|---|---|---|
| Real-fleet dependencies | `src/agent/fleet.py` | `build_fleet_dependencies` loads the latest MLflow run for the horizon, its tier thresholds and second stage, snapshots the gold features in a window, scores them once, and returns an `AgentDependencies` with a simulated executor. `make agent-fleet` drives it |
| Shared thresholds | `src/models/trained_thresholds.py` | The one place `action_tiers.json` is read; batch scoring, the agent and the API all call it, and a test fails if any other module loads the artifact |
| Control arm | `src/agent/control_arm.py` | A stable hash of the drive id holds back `control_fraction` of flagged drives so their outcomes stay uncensored. Default 0.0; set before connecting a real executor |
| Point-in-time measurement | `src/agent/point_in_time.py` | Fixed-date snapshots, tier metrics, the cluster bootstrap, and `compare_scorings` for paired recall at matched false-alarm rate. `make agent-pit` drives it |
| False-positive profiling | `src/agent/false_positives.py`, `scripts/analyze_false_positives.py` | Late hits, precision and PLR by drive model and age, flag streaks, attribute profile, other ways to combine two looks |
| Per-family calibration | `src/agent/family_calibration.py`, `scripts/evaluate_family_calibration.py` | A shrunk per-family intercept on the score's log-odds; refuses to fit on or after the test window |
| Cost-tier report | `scripts/cost_tier_report.py` | Lift against cost tiers on validation: the ratios in force (`resolve_cost_ratios`), what each lift tier implies (`implied_cost_ratio`), both tier sets on the drive table and the point-in-time snapshots; `make chrono-cost-tiers` (§5.13) |
| Look-ahead diagnostic | `scripts/check_agent_lookahead.py` | Re-reads a saved `agent-fleet` run and measures how much of its result is look-ahead |

Things that will bite you:

- **`AgentState` is checkpointed on every node of every cycle, so the fleet
  cannot go in it.** `fleet_state_provider` returns only the highest-scoring
  remaining candidate; the pool lives in the harness. Putting the pool in state
  was the cause of one memory failure.
- **Never filter the wide feature scan before slicing it.** `chunked_inner_join`
  slices its left side with `left.slice(offset, n)`, which pushes into the
  Parquet reader only for an unfiltered scan; a filtered one materializes the
  whole window at full width (43 GB for 61 days). Apply the window to a
  `(drive_id, date)` projection and join back, as `load_fleet_snapshot` does.
  A filter then a plain collect, as `snapshot_observations` does, is fine.
- **`feature_maturity` comes from the dataset's last date**, so it is the
  outcome in any backtest over a past window (`tests/unit/test_maturity_lookahead.py`).
  Use `build_drive_metadata(..., as_of_date=T)` on telemetry up to T if you
  need it point-in-time.
- **A drive's last row, the failure day, has a null label**
  (`event_date > date` in `src/labels/labeling.py`), so code that filters to
  labelled rows silently drops the drives caught on their last day.
- **The multi-cycle runner must advance the pool** (`advance_pool` in
  `pipelines/run_agent_fleet.py`) and prune the per-drive risk state, or the
  same drive is chosen every cycle and the state grows without bound. The
  checkpoint defaults to a temporary file, not `:memory:`, which retains every
  checkpoint in RAM.
- **`GuardrailResult` is built with `model_dump(mode="json")`** so no enum
  enters checkpointed state.

What the measurements say, and why the loop gets no precision mechanism, is in
`docs/adr/0003-point-in-time-evaluation-and-the-limits-of-the-loop.md` and
runbook Sections 4.7 to 4.10.

### 6.6 The Knowledge store (`src/agent/knowledge/`)

The K of MAPE-K: a time-indexed SQLite store (`knowledge.backend` in `configs/agent.yaml`:
`none`, `sqlite` or `memory`; default `none`). Design, screen rule and results are in
`docs/agent_knowledge_base.md` and ADR 0004.

| Piece | Where | Purpose |
|---|---|---|
| Store | `store.py` (`KnowledgeBase`) | Stores facts (candidate days and scores, presence, failure days, cohort counts, decisions, outcomes); episodes, a drive's context and outcomes are derived as of a date, so a view never sees a later fact |
| Builder | `build.py`, `scripts/build_agent_knowledge.py` | Builds the store day by day (equal to one pass); `build`, `check`, `coverage`, `drift`, `pack`, `unpack` |
| Self-checks | `checks.py` | Point-in-time and consistency checks run by `make agent-knowledge` |
| Rules | `rules.py`, `scripts/screen_agent_knowledge.py` | Candidate rules and the pre-registered screen |

Wiring: Analyze attaches a `knowledge_context` to each candidate, Plan carries it in the proposal
and applies `knowledge_rule` between the tier decision and hysteresis (`knowledge.rule`, `none`
because no rule passed the screen), Validate calls `record_cycle`. With no rule enabled, decisions
are identical with and without the store (tested). "Censored" is never a final outcome. The
tracked store is a gzip with checksums; restore it with `make unpack-knowledge`.

## 7. Guardrail engine (`src/guardrails/`)

`configs/guardrails.yaml` is the catalog; `rules.py` implements every rule
in it (11 rules - if you add a rule to the YAML, add the matching function
here, or the catalog and the code will silently diverge again). Each rule is
a pure function `RuleContext -> GuardrailViolation | None`.

```text
ALL_RULES (pre-action, run in Plan):
  PRED_THRESHOLD, FEATURE_CONFIDENCE, TELEMETRY_FRESHNESS   - HARD
  HARD_NO_LAST_NODE, HARD_QUORUM, HARD_MAX_DRAINS           - HARD
  SOFT_HIGH_IO, OPS_MAINTENANCE, OPS_RATE_LIMIT             - SOFT

POST_ACTION_RULES (run in Validate, after execution):
  POST_DATA_INTEGRITY, POST_SERVICE_CONTINUITY              - HARD
```

`GuardrailEngine.evaluate(ctx)` runs `ALL_RULES`; `.evaluate_post_action(ctx)`
runs `POST_ACTION_RULES` against a `PostActionContext` (needs
`data_integrity_ok`/`service_continuity_ok` from the validator's output, not
the pre-action context). Both share `_run_rules`, which sorts violations
hard-before-soft (the "safety > operational > efficiency" conflict
resolution from the design doc is implemented as this sort order - a hard
violation always blocks regardless of how many soft ones also fired).

`src/guardrails/adapter.py` bridges this typed engine to the agent's
dict-based `GuardrailEvaluator`/`PostActionGuardrailEvaluator` seams.
The counters it reads (concurrent drains, actions in the last hour) live behind
the `OperationalState` protocol (`src/guardrails/operational_state.py`), with
three backends:

| Backend | Module | Use |
|---|---|---|
| `sqlite` (default) | `sqlite_operational_state.py` | The running service: one file (`data/audit/guardrail_state.sqlite`) shared by the API, the sweep and agent processes on one host, kept across restarts |
| `redis` | `redis_operational_state.py` | The same, across hosts |
| `in_memory` | `operational_state.py` | One process. `make agent-fleet` and the replay demo pass their own, so a batch run is deterministic and never moves the service's counters |

When the rules pass, the adapter records the action with `reserve()`, which
checks the drain limit and records in one atomic step: `BEGIN IMMEDIATE` in
SQLite, one Lua script in Redis, a lock in memory. If another caller took the
last drain slot (or moved the hourly count) between the rule check and the
reservation, the rules run again on the counts the reservation saw, so the
result is blocked by `HARD_MAX_DRAINS` rather than let through. `release()`
undoes a reservation for an action that will not run. Drains are leases
(`drain_lease_hours`, 4 by default) that end at `complete_drain()` or expiry,
so an unreported completion cannot hold the only drain slot for ever; the
in-memory backend keeps drains without a lease unless one is given.
`build_operational_state(settings)` builds the configured backend; a caller
that passes `operational_state=` to `build_guardrail_evaluator` always wins.
Tests get a fresh SQLite file each (`tests/conftest.py`).

**Defense in depth, on purpose**: a low-confidence or stale-telemetry
destructive action is caught *twice* - once at the Plan/action-tier layer
(`src/models/action_tiers.py::determine_action_tier` downgrades it to
`cordon` before guardrails even run) and again at the guardrail layer
(`FEATURE_CONFIDENCE`/`TELEMETRY_FRESHNESS`, in case the first layer is ever
bypassed or misconfigured). `tests/chaos/test_chaos_scenarios.py` documents
and exercises this explicitly - don't "simplify" it down to one layer.

---

## 8. Fleet simulator (`src/simulator/`)

`FleetSimulator` holds `Drive`/`Node`/`ReplicationGroup` and a state machine
(`DriveState`: HEALTHY → DEGRADED → PREDICTED_FAILURE → CORDONED/MIGRATED/
DRAINED → REPLACED/RECOVERED, or → FAILED). `is_last_healthy_node_in_domain`
and `quorum_ok_after_drain` mirror exactly what the guardrail engine's
`HARD_NO_LAST_NODE`/`HARD_QUORUM` rules check - when wiring a real fleet
provider, these two methods (or their equivalents) are what feed those
guardrails.

`apply_action(simulator, action, fail_hook=...)` executes cordon/migrate/
drain and rolls back to the prior state on an injected `ExecutionError`
(the compensating action). `fail_hook` is the chaos-injection seam:
`src/simulator/chaos.py` provides `make_action_timeout_hook` (fails specific
`action_id`s) and `make_flaky_hook` (fails with a probability, seeded via a
`numpy.random.Generator` for determinism in tests).

---

## 9. Reliability checker (`src/reliability/`)

```text
BaseScore   = 0.40·Correctness + 0.30·Timeliness + 0.30·Necessity
TrustScore  = BaseScore × SafetyMultiplier × GuardrailMultiplier
SafetyMultiplier    = 0 on data-loss/quorum breach, else 1
GuardrailMultiplier = 0 hard violation, 0.5 soft violation, 1.0 none
```

- `checks.py`: `check_correctness`/`check_necessity`/`check_timeliness`
  return `None` (never a default `0`/`1`) when the label is censored -
  callers must handle `None` explicitly, not coerce it.
- `multipliers.py`: the two multipliers above, plus
  `guardrail_severity_from_violations` (worst-of a violation list) and
  `safety_violation_from_validation`.
- `trust_score.py`: `compute_provisional_trust_score` uses the model's own
  `p_fail` as a *necessity proxy* (true necessity/correctness/timeliness
  aren't knowable until the label horizon resolves).
  `compute_final_trust_score` uses the real checks - **it vetoes on the
  guardrail severity recorded at decision time, even if a human later
  approved and executed the action anyway.** This is intentional: trust
  score measures the automated decision's quality, not whether a human
  overrode it. If you're surprised a trust score is `0.0` for an executed
  action, check `guardrail_result` for a hard violation before assuming a
  bug.
- `audit.py::build_provisional_assessment` merges pre-action and post-action
  guardrail violations before computing severity, and generates the
  human-readable explanation lines shown in the dashboard/audit trail.
- `batch.py::resolve_final_trust_scores` is the "async evaluation" step; the
  sweep job runs it (below). It joins on `(drive_id, date, horizon_days)` and
  skips anything without a matching non-censored label (they stay
  provisional-only until a later run finds one).
- `drift.py`: PSI-based feature/prediction drift (`population_stability_index`,
  `build_drift_report`). The 0.1/0.25 thresholds are parameters, and
  `min_values` marks a feature with too few values `too_few_values` so it
  cannot set `retrain_recommended`: ten quantile bins over a dozen daily shares
  leave bins empty, and the 1e-6 floor then gives PSI near 8 on unchanged
  shares (runbook 1.1.9). Nothing acts on the flag; it is reported.

**The sweep job** (`src/agent/sweep.py`, `pipelines/run_sweep.py`, `make
sweep`). One idempotent pass, meant for a timer (`deploy/systemd/
disk-agent-sweep.{service,timer}` every 15 minutes, or
`deploy/cron/sweep.crontab.example`). It opens the API's own graph, checkpoint
file, audit store and guardrail counters (`src/agent/service.py`), so it runs
beside `make api`, and a file lock (`sweep.lock_path`) makes an overlapping
pass exit 0 at once. Steps, each reported and none stopping the others:

| Step | What |
|---|---|
| `review_timeouts` | `AgentOrchestrator.expire_overdue`: reviews past their SLA are claimed `expired` by `system:timeout` and resumed with the weaker of the proposed tier and cordon |
| `stuck_resumes` | `retry_resume` for every `failed` resume and every `pending_resume` older than `stuck_resume_minutes` |
| `audit_trust` | Final trust scores for audit-store decisions whose label is final in the gold labels; read with a filter on the decisions' (drive, date, horizon) keys; written once each to `trust_resolutions` (decisions stay append-only) |
| `knowledge` | `KnowledgeBase.resolve_outcomes(as_of)` and `resolve_trust_scores()` on `sweep.knowledge_path` |
| `guardrail_state` | `prune()`: expired drain leases and hour-old action rows |
| `drift` | `KnowledgeBase.drift_report`: fixed reference window against the trailing `current_days` up to the latest scored day, written to `drift_<end>.json` only for a new end day |

Nothing reads a date on or after the first test day unless
`sweep.allow_test_outcomes` is true: `as_of` and the drift window are capped
at the day before, and audit decisions dated in the test period are skipped.
The API's decisions come from the two-drive demo fleet, wall-clock dated with
made-up drive ids, so `audit_trust` never resolves them; it is tested on
fixtures with real keys. Real final trust scores come from the knowledge
store. Reports go to `data/audit/sweep/` (gitignored).

---

## 10. API & dashboard (`src/api/`, `src/dashboards/`)

`src/api/main.py`'s `lifespan` handler compiles the agent graph **once**,
against `AgentSettings.load().checkpoint_path` (a real SQLite file, not
`:memory:` - a paused thread must survive an API process restart). It
defaults to `build_demo_dependencies()` (the same hardcoded two-drive demo
fleet as `make agent-demo`), but compiles the graph with the trained model's
tier thresholds (`live_plan_kwargs`). Swap `app.state.orchestrator` for a real
`AgentOrchestrator` (built with real `fleet_state_provider`/`predictor`) to
run against a real fleet/model; `src/agent/fleet.py` is the template.

`src/api/store.py` has two layers. `InMemoryAuditStore` holds everything in
process and is what the tests use. `SQLiteAuditStore` subclasses it and
writes the audit-critical state through to SQLite - pending actions, their
decisions, the decision trail and the guardrail violations - so those
survive an API restart; it loads them back into memory at construction, so
every read path keeps the in-memory behaviour exactly. `get_store()` (the
FastAPI dependency) returns a process-wide `SQLiteAuditStore` at
`AUDIT_DB_PATH`, default `data/audit/audit.sqlite`.

What still does not survive a restart: the last fleet snapshot and the latest
prediction list, deliberately, since every `run-cycle` rebuilds both. The
class is still a stand-in for the Redis (hot state) + DuckDB/Postgres
(durable trail) split the design docs describe, and its interface is small
enough to reimplement against those without touching `main.py`.

Endpoints:

| Method & path | Purpose |
|---|---|
| `POST /api/v1/agent/run-cycle` | Runs one MAPE-K cycle; records the outcome |
| `GET /api/v1/fleet/state` | Last reported fleet snapshot (404 if none yet) |
| `GET /api/v1/predictions/latest` | Last cycle's per-drive predictions |
| `GET /api/v1/actions/pending` | Approval queue |
| `POST /api/v1/actions/{id}/approve` `/reject` | Claims the action (409 if already decided or expired), settles the guardrail counters, resumes the paused thread (502 if the resume raises; the decision stands) |
| `POST /api/v1/actions/{id}/retry-resume` | Finishes a decided action whose resume failed; safe to repeat |
| `GET /api/v1/audit/decisions` | Full decision history |
| `GET /api/v1/audit/decisions/export?format=csv\|parquet` | Decision history as a downloadable file |
| `GET /api/v1/analytics/failure-rate-by-model-family?horizon_days=N` | DuckDB analytics over the gold Parquet layer |
| `GET /api/v1/reliability/trust-trend` | Provisional/final trust scores over time |
| `GET /api/v1/guardrails/violations` | Flattened violation log |

**Audit export** (`src/reliability/audit_export.py`,
docs/project_plan.md Phase 10 Key Task 6): decisions can carry nested,
heterogeneous fields (`guardrail_result`, `execution_result`, `None` for
either) that don't map cleanly onto a single flat row schema, so
`decisions_to_dataframe` JSON-serializes every non-scalar field to a string
column (keeping it `None` where the field itself is `None`) before handing
the frame to Polars' `write_csv`/`write_parquet` - this is what lets a
single export cover decisions from a mix of pending-review-only and
fully-executed cycles without either format choking on inconsistent
nested shapes.

**DuckDB analytics** (`src/reliability/analytics.py`,
docs/project_plan.md Phase 10 Key Task 3 "Read analytics from DuckDB"):
`duckdb` was a declared but entirely unused dependency - every other read
path in this codebase goes through Polars or the in-memory
`InMemoryAuditStore`. `failure_rate_by_model_family` is the one place it's
used for real: it joins the gold features and labels Parquet files
directly on disk via DuckDB's `read_parquet(...)` (out-of-core - neither
file is loaded into a Polars/pandas DataFrame first) and groups by
`model_family`, which is exactly the "out-of-core SQL over Parquet" role
the design docs describe for it. `GET /api/v1/analytics/
failure-rate-by-model-family` exposes it; it returns `[]` before `make
build-features`/`make build-labels` have been run, rather than erroring.

`src/dashboards/app.py` reads these endpoints via `requests` (not covered by
automated tests - Streamlit apps aren't meaningfully testable under pytest;
verified manually that `streamlit run` boots and serves the page). It is a
separate process from the API by design (`API_BASE_URL` env var).

---

## 11. Extension recipes

**Add a guardrail rule**: add it to `configs/guardrails.yaml`'s `rules:`
list, write the matching function in `src/guardrails/rules.py`, add it to
`ALL_RULES` or `POST_ACTION_RULES`, and add a unit test in
`tests/unit/test_guardrails.py` covering both the fire and no-fire case.

**Add a gold feature**: add the computation to the relevant
`src/features/*.py` module (or a new one, following the
partition-by-drive_id/time-ordered pattern), wire it into
`pipelines/build_gold_features.py::build_gold_features`, and add an entry to
`src/features/registry.py::build_registry` so it's versioned/audited.

**Swap in a real fleet + model**: write a `fleet_state_provider` returning
`{"fleet_snapshot_id": ..., "drives": [...]}` and a `predictor` returning
`{"drives": [{"drive_id", "p_fail", "feature_confidence", "feature_maturity",
"stale_telemetry", ...}]}` matching the shape `src/agent/demo.py` produces,
then build an `AgentDependencies` with real `executor`/`validator` (calling
your real fleet's cordon/migrate/drain APIs, returning the same shape as
`src/simulator/actions.py::apply_action`). Use `SqliteActionLedger`.

**Add an API endpoint**: follow the existing pattern in `src/api/main.py` -
depend on `get_store`/`get_orchestrator`, never reach into
`app.state.orchestrator` directly from a route (tests override the
dependency, not the module-level `app` object).

---

## 12. Testing strategy

```text
tests/unit/          one file per src module - pure functions, no I/O beyond tmp_path
tests/integration/   agent+guardrails, agent+simulator, agent+API-store; real LangGraph graphs, InMemorySaver/SqliteSaver
tests/chaos/         full-stack scenarios (stale telemetry, correlated failure, action timeout,
                      human-review SLA timeout) + guardrail latency benchmark (<500ms budget)
tests/golden/        synthetic 100-healthy/100-failing dataset; regenerate via
                      tests/golden/generate_golden_dataset.py if the schema changes
tests/property/       Hypothesis property-based tests - invariants (hysteresis streaks,
                      trust-score bounds, calibration bin accounting) checked against
                      arbitrarily generated inputs, not just the hand-picked examples
                      tests/unit/ covers
tests/smoke/         boots the real default wiring (build_demo_dependencies) end-to-end and
                      walks every documented API endpoint once - "does the shipped system work at all"
```

Run everything: `make test`. Run one layer: `make test-unit` /
`make test-integration` / `make test-chaos` / `make test-golden` (alias:
`make data-check`) / `make test-property` / `make smoke`. `make ci` runs exactly what
`.github/workflows/ci.yml` runs (`lint` + `test`), so you can reproduce a CI
failure locally before pushing. `make coverage` runs the full suite under
`pytest-cov` and writes an HTML report to `htmlcov/` (open
`htmlcov/index.html`) - there's no enforced coverage threshold yet, this is
a local diagnostic only.

Every new module should get a same-named test file; every new cross-module
behavior (agent talking to guardrails, guardrails talking to the simulator,
API talking to the orchestrator) should get an integration test that
exercises the *real* collaborators, not mocks of them - the codebase leans
heavily on real `GuardrailEngine`/`FleetSimulator`/`compiled_agent` instances
in tests specifically to catch integration bugs that mocks would hide (this
is how the "human review was a dead end" and "action ledger wasn't
persistent" bugs were actually caught).

**The golden dataset tests a weaker guarantee than the name suggests.**
`tests/golden/test_golden_dataset.py` only checks that
`build_golden_dataset()` itself produces the right shape/labels and
round-trips through Parquet - it does **not** run the golden data through
the real `src/features/*`/`src/labels/*` pipeline and diff against a
checked-in expected-output snapshot. It currently provides zero protection
against a silent change in feature/label values over time. If you need that
guarantee, add a snapshot test that runs `build_gold_features`/
`compute_labels` against the golden dataset and asserts against a committed
expected-output file.

**Smoke tests never touch real project files.** `tests/smoke/test_smoke.py`
calls `build_demo_dependencies(action_ledger=InMemoryActionLedger())` and
uses the default `:memory:` LangGraph checkpoint - running `make smoke`
repeatedly (including in CI) writes nothing to `mlflow/`. If you write a new
test that calls `build_demo_dependencies()`, always pass an explicit
in-memory `action_ledger` unless you specifically intend to exercise the
real persistent one.

### 12.1 End-to-end walkthrough: synthetic data vs. real data

The automated suite (§12 above) is the fast, CI-safe way to know the
system works. This section is for manually walking the *data pipeline*
end-to-end yourself - either entirely offline with synthetic data, or
against real Backblaze data.

#### A. Synthetic data (fast, offline, no download)

**Agent/API loop only, no data pipeline needed:**

```bash
make smoke        # one real MAPE-K cycle + every documented API endpoint, in-memory
make agent-demo   # one real MAPE-K cycle against a hardcoded 2-drive fleet, printed live
```

Both use the real guardrail engine, trust-score math, and LangGraph
graph - just synthetic/hardcoded fleet data instead of a trained model's
real predictions. `make smoke`/`make test` never write to `mlflow/`;
`make agent-demo` does (it uses the real persistent `SqliteActionLedger`
and checkpoint, by design - see `src/agent/demo.py`).

**Full data pipeline, bronze through a real trained model:**

```bash
make ingest-synthetic-stub   # 15 drives spanning configs/model.yaml's splits -> data/bronze/synthetic/
make build-silver            # -> data/silver/{drive_day,canonical_telemetry,drive_metadata}/
make build-features          # -> data/gold/features/part.parquet (~196 columns, ~227 since the 6th priority attribute)
make build-labels            # -> data/gold/labels/part.parquet + dataset_versions/*.json
make train                   # trains, tunes threshold, logs to MLflow, writes a model card
make score-fleet             # batch-scores the current fleet -> data/audit/predictions/
make plots                   # renders calibration/SHAP/imbalance plots -> data/audit/plots/
```

Each stage logs a structured `*_written` event with the row/column count
and output path (`src/logging_config.py`) - use that to confirm each
stage actually produced rows before moving to the next. **This actually
completes end-to-end**, including `make train`: `src/ingest/synthetic_stub.py`
generates 6 healthy drives and 9 failing drives (real degrading
reallocated/pending-sector trajectories, mirroring
`tests/golden/generate_golden_dataset.py`). It **reads
`configs/model.yaml`'s `splits`/`primary_horizon_days` directly** (rather
than hardcoding a second copy of those dates) to derive its own date
range and to place failure dates so every split - `train`, `validation`,
*and* `test` - ends up with both positive and negative labels:
`_failure_dates_covering_every_split` allocates most failures across
`train` (by far the largest bucket, since telemetry starts
`LEAD_DAYS_BEFORE_TRAIN_END` = 400 days before `train_end`) and anchors
(at least) one each at the very end of `validation` and `test`, since a
day-count-proportional spread starves the smaller buckets of any failure
at all - this is exactly what happened the first time `configs/model.yaml`'s
defaults were changed without updating the stub to match, before this
derivation existed. Since the trajectories are noise-free by design,
expect a suspiciously perfect AUPRC (~1.0) - that confirms the *pipeline
plumbing* is correct, not that the model is any good; it isn't a
substitute for validating against real data's actual noise and ambiguity.

Two things this rewrite deliberately fixed, worth knowing about:
- **`failure_date` derivation** (`src/preprocess/failure_events.py::
  derive_failure_date`, wired into `pipelines/build_silver.py`): Backblaze
  (and now the synthetic stub) reports failure as a per-day `0`/`1` flag,
  but `src/labels/event_types.py::classify_event_types` and
  `build_drive_metadata` need a single `failure_date` per drive. Nothing
  converted one into the other before this - meaning a real Backblaze
  failure would never have been classified as `CONFIRMED_FAILURE`, so
  every label would have come out `0` even with a dataset full of real
  failures. This was caught by actually running the pipeline end-to-end,
  not by unit tests exercising each stage in isolation with hand-built
  fixtures.
- **`make score-fleet` needs `feature_maturity` joined in**
  (`src/models/serving.py::join_feature_maturity`): it's a per-drive
  classification that lives only in Silver's `drive_metadata` table, never
  in the Gold features table `score_latest_drive_day` otherwise reads from
  - also only caught by running the real pipeline, since the unit tests
  for `src/models/serving.py` used a hand-built fixture that already had
  the column.

For a synthetic dataset with a different (larger, gold-feature-shaped)
degrading trajectory for ad hoc notebook exploration, see
`tests/golden/generate_golden_dataset.py` (100 healthy + 100 failing
drives, 60 days each) - `make test-golden` is the automated shape-only
regression check on it (§12); it does not run through
`src/features/*`/`src/labels/*`, so it isn't a substitute for the
bronze-through-gold walkthrough above.

Clean up between runs: `make clean-data` (removes everything under
`data/bronze`, `data/silver`, `data/gold`, `data/audit/*/*`, preserving
every `.gitkeep`; never touches `data/raw/` or `mlflow/`). MLflow/agent
runtime state lives under `mlflow/` and is gitignored - remove it by hand
(`rm -rf mlflow/mlruns mlflow/*.db mlflow/mlartifacts`) if you want a
fully clean slate between experiments.

#### B. Real data (Backblaze)

1. **Configure a time period** (§5.0) - nothing downloads by default:

   ```yaml
   # configs/data.yaml
   download:
     backblaze:
       quarters: ["Q1_2025"]   # start with ONE quarter - see the warning below
   ```

2. **Run the full pipeline:**

   ```bash
   make download-backblaze   # streams + extracts the configured quarter(s)
   make ingest-backblaze     # -> data/bronze/backblaze/
   make build-silver
   make build-features
   make build-labels
   make train                # LightGBM/XGBoost, threshold tuning, SHAP, model card, MLflow run
   make score-fleet          # batch-scores the current fleet -> data/audit/predictions/{date}.json
   make plots                # renders calibration/SHAP/imbalance plots -> data/audit/plots/
   ```

   Real Backblaze CSVs must carry `date`, `serial_number`, `model`,
   `capacity_bytes`, `failure` (`src/ingest/backblaze.py::REQUIRED_COLUMNS`)
   - true for every quarterly archive Backblaze has published.

3. **`make score-fleet` output is a standalone batch report. `make
   agent-demo`/`make api` still run against the hardcoded demo fleet**
   (though they now use the trained tier thresholds; `make agent-fleet` runs
   the loop on the real fleet, see §6.5), regardless of whether you've trained a real model
   - see §5.8 for exactly why (the live loop's lean `AgentState` can't
   carry `PredictionOutput`'s full nested `FeatureConfidence`). To see the
   trained model's real predictions, read
   `data/audit/predictions/{date}.json` or the MLflow run directly
   (`configs/model.yaml`'s `mlflow.tracking_uri`).

4. **Disk space warning, from experience**: a single Backblaze quarterly
   archive is roughly 1-1.5GB compressed and expands to several GB of CSV
   across 90+ daily files once extracted. Check `df -h` before configuring
   more than one or two quarters. `make clean-data` deliberately never
   touches `data/raw/` (it's expensive to re-download) - if you need to
   reclaim space from raw archives, remove them manually:
   `rm -rf data/raw/backblaze/_archives data/raw/backblaze/*.csv`.


---

## 13. Known gaps (don't be surprised by these)

Data / model:

- The repository ships no data. The pipeline has been run end to end on real
  Backblaze data from Q4 2025 to Q3 2026 (results in
  `docs/model_status_and_runbook.md`). It is the only data source: SMART-Z
  and cross-dataset evaluation were descoped (ADR 0006).
- The model does not reach the precision target on the real fleet: the
  current model (`6ea7a5bc`) gives 59.9% at 13.3% recall on its test period against a
  68% target, 95% CI [52.5%, 66.3%] (the previous model, `c459046e`, 59.0% at 12.5% on Q3).
  `docs/system_summary.md` section 4.
- Migrate and drain did not operate on the previous model: their lift targets
  converted to precision met only at the very top of the curve (migrate) or not
  at all (drain), so both shared one cutoff that flagged 6 drives in the 62-day Q3 test window (§5.13, runbook 1.9).
  On the current model all four tiers fire, at lift-derived targets that are placeholders (runbook 1.1.9).
- The second-stage model's precision gain is not confirmed - a direct paired
  bootstrap test gives an interval that includes 0, and on Q3 the gain appears
  only below about 20% recall. `docs/model_status_and_runbook.md` §1.2, §1.1.4.
- The sealed evaluation has not been run: the Q3 2026 quarter was used as a
  test set instead (2026-11-06, §5.14). Stability across vendors is not
  measured (SMART-Z was descoped, ADR 0006), and stability over time rests on
  that one further period. The fresh Q4 2026 test is prepared but cannot run
  before its data exists, and pre-registration refuses until `serving.pinned`
  names the model (ADR 0008; runbook 8.1).
- The provisional trust score equals p_fail on any action no check touches, so
  its separation of correct from unnecessary actions (AUROC 0.682 on
  validation decisions, `make trust-validation`) is the model's.
- `predictor` is never backed by the trained Phase 5 model in `demo.py`/the
  API's default wiring - it's a hardcoded two-drive fixture. Wiring a real
  MLflow-registered model in is the natural next step (see §11).
- `drift.py`'s `retrain_recommended` flag, now written by the sweep job's
  drift step, doesn't trigger anything.
- `src/agent/human_review_timeout.py` (SLA-overdue → safe-fallback logic)
  runs only when the sweep job does: without a timer installed from
  `deploy/`, a pending review waits until someone runs `make sweep`.

Safety-critical defaults:

- **`feature_confidence` was structurally unreachable fleet-wide, now fixed
  (2026-10-09).** Two multiplicative bugs each capped it below the 0.80
  destructive-action floor regardless of a drive's actual telemetry: an
  attribute-coverage denominator counting every priority attribute for every
  drive (so a non-Seagate drive, missing only another vendor's SMART
  187/188, capped at 0.60), and a recency term charging the ordinary daily
  telemetry cadence itself as a full day of staleness (capping every
  drive-day at 0.6065). Measured on the real build, **0% of 62.6 million
  drive-days** cleared the floor before either fix - no migrate or drain was
  ever reachable, fleet-wide, however confident the model's own prediction
  was. Neither was caught by any test, because every guardrail and chaos
  fixture builds drives with every attribute already populated; only real
  data exposed it. Both fixed (`src/features/confidence.py`,
  `src/features/cross_vendor.py::model_expected_attributes`); 86.1% of
  drive-days cleared the floor on that build and 92.8% on the 2026-11-10
  build. `build_gold_features` now refuses to
  produce a gold table where NO drive-day can ever clear it, as a standing
  check against a third bug of this shape. Full account:
  `docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md`.
- **`RuleContext`'s fleet-topology fields default to the *permissive* side
  when not wired**, not the conservative one:
  `is_last_healthy_node_in_domain` defaults to `False` (so `HARD_NO_LAST_NODE`
  can never fire) and `quorum_ok_after_action` defaults to `True` (so
  `HARD_QUORUM` can never fire) - see `src/agent/nodes.py`'s `plan()` and
  `src/guardrails/adapter.py`'s `evaluate()`. `src/agent/demo.py`'s fixture
  never populates either field, so **both of the two hardest safety
  guardrails are silently disabled** in the default demo/API wiring today,
  with no warning or log line. Any real deployment MUST wire real
  fleet-topology data (e.g. from `FleetSimulator.is_last_healthy_node_in_domain`/
  `quorum_ok_after_drain`, §8) into every drive dict the `predictor` returns
  before enabling DRAIN in anything but a demo.

Operational hardening still needed for production:

- **No authentication on the FastAPI service, by decision**
  (`docs/adr/0007-no-authentication-on-the-approval-api.md`). Every endpoint, including approve/reject, is open to any
  caller who can reach the port, so `make api` binds 127.0.0.1 (`API_HOST`
  overrides it). `operator_id`/`reason_code` are self-asserted. The ADR lists
  what a real deployment needs (OIDC or mTLS, identity-derived operator ids,
  role-based approval, TLS).
- **Concurrent requests are locked on one host.** `claim_action`
  (`src/api/store.py`) moves an action out of `pending` atomically (`BEGIN
  IMMEDIATE` in SQLite, a lock in memory), so of N concurrent decisions one
  wins and the rest get 409; the review-timeout sweep claims the same way.
  `AgentOrchestrator` runs one invocation at a time per thread id, in-process.
  Across hosts neither holds: that needs a shared database and Redis counters.
- **Resume failures are recoverable.** The claim stores the resume payload and
  `resume_state` (`none -> pending_resume -> resumed | failed`). A resume that
  raises marks the action `failed` with the error and `_decide()` returns 502;
  `POST .../retry-resume` resumes it again (from the review, or from the last
  checkpoint if a later node raised). A process that dies between finishing a
  thread and writing its decision is marked resumed on retry, not re-recorded.
- **No FastAPI exception handlers.** `run_cycle()` has no try/except at all;
  any exception inside `predictor`/`executor`/`validator`/`guardrail_evaluator`
  produces a raw unhandled-exception 500. `_decide()` catches
  `KeyError` (404), `ValueError`/`ActionConflict` (409) and `ResumeFailed` (502).
- The audit trail now persists (`SQLiteAuditStore`, §10), but nothing prunes
  or rotates it, and the fleet-state/prediction caches are still
  process-local by design.
- No containerization (no Dockerfile/compose), no `.env`/secrets-management
  pattern, no health-check endpoint (`GET /health`), no CORS/rate-limiting.
- `SQLiteAuditStore` holds one connection per process behind a lock and reads
  every call from the database, so the API and the sweep job agree; it is
  correct for processes on one host, not for several hosts.
- No coverage threshold is enforced anywhere (`pytest-cov` is installed but
  only invoked via the local-only `make coverage`, not in CI).
