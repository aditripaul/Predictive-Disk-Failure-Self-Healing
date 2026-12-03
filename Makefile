.PHONY: install lint format install-hooks check-paths check-splits test-looks sweep benchmark-cycle-time cycle-time-validation trust-validation chrono-run chrono-data chrono-train chrono-stack chrono-freeze plot-chrono-split chrono-pit-validation chrono-cost-tiers chrono-knowledge chrono-pack-knowledge chrono-unpack-knowledge agent-pit-validation agent-knowledge pack-knowledge unpack-knowledge test test-unit test-integration test-chaos test-golden test-property \
	data-check smoke coverage ci clean clean-data \
	download-backblaze \
	ingest-backblaze ingest-synthetic-stub build-silver build-features build-labels train experiment-model clean-kept full-experiment full-pipeline \
	build-sequences train-lstm train-sequence train-merged train-all agent-models merged-tables tune-blend-weights recall-policy pack-merged-scores unpack-merged-scores score-fleet plots \
	agent-demo agent-fleet agent-pit family-calibration plot-late-hits dashboard api final-report \
	demo-q3-scores demo-q3-replay demo-q3 demo-q3-app

# --- setup -----------------------------------------------------------------

install:
	uv sync --extra dev

# --- code quality ------------------------------------------------------------

lint:
	uv run ruff check .
	uv run mypy src data_contracts

format:
	uv run ruff format .
	uv run ruff check --fix .

# No absolute paths in commits (scripts/check_no_absolute_paths.py).
# `install-hooks` points git at scripts/githooks (pre-commit, commit-msg);
# `check-paths` checks the staged changes, or a range: make check-paths RANGE=main..HEAD
install-hooks:
	git config core.hooksPath scripts/githooks

check-paths:
	python3 scripts/check_no_absolute_paths.py $(if $(RANGE),--range $(RANGE),)

# Train, validation and test stay separate under configs/model.yaml splits (docs/dataset_strategy.md 9.5).
# make check-splits ARGS="--horizon-days N"   # N must be in horizons_days (only 30 under the current split)
check-splits:
	uv run python scripts/check_split_separation.py $(ARGS)

# Logged test-split looks by kind: selection (could influence a model choice), demo, confirmatory.
test-looks:
	uv run python scripts/report_test_looks.py $(ARGS)

# The chronological split run (docs/model_status_and_runbook.md section 1.1.9), configs/model.yaml `splits`.
# `chrono-run` does everything and logs each step to data/audit/chrono_logs/ (about 105 minutes;
# CHRONO_LOGS=<dir> to log elsewhere). It REPLACES data/gold/, which the drive-holdout design also reads.
# The steps alone, in order (do not use make -j):
#   make chrono-data                                   # build-features, build-labels, check-splits (about 30 minutes)
#   make chrono-train                                  # 30-day LightGBM two-stage; prints work_dir_kept (about 20 minutes)
#   make chrono-stack CHRONO_WORK_DIR=data/tmp/train_model_frame_<id>   # Stage 2: LightGBM, Cox, stack (about 30 minutes)
#   make chrono-freeze CHRONO_WORK_DIR=data/tmp/train_model_frame_<id> CHRONO_SEED=<0|1|2>  # freeze that seed's LightGBM, Cox and stack Stage 2 as scorers (validation only)
#   make chrono-pit-validation                         # the agent's point-in-time baseline on validation, four arms (about 3 minutes)
#   make chrono-cost-tiers                             # lift against cost tiers in net value, validation only (about 2 minutes)
#   make chrono-knowledge                              # the knowledge store: build, check, coverage, drift (about 8 minutes)
#   make plot-chrono-split                             # the six figures of docs/figures/chrono_split/
CHRONO_TAG ?= chrono_h30
CHRONO_OUT ?= data/audit/stack_chrono_h30
CHRONO_SEED ?= 0
CHRONO_FREEZE ?= frozen_runs/stack_chrono_h30_seed$(CHRONO_SEED)
chrono-run:
	bash scripts/run_chrono_split.sh

chrono-data:
	$(MAKE) build-features
	$(MAKE) build-labels
	$(MAKE) check-splits

chrono-train:
	$(MAKE) train TRAIN_TAG=$(CHRONO_TAG) TRAIN_ARGS="--horizon-days 30 --keep-work-dir --save-scores"

# Also saves each seed's stack, with Stage 1 and the LightGBM and Cox Stage 2, to $(CHRONO_OUT)/models/seed<k>_net<net>/
# (experiment_model's default for a run with the stack kind; refuses to start if that folder exists).
chrono-stack:
	@test -n "$(CHRONO_WORK_DIR)" || { echo "set CHRONO_WORK_DIR to the work_dir_kept path that make chrono-train printed"; exit 2; }
	$(MAKE) experiment-model EXPERIMENT_ARGS="--work-dir $(CHRONO_WORK_DIR) --variants --skip-baseline --two-stage --stage2-kinds lightgbm cox stack --two-stage-out $(CHRONO_OUT)"

# Freezes Stage 1, the LightGBM and Cox Stage 2 and their stack (CHRONO_SEED, net 0.8) as a scorer with its validation
# tiers, refitted from the kept work dir on validation rows only (the test matrix is never opened), and refused unless
# the refit reproduces CHRONO_OUT's report. Never overwrites: remove CHRONO_FREEZE or point it elsewhere to redo.
chrono-freeze:
	@test -n "$(CHRONO_WORK_DIR)" || { echo "set CHRONO_WORK_DIR to the work_dir_kept path that make chrono-train printed"; exit 2; }
	uv run python scripts/freeze_stack_scorer.py --work-dir $(CHRONO_WORK_DIR) --seed $(CHRONO_SEED) --net 0.8 \
		--reference $(CHRONO_OUT)/experiment_two_stage.json --out $(CHRONO_FREEZE) \
		--scores-out data/tmp/stack_scores/scores_chrono_h30_seed$(CHRONO_SEED).parquet \
		--cascade-scores data/tmp/lightgbm_scores_h30_$(CHRONO_TAG).parquet --name stack_chrono_h30_seed$(CHRONO_SEED)

plot-chrono-split:
	uv run python scripts/plot_chrono_split.py $(ARGS)

# --- the Q3 replay demo (docs/demo_q3_replay.md) ------------------------------------------------
# A day-by-day replay of the whole of Q3 2026, 07-01..09-30 (configs/demo.yaml): the frozen seed-0
# stack scores every reporting drive every day (once; cached per day in DEMO_SCORES, re-runs reuse
# it), the agent acts on a simulated fleet, real failures land on their dates, and a Streamlit app
# plays it back or steps it live. demo-q3-scores also makes the point-in-time report behind the
# app's precision / recall panel, on the days whose 30-day outcome is observable (07-01..08-31).
# Test-window data: scoring records test looks, each replay run one more. Illustrative, not evidence.
#   make demo-q3          # scores (a few minutes the first time) + replay bundle
#   make demo-q3-app      # the Streamlit demo
DEMO_SCORER := frozen_runs/stack_chrono_h30_seed0
DEMO_SCORES := data/tmp/demo_q3/daily_scores
DEMO_PIT := data/tmp/demo_q3/pit_daily
DEMO_OUT := data/demo/q3_replay
demo-q3-scores:
	uv run python pipelines/score_replay_days.py --start-date 2026-07-01 --end-date 2026-09-30 \
		--model-dir $(DEMO_SCORER) --out-dir $(DEMO_SCORES)
	uv run python pipelines/run_point_in_time.py --horizon-days 30 --start-date 2026-07-01 --end-date 2026-08-31 \
		--step-days 1 --bootstrap 200 --label stack_chrono_h30_seed0_demo --model-dir $(DEMO_SCORER) \
		--thresholds-path $(DEMO_SCORER)/agent_thresholds_stack_chrono_h30_seed0.json \
		--observations-dir $(DEMO_PIT) --observations-out data/tmp/demo_q3/pit_pooled.parquet --out $(DEMO_OUT)/pit.json $(ARGS)

demo-q3-replay:
	uv run python pipelines/replay_quarter.py --scores-dir $(DEMO_SCORES) --out $(DEMO_OUT) $(ARGS)

demo-q3:
	$(MAKE) demo-q3-scores
	$(MAKE) demo-q3-replay

demo-q3-app:
	uv run streamlit run src/dashboards/demo/app.py

# --- the agent's validation evidence on the chronological run (runbook 1.1.9) ----------------
# Point-in-time snapshots on the validation window, 30-day horizon, and the knowledge store, both from the
# frozen seed-0 stack scorer (CHRONO_FREEZE) and its score table. Validation window only: the horizon of the
# last snapshot (06-16) ends 07-16, the day before the test starts, so no test row is read (the access log
# must not grow). Nine snapshots 3 days apart, 2026-05-23..06-16; every drive reports, there is no drive holdout.
CHRONO_PIT := --horizon-days 30 --start-date 2026-05-21 --end-date 2026-06-16 --step-days 3 \
	--drives-from-split validation --outcome-cutoff 2026-07-16
CHRONO_SCORES := data/tmp/stack_scores/scores_chrono_h30_seed$(CHRONO_SEED).parquet
CHRONO_PIT_OUT := data/audit/agent_pit_validation_chrono_h30
chrono-pit-validation:
	uv run python pipelines/run_point_in_time.py $(CHRONO_PIT) --label stack_chrono_h30_seed$(CHRONO_SEED) \
		--scores-path $(CHRONO_SCORES) --score-column score --model-dir $(CHRONO_FREEZE) \
		--cross-check-dates 2026-06-04 \
		--thresholds-path $(CHRONO_FREEZE)/agent_thresholds_stack_chrono_h30_seed$(CHRONO_SEED).json \
		--out $(CHRONO_PIT_OUT)/stack.json --observations-dir $(CHRONO_PIT_OUT)/stack \
		--observations-out $(CHRONO_PIT_OUT)/stack_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(CHRONO_PIT) --label lightgbm_chrono_h30_seed$(CHRONO_SEED) \
		--scores-path $(CHRONO_SCORES) --score-column score_lightgbm \
		--thresholds-path $(CHRONO_FREEZE)/agent_thresholds_lightgbm_chrono_h30_seed$(CHRONO_SEED).json \
		--out $(CHRONO_PIT_OUT)/lightgbm.json --observations-dir $(CHRONO_PIT_OUT)/lightgbm \
		--observations-out $(CHRONO_PIT_OUT)/lightgbm_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(CHRONO_PIT) --label cox_chrono_h30_seed$(CHRONO_SEED) \
		--scores-path $(CHRONO_SCORES) --score-column score_cox \
		--thresholds-path $(CHRONO_FREEZE)/agent_thresholds_cox_chrono_h30_seed$(CHRONO_SEED).json \
		--out $(CHRONO_PIT_OUT)/cox.json --observations-dir $(CHRONO_PIT_OUT)/cox \
		--observations-out $(CHRONO_PIT_OUT)/cox_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(CHRONO_PIT) --label cascade_6ea7a5bc \
		--scores-path data/tmp/lightgbm_scores_h30_$(CHRONO_TAG).parquet --score-column score \
		--thresholds-path frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/action_tiers.json \
		--out $(CHRONO_PIT_OUT)/cascade.json --observations-dir $(CHRONO_PIT_OUT)/cascade \
		--observations-out $(CHRONO_PIT_OUT)/cascade_observations.parquet $(ARGS)

# Lift tiers against cost tiers (scripts/cost_tier_report.py): the ratios in force (configs/model.yaml
# threshold.cost_model, else the placeholder action_cost_ratio), what each lift tier implicitly assumes, and both tier
# sets on the validation drive table and the point-in-time snapshots. Validation rows only; run chrono-pit-validation
# first. COST_ARGS passes what-if costs, e.g. COST_ARGS="--failure-cost 1000 --action-cost warn=1 cordon=10 ...".
CHRONO_COST_OUT := data/audit/cost_tiers_chrono_h30
chrono-cost-tiers:
	for arm in stack lightgbm cox; do \
		col=score; [ $$arm = stack ] || col=score_$$arm; \
		uv run python scripts/cost_tier_report.py --scores $(CHRONO_SCORES) --score-column $$col \
			--label $${arm}_chrono_h30_seed$(CHRONO_SEED) \
			--thresholds $(CHRONO_FREEZE)/agent_thresholds_$${arm}_chrono_h30_seed$(CHRONO_SEED).json \
			--pit-observations $(CHRONO_PIT_OUT)/$${arm}_observations.parquet \
			--out $(CHRONO_COST_OUT)/$$arm.md $(COST_ARGS) > /dev/null || exit 1; \
	done
	uv run python scripts/cost_tier_report.py --scores data/tmp/lightgbm_scores_h30_$(CHRONO_TAG).parquet \
		--score-column score --label cascade_6ea7a5bc \
		--thresholds frozen_runs/6ea7a5bcfb954deeb4a4208e4d802744/action_tiers.json \
		--pit-observations $(CHRONO_PIT_OUT)/cascade_observations.parquet \
		--out $(CHRONO_COST_OUT)/cascade.md $(COST_ARGS) > /dev/null

# The knowledge store for the same scorer: candidate days 05-21..06-16, presence and failures to 07-16 (the last
# day before the test, so every 30-day outcome resolves), then the self-checks, coverage and drift (reference
# 05-21..06-03, current 06-04..06-16). Run chrono-pit-validation first: its cross-check is one of the checks.
CHRONO_KB := data/audit/agent_knowledge_chrono_h30.sqlite
CHRONO_KB_OUT := data/audit/agent_knowledge_chrono_h30
chrono-knowledge:
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) build --overwrite \
		--scores $(CHRONO_SCORES) --start 2026-05-21 --end 2026-06-16 --presence-end 2026-07-16 \
		--run-dir $(CHRONO_FREEZE) --thresholds-file agent_thresholds_stack_chrono_h30_seed$(CHRONO_SEED).json \
		--horizon-days 30 $(ARGS)
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) check \
		--slice-start 2026-05-28 --pit-report $(CHRONO_PIT_OUT)/stack.json
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) coverage --as-of 2026-06-16
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) drift \
		--reference 2026-05-21:2026-06-03 --current 2026-06-04:2026-06-16

chrono-pack-knowledge:
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) pack

# Restores the packed store to $(CHRONO_KB), checking the gzip's SHA-256 before and the content fingerprint after;
# add ARGS=--overwrite to replace an existing store.
chrono-unpack-knowledge:
	uv run python scripts/build_agent_knowledge.py --knowledge $(CHRONO_KB) --out $(CHRONO_KB_OUT) unpack $(ARGS)

# Trust-score separation (Phase 11): the agent (frozen seed-0 stack scores, its tiers) on each
# of the nine validation snapshot dates of chrono-pit-validation, every candidate decided
# (--cycles 0), then each decision joined to its 30-day label. The provisional trust score's
# AUROC for correct against unnecessary actions, beside p_fail's (src/reliability/separation.py).
# The last outcome horizon ends 2026-07-14, before the first test day; the script refuses
# otherwise. Per-date runs go to data/tmp/ (about 1 MB each); the report to $(TRUST_OUT).
TRUST_DATES := 2026-05-21 2026-05-24 2026-05-27 2026-05-30 2026-06-02 2026-06-05 2026-06-08 \
	2026-06-11 2026-06-14
TRUST_RUNS := data/tmp/trust_separation_validation_h30/runs
TRUST_OUT := data/audit/trust_separation_validation_h30
trust-validation:
	for d in $(TRUST_DATES); do \
		uv run python pipelines/run_agent_fleet.py --start-date $$d --end-date $$d --cycles 0 \
			--knowledge none --progress-every 0 --scores-path $(CHRONO_SCORES) \
			--thresholds-path $(CHRONO_FREEZE)/agent_thresholds_stack_chrono_h30_seed$(CHRONO_SEED).json \
			--out $(TRUST_RUNS)/fleet_$$d.json --overwrite || exit 1; \
	done
	uv run python scripts/analyze_trust_separation.py --runs $(TRUST_RUNS) --out $(TRUST_OUT)

# --- tests -------------------------------------------------------------------
# `test` runs everything; the test-* targets run one layer at a time (see
# docs/developer_guide.md section 12 for what each layer actually exercises).

test:
	uv run pytest

test-unit:
	uv run pytest tests/unit

test-integration:
	uv run pytest tests/integration

test-chaos:
	uv run pytest tests/chaos

test-golden:
	uv run pytest tests/golden

test-property:
	uv run pytest tests/property

data-check: test-golden

smoke:
	uv run pytest tests/smoke

coverage:
	uv run pytest --cov=src --cov=data_contracts --cov=pipelines \
		--cov-report=term-missing --cov-report=html

# `ci` is what .github/workflows/ci.yml runs; use it to reproduce a CI
# failure locally before pushing.
ci: lint test

# --- housekeeping --------------------------------------------------------------
# `clean` only removes caches/build artifacts - never data or MLflow/agent
# runtime state. `clean-data` removes regenerated pipeline outputs
# (bronze/silver/gold/audit) but never raw source data under data/raw/.

clean:
	find . -type d \( -name "__pycache__" -o -name ".pytest_cache" \) -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .mypy_cache .ruff_cache htmlcov .coverage

# Regenerable data only. test_access_log.jsonl is deliberately spared: it is the
# append-only record of every test-split computation (src/models/access_log.py),
# so the comparison count behind a reported result is a fact rather than an
# estimate. Deleting it cannot be undone by re-running the pipeline, and would
# silently reset that count to zero.
clean-data:
	find data/bronze data/silver data/gold data/audit -type f -not -name ".gitkeep" -not -name "test_access_log.jsonl" -delete
	find data/bronze data/silver data/gold data/audit -mindepth 1 -type d -empty -delete

# Removes the kept training work directories left by
# `make train TRAIN_ARGS=--keep-work-dir` (several GB each). Only these
# scratch directories are touched; data/tmp/ otherwise is left alone.
clean-kept:
	rm -rf data/tmp/train_model_frame_*

# The whole comparison in one command: clear old kept work directories, train
# once keeping the arrays, then run the variant, false-alarm and per-family
# comparison on them. Override the experiment with EXPERIMENT_ARGS=... .
FULL_EXPERIMENT_ARGS ?= --variants reg_spw --skip-baseline --per-model 3 --deep-dive reg_spw
full-experiment: clean-kept
	$(MAKE) train TRAIN_ARGS=--keep-work-dir
	$(MAKE) experiment-model EXPERIMENT_ARGS="$(FULL_EXPERIMENT_ARGS)"

# The complete run, raw bronze CSVs to fleet scores and plots, with the model
# comparison included. Assumes the raw files are already downloaded (run
# `make download-backblaze` first). Stops at the first failing step.
full-pipeline:
	$(MAKE) ingest-backblaze
	$(MAKE) build-silver
	$(MAKE) build-features
	$(MAKE) build-labels
	$(MAKE) full-experiment
	$(MAKE) score-fleet
	$(MAKE) plots

# --- data download ---------------------------------------------------------
# Configurable time period, no default quarter is hardcoded: set
# download.backblaze.quarters (or start_quarter/end_quarter) in
# configs/data.yaml, or override per-run with ARGS, e.g.:
#   make download-backblaze ARGS="--quarters Q1_2025 Q2_2025"
#   make download-backblaze ARGS="--start-quarter Q1_2025 --end-quarter Q4_2025"

download-backblaze:
	uv run python pipelines/download_backblaze.py $(ARGS)

# --- data pipeline -------------------------------------------------------------

ingest-backblaze:
	uv run python pipelines/ingest_backblaze.py $(ARGS)

ingest-synthetic-stub:
	uv run python pipelines/ingest_synthetic_stub.py

build-silver:
	uv run python pipelines/build_silver.py

build-features:
	uv run python pipelines/build_gold_features.py

build-labels:
	uv run python pipelines/build_labels.py

# `make train TRAIN_ARGS=--keep-work-dir` keeps the scratch arrays for
# `make experiment-model` (pipelines/experiment_model.py).
# `make train TRAIN_TAG=h30_seed0 TRAIN_ARGS="--keep-work-dir --save-scores"` suffixes
# every file the run writes (report, action tiers, SHAP, model card, saved scores) and
# names the MLflow run, so it does not replace the untagged run's. A tagged run refuses
# to start if its files exist (--overwrite in TRAIN_ARGS to replace). Feed its scores
# to the merged run with MERGED_ARGS="--lightgbm-scores data/tmp/lightgbm_scores_h30_h30_seed0.parquet".
train:
	uv run python pipelines/train_model.py $(if $(TRAIN_TAG),--tag $(TRAIN_TAG)) $(TRAIN_ARGS)

# Refuses to overwrite an existing report/scores/weights; give each run its own
# `--tag` (SEQUENCE_ARGS="--arch tcn --tag s1") or add --overwrite.
train-sequence:
	uv run --extra torch python pipelines/train_sequence_model.py $(SEQUENCE_ARGS)

# `make train-merged MERGED_TAG=h30_seed0` tags every output (report, scores,
# thresholds, boosters) with _h30_seed0 so it does not overwrite another run's, and
# names the MLflow run after it. Extra flags (e.g. --smoke): MERGED_ARGS=... .
# It refuses to start if any output for that tag exists (add --overwrite via
# MERGED_ARGS to replace), and never writes the files `make train` produces.
train-merged:
	uv run python pipelines/train_merged_models.py $(if $(MERGED_TAG),--tag $(MERGED_TAG)) $(MERGED_ARGS)

# A train-merged score table is about 1 GB, over GitHub's 100 MB file limit. Pack it
# into parts under 50 MB (drops the recomputable blend columns, stores the sequence
# nets' scores as exact float32) and rebuild it; the pack is verified equal to the
# original before it finishes. Both refuse to overwrite existing output (add
# --overwrite via PACK_ARGS).
#   make pack-merged-scores SCORES=data/tmp/merged/merged_scores_h30_h30_seed0.parquet \
#       PACK_DIR=frozen_runs/<run id>/scores
#   make unpack-merged-scores PACK_DIR=frozen_runs/<run id>/scores \
#       OUT=data/tmp/merged/merged_scores_rebuilt.parquet
pack-merged-scores:
	@test -n "$(SCORES)" -a -n "$(PACK_DIR)" || { echo "usage: make pack-merged-scores SCORES=<parquet> PACK_DIR=<dir>"; exit 2; }
	uv run python scripts/pack_merged_scores.py pack $(SCORES) $(PACK_DIR) $(PACK_ARGS)

unpack-merged-scores:
	@test -n "$(PACK_DIR)" -a -n "$(OUT)" || { echo "usage: make unpack-merged-scores PACK_DIR=<dir> OUT=<parquet>"; exit 2; }
	uv run python scripts/pack_merged_scores.py rebuild $(PACK_DIR) $(OUT) $(PACK_ARGS)

# The whole merged-approach comparison under one tag: LightGBM (keeping the training
# arrays and saving scores), the LSTM, the TCN, then train-merged on exactly those
# outputs. Each step is the individual target with the tag threaded through, so the
# steps can also be run one at a time (to resume after a failure, run the remaining
# ones: a tagged step refuses to overwrite its own earlier outputs).
#   make train-all RUN_TAG=h30_seed0              # about 2.5 to 3 hours on this data
#   make train-all RUN_TAG=h30_seed0 HORIZON=30   # HORIZON defaults to 30
# Leaves the kept training arrays (several GB) in data/tmp/; `make clean-kept` removes them.
HORIZON ?= 30
train-all:
	@test -n "$(RUN_TAG)" || { echo "usage: make train-all RUN_TAG=<tag>  (e.g. h30_seed0)"; exit 2; }
	$(MAKE) train TRAIN_TAG=$(RUN_TAG) TRAIN_ARGS="--horizon-days $(HORIZON) --keep-work-dir --save-scores"
	$(MAKE) train-sequence SEQUENCE_ARGS="--arch lstm --horizon-days $(HORIZON) --tag $(RUN_TAG)"
	$(MAKE) train-sequence SEQUENCE_ARGS="--arch tcn --horizon-days $(HORIZON) --tag $(RUN_TAG)"
	$(MAKE) train-merged MERGED_TAG=$(RUN_TAG) MERGED_ARGS="--lightgbm-scores data/tmp/lightgbm_scores_h$(HORIZON)_$(RUN_TAG).parquet --lstm-scores data/tmp/sequence_model/scores_h$(HORIZON)_$(RUN_TAG).npz --tcn-scores data/tmp/sequence_model/scores_h$(HORIZON)_tcn_$(RUN_TAG).npz"

# The agent loop (MAPE-K) once per model of a train-merged run, each with the action tiers
# tuned for that model, then the tables. Window: the test split. One snapshot, no clock,
# so it looks ahead and is not point-in-time (runbook Section 4.7); it records a test access.
#   make agent-models REPORT=data/audit/data_quality_reports/merged_evaluation_report_<tag>.json \
#       SCORES=data/tmp/merged/merged_scores_h30_<tag>.parquet OUT_DIR=data/audit/agent_models_<tag>
#   make merged-tables REPORT=... [AGENT_DIR=data/audit/agent_models_<tag>]
agent-models:
	@test -n "$(REPORT)" -a -n "$(SCORES)" -a -n "$(OUT_DIR)" || { echo "usage: make agent-models REPORT=<report.json> SCORES=<scores.parquet> OUT_DIR=<dir>"; exit 2; }
	uv run python scripts/run_agent_models.py $(REPORT) $(SCORES) $(OUT_DIR) $(AGENT_MODELS_ARGS)

merged-tables:
	@test -n "$(REPORT)" || { echo "usage: make merged-tables REPORT=<report.json> [AGENT_DIR=<dir>]"; exit 2; }
	uv run python scripts/report_merged_tables.py $(REPORT) $(if $(AGENT_DIR),--agent-dir $(AGENT_DIR)) $(TABLES_ARGS)

# Search the weights of a train-merged rank blend on VALIDATION scores (no retraining; reads a
# packed score table). Reads no test data unless TUNE_ARGS=--evaluate-test, which spends one
# recorded test look on the recommended weights.
#   make tune-blend-weights PACK_DIR=frozen_runs/<run id>/scores OUT_DIR=data/audit/blend_weights_<tag>
tune-blend-weights:
	@test -n "$(PACK_DIR)" -a -n "$(OUT_DIR)" || { echo "usage: make tune-blend-weights PACK_DIR=<dir> OUT_DIR=<dir>"; exit 2; }
	uv run python scripts/tune_blend_weights.py $(PACK_DIR) $(OUT_DIR) $(TUNE_ARGS)

# A day-by-day replay of a recall-first alerting policy over a packed train-merged score table: a
# WARN threshold set on validation for RECALL_ARGS="--recall-target 0.6" (a catch needs a warning
# at least --lead-min days before the failure), precision-tuned cordon/migrate/drain tiers with
# --hysteresis k consecutive days. One recorded test look. It picks a looser operating point and
# measures its cost; it does not improve the model's ranking.
#   make recall-policy PACK_DIR=frozen_runs/<run id>/scores OUT_DIR=data/audit/recall_policy_<tag>
recall-policy:
	@test -n "$(PACK_DIR)" -a -n "$(OUT_DIR)" || { echo "usage: make recall-policy PACK_DIR=<dir> OUT_DIR=<dir>"; exit 2; }
	uv run python scripts/run_recall_policy.py $(PACK_DIR) $(OUT_DIR) $(RECALL_ARGS)

experiment-model:
	uv run python pipelines/experiment_model.py $(EXPERIMENT_ARGS)

# Optional LSTM comparison branch (docs/dataset_strategy.md section 16.2).
# Requires `uv sync --extra torch` first - not part of the default install.
build-sequences:
	uv run python pipelines/build_sequences.py

train-lstm:
	uv run python pipelines/train_lstm.py

score-fleet:
	uv run python pipelines/score_fleet.py

# Single-shot evaluation of a frozen run on the sealed quarter:
#   make evaluate-frozen ARGS="--run-id <mlflow run id> --split sealed"
evaluate-frozen:
	uv run python pipelines/evaluate_frozen.py $(ARGS)

plots:
	uv run python pipelines/generate_performance_plots.py

final-report: plots
	uv run python pipelines/generate_final_report.py

# --- services --------------------------------------------------------------

agent-demo:
	uv run python -m src.agent.demo

# The MAPE-K loop against the real gold features and trained model, rather
# than agent-demo's two hardcoded drives (src/agent/fleet.py). Execution is
# still simulated. Pick the window with ARGS:
#   make agent-fleet ARGS="--start-date 2026-06-01"                  # inference
#   make agent-fleet ARGS="--start-date 2026-04-01 --end-date 2026-05-31 --cycles 50"
# The second is a backtest on the test split and records a test-split
# access (src/models/access_log.py).
# Refuses to overwrite --out (default data/audit/agent_fleet_run.json): give a
# run on merged scores its own, e.g. ARGS="--scores-path ... --out data/audit/agent_fleet_merged_h30_seed0.json".
agent-fleet:
	uv run python pipelines/run_agent_fleet.py $(ARGS)

# Fixed-date snapshots: the flagging policy measured the way it would run, on
# the drives reporting that day. Use this, not agent-fleet --score, for any
# precision or recall you intend to quote - the latter looks ahead (runbook
# 4.7). Test-split data, so it is recorded in the test-access log.
#   make agent-pit
#   make agent-pit ARGS="--step-days 3 --bootstrap 2000"
agent-pit:
	uv run python pipelines/run_point_in_time.py $(ARGS)

# Point-in-time baseline on VALIDATION drives for the knowledge-base screen
# (docs/agent_knowledge_base.md, Phase 0): 9 weekly snapshots 2026-01-05..03-02 at the
# 60-day horizon (every horizon ends by 2026-05-01, the end of validation), validation
# holdout drives only, so no test access. Four arms: the frozen stacked Stage 2 (also
# cross-checked against its model on 2026-02-23), the LightGBM and Cox Stage 2 of the
# same refit, and the frozen 60-day LightGBM cascade 804a20ce.
PIT_H60 := --horizon-days 60 --start-date 2026-01-05 --end-date 2026-03-02 --step-days 7 \
	--drives-from-split validation --outcome-cutoff 2026-05-01
STACK_DIR := frozen_runs/stack_h60_seed0
STACK_SCORES := data/tmp/stack_scores/scores_h60_seed0.parquet
PIT_OUT := data/audit/agent_pit_validation_h60
# Drive-holdout design only (runbook 1.1.8): refuses under the chronological split, whose
# `validation` split is a later period of all drives. There, use chrono-pit-validation.
agent-pit-validation:
	uv run python scripts/require_split_design.py drive-holdout --target agent-pit-validation
	uv run python pipelines/run_point_in_time.py $(PIT_H60) --label stack_h60_seed0 \
		--scores-path $(STACK_SCORES) --score-column score --model-dir $(STACK_DIR) \
		--cross-check-dates 2026-02-23 \
		--thresholds-path $(STACK_DIR)/agent_thresholds_stack_h60_seed0.json \
		--out $(PIT_OUT)/stack.json --observations-dir $(PIT_OUT)/stack \
		--observations-out $(PIT_OUT)/stack_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(PIT_H60) --label lightgbm_h60_seed0 \
		--scores-path $(STACK_SCORES) --score-column score_lightgbm \
		--thresholds-path $(STACK_DIR)/agent_thresholds_lightgbm_h60_seed0.json \
		--out $(PIT_OUT)/lightgbm.json --observations-dir $(PIT_OUT)/lightgbm \
		--observations-out $(PIT_OUT)/lightgbm_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(PIT_H60) --label cox_h60_seed0 \
		--scores-path $(STACK_SCORES) --score-column score_cox \
		--thresholds-path $(STACK_DIR)/agent_thresholds_cox_h60_seed0.json \
		--out $(PIT_OUT)/cox.json --observations-dir $(PIT_OUT)/cox \
		--observations-out $(PIT_OUT)/cox_observations.parquet $(ARGS)
	uv run python pipelines/run_point_in_time.py $(PIT_H60) --label cascade_804a20ce \
		--scores-path data/tmp/lightgbm_scores_h60_h60_q1q2_q3.parquet --score-column score \
		--thresholds-path frozen_runs/804a20cec10048abb1bc3ccf510f96e1/action_tiers.json \
		--out $(PIT_OUT)/cascade.json --observations-dir $(PIT_OUT)/cascade \
		--observations-out $(PIT_OUT)/cascade_observations.parquet $(ARGS)

# The agent's knowledge store (docs/agent_knowledge_base.md): build it, pack it into the
# tracked deterministic gzip (data/audit/agent_knowledge_h60/agent_knowledge.sqlite.gz, with its
# SHA-256 and content fingerprint in agent_knowledge_pack.json), or restore and verify it.
# agent-knowledge is for the drive-holdout design only and refuses under the chronological split
# (use chrono-knowledge there); pack and unpack only move the tracked file and are not guarded.
agent-knowledge:
	uv run python scripts/require_split_design.py drive-holdout --target agent-knowledge
	uv run python scripts/build_agent_knowledge.py build --overwrite $(ARGS)
	uv run python scripts/build_agent_knowledge.py check

pack-knowledge:
	uv run python scripts/build_agent_knowledge.py pack

unpack-knowledge:
	uv run python scripts/build_agent_knowledge.py unpack $(ARGS)

# Per-family recalibration, fitted on VALIDATION-window snapshots and judged on
# the test snapshots (runbook 4.10). Makes the validation snapshots first, into
# separate files so the test ones are not overwritten. Built for the quarter-aligned split
# (train_end 2026-02-14); refuses when its validation dates are training rows under the config.
family-calibration:
	uv run python scripts/require_split_design.py after-train --start-date 2026-02-15 --target family-calibration
	uv run python pipelines/run_point_in_time.py --start-date 2026-02-15 --end-date 2026-03-31 \
		--out data/audit/agent_pit_validation.json \
		--observations-out data/audit/agent_pit_validation_observations.parquet
	uv run python scripts/evaluate_family_calibration.py $(ARGS)

# Figures showing that many alerts the 30-day label calls false were early: the
# drive failed in days 31-60 (runbook 4.9). Needs `make agent-pit` first.
#   make plot-late-hits
#   make plot-late-hits ARGS="--tier migrate --max-lanes 20"
plot-late-hits:
	uv run python scripts/plot_late_hits.py $(ARGS)

dashboard:
	uv run streamlit run src/dashboards/app.py

api:
	uv run python pipelines/run_api.py

# One idempotent pass of the sweep job (src/agent/sweep.py): expire overdue reviews, retry
# stuck resumes, resolve final trust scores, prune guardrail leases, write a drift report
# for a new day. Run it on a timer (deploy/systemd/, deploy/cron/); safe beside `make api`.
sweep:
	uv run python pipelines/run_sweep.py

# Loop cycle time (Phase 11; target: snapshot refresh + one MAPE-K cycle p95 <= 300 s,
# configs/agent.yaml loop.target_cycle_time_seconds). The benchmark times the graph on a
# synthetic 355,000-drive fleet; the validation run times the real thing on the 2026-06-16
# validation fleet (latest 30-day model; reads the gold features and scores every drive),
# 200 cycles, and writes the `timing` block to data/audit/cycle_time_validation_h30.json.
benchmark-cycle-time:
	RUN_BENCHMARKS=1 uv run pytest tests/benchmarks/test_cycle_time.py -s -q

cycle-time-validation:
	uv run python pipelines/run_agent_fleet.py --start-date 2026-06-16 --end-date 2026-06-16 \
		--cycles 200 --knowledge none --progress-every 50 \
		--out data/audit/cycle_time_validation_h30.json --overwrite
