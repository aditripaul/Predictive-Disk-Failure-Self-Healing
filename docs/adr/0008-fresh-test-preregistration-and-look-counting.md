# ADR 0008: Pre-register the fresh Q4 2026 test, pin the served model, and count only confirmatory looks

Status: accepted, 2026-12-03. Implemented; not run (no Q4 2026 data exists yet).

## Context

No period untouched by model choices remains:

- Q3 2026 was sealed, then became the chronological split's test set on
  2026-11-06.
- It has 146 logged model-selection looks (`make test-looks`, 2026-12-03), plus
  demo looks that choose nothing.
- The choices examined on Q3 (the 0.8 Stage 1 net, a survival or stacked Stage 2,
  the horizon) are therefore descriptive. The rules a later period must apply to
  them are in `docs/q3_horizon_and_cascade_run.md` section 6.

Q4 2026 (published early 2027) is the first clean period. Three things stood in
the way of using it once and honestly:

- **The served model moved.** `score-fleet` and the agent loaded the latest
  30-day MLflow run, so a `make train` between now and then would change the
  model being tested without anyone deciding it.
- **Nothing fixed the test in advance.** Thresholds, weights and success
  criteria could be chosen after the data was seen.
- **Every look counted the same.** The single-shot guard was one result file per
  (split, run). It said nothing about other looks at the same period, and the
  sealed split was read without a date cap, which adds failing drives with no
  healthy rows beside them in the last `horizon` days.

## Decision

1. **Pin the served model.** `configs/model.yaml` `serving.pinned` names one
   `frozen_runs/` folder (`src/models/pinned.py`). It can be an MLflow run
   (`frozen_spec.json`, `SHA256SUMS`) or a stacked scorer (`stack.json`,
   `CHECKSUMS.sha256`).
   - Where a run id is needed, precedence is: an explicit argument, then the pin
     (at the primary horizon), then the latest run, logged as unpinned.
   - A stack pin is scored with `--model-dir`; run-id paths refuse it.
   - The pin ships unset: choosing the model is the owner's decision.
2. **Label the period.** Rows dated on or after `fresh_test.start`
   (2026-10-01) get split `fresh` (`src/labels/splits.py`).
   `make check-splits` fails if:
   - `test_split` is `fresh`;
   - the period starts before every test label has resolved;
   - feature statistics reach into it;
   - any training, validation or test row falls inside it.
3. **Pre-register before the data exists.**
   `scripts/preregister_fresh_test.py --period q4_2026 --write` writes
   `preregistration/q4_2026/manifest.json` (`src/models/preregistration.py`),
   which records:
   - the window and cap rule;
   - the sha256 of every file of the pinned folder, verified against its own
     checksum file first;
   - its thresholds and stack weights;
   - hashes of `configs/guardrails.yaml` and `configs/agent.yaml`
     `action_thresholds`;
   - the primary metrics and success criteria, plus the hash of the comparative
     rules document;
   - the bootstrap plan;
   - the look summary at registration.

   It refuses while the pin is unset, if the folder fails its checksums, or once
   any label row is dated in the window.
4. **Evaluate once, against the manifest.**
   `pipelines/evaluate_frozen.py --split fresh --period q4_2026` scores the
   model the manifest names, and nothing passed on the command line. It refuses
   unless all of the following hold:
   - the manifest is committed to git and unchanged since;
   - every hash still matches;
   - the period has no `confirmatory` look yet (`fresh_test.max_looks: 1`).

   The look is logged as `kind="confirmatory"` with the manifest's sha256, before
   the result file is written.
5. **Count looks by kind.** Only `confirmatory` looks at the period spend its
   single look. Selection and demo looks are counted apart
   (`src/models/access_log.py`).
6. **Cap both single-shot splits.** Rows run up to the period's end, but no
   later than the last day of data minus the horizon (`evaluation_date_cap`).
   This closes the known gap for the sealed split too.

## Consequences

- Before Q4 data is downloaded, the owner must set `serving.pinned`, write the
  manifest and commit it. The ordered checklist is in
  `docs/model_status_and_runbook.md` Section 8.1.
- Once registered, the pinned folder, the guardrail config and the action
  thresholds are frozen until the look is taken. Changing any of them means the
  manifest no longer matches, and the evaluation refuses; the honest options are
  then a new, later period or reporting the mismatch.
- The fresh frame is assembled without training
  (`pipelines/train_model.py --stage assemble`). A `make train` after
  registration does not change what is scored, since the manifest names the
  model.
- A stacked scorer has no calibrator, so its result carries no calibrated
  calibration block. Its feature list is the frame's feature columns, checked
  against the count Stage 1 was fitted on.
- The test still measures one quarter of one fleet, and its interval is wide at
  the expected count of failing drives (several hundred). It confirms or refutes
  the registered criterion; it does not settle the Q3 comparisons beyond the
  section 6 rules.
