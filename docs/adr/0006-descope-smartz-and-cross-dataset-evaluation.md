# ADR 0006: Remove SMART-Z from the pipeline; cross-dataset evaluation is out of scope

Status: accepted, 2026-12-03. Implemented.

## Context

The plan (`docs/project_plan.md` Phases 1, 2 and 11; `docs/dataset_strategy.md` §3.2) used two datasets:
Backblaze for training, and SMART-Z as an external, evaluation-only split (`split=external_smartz`) to test
whether a model trained on one fleet generalizes to other vendors. Objective O1 and final acceptance criterion 2
depend on it.

SMART-Z was never ingested. It has no public bulk download, and access was never obtained.
`data/raw/smartz/` held only a placeholder, and the code was written to an unverified guess at its format:
- **Column names:** `smart_{id}_normalized` was assumed and never checked.
- **Missing fields:** no `failure`, `capacity_bytes` or `drive_model` mapping, so no drive would ever have been
  labelled failed.
- **Duplicates:** no dedup on drive and date.
- **Direction:** the normalized values were read as higher-is-worse, with no inversion configured.

Keeping the code made the system look closer to a cross-dataset evaluation than it was.

## Decision

1. **SMART-Z is removed from the pipeline and the repository.**
   - Deleted: its download and ingest scripts (`pipelines/download_smartz.py`, `pipelines/ingest_smartz.py`,
     `src/ingest/smartz.py`, `download_smartz`) and the `download-smartz` / `ingest-smartz` targets.
   - Removed from config: `sources.smartz` and `download.smartz`.
   - Removed from code: its column template in `src/preprocess/smart_mapping.py`, the vendor-holdout split
     (`apply_vendor_holdout`, `external_smartz`, `vendor_holdout`) and `SourceDataset.SMARTZ`.
   - `make evaluate-frozen` now accepts only `--split sealed`.
2. **Per-source harmonization stays.** `melt_smart_attributes` still maps each source's own column names to the
   canonical attributes. A future source adds one template to `SOURCE_COLUMN_TEMPLATES`, and its tests inject a
   second template to keep that path covered.
3. **Cross-dataset evaluation is out of scope.** The final report records it as `out_of_scope`, not "not yet
   available", and model cards say performance outside the Backblaze fleet is not measured.

## Consequences

- **O1 changes.** "Ingest and harmonize Backblaze and SMART-Z" becomes Backblaze only.
- **Acceptance criterion 2 is descoped.** "Predictions generalize reasonably from Backblaze to SMART-Z" is out of
  scope rather than failed.
- **Phase 11 loses its cross-dataset step.** It keeps the loop cycle time, trust-score separation and a fresh,
  untouched Backblaze period (Q4 2026).
- **One generalization claim stays untested.** No result shows the model works on another operator's fleet. The
  vendor-aware features (`src/features/cross_vendor.py`) compare drives within the Backblaze fleet only.
- **History is unchanged.** Frozen artifacts (`frozen_runs/*/model_card.*`, checksummed) keep their original text.
  The original plan and design sections are kept as written, and their status layers record this decision.

## Alternatives considered

- **Keep the code, unused.** Rejected: it implied a capability that was never tested, on a format that was
  never seen.
- **Substitute another public dataset.** Not pursued. It would need its own ingest, failure definition and
  label rules, and the project's question is answerable on Backblaze alone.
