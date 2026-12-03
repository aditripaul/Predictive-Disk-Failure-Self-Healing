"""Single-shot evaluation of a frozen model on a split no model choice may look at:
the sealed final quarter (`split=sealed`) or the pre-registered fresh test period
(`split=fresh`; docs/adr/0008-fresh-test-preregistration-and-look-counting.md).
Cross-dataset evaluation on SMART-Z is out of scope (ADR 0006).

Nothing is re-chosen here. For an MLflow run, thresholds, the calibrator, the
feature list and the two-stage model come from its `frozen_spec.json`; for a
frozen stacked scorer (`--model-dir`), from its own folder (`stack.json` and
`agent_thresholds_stack_*.json`; it has no calibrator). The result file is
written once per (split, model); a second call refuses, because a second look
at the same split is another comparison.

    uv run python pipelines/evaluate_frozen.py --run-id <mlflow run id> --split sealed
    uv run python pipelines/evaluate_frozen.py --split fresh --period q4_2026 --frame F

The fresh split takes its model from the manifest, never from an argument, and
refuses unless the manifest (`fresh_test.manifest_path`) is committed, unchanged
and still matches every file it hashes, and unless the period has no
confirmatory look yet. The look is logged as `kind="confirmatory"` with the
manifest's sha256, before the result is written.

Both splits are capped at the last day of data minus the horizon
(`src/labels/splits.py::evaluation_date_cap`): a later row keeps a positive
label when the drive fails but has no label (and is dropped) when it does not.
The last day of data is `configs/data.yaml` `sources.backblaze.end_date`
unless `--last-data-day` says otherwise.

The frame is the joined features and labels that `make train` assembles; for
a new period, build it without training:
`uv run python pipelines/train_model.py --stage assemble --work-dir <dir>`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

import mlflow
from pipelines.train_model import _build_feature_arrays, _row_group_parts, _write_id_columns
from src.labels.splits import evaluation_date_cap
from src.models.access_log import count_test_accesses, record_test_access
from src.models.calibration import IsotonicCalibrator
from src.models.evaluation import compute_calibration, drive_level_metrics
from src.models.features import select_feature_columns
from src.models.preregistration import (
    PreregistrationError,
    load_verified_manifest,
    manifest_sha,
)
from src.models.training import predict_proba_positive
from src.models.two_stage import TWO_STAGE_ARTIFACT, TwoStageModel, load_two_stage
from src.models.uncertainty import drive_level_bootstrap_ci

ALLOWED_SPLITS = ("sealed", "fresh")
RESULTS_DIR = Path("data/audit/frozen_evaluations")
MODEL_CONFIG_PATH = Path("configs/model.yaml")
DATA_CONFIG_PATH = Path("configs/data.yaml")


def score_frozen(
    *,
    spec: dict[str, Any],
    model: Any,
    two_stage: TwoStageModel | None,
    x: np.ndarray,
    y: np.ndarray,
    drive_ids: np.ndarray,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Every number the frozen run promises, on one split, with no thresholds
    or calibration fitted here. Pure: the caller supplies the arrays."""
    if len(y) == 0:
        raise ValueError("the split has no labeled rows")
    if x.shape[0] != len(y) or len(drive_ids) != len(y):
        raise ValueError("features, labels and drive ids must be row-aligned")

    scores = predict_proba_positive(model, x)
    if two_stage is not None:
        scores = two_stage.final_scores(x, scores)
    threshold = float(spec["drive_threshold"])
    calibrator = (
        IsotonicCalibrator.from_dict(spec["calibrator"]) if spec.get("calibrator") else None
    )

    tiers: dict[str, Any] = {}
    for tier, tier_threshold in spec["action_tier_thresholds"].items():
        tiers[tier] = (
            None
            if tier_threshold is None
            else {
                "threshold": float(tier_threshold),
                "drive": drive_level_metrics(drive_ids, y, scores, float(tier_threshold)),
            }
        )

    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "evaluated_failure_rate": float(y.mean()),
        "drive_threshold": threshold,
        "drive": drive_level_metrics(drive_ids, y, scores, threshold),
        "drive_bootstrap_ci": drive_level_bootstrap_ci(
            drive_ids, y, scores, threshold, n_boot=n_boot
        ),
        "action_tiers": tiers,
        "calibrated_calibration": None
        if calibrator is None
        else compute_calibration(y, calibrator.transform(scores)),
    }


def _load_model(run_id: str, model_type: str) -> Any:
    uri = f"runs:/{run_id}/model"
    if model_type == "xgboost":
        return mlflow.xgboost.load_model(uri)
    return mlflow.lightgbm.load_model(uri)


def _latest_frame() -> Path:
    frames = sorted(Path("data/tmp").glob("train_model_frame_*/frame.parquet"))
    if not frames:
        raise SystemExit("no assembled frame under data/tmp; run make train first")
    return frames[-1]


def load_stack_scorer(model_dir: Path, frame_columns: pl.Schema) -> tuple[dict, Any, TwoStageModel]:
    """A frozen stacked scorer as `score_frozen` takes it: a spec from its own
    threshold file (no calibrator), Stage 1, and the two-stage model. Its Stage 1
    was fitted on unnamed columns, so the feature list is the frame's feature
    columns, as the agent scores (src/agent/fleet.py::score_snapshot); the count
    must match what Stage 1 was fitted on."""
    from src.models.stacking import load_stacked_two_stage

    (thresholds_file,) = sorted(model_dir.glob("agent_thresholds_stack_*.json"))
    tiers = json.loads(thresholds_file.read_text())
    two_stage = load_stacked_two_stage(model_dir)
    feature_columns = select_feature_columns(pl.DataFrame(schema=frame_columns))
    expected = getattr(two_stage.stage1, "n_features_in_", len(feature_columns))
    if len(feature_columns) != expected:
        raise SystemExit(
            f"the frame has {len(feature_columns)} feature columns but {model_dir} Stage 1 "
            f"was fitted on {expected}: refusing to score a mismatched frame"
        )
    spec = {
        "model_type": "stack",
        "two_stage": True,
        "horizon_days": json.loads((model_dir / "freeze_report.json").read_text())["horizon_days"]
        if (model_dir / "freeze_report.json").exists()
        else None,
        "drive_threshold": tiers["threshold"],
        "action_tier_thresholds": tiers["action_tiers"],
        "calibrator": None,
        "feature_columns": feature_columns,
    }
    return spec, two_stage.stage1, two_stage


def last_data_day() -> dt.date:
    data_config = yaml.safe_load(DATA_CONFIG_PATH.read_text())
    return dt.date.fromisoformat(str(data_config["sources"]["backblaze"]["end_date"]))


def _fresh_preconditions(
    model_config: dict[str, Any], period: str | None
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """The fresh block and verified manifest, or exit: wrong period, unregistered or
    changed manifest, or a confirmatory look already taken."""
    block = model_config.get("fresh_test") or {}
    if not block:
        raise SystemExit("configs/model.yaml has no fresh_test block")
    if period != block.get("period_id"):
        raise SystemExit(
            f"--period {period!r} is not fresh_test.period_id ({block.get('period_id')!r})"
        )
    manifest_path = Path(block["manifest_path"])
    try:
        manifest = load_verified_manifest(manifest_path)
    except PreregistrationError as exc:
        raise SystemExit(f"refusing the fresh evaluation: {exc}") from exc
    looks = looks_for_period(period)
    if looks >= int(manifest.get("max_looks", block.get("max_looks", 1))):
        raise SystemExit(
            f"period {period} already has {looks} confirmatory look(s) in the access log; "
            "the pre-registered evaluation is single-shot"
        )
    return block, manifest, manifest_path


def looks_for_period(period: str) -> int:
    """Confirmatory looks logged for `period`. Selection and demo looks at other
    periods do not spend it."""
    return count_test_accesses(kind="confirmatory", period=period)


def evaluate(
    run_id: str | None,
    split: str,
    frame_path: Path,
    n_boot: int,
    *,
    period: str | None = None,
    model_dir: Path | None = None,
    data_end: dt.date | None = None,
) -> dict[str, Any]:
    if split not in ALLOWED_SPLITS:
        raise SystemExit(f"split must be one of {ALLOWED_SPLITS}, got {split!r}")
    model_config = yaml.safe_load(MODEL_CONFIG_PATH.read_text())
    test_split = model_config.get("splits", {}).get("test_split", "test")
    if split == "sealed" and test_split == "sealed":
        raise SystemExit(
            "configs/model.yaml splits.test_split is 'sealed': the sealed window is "
            "being used as an ordinary test set (Q3 2026, since 2026-11-06), so a "
            "single-shot frozen evaluation of it would not be one. The fresh test is "
            "--split fresh (ADR 0008)."
        )

    manifest: dict[str, Any] | None = None
    manifest_path: Path | None = None
    label_split = split
    if split == "fresh":
        block, manifest, manifest_path = _fresh_preconditions(model_config, period)
        label_split = str(block.get("split_name", "fresh"))
        registered = manifest["model"]
        if (run_id or model_dir) and (
            run_id != registered.get("run_id")
            if registered["kind"] == "mlflow_run"
            else Path(model_dir or "") != Path(registered["path"])
        ):
            raise SystemExit(
                "the fresh split scores the model its manifest registered "
                f"({registered['path']}); drop --run-id / --model-dir"
            )
        if registered["kind"] == "mlflow_run":
            run_id, model_dir = registered["run_id"], None
        else:
            run_id, model_dir = None, Path(registered["path"])
    if (run_id is None) == (model_dir is None):
        raise SystemExit("give exactly one of --run-id and --model-dir")

    model_name = run_id or Path(model_dir or "").name
    out_path = RESULTS_DIR / (
        f"{split}__{model_name}.json"
        if split == "sealed"
        else f"{split}_{period}__{model_name}.json"
    )
    if out_path.exists():
        raise SystemExit(
            f"{out_path} exists: the {split} split was already evaluated with "
            f"{model_name}. This evaluation is single-shot."
        )

    if model_dir is not None:
        spec, model, two_stage = load_stack_scorer(
            Path(model_dir), pl.read_parquet_schema(frame_path)
        )
    else:
        assert run_id is not None
        spec = mlflow.artifacts.load_dict(f"runs:/{run_id}/frozen_spec.json")
        model = _load_model(run_id, spec["model_type"])
        two_stage = load_two_stage(run_id, model) if spec["two_stage"] else None
        if spec["two_stage"] and two_stage is None:
            raise SystemExit(
                f"run {run_id} is frozen as two-stage but has no {TWO_STAGE_ARTIFACT} "
                "artifact; refusing to evaluate Stage 1 alone (this evaluation is single-shot)."
            )

    horizon = int(spec.get("horizon_days") or model_config["primary_horizon_days"])
    date_cap = evaluation_date_cap(model_config, split, data_end or last_data_day(), horizon)

    feature_columns: list[str] = spec["feature_columns"]
    id_columns = ["drive_id"]
    select_columns = [*feature_columns, "label", *id_columns]
    work = frame_path.parent / f"_frozen_{split}"
    if work.exists():
        shutil.rmtree(work)
    parts_dir = work / "parts"
    parts_dir.mkdir(parents=True)
    try:
        parts = _row_group_parts(
            frame_path,
            split_name=label_split,
            select_columns=select_columns,
            read_columns=sorted({*select_columns, "split", "date"}),
            extra_predicate=pl.col("date") <= date_cap,
            tmp_dir=parts_dir,
        )
        if not parts:
            raise SystemExit(f"the frame has no rows with split={label_split!r} up to {date_cap}")
        x_path = work / "x.npy"
        _, y = _build_feature_arrays(parts, feature_columns, out_path=x_path)
        ids_path = work / "ids.parquet"
        _write_id_columns(parts, id_columns, ids_path)
        x = np.load(x_path, mmap_mode="r")
        drive_ids = pl.read_parquet(ids_path)["drive_id"].to_numpy()
        result = score_frozen(
            spec=spec,
            model=model,
            two_stage=two_stage,
            x=x,
            y=np.asarray(y),
            drive_ids=drive_ids,
            n_boot=n_boot,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # Record the look before writing its result, so no result exists unlogged.
    extra: dict[str, Any] = {"split": split, "date_cap": date_cap.isoformat()}
    if split == "fresh":
        assert manifest_path is not None
        extra |= {"period": period, "manifest_sha256": manifest_sha(manifest_path)}
    record_test_access(
        variant=f"frozen:{model_name}",
        purpose=f"frozen evaluation, split={split}",
        kind="confirmatory" if split == "fresh" else "selection",
        extra=extra,
    )
    result = {
        "split": split,
        "period": period,
        "run_id": run_id,
        "model_dir": None if model_dir is None else str(model_dir),
        "evaluated_at": dt.datetime.now(dt.UTC).isoformat(),
        "horizon_days": horizon,
        "date_cap": date_cap.isoformat(),
        "manifest_sha256": extra.get("manifest_sha256"),
        **result,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=float))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-id", help="MLflow run id of the frozen model")
    parser.add_argument("--model-dir", type=Path, help="a frozen stacked scorer folder")
    parser.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    parser.add_argument("--period", help="fresh_test.period_id (with --split fresh)")
    parser.add_argument("--frame", type=Path, default=None, help="assembled frame.parquet")
    parser.add_argument("--last-data-day", type=dt.date.fromisoformat, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    frame = args.frame or _latest_frame()
    result = evaluate(
        args.run_id,
        args.split,
        frame,
        args.n_boot,
        period=args.period,
        model_dir=args.model_dir,
        data_end=args.last_data_day,
    )
    print(json.dumps({k: result[k] for k in ("split", "rows", "positives")}, indent=2))
    print(json.dumps(result["drive"], indent=2, default=float), file=sys.stderr)


if __name__ == "__main__":
    main()
