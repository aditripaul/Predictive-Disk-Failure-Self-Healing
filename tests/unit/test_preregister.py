"""The pinned serving model, the fresh split, pre-registration, and the fresh
evaluation's refusals (ADR 0008)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

import pipelines.evaluate_frozen as frozen
from src.labels.split_checks import check_fresh_test_config
from src.labels.splits import add_chronological_split, capped_end, evaluation_date_cap
from src.models import preregistration as prereg
from src.models.access_log import record_test_access
from src.models.pinned import (
    PinnedModelError,
    describe_pinned,
    resolve_serving_run_id,
    verify_pinned,
)

# --- fixtures ----------------------------------------------------------------------------


def _checksum(folder: Path, name: str = "SHA256SUMS") -> None:
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(folder).as_posix()}"
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != name
    ]
    (folder / name).write_text("\n".join(lines) + "\n")


def _mlflow_run_folder(root: Path, run_id: str = "abc123") -> Path:
    folder = root / run_id
    (folder / "stage1").mkdir(parents=True)
    (folder / "frozen_spec.json").write_text(
        json.dumps({"drive_threshold": 0.9, "action_tier_thresholds": {"warn": 0.5}})
    )
    (folder / "stage1" / "model.bin").write_bytes(b"weights")
    _checksum(folder)
    return folder


def _stack_folder(root: Path) -> Path:
    folder = root / "stack_x"
    folder.mkdir(parents=True)
    (folder / "stack.json").write_text(
        json.dumps({"weights": {"a": 1.0}, "candidate_threshold": 0.1})
    )
    (folder / "agent_thresholds_stack_x.json").write_text(
        json.dumps({"threshold": 0.99, "action_tiers": {"warn": 0.9}})
    )
    _checksum(folder, "CHECKSUMS.sha256")
    return folder


def _config(pinned: str | None, **fresh) -> dict:
    return {
        "primary_horizon_days": 30,
        "serving": {"pinned": pinned},
        "threshold": {"target_precision": 0.68, "target_recall_range": [0.1, 0.5]},
        "splits": {
            "train_end": "2026-05-20",
            "validation_end": "2026-06-16",
            "test_end": "2026-08-31",
            "observation_end": "2026-09-30",
            "test_embargo_days": 30,
            "test_split": "sealed",
            "feature_stats_end": "2026-04-21",
        },
        "fresh_test": {
            "period_id": "q4_2026",
            "split_name": "fresh",
            "start": "2026-10-01",
            "end": "2026-12-31",
            "horizon_days": 30,
            "manifest_path": "preregistration/q4_2026/manifest.json",
            "max_looks": 1,
            **fresh,
        },
    }


# --- pinned model ------------------------------------------------------------------------


def test_both_folder_kinds_are_recognised_and_verified(tmp_path):
    run = describe_pinned(_mlflow_run_folder(tmp_path))
    assert (run.kind, run.run_id) == ("mlflow_run", "abc123")
    assert set(verify_pinned(run)) == {"frozen_spec.json", "stage1/model.bin"}
    stack = describe_pinned(_stack_folder(tmp_path))
    assert (stack.kind, stack.run_id) == ("stack", None)
    verify_pinned(stack)


def test_a_changed_or_unlisted_file_fails_verification(tmp_path):
    folder = _mlflow_run_folder(tmp_path)
    (folder / "stage1" / "model.bin").write_bytes(b"retrained")
    with pytest.raises(PinnedModelError, match="checksum mismatch: stage1/model.bin"):
        verify_pinned(describe_pinned(folder))
    _checksum(folder)
    (folder / "extra.txt").write_text("x")
    with pytest.raises(PinnedModelError, match="not in SHA256SUMS: extra.txt"):
        verify_pinned(describe_pinned(folder))


def test_the_shipped_candidates_verify():
    for name in ("6ea7a5bcfb954deeb4a4208e4d802744", "stack_chrono_h30_seed0"):
        verify_pinned(describe_pinned(Path("frozen_runs") / name))


def test_serving_run_precedence(tmp_path):
    run = _mlflow_run_folder(tmp_path)
    with patch("src.models.trained_thresholds.latest_run_id_for_horizon", return_value="latest"):
        assert resolve_serving_run_id("e", 30, model_config=_config(None)) == "latest"
        assert resolve_serving_run_id("e", 30, model_config=_config(str(run))) == "abc123"
        assert (
            resolve_serving_run_id("e", 30, model_config=_config(str(run)), run_id="explicit")
            == "explicit"
        )
        # the pin is a 30-day model: another horizon keeps its own latest run
        assert resolve_serving_run_id("e", 60, model_config=_config(str(run))) == "latest"


def test_a_pinned_stack_is_refused_where_a_run_id_is_needed(tmp_path):
    stack = _stack_folder(tmp_path)
    with pytest.raises(PinnedModelError, match="--model-dir"):
        resolve_serving_run_id("e", 30, model_config=_config(str(stack)))


def test_the_shipped_config_is_unpinned():
    import yaml

    config = yaml.safe_load(Path("configs/model.yaml").read_text())
    assert config["serving"]["pinned"] is None
    assert config["fresh_test"]["period_id"] == "q4_2026"


# --- the fresh split ----------------------------------------------------------------------


def test_rows_from_the_fresh_start_are_labelled_fresh():
    days = pl.DataFrame({"date": [dt.date(2026, 9, 30), dt.date(2026, 10, 1)]})
    out = add_chronological_split(
        days,
        train_end="2026-05-20",
        validation_end="2026-06-16",
        sealed_start="2026-07-01",
        fresh_start="2026-10-01",
    )
    assert out["split"].to_list() == ["sealed", "fresh"]


def test_the_cap_drops_the_last_horizon_days():
    assert capped_end(dt.date(2026, 12, 31), dt.date(2026, 12, 31), 30) == dt.date(2026, 12, 1)
    assert capped_end(dt.date(2026, 11, 15), dt.date(2026, 12, 31), 30) == dt.date(2026, 11, 15)
    config = _config(None)
    assert evaluation_date_cap(config, "fresh", dt.date(2026, 12, 31), 30) == dt.date(2026, 12, 1)
    # the sealed split is capped too now (the known gap of runbook section 8)
    assert evaluation_date_cap(config, "sealed", dt.date(2026, 9, 30), 30) == dt.date(2026, 8, 31)


def test_the_fresh_config_checks():
    assert check_fresh_test_config(_config(None), 30) == []
    config = _config(None)
    config["splits"]["test_split"] = "fresh"
    assert any("test_split" in v.detail for v in check_fresh_test_config(config, 30))
    early = _config(None, start="2026-09-15")
    assert any("last test label" in v.detail for v in check_fresh_test_config(early, 30))


# --- pre-registration ---------------------------------------------------------------------


def test_registration_refuses_without_a_pin(tmp_path):
    with pytest.raises(prereg.PreregistrationError, match="serving.pinned is unset"):
        prereg.build_manifest(_config(None), labels_path=tmp_path / "none.parquet", git_sha=None)


def test_registration_refuses_once_the_period_has_data(tmp_path):
    labels = tmp_path / "labels.parquet"
    pl.DataFrame({"date": [dt.date(2026, 9, 30), dt.date(2026, 10, 2)]}).write_parquet(labels)
    run = _mlflow_run_folder(tmp_path)
    with pytest.raises(prereg.PreregistrationError, match="1 rows dated on or after"):
        prereg.build_manifest(_config(str(run)), labels_path=labels, git_sha=None)


def test_a_manifest_fixes_the_model_and_detects_a_change(tmp_path):
    run = _mlflow_run_folder(tmp_path)
    log = tmp_path / "log.jsonl"
    manifest = prereg.build_manifest(
        _config(str(run)), labels_path=tmp_path / "none.parquet", git_sha="sha", access_log=log
    )
    assert manifest["model"]["run_id"] == "abc123"
    assert manifest["model"]["thresholds"]["primary"] == 0.9
    assert manifest["success_criteria"]["goal"]["target_precision"] == 0.68
    assert manifest["looks_at_registration"]["total"] == 0
    assert prereg.check_manifest_matches(manifest) == []
    (run / "frozen_spec.json").write_text("{}")
    _checksum(run)  # even with fresh checksums, the registered hash differs
    assert prereg.check_manifest_matches(manifest) == [
        "pinned model file changed: frozen_spec.json"
    ]


def test_a_manifest_must_be_committed_and_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], check=True)
    path = Path("manifest.json")
    assert "does not exist" in prereg.check_committed(path)[0]
    path.write_text("{}")
    assert "not committed" in prereg.check_committed(path)[0]
    subprocess.run([*git, "add", "manifest.json"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "m"], check=True)
    assert prereg.check_committed(path) == []
    path.write_text('{"edited": true}')
    assert "changes since" in prereg.check_committed(path)[0]


# --- the fresh evaluation ------------------------------------------------------------------


@pytest.fixture
def fresh_env(tmp_path, monkeypatch):
    """evaluate_frozen against a temp config, results dir and a small frame."""
    import yaml

    config_path = tmp_path / "model.yaml"
    config_path.write_text(yaml.safe_dump(_config(None)))
    monkeypatch.setattr(frozen, "MODEL_CONFIG_PATH", config_path)
    monkeypatch.setattr(frozen, "RESULTS_DIR", tmp_path / "results")
    days = [dt.date(2026, 10, 1) + dt.timedelta(days=i) for i in range(0, 92, 7)]
    rows = [(f"d{d}", day) for d in range(12) for day in days]
    frame = tmp_path / "frame.parquet"
    pl.DataFrame(
        {
            "drive_id": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "split": ["fresh"] * len(rows),
            "label": [int(r[0] in ("d0", "d1")) for r in rows],
            "f1": [float(r[0] in ("d0", "d1")) for r in rows],
            "f2": [0.0] * len(rows),
        }
    ).write_parquet(frame)
    manifest = {
        "max_looks": 1,
        "model": {"kind": "mlflow_run", "run_id": "abc123", "path": "frozen_runs/abc123"},
    }
    monkeypatch.setattr(frozen, "load_verified_manifest", lambda path: manifest)
    monkeypatch.setattr(frozen, "manifest_sha", lambda path: "m-sha")
    spec = {
        "model_type": "lightgbm",
        "two_stage": False,
        "horizon_days": 30,
        "drive_threshold": 0.5,
        "action_tier_thresholds": {"warn": 0.5},
        "calibrator": None,
        "feature_columns": ["f1", "f2"],
    }
    monkeypatch.setattr(frozen.mlflow.artifacts, "load_dict", lambda uri: spec)

    class Model:
        def predict_proba(self, x):
            s = np.clip(np.asarray(x)[:, 0] * 0.9 + 0.05, 0, 1)
            return np.column_stack([1 - s, s])

    monkeypatch.setattr(frozen, "_load_model", lambda run_id, kind: Model())
    return frame


def test_fresh_needs_the_configured_period(fresh_env):
    with pytest.raises(SystemExit, match="fresh_test.period_id"):
        frozen.evaluate(None, "fresh", fresh_env, 10, period="q1_2027")


def test_fresh_refuses_without_a_registered_manifest(fresh_env, monkeypatch):
    def refuse(path):
        raise prereg.PreregistrationError(f"{path} does not exist")

    monkeypatch.setattr(frozen, "load_verified_manifest", refuse)
    with pytest.raises(SystemExit, match="refusing the fresh evaluation"):
        frozen.evaluate(None, "fresh", fresh_env, 10, period="q4_2026")


def test_fresh_scores_the_registered_model_once_and_capped(fresh_env):
    # selection and demo looks, and a confirmatory look at another period, do not spend it
    record_test_access("x", "selection look")
    record_test_access("demo_replay", "demo", kind="demo")
    record_test_access("y", "other period", kind="confirmatory", extra={"period": "q3_2026"})
    with pytest.raises(SystemExit, match="registered"):
        frozen.evaluate("other-run", "fresh", fresh_env, 10, period="q4_2026")
    result = frozen.evaluate(
        None, "fresh", fresh_env, 10, period="q4_2026", data_end=dt.date(2026, 12, 31)
    )
    assert result["run_id"] == "abc123"
    assert result["date_cap"] == "2026-12-01"
    # weekly days from 10-01: 9 of the 14 fall on or before 12-01
    assert result["rows"] == 12 * 9
    assert result["manifest_sha256"] == "m-sha"
    assert frozen.looks_for_period("q4_2026") == 1
    with pytest.raises(SystemExit, match="already has 1 confirmatory look"):
        frozen.evaluate(None, "fresh", fresh_env, 10, period="q4_2026")


def test_a_stacked_scorer_refuses_a_frame_with_other_features():
    schema = pl.Schema({"drive_id": pl.String, "label": pl.Int8, "f1": pl.Float64})
    with pytest.raises(SystemExit, match="fitted on 246"):
        frozen.load_stack_scorer(Path("frozen_runs/stack_chrono_h30_seed0"), schema)


def test_a_stacked_scorer_spec_comes_from_its_own_files():
    schema = pl.Schema({"drive_id": pl.String, **{f"f{i}": pl.Float64 for i in range(246)}})
    spec, stage1, two_stage = frozen.load_stack_scorer(
        Path("frozen_runs/stack_chrono_h30_seed0"), schema
    )
    assert spec["calibrator"] is None and spec["horizon_days"] == 30
    assert spec["drive_threshold"] == pytest.approx(0.9978812132215241)
    assert len(spec["feature_columns"]) == 246 and two_stage.stage1 is stage1
