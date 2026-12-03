"""scripts/require_split_design.py: Make targets built for an earlier split refuse under another."""

from __future__ import annotations

from pathlib import Path

import yaml

from scripts.require_split_design import main


def _config(tmp_path: Path, **splits: object) -> Path:
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"splits": splits}))
    return path


def test_drive_holdout_refused_on_chronological_split(tmp_path: Path) -> None:
    config = _config(tmp_path, holdout_fraction=0, train_end="2026-05-20")
    assert main(["drive-holdout", "--config", str(config)]) == 1


def test_drive_holdout_passes_with_holdout(tmp_path: Path) -> None:
    config = _config(tmp_path, holdout_fraction=0.2, train_end="2026-05-01")
    assert main(["drive-holdout", "--config", str(config)]) == 0


def test_after_train_refused_when_start_is_training_rows(tmp_path: Path) -> None:
    config = _config(tmp_path, holdout_fraction=0, train_end="2026-05-20")
    assert main(["after-train", "--start-date", "2026-02-15", "--config", str(config)]) == 1


def test_after_train_passes_on_quarter_aligned_split(tmp_path: Path) -> None:
    config = _config(tmp_path, holdout_fraction=0, train_end="2026-02-14")
    assert main(["after-train", "--start-date", "2026-02-15", "--config", str(config)]) == 0
