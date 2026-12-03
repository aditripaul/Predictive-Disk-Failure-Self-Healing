"""Refuse a Make target built for an earlier split design when `configs/model.yaml` has another.

    uv run python scripts/require_split_design.py drive-holdout --target agent-pit-validation
    uv run python scripts/require_split_design.py after-train --start-date 2026-02-15 \
        --target family-calibration

`drive-holdout`: the target reads `split=validation` as held-out drives over the training
dates (runbook 1.1.4 to 1.1.8). Under the chronological split (`splits.holdout_fraction` 0)
that split is a later period of all drives, so the target would read the wrong rows.

`after-train`: the target treats rows from `--start-date` on as validation-window rows. It refuses
when that date is not after `splits.train_end`, since those rows were used for training.

Exits 0 when the config matches, 1 with a message otherwise.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import yaml

MODEL_CONFIG_PATH = Path("configs/model.yaml")


def check_drive_holdout(splits: dict[str, Any]) -> str | None:
    fraction = splits.get("holdout_fraction") or 0
    if fraction > 0:
        return None
    return (
        "this target is built for the drive-holdout split, but configs/model.yaml "
        "splits.holdout_fraction is 0 (the chronological split): its validation split is a later "
        "period of all drives, not held-out drives. Use the chrono-* target instead (make "
        "chrono-pit-validation, make chrono-knowledge), or restore the drive-holdout values listed "
        "in configs/model.yaml splits and rebuild labels and features (runbook 1.1.8)."
    )


def check_after_train(splits: dict[str, Any], start_date: dt.date) -> str | None:
    train_end = dt.date.fromisoformat(str(splits["train_end"]))
    if start_date > train_end:
        return None
    return (
        f"this target reads rows from {start_date} as validation, but configs/model.yaml "
        f"splits.train_end is {train_end}, so those rows are training rows. It was built for the "
        "quarter-aligned split (train_end 2026-02-14; runbook 2.2 and 4.10); restore that split's "
        "values in configs/model.yaml splits to run it."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("design", choices=["drive-holdout", "after-train"])
    parser.add_argument("--target", default="this target", help="Make target name, for the message")
    parser.add_argument("--start-date", type=dt.date.fromisoformat, help="for after-train")
    parser.add_argument("--config", type=Path, default=MODEL_CONFIG_PATH)
    args = parser.parse_args(argv)

    splits = yaml.safe_load(args.config.read_text())["splits"]
    if args.design == "drive-holdout":
        problem = check_drive_holdout(splits)
    else:
        if args.start_date is None:
            parser.error("after-train needs --start-date")
        problem = check_after_train(splits, args.start_date)
    if problem is None:
        return 0
    print(f"make {args.target} refused: {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
