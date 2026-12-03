"""Entry point for the replay demo's daily score cache (`make demo-q3-scores`).

Scores EVERY drive reporting on each day of the replay window with a frozen scorer and
writes one parquet per day (`date=YYYY-MM-DD.parquet`: `drive_id, date, p_fail`, the
SMART context columns, and the 30-day `label` where it is observable, else null).

`pipelines/run_point_in_time.py` cannot build this cache for the whole quarter: it keeps
only drives whose 30-day outcome is observable, so it refuses September (the data ends
30 September) and drops drives removed inside their horizon. The replay needs the fleet as
the agent would have seen it, outcome known or not. The point-in-time run is still made,
on the dates that have outcomes, for the app's precision / recall panel.

    uv run python pipelines/score_replay_days.py --start-date 2026-07-01 --end-date 2026-09-30 \\
        --model-dir frozen_runs/stack_chrono_h30_seed0 --out-dir data/tmp/demo_q3/daily_scores

Days already on disk are skipped, so an interrupted run resumes. A window that touches the
test split is recorded in data/audit/test_access_log.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import polars as pl
import yaml

from src.agent.fleet import overlaps_test_split, score_snapshot
from src.agent.point_in_time import CONTEXT_COLUMNS, partition_path
from src.logging_config import configure_logging, get_logger
from src.models.access_log import record_test_access
from src.resource_limits import apply_memory_limit_from_config

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start-date", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--horizon-days", type=int, default=30)
    return parser.parse_args(argv)


def score_day(
    features_path: Path, labels_path: Path, model, day: dt.date, *, horizon_days: int
) -> pl.DataFrame:
    """Every drive reporting on `day`, scored, with its label where observable."""
    fleet = pl.scan_parquet(features_path).filter(pl.col("date") == day).collect()
    if fleet.is_empty():
        return pl.DataFrame()
    scored = score_snapshot(fleet, model)
    keep = ["drive_id", "date", "p_fail", *[c for c in CONTEXT_COLUMNS if c in scored.columns]]
    scored = scored.select(keep)
    del fleet
    labels = (
        pl.scan_parquet(labels_path)
        .filter((pl.col("horizon_days") == horizon_days) & (pl.col("date") == day))
        .select("drive_id", "label")
        .collect()
    )
    return scored.join(labels, on="drive_id", how="left")


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    apply_memory_limit_from_config()
    args = parse_args(argv)
    start, end = dt.date.fromisoformat(args.start_date), dt.date.fromisoformat(args.end_date)
    dates = [start + dt.timedelta(days=k) for k in range((end - start).days + 1)]

    data_config = yaml.safe_load(Path("configs/data.yaml").read_text())
    model_config = yaml.safe_load(Path("configs/model.yaml").read_text())
    gold = Path(data_config["gold_dir"])
    features_path, labels_path = (
        gold / "features" / "part.parquet",
        gold / "labels" / "part.parquet",
    )
    todo = [d for d in dates if not partition_path(args.out_dir, d).exists()]
    if not todo:
        print(f"all {len(dates)} days already scored in {args.out_dir}")
        return
    if overlaps_test_split(todo[0], todo[-1], model_config["splits"]):
        record_test_access(
            variant="demo_replay_scores",
            purpose="Q3 replay demo: every reporting drive scored daily by the frozen scorer",
            extra={"model_dir": str(args.model_dir), "start": str(todo[0]), "end": str(todo[-1])},
        )

    from src.models.stacking import load_stacked_two_stage

    model = load_stacked_two_stage(args.model_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for day in todo:
        frame = score_day(features_path, labels_path, model, day, horizon_days=args.horizon_days)
        if frame.is_empty():
            logger.warning("replay_scores_no_rows", date=str(day))
            continue
        frame.write_parquet(partition_path(args.out_dir, day), compression="zstd")
        logger.info(
            "replay_scores_day",
            date=str(day),
            drives=frame.height,
            labelled=int(frame["label"].is_not_null().sum()),
            elapsed_s=round(time.monotonic() - started, 1),
        )
    print(f"scored {len(todo)} days into {args.out_dir}")


if __name__ == "__main__":
    main()
