"""A miniature fleet and daily score cache for the replay engine and demo app tests.

Five days from D0, thresholds warn .5 / cordon .7 / migrate .8 / drain .9, outcome horizon
2 days, every drive MATURE with full confidence:

    A   migrate-level (0.85) days 0-2, fails day 2      -> migrated day 0, prevented, lead 2
    B   never scored, fails day 1                       -> surprise
    C   warn-level (0.60) days 0-3, fails day 3         -> warned day 0, failed after a warning
    D   cordon-level (0.75) every day, never fails      -> cordoned day 0, false alarm day 2
    E   drain-level (0.95) days 0-1                     -> drained day 0 (the drain slot)
    F   drain-level (0.93) days 0-1                     -> drain stopped by HARD_MAX_DRAINS
    G..J healthy (0.10)
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from src.agent.point_in_time import partition_path
from src.simulator.replay import ReplayData, ReplaySettings
from src.simulator.topology import layout_drives, place_drives

D0 = dt.date(2026, 7, 17)
THRESHOLDS = {"warn": 0.5, "cordon": 0.7, "migrate": 0.8, "drain": 0.9}
DRIVES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
FAILURES = {"A": 2, "B": 1, "C": 3}
SCORES = {
    "A": [0.85, 0.85, 0.85],
    "C": [0.60, 0.60, 0.60, 0.60],
    "D": [0.75] * 5,
    "E": [0.95, 0.95],
    "F": [0.93, 0.93],
}


def day(k: int) -> dt.date:
    return D0 + dt.timedelta(days=k)


def write_scores(scores_dir: Path, n_days: int = 5) -> None:
    for k in range(n_days):
        rows = []
        for drive in DRIVES:
            if drive == "B" or (drive in FAILURES and k >= FAILURES[drive]):
                continue
            series = SCORES.get(drive)
            p = 0.10 if series is None else (series[k] if k < len(series) else 0.10)
            rows.append(
                {
                    "drive_id": drive,
                    "date": day(k),
                    "p_fail": p,
                    "label": 0,
                    "drive_model": "ST16000NM001G",
                    "capacity_gb": 16000.0,
                    "reallocated_sector_count": float(k),
                }
            )
        path = partition_path(scores_dir, day(k))
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_parquet(path)


def topology() -> pl.DataFrame:
    # Two vaults in one datacenter; every drive in its own pod and slot of vault 1000,
    # so no tome holds two of them (quorum never binds) - except J, which is unplaced.
    return pl.DataFrame(
        {
            "drive_id": DRIVES[:-1],
            "raw_model": ["ST16000NM001G"] * 9,
            "datacenter": ["phx1"] * 9,
            "vault": ["1000"] * 9,
            "pod": list(range(9)),
            "slot": list(range(9)),
        },
        schema_overrides={"pod": pl.Int32, "slot": pl.Int32},
    )


def replay_data(tmp_path: Path, n_days: int = 5) -> ReplayData:
    scores_dir = tmp_path / "scores"
    write_scores(scores_dir, n_days)
    placed, height, width, labels = layout_drives(place_drives(DRIVES, topology()))
    drives = placed.with_columns(
        pl.col("raw_model").fill_null("WDC WUH721816ALE6L4").alias("drive_model"),
        pl.lit(16000.0).alias("capacity_gb"),
        pl.col("drive_id")
        .replace_strict(
            {d: day(k) for d, k in FAILURES.items()}, default=None, return_dtype=pl.Date
        )
        .alias("failure_date"),
        pl.lit(dt.date(2025, 10, 1)).alias("first_seen_date"),
    ).drop("raw_model")
    context = pl.concat(
        [
            pl.read_parquet(partition_path(scores_dir, day(k))).select("drive_id", "date")
            for k in range(n_days)
        ]
    ).with_columns(
        pl.lit(1.0).alias("feature_confidence"), pl.lit(False).alias("stale_telemetry_flag")
    )
    return ReplayData(
        drives=drives,
        context=context,
        scores_dir=scores_dir,
        map_height=height,
        map_width=width,
        dc_labels=labels,
    )


def settings(n_days: int = 5, **overrides) -> ReplaySettings:
    values = {
        "start_date": D0,
        "end_date": day(n_days - 1),
        "action_thresholds": THRESHOLDS,
        "actions_per_day": 10,
        "review_policy": "approve",
        "drain_days": 1,
        "outcome_days": 2,
    }
    values.update(overrides)
    return ReplaySettings(**values)


DEMO_CONFIG = {
    "replay": {
        "scorer": "test_scorer",
        "model_dir": "frozen_runs/x",
        "thresholds_path": "x.json",
        "spotlight_drives": 4,
    },
    "costs": {
        "currency": "USD",
        "failure_cost": 4000,
        "p_save": 0.9,
        "action_cost": {"warn": 5, "cordon": 60, "migrate": 180, "drain": 250},
    },
}
