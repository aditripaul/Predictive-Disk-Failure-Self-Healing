"""Assembles a `ReplayData` (src/simulator/replay.py) from the project's files.

    scores        the daily score cache of `make demo-q3-scores` (one parquet per day)
    topology      raw daily CSVs (datacenter / vault / pod / slot), src/simulator/topology.py
    failures      silver drive_metadata `failure_date`, `feature_maturity`
    context       gold features `feature_confidence`, `stale_telemetry_flag` for the drive-days
                  at or above the warn tier only: one filtered scan of the gold table,
                  cached next to the scores (`context.parquet`) so the live page loads in seconds

Feature maturity is computed as of each day from `first_seen_date` (ReplayEngine.maturity_on),
not taken from the metadata's `feature_maturity`, which is assigned from the dataset's last
date and so marks every drive that later failed DECOMMISSIONED (runbook 4.7).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.agent.point_in_time import partition_path
from src.simulator.replay import ReplayData, ReplaySettings
from src.simulator.topology import TILES_PER_ROW, layout_drives, place_drives, read_topology

DEMO_CONFIG_PATH = Path("configs/demo.yaml")
DATA_CONFIG_PATH = Path("configs/data.yaml")
AGENT_CONFIG_PATH = Path("configs/agent.yaml")


def load_demo_config(path: Path = DEMO_CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _as_date(value: Any) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def load_thresholds(path: Path, tier_key: str = "action_tiers") -> dict[str, float]:
    meta = json.loads(Path(path).read_text())
    tiers = meta.get(tier_key, meta)
    return {t: float(tiers[t]) for t in ("warn", "cordon", "migrate", "drain")}


def settings_from_config(config: dict[str, Any], **overrides: Any) -> ReplaySettings:
    replay = config["replay"]
    agent = yaml.safe_load(AGENT_CONFIG_PATH.read_text())
    values: dict[str, Any] = {
        "start_date": _as_date(replay["start_date"]),
        "end_date": _as_date(replay["end_date"]),
        "action_thresholds": load_thresholds(
            Path(replay["thresholds_path"]), replay.get("tier_key", "action_tiers")
        ),
        "actions_per_day": int(replay.get("actions_per_day", 120)),
        "review_policy": replay.get("review_policy", "approve"),
        "drain_days": int(replay.get("drain_days", 1)),
        "outcome_days": int(replay.get("outcome_days", 30)),
        "hysteresis_cycles_required": int(agent["loop"]["hysteresis_cycles_required"]),
        "min_confidence_for_destructive_action": float(
            agent["feature_confidence"]["min_confidence_for_destructive_action"]
        ),
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    if "outcome_known_until" not in values:
        values["outcome_known_until"] = data_end()
    return ReplaySettings(**values)


def data_end(metadata_path: Path | None = None) -> dt.date | None:
    """The last day any drive reported: failures are known up to here, so an action's
    outcome is known once its horizon ends on or before it."""
    if metadata_path is None:
        data_config = yaml.safe_load(DATA_CONFIG_PATH.read_text())
        metadata_path = Path(data_config.get("silver_dir", "data/silver")) / (
            "drive_metadata/part.parquet"
        )
    if not metadata_path.exists():
        return None
    value = pl.scan_parquet(metadata_path).select(pl.col("last_seen_date").max()).collect().item()
    return value if isinstance(value, dt.date) else None


def score_files(scores_dir: Path, dates: list[dt.date]) -> list[Path]:
    paths = [partition_path(scores_dir, d) for d in dates]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(paths)} daily score files missing in {scores_dir} "
            f"(first: {missing[0].name}); run `make demo-q3-scores`"
        )
    return paths


def build_context(
    features_path: Path,
    scores_paths: list[Path],
    warn: float,
    out: Path | None = None,
) -> pl.DataFrame:
    """`drive_id, date, feature_confidence, stale_telemetry_flag` for every drive-day
    scored at or above `warn`. Read from `out` if it exists, else built and saved there."""
    if out is not None and out.exists():
        return pl.read_parquet(out)
    wanted = (
        pl.scan_parquet(scores_paths)
        .filter(pl.col("p_fail") >= warn)
        .select("drive_id", "date")
        .collect()
    )
    dates = wanted["date"]
    context = (
        pl.scan_parquet(features_path)
        .filter(pl.col("date").is_between(dates.min(), dates.max()))
        .filter(pl.col("drive_id").is_in(wanted["drive_id"].unique().implode()))
        .select("drive_id", "date", "feature_confidence", "stale_telemetry_flag")
        .collect()
        .join(wanted, on=["drive_id", "date"], how="semi")
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        context.write_parquet(out, compression="zstd")
    return context


def build_replay_data(
    config: dict[str, Any],
    scores_dir: Path,
    settings: ReplaySettings,
    *,
    features_path: Path | None = None,
    metadata_path: Path | None = None,
    context_path: Path | None = None,
) -> ReplayData:
    data_config = yaml.safe_load(DATA_CONFIG_PATH.read_text())
    gold = Path(data_config["gold_dir"])
    features_path = features_path or gold / "features" / "part.parquet"
    metadata_path = metadata_path or Path(data_config.get("silver_dir", "data/silver")) / (
        "drive_metadata/part.parquet"
    )
    replay = config["replay"]
    dates = settings.dates()
    paths = score_files(scores_dir, dates)

    # Every drive scored on any day, with the model it reported as.
    scored = (
        pl.scan_parquet(paths)
        .group_by("drive_id")
        .agg(
            pl.col("drive_model").drop_nulls().first(),
            pl.col("capacity_gb").drop_nulls().first().cast(pl.Float64),
        )
        .collect()
    )
    meta = pl.read_parquet(
        metadata_path, columns=["drive_id", "failure_date", "first_seen_date", "capacity_gb"]
    )
    # A drive that fails in the window but was never scored (no observable label on any
    # day) is still part of the fleet: its failure counts as a surprise.
    failing_unscored = (
        meta.filter(pl.col("failure_date").is_between(dates[0], dates[-1]))
        .join(scored, on="drive_id", how="anti")
        .select("drive_id")
    )
    drive_ids = pl.concat([scored.select("drive_id"), failing_unscored])["drive_id"].to_list()

    raw_dir = Path(replay.get("raw_dir", "data/raw/backblaze"))
    every = int(replay.get("topology_every_days", 1))
    # The week before the window as well: a drive failing early in it may only be reported
    # with its slot in the days before.
    before = [dates[0] - dt.timedelta(days=k) for k in range(7, 0, -1)]
    topo_days = sorted({*before, *dates[::every], dates[-1]})
    window = f"{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"
    topo_cache = scores_dir.parent / f"topology_{window}_every{every}.parquet"
    if topo_cache.exists():
        topology = pl.read_parquet(topo_cache)
    else:
        topology = read_topology([raw_dir / f"{d.isoformat()}.csv" for d in topo_days])
        topology.write_parquet(topo_cache)
    placed, height, width, labels = layout_drives(
        place_drives(drive_ids, topology),
        tiles_per_row=int(replay.get("tiles_per_row", TILES_PER_ROW)),
    )

    drives = (
        placed.join(scored, on="drive_id", how="left")
        .join(
            meta.select(
                "drive_id",
                "failure_date",
                "first_seen_date",
                pl.col("capacity_gb").cast(pl.Float64).alias("_cap"),
            ),
            on="drive_id",
            how="left",
        )
        .with_columns(
            pl.coalesce("capacity_gb", "_cap").alias("capacity_gb"),
            pl.coalesce("drive_model", "raw_model").alias("drive_model"),
        )
        .drop("_cap", "raw_model")
        .sort("drive_idx")
    )
    context = build_context(
        features_path,
        paths,
        settings.action_thresholds["warn"],
        out=context_path or scores_dir.parent / f"context_{scores_dir.name}_{window}.parquet",
    )
    return ReplayData(
        drives=drives,
        context=context,
        scores_dir=scores_dir,
        map_height=height,
        map_width=width,
        dc_labels=labels,
    )
