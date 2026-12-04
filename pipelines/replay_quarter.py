"""Entry point for `make demo-q3-replay`: records the Q3 2026 replay for the demo app.

Runs `src.simulator.replay.ReplayEngine` over the window in configs/demo.yaml, on the
daily score cache of `make demo-q3-scores`, and writes the bundle the Streamlit app
(`make demo-q3-app`) plays back:

    meta.json           provenance, settings, thresholds, cost assumptions, map layout,
                        the guided tour's key days, the spotlight drives
    days.parquet        one row per day: the running KPIs
    events.parquet      every decision and outcome (src/simulator/replay.py EVENT_KINDS)
    drives.parquet      one row per drive: map position, datacenter / vault / pod, model
    states.npy          (days x drives) int8 display state after each day (STATE_CODES)
    risk.parquet        drive-days at or above the warn tier: tier bucket and risk score
    spotlight.parquet   the spotlight drives' daily score and SMART counters
    model.json          the scorer's description for the app's model panel
                        (src/simulator/scorer_card.py; no data scored)

    uv run python pipelines/replay_quarter.py --scores-dir data/tmp/demo_q3/daily_scores \\
        --out data/demo/q3_replay
    uv run python pipelines/replay_quarter.py ... --end-date 2026-07-19   # a 3-day smoke run
    uv run python pipelines/replay_quarter.py ... --model-card-only       # just model.json

Test-window data: one line is added to data/audit/test_access_log.jsonl per run. The
replay is an illustration of the agent on a quarter that has been looked at before
(runbook 1.4), not new evidence about the model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from src.logging_config import configure_logging, get_logger
from src.models.access_log import record_test_access
from src.outputs import refuse_overwrite
from src.resource_limits import apply_memory_limit_from_config
from src.simulator.replay import (
    STATE_CODES,
    ReplayEngine,
    cost_timeline,
    events_frame,
    kpis_frame,
)
from src.simulator.replay_data import build_replay_data, load_demo_config, settings_from_config

logger = get_logger(__name__)

BUNDLE_FILES = (
    "meta.json",
    "days.parquet",
    "events.parquet",
    "drives.parquet",
    "states.npy",
    "risk.parquet",
    "spotlight.parquet",
)
SPOTLIGHT_COLUMNS = (
    "reallocated_sector_count",
    "current_pending_sector_count",
    "offline_uncorrectable",
    "reported_uncorrectable_errors",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--scores-dir", type=Path, default=Path("data/tmp/demo_q3/daily_scores"))
    parser.add_argument("--out", type=Path, default=Path("data/demo/q3_replay"))
    parser.add_argument("--end-date", default=None, metavar="YYYY-MM-DD")
    parser.add_argument(
        "--model-card-only",
        action="store_true",
        help="write only model.json (the scorer's description); no replay, no test access",
    )
    parser.add_argument("--actions-per-day", type=int, default=None)
    parser.add_argument("--review-policy", choices=("approve", "reject"), default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pick_spotlights(events: pl.DataFrame, n: int) -> list[dict[str, Any]]:
    """Drives worth opening in front of an audience, each with why: the longest and the
    earliest-in-window prevented failures, prevented failures of each action tier, a
    warned-only failure, a surprise, a false alarm, an approved review. No drive twice."""
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()

    def take(frame: pl.DataFrame, reason: str, limit: int = 1) -> None:
        for row in frame.iter_rows(named=True):
            if len(chosen) >= n or limit <= 0:
                return
            if row["drive_id"] in seen:
                continue
            seen.add(row["drive_id"])
            chosen.append({"drive_id": row["drive_id"], "reason": reason, "date": str(row["date"])})
            limit -= 1

    prevented = events.filter((pl.col("kind") == "prevented") & ~pl.col("after_window"))
    take(prevented.sort("lead_days", descending=True), "longest warning before a failure", 2)
    take(prevented.sort("date"), "first failure the agent got ahead of")
    for tier in ("drain", "migrate", "cordon"):
        take(
            prevented.filter(pl.col("tier") == tier).sort("lead_days", descending=True),
            f"prevented with a {tier}",
        )
    take(
        events.filter(pl.col("kind") == "review_approved").sort("date"),
        "a guardrail stop a human approved",
    )
    take(
        events.filter(pl.col("kind") == "warned_failure").sort("lead_days", descending=True),
        "warned, but never escalated before failing",
    )
    take(events.filter(pl.col("kind") == "false_alarm").sort("date"), "a false alarm")
    take(events.filter(pl.col("kind") == "surprise").sort("date"), "a failure with no warning")
    take(prevented.sort("lead_days", descending=True), "another early catch", n)
    return chosen


def tour_moments(events: pl.DataFrame, days: pl.DataFrame) -> list[dict[str, Any]]:
    """The guided tour's stops: day one, the first prevented failure, the first guardrail
    stop, the first false alarm, the day the backlog cleared, the last day."""
    moments: list[dict[str, Any]] = []

    def first(kind: str) -> pl.DataFrame:
        return events.filter((pl.col("kind") == kind) & ~pl.col("after_window")).sort("date")

    dates = days["date"].to_list()
    first_day = days.row(0, named=True)
    day_one_actions = sum(first_day[f"actions_{t}"] for t in ("cordon", "migrate", "drain"))
    moments.append(
        {
            "date": str(dates[0]),
            "title": "Day one: the agent meets the fleet",
            "text": f"{first_day['fleet']:,} drives report in. {first_day['above']:,} score "
            f"above the watch line. The team can absorb {day_one_actions} "
            f"actions a day, so the agent starts with the riskiest drives and queues the rest.",
        }
    )
    reviews = first("review_requested")
    if reviews.height:
        r = reviews.row(0, named=True)
        moments.append(
            {
                "date": str(r["date"]),
                "title": "Guardrails keep a human in the loop",
                "text": f"The agent wanted to {r['tier']} drive {r['drive_id']}, but {r['rules']} "
                "stopped it. It goes to an operator for approval instead of running unattended.",
            }
        )
    prevented = first("prevented")
    if prevented.height:
        p = prevented.row(0, named=True)
        lead = int(p["lead_days"] or 0)
        when = "that same morning" if lead == 0 else f"{lead} day{'s' if lead > 1 else ''} earlier"
        moments.append(
            {
                "date": str(p["date"]),
                "title": "The first failure that didn't hurt",
                "text": f"Drive {p['drive_id']} ({p['drive_model']}) failed today, but its data "
                f"had already been moved off {when}. No emergency, no rebuild.",
            }
        )
        longest = prevented.sort("lead_days", descending=True).row(0, named=True)
        if longest["drive_id"] != p["drive_id"]:
            moments.append(
                {
                    "date": str(longest["date"]),
                    "title": f"Spotted {longest['lead_days']} days early",
                    "text": f"Drive {longest['drive_id']} ({longest['drive_model']}) failed "
                    "today. The "
                    f"agent acted on it {longest['lead_days']} days ago ({longest['tier']}), so "
                    "the failure was a planned swap instead of an incident.",
                }
            )
    backlog = days.filter(pl.col("deferred") == 0).sort("date")
    if backlog.height:
        moments.append(
            {
                "date": str(backlog["date"][0]),
                "title": "Backlog cleared",
                "text": "From today the agent handles every high-risk drive on the day it appears, "
                "within the team's daily capacity.",
            }
        )
    alarms = first("false_alarm")
    if alarms.height:
        a = alarms.row(0, named=True)
        moments.append(
            {
                "date": str(a["date"]),
                "title": "An honest false alarm",
                "text": f"Drive {a['drive_id']} was acted on but hasn't failed within 30 days. "
                "That costs a planned swap. The savings figure includes every one of these.",
            }
        )
    n = len(dates)
    if n >= 80:
        title = "The quarter in review"
    elif n >= 14:
        title = f"{n // 7} weeks later"
    else:
        title = f"{n} days later"
    moments.append({"date": str(dates[-1]), "title": title, "text": ""})
    return sorted(moments, key=lambda m: m["date"])


def spotlight_series(scores_dir: Path, drive_ids: list[str], dates: list[dt.date]) -> pl.DataFrame:
    from src.simulator.replay_data import score_files

    if not drive_ids:
        return pl.DataFrame()
    scan = pl.scan_parquet(score_files(scores_dir, dates))
    present = set(scan.collect_schema().names())
    cols = ["drive_id", "date", "p_fail", *[c for c in SPOTLIGHT_COLUMNS if c in present]]
    return (
        scan.filter(pl.col("drive_id").is_in(drive_ids))
        .select(cols)
        .collect()
        .sort("drive_id", "date")
    )


def write_model_card(config: dict[str, Any], out: Path) -> dict[str, Any]:
    """model.json: the frozen scorer described for the app (src/simulator/scorer_card.py).
    The feature order is read from the first rows of the gold feature table (training
    dates), the same selection the scorer is fed; nothing is scored."""
    from src.agent.fleet import select_feature_columns
    from src.simulator.scorer_card import describe_scorer

    replay = config["replay"]
    data_config = yaml.safe_load(Path("configs/data.yaml").read_text())
    model_config = yaml.safe_load(Path("configs/model.yaml").read_text())
    head = pl.scan_parquet(Path(data_config["gold_dir"]) / "features" / "part.parquet").head(5)
    card = describe_scorer(
        Path(replay["model_dir"]),
        Path(replay["thresholds_path"]),
        select_feature_columns(head.collect()),
        model_config["splits"],
        tier_key=replay.get("tier_key", "action_tiers"),
        horizon_days=int(replay.get("outcome_days", 30)),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(card, indent=2))
    return card


def record(
    data: Any, settings: Any, config: dict[str, Any], scores_dir: Path, out: Path
) -> dict[str, Any]:
    """Runs the replay over the window and writes the bundle to `out`; returns meta."""
    dates = settings.dates()
    states = np.zeros((len(dates), data.drives.height), dtype=np.int8)
    risk_frames = []
    started = time.monotonic()
    with ReplayEngine(data, settings) as engine:
        for i in range(len(dates)):
            result = engine.step()
            states[i] = engine.states
            risk_frames.append(result.risk.with_columns(pl.lit(result.date).alias("date")))
            k = result.kpis
            logger.info(
                "replay_day",
                date=str(result.date),
                prevented=k["prevented"],
                surprise=k["surprise"],
                warned_failure=k["warned_failure"],
                false_alarm=k["false_alarm"],
                deferred=k["deferred"],
                reviews_pending=k["reviews_pending"],
                elapsed_s=round(time.monotonic() - started, 1),
            )
        engine.finalize()
        states[-1] = engine.states
        history = engine.history

    events = events_frame(history)
    days = kpis_frame(history)
    costs = config["costs"]
    timeline = cost_timeline(
        events,
        dates,
        failure_cost=costs["failure_cost"],
        p_save=costs["p_save"],
        action_cost=costs["action_cost"],
    )
    spotlights = pick_spotlights(events, int(config["replay"].get("spotlight_drives", 12)))
    series = spotlight_series(scores_dir, [s["drive_id"] for s in spotlights], dates)

    out.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out / "events.parquet")
    days.write_parquet(out / "days.parquet")
    data.drives.write_parquet(out / "drives.parquet")
    pl.concat(risk_frames).select("date", "drive_idx", "bucket", "p_fail").write_parquet(
        out / "risk.parquet"
    )
    series.write_parquet(out / "spotlight.parquet")
    np.save(out / "states.npy", states)
    final = days.row(-1, named=True)
    meta = {
        "title": "Q3 2026 replay",
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "scorer": config["replay"]["scorer"],
        "model_dir": config["replay"]["model_dir"],
        "thresholds_path": config["replay"]["thresholds_path"],
        "action_thresholds": settings.action_thresholds,
        "settings": {
            "start_date": str(settings.start_date),
            "end_date": str(settings.end_date),
            "actions_per_day": settings.actions_per_day,
            "review_policy": settings.review_policy,
            "drain_days": settings.drain_days,
            "outcome_days": settings.outcome_days,
        },
        "costs": costs,
        "dates": [str(d) for d in dates],
        "map": {"height": data.map_height, "width": data.map_width, "labels": data.dc_labels},
        "state_codes": STATE_CODES,
        "tour": tour_moments(events, days),
        "spotlights": spotlights,
        "summary": {
            "drives": data.drives.height,
            "failures": final["failures"],
            "prevented": final["prevented"],
            "warned_failure": final["warned_failure"],
            "surprise": final["surprise"],
            "false_alarm": final["false_alarm"],
            "outcome_pending": final.get("outcome_pending", 0),
            "savings_at_default_costs": float(timeline["savings"][-1]),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    apply_memory_limit_from_config()
    args = parse_args(argv)
    config = load_demo_config(args.config)
    if args.model_card_only:
        card = write_model_card(config, args.out)
        print(f"model card for {card['folder']} written to {args.out / 'model.json'}")
        return
    settings = settings_from_config(
        config,
        end_date=dt.date.fromisoformat(args.end_date) if args.end_date else None,
        actions_per_day=args.actions_per_day,
        review_policy=args.review_policy,
    )
    refuse_overwrite([args.out / f for f in BUNDLE_FILES], overwrite=args.overwrite)

    data = build_replay_data(config, args.scores_dir, settings)
    dates = settings.dates()
    record_test_access(
        variant="demo_replay",
        purpose="Q3 replay demo: daily scores of the frozen stack drive the simulated agent",
        extra={
            "scorer": config["replay"]["scorer"],
            "start": str(dates[0]),
            "end": str(dates[-1]),
            "actions_per_day": settings.actions_per_day,
        },
    )

    meta = record(data, settings, config, args.scores_dir, args.out)
    write_model_card(config, args.out)
    final = meta["summary"]
    print(
        f"replay {dates[0]}..{dates[-1]}: {final['failures']} failures, "
        f"{final['prevented']} prevented, {final['warned_failure']} warned only, "
        f"{final['surprise']} surprises, {final['false_alarm']} false alarms; "
        f"savings at the default assumptions ${final['savings_at_default_costs']:,.0f}"
    )
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
