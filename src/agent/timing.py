"""Loop cycle time (docs/design_goal.md section 26: under 5 minutes; Phase 11).

The target is what a live loop pays each time it acts: refresh the fleet
snapshot (load the latest features and score every drive) and run one MAPE-K
cycle (Monitor to Validate) on it. `make agent-fleet` times both
(`pipelines/run_agent_fleet.py`); a fixed-snapshot run of many cycles is many
decisions on one refresh, so its total time is reported but is not the target.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def summarize_durations(values: Sequence[float]) -> dict[str, Any]:
    """n, mean, p50, p95 and max of a list of durations in seconds; None for an
    empty list rather than zeros, so an absent measurement does not read as fast."""
    if len(values) == 0:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def cycle_time_report(
    *,
    snapshot_load_seconds: float,
    cycle_seconds: Sequence[float],
    target_seconds: float,
    total_seconds: float | None = None,
) -> dict[str, Any]:
    """The `timing` block of an agent-fleet report. `within_target` compares the
    snapshot refresh plus the p95 cycle with `target_seconds`; None when no
    cycle ran."""
    cycles = summarize_durations(cycle_seconds)
    refresh_plus_cycle = (
        None if cycles["p95"] is None else snapshot_load_seconds + float(cycles["p95"])
    )
    return {
        "snapshot_load_seconds": snapshot_load_seconds,
        "cycle_seconds": cycles,
        "refresh_plus_cycle_p95_seconds": refresh_plus_cycle,
        "target_cycle_time_seconds": target_seconds,
        "within_target": None
        if refresh_plus_cycle is None
        else refresh_plus_cycle <= target_seconds,
        # Information only: many decisions on one snapshot, not one live cycle.
        "total_run_seconds": total_seconds,
    }
