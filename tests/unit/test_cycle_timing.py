"""src/agent/timing.py and the `timing` block of `make agent-fleet`'s report."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src.agent.timing import cycle_time_report, summarize_durations
from tests.benchmarks.fleet_fixture import synthetic_fleet


def test_summarize_durations():
    summary = summarize_durations([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary["n"] == 5
    assert summary["p50"] == 3.0
    assert summary["max"] == 100.0
    assert summary["p95"] == pytest.approx(80.8)


def test_an_empty_measurement_is_absent_not_zero():
    assert summarize_durations([]) == {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    report = cycle_time_report(snapshot_load_seconds=10.0, cycle_seconds=[], target_seconds=300)
    assert report["within_target"] is None


def test_the_target_is_refresh_plus_the_p95_cycle():
    fast = cycle_time_report(
        snapshot_load_seconds=200.0, cycle_seconds=[0.1] * 99 + [50.0], target_seconds=300
    )
    assert fast["refresh_plus_cycle_p95_seconds"] == pytest.approx(200.1)
    assert fast["within_target"] is True
    slow = cycle_time_report(
        snapshot_load_seconds=299.0, cycle_seconds=[2.0] * 20, target_seconds=300
    )
    assert slow["within_target"] is False


def test_agent_fleet_reports_timing_without_changing_its_decisions(tmp_path):
    from pipelines import run_agent_fleet

    reports = []
    for run in range(2):
        out = tmp_path / f"run{run}.json"
        with patch.object(
            run_agent_fleet, "build_fleet_dependencies", lambda **kwargs: synthetic_fleet(2000)
        ):
            run_agent_fleet.main(
                ["--cycles", "5", "--out", str(out), "--knowledge", "none", "--thread-id", "t"]
            )
        reports.append(json.loads(out.read_text()))
    timing = reports[0]["timing"]
    assert timing["cycle_seconds"]["n"] == reports[0]["cycles_run"] == 5
    assert timing["snapshot_load_seconds"] > 0
    assert timing["target_cycle_time_seconds"] == 300
    assert timing["within_target"] is True
    strip = lambda r: [{k: v for k, v in d.items()} for d in r["decisions"]]  # noqa: E731
    assert strip(reports[0]) == strip(reports[1])  # timing is beside the decisions, not in them
