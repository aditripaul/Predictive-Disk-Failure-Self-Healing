"""The day-by-day replay engine (src/simulator/replay.py) on a miniature fleet
(tests/replay_fixtures.py), through the real agent graph and guardrails."""

from __future__ import annotations

import polars as pl
import pytest

from src.simulator.fleet import DriveState
from src.simulator.replay import (
    STATE_CODES,
    ReplayEngine,
    SimClockOperationalState,
    cost_timeline,
    events_frame,
    kpis_frame,
)
from tests import replay_fixtures as fx


def _run(tmp_path, **overrides):
    with ReplayEngine(fx.replay_data(tmp_path), fx.settings(**overrides)) as engine:
        while not engine.done:
            engine.step()
        engine.finalize()
        return engine, events_frame(engine.history), kpis_frame(engine.history)


def _kinds(events: pl.DataFrame, drive: str) -> list[str]:
    return events.filter(pl.col("drive_id") == drive).sort("date")["kind"].to_list()


def test_outcomes_follow_what_the_agent_did_before_each_failure(tmp_path):
    engine, events, _ = _run(tmp_path)

    prevented = events.filter(pl.col("kind") == "prevented").row(0, named=True)
    assert prevented["drive_id"] == "A"
    assert prevented["tier"] == "migrate"
    assert prevented["lead_days"] == 2
    assert prevented["date"] == fx.day(2)

    assert _kinds(events, "B") == ["surprise"]
    warned = events.filter(pl.col("kind") == "warned_failure").row(0, named=True)
    assert (warned["drive_id"], warned["lead_days"]) == ("C", 3)

    # D: cordoned day 0, no failure within the 2-day horizon -> false alarm on day 2.
    assert _kinds(events, "D") == ["cordon", "false_alarm"]
    assert events.filter((pl.col("drive_id") == "D") & (pl.col("kind") == "false_alarm"))[
        "date"
    ].item() == fx.day(2)

    for drive in ("A", "B", "C"):
        assert engine.sim.drives[drive].state == DriveState.FAILED
    assert engine.states[engine.drive_idx["A"]] == STATE_CODES["prevented"]
    assert engine.states[engine.drive_idx["B"]] == STATE_CODES["surprise"]


def test_the_second_concurrent_drain_goes_to_review_and_runs_when_approved(tmp_path):
    _, events, kpis = _run(tmp_path)
    assert _kinds(events, "E")[0] == "drain"
    f = events.filter(pl.col("drive_id") == "F").sort("date")
    assert f["kind"].to_list()[:3] == ["review_requested", "review_approved", "drain"]
    assert "HARD_MAX_DRAINS" in f["rules"][0]
    assert f["date"][1] == fx.day(1)  # the simulated operator decides the next day
    final = kpis.row(-1, named=True)
    assert final["reviews_requested"] == final["reviews_approved"] == 1


def test_manual_review_waits_for_a_person_and_resumes_the_paused_thread(tmp_path):
    with ReplayEngine(fx.replay_data(tmp_path), fx.settings(review_policy="manual")) as engine:
        engine.step()
        engine.step()
        pending = engine.pending_reviews()
        assert [p["drive_id"] for p in pending] == ["F"]
        assert engine.sim.drives["F"].state == DriveState.HEALTHY

        added = engine.decide_review(
            pending[0]["review_id"],
            approved=True,
            operator_id="tester",
            reason_code="manual_approve",
        )
        assert [e["kind"] for e in added] == ["review_approved", "drain"]
        assert engine.sim.drives["F"].state == DriveState.DRAINED
        assert engine.history[-1].kpis["reviews_approved"] == 1
        assert engine.pending_reviews() == []


def test_a_declined_drive_is_not_proposed_again(tmp_path):
    with ReplayEngine(fx.replay_data(tmp_path), fx.settings(review_policy="manual")) as engine:
        engine.step()
        review = engine.pending_reviews()[0]
        engine.decide_review(
            review["review_id"], approved=False, operator_id="tester", reason_code="manual_reject"
        )
        engine.step()
        events = events_frame(engine.history)
    assert _kinds(events, "F") == ["review_requested", "review_rejected"]


def test_daily_capacity_defers_actions_to_the_next_day(tmp_path):
    _, events, kpis = _run(tmp_path, actions_per_day=1)
    day0 = events.filter(
        (pl.col("date") == fx.day(0)) & pl.col("kind").is_in(["cordon", "migrate", "drain"])
    )
    assert day0.height == 1
    assert kpis.row(0, named=True)["deferred"] >= 1
    # Watches are notifications: they do not count against the capacity.
    assert "warn" in events.filter(pl.col("date") == fx.day(0))["kind"].to_list()


def test_kpis_match_the_event_log(tmp_path):
    _, events, kpis = _run(tmp_path)
    final = kpis.row(-1, named=True)
    counts = dict(events.group_by("kind").len().iter_rows())
    for kind in ("prevented", "surprise", "warned_failure", "false_alarm"):
        assert final[kind] == counts.get(kind, 0)
    for tier in ("warn", "cordon", "migrate", "drain"):
        assert final[f"actions_{tier}"] == counts.get(tier, 0)
    assert final["failures"] == len(fx.FAILURES)


def test_cost_timeline_is_the_documented_formula(tmp_path):
    engine, events, kpis = _run(tmp_path)
    costs = fx.DEMO_CONFIG["costs"]
    timeline = cost_timeline(
        events, engine.dates, failure_cost=4000, p_save=0.9, action_cost=costs["action_cost"]
    )
    final = kpis.row(-1, named=True)
    spend = sum(final[f"actions_{t}"] * c for t, c in costs["action_cost"].items())
    # savings = P * s * F - sum of action costs (docs/demo_q3_replay.md)
    assert timeline["savings"][-1] == pytest.approx(final["prevented"] * 0.9 * 4000 - spend)
    assert timeline["reactive"][-1] == pytest.approx(final["failures"] * 4000)


def test_maturity_is_point_in_time(tmp_path):
    with ReplayEngine(fx.replay_data(tmp_path), fx.settings()) as engine:
        engine.first_seen["A"] = fx.day(0)
        assert engine.maturity_on("A", fx.day(0), stale=False) == "WARMUP"
        assert engine.maturity_on("A", fx.day(29), stale=False) == "MATURE"
        assert engine.maturity_on("A", fx.day(29), stale=True) == "STALE"


def test_sim_clock_rate_limit_counts_only_fleet_changing_actions():
    import datetime as dt

    from data_contracts.schemas import ActionTier

    ops = SimClockOperationalState()
    start = dt.datetime(2026, 7, 17, tzinfo=dt.UTC)
    for k in range(5):
        ops.now = start + dt.timedelta(minutes=12 * k)
        ops.record_action(f"a{k}", ActionTier.CORDON)
        ops.record_action(f"w{k}", ActionTier.WARN)
    ops.now = start + dt.timedelta(minutes=60)
    # five actions 12 minutes apart: the first is exactly an hour old, so four are in the hour
    assert ops.actions_in_last_hour() == 4


def test_an_action_whose_horizon_outlasts_the_data_is_pending_not_a_false_alarm(tmp_path):
    import datetime as dt

    last = fx.day(4)
    # A 10-day horizon runs past the data (known to the last day) for every unfailed action.
    _, events, kpis = _run(tmp_path, outcome_days=10, outcome_known_until=last)
    final = kpis.row(-1, named=True)
    pending = events.filter(pl.col("kind") == "outcome_pending")
    assert set(pending["drive_id"]) == {"D", "E", "F"}
    assert final["outcome_pending"] == pending.height
    assert final["false_alarm"] == 0
    assert _kinds(events, "A")[-1] == "prevented"  # A fails inside the window

    # With outcomes known far enough ahead, the same actions become false alarms.
    _, events, kpis = _run(
        tmp_path / "later", outcome_days=10, outcome_known_until=last + dt.timedelta(days=30)
    )
    assert kpis.row(-1, named=True)["outcome_pending"] == 0
    assert set(events.filter(pl.col("kind") == "false_alarm")["drive_id"]) == {"D", "E", "F"}
