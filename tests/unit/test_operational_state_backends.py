"""The guardrail counters' backends (src/guardrails/*operational_state.py) behave
alike: reserve is atomic, drains are leases, release undoes a reservation.

The same cases run on the in-memory, SQLite and Redis (fakeredis with Lua)
backends. The SQLite race uses separate processes on one file, which is the
case the backend exists for.
"""

from __future__ import annotations

import datetime as dt
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from data_contracts.schemas import ActionTier, FeatureMaturity
from src.config import GuardrailSettings
from src.guardrails.adapter import build_guardrail_evaluator, build_operational_state
from src.guardrails.operational_state import (
    InMemoryOperationalState,
    OperationalState,
    Reservation,
)
from src.guardrails.redis_operational_state import RedisOperationalState
from src.guardrails.sqlite_operational_state import SqliteOperationalState

NOW = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.UTC)


def _in_memory(tmp_path: Path) -> OperationalState:
    return InMemoryOperationalState(drain_lease_hours=4)


def _sqlite(tmp_path: Path) -> OperationalState:
    return SqliteOperationalState(tmp_path / "state.sqlite", drain_lease_hours=4)


def _redis(tmp_path: Path) -> OperationalState:
    fakeredis = pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")
    return RedisOperationalState(
        client=fakeredis.FakeRedis(decode_responses=True), drain_lease_hours=4
    )


BACKENDS: dict[str, Callable[[Path], OperationalState]] = {
    "in_memory": _in_memory,
    "sqlite": _sqlite,
    "redis": _redis,
}


@pytest.fixture(params=list(BACKENDS))
def state(request, tmp_path: Path) -> OperationalState:
    return BACKENDS[request.param](tmp_path)


def test_satisfies_the_protocol(state: OperationalState) -> None:
    assert isinstance(state, OperationalState)


def test_reserve_takes_drain_slots_up_to_the_limit(state: OperationalState) -> None:
    first = state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=2, now=NOW)
    second = state.reserve("d2", ActionTier.DRAIN, max_concurrent_drains=2, now=NOW)
    third = state.reserve("d3", ActionTier.DRAIN, max_concurrent_drains=2, now=NOW)
    assert first == Reservation(ok=True, concurrent_drains=0, actions_in_last_hour=0)
    assert second == Reservation(ok=True, concurrent_drains=1, actions_in_last_hour=1)
    assert third == Reservation(ok=False, concurrent_drains=2, actions_in_last_hour=2)
    assert state.concurrent_drains(now=NOW) == 2
    assert state.actions_in_last_hour(now=NOW) == 2  # the refused one is not recorded


def test_non_drain_reservations_ignore_the_drain_limit(state: OperationalState) -> None:
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    cordon = state.reserve("c1", ActionTier.CORDON, max_concurrent_drains=1, now=NOW)
    assert cordon.ok and cordon.concurrent_drains == 1
    assert state.concurrent_drains(now=NOW) == 1
    assert state.actions_in_last_hour(now=NOW) == 2


def test_release_frees_the_slot_and_the_hourly_count(state: OperationalState) -> None:
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    state.release("d1")
    assert state.concurrent_drains(now=NOW) == 0
    assert state.actions_in_last_hour(now=NOW) == 0
    assert state.reserve("d2", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW).ok


def test_complete_drain_frees_the_slot_but_keeps_the_action(state: OperationalState) -> None:
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    state.complete_drain("d1")
    assert state.concurrent_drains(now=NOW) == 0
    assert state.actions_in_last_hour(now=NOW) == 1


def test_drain_lease_expires(state: OperationalState) -> None:
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    later = NOW + dt.timedelta(hours=4, seconds=1)
    assert state.concurrent_drains(now=NOW + dt.timedelta(hours=3)) == 1
    assert state.concurrent_drains(now=later) == 0
    assert state.reserve("d2", ActionTier.DRAIN, max_concurrent_drains=1, now=later).ok


def test_actions_leave_the_hourly_count_after_an_hour(state: OperationalState) -> None:
    state.reserve("a1", ActionTier.WARN, max_concurrent_drains=1, now=NOW)
    state.reserve(
        "a2", ActionTier.WARN, max_concurrent_drains=1, now=NOW + dt.timedelta(minutes=30)
    )
    assert state.actions_in_last_hour(now=NOW + dt.timedelta(minutes=59)) == 2
    assert state.actions_in_last_hour(now=NOW + dt.timedelta(minutes=61)) == 1


def test_prune_reports_expired_drains(state: OperationalState) -> None:
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    assert state.prune(now=NOW + dt.timedelta(hours=1)) == 0
    assert state.prune(now=NOW + dt.timedelta(hours=5)) == 1
    assert state.concurrent_drains(now=NOW + dt.timedelta(hours=5)) == 0


def test_threads_racing_for_drain_slots_take_exactly_the_limit(state: OperationalState) -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda i: state.reserve(
                    f"d{i}", ActionTier.DRAIN, max_concurrent_drains=3, now=NOW
                ),
                range(24),
            )
        )
    assert sum(r.ok for r in results) == 3
    assert state.concurrent_drains(now=NOW) == 3


def test_in_memory_keeps_drains_without_a_lease() -> None:
    """The replay demo's counters: no lease, a drain stays until completed."""
    state = InMemoryOperationalState()
    state.reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    assert state.concurrent_drains(now=NOW + dt.timedelta(days=30)) == 1


def test_in_memory_reserve_goes_through_subclass_overrides() -> None:
    """src/simulator/replay.py overrides record_action to skip warnings; reserve
    must call the override, not bypass it."""

    class SkipWarnings(InMemoryOperationalState):
        def record_action(self, action_id, proposed_action, *, now=None):
            if proposed_action != ActionTier.WARN:
                super().record_action(action_id, proposed_action, now=now)

    state = SkipWarnings()
    state.reserve("w1", ActionTier.WARN, max_concurrent_drains=1, now=NOW)
    state.reserve("c1", ActionTier.CORDON, max_concurrent_drains=1, now=NOW)
    assert state.actions_in_last_hour(now=NOW) == 1


def test_sqlite_state_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    SqliteOperationalState(path).reserve("d1", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW)
    reopened = SqliteOperationalState(path)
    assert reopened.concurrent_drains(now=NOW) == 1
    assert not reopened.reserve("d2", ActionTier.DRAIN, max_concurrent_drains=1, now=NOW).ok


def _reserve_in_process(path: str, index: int, queue) -> None:
    state = SqliteOperationalState(path)
    queue.put(state.reserve(f"d{index}", ActionTier.DRAIN, max_concurrent_drains=2, now=NOW).ok)


def test_sqlite_processes_racing_for_drain_slots_take_exactly_the_limit(tmp_path: Path) -> None:
    path = str(tmp_path / "state.sqlite")
    SqliteOperationalState(path)  # create the schema before the race
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [ctx.Process(target=_reserve_in_process, args=(path, i, queue)) for i in range(6)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    outcomes = [queue.get(timeout=5) for _ in processes]
    assert sum(outcomes) == 2
    assert SqliteOperationalState(path).concurrent_drains(now=NOW) == 2


def test_sqlite_rejects_a_non_positive_lease(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="drain_lease_hours"):
        SqliteOperationalState(tmp_path / "state.sqlite", drain_lease_hours=0)


def test_build_operational_state_picks_the_configured_backend(tmp_path: Path) -> None:
    settings = GuardrailSettings.load()
    assert settings.operational_state_backend == "sqlite"  # the shipped default
    built = build_operational_state(settings)
    assert isinstance(built, SqliteOperationalState)
    from dataclasses import replace

    assert isinstance(
        build_operational_state(replace(settings, operational_state_backend="in_memory")),
        InMemoryOperationalState,
    )
    with pytest.raises(ValueError, match="unknown operational_state backend"):
        build_operational_state(replace(settings, operational_state_backend="etcd"))


def _drain_proposal(action_id: str) -> dict:
    return {
        "action_id": action_id,
        "drive_id": f"D-{action_id}",
        "proposed_action": ActionTier.DRAIN.value,
        "p_fail": 0.99,
        "feature_confidence": 0.99,
        "feature_maturity": FeatureMaturity.MATURE.value,
        "stale_telemetry": False,
    }


def test_evaluators_sharing_sqlite_state_let_one_drain_through(tmp_path: Path) -> None:
    """Two evaluators (two API workers, say) on one file, racing: one drain
    passes; the others are blocked by HARD_MAX_DRAINS, not silently let through."""
    path = tmp_path / "shared.sqlite"
    evaluators = [
        build_guardrail_evaluator(
            operational_state=SqliteOperationalState(path), max_concurrent_drains=1
        )
        for _ in range(2)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: evaluators[i % 2](_drain_proposal(f"a{i}")), range(16)))
    passed = [r for r in results if r["passed"]]
    assert len(passed) == 1
    for blocked in (r for r in results if not r["passed"]):
        assert any(v["rule_id"] == "HARD_MAX_DRAINS" for v in blocked["violations"])
    assert SqliteOperationalState(path).concurrent_drains() == 1


def test_a_lost_slot_is_re_evaluated_as_blocked() -> None:
    """The rules pass on counts read before another caller takes the slot; the
    reservation then fails and the result must say blocked."""

    class TakenBetweenReadAndReserve(InMemoryOperationalState):
        def concurrent_drains(self, *, now=None):
            count = super().concurrent_drains(now=now)
            if not self._active_drains:  # the first read: someone drains right after
                self._active_drains.add("other")
            return count

    state = TakenBetweenReadAndReserve()
    evaluate = build_guardrail_evaluator(operational_state=state, max_concurrent_drains=1)
    result = evaluate(_drain_proposal("mine"))
    assert result["passed"] is False
    assert any(v["rule_id"] == "HARD_MAX_DRAINS" for v in result["violations"])
    assert state._active_drains == {"other"}
