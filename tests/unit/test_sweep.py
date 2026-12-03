"""The sweep job (src/agent/sweep.py, pipelines/run_sweep.py): every step is
idempotent, nothing reads the test period, and one failing step does not stop
the rest."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from data_contracts.schemas import ActionTier, FeatureMaturity
from src.agent import sweep as sweep_module
from src.agent.deps import AgentDependencies
from src.agent.graph import build_agent_graph
from src.agent.orchestrator import AgentOrchestrator, ResumeFailed
from src.api.store import InMemoryAuditStore, SQLiteAuditStore
from src.config import SweepSettings
from src.guardrails.adapter import build_guardrail_evaluator
from src.guardrails.operational_state import InMemoryOperationalState
from src.reliability.drift import build_drift_report, classify_psi
from tests.support import IMMEDIATE_ESCALATION_PLAN_KWARGS

NOW = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.UTC)
TEST_START = dt.date(2026, 7, 17)


def _decision(decision_id: str, drive: str, day: str, action: str = "cordon") -> dict:
    return {
        "decision_id": decision_id,
        "action_id": f"act-{decision_id}",
        "drive_id": drive,
        "date": day,
        "horizon_days": 30,
        "proposed_action": action,
        "trust_score_provisional": 0.8,
        "trust_score_final": None,
        "safety_violation": False,
        "guardrail_severity": "none",
    }


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    path = tmp_path / "labels.parquet"
    pl.DataFrame(
        {
            "drive_id": ["D-1", "D-2", "D-3", "D-4"],
            "date": [
                dt.date(2026, 6, 1),
                dt.date(2026, 6, 1),
                dt.date(2026, 6, 2),
                dt.date(2026, 7, 20),
            ],
            "horizon_days": [30, 30, 30, 30],
            "label": [1, 0, None, 1],
            "days_to_event": [10, None, None, 3],
        },
        schema_overrides={"label": pl.Int8},
    ).write_parquet(path)
    return path


def _settings(tmp_path: Path, labels: Path | None = None, **overrides) -> SweepSettings:
    return SweepSettings(
        lock_path=str(tmp_path / "sweep.lock"),
        report_dir=str(tmp_path / "sweep"),
        labels_path=str(labels or tmp_path / "missing.parquet"),
        **{"knowledge_path": None, **overrides},
    )


# --- audit trust ---------------------------------------------------------------------


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_audit_trust_resolves_once_and_skips_the_test_period(tmp_path, labels, store_kind):
    store = (
        InMemoryAuditStore() if store_kind == "memory" else SQLiteAuditStore(tmp_path / "a.sqlite")
    )
    store.add_decision(_decision("d1", "D-1", "2026-06-01"))  # failed within horizon: correct
    store.add_decision(_decision("d2", "D-2", "2026-06-01"))  # healthy: unnecessary
    store.add_decision(_decision("d3", "D-3", "2026-06-02"))  # censored: stays provisional
    store.add_decision(_decision("d4", "D-4", "2026-07-20"))  # test period: never read
    # demo fleet: wall-clock dated, so on or after the test start; never read
    store.add_decision({**_decision("demo", "D-1042", "2026-12-03")})

    first = sweep_module.sweep_audit_trust(
        store, labels_path=labels, test_start=TEST_START, allow_test_outcomes=False, now=NOW
    )
    assert first == {"unresolved": 1, "resolved": 2, "skipped_test_period": 2}
    by_id = {d["decision_id"]: d for d in store.list_decisions()}
    assert by_id["d1"]["trust_score_final"] is not None
    assert by_id["d2"]["trust_score_final"] is not None
    assert by_id["d1"]["trust_score_final"] > by_id["d2"]["trust_score_final"]
    assert by_id["d3"]["trust_score_final"] is None
    assert by_id["d4"]["trust_score_final"] is None
    trend = {t["action_id"]: t for t in store.trust_trend()}
    assert trend["act-d1"]["trust_score_final"] == by_id["d1"]["trust_score_final"]

    second = sweep_module.sweep_audit_trust(
        store, labels_path=labels, test_start=TEST_START, allow_test_outcomes=False, now=NOW
    )
    assert second["resolved"] == 0  # idempotent


def test_audit_trust_reads_the_test_period_only_when_allowed(tmp_path, labels):
    store = InMemoryAuditStore()
    store.add_decision(_decision("d4", "D-4", "2026-07-20"))
    result = sweep_module.sweep_audit_trust(
        store, labels_path=labels, test_start=TEST_START, allow_test_outcomes=True, now=NOW
    )
    assert result["resolved"] == 1


def test_audit_trust_without_labels_resolves_nothing(tmp_path):
    store = InMemoryAuditStore()
    store.add_decision(_decision("d1", "D-1", "2026-06-01"))
    result = sweep_module.sweep_audit_trust(
        store,
        labels_path=tmp_path / "absent.parquet",
        test_start=TEST_START,
        allow_test_outcomes=False,
        now=NOW,
    )
    assert result["resolved"] == 0 and "not found" in result["note"]


def test_a_resolution_is_written_once(tmp_path):
    store = SQLiteAuditStore(tmp_path / "a.sqlite")
    row = {"decision_id": "d1", "action_id": "a", "trust_score_final": 0.9}
    assert store.add_trust_resolutions([row], labels_sha="x") == 1
    assert store.add_trust_resolutions([{**row, "trust_score_final": 0.1}], labels_sha="y") == 0
    assert store.trust_resolutions()["d1"]["trust_score_final"] == 0.9


# --- reviews and resumes through run_sweep ----------------------------------------------

BLOCKED_DRAIN = {
    "drive_id": "D-1",
    "p_fail": 0.95,
    "feature_confidence": 0.95,
    "feature_maturity": FeatureMaturity.MATURE,
    "stale_telemetry": False,
    "is_last_healthy_node_in_domain": True,
}


class _Executor:
    def __init__(self, fail_times: int = 0) -> None:
        self.fail_times, self.calls = fail_times, []

    def __call__(self, action: dict) -> dict:
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("down")
        self.calls.append(action["proposed_action"])
        return {
            **{k: action[k] for k in ("action_id", "drive_id", "proposed_action")},
            "success": True,
        }


def _orchestrator(store, state, executor) -> AgentOrchestrator:
    deps = AgentDependencies(
        fleet_state_provider=lambda: {"fleet_snapshot_id": "s", "drives": [BLOCKED_DRAIN]},
        predictor=lambda snap: {"drives": snap["drives"]},
        guardrail_evaluator=build_guardrail_evaluator(operational_state=state),
        executor=executor,
        validator=lambda r: {"data_integrity_ok": True, "service_continuity_ok": True},
    )
    graph = build_agent_graph(deps, plan_kwargs=IMMEDIATE_ESCALATION_PLAN_KWARGS).compile(
        checkpointer=InMemorySaver()
    )
    return AgentOrchestrator(
        app=graph,
        store=store,
        operational_state=state,
        critical_sla_hours=1,
        non_critical_sla_hours=24,
        timeout_fallback_action="cordon",
    )


def _step(report, name):
    return next(s for s in report.steps if s.name == name)


def test_run_sweep_expires_an_overdue_review_once(tmp_path):
    store, state, executor = InMemoryAuditStore(), InMemoryOperationalState(), _Executor()
    orchestrator = _orchestrator(store, state, executor)
    orchestrator.run_cycle("t")
    (pending,) = store.list_pending_actions()
    created = dt.datetime.fromisoformat(pending.created_at)
    settings = _settings(tmp_path)

    later = created + dt.timedelta(hours=2)
    report = sweep_module.run_sweep(
        settings,
        now=later,
        orchestrator=orchestrator,
        operational_state=state,
        test_start=TEST_START,
    )
    assert report.failed == []
    assert _step(report, "review_timeouts").detail["expired"] == 1
    assert executor.calls == ["cordon"]
    assert _step(report, "knowledge").status == "skipped"

    again = sweep_module.run_sweep(
        settings,
        now=later,
        orchestrator=orchestrator,
        operational_state=state,
        test_start=TEST_START,
    )
    assert _step(again, "review_timeouts").detail["expired"] == 0
    assert _step(again, "stuck_resumes").detail["retried"] == []
    assert executor.calls == ["cordon"]


def test_run_sweep_retries_a_failed_resume(tmp_path):
    store, state, executor = (
        InMemoryAuditStore(),
        InMemoryOperationalState(),
        _Executor(fail_times=1),
    )
    orchestrator = _orchestrator(store, state, executor)
    orchestrator.run_cycle("t")
    (pending,) = store.list_pending_actions()
    with pytest.raises(ResumeFailed):
        orchestrator.resume_after_decision(
            pending.action_id, approve=True, operator_id="op", reason_code="r"
        )
    assert store.get_action(pending.action_id).resume_state == "failed"

    report = sweep_module.run_sweep(
        _settings(tmp_path), now=NOW, orchestrator=orchestrator, test_start=TEST_START
    )
    assert _step(report, "stuck_resumes").detail["retried"] == [pending.action_id]
    assert store.get_action(pending.action_id).resume_state == "resumed"
    assert executor.calls == ["drain"]


def test_a_failing_step_does_not_stop_the_others(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("labels unreadable")

    monkeypatch.setattr(sweep_module, "sweep_audit_trust", boom)
    state = InMemoryOperationalState(drain_lease_hours=1)
    state.reserve(
        "d",
        ActionTier.DRAIN,
        max_concurrent_drains=1,
        now=NOW,
    )
    report = sweep_module.run_sweep(
        _settings(tmp_path),
        now=NOW + dt.timedelta(hours=2),
        store=InMemoryAuditStore(),
        operational_state=state,
        test_start=TEST_START,
    )
    assert report.failed == ["audit_trust"]
    assert _step(report, "guardrail_state").detail == {"expired_drain_leases": 1}
    assert report.to_dict()["failed"] == ["audit_trust"]


# --- knowledge store and drift --------------------------------------------------------------


class _FakeKB:
    calls: list = []
    latest = dt.date(2026, 8, 20)

    def __init__(self, path):
        self.path = path

    def resolve_outcomes(self, as_of):
        _FakeKB.calls.append(("resolve", as_of))
        return {"written": 0}

    def resolve_trust_scores(self):
        return 0

    def latest_scored_date(self):
        return _FakeKB.latest

    def drift_report(self, *, reference, current, psi_moderate, psi_significant, min_values):
        _FakeKB.calls.append(("drift", reference, current))
        return {"features": {}, "retrain_recommended": False}


@pytest.fixture
def fake_kb(monkeypatch, tmp_path):
    import src.agent.knowledge.store as kb_module

    _FakeKB.calls = []
    monkeypatch.setattr(kb_module, "KnowledgeBase", _FakeKB)
    path = tmp_path / "kb.sqlite"
    path.write_text("")
    return path


def test_knowledge_resolve_is_capped_before_the_test_period(fake_kb):
    result = sweep_module.sweep_knowledge(
        fake_kb, test_start=TEST_START, allow_test_outcomes=False, now=NOW
    )
    assert result["as_of"] == "2026-07-16"
    assert _FakeKB.calls == [("resolve", dt.date(2026, 7, 16))]


def test_drift_uses_a_rolling_window_and_reports_each_end_day_once(tmp_path, fake_kb):
    settings = _settings(
        tmp_path,
        knowledge_path=None,
        drift_reference_start="2026-05-21",
        drift_reference_end="2026-06-02",
        drift_current_days=14,
    )
    out = tmp_path / "drift"
    first = sweep_module.sweep_drift(fake_kb, settings=settings, out_dir=out, test_start=TEST_START)
    # the store's latest day (08-20) is in the test period: capped at 07-16
    assert first["current"] == ["2026-07-03", "2026-07-16"]
    assert (out / "drift_2026-07-16.json").exists()
    second = sweep_module.sweep_drift(
        fake_kb, settings=settings, out_dir=out, test_start=TEST_START
    )
    assert second["written"] is None
    assert sum(1 for c in _FakeKB.calls if c[0] == "drift") == 1


def test_drift_current_window_starts_after_the_reference(tmp_path, fake_kb):
    _FakeKB.latest = dt.date(2026, 6, 10)
    try:
        settings = _settings(
            tmp_path,
            drift_reference_start="2026-05-21",
            drift_reference_end="2026-06-02",
            drift_current_days=14,
        )
        result = sweep_module.sweep_drift(
            fake_kb, settings=settings, out_dir=tmp_path, test_start=TEST_START
        )
        assert result["current"] == ["2026-06-03", "2026-06-10"]
    finally:
        _FakeKB.latest = dt.date(2026, 8, 20)


def test_drift_thresholds_are_parameters():
    assert classify_psi(0.15) == "moderate_shift"
    assert classify_psi(0.15, moderate=0.2, significant=0.3) == "no_significant_shift"
    rng = np.random.default_rng(0)
    report = build_drift_report(
        {"x": rng.normal(size=500)}, {"x": rng.normal(size=500)}, moderate=0.5, significant=0.9
    )
    assert report["thresholds"] == {"moderate": 0.5, "significant": 0.9, "min_values": 0}


# --- the entry point -------------------------------------------------------------------------


def test_a_held_lock_makes_the_next_run_exit_quietly(tmp_path, monkeypatch, capsys):
    import pipelines.run_sweep as run_sweep

    settings = _settings(tmp_path)
    monkeypatch.setattr(run_sweep.SweepSettings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr(run_sweep, "apply_memory_limit_from_config", lambda: None)

    def must_not_build(*args, **kwargs):
        raise AssertionError("a locked-out run must not open the service")

    monkeypatch.setattr(run_sweep, "service_orchestrator", must_not_build)
    with open(settings.lock_path, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run_sweep.main([]) == 0
    assert "already running" in capsys.readouterr().out


def test_the_entry_point_writes_a_report(tmp_path, monkeypatch):
    import contextlib

    import pipelines.run_sweep as run_sweep

    settings = _settings(tmp_path)
    store, state = InMemoryAuditStore(), InMemoryOperationalState()
    orchestrator = _orchestrator(store, state, _Executor())
    monkeypatch.setattr(run_sweep.SweepSettings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr(run_sweep, "apply_memory_limit_from_config", lambda: None)
    monkeypatch.setattr(
        run_sweep, "service_orchestrator", lambda: contextlib.nullcontext(orchestrator)
    )
    assert run_sweep.main(["--now", "2026-12-03T12:00:00+00:00"]) == 0
    (report_path,) = (tmp_path / "sweep").glob("sweep_*.json")
    report = json.loads(report_path.read_text())
    assert report["failed"] == []
    assert {s["name"] for s in report["steps"]} == {
        "review_timeouts",
        "stuck_resumes",
        "audit_trust",
        "knowledge",
        "guardrail_state",
        "drift",
    }


def test_short_series_cannot_recommend_a_retrain():
    """Thirteen daily shares that do not move still give a large PSI; with
    min_values they are marked and do not set the flag."""
    rng = np.random.default_rng(1)
    reference = {"share": 0.0536 + rng.normal(0, 2e-4, 13), "score": rng.beta(2, 30, 5000)}
    current = {"share": 0.0535 + rng.normal(0, 2e-4, 14), "score": rng.beta(2, 30, 5000)}
    report = build_drift_report(reference, current, min_values=100)
    assert report["features"]["share"]["classification"] == "too_few_values"
    assert report["features"]["score"]["classification"] == "no_significant_shift"
    assert report["retrain_recommended"] is False
