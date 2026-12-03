"""Phase 10 hardening of the approval flow (src/api/store.py claim_action,
src/agent/orchestrator.py): one decision per action, a failed resume can be
retried, decisions settle the guardrail counters, and overdue reviews expire to
a safe fallback."""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from data_contracts.schemas import ActionTier, FeatureMaturity
from src.agent.deps import AgentDependencies
from src.agent.graph import build_agent_graph
from src.agent.nodes import weaker_tier
from src.agent.orchestrator import TIMEOUT_OPERATOR_ID, AgentOrchestrator, ResumeFailed
from src.api.main import app, get_orchestrator
from src.api.store import ActionConflict, InMemoryAuditStore, PendingAction, SQLiteAuditStore
from src.guardrails.adapter import build_guardrail_evaluator
from src.guardrails.operational_state import InMemoryOperationalState
from tests.support import IMMEDIATE_ESCALATION_PLAN_KWARGS

# A drain on the last healthy node: blocked by HARD_NO_LAST_NODE, so it waits for review.
BLOCKED_DRAIN = {
    "drive_id": "D-1",
    "p_fail": 0.95,
    "feature_confidence": 0.95,
    "feature_maturity": FeatureMaturity.MATURE,
    "stale_telemetry": False,
    "is_last_healthy_node_in_domain": True,
}
DECISION = {"operator_id": "op-1", "reason_code": "CONFIRMED_TRAJECTORY"}


def _validator(execution_result: dict) -> dict:
    return {"data_integrity_ok": True, "service_continuity_ok": True, "quorum_ok": True}


class _Executor:
    """Records what ran; raises on the first `fail_times` calls."""

    def __init__(self, fail_times: int = 0) -> None:
        self.fail_times = fail_times
        self.calls: list[dict] = []

    def __call__(self, action: dict) -> dict:
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("executor unavailable")
        self.calls.append(action)
        return {
            "action_id": action["action_id"],
            "drive_id": action["drive_id"],
            "proposed_action": action["proposed_action"],
            "success": True,
        }


def _orchestrator(
    store: InMemoryAuditStore,
    *,
    drive: dict = BLOCKED_DRAIN,
    executor: _Executor | None = None,
    guardrail_evaluator=None,
    operational_state: InMemoryOperationalState | None = None,
) -> AgentOrchestrator:
    operational_state = operational_state or InMemoryOperationalState()
    deps = AgentDependencies(
        fleet_state_provider=lambda: {"fleet_snapshot_id": "snap-1", "drives": [drive]},
        predictor=lambda snap: {"drives": snap["drives"]},
        guardrail_evaluator=guardrail_evaluator
        or build_guardrail_evaluator(operational_state=operational_state),
        executor=executor or _Executor(),
        validator=_validator,
    )
    graph = build_agent_graph(deps, plan_kwargs=IMMEDIATE_ESCALATION_PLAN_KWARGS).compile(
        checkpointer=InMemorySaver()
    )
    return AgentOrchestrator(
        app=graph,
        store=store,
        operational_state=operational_state,
        critical_sla_hours=1,
        non_critical_sla_hours=24,
        timeout_fallback_action="cordon",
    )


@pytest.fixture
def api():
    store = InMemoryAuditStore()
    orchestrator = _orchestrator(store)
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    yield TestClient(app), store, orchestrator
    app.dependency_overrides.clear()


def _pending_id(store: InMemoryAuditStore) -> str:
    (action,) = store.list_pending_actions()
    return action.action_id


# --- one decision per action -----------------------------------------------------


def test_concurrent_approvals_resume_the_thread_once(api):
    test_client, store, orchestrator = api
    orchestrator.run_cycle("race")
    action_id = _pending_id(store)

    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(
            pool.map(
                lambda _: test_client.post(f"/api/v1/actions/{action_id}/approve", json=DECISION),
                range(8),
            )
        )
    codes = sorted(r.status_code for r in responses)
    assert codes == [200] + [409] * 7
    assert len(store.list_decisions()) == 1  # the thread completed exactly once


def test_approve_and_reject_racing_leave_one_decision(api):
    test_client, store, orchestrator = api
    orchestrator.run_cycle("approve-vs-reject")
    action_id = _pending_id(store)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(
            pool.map(
                lambda verb: test_client.post(f"/api/v1/actions/{action_id}/{verb}", json=DECISION),
                ["approve", "reject"],
            )
        )
    assert sorted(r.status_code for r in responses) == [200, 409]
    assert store.get_action(action_id).status in {"approved", "rejected"}


def test_sqlite_stores_on_one_file_let_one_claim_through(tmp_path):
    path = tmp_path / "audit.sqlite"
    first, second = SQLiteAuditStore(path), SQLiteAuditStore(path)
    first.add_pending_action(
        PendingAction(
            action_id="a1",
            drive_id="D-1",
            proposed_action="drain",
            p_fail=0.9,
            guardrail_violations=[],
            fleet_snapshot_id="s",
            created_at="2026-12-03T00:00:00+00:00",
        )
    )

    def claim(store_and_operator):
        store, operator = store_and_operator
        try:
            store.claim_action("a1", status="approved", operator_id=operator, reason_code="r")
            return operator
        except ActionConflict:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [
            w
            for w in pool.map(
                claim, [(first, f"op-{i}") if i % 2 else (second, f"op-{i}") for i in range(8)]
            )
            if w
        ]
    assert len(winners) == 1
    assert second.get_action("a1").operator_id == winners[0]  # the other process sees it


def test_rows_written_before_the_new_fields_still_load(tmp_path):
    import json
    import sqlite3

    path = tmp_path / "audit.sqlite"
    SQLiteAuditStore(path).close()  # create the schema
    old_row = {
        "action_id": "old",
        "drive_id": "D-9",
        "proposed_action": "drain",
        "p_fail": 0.9,
        "guardrail_violations": [],
        "fleet_snapshot_id": "s",
        "created_at": "2026-10-01T00:00:00+00:00",
        "thread_id": "t",
        "status": "approved",
        "operator_id": "op",
        "reason_code": "r",
        "comment": None,
        "decided_at": "2026-10-01T00:05:00+00:00",
    }
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO pending_actions (action_id, body) VALUES (?, ?)",
            ("old", json.dumps(old_row)),
        )
    action = SQLiteAuditStore(path).get_action("old")
    assert action.status == "approved"
    assert action.resume_state == "none" and action.is_critical is False


# --- resume failure and retry ---------------------------------------------------------


def test_a_failed_resume_returns_502_and_retry_finishes_it():
    store = InMemoryAuditStore()
    executor = _Executor(fail_times=1)
    orchestrator = _orchestrator(store, executor=executor)
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    try:
        test_client = TestClient(app)
        orchestrator.run_cycle("flaky")
        action_id = _pending_id(store)

        first = test_client.post(f"/api/v1/actions/{action_id}/approve", json=DECISION)
        assert first.status_code == 502
        action = store.get_action(action_id)
        assert action.status == "approved" and action.resume_state == "failed"
        assert "executor unavailable" in action.resume_error

        again = test_client.post(f"/api/v1/actions/{action_id}/approve", json=DECISION)
        assert again.status_code == 409  # the decision stands; it is not re-decided

        retried = test_client.post(f"/api/v1/actions/{action_id}/retry-resume")
        assert retried.status_code == 200
        assert store.get_action(action_id).resume_state == "resumed"
        assert len(executor.calls) == 1
        assert len(store.list_decisions()) == 1

        repeat = test_client.post(f"/api/v1/actions/{action_id}/retry-resume")
        assert repeat.json()["resume_outcome"]["status"] == "already_resumed"
        assert len(executor.calls) == 1
    finally:
        app.dependency_overrides.clear()


def test_retry_of_an_undecided_action_is_refused(api):
    test_client, store, orchestrator = api
    orchestrator.run_cycle("undecided")
    action_id = _pending_id(store)
    assert test_client.post(f"/api/v1/actions/{action_id}/retry-resume").status_code == 409
    assert test_client.post("/api/v1/actions/nope/retry-resume").status_code == 404


def test_resume_failed_is_raised_directly_by_the_orchestrator():
    store = InMemoryAuditStore()
    orchestrator = _orchestrator(store, executor=_Executor(fail_times=5))
    orchestrator.run_cycle("direct")
    with pytest.raises(ResumeFailed):
        orchestrator.resume_after_decision(_pending_id(store), approve=True, **DECISION)


# --- guardrail counters ------------------------------------------------------------------


def test_an_approved_blocked_drain_is_counted():
    state = InMemoryOperationalState()
    store = InMemoryAuditStore()
    orchestrator = _orchestrator(store, operational_state=state)
    orchestrator.run_cycle("count-me")
    assert state.concurrent_drains() == 0  # blocked: nothing reserved
    orchestrator.resume_after_decision(_pending_id(store), approve=True, **DECISION)
    assert state.concurrent_drains() == 1
    assert state.actions_in_last_hour() == 1


def test_a_rejected_blocked_drain_is_not_counted():
    state = InMemoryOperationalState()
    store = InMemoryAuditStore()
    orchestrator = _orchestrator(store, operational_state=state)
    orchestrator.run_cycle("reject-me")
    orchestrator.resume_after_decision(_pending_id(store), approve=False, **DECISION)
    assert state.concurrent_drains() == 0
    assert state.actions_in_last_hour() == 0


def test_settling_an_action_that_held_a_reservation_releases_it():
    """A review whose guardrails passed (the human_review tier) holds a
    reservation. Rejecting it gives the slot back; a timeout that runs a weaker
    tier swaps the drain for that tier."""
    state = InMemoryOperationalState()
    orchestrator = _orchestrator(InMemoryAuditStore(), operational_state=state)

    def held(action_id: str) -> PendingAction:
        state.reserve(action_id, ActionTier.DRAIN, max_concurrent_drains=5)
        return PendingAction(
            action_id=action_id,
            drive_id="D-1",
            proposed_action="drain",
            p_fail=0.9,
            guardrail_violations=[],
            fleet_snapshot_id="s",
            created_at=dt.datetime.now(dt.UTC).isoformat(),
            guardrail_passed=True,
        )

    orchestrator._settle_guardrail_counters(held("rejected"), executed_tier=None)
    assert state.concurrent_drains() == 0
    assert state.actions_in_last_hour() == 0

    orchestrator._settle_guardrail_counters(held("timed-out"), executed_tier="cordon")
    assert state.concurrent_drains() == 0
    assert state.actions_in_last_hour() == 1


# --- review timeout ------------------------------------------------------------------------


def test_weaker_tier():
    assert weaker_tier("drain", "cordon") == "cordon"
    assert weaker_tier("migrate", "cordon") == "cordon"
    assert weaker_tier("warn", "cordon") == "warn"  # never escalated
    assert weaker_tier("human_review", "cordon") == "cordon"


def _created(store: InMemoryAuditStore) -> dt.datetime:
    (action,) = store.list_pending_actions()
    return dt.datetime.fromisoformat(action.created_at)


def test_a_critical_review_expires_after_an_hour_to_a_cordon():
    store = InMemoryAuditStore()
    executor = _Executor()
    state = InMemoryOperationalState()
    orchestrator = _orchestrator(store, executor=executor, operational_state=state)
    orchestrator.run_cycle("critical")
    (pending,) = store.list_pending_actions()
    assert pending.is_critical
    created = _created(store)

    assert orchestrator.expire_overdue(now=created + dt.timedelta(minutes=59)) == []
    assert store.get_action(pending.action_id).status == "pending"

    (outcome,) = orchestrator.expire_overdue(now=created + dt.timedelta(minutes=61))
    assert outcome["status"] == "completed"
    action = store.get_action(pending.action_id)
    assert action.status == "expired" and action.operator_id == TIMEOUT_OPERATOR_ID
    assert action.resume_state == "resumed"
    assert [c["proposed_action"] for c in executor.calls] == ["cordon"]
    assert store.list_decisions()[0]["human_decision"] == "timed_out"
    assert state.concurrent_drains() == 0  # a cordon ran, not the drain

    # a second sweep finds nothing to do
    assert orchestrator.expire_overdue(now=created + dt.timedelta(hours=2)) == []


def _always_blocked(proposal: dict) -> dict:
    return {
        "action_id": proposal["action_id"],
        "passed": False,
        "violations": [{"rule_id": "TEST_BLOCK", "severity": "hard", "message": "blocked"}],
        "final_action": proposal["proposed_action"],
        "evaluation_latency_ms": 0.0,
    }


def test_a_non_critical_review_waits_a_day_and_a_weak_tier_is_not_escalated():
    store = InMemoryAuditStore()
    executor = _Executor()
    low_risk = {**BLOCKED_DRAIN, "p_fail": 0.0, "is_last_healthy_node_in_domain": False}
    orchestrator = _orchestrator(
        store, drive=low_risk, executor=executor, guardrail_evaluator=_always_blocked
    )
    assert orchestrator.run_cycle("non-critical")["status"] == "pending_review"
    (pending,) = store.list_pending_actions()
    assert pending.proposed_action in {"monitor", "warn"}
    assert not pending.is_critical
    created = _created(store)

    assert orchestrator.expire_overdue(now=created + dt.timedelta(hours=23)) == []
    orchestrator.expire_overdue(now=created + dt.timedelta(hours=25))
    assert store.get_action(pending.action_id).status == "expired"
    # the fallback (cordon) is stronger, so the proposed tier runs unchanged
    assert [c["proposed_action"] for c in executor.calls] == [pending.proposed_action]


def test_an_operator_decision_wins_over_a_late_sweep():
    store = InMemoryAuditStore()
    orchestrator = _orchestrator(store)
    orchestrator.run_cycle("operator-first")
    created = _created(store)
    action_id = _pending_id(store)
    orchestrator.resume_after_decision(action_id, approve=False, **DECISION)
    assert orchestrator.expire_overdue(now=created + dt.timedelta(hours=5)) == []
    assert store.get_action(action_id).status == "rejected"
