"""Connects the compiled MAPE-K agent graph to the FastAPI audit/approval
store (src/api/store.py): every cycle's outcome — a pending human-review
action, or a completed decision with its provisional trust score — is
recorded so the dashboards and approval queue reflect real agent activity,
and approve/reject genuinely resumes the paused LangGraph thread rather
than only updating the store.

A decision on a paused action runs in this order, so no step can be lost or
done twice:

1. Claim the action in the store, atomically. A second approve, or an approve
   racing the timeout sweep, gets `ActionConflict` (HTTP 409).
2. Settle the guardrail counters. A rejected action that held a reservation
   gives it back; an approved action that guardrails had blocked never reserved
   one, so it is recorded now and counts against the limits.
3. Resume the graph. If that raises, the claim is marked `failed` with the
   error and `ResumeFailed` is raised (HTTP 502); `retry_resume` resumes it
   later with the same payload.

`expire_overdue` is the review-timeout sweep: a pending review past its SLA
(1 hour for migrate or drain, 24 hours otherwise; `configs/agent.yaml`) is
claimed as `expired` by `system:timeout` and resumed with the safe fallback.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from data_contracts.schemas import ActionTier
from src.agent.human_review_timeout import resolve_timeout_fallback
from src.agent.nodes import ACTING_TIER_ORDER, weaker_tier
from src.api.store import InMemoryAuditStore, PendingAction
from src.config import AgentSettings, ModelSettings
from src.guardrails.operational_state import OperationalState
from src.logging_config import get_logger
from src.reliability.audit import build_provisional_assessment

logger = get_logger(__name__)

CRITICAL_TIERS = frozenset({ActionTier.MIGRATE.value, ActionTier.DRAIN.value})
TIMEOUT_OPERATOR_ID = "system:timeout"
TIMEOUT_REASON_CODE = "review_sla_expired"


class ResumeFailed(RuntimeError):
    """The decision was recorded but resuming the agent thread raised."""


@dataclass
class AgentOrchestrator:
    app: CompiledStateGraph
    store: InMemoryAuditStore
    horizon_days: int = field(default_factory=lambda: ModelSettings.load().primary_horizon_days)
    target_cycle_time_seconds: float = field(
        default_factory=lambda: AgentSettings.load().target_cycle_time_seconds
    )
    #: The guardrail counters the graph's evaluator uses; None leaves them alone
    #: (a test graph with a stub evaluator).
    operational_state: OperationalState | None = None
    critical_sla_hours: float = field(
        default_factory=lambda: AgentSettings.load().critical_sla_hours
    )
    non_critical_sla_hours: float = field(
        default_factory=lambda: AgentSettings.load().non_critical_sla_hours
    )
    timeout_fallback_action: str = field(
        default_factory=lambda: AgentSettings.load().timeout_fallback_action
    )
    _thread_locks: dict[str, threading.Lock] = field(default_factory=dict, repr=False)
    _locks_guard: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _thread_lock(self, thread_id: str) -> threading.Lock:
        """One invocation at a time per LangGraph thread, in this process: two
        run-cycle calls on one thread id, or a cycle and a resume, would
        otherwise write the same checkpoint concurrently. Across processes the
        API runs one worker (docs/adr/0007-no-authentication-on-the-approval-api.md)."""
        with self._locks_guard:
            return self._thread_locks.setdefault(thread_id, threading.Lock())

    def run_cycle(self, thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        # LangGraph's own examples use this exact {} + configurable-dict
        # invoke() shape; mypy's overload resolution for Pregel.invoke is
        # overly strict about the plain-dict config literal here.
        with self._thread_lock(thread_id):
            start = time.perf_counter()
            result = self.app.invoke({}, config=config)  # type: ignore[call-overload]
            duration_seconds = time.perf_counter() - start
        return self._handle_result(thread_id, result, cycle_duration_seconds=duration_seconds)

    def resume_after_decision(
        self,
        action_id: str,
        *,
        approve: bool,
        operator_id: str,
        reason_code: str,
        comment: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "approved": approve,
            "operator_id": operator_id,
            "reason_code": reason_code,
            "comment": comment,
        }
        # Claimed before resuming: if the resume then raises, the audit trail
        # still shows the decision (fail-safe over fail-silent), and the claim
        # keeps a second request from resuming the thread again.
        action = self.store.claim_action(
            action_id,
            status="approved" if approve else "rejected",
            operator_id=operator_id,
            reason_code=reason_code,
            comment=comment,
            resume_payload=payload,
        )
        self._settle_guardrail_counters(
            action, executed_tier=action.proposed_action if approve else None
        )
        return self._resume(action)

    def retry_resume(self, action_id: str) -> dict[str, Any]:
        """Resume a decided action whose resume failed or was cut off (the
        process died between the claim and the end of the resume). Safe to call
        again: a thread that is no longer paused is only marked resumed. A
        thread that finished but died before its decision was written to the
        trail is not re-recorded."""
        action = self.store.get_action(action_id)
        if action is None:
            raise KeyError(f"Unknown action_id: {action_id}")
        if action.status == "pending":
            raise ValueError(f"Action {action_id} has not been decided")
        if action.resume_state == "resumed":
            return {"status": "already_resumed", "action_id": action_id}
        snapshot = self.app.get_state({"configurable": {"thread_id": action.thread_id}})
        if not snapshot.next:
            self.store.mark_resumed(action_id)
            return {"status": "already_resumed", "action_id": action_id}
        # Still paused at the review: resume it with the decision. Past it (a
        # later node raised): continue from the last checkpoint.
        awaiting_review = any(task.interrupts for task in snapshot.tasks)
        return self._resume(action, continue_only=not awaiting_review)

    def expire_overdue(self, *, now: dt.datetime | None = None) -> list[dict[str, Any]]:
        """Expire every pending review past its SLA and resume it with the
        fallback tier. An action an operator decides in the meantime is skipped
        (the claim fails), not expired."""
        now = now or dt.datetime.now(dt.UTC)
        fallback = ActionTier(self.timeout_fallback_action)
        outcomes: list[dict[str, Any]] = []
        for action in self.store.list_pending_actions():
            created_at = dt.datetime.fromisoformat(action.created_at)
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=dt.UTC)
            if (
                resolve_timeout_fallback(
                    created_at=created_at,
                    is_critical=action.is_critical,
                    now=now,
                    critical_sla_hours=self.critical_sla_hours,
                    non_critical_sla_hours=self.non_critical_sla_hours,
                    fallback_action=fallback,
                )
                is None
            ):
                continue
            payload = {
                "approved": False,
                "timeout_fallback": fallback.value,
                "operator_id": TIMEOUT_OPERATOR_ID,
                "reason_code": TIMEOUT_REASON_CODE,
                "comment": None,
            }
            try:
                claimed = self.store.claim_action(
                    action.action_id,
                    status="expired",
                    operator_id=TIMEOUT_OPERATOR_ID,
                    reason_code=TIMEOUT_REASON_CODE,
                    resume_payload=payload,
                    now=now,
                )
            except ValueError:
                continue  # decided by an operator since it was listed
            self._settle_guardrail_counters(
                claimed, executed_tier=weaker_tier(claimed.proposed_action, fallback.value)
            )
            try:
                outcomes.append(self._resume(claimed))
            except ResumeFailed as exc:
                outcomes.append(
                    {"status": "resume_failed", "action_id": claimed.action_id, "error": str(exc)}
                )
        return outcomes

    def _settle_guardrail_counters(
        self, action: PendingAction, *, executed_tier: str | None
    ) -> None:
        if self.operational_state is None:
            return
        if action.guardrail_passed:
            # The reservation was for the proposed tier; give it back and
            # record what will actually run.
            self.operational_state.release(action.action_id)
        if executed_tier is not None and executed_tier in ACTING_TIER_ORDER:
            self.operational_state.record_action(action.action_id, ActionTier(executed_tier))

    def _resume(self, action: PendingAction, *, continue_only: bool = False) -> dict[str, Any]:
        config = {"configurable": {"thread_id": action.thread_id}}
        start = time.perf_counter()
        graph_input: Command | None = (
            None if continue_only else Command(resume=action.resume_payload)
        )
        try:
            with self._thread_lock(action.thread_id):
                result = self.app.invoke(graph_input, config=config)  # type: ignore[call-overload]
        except Exception as exc:
            self.store.mark_resume_failed(action.action_id, f"{type(exc).__name__}: {exc}")
            logger.error("resume_failed", action_id=action.action_id, error=str(exc))
            raise ResumeFailed(
                f"Decision on {action.action_id} recorded, but resuming the agent failed: {exc}"
            ) from exc
        # This times only the resume-to-completion span (Execute onward),
        # not the human's response time - the wait for a human decision
        # isn't part of the "loop cycle time" target this measures.
        duration_seconds = time.perf_counter() - start
        self.store.mark_resumed(action.action_id)
        return self._handle_result(
            action.thread_id, result, cycle_duration_seconds=duration_seconds
        )

    def _handle_result(
        self, thread_id: str, result: dict[str, Any], *, cycle_duration_seconds: float
    ) -> dict[str, Any]:
        if cycle_duration_seconds > self.target_cycle_time_seconds:
            # docs/design_goal.md section 26 target: < 5 minutes. This is a
            # soft signal (a log warning, not an exception) - a slow cycle
            # isn't unsafe, just worth noticing.
            logger.warning(
                "mapek_cycle_exceeded_target",
                thread_id=thread_id,
                cycle_duration_seconds=round(cycle_duration_seconds, 2),
                target_cycle_time_seconds=self.target_cycle_time_seconds,
            )

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            proposal = payload["proposal"]
            guardrail_result = payload.get("guardrail_result") or {}
            # Created on the wall clock, not the drive's date: the review SLA
            # runs in real time.
            self.store.add_pending_action(
                PendingAction(
                    action_id=proposal["action_id"],
                    drive_id=proposal["drive_id"],
                    proposed_action=proposal["proposed_action"],
                    p_fail=proposal["p_fail"],
                    guardrail_violations=guardrail_result.get("violations", []),
                    fleet_snapshot_id=payload.get("fleet_snapshot_id") or "",
                    created_at=dt.datetime.now(dt.UTC).isoformat(),
                    thread_id=thread_id,
                    is_critical=proposal["proposed_action"] in CRITICAL_TIERS,
                    guardrail_passed=bool(guardrail_result.get("passed", False)),
                )
            )
            return {
                "status": "pending_review",
                "action_id": proposal["action_id"],
                "state": result,
                "cycle_duration_seconds": cycle_duration_seconds,
            }

        assessment = build_provisional_assessment(result)
        if assessment["trust_score"] is not None:
            trust_score = assessment["trust_score"]
            timestamp = result.get("timestamp")
            # The drive-day the prediction was made on, used to join this
            # decision to its label once the horizon completes
            # (src/reliability/batch.py): the snapshot's `as_of` when the
            # proposal carries one, else the cycle's wall-clock date (the
            # demo fleet has no drive dates, so its decisions cannot be
            # resolved against real labels).
            as_of = result["proposed_action"].get("as_of")
            if as_of:
                observed_date = dt.date.fromisoformat(str(as_of)[:10])
            else:
                observed_date = (
                    dt.datetime.fromisoformat(timestamp).date() if timestamp else dt.date.today()
                )
            self.store.add_decision(
                {
                    "decision_id": assessment["decision_id"],
                    "action_id": trust_score.action_id,
                    "drive_id": result["proposed_action"]["drive_id"],
                    "date": observed_date,
                    "horizon_days": self.horizon_days,
                    "timestamp": timestamp,
                    "proposed_action": result["proposed_action"]["proposed_action"],
                    "human_review_required": result.get("human_review_required", False),
                    "human_decision": result.get("human_decision"),
                    "override_reason_code": result.get("human_review_reason_code"),
                    "execution_result": result.get("execution_result"),
                    "validation_result": result.get("validation_result"),
                    "trust_score_provisional": trust_score.trust_score_provisional,
                    "trust_score_final": trust_score.trust_score_final,
                    "safety_violation": trust_score.safety_violation,
                    "guardrail_severity": trust_score.guardrail_severity.value,
                    "cycle_duration_seconds": cycle_duration_seconds,
                    "guardrail_result": result.get("guardrail_result"),
                    "post_action_guardrail_result": result.get("post_action_guardrail_result"),
                    "feature_explanations": assessment["explanation"],
                }
            )
        return {
            "status": "completed",
            "result": result,
            "state": result,
            "cycle_duration_seconds": cycle_duration_seconds,
        }
