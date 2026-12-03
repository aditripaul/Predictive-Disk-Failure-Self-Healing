"""The sweep job (`make sweep`, `pipelines/run_sweep.py`): the housekeeping the
running service needs on a timer, as one idempotent pass (Phase 9 and the
Phase 10 review timeout).

| Step | What it does |
|---|---|
| `review_timeouts` | Expires pending reviews past their SLA to the fallback tier |
| `stuck_resumes` | Retries resumes that failed or were cut off |
| `audit_trust` | Final trust scores for API decisions whose label horizon is in the gold labels |
| `knowledge` | Outcomes and final trust scores in the knowledge store |
| `guardrail_state` | Prunes expired drain leases |
| `drift` | A PSI drift report when the knowledge store has a new latest day |

Each step is safe to run again: a second pass straight after the first changes
nothing. A step that fails is reported and the others still run.

**Test-period guard.** No step reads a label or score dated on or after the first
test day (`configs/model.yaml` splits) unless `allow_test_outcomes` is set; dates
are capped at the day before it, and decisions dated in the test period are
left unresolved.

**What resolves where.** The API's decisions come from the two-drive demo fleet
(`src/agent/demo.py`): made-up drive ids, no drive dates. They never match a gold
label, so `audit_trust` resolves nothing for them; it is built and tested for
decisions that carry a real drive and `as_of`. Real final trust scores come from
the knowledge store, which agent runs on real data write to (`make agent-fleet
--knowledge sqlite`), resolved by the `knowledge` step.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from src.agent.orchestrator import AgentOrchestrator
from src.api.store import InMemoryAuditStore
from src.config import SweepSettings
from src.guardrails.operational_state import OperationalState
from src.logging_config import get_logger
from src.reliability.batch import resolve_final_trust_scores

logger = get_logger(__name__)


@dataclass
class StepResult:
    name: str
    status: str  # ok | skipped | failed
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class SweepReport:
    started_at: str
    finished_at: str = ""
    test_start: str | None = None
    steps: list[StepResult] = field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [s.name for s in self.steps if s.status == "failed"]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "failed": self.failed}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write to a temporary file beside `path`, then rename: a reader never sees
    half a report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


def _cap(day: dt.date, test_start: dt.date | None, allow: bool) -> dt.date:
    """The latest day a step may read: the day before the test period."""
    if test_start is None or allow or day < test_start:
        return day
    return test_start - dt.timedelta(days=1)


# --- steps ---------------------------------------------------------------------------


def sweep_review_timeouts(orchestrator: AgentOrchestrator, now: dt.datetime) -> dict[str, Any]:
    outcomes = orchestrator.expire_overdue(now=now)
    return {
        "expired": len(outcomes),
        "resume_failed": sum(1 for o in outcomes if o.get("status") == "resume_failed"),
        "action_ids": [o.get("action_id") for o in outcomes if o.get("action_id")],
    }


def sweep_stuck_resumes(
    orchestrator: AgentOrchestrator, now: dt.datetime, *, stuck_after_minutes: float
) -> dict[str, Any]:
    """Retry every failed resume, and every claimed resume still unfinished
    `stuck_after_minutes` after the decision (the process died mid-resume). A
    resume still running in the API is younger than that and left alone."""
    store = orchestrator.store
    candidates = store.list_actions(resume_state="failed")
    cutoff = now - dt.timedelta(minutes=stuck_after_minutes)
    for action in store.list_actions(resume_state="pending_resume"):
        decided = dt.datetime.fromisoformat(action.decided_at) if action.decided_at else None
        if decided is not None and decided.tzinfo is None:
            decided = decided.replace(tzinfo=dt.UTC)
        if decided is None or decided <= cutoff:
            candidates.append(action)
    retried, still_failing = [], []
    for action in candidates:
        try:
            orchestrator.retry_resume(action.action_id)
            retried.append(action.action_id)
        except Exception as exc:  # noqa: BLE001 - recorded on the action and reported
            still_failing.append({"action_id": action.action_id, "error": str(exc)})
    return {"retried": retried, "still_failing": still_failing}


def _labels_sha(path: Path) -> str:
    """A cheap fingerprint of the labels file: size, mtime and the first MiB."""
    stat = path.stat()
    digest = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    with path.open("rb") as handle:
        digest.update(handle.read(1 << 20))
    return digest.hexdigest()[:16]


def sweep_audit_trust(
    store: InMemoryAuditStore,
    *,
    labels_path: Path,
    test_start: dt.date | None,
    allow_test_outcomes: bool,
    now: dt.datetime,
) -> dict[str, Any]:
    """Resolve final trust scores for decisions in the audit store whose label is
    final in the gold labels. Reads only the label rows for those (drive, date,
    horizon) keys."""
    resolved_ids = set(store.trust_resolutions())
    pending, in_test = [], 0
    for decision in store.list_decisions():
        if decision.get("decision_id") in resolved_ids or decision.get("decision_id") is None:
            continue
        if not decision.get("drive_id") or decision.get("date") is None:
            continue
        day = dt.date.fromisoformat(str(decision["date"])[:10])
        if test_start is not None and day >= test_start and not allow_test_outcomes:
            in_test += 1
            continue
        pending.append({**decision, "date": day, "horizon_days": int(decision["horizon_days"])})
    if not pending:
        return {"unresolved": 0, "resolved": 0, "skipped_test_period": in_test}
    if not labels_path.exists():
        return {
            "unresolved": len(pending),
            "resolved": 0,
            "skipped_test_period": in_test,
            "note": f"{labels_path} not found",
        }

    keys = pl.DataFrame(
        {
            "drive_id": [d["drive_id"] for d in pending],
            "date": [d["date"] for d in pending],
            "horizon_days": [d["horizon_days"] for d in pending],
        },
        schema={"drive_id": pl.String, "date": pl.Date, "horizon_days": pl.Int64},
    ).unique()
    labels = (
        pl.scan_parquet(labels_path)
        .filter(
            pl.col("drive_id").is_in(keys["drive_id"].unique().implode())
            & pl.col("date").is_in(keys["date"].unique().implode())
            & pl.col("horizon_days").is_in(keys["horizon_days"].unique().implode())
        )
        .select("drive_id", "date", "horizon_days", "label", "days_to_event")
        .collect()
        .join(keys, on=["drive_id", "date", "horizon_days"], how="semi")
    )
    lookup = {(r["drive_id"], r["date"], r["horizon_days"]): r for r in labels.to_dicts()}
    rows = resolve_final_trust_scores(pending, lookup)
    added = store.add_trust_resolutions(rows, labels_sha=_labels_sha(labels_path), now=now)
    return {
        "unresolved": len(pending) - added,
        "resolved": added,
        "skipped_test_period": in_test,
    }


def sweep_knowledge(
    knowledge_path: Path, *, test_start: dt.date | None, allow_test_outcomes: bool, now: dt.datetime
) -> dict[str, Any]:
    from src.agent.knowledge.store import KnowledgeBase

    as_of = _cap(now.date(), test_start, allow_test_outcomes)
    kb = KnowledgeBase(knowledge_path)
    outcomes = kb.resolve_outcomes(as_of)
    trust = kb.resolve_trust_scores()
    return {"as_of": as_of.isoformat(), "outcomes": outcomes, "final_trust_scores": trust}


def sweep_guardrail_state(state: OperationalState, now: dt.datetime) -> dict[str, Any]:
    return {"expired_drain_leases": state.prune(now=now)}


def sweep_drift(
    knowledge_path: Path,
    *,
    settings: SweepSettings,
    out_dir: Path,
    test_start: dt.date | None,
) -> dict[str, Any]:
    """PSI of the knowledge store's daily tier shares and candidate scores: a
    fixed reference window against the trailing `drift_current_days` up to the
    store's latest scored day. Writes `drift_<end>.json` only for a new end day."""
    from src.agent.knowledge.store import KnowledgeBase

    if not (settings.drift_reference_start and settings.drift_reference_end):
        return {"note": "no reference window configured (sweep.drift.reference_start/end)"}
    reference = (
        dt.date.fromisoformat(settings.drift_reference_start),
        dt.date.fromisoformat(settings.drift_reference_end),
    )
    kb = KnowledgeBase(knowledge_path)
    latest = kb.latest_scored_date()
    if latest is None:
        return {"note": "the knowledge store has no scored days"}
    end = _cap(latest, test_start, settings.allow_test_outcomes)
    start = max(
        end - dt.timedelta(days=settings.drift_current_days - 1),
        reference[1] + dt.timedelta(days=1),
    )
    if start > end:
        return {"note": f"no days after the reference window (latest {end})"}
    path = out_dir / f"drift_{end.isoformat()}.json"
    if path.exists():
        return {
            "written": None,
            "current": [start.isoformat(), end.isoformat()],
            "note": "end day already reported",
        }
    report = kb.drift_report(
        reference=reference,
        current=(start, end),
        psi_moderate=settings.psi_moderate,
        psi_significant=settings.psi_significant,
        min_values=settings.drift_min_values,
    )
    write_json_atomic(path, report)
    return {
        "written": str(path),
        "current": [start.isoformat(), end.isoformat()],
        "retrain_recommended": report["retrain_recommended"],
    }


# --- the pass ----------------------------------------------------------------------------


def run_sweep(
    settings: SweepSettings,
    *,
    now: dt.datetime | None = None,
    orchestrator: AgentOrchestrator | None = None,
    store: InMemoryAuditStore | None = None,
    operational_state: OperationalState | None = None,
    test_start: dt.date | None = None,
) -> SweepReport:
    """One pass of every step. `orchestrator` is needed for the review and
    resume steps (skipped without one); `store` defaults to the orchestrator's."""
    now = now or dt.datetime.now(dt.UTC)
    store = store if store is not None else (orchestrator.store if orchestrator else None)
    report = SweepReport(
        started_at=now.isoformat(), test_start=test_start.isoformat() if test_start else None
    )
    knowledge = Path(settings.knowledge_path) if settings.knowledge_path else None

    def step(name: str, run: Callable[[], dict[str, Any]] | None, why_not: str = "") -> None:
        if run is None:
            report.steps.append(StepResult(name, "skipped", {"reason": why_not}))
            return
        try:
            report.steps.append(StepResult(name, "ok", run()))
        except Exception as exc:  # noqa: BLE001 - one step's failure must not stop the rest
            logger.error("sweep_step_failed", step=name, error=str(exc))
            report.steps.append(
                StepResult(name, "failed", {"error": str(exc), "trace": traceback.format_exc()})
            )

    step(
        "review_timeouts",
        (lambda: sweep_review_timeouts(orchestrator, now)) if orchestrator else None,
        "no orchestrator",
    )
    step(
        "stuck_resumes",
        (
            lambda: sweep_stuck_resumes(
                orchestrator, now, stuck_after_minutes=settings.stuck_resume_minutes
            )
        )
        if orchestrator
        else None,
        "no orchestrator",
    )
    step(
        "audit_trust",
        (
            lambda: sweep_audit_trust(
                store,
                labels_path=Path(settings.labels_path),
                test_start=test_start,
                allow_test_outcomes=settings.allow_test_outcomes,
                now=now,
            )
        )
        if store is not None and settings.resolve_audit_trust
        else None,
        "disabled" if not settings.resolve_audit_trust else "no audit store",
    )
    knowledge_ok = knowledge is not None and knowledge.exists()
    knowledge_reason = (
        "no knowledge store configured" if knowledge is None else f"{knowledge} not found"
    )
    step(
        "knowledge",
        (
            lambda: sweep_knowledge(
                knowledge,
                test_start=test_start,
                allow_test_outcomes=settings.allow_test_outcomes,
                now=now,
            )
        )
        if knowledge_ok and knowledge is not None
        else None,
        knowledge_reason,
    )
    step(
        "guardrail_state",
        (lambda: sweep_guardrail_state(operational_state, now)) if operational_state else None,
        "no guardrail state",
    )
    step(
        "drift",
        (
            lambda: sweep_drift(
                knowledge,
                settings=settings,
                out_dir=Path(settings.report_dir) / "drift",
                test_start=test_start,
            )
        )
        if settings.drift_enabled and knowledge_ok and knowledge is not None
        else None,
        "disabled" if not settings.drift_enabled else knowledge_reason,
    )
    report.finished_at = dt.datetime.now(dt.UTC).isoformat()
    return report
