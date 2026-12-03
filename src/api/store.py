"""Audit and approval store behind the FastAPI service (docs/design_goal.md
sections 15 and 19).

`InMemoryAuditStore` is for tests and one process. `SQLiteAuditStore` (the
service default, `data/audit/audit.sqlite`) keeps pending actions, decisions and
guardrail violations in SQLite and reads them from there on every call, so the
API and the sweep job (`make sweep`) see the same rows.

A pending action is decided once. `claim_action` moves it out of `pending`
atomically (a lock in memory, `BEGIN IMMEDIATE` in SQLite), so of two operators
approving at once, or an operator and the review-timeout sweep, one wins and the
other gets `ActionConflict`. The claim also records what the paused agent thread
will be resumed with (`resume_payload`) and tracks the resume
(`resume_state`: none -> pending_resume -> resumed | failed), so a resume that
fails can be retried with the same payload.

Decisions are append-only. A final trust score, resolved once the label horizon
completes (the sweep job, src/agent/sweep.py), goes to a separate
`trust_resolutions` table, written once per decision; `list_decisions` and
`trust_trend` show it in place of the decision's empty `trust_score_final`.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ACTION_STATUSES = ("pending", "approved", "rejected", "expired")
RESUME_STATES = ("none", "pending_resume", "resumed", "failed")


class ActionConflict(ValueError):
    """The action is no longer pending (already decided or expired)."""


@dataclass
class PendingAction:
    action_id: str
    drive_id: str
    proposed_action: str
    p_fail: float
    guardrail_violations: list[dict]
    fleet_snapshot_id: str
    created_at: str
    thread_id: str = ""  # LangGraph thread to resume on approve/reject
    status: str = "pending"  # pending | approved | rejected | expired
    operator_id: str | None = None
    reason_code: str | None = None
    comment: str | None = None
    decided_at: str | None = None
    # Added with request locking; defaults let rows written before load.
    is_critical: bool = False  # migrate or drain: the 1-hour review SLA applies
    guardrail_passed: bool = False  # whether the action holds a guardrail reservation
    resume_state: str = "none"  # none | pending_resume | resumed | failed
    resume_error: str | None = None
    resume_payload: dict | None = None

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> PendingAction:
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in body.items() if k in known})


def _claim(
    action: PendingAction,
    *,
    status: str,
    operator_id: str,
    reason_code: str,
    comment: str | None,
    resume_payload: dict | None,
    now: dt.datetime | None,
) -> PendingAction:
    if status not in ACTION_STATUSES or status == "pending":
        raise ValueError(f"cannot claim an action as {status!r}")
    if action.status != "pending":
        raise ActionConflict(f"Action {action.action_id} already {action.status}")
    action.status = status
    action.operator_id = operator_id
    action.reason_code = reason_code
    action.comment = comment
    action.decided_at = (now or dt.datetime.now(dt.UTC)).isoformat()
    action.resume_payload = resume_payload
    action.resume_state = "pending_resume"
    action.resume_error = None
    return action


class InMemoryAuditStore:
    def __init__(self) -> None:
        self._fleet_state: dict[str, Any] | None = None
        self._latest_predictions: list[dict] = []
        self._pending_actions: dict[str, PendingAction] = {}
        self._decisions: list[dict] = []
        self._guardrail_violations: list[dict] = []
        self._trust_resolutions: dict[str, dict] = {}
        self._lock = threading.RLock()

    # --- fleet / predictions -------------------------------------------------

    def set_fleet_state(self, fleet_state: dict[str, Any]) -> None:
        self._fleet_state = fleet_state

    def get_fleet_state(self) -> dict[str, Any] | None:
        return self._fleet_state

    def set_latest_predictions(self, predictions: list[dict]) -> None:
        self._latest_predictions = predictions

    def get_latest_predictions(self) -> list[dict]:
        return self._latest_predictions

    # --- approval queue -------------------------------------------------------

    def add_pending_action(self, action: PendingAction) -> None:
        with self._lock:
            self._pending_actions[action.action_id] = action

    def list_actions(
        self, *, status: str | None = None, resume_state: str | None = None
    ) -> list[PendingAction]:
        with self._lock:
            return [
                a
                for a in self._pending_actions.values()
                if (status is None or a.status == status)
                and (resume_state is None or a.resume_state == resume_state)
            ]

    def list_pending_actions(self) -> list[PendingAction]:
        return self.list_actions(status="pending")

    def get_action(self, action_id: str) -> PendingAction | None:
        with self._lock:
            return self._pending_actions.get(action_id)

    def claim_action(
        self,
        action_id: str,
        *,
        status: str,
        operator_id: str,
        reason_code: str,
        comment: str | None = None,
        resume_payload: dict | None = None,
        now: dt.datetime | None = None,
    ) -> PendingAction:
        """Atomically move a pending action to `status`. Raises KeyError for an
        unknown id and ActionConflict when it is no longer pending."""
        with self._lock:
            action = self._pending_actions.get(action_id)
            if action is None:
                raise KeyError(f"Unknown action_id: {action_id}")
            return _claim(
                action,
                status=status,
                operator_id=operator_id,
                reason_code=reason_code,
                comment=comment,
                resume_payload=resume_payload,
                now=now,
            )

    def decide_action(
        self,
        action_id: str,
        *,
        approve: bool,
        operator_id: str,
        reason_code: str,
        comment: str | None = None,
    ) -> PendingAction:
        return self.claim_action(
            action_id,
            status="approved" if approve else "rejected",
            operator_id=operator_id,
            reason_code=reason_code,
            comment=comment,
        )

    def _set_resume(self, action_id: str, resume_state: str, error: str | None) -> PendingAction:
        with self._lock:
            action = self._pending_actions[action_id]
            action.resume_state = resume_state
            action.resume_error = error
            return action

    def mark_resumed(self, action_id: str) -> PendingAction:
        return self._set_resume(action_id, "resumed", None)

    def mark_resume_failed(self, action_id: str, error: str) -> PendingAction:
        return self._set_resume(action_id, "failed", error)

    # --- audit trail ------------------------------------------------------

    def add_decision(self, decision: dict) -> None:
        with self._lock:
            self._decisions.append(decision)
            for v in _violations_of(decision):
                self._guardrail_violations.append(v)

    def _raw_decisions(self) -> list[dict]:
        with self._lock:
            return list(self._decisions)

    def list_decisions(self) -> list[dict]:
        """Every decision, with its final trust score once it is resolved."""
        resolutions = self.trust_resolutions()
        return [_with_resolution(d, resolutions) for d in self._raw_decisions()]

    def list_guardrail_violations(self) -> list[dict]:
        with self._lock:
            return list(self._guardrail_violations)

    # --- final trust scores --------------------------------------------------

    def add_trust_resolutions(
        self, rows: list[dict], *, labels_sha: str | None = None, now: dt.datetime | None = None
    ) -> int:
        """Record final trust scores (rows from
        `src/reliability/batch.py::resolve_final_trust_scores`). A decision
        already resolved is left as it is. Returns how many were new."""
        resolved_at = (now or dt.datetime.now(dt.UTC)).isoformat()
        added = 0
        with self._lock:
            for row in rows:
                if row["decision_id"] in self._trust_resolutions:
                    continue
                self._trust_resolutions[row["decision_id"]] = {
                    **row,
                    "labels_sha": labels_sha,
                    "resolved_at": resolved_at,
                }
                added += 1
        return added

    def trust_resolutions(self) -> dict[str, dict]:
        with self._lock:
            return dict(self._trust_resolutions)

    def trust_trend(self) -> list[dict]:
        return [
            {
                "action_id": d.get("action_id"),
                "timestamp": d.get("timestamp"),
                "trust_score_provisional": d.get("trust_score_provisional"),
                "trust_score_final": d.get("trust_score_final"),
            }
            for d in self.list_decisions()
            if "trust_score_provisional" in d
        ]


def _with_resolution(decision: dict, resolutions: dict[str, dict]) -> dict:
    resolution = resolutions.get(str(decision.get("decision_id")))
    if resolution is None:
        return decision
    return {
        **decision,
        "trust_score_final": resolution["trust_score_final"],
        "trust_resolved_at": resolution["resolved_at"],
    }


def _violations_of(decision: dict) -> list[dict]:
    violations = list((decision.get("guardrail_result") or {}).get("violations", []))
    violations += (decision.get("post_action_guardrail_result") or {}).get("violations", [])
    return [{**v, "action_id": decision.get("action_id")} for v in violations]


_default_store: InMemoryAuditStore | None = None


def get_store() -> InMemoryAuditStore:
    """FastAPI dependency: returns the process-wide store singleton, backed
    by SQLite at AUDIT_DB_PATH (default data/audit/audit.sqlite)."""
    global _default_store
    if _default_store is None:
        _default_store = SQLiteAuditStore(default_audit_db_path())
    return _default_store


class SQLiteAuditStore(InMemoryAuditStore):
    """Pending actions, decisions and guardrail violations in SQLite, read from
    the database on every call so several processes on one file agree. Fleet
    state and latest predictions stay in memory, since each agent cycle rebuilds
    them. Decisions are append-only."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: transactions are explicit, so claim_action can
        # open BEGIN IMMEDIATE. One connection per store, guarded by the lock.
        self._conn = sqlite3.connect(
            self._path, check_same_thread=False, isolation_level=None, timeout=5.0
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pending_actions (
                action_id TEXT PRIMARY KEY,
                body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS decisions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                action_id TEXT,
                body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS guardrail_violations (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                action_id TEXT,
                body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trust_resolutions (
                decision_id TEXT PRIMARY KEY,
                body TEXT NOT NULL,
                labels_sha TEXT,
                resolved_at TEXT NOT NULL
            );
            """
        )

    @contextmanager
    def _transaction(self, mode: str = "") -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute(f"BEGIN {mode}")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    @staticmethod
    def _write_action(conn: sqlite3.Connection, action: PendingAction) -> None:
        conn.execute(
            "INSERT INTO pending_actions (action_id, body) VALUES (?, ?) "
            "ON CONFLICT(action_id) DO UPDATE SET body = excluded.body",
            (action.action_id, json.dumps(asdict(action), sort_keys=True)),
        )

    @staticmethod
    def _read_action(conn: sqlite3.Connection, action_id: str) -> PendingAction | None:
        row = conn.execute(
            "SELECT body FROM pending_actions WHERE action_id = ?", (action_id,)
        ).fetchone()
        return PendingAction.from_dict(json.loads(row[0])) if row else None

    def add_pending_action(self, action: PendingAction) -> None:
        with self._transaction() as conn:
            self._write_action(conn, action)

    def list_actions(
        self, *, status: str | None = None, resume_state: str | None = None
    ) -> list[PendingAction]:
        with self._lock:
            rows = self._conn.execute("SELECT body FROM pending_actions ORDER BY rowid").fetchall()
        actions = [PendingAction.from_dict(json.loads(body)) for (body,) in rows]
        return [
            a
            for a in actions
            if (status is None or a.status == status)
            and (resume_state is None or a.resume_state == resume_state)
        ]

    def get_action(self, action_id: str) -> PendingAction | None:
        with self._lock:
            return self._read_action(self._conn, action_id)

    def claim_action(
        self,
        action_id: str,
        *,
        status: str,
        operator_id: str,
        reason_code: str,
        comment: str | None = None,
        resume_payload: dict | None = None,
        now: dt.datetime | None = None,
    ) -> PendingAction:
        with self._transaction("IMMEDIATE") as conn:
            action = self._read_action(conn, action_id)
            if action is None:
                raise KeyError(f"Unknown action_id: {action_id}")
            _claim(
                action,
                status=status,
                operator_id=operator_id,
                reason_code=reason_code,
                comment=comment,
                resume_payload=resume_payload,
                now=now,
            )
            self._write_action(conn, action)
        return action

    def _set_resume(self, action_id: str, resume_state: str, error: str | None) -> PendingAction:
        with self._transaction("IMMEDIATE") as conn:
            action = self._read_action(conn, action_id)
            if action is None:
                raise KeyError(f"Unknown action_id: {action_id}")
            action.resume_state = resume_state
            action.resume_error = error
            self._write_action(conn, action)
        return action

    def add_decision(self, decision: dict) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO decisions (action_id, body) VALUES (?, ?)",
                (decision.get("action_id"), json.dumps(decision, sort_keys=True, default=str)),
            )
            for violation in _violations_of(decision):
                conn.execute(
                    "INSERT INTO guardrail_violations (action_id, body) VALUES (?, ?)",
                    (
                        violation.get("action_id"),
                        json.dumps(violation, sort_keys=True, default=str),
                    ),
                )

    def _raw_decisions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT body FROM decisions ORDER BY seq").fetchall()
        return [json.loads(body) for (body,) in rows]

    def add_trust_resolutions(
        self, rows: list[dict], *, labels_sha: str | None = None, now: dt.datetime | None = None
    ) -> int:
        resolved_at = (now or dt.datetime.now(dt.UTC)).isoformat()
        added = 0
        with self._transaction("IMMEDIATE") as conn:
            for row in rows:
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO trust_resolutions "
                    "(decision_id, body, labels_sha, resolved_at) VALUES (?, ?, ?, ?)",
                    (
                        row["decision_id"],
                        json.dumps(row, sort_keys=True, default=str),
                        labels_sha,
                        resolved_at,
                    ),
                )
                added += cursor.rowcount
        return added

    def trust_resolutions(self) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT decision_id, body, labels_sha, resolved_at FROM trust_resolutions"
            ).fetchall()
        return {
            decision_id: {**json.loads(body), "labels_sha": sha, "resolved_at": resolved_at}
            for decision_id, body, sha, resolved_at in rows
        }

    def list_guardrail_violations(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT body FROM guardrail_violations ORDER BY seq"
            ).fetchall()
        return [json.loads(body) for (body,) in rows]

    def close(self) -> None:
        self._conn.close()


def default_audit_db_path() -> Path:
    return Path(os.environ.get("AUDIT_DB_PATH", "data/audit/audit.sqlite"))
