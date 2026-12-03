"""Streamlit dashboard: fleet health, trust trend, approval queue, and audit
trail (README.md section 19, docs/design_goal.md section 15). Reads from
the FastAPI service, so `make api` must be running (or set API_BASE_URL).

Not covered by automated tests: Streamlit apps are rendered in a browser
session and aren't meaningfully exercisable via pytest. Run `make dashboard`
and click through the tabs manually against a live API instance to verify
behavior.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

from src.resource_limits import apply_memory_limit_from_config

apply_memory_limit_from_config()

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Disk Failure Self-Healing Agent", layout="wide")
st.title("Disk Failure Self-Healing Agent — Fleet & Trust Dashboard")


def _get(path: str, *, empty_on_404: bool = False) -> dict:
    """`empty_on_404`: some endpoints (fleet state) legitimately 404 until
    the agent has run a cycle - that's an empty state, not an error."""
    try:
        response = requests.get(f"{API_BASE_URL}{path}", timeout=5)
        if empty_on_404 and response.status_code == 404:
            return {}
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        st.error(f"Could not reach API at {API_BASE_URL}{path}: {exc}")
        return {}


def _post(path: str, body: dict) -> dict:
    """Shows the API's own message on failure: 409 (already decided or
    expired), 502 (decision kept, resume failed: use Retry below)."""
    try:
        response = requests.post(f"{API_BASE_URL}{path}", json=body, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = None
        if exc.response is not None:
            try:
                detail = exc.response.json().get("detail")
            except ValueError:
                detail = None
        st.error(f"Request failed: {detail or exc}")
        return {}


tab_fleet, tab_trust, tab_approvals, tab_audit = st.tabs(
    ["Fleet Health", "Trust & Reliability", "Approval Queue", "Audit Trail"]
)

with tab_fleet:
    fleet_state = _get("/api/v1/fleet/state", empty_on_404=True)
    drives = fleet_state.get("drives", [])
    if drives:
        by_state: dict[str, int] = {}
        for d in drives:
            label = str(d.get("state", "unknown"))
            by_state[label] = by_state.get(label, 0) + 1
        st.metric("Total drives", len(drives))
        st.bar_chart(by_state)
        st.dataframe(drives)
    else:
        st.info(
            "No fleet state reported yet - the API only has one after the agent "
            "has run a decision cycle."
        )
    if st.button("Run agent cycle"):
        if _post("/api/v1/agent/run-cycle", {}):
            st.rerun()

with tab_trust:
    trend = _get("/api/v1/reliability/trust-trend").get("trust_trend", [])
    if trend:
        st.line_chart(
            {
                "provisional": [t["trust_score_provisional"] for t in trend],
                # Unresolved is missing, not 0: a final score exists only once
                # the label horizon has passed (the sweep job resolves it).
                "final": [t.get("trust_score_final") for t in trend],
            }
        )
        st.dataframe(trend)
    else:
        st.info("No trust scores recorded yet.")

    violations = _get("/api/v1/guardrails/violations").get("violations", [])
    st.subheader("Guardrail violations")
    st.dataframe(violations) if violations else st.info("No guardrail violations recorded.")

with tab_approvals:
    pending = _get("/api/v1/actions/pending").get("actions", [])
    if not pending:
        st.info("No actions pending human review.")
    for action in pending:
        with st.expander(f"{action['drive_id']} — {action['proposed_action']}"):
            st.json(action)
            operator_id = st.text_input("Operator ID", key=f"op_{action['action_id']}")
            reason_code = st.text_input("Reason code", key=f"reason_{action['action_id']}")
            comment = st.text_area("Comment (optional)", key=f"comment_{action['action_id']}")
            col_approve, col_reject = st.columns(2)
            if col_approve.button("Approve", key=f"approve_{action['action_id']}"):
                if _post(
                    f"/api/v1/actions/{action['action_id']}/approve",
                    {"operator_id": operator_id, "reason_code": reason_code, "comment": comment},
                ):
                    st.rerun()
            if col_reject.button("Reject", key=f"reject_{action['action_id']}"):
                if _post(
                    f"/api/v1/actions/{action['action_id']}/reject",
                    {"operator_id": operator_id, "reason_code": reason_code, "comment": comment},
                ):
                    st.rerun()

    st.subheader("Retry a failed resume")
    retry_id = st.text_input("Action ID whose approval or rejection returned 502")
    if st.button("Retry") and retry_id:
        if _post(f"/api/v1/actions/{retry_id}/retry-resume", {}):
            st.success(f"Resumed {retry_id}.")

with tab_audit:
    decisions = _get("/api/v1/audit/decisions").get("decisions", [])
    if decisions:
        st.dataframe(decisions)
    else:
        st.info("No decisions recorded yet.")
