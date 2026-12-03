# ADR 0007: No authentication on the approval API; locking and recovery instead

Status: accepted, 2026-12-03. Implemented.

## Context

The FastAPI service (`src/api/main.py`, `make api`) does three things:

- serves the approval queue;
- resumes paused agent threads when an operator approves or rejects;
- serves the audit trail.

Phase 10 left three gaps (`docs/project_plan.md` Section 0):

- **No authentication.** Any caller who can reach the port can approve a drain.
  `operator_id` is whatever the caller types.
- **No request locking.** Two approvals arriving together could both pass the
  status check and both resume the same LangGraph thread.
- **No review timeout.** A review past its SLA waited for ever, although the
  fallback logic existed (`src/agent/human_review_timeout.py`).

The system only runs in simulation. No action reaches hardware. The executor in
the API's default wiring (`src/agent/demo.py`) logs the action and returns
success.

## Decision

1. **No authentication.** It is a deliberate choice for this project, not an
   oversight:
   - the API runs on localhost;
   - it runs one worker (`pipelines/run_api.py`);
   - it drives a simulated fleet.

   `operator_id` and `reason_code` stay required on every decision. They are
   recorded permanently in the audit trail, but they are self-asserted: the
   trail shows who claimed to decide, not who did.
2. **Request locking.**
   - `claim_action` (`src/api/store.py`) moves an action out of `pending` in one
     atomic step: `BEGIN IMMEDIATE` in SQLite, a lock in memory. Of several
     concurrent decisions on one action, one succeeds; the rest get HTTP 409.
   - The orchestrator runs one graph invocation at a time per thread id.
   - Guardrail counters are reserved atomically (`reserve()`, the SQLite backend
     by default).
3. **Recovery.**
   - The claim records the resume payload and tracks the resume (`resume_state`).
   - If the resume raises, the decision stands and the API returns 502.
     `POST /api/v1/actions/{id}/retry-resume` finishes it and is safe to repeat.
   - A rejected action gives back its guardrail reservation. An approved action
     that guardrails had blocked is recorded and counts against the limits.
4. **Review timeout.** `AgentOrchestrator.expire_overdue` expires reviews past
   their SLA:
   - the SLA is 1 hour for migrate or drain and 24 hours otherwise
     (`configs/agent.yaml`);
   - the expiry is recorded as operator `system:timeout`;
   - the agent then runs the weaker of the proposed tier and the fallback
     (cordon). A blocked drain becomes a cordon; a warning is never escalated.

   The scheduled sweep job calls it.

## Consequences

- **The API must not be exposed beyond localhost.** README, `docs/user_guide.md`
  and `docs/developer_guide.md` §13 say so.
- **A real deployment needs:**
  - authentication at the API or a proxy in front of it: OIDC or mTLS;
  - `operator_id` taken from the authenticated identity, not the request body;
  - authorization by role, so only approvers can approve migrate and drain;
  - TLS;
  - rate limiting on the decision endpoints;
  - an audit of failed authentication attempts.
- **Locking across hosts would need more.** The API's claim is atomic across
  processes on one SQLite file. It is not atomic across hosts. Several API hosts
  would need the store in a shared database and the guardrail counters in Redis
  (`operational_state.backend: redis`).
- **The run-cycle lock is per process.** It covers the single worker. Several
  workers would need a lock in the shared store.

## Alternatives considered

- **A static API key.** Rejected. It adds a secret to manage and still leaves
  `operator_id` unverified, so the audit trail would be no more trustworthy. It
  looks like security without providing it.
- **Basic authentication with a user file.** Rejected for the same reason. It is
  also a credential store this project would have to secure.
