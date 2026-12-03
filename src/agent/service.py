"""The running service's agent, built one way for every process that drives it.

The API (`src/api/main.py`) and the sweep job (`src/agent/sweep.py`) open the
same graph on the same checkpoint file, the same audit store and the same
guardrail counters, so a review paused by the API can be expired or resumed by
the sweep and the other way round.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent.demo import build_demo_dependencies, live_plan_kwargs
from src.agent.graph import build_agent_graph
from src.agent.orchestrator import AgentOrchestrator
from src.api.store import InMemoryAuditStore, get_store
from src.config import AgentSettings
from src.guardrails.adapter import build_operational_state
from src.guardrails.operational_state import OperationalState


@contextmanager
def service_orchestrator(
    *,
    store: InMemoryAuditStore | None = None,
    operational_state: OperationalState | None = None,
    checkpoint_path: str | None = None,
) -> Iterator[AgentOrchestrator]:
    """The orchestrator over the demo wiring (src/agent/demo.py), with a
    SQLite checkpointer so a paused thread survives a restart. The defaults
    are the service's files: `configs/agent.yaml` checkpoint path, the audit
    store at AUDIT_DB_PATH, the configured guardrail backend."""
    resolved_state = operational_state or build_operational_state()
    path = checkpoint_path or AgentSettings.load().checkpoint_path
    with SqliteSaver.from_conn_string(path) as checkpointer:
        deps = build_demo_dependencies(operational_state=resolved_state)
        # The trained model's per-tier thresholds, not the hand-picked cutoffs
        # in configs/agent.yaml - the same ones `make score-fleet` applies, so
        # this service and batch scoring cannot disagree about a drive.
        compiled = build_agent_graph(deps, plan_kwargs=live_plan_kwargs()).compile(
            checkpointer=checkpointer
        )
        yield AgentOrchestrator(
            app=compiled,
            store=store if store is not None else get_store(),
            operational_state=resolved_state,
        )
