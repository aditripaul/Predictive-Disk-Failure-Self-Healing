"""A synthetic fleet shaped like `src/agent/fleet.py`'s FleetAgent, for timing the
agent-fleet entry point without the gold tables or a trained model."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np

from data_contracts.schemas import FeatureMaturity
from src.agent.deps import AgentDependencies, InMemoryActionLedger
from src.guardrails.adapter import build_guardrail_evaluator
from src.guardrails.operational_state import InMemoryOperationalState

THRESHOLDS = {"warn": 0.53, "cordon": 0.73, "migrate": 0.86, "drain": 0.93}


def synthetic_fleet(n_drives: int, *, max_candidates: int = 5000, seed: int = 0):
    """Score `n_drives` drives (mostly low, with 1% spread over 0.5-1.0, about the
    real fleet's share above the warn threshold), keep the top `max_candidates`
    above it, and bind them the way build_fleet_dependencies does: the provider
    hands the plan node the highest-risk drive still in the pool."""
    rng = np.random.default_rng(seed)
    scores = rng.beta(0.6, 12.0, size=n_drives)
    tail = rng.choice(n_drives, size=max(1, n_drives // 100), replace=False)
    scores[tail] = rng.uniform(0.5, 1.0, size=tail.size)
    order = np.argsort(-scores)
    above = int((scores >= THRESHOLDS["warn"]).sum())
    keep = order[: min(above, max_candidates)]
    drives = [
        {
            "drive_id": f"D{i:07d}",
            "p_fail": float(scores[i]),
            "feature_confidence": 0.95,
            "feature_maturity": FeatureMaturity.MATURE.value,
            "stale_telemetry": False,
        }
        for i in keep
    ]
    executed: list[dict] = []

    def execute(action):
        result = {**{k: action[k] for k in ("action_id", "drive_id", "proposed_action")}}
        executed.append(result)
        return {**result, "success": True, "simulated": True}

    deps = AgentDependencies(
        fleet_state_provider=lambda: {
            "fleet_snapshot_id": "synthetic",
            "drives": [max(drives, key=lambda d: d["p_fail"])] if drives else [],
        },
        predictor=lambda snap: {"drives": snap["drives"]},
        guardrail_evaluator=build_guardrail_evaluator(operational_state=InMemoryOperationalState()),
        executor=execute,
        validator=lambda r: {"data_integrity_ok": True, "service_continuity_ok": True},
        action_ledger=InMemoryActionLedger(),
    )
    return SimpleNamespace(
        dependencies=deps,
        plan_kwargs={"action_thresholds": THRESHOLDS},
        snapshot_id="synthetic",
        run_id=None,
        drive_count=n_drives,
        candidate_count=len(drives),
        above_threshold_count=above,
        window=(dt.date(2026, 6, 16), dt.date(2026, 6, 16)),
        candidates=drives,
        as_of_by_drive={},
        executed_actions=executed,
    )
