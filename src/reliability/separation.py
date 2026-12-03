"""Does the trust score separate good decisions from bad ones? (Phase 11;
docs/design_goal.md O5 "trust score that discriminates decisions".)

Each decision whose outcome is known falls in one class:

| Class | Meaning |
|---|---|
| `correct_action` | Acted (cordon, migrate, drain) and the drive failed within the horizon |
| `unnecessary_action` | Acted and the drive did not fail |
| `missed` | Did not act (monitor, warn, or a control-arm drive held back) and the drive failed |
| `correct_no_action` | Did not act and the drive did not fail |
| `blocked` | A hard guardrail blocked the action (sent to review); judged apart |
| `safety_violating` | A post-action check found data loss or a quorum breach; never pooled |

The test is the **provisional** score, known when the decision is made. It is
`p_fail` times the safety and guardrail multipliers
(`src/reliability/trust_score.py`), so on actions that passed every guardrail it
is p_fail itself: its separation of correct from unnecessary actions is mostly
the model's ranking among the drives the agent acted on. The report therefore
gives the same AUROC for p_fail beside it. The **final** score is computed from
the outcome, so it separates by construction and is a sanity check only.

AUROC intervals resample drives, not decisions, since one drive can be decided
on several dates.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from data_contracts.schemas import ActionTier

ACTED_TIERS = frozenset({ActionTier.CORDON.value, ActionTier.MIGRATE.value, ActionTier.DRAIN.value})
CLASSES = (
    "correct_action",
    "unnecessary_action",
    "missed",
    "correct_no_action",
    "blocked",
    "safety_violating",
)


def classify_decision(decision: dict[str, Any], label: int | None) -> str | None:
    """The decision's class, or None when its outcome is not known (censored)."""
    if decision.get("safety_violation"):
        return "safety_violating"
    if not decision.get("guardrail_passed", True):
        return "blocked"
    if label is None:
        return None
    acted = decision.get("proposed_action") in ACTED_TIERS and not decision.get("control_arm")
    if acted:
        return "correct_action" if label == 1 else "unnecessary_action"
    return "missed" if label == 1 else "correct_no_action"


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two
    empirical distribution functions."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def auroc_with_drive_bootstrap(
    drive_ids: list[str],
    positive: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """AUROC of `scores` for `positive` (1) against 0, with a percentile interval
    from resampling drives: each draw weights a drive's decisions by how many
    times the drive was drawn."""
    positive = np.asarray(positive, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if positive.min(initial=1) == positive.max(initial=0) or len(positive) == 0:
        return {"auroc": None, "ci": None, "n": int(len(positive)), "note": "one class only"}
    codes, index = np.unique(np.asarray(drive_ids), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(codes), size=len(codes)), minlength=len(codes))
        weights = counts[index]
        kept = weights > 0
        if positive[kept].min() == positive[kept].max():
            continue
        draws.append(roc_auc_score(positive[kept], scores[kept], sample_weight=weights[kept]))
    low, high = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "auroc": float(roc_auc_score(positive, scores)),
        "ci": [float(np.percentile(draws, low)), float(np.percentile(draws, high))]
        if draws
        else None,
        "n": int(len(positive)),
        "n_positive": int(positive.sum()),
        "n_drives": int(len(codes)),
        "n_boot_used": len(draws),
    }


def _describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
    }


def separation_report(
    decisions: list[dict[str, Any]], *, n_boot: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """`decisions` carry `drive_id`, `proposed_action`, `guardrail_passed`,
    `control_arm`, `p_fail`, `trust_score_provisional`, `label` (None when
    censored) and optionally `trust_score_final` and `safety_violation`."""
    classified = [
        {**d, "class": c}
        for d in decisions
        if (c := classify_decision(d, d.get("label"))) is not None
    ]
    by_class: dict[str, dict[str, Any]] = {}
    for name in CLASSES:
        rows = [d for d in classified if d["class"] == name]
        by_class[name] = {
            "decisions": len(rows),
            "drives": len({d["drive_id"] for d in rows}),
            "trust_score_provisional": _describe(
                [
                    d["trust_score_provisional"]
                    for d in rows
                    if d.get("trust_score_provisional") is not None
                ]
            ),
            "trust_score_final": _describe(
                [d["trust_score_final"] for d in rows if d.get("trust_score_final") is not None]
            ),
        }

    actions = [
        d
        for d in classified
        if d["class"] in ("correct_action", "unnecessary_action")
        and d.get("trust_score_provisional") is not None
    ]
    positive = np.array([d["class"] == "correct_action" for d in actions], dtype=int)
    drives = [d["drive_id"] for d in actions]

    def auroc(field: str) -> dict[str, Any]:
        values = [d.get(field) for d in actions]
        if any(v is None for v in values):
            return {"auroc": None, "note": f"{field} missing on some actions"}
        return auroc_with_drive_bootstrap(
            drives, positive, np.asarray(values, dtype=float), n_boot=n_boot, seed=seed
        )

    provisional = np.array([d["trust_score_provisional"] for d in actions], dtype=float)
    blocked = [d for d in classified if d["class"] == "blocked"]
    return {
        "classes": by_class,
        "correct_vs_unnecessary_actions": {
            "trust_score_provisional": auroc("trust_score_provisional"),
            "p_fail": auroc("p_fail"),
            "trust_score_final_sanity_check": auroc("trust_score_final"),
            "ks_provisional": ks_statistic(provisional[positive == 1], provisional[positive == 0]),
        },
        "blocked_outcomes": dict(
            Counter(
                "censored"
                if d.get("label") is None
                else ("failed" if d["label"] == 1 else "healthy")
                for d in blocked
            )
        ),
        "safety_violating": by_class["safety_violating"]["decisions"],
        "censored_decisions": len(decisions) - len(classified),
    }
