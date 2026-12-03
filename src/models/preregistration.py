"""Pre-registration of the fresh test
(docs/adr/0008-fresh-test-preregistration-and-look-counting.md).

Before any row of the fresh period exists, `scripts/preregister_fresh_test.py`
writes a manifest that fixes what will be scored and how it will be judged:

- the period, its date cap rule and the horizon;
- the pinned model, as the sha256 of every one of its files (verified against the
  folder's own checksum file first), with its tier thresholds and stack weights;
- the guardrail config and the agent's action thresholds, by hash;
- the primary metrics, the success criteria and the bootstrap plan;
- the test-look summary at registration.

`pipelines/evaluate_frozen.py --split fresh` then refuses unless the manifest is
committed to git, unchanged since, and every hash still matches: what is scored is
what was registered.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.models.access_log import summarize_test_accesses
from src.models.pinned import PinnedModel, describe_pinned, sha256_file, verify_pinned

MANIFEST_VERSION = 1
GUARDRAILS_CONFIG = Path("configs/guardrails.yaml")
AGENT_CONFIG = Path("configs/agent.yaml")
COMPARATIVE_RULES_DOC = Path("docs/q3_horizon_and_cascade_run.md")

PRIMARY_METRICS = (
    "drive-level precision and recall at the pinned model's primary threshold, with "
    "drive-resampled 95% intervals",
    "drive-level precision and recall at each action tier (warn, cordon, migrate, drain)",
    "drive AUROC and recall at a 0.1% false-alarm rate",
)


class PreregistrationError(RuntimeError):
    """The manifest is missing, uncommitted, changed, or no longer matches."""


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_thresholds(pinned: PinnedModel) -> dict[str, Any]:
    """The pinned model's frozen operating points (its own files, which the
    fingerprint hashes too; repeated here so the manifest reads on its own)."""
    if pinned.kind == "mlflow_run":
        spec = json.loads((pinned.path / "frozen_spec.json").read_text())
        return {
            "primary": spec.get("drive_threshold"),
            "action_tiers": spec.get("action_tier_thresholds"),
        }
    (thresholds_file,) = sorted(pinned.path.glob("agent_thresholds_stack_*.json"))
    tiers = json.loads(thresholds_file.read_text())
    stack = json.loads((pinned.path / "stack.json").read_text())
    return {
        "primary": tiers.get("threshold"),
        "action_tiers": tiers.get("action_tiers"),
        "thresholds_file": thresholds_file.name,
        "stack_weights": stack.get("weights"),
        "candidate_threshold": stack.get("candidate_threshold"),
    }


def model_fingerprint(pinned: PinnedModel) -> dict[str, Any]:
    return {
        "path": pinned.path.as_posix(),
        "kind": pinned.kind,
        "run_id": pinned.run_id,
        "checksums_file": pinned.checksums_file.name,
        "files": verify_pinned(pinned),
    }


def config_fingerprints() -> dict[str, str]:
    agent = yaml.safe_load(AGENT_CONFIG.read_text())
    return {
        GUARDRAILS_CONFIG.as_posix(): sha256_file(GUARDRAILS_CONFIG),
        f"{AGENT_CONFIG.as_posix()}#action_thresholds": _canonical_sha(
            agent.get("action_thresholds")
        ),
    }


def rows_in_window(labels_path: Path, start: dt.date) -> int:
    """Label rows dated on or after `start`; 0 when the table does not exist."""
    if not labels_path.exists():
        return 0
    return int(
        pl.scan_parquet(labels_path)
        .filter(pl.col("date") >= start)
        .select(pl.len())
        .collect()
        .item()
    )


def build_manifest(
    model_config: dict[str, Any],
    *,
    labels_path: Path,
    git_sha: str | None,
    now: dt.datetime | None = None,
    access_log: Path | None = None,
) -> dict[str, Any]:
    """The manifest for `model_config`'s `fresh_test`. Refuses if the pin is unset
    or fails verification, or if any label row already falls in the window."""
    block = model_config.get("fresh_test")
    if not block:
        raise PreregistrationError("configs/model.yaml has no fresh_test block")
    pinned_path = (model_config.get("serving") or {}).get("pinned")
    if not pinned_path:
        raise PreregistrationError(
            "configs/model.yaml serving.pinned is unset: choose the model to test first "
            "(a frozen_runs/ folder; ADR 0008)"
        )
    start = dt.date.fromisoformat(str(block["start"]))
    existing = rows_in_window(labels_path, start)
    if existing:
        raise PreregistrationError(
            f"{labels_path} already has {existing} rows dated on or after {start}: the "
            "period's data exists, so registering now would not be pre-registration"
        )
    pinned = describe_pinned(pinned_path)
    threshold = model_config.get("threshold", {})
    recall_range = threshold.get("target_recall_range") or [None, None]
    summary = summarize_test_accesses(access_log) if access_log else summarize_test_accesses()
    return {
        "manifest_version": MANIFEST_VERSION,
        "period_id": block["period_id"],
        "split_name": block.get("split_name", "fresh"),
        "window": {"start": str(block["start"]), "end": str(block["end"])},
        "cap_rule": "rows dated up to min(window end, last day of data - horizon_days)",
        "horizon_days": int(block["horizon_days"]),
        "max_looks": int(block.get("max_looks", 1)),
        "registered_at": (now or dt.datetime.now(dt.UTC)).isoformat(),
        "git_sha": git_sha,
        "model": {**model_fingerprint(pinned), "thresholds": model_thresholds(pinned)},
        "configs": config_fingerprints(),
        "primary_metrics": list(PRIMARY_METRICS),
        "success_criteria": {
            "goal": {
                "target_precision": threshold.get("target_precision"),
                "min_recall": recall_range[0],
                "rule": "met when drive-level precision at the primary threshold is at least "
                "target_precision with recall at least min_recall; the 95% interval is "
                "reported beside it, and a lower bound below the target is stated as such",
            },
            "comparative_rules": {
                "source": f"{COMPARATIVE_RULES_DOC.as_posix()} section 6",
                "sha256": sha256_file(COMPARATIVE_RULES_DOC)
                if COMPARATIVE_RULES_DOC.exists()
                else None,
                "applies": "only to claims comparing model choices (net, Stage 2, horizon)",
            },
        },
        "bootstrap": dict(block.get("bootstrap") or {}),
        "looks_at_registration": summary,
    }


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, timeout=30)


def check_committed(manifest_path: Path) -> list[str]:
    """Problems with the manifest's git state: it must be tracked and unchanged."""
    if not manifest_path.exists():
        return [f"{manifest_path} does not exist: run scripts/preregister_fresh_test.py --write"]
    if _git("ls-files", "--error-unmatch", str(manifest_path)).returncode != 0:
        return [f"{manifest_path} is not committed to git"]
    if _git("diff", "--quiet", "HEAD", "--", str(manifest_path)).returncode != 0:
        return [f"{manifest_path} has changes since its last commit"]
    return []


def check_manifest_matches(manifest: dict[str, Any]) -> list[str]:
    """Problems between the manifest and the files it fixes, as they are now."""
    problems: list[str] = []
    registered = manifest["model"]
    try:
        current = model_fingerprint(describe_pinned(registered["path"]))
    except Exception as exc:  # a missing folder or a failed checksum
        return [f"pinned model: {exc}"]
    for name in sorted(set(registered["files"]) | set(current["files"])):
        if registered["files"].get(name) != current["files"].get(name):
            problems.append(f"pinned model file changed: {name}")
    for name, digest in config_fingerprints().items():
        if manifest["configs"].get(name) != digest:
            problems.append(f"config changed since registration: {name}")
    return problems


def manifest_sha(manifest_path: Path) -> str:
    return sha256_file(manifest_path)


def load_verified_manifest(manifest_path: Path) -> dict[str, Any]:
    """The manifest, after every check; raises `PreregistrationError` listing each
    problem otherwise."""
    problems = check_committed(manifest_path)
    if problems:
        raise PreregistrationError("; ".join(problems))
    manifest = json.loads(manifest_path.read_text())
    problems = check_manifest_matches(manifest)
    if problems:
        raise PreregistrationError(
            f"{manifest_path} no longer matches what would be scored: " + "; ".join(problems)
        )
    return manifest
