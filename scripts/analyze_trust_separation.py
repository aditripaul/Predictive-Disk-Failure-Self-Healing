"""Trust-score separation on agent decisions (Phase 11; src/reliability/separation.py).

    uv run python scripts/analyze_trust_separation.py \\
        --runs data/audit/trust_separation_validation_h30/runs \\
        --out data/audit/trust_separation_validation_h30

Reads the `make agent-fleet` reports in `--runs` (one per snapshot date), joins
each decision to its 30-day gold label, computes the final trust score from it
(src/reliability/batch.py), and writes `report.json` and `report.md`: decisions
per class, the provisional score's AUROC for correct against unnecessary actions
(with p_fail's beside it, since the provisional score is p_fail times
multipliers), and the final score as a sanity check.

Validation dates only: it exits before reading a label if any decision's date
plus the horizon reaches the first test day (configs/model.yaml splits).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labels.splits import first_test_date  # noqa: E402
from src.reliability.batch import resolve_final_trust_scores  # noqa: E402
from src.reliability.separation import separation_report  # noqa: E402

MODEL_CONFIG_PATH = Path("configs/model.yaml")
DEFAULT_LABELS = Path("data/gold/labels/part.parquet")


def load_decisions(runs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every decision of every run, with its date; and a summary per run."""
    decisions, runs = [], []
    for path in sorted(runs_dir.glob("*.json")):
        report = json.loads(path.read_text())
        window_end = report["window"][1]
        for d in report["decisions"]:
            decisions.append({**d, "date": d.get("as_of") or window_end, "run": path.stem})
        runs.append(
            {
                "run": path.stem,
                "window": report["window"],
                "drive_count": report["drive_count"],
                "candidate_count": report["candidate_count"],
                "cycles_run": report["cycles_run"],
                "actions_by_tier": report["actions_by_tier"],
                "sent_to_human_review": report["sent_to_human_review"],
            }
        )
    return decisions, runs


def refuse_test_period(decisions: list[dict], *, horizon_days: int, test_start: dt.date) -> None:
    last = max(dt.date.fromisoformat(str(d["date"])[:10]) for d in decisions)
    horizon_end = last + dt.timedelta(days=horizon_days)
    if horizon_end >= test_start:
        raise SystemExit(
            f"the latest decision ({last}) has its {horizon_days}-day outcome running to "
            f"{horizon_end}, on or after the first test day {test_start}: refusing to read it"
        )


def attach_labels(decisions: list[dict], labels_path: Path, *, horizon_days: int) -> None:
    keys = pl.DataFrame(
        {
            "drive_id": [d["drive_id"] for d in decisions],
            "date": [dt.date.fromisoformat(str(d["date"])[:10]) for d in decisions],
        },
        schema={"drive_id": pl.String, "date": pl.Date},
    ).unique()
    labels = (
        pl.scan_parquet(labels_path)
        .filter(
            (pl.col("horizon_days") == horizon_days)
            & pl.col("drive_id").is_in(keys["drive_id"].unique().implode())
            & pl.col("date").is_in(keys["date"].unique().implode())
        )
        .select("drive_id", "date", "label", "days_to_event")
        .collect()
        .join(keys, on=["drive_id", "date"], how="semi")
    )
    lookup = {(r["drive_id"], r["date"]): r for r in labels.to_dicts()}
    for d in decisions:
        row = lookup.get((d["drive_id"], dt.date.fromisoformat(str(d["date"])[:10])))
        d["label"] = None if row is None else row["label"]
        d["days_to_event"] = None if row is None else row["days_to_event"]


def attach_final_scores(decisions: list[dict], *, horizon_days: int) -> None:
    shaped, lookup = [], {}
    for i, d in enumerate(decisions):
        if d.get("trust_score_provisional") is None:
            continue
        day = dt.date.fromisoformat(str(d["date"])[:10])
        shaped.append(
            {
                "decision_id": str(i),
                "action_id": str(i),
                "drive_id": d["drive_id"],
                "date": day,
                "horizon_days": horizon_days,
                "proposed_action": d["proposed_action"],
                "trust_score_provisional": d["trust_score_provisional"],
                "safety_violation": bool(d.get("safety_violation")),
                "guardrail_severity": "none" if d.get("guardrail_passed", True) else "hard",
            }
        )
        lookup[(d["drive_id"], day, horizon_days)] = {
            "label": d.get("label"),
            "days_to_event": d.get("days_to_event"),
        }
    for row in resolve_final_trust_scores(shaped, lookup):
        decisions[int(row["decision_id"])]["trust_score_final"] = row["trust_score_final"]


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    sep = report["separation"]
    cmp_ = sep["correct_vs_unnecessary_actions"]

    def auroc_line(name: str, entry: dict) -> str:
        ci = entry.get("ci")
        ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
        return f"| {name} | {_fmt(entry.get('auroc'))} | {ci_text} | {entry.get('n', 'n/a')} |"

    lines = [
        "# Trust-score separation on validation decisions",
        "",
        f"Snapshot dates: {', '.join(r['window'][1] for r in report['runs'])} "
        f"({len(report['runs'])} runs, {report['decisions']} decisions); "
        f"horizon {report['horizon_days']} days; outcomes from `{report['labels_path']}`. "
        f"First test day {report['test_start']}: nothing on or after it was read.",
        "",
        "## Decisions by class",
        "",
        "| Class | Decisions | Drives | Provisional mean | Provisional p50 | Final mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in sep["classes"].items():
        prov, final = row["trust_score_provisional"], row["trust_score_final"]
        lines.append(
            f"| {name} | {row['decisions']} | {row['drives']} | {_fmt(prov.get('mean'))} | "
            f"{_fmt(prov.get('p50'))} | {_fmt(final.get('mean'))} |"
        )
    lines += [
        "",
        f"Censored (outcome unknown): {sep['censored_decisions']}. "
        f"Blocked outcomes: {sep['blocked_outcomes'] or 'none'}. "
        f"Safety-violating decisions: {sep['safety_violating']} (never pooled).",
        "",
        "## Correct against unnecessary actions",
        "",
        "| Score | AUROC | 95% CI (drives resampled) | Actions |",
        "|---|---:|---|---:|",
        auroc_line("Provisional trust score", cmp_["trust_score_provisional"]),
        auroc_line("p_fail alone", cmp_["p_fail"]),
        auroc_line("Final trust score (sanity check)", cmp_["trust_score_final_sanity_check"]),
        "",
        f"KS statistic, provisional: {_fmt(cmp_['ks_provisional'])}.",
        "",
        "The provisional score is p_fail times the safety and guardrail multipliers, so on "
        "actions that passed every guardrail it equals p_fail: its AUROC here is the model's "
        "ranking among the drives the agent acted on, not evidence of a separate signal. The "
        "final score is computed from the outcome and separates by construction.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="folder of agent-fleet reports")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--horizon-days", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    decisions, runs = load_decisions(args.runs)
    if not decisions:
        raise SystemExit(f"no decisions in {args.runs}")
    test_start = first_test_date(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
    if test_start is None:
        raise SystemExit("configs/model.yaml has no test boundary")
    refuse_test_period(decisions, horizon_days=args.horizon_days, test_start=test_start)
    attach_labels(decisions, args.labels, horizon_days=args.horizon_days)
    attach_final_scores(decisions, horizon_days=args.horizon_days)

    report = {
        "runs": runs,
        "decisions": len(decisions),
        "horizon_days": args.horizon_days,
        "labels_path": str(args.labels),
        "test_start": test_start.isoformat(),
        "separation": separation_report(decisions, n_boot=args.bootstrap),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (args.out / "report.md").write_text(render_markdown(report))
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
