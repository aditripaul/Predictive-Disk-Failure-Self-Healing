"""src/reliability/separation.py, scripts/analyze_trust_separation.py, and the
provisional trust score recorded in the knowledge store."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from src.reliability.separation import (
    auroc_with_drive_bootstrap,
    classify_decision,
    ks_statistic,
    separation_report,
)


@pytest.mark.parametrize(
    ("decision", "label", "expected"),
    [
        ({"proposed_action": "cordon", "guardrail_passed": True}, 1, "correct_action"),
        ({"proposed_action": "drain", "guardrail_passed": True}, 0, "unnecessary_action"),
        ({"proposed_action": "warn", "guardrail_passed": True}, 1, "missed"),
        ({"proposed_action": "monitor", "guardrail_passed": True}, 0, "correct_no_action"),
        # a control-arm drive is held back: not acted on, whatever the tier says
        ({"proposed_action": "cordon", "control_arm": True}, 1, "missed"),
        ({"proposed_action": "drain", "guardrail_passed": False}, 1, "blocked"),
        ({"proposed_action": "drain", "guardrail_passed": False}, None, "blocked"),
        ({"proposed_action": "cordon", "safety_violation": True}, 0, "safety_violating"),
        ({"proposed_action": "cordon", "guardrail_passed": True}, None, None),  # censored
    ],
)
def test_classify_decision(decision, label, expected):
    assert classify_decision(decision, label) == expected


def test_ks_statistic():
    assert ks_statistic(np.array([0.0, 0.1]), np.array([0.9, 1.0])) == 1.0
    assert ks_statistic(np.array([0.5]), np.array([0.5])) == 0.0


def test_a_perfectly_separating_score_has_auroc_one():
    drives = [f"d{i}" for i in range(40)]
    positive = np.array([1] * 20 + [0] * 20)
    scores = np.array([0.9] * 20 + [0.1] * 20)
    result = auroc_with_drive_bootstrap(drives, positive, scores, n_boot=200)
    assert result["auroc"] == 1.0
    assert result["ci"] == [1.0, 1.0]


def test_the_bootstrap_resamples_drives_not_decisions():
    """One drive decided many times must not narrow the interval as if each
    decision were independent: with every decision on two drives, the interval
    is as wide as two observations allow."""
    drives = ["a"] * 50 + ["b"] * 50
    positive = np.array([1] * 50 + [0] * 50)
    scores = np.array([0.6] * 50 + [0.4] * 50)
    result = auroc_with_drive_bootstrap(drives, positive, scores, n_boot=500)
    assert result["n_drives"] == 2
    # Half the resamples draw one drive twice (one class only) and are skipped.
    assert result["n_boot_used"] < 400


def test_one_class_only_has_no_auroc():
    result = auroc_with_drive_bootstrap(["a", "b"], np.array([1, 1]), np.array([0.5, 0.6]))
    assert result["auroc"] is None


def _decision(drive, tier, label, p, passed=True):
    return {
        "drive_id": drive,
        "proposed_action": tier,
        "guardrail_passed": passed,
        "control_arm": False,
        "p_fail": p,
        "trust_score_provisional": p if passed else 0.0,
        "trust_score_final": None,
        "label": label,
    }


def test_separation_report_counts_and_compares():
    decisions = [
        _decision("d1", "cordon", 1, 0.9),
        _decision("d2", "cordon", 1, 0.8),
        _decision("d3", "cordon", 0, 0.3),
        _decision("d4", "drain", 0, 0.2),
        _decision("d5", "warn", 1, 0.6),
        _decision("d6", "drain", 1, 0.95, passed=False),
        _decision("d7", "cordon", None, 0.7),
    ]
    report = separation_report(decisions, n_boot=100)
    classes = report["classes"]
    assert classes["correct_action"]["decisions"] == 2
    assert classes["unnecessary_action"]["decisions"] == 2
    assert classes["missed"]["decisions"] == 1
    assert classes["blocked"]["decisions"] == 1
    assert report["censored_decisions"] == 1
    assert report["blocked_outcomes"] == {"failed": 1}
    cmp_ = report["correct_vs_unnecessary_actions"]
    assert cmp_["trust_score_provisional"]["auroc"] == 1.0
    assert cmp_["p_fail"]["auroc"] == 1.0
    assert cmp_["trust_score_final_sanity_check"]["auroc"] is None  # none given


# --- the script ----------------------------------------------------------------------


def _write_run(path, day, decisions):
    path.write_text(
        json.dumps(
            {
                "window": [day, day],
                "drive_count": 10,
                "candidate_count": len(decisions),
                "cycles_run": len(decisions),
                "actions_by_tier": {},
                "sent_to_human_review": 0,
                "decisions": decisions,
            }
        )
    )


def _fleet_decision(drive, tier, p, day):
    return {
        "drive_id": drive,
        "as_of": day,
        "proposed_action": tier,
        "p_fail": p,
        "guardrail_passed": True,
        "control_arm": False,
        "trust_score_provisional": p,
        "safety_violation": False,
    }


def test_the_script_joins_labels_and_writes_reports(tmp_path):
    from scripts import analyze_trust_separation as script

    runs = tmp_path / "runs"
    runs.mkdir()
    _write_run(
        runs / "fleet_2026-06-01.json",
        "2026-06-01",
        [
            _fleet_decision("A", "cordon", 0.9, "2026-06-01"),
            _fleet_decision("B", "cordon", 0.4, "2026-06-01"),
            _fleet_decision("C", "cordon", 0.85, "2026-06-01"),
            _fleet_decision("D", "drain", 0.3, "2026-06-01"),
        ],
    )
    labels = tmp_path / "labels.parquet"
    pl.DataFrame(
        {
            "drive_id": ["A", "B", "C", "D", "A"],
            "date": [dt.date(2026, 6, 1)] * 4 + [dt.date(2026, 6, 2)],
            "horizon_days": [30, 30, 30, 30, 30],
            "label": [1, 0, 1, 0, 0],
            "days_to_event": [5, None, 9, None, None],
        },
        schema_overrides={"label": pl.Int8},
    ).write_parquet(labels)
    out = tmp_path / "out"
    assert (
        script.main(
            ["--runs", str(runs), "--labels", str(labels), "--out", str(out), "--bootstrap", "50"]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    sep = report["separation"]
    assert sep["classes"]["correct_action"]["decisions"] == 2
    assert sep["classes"]["unnecessary_action"]["decisions"] == 2
    assert sep["correct_vs_unnecessary_actions"]["trust_score_provisional"]["auroc"] == 1.0
    # the final score separates by construction
    assert sep["correct_vs_unnecessary_actions"]["trust_score_final_sanity_check"]["auroc"] == 1.0
    assert "Correct against unnecessary actions" in (out / "report.md").read_text()


def test_the_script_refuses_outcomes_reaching_the_test_period(tmp_path):
    from scripts import analyze_trust_separation as script

    runs = tmp_path / "runs"
    runs.mkdir()
    # 06-20 + 30 days = 07-20, after the first test day (07-17)
    _write_run(
        runs / "fleet.json", "2026-06-20", [_fleet_decision("A", "cordon", 0.9, "2026-06-20")]
    )
    with pytest.raises(SystemExit, match="first test day"):
        script.main(
            [
                "--runs",
                str(runs),
                "--labels",
                str(tmp_path / "never_read.parquet"),
                "--out",
                str(tmp_path / "o"),
            ]
        )


# --- knowledge store -------------------------------------------------------------------


def _kb(path=None):
    from src.agent.knowledge.store import KnowledgeBase

    return KnowledgeBase(
        path,
        run_id="r",
        thresholds={"warn": 0.5, "cordon": 0.7, "primary": 0.8},
        candidate_threshold=0.3,
        horizon_days=30,
    )


def _state(decision_id, trust=None):
    return {
        "decision_record_id": decision_id,
        "run_id": "r",
        "proposed_action": {
            "action_id": decision_id,
            "drive_id": "D-1",
            "proposed_action": "cordon",
            "p_fail": 0.8,
            "as_of": "2026-06-01",
        },
        "guardrail_result": {"passed": True},
        "trust_score_provisional": trust,
    }


def test_the_knowledge_store_records_the_provisional_score():
    kb = _kb()
    kb.record_cycle(_state("x", trust=0.42))
    (value,) = kb.db.execute("SELECT trust_score_provisional FROM decisions").fetchone()
    assert value == 0.42
    decisions, _ = kb.decisions_for_resolution()
    assert decisions[0]["trust_score_provisional"] == 0.42


def test_an_older_store_gains_the_column_only_on_write(tmp_path):
    path = tmp_path / "kb.sqlite"
    _kb(path)  # the schema as an older store has it: no provisional column
    reopened = _kb(path)
    assert not reopened._has_provisional_column()  # opening does not migrate
    reopened.decisions_for_resolution()  # reading works on the old schema
    assert not reopened._has_provisional_column()
    reopened.record_cycle(_state("y", trust=None))
    assert reopened._has_provisional_column()
    decisions, _ = reopened.decisions_for_resolution()
    assert decisions[0]["trust_score_provisional"] == 0.8  # falls back to p_fail
