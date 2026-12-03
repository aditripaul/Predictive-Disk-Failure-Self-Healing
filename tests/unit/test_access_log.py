"""src/models/access_log.py: kinds of test look, read without rewriting the log."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.models import access_log
from src.models.access_log import (
    classify_access,
    count_test_accesses,
    read_test_accesses,
    record_demo_access,
    record_test_access,
    summarize_test_accesses,
)


def _write_legacy(path: Path, entries: list[dict]) -> None:
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def test_record_defaults_to_selection(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    entry = record_test_access("v", "headline", log_path=log)
    assert entry["kind"] == "selection"
    assert read_test_accesses(log)[0]["kind"] == "selection"


def test_extra_cannot_override_kind(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    entry = record_test_access("v", "p", log_path=log, extra={"kind": "demo"})
    assert entry["kind"] == "selection"


def test_unknown_kind_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        record_test_access("v", "p", kind="peek", log_path=tmp_path / "log.jsonl")  # type: ignore[arg-type]


def test_record_demo_access_tags_demo(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    record_demo_access("demo_page", "show the replay", log_path=log)
    assert count_test_accesses(log, kind="demo") == 1
    assert count_test_accesses(log, kind="selection") == 0


def test_record_demo_access_default_path_follows_the_isolated_log() -> None:
    # conftest redirects record_test_access's default path; the demo helper must go through it.
    record_demo_access("demo_page", "must land in the temporary log")
    redirected = access_log.record_test_access.__kwdefaults__["log_path"]
    assert redirected != access_log.DEFAULT_LOG
    assert count_test_accesses(redirected, kind="demo") >= 1


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"variant": "train_model", "purpose": "headline"}, "selection"),
        ({"variant": "demo_replay"}, "demo"),
        ({"variant": "demo_replay_live"}, "demo"),
        ({"variant": "agent_point_in_time", "run_id": "stack_chrono_h30_seed0_demo"}, "demo"),
        ({"variant": "agent_point_in_time", "run_id": "6ea7a5bc"}, "selection"),
        ({"variant": "demo_replay_scores"}, "demo"),
        # `selection` is the default kind: a demo caller that did not choose one is a demo
        ({"variant": "demo_replay", "kind": "selection"}, "demo"),
        ({"variant": "agent_point_in_time", "run_id": "s_demo", "kind": "selection"}, "demo"),
        ({"variant": "demo_replay", "kind": "confirmatory"}, "confirmatory"),
        ({"variant": "train_model", "kind": "demo"}, "demo"),
        ({"variant": "x", "kind": "confirmatory"}, "confirmatory"),
        ({"variant": "x", "kind": "nonsense"}, "selection"),
    ],
)
def test_classify_access(entry: dict, expected: str) -> None:
    assert classify_access(entry) == expected


def test_counts_by_kind_on_a_legacy_log(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    _write_legacy(
        log,
        [
            {"timestamp": "2026-11-01T00:00:00+00:00", "variant": "train_model"},
            {"timestamp": "2026-11-02T00:00:00+00:00", "variant": "demo_replay"},
            {"timestamp": "2026-11-03T00:00:00+00:00", "variant": "x", "run_id": "r_demo"},
        ],
    )
    before = log.read_text()
    assert count_test_accesses(log) == 3  # no filter: every line, as before kinds existed
    assert count_test_accesses(log, kind="selection") == 1
    assert count_test_accesses(log, kind="demo") == 2
    assert log.read_text() == before  # reading never rewrites the log


def test_count_by_period(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    record_test_access("v", "p", kind="confirmatory", log_path=log, extra={"period": "q4_2026"})
    record_test_access("v", "p", log_path=log)
    assert count_test_accesses(log, period="q4_2026") == 1
    assert count_test_accesses(log, kind="confirmatory", period="q4_2026") == 1
    assert count_test_accesses(log, kind="selection", period="q4_2026") == 0


def test_summary(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    _write_legacy(
        log,
        [
            {"timestamp": "2026-11-01T00:00:00+00:00", "variant": "train_model"},
            {"timestamp": "2026-11-02T00:00:00+00:00", "variant": "demo_replay"},
        ],
    )
    summary = summarize_test_accesses(log)
    assert summary["total"] == 2
    assert summary["by_kind"] == {"selection": 1, "demo": 1, "confirmatory": 0}
    assert summary["first"] == "2026-11-01T00:00:00+00:00"
    assert summary["last"] == "2026-11-02T00:00:00+00:00"


def test_missing_log(tmp_path: Path) -> None:
    log = tmp_path / "absent.jsonl"
    assert count_test_accesses(log) == 0
    assert count_test_accesses(log, kind="demo") == 0
    assert summarize_test_accesses(log)["total"] == 0
