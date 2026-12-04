"""Shared fixtures."""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest

from src.config import GuardrailSettings
from src.models import access_log


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Put `sys.modules["__main__"]` back after each test.

    Streamlit's AppTest replaces it with the page it runs and leaves it there.
    A later test that starts a "spawn" process would then have every child
    re-run that page, and fail wherever the page's data is absent (as in CI).
    """
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main


@pytest.fixture(autouse=True)
def _isolate_test_access_log(tmp_path_factory: pytest.TempPathFactory, monkeypatch):
    """Send every test-split access recorded during a test to a throwaway file.

    `data/audit/test_access_log.jsonl` is the append-only count of real
    test-split looks (src/models/access_log.py), which a reported result is
    discounted by. Unit tests that exercise the experiment, merged or sequence
    pipelines call `record_test_access` with its default path and would
    otherwise inflate that count on every `make test`.

    The default is a keyword default fixed when the function is defined, so
    patching the module constant would not reach it; the defaults are replaced.
    """
    log = tmp_path_factory.mktemp("access_log") / "test_access_log.jsonl"
    monkeypatch.setitem(access_log.record_test_access.__kwdefaults__, "log_path", log)
    monkeypatch.setattr(access_log.count_test_accesses, "__defaults__", (log,))


@pytest.fixture(autouse=True)
def _isolate_guardrail_state(tmp_path_factory: pytest.TempPathFactory, monkeypatch):
    """Give every test its own guardrail-state file.

    The configured backend is SQLite (`configs/guardrails.yaml`), which the
    evaluators built with no explicit state open. Without this, drains and
    hourly counts recorded by one test would carry into the next one through
    `data/audit/guardrail_state.sqlite`.
    """
    path = tmp_path_factory.mktemp("guardrail_state") / "guardrail_state.sqlite"
    load = GuardrailSettings.load

    monkeypatch.setattr(
        GuardrailSettings, "load", classmethod(lambda cls: replace(load(), sqlite_path=str(path)))
    )
