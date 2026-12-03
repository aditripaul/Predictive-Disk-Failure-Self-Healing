"""Loop cycle time on a synthetic full-size fleet (Phase 11; docs/design_goal.md
section 26). Opt-in: `RUN_BENCHMARKS=1` (`make benchmark-cycle-time`), since it
scores 355,000 drives and runs 200 cycles. The real-data measurement is
`make cycle-time-validation`."""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

from tests.benchmarks.fleet_fixture import synthetic_fleet

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BENCHMARKS") != "1", reason="set RUN_BENCHMARKS=1 to run benchmarks"
)

FLEET_DRIVES = 355_000
CYCLES = 200


def test_refresh_plus_one_cycle_is_within_the_target(tmp_path):
    from pipelines import run_agent_fleet

    out = tmp_path / "run.json"
    with patch.object(
        run_agent_fleet,
        "build_fleet_dependencies",
        lambda **kwargs: synthetic_fleet(FLEET_DRIVES),
    ):
        run_agent_fleet.main(
            [
                "--cycles",
                str(CYCLES),
                "--out",
                str(out),
                "--knowledge",
                "none",
                "--progress-every",
                "0",
            ]
        )
    timing = json.loads(out.read_text())["timing"]
    print(json.dumps(timing, indent=2))
    assert timing["cycle_seconds"]["n"] == CYCLES
    assert timing["within_target"] is True
