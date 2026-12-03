"""Entry point for `make sweep`: one pass of the sweep job (src/agent/sweep.py).

Run it on a timer: `deploy/systemd/disk-agent-sweep.timer` (every 15 minutes)
or `deploy/cron/sweep.crontab.example`. It opens the same checkpoint file, audit
store and guardrail counters as the API (src/agent/service.py), so it can run
while the API is up.

A file lock (`sweep.lock_path`) keeps two passes from overlapping: if one is
still running, the next exits 0 with "already running". Each pass writes
`<sweep.report_dir>/sweep_<UTC time>.json`. The exit code is 1 if any step
failed (every step still runs), else 0.

    uv run python pipelines/run_sweep.py [--now 2026-12-03T12:00:00+00:00]
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.service import service_orchestrator  # noqa: E402
from src.agent.sweep import run_sweep, write_json_atomic  # noqa: E402
from src.config import SweepSettings  # noqa: E402
from src.labels.splits import first_test_date  # noqa: E402
from src.logging_config import configure_logging, get_logger  # noqa: E402
from src.resource_limits import apply_memory_limit_from_config  # noqa: E402

MODEL_CONFIG_PATH = Path("configs/model.yaml")
logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--now", type=dt.datetime.fromisoformat, help="clock override, for a dry run or a test"
    )
    args = parser.parse_args(argv)
    configure_logging()
    apply_memory_limit_from_config()

    settings = SweepSettings.load()
    lock_path = Path(settings.lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"sweep already running ({lock_path} is locked); nothing to do")
            return 0

        now = args.now or dt.datetime.now(dt.UTC)
        if now.tzinfo is None:
            now = now.replace(tzinfo=dt.UTC)
        test_start = first_test_date(yaml.safe_load(MODEL_CONFIG_PATH.read_text()))
        with service_orchestrator() as orchestrator:
            report = run_sweep(
                settings,
                now=now,
                orchestrator=orchestrator,
                operational_state=orchestrator.operational_state,
                test_start=test_start,
            )

    out = Path(settings.report_dir) / f"sweep_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    write_json_atomic(out, report.to_dict())
    for step in report.steps:
        summary = {k: v for k, v in step.detail.items() if k != "trace"}
        print(f"{step.name:16s} {step.status:8s} {summary}")
    print(f"report: {out}")
    logger.info("sweep_done", report=str(out), failed=report.failed)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
