"""Print how many test-split looks are logged, by kind (src/models/access_log.py).

    uv run python scripts/report_test_looks.py            # a short table
    uv run python scripts/report_test_looks.py --json     # the summary as JSON

`selection` looks could have influenced a modelling choice and are the count a
reported gain is discounted by; `demo` looks read test data only to show it;
`confirmatory` is the single pre-registered look at a fresh period.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.models.access_log import DEFAULT_LOG, summarize_test_accesses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)

    summary = summarize_test_accesses(args.log)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(f"{args.log}: {summary['total']} looks ({summary['first']} to {summary['last']})")
    for kind, n in summary["by_kind"].items():
        print(f"  {kind:<13}{n:>6}")
    for period, n in summary["by_period"].items():
        print(f"  period {period}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
