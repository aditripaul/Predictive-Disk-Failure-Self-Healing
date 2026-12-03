"""Pre-register the fresh test before its data exists (ADR 0008; src/models/preregistration.py).

    uv run python scripts/preregister_fresh_test.py --period q4_2026           # print it
    uv run python scripts/preregister_fresh_test.py --period q4_2026 --write   # write it

Prints, or writes to `fresh_test.manifest_path`, the manifest that fixes the model,
thresholds, configs, metrics and success criteria of the one look at the period.
Refuses while `serving.pinned` is unset, if the pinned folder fails its checksums,
if any label row is already dated in the window, and (with --write) if a manifest
already exists. Commit the manifest before downloading the period's data:
`make evaluate-frozen ARGS="--split fresh ..."` refuses an uncommitted one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.access_log import _git_sha  # noqa: E402
from src.models.preregistration import PreregistrationError, build_manifest  # noqa: E402

MODEL_CONFIG_PATH = Path("configs/model.yaml")
DATA_CONFIG_PATH = Path("configs/data.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--period", required=True, help="fresh_test.period_id, e.g. q4_2026")
    parser.add_argument("--write", action="store_true", help="write the manifest file")
    args = parser.parse_args(argv)

    model_config = yaml.safe_load(MODEL_CONFIG_PATH.read_text())
    block = model_config.get("fresh_test") or {}
    if block.get("period_id") != args.period:
        raise SystemExit(
            f"--period {args.period!r} is not configs/model.yaml fresh_test.period_id "
            f"({block.get('period_id')!r})"
        )
    data_config = yaml.safe_load(DATA_CONFIG_PATH.read_text())
    labels_path = Path(data_config["gold_dir"]) / "labels" / "part.parquet"
    try:
        manifest = build_manifest(model_config, labels_path=labels_path, git_sha=_git_sha())
    except PreregistrationError as exc:
        raise SystemExit(f"refusing to pre-register: {exc}") from exc

    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if not args.write:
        print(text, end="")
        print("(dry run: nothing written; pass --write)", file=sys.stderr)
        return 0
    out = Path(block["manifest_path"])
    if out.exists():
        raise SystemExit(f"{out} exists: a period is registered once")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}; commit it before the period's data is downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
