"""Under the hood: the model and agent behind the replay, for questions after the demo."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import streamlit as st
import yaml

from src.dashboards.demo import view

view.page_chrome()
st.markdown(
    '<div class="hero-title">Under the hood</div><div class="hero-sub">What the replay is '
    "built from, how good the model is on this window, and what to keep in mind.</div>",
    unsafe_allow_html=True,
)

meta_path = view.BUNDLE_DIR / "meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
pit_path = view.BUNDLE_DIR / "pit.json"

st.markdown("### How it works")
a, b, c_, d = st.columns(4)
a.markdown(
    "**1 · Telemetry**  \nEvery drive reports its SMART counters daily. 358k drives in "
    "6 datacenters, Backblaze's public data."
)
b.markdown(
    "**2 · Prediction**  \nA two-stage model (gradient-boosted trees and a survival "
    "model, stacked) scores each drive's risk of failing within 30 days."
)
c_.markdown(
    "**3 · Decision**  \nThe agent (Monitor → Analyze → Plan → Execute → Validate) maps "
    "risk to an action: watch, cordon, migrate or drain."
)
d.markdown(
    "**4 · Guardrails**  \nHard safety rules (quorum, one drain at a time, confidence) "
    "can stop any action and hand it to a person."
)

if view.show_model_performance():
    st.markdown("### Model quality on this window")
    if pit_path.exists():
        pit = json.loads(pit_path.read_text())
        pooled = pit["pooled"]
        rows = []
        for tier, m in pooled["tiers"].items():
            ci = pooled["ci"][tier]
            rows.append(
                {
                    "action at or above": tier,
                    "score threshold": round(pit["thresholds"][tier], 4),
                    "drive-days flagged": int(m["flagged"]),
                    "precision": (
                        f"{m['precision']:.1%} ({ci['precision'][0]:.0%}–{ci['precision'][1]:.0%})"
                    ),
                    "recall": f"{m['recall']:.1%} ({ci['recall'][0]:.0%}–{ci['recall'][1]:.0%})",
                    "lift over random": f"{m['lift']:.0f}×",
                }
            )
        st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            f"Point-in-time snapshots, every day {pit['dates'][0]} to {pit['dates'][-1]}: "
            "each day's drives scored on that day and judged on whether they failed within "
            "30 days. "
            f"Base rate {pooled['base_rate']:.2%}: a random pick finds a failing drive this "
            "often. "
            "95% intervals from a drive-level bootstrap."
        )
    else:
        st.info(
            "Run `make demo-q3-scores` to compute the model's precision and recall on this window."
        )

if meta:
    s = meta["summary"]
    st.markdown("### The replay in numbers")
    cols = st.columns(6)
    cols[0].metric("Real failures", f"{s['failures']:,}")
    cols[1].metric("Prevented", f"{s['prevented']:,}")
    cols[2].metric("Warned only", f"{s['warned_failure']:,}")
    cols[3].metric("No warning", f"{s['surprise']:,}")
    cols[4].metric("False alarms", f"{s['false_alarm']:,}")
    cols[5].metric(
        "Outcome pending",
        f"{s.get('outcome_pending', 0):,}",
        help="Actions near the end of the data whose 30-day outcome is not known yet.",
    )
    st.caption(
        f"Scorer `{meta['scorer']}` · capacity {meta['settings']['actions_per_day']} actions/day · "
        f"review policy: simulated operator {meta['settings']['review_policy']}s the next day · "
        f"recorded {meta['created']} at commit {str(meta.get('git_sha'))[:8]}."
    )

figures = Path("docs/figures/chrono_split")
shown = [
    ("stack_chrono_precision_recall.png", "Precision and recall of the stacked model"),
    ("chrono_split_timeline.png", "Train, validation and test periods"),
    ("chrono_calibration.png", "Calibration"),
]
existing = [(figures / f, t) for f, t in shown if (figures / f).exists()]
if existing:
    st.markdown("### From the model report")
    for col, (path, title) in zip(st.columns(len(existing)), existing, strict=True):
        col.image(str(path), caption=title, width="stretch")

st.markdown("### Guardrails")
rules = yaml.safe_load(Path("configs/guardrails.yaml").read_text())["rules"]
st.dataframe(
    pl.DataFrame(
        [
            {"rule": r["id"], "severity": r["severity"], "what it does": r["description"]}
            for r in rules
        ]
    ),
    hide_index=True,
    width="stretch",
)

st.markdown("### Read this before quoting a number")
st.markdown(
    "- **Execution is simulated.** No real drive was cordoned; the fleet simulator applies each "
    "action and checks quorum and failure domains against Backblaze's real vault and pod layout.\n"
    "- **Costs are assumptions** (sidebar, configs/demo.yaml). The project has no measured costs; "
    "the counts of prevented failures and false alarms do not depend on them.\n"
    "- **This quarter has been analysed before**: the test window was used in earlier "
    "experiments, so the replay demonstrates the system rather than proving the model. The first "
    "Q4 2026 data is the clean test.\n"
    "- **The end of the quarter.** Actions in the last 30 days whose drive has not failed by "
    "the end of the data have no outcome yet; they are counted as pending (their cost is paid, "
    "they earn nothing), not as false alarms. The model's precision and recall stop at the last "
    "day with an observable 30-day outcome.\n"
    "- **One action per drive.** A protected drive stays protected; an action that sees no failure "
    "in 30 days counts as a false alarm, even if the drive fails later (shown in its spotlight)."
)
view.footer()
