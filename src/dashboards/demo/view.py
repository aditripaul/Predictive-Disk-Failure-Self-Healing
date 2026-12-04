"""Streamlit rendering shared by the replay and live pages: one day of the fleet as
the hero KPIs, the fleet map, the decision feed, the two charts and the spotlight."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import streamlit as st
import yaml

from src.dashboards.demo import components as c

DEMO_CONFIG = Path("configs/demo.yaml")
# Overridable so the app can be pointed at another recording (and tested on a tiny one).
BUNDLE_DIR = Path(os.environ.get("DEMO_BUNDLE_DIR", "data/demo/q3_replay"))
SCORES_DIR = Path(os.environ.get("DEMO_SCORES_DIR", "data/tmp/demo_q3/daily_scores"))


@st.cache_data
def demo_config() -> dict[str, Any]:
    return yaml.safe_load(DEMO_CONFIG.read_text())


def page_chrome() -> None:
    st.markdown(c.CSS, unsafe_allow_html=True)


def cost_sidebar() -> dict[str, Any]:
    """The cost assumptions, editable; every money figure on the page uses them."""
    defaults = demo_config()["costs"]
    with st.sidebar:
        st.markdown("### Cost assumptions")
        st.caption("Illustrative, not measured. Change them and every figure updates.")
        failure = st.slider(
            "Cost of an unplanned failure",
            500,
            20000,
            int(defaults["failure_cost"]),
            step=250,
            format="$%d",
            help="Emergency swap, rebuild with reduced redundancy, on-call time.",
        )
        p_save = st.slider(
            "Share avoided when data was moved first",
            0.5,
            1.0,
            float(defaults["p_save"]),
            step=0.05,
        )
        with st.expander("Cost of each action"):
            action = {
                t: st.number_input(
                    t.capitalize(),
                    0,
                    5000,
                    int(defaults["action_cost"][t]),
                    step=5,
                    key=f"cost_{t}",
                )
                for t in ("warn", "cordon", "migrate", "drain")
            }
    return {"failure_cost": failure, "p_save": p_save, "action_cost": action}


def show_model_performance() -> bool:
    """Whether precision / recall are shown: the sidebar toggle, which starts at
    configs/demo.yaml `ui.show_model_performance` (off unless set). The DEMO_SHOW_MODEL_
    PERFORMANCE environment variable (1 / 0) overrides the file's value."""
    default = bool(demo_config().get("ui", {}).get("show_model_performance", False))
    env = os.environ.get("DEMO_SHOW_MODEL_PERFORMANCE")
    if env is not None:
        default = env.strip().lower() in {"1", "true", "yes", "on"}
    with st.sidebar:
        st.markdown("### Display")
        return st.toggle(
            "Show precision / recall",
            value=default,
            key="show_model_performance",
            help="The model's daily precision and recall, and the agent's hit rate. "
            "Default from configs/demo.yaml ui.show_model_performance.",
        )


def header(title: str, subtitle: str, day: dt.date, day_no: int, total: int) -> Any:
    """Title, an empty middle slot (the replay puts its date slider there) and the clock,
    on one compact row. Returns the middle column."""
    left, middle, right = st.columns([2.3, 3.0, 0.9], vertical_alignment="center")
    left.markdown(
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )
    right.markdown(
        f'<div class="clock"><div class="d">{day:%a %b %d}</div>'
        f'<div class="s">day {day_no} of {total} · 2026</div></div>',
        unsafe_allow_html=True,
    )
    return middle


def kpi_row(
    kpis: dict[str, Any],
    prev: dict[str, Any] | None,
    savings: float,
    prev_savings: float,
    costs: dict[str, Any] | None = None,
) -> None:
    cols = st.columns(6)
    values = c.kpi_values(kpis, prev, savings, prev_savings, costs)
    for col, k in zip(cols, values, strict=True):
        col.metric(
            k["label"],
            k["value"],
            k["delta"],
            help=k["help"],
            delta_color=k.get("delta_color", "normal"),
        )


def fleet_and_feed(
    layout: c.FleetLayout,
    states: np.ndarray,
    risk: pl.DataFrame,
    events_today: pl.DataFrame,
    kpis: dict[str, Any],
    model: dict[str, Any] | None = None,
    feed_height: int = 340,
    hover: pl.DataFrame | None = None,
) -> None:
    """The fleet map and the decision feed; with `model`, the model panel between them.
    With `hover` (components.hover_points), the map is a chart whose drives show their
    score on mouse-over; without, a plain image (cheaper, for playback)."""
    if model:
        left, middle, right = st.columns([1.38, 1.17, 1.02])
        with middle:
            model_panel(model)
    else:
        left, right = st.columns([2.35, 1])
    with left:
        st.markdown(
            f'<div class="section">The fleet <span class="sub">· {kpis["fleet"]:,} drives '
            f"reporting · {kpis['above']:,} above the watch line"
            + (f" · {kpis['deferred']:,} queued" if kpis.get("deferred") else "")
            + (
                " · pause, then hover a drive for its score"
                if hover is None
                else " · hover a drive for its score"
            )
            + "</span></div>",
            unsafe_allow_html=True,
        )
        image = c.render_fleet(
            layout,
            states,
            risk_idx=risk["drive_idx"].to_numpy() if risk.height else None,
            risk_bucket=risk["bucket"].to_numpy() if risk.height else None,
            highlights=c.highlight_events(events_today),
        )
        with st.container(key="fleetmap"):
            if hover is not None:
                st.altair_chart(c.fleet_hover_chart(image, hover), width="stretch")
            else:
                st.image(image, width="stretch", output_format="PNG")
        st.markdown(c.legend_html(), unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section">What the agent did today</div>', unsafe_allow_html=True)
        items, warns = c.feed_items(events_today)
        with st.container(height=feed_height, border=False):
            st.markdown(c.feed_html(items, warns), unsafe_allow_html=True)


def model_panel(model: dict[str, Any]) -> None:
    """The frozen scorer: what it predicts, what it learned from, how it decides, and the
    features it leans on most (model.json, pipelines/replay_quarter.py)."""
    st.markdown('<div class="section">The model</div>', unsafe_allow_html=True)
    st.markdown(c.model_card_html(model), unsafe_allow_html=True)
    st.markdown(
        '<div class="section">What it looks at most <span class="sub">· share of Stage 1\'s '
        "decisions (gain)</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(c.features_html(model, n=6), unsafe_allow_html=True)


def charts(
    events: pl.DataFrame,
    timeline: pl.DataFrame,
    dates: list[dt.date],
    upto: dt.date,
    risk_counts: pl.DataFrame | None = None,
    height: int = 150,
) -> None:
    """Cost and outcomes; with `risk_counts`, the risk the model sees beside them."""
    cols = st.columns(3 if risk_counts is not None else 2)
    with cols[0]:
        st.markdown(
            '<div class="section">Cumulative cost'
            + c.chips_html(
                [
                    ("Replace on failure", c.REACTIVE),
                    ("With the agent", c.PROTECTED),
                    ("savings", c.GOOD),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(
            c.cost_chart(timeline, dates, upto, height=height, legend=False), width="stretch"
        )
    with cols[1]:
        st.markdown(
            '<div class="section">Failures each day'
            + c.chips_html(
                [
                    ("Prevented", c.GOOD),
                    ("Failed after a warning", c.SERIOUS),
                    ("Unplanned", c.CRITICAL),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        st.altair_chart(
            c.outcomes_chart(events, dates, upto, height=height, legend=False), width="stretch"
        )
    if risk_counts is not None:
        with cols[2]:
            st.markdown(
                '<div class="section">Risk the model sees <span class="sub">· drives per level'
                "</span>"
                + c.chips_html([(c.RISK_LEVELS[k], c.RISK_RAMP[k]) for k in c.RISK_LEVELS])
                + "</div>",
                unsafe_allow_html=True,
            )
            st.altair_chart(
                c.risk_trend_chart(risk_counts, dates, upto, height=height, legend=False),
                width="stretch",
            )


@st.cache_data(show_spinner=False)
def drive_series(drive_id: str, dates: tuple[dt.date, ...]) -> pl.DataFrame:
    paths = [SCORES_DIR / f"date={d.isoformat()}.parquet" for d in dates]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return pl.DataFrame(schema={"drive_id": pl.String, "date": pl.Date, "p_fail": pl.Float64})
    scan = pl.scan_parquet(paths)
    names = set(scan.collect_schema().names())
    extra = [
        x
        for x in (
            "reallocated_sector_count",
            "current_pending_sector_count",
            "offline_uncorrectable",
            "reported_uncorrectable_errors",
        )
        if x in names
    ]
    return (
        scan.filter(pl.col("drive_id") == drive_id)
        .select("drive_id", "date", "p_fail", *extra)
        .collect()
        .sort("date")
    )


SMART_NAMES = {
    "reallocated_sector_count": "Reallocated sectors",
    "current_pending_sector_count": "Pending sectors",
    "offline_uncorrectable": "Offline uncorrectable",
    "reported_uncorrectable_errors": "Reported uncorrectable",
}


def spotlight(
    drive_id: str,
    events: pl.DataFrame,
    drives: pl.DataFrame,
    thresholds: dict[str, float],
    dates: list[dt.date],
    series: pl.DataFrame | None = None,
    reason: str | None = None,
) -> None:
    """The body of the spotlight dialog for one drive."""
    info = drives.filter(pl.col("drive_id") == drive_id)
    row = info.row(0, named=True) if info.height else {}
    mine = events.filter(pl.col("drive_id") == drive_id).sort("date")
    if series is None or series.is_empty():
        series = drive_series(drive_id, tuple(dates))
    st.markdown(f"#### `{drive_id}` · {c._model(row)}")
    st.caption(" · ".join(x for x in [c._where(row), reason or ""] if x))
    marks = []
    for e in mine.iter_rows(named=True):
        if e["kind"] in ("cordon", "migrate", "drain"):
            marks.append({"date": e["date"], "label": f"agent: {e['kind']}", "color": c.PROTECTED})
        elif e["kind"] in ("prevented", "warned_failure", "surprise") and not e["after_window"]:
            marks.append(
                {"date": e["date"], "label": "drive failed", "color": c.EVENT_STYLE[e["kind"]][2]}
            )
        elif e["kind"] == "review_requested":
            marks.append({"date": e["date"], "label": "sent for approval", "color": c.REVIEW})
    # one marker per label (the first time it happens)
    marks = list({m["label"]: m for m in reversed(marks)}.values())[::-1]
    if series.height:
        st.altair_chart(c.spotlight_chart(series, thresholds, marks, dates), width="stretch")
    for e in mine.iter_rows(named=True):
        icon, headline, _ = c.EVENT_STYLE.get(e["kind"], ("•", e["kind"], ""))
        st.markdown(f"{icon} **{e['date']:%b %d}** · {headline} · {e['detail']}")
    smart = [col for col in SMART_NAMES if col in series.columns]
    if smart and series.height:
        st.markdown("**What the drive was reporting** (SMART counters)")
        last = series.row(-1, named=True)
        first = series.row(0, named=True)
        for col, box in zip(smart, st.columns(len(smart)), strict=True):
            now = last[col] or 0
            before = first[col] or 0
            box.metric(
                SMART_NAMES[col],
                f"{now:,.0f}",
                f"+{now - before:,.0f} in window" if now != before else None,
                delta_color="inverse",
            )


def footer(dates: list[dt.date] | None = None) -> None:
    if dates is None:
        cfg = demo_config()["replay"]
        start, end = cfg["start_date"], cfg["end_date"]
        dates = [
            d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d)) for d in (start, end)
        ]
    st.markdown(c.footer_html(dates[0], dates[-1]), unsafe_allow_html=True)


@st.cache_data
def pit_daily() -> pl.DataFrame:
    path = BUNDLE_DIR / "pit.json"
    if not path.exists():
        return c.pit_daily({})
    import json

    return c.pit_daily(json.loads(path.read_text()))


def performance_panel(
    events: pl.DataFrame, kpis: dict[str, Any], day: dt.date, dates: list[dt.date]
) -> None:
    """Model performance as of the replay day: the model's precision and recall at a tier
    on each day's fleet, and the agent's own hit rate on outcomes known so far."""
    daily = pit_daily()
    st.markdown('<div class="section">Model performance, day by day</div>', unsafe_allow_html=True)
    if daily.is_empty():
        st.info("Run `make demo-q3-scores` to add the model's daily precision and recall.")
        return
    left, right = st.columns([1.15, 1])
    with left:
        tier = (
            st.segmented_control(
                "Action tier",
                list(c.TIER_LABELS),
                format_func=lambda t: c.TIER_LABELS[t],
                default="cordon",
                key="perf_tier",
                label_visibility="collapsed",
            )
            or "cordon"
        )
        st.altair_chart(c.model_perf_chart(daily, tier, dates, day), width="stretch")
        st.caption(
            f"Each day, every drive the model scores at or above the {c.TIER_LABELS[tier].lower()} "
            "line is checked against what really happened in the next 30 days. **Precision**: of "
            "the drives flagged, the share that failed. **Recall**: of the drives that failed, "
            "the share flagged. Higher tiers trade recall for precision."
        )
    last_known = daily["date"].max()
    today = daily.filter((pl.col("tier") == tier) & (pl.col("date") == day))
    upto = daily.filter((pl.col("tier") == tier) & (pl.col("date") <= day))
    with right:
        if today.is_empty() and isinstance(last_known, dt.date) and day > last_known:
            st.markdown(f"**The model on {day:%b %d}** · {c.TIER_LABELS[tier]} tier")
            st.info(
                f"No 30-day outcome yet: the data ends on {dates[-1]:%b %d}, so the model can only "
                f"be judged on days up to {last_known:%b %d}. The chart stops there."
            )
        else:
            st.markdown(f"**The model on {day:%b %d}** · {c.TIER_LABELS[tier]} tier")
        a, b, cc = st.columns(3)
        if today.height:
            t = today.row(0, named=True)
            a.metric(
                "Precision",
                f"{t['precision']:.0%}",
                help=f"{t['caught']:,} of {t['flagged']:,} flagged drives failed within 30 days",
            )
            b.metric(
                "Recall",
                f"{t['recall']:.0%}",
                help=f"{t['caught']:,} of the {t['failing']:,} drives that failed within 30 "
                "days were flagged",
            )
            cc.metric(
                "Better than random",
                f"{t['lift']:.0f}×",
                help="Precision divided by the share of all drives that failed: how much "
                "more often a flagged drive fails than a random one.",
            )
        flagged, caught = int(upto["flagged"].sum()), int(upto["caught"].sum())
        st.caption(
            f"Window so far ({upto.height} days): {caught:,} of {flagged:,} flagged "
            f"drive-days failed ({caught / flagged:.1%})."
            if flagged
            else ""
        )
        st.markdown("**The agent, outcomes known so far**")
        precision, cohort, recall, pending = c.agent_hit_rate(events, kpis, day)
        d, e, f = st.columns(3)
        d.metric(
            "Actions that were right",
            "—" if precision is None else f"{precision:.0%}",
            f"{cohort:,} actions ≥ 30 days old" if cohort else "known after 30 days",
            delta_color="off",
            help="Of the agent's cordon / migrate / drain actions taken at least 30 days "
            "ago (outcome fully known), the share on drives that failed within 30 days. "
            "Younger actions are left out: their false alarms are not known yet.",
        )
        e.metric(
            "Failures caught",
            "—" if recall is None else f"{recall:.0%}",
            help="Prevented failures ÷ all failures so far.",
        )
        f.metric(
            "Awaiting outcome",
            f"{pending:,}",
            help="Drives acted on that have neither failed nor passed 30 days yet.",
        )


def savings_explainer(events: pl.DataFrame, day: dt.date, costs: dict[str, Any]) -> None:
    """How the savings figure is built, with today's numbers in every term."""
    b = c.savings_breakdown(events, day, costs)
    with st.expander(f"How the savings are calculated: {c.money(b['savings'])} as of {day:%b %d}"):
        st.markdown(
            "The savings compare two ways of running the same fleet through the same failures:\n\n"
            "- **Replace on failure** (today's practice): every failure is an unplanned incident "
            "costing the *failure cost*.\n"
            "- **With the agent**: pay for every action it takes, false alarms included; a failure "
            "it got ahead of costs only the part the early move does not avoid, "
            "*(1 − share avoided) × failure cost*; a failure it missed costs the full "
            "failure cost.\n\n"
            "**Savings = cost replacing on failure − cost with the agent.** Costs are counted on "
            "the day they happen (an action when taken, a failure when it lands), so the curve "
            "dips first and pays back later."
        )
        f, p = b["failure_cost"], b["p_save"]
        rows = [
            ("Replace on failure", f"{b['failures']:,} failures × {c.money(f)}", b["reactive"]),
            (
                "With the agent: actions",
                " + ".join(
                    f"{n:,} {t} × {c.money(float(costs['action_cost'][t]))}"
                    for t, n in b["actions"].items()
                    if n
                ),
                sum(b["action_spend"].values()),
            ),
            (
                "With the agent: prevented failures",
                f"{b['prevented']:,} × (1 − {p:.0%}) × {c.money(f)}",
                b["residual"],
            ),
            (
                "With the agent: unplanned failures",
                f"{b['unplanned']:,} × {c.money(f)}",
                b["unplanned_cost"],
            ),
            ("With the agent: total", "", b["agent"]),
            ("**Net savings**", "", b["savings"]),
        ]
        st.dataframe(
            pl.DataFrame(
                {
                    "": [r[0].replace("**", "") for r in rows],
                    "how": [r[1] for r in rows],
                    "amount": [c.money(r[2]) for r in rows],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{b['false_alarms']:,} actions so far are confirmed false alarms (no failure within "
            "30 days). Their cost is already in the action spend, as is the cost of actions whose "
            "outcome is still pending. The counts come from the replay; the money comes from the "
            "assumptions in the sidebar (configs/demo.yaml), which are illustrative, not measured."
        )
