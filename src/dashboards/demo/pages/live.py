"""Live agent: the real replay engine stepped one simulated day per click.

Nothing here is pre-recorded: each click scores nothing new (the daily scores are
cached) but runs the MAPE-K graph, the guardrails and the fleet simulator for that day.
Actions a guardrail stops wait for the person at the keyboard: approving one resumes
the paused LangGraph thread and the action executes against the simulated fleet."""

from __future__ import annotations

import datetime as dt
import time

import polars as pl
import streamlit as st

from src.dashboards.demo import components as c
from src.dashboards.demo import view
from src.models.access_log import record_test_access
from src.simulator.replay import ReplayEngine, events_frame, kpis_frame
from src.simulator.replay_data import build_replay_data, settings_from_config


@st.cache_resource(show_spinner="Loading the fleet: 358k drives, topology and scores…")
def replay_data():
    config = view.demo_config()
    settings = settings_from_config(config)
    return build_replay_data(config, view.SCORES_DIR, settings)


@st.cache_resource
def layout_for(_data) -> c.FleetLayout:
    return c.fleet_layout(_data.drives, _data.map_height, _data.map_width, _data.dc_labels)


view.page_chrome()
ss = st.session_state
costs = view.cost_sidebar()
show_performance = view.show_model_performance()

with st.sidebar:
    st.markdown("### Live run")
    capacity = st.slider(
        "Actions the team can take per day",
        20,
        400,
        int(view.demo_config()["replay"]["actions_per_day"]),
        step=10,
        help="Cordon / migrate / drain actions per day. Takes effect on a new run.",
    )


def _start() -> None:
    old = ss.get("engine")
    if old is not None:
        old.close()
    config = view.demo_config()
    settings = settings_from_config(config, actions_per_day=capacity, review_policy="manual")
    record_test_access(
        variant="demo_replay_live",
        purpose="Q3 replay demo, live page: the agent stepped day by day on the test window",
        extra={"scorer": config["replay"]["scorer"], "actions_per_day": capacity},
    )
    ss.engine = ReplayEngine(replay_data(), settings)
    ss.live_log = []


def _step(n: int) -> None:
    engine: ReplayEngine = ss.engine
    for _ in range(n):
        if engine.done:
            break
        started = time.monotonic()
        result = engine.step()
        ss.live_log.append((result, time.monotonic() - started))


def _decide(review_id: str, approved: bool) -> None:
    ss.engine.decide_review(
        review_id,
        approved=approved,
        operator_id=ss.get("operator", "you"),
        reason_code="manual_approve" if approved else "manual_reject",
    )


def _decide_all(approved: bool) -> None:
    for r in ss.engine.pending_reviews():
        _decide(r["review_id"], approved)


if not view.SCORES_DIR.exists():
    st.error("The daily score cache is missing. Run `make demo-q3-scores` first.")
    st.stop()

engine: ReplayEngine | None = ss.get("engine")
if engine is None:
    st.markdown(
        '<div class="hero-title">Live agent</div><div class="hero-sub">Run the self-healing '
        "agent yourself, one day at a time. You are the operator: when a guardrail stops "
        "an action, you approve or decline it.</div>",
        unsafe_allow_html=True,
    )
    st.button("▶ Start a live run", type="primary", on_click=_start)
    view.footer()
    st.stop()

dates = engine.dates
day_no = len(engine.history)
c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 5], vertical_alignment="center")
c1.button(
    "▶ Run next day",
    type="primary",
    on_click=_step,
    args=(1,),
    disabled=engine.done,
    width="stretch",
)
c2.button("⏩ Run 7 days", on_click=_step, args=(7,), disabled=engine.done, width="stretch")
c3.button("⟲ New run", on_click=_start, width="stretch")

if not engine.history:
    view.header(
        "Live agent", "Ready. Press “Run next day” to start the clock.", dates[0], 0, len(dates)
    )
    view.footer()
    st.stop()

last, seconds = ss.live_log[-1]
day = last.date
events = events_frame(engine.history)
days = kpis_frame(engine.history)
timeline = c.costs_of(events, dates, costs)
k = last.kpis

view.header(
    "Live agent",
    "The real MAPE-K graph, guardrails and fleet simulator, run as you "
    "watch. Approve or decline what the guardrails stop.",
    day,
    day_no,
    len(dates),
)

today = events.filter(pl.col("date") == day)
counts = dict(today.group_by("kind").len().iter_rows()) if today.height else {}
acted = sum(counts.get(t, 0) for t in ("cordon", "migrate", "drain"))
with st.status(
    f"Day {day_no} ({day:%b %d}) ran in {seconds:.1f} s", state="complete", expanded=False
):
    st.markdown(
        f"- **Monitor**: {k['fleet']:,} drives reported telemetry\n"
        f"- **Analyze**: the model put {k['above']:,} above the watch line\n"
        f"- **Plan**: {counts.get('warn', 0):,} new watches, "
        f"{acted + counts.get('review_requested', 0):,} "
        f"protective actions proposed, {k['deferred']:,} queued for tomorrow (capacity)\n"
        f"- **Guardrails**: {counts.get('review_requested', 0):,} stopped for a human decision\n"
        f"- **Execute**: {acted:,} executed on the simulated fleet\n"
        f"- **Validate**: data integrity, service continuity and quorum checked after each action\n"
        f"- **Outcomes**: {counts.get('prevented', 0)} prevented, "
        f"{counts.get('surprise', 0) + counts.get('warned_failure', 0)} unplanned failures"
    )

prev = days.row(-2, named=True) if days.height > 1 else None
i = dates.index(day)
view.kpi_row(
    k,
    prev,
    float(timeline["savings"][i]),
    float(timeline["savings"][i - 1]) if i else 0.0,
    costs,
)

pending = engine.pending_reviews()
if pending:
    with st.container(border=True):
        h1, h2, h3 = st.columns([4, 1, 1], vertical_alignment="center")
        h1.markdown(
            f"**✋ {len(pending)} action(s) waiting for your decision.** "
            "A guardrail stopped each one; approving resumes the agent and runs it."
        )
        h2.button("Approve all", on_click=_decide_all, args=(True,), width="stretch")
        h3.button("Decline all", on_click=_decide_all, args=(False,), width="stretch")
        for r in pending[:6]:
            a, b, cc, d = st.columns([5, 2, 1, 1], vertical_alignment="center")
            cap = f"{r['capacity_gb'] / 1000:.0f} TB" if r.get("capacity_gb") else ""
            a.markdown(
                f"**{r['tier'].capitalize()}** `{r['drive_id']}` · {r.get('drive_model') or ''} "
                f"{cap} · {r.get('datacenter') or ''} · risk {r['p_fail']:.3f}"
            )
            b.caption("stopped by " + ", ".join(r["rules"]))
            cc.button(
                "Approve",
                key=f"ok_{r['review_id']}",
                on_click=_decide,
                args=(r["review_id"], True),
                width="stretch",
            )
            d.button(
                "Decline",
                key=f"no_{r['review_id']}",
                on_click=_decide,
                args=(r["review_id"], False),
                width="stretch",
            )
        if len(pending) > 6:
            st.caption(f"…and {len(pending) - 6} more.")

view.fleet_and_feed(layout_for(engine.data), engine.states, last.risk, today, k)
view.charts(events, timeline, dates, day)
view.savings_explainer(events, day, costs)
if show_performance:
    view.performance_panel(events, k, day, dates)

if engine.done:
    st.success(f"Run complete: {dt.date.isoformat(dates[0])} to {dates[-1].isoformat()}.")
view.footer(engine.dates)
