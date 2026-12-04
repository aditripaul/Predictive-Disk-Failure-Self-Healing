"""Q3 replay: plays back the recorded bundle (`make demo-q3-replay`) day by day.

Only the stage (clock, KPIs, map, feed, charts) sits in an auto-rerunning fragment,
so playback advances without reloading the page. Play / pause, previous / next step (the
story moments), speed and the spotlight are ordinary widgets above it."""

from __future__ import annotations

import datetime as dt
import time

import polars as pl
import streamlit as st

from src.dashboards.demo import components as c
from src.dashboards.demo import view

SPEEDS = {"1×": 1.0, "2×": 2.0, "4×": 4.0, "8×": 8.0}


@st.cache_resource(show_spinner="Loading the recorded replay…")
def get_bundle() -> c.Bundle:
    return c.load_bundle(view.BUNDLE_DIR)


@st.cache_resource
def get_layout(_bundle: c.Bundle) -> c.FleetLayout:
    m = _bundle.meta["map"]
    return c.fleet_layout(_bundle.drives, m["height"], m["width"], m["labels"])


@st.cache_resource
def risk_levels(_bundle: c.Bundle) -> pl.DataFrame:
    return c.risk_counts(_bundle.risk)


@st.cache_resource
def risk_by_day(_bundle: c.Bundle) -> dict:
    return {key[0]: frame for key, frame in _bundle.risk.partition_by("date", as_dict=True).items()}


view.page_chrome()
if not (view.BUNDLE_DIR / "meta.json").exists():
    st.error("No recorded replay found. Run `make demo-q3` (scores, then the replay) first.")
    st.stop()

bundle = get_bundle()
dates = bundle.dates
n_days = len(dates)
layout = get_layout(bundle)
risk = risk_by_day(bundle)
thresholds = bundle.meta["action_thresholds"]
# Story moments in date order; several can share a day (day one and the first guardrail stop),
# so the step buttons move moment by moment, not day by day.
tour = sorted(bundle.meta["tour"], key=lambda m: m["date"])
tour_day = [dates.index(dt.date.fromisoformat(m["date"])) for m in tour]

ss = st.session_state
ss.setdefault("day", 0)
ss.setdefault("playing", False)
ss.setdefault("stop_at", None)
ss.setdefault("moment", 0 if tour else None)  # the story moment the presenter stepped to
ss.setdefault("target_moment", None)  # the moment Next step is playing on to
ss.setdefault("speed", "2×")
ss.setdefault("show_summary", False)
ss.setdefault("frames", [])  # (day index, monotonic time) of the frames drawn lately

costs = view.cost_sidebar()
show_performance = view.show_model_performance()
timeline = c.costs_of(bundle.events, dates, costs)

with st.sidebar:
    st.markdown("### Story")
    captions = st.toggle("Show story captions", value=True)
    st.markdown("### Spotlight a drive")
    featured = {f"{s['drive_id']} — {s['reason']}": s for s in bundle.meta["spotlights"]}
    pick = st.selectbox("Featured drives", list(featured), label_visibility="collapsed")


@st.dialog("Drive spotlight", width="large")
def open_spotlight(drive_id: str, reason: str | None = None) -> None:
    series = bundle.spotlight.filter(pl.col("drive_id") == drive_id)
    view.spotlight(
        drive_id, bundle.events, bundle.drives, thresholds, dates, series=series, reason=reason
    )


@st.dialog("The quarter in review", width="large")
def quarter_summary() -> None:
    i = n_days - 1
    kpis = bundle.days.row(i, named=True)
    savings = float(timeline["savings"][i])
    caught = kpis["prevented"] / kpis["failures"] if kpis["failures"] else 0
    acted = sum(kpis[f"actions_{t}"] for t in ("cordon", "migrate", "drain"))
    st.markdown(
        f"#### {kpis['prevented']:,} of {kpis['failures']:,} real failures ({caught:.0%}) "
        "never became an incident"
    )
    st.caption(f"{dates[0]:%b %d} – {dates[-1]:%b %d %Y} · {len(dates)} days")
    with st.container(horizontal=True):
        st.metric("Net savings vs. reactive", c.money(savings), border=True)
        st.metric("Failures prevented", f"{kpis['prevented']:,}", border=True)
        st.metric(
            "Unplanned failures",
            f"{kpis['surprise'] + kpis['warned_failure']:,}",
            border=True,
        )
        st.metric("Average warning", f"{kpis['avg_lead_days'] or 0:.1f} days", border=True)
    with st.container(horizontal=True):
        st.metric("Protective actions", f"{acted:,}", border=True)
        st.metric("Human approvals", f"{kpis['reviews_approved']:,}", border=True)
        st.metric("False alarms", f"{kpis['false_alarm']:,}", border=True)
        st.metric(
            "Outcome pending",
            f"{kpis.get('outcome_pending', 0):,}",
            help="Actions in the last 30 days whose drive has not failed by the end of the data.",
            border=True,
        )
    st.markdown(
        f"The agent took **{acted:,}** protective actions with an average of "
        f"**{kpis['avg_lead_days'] or 0:.1f} days** of warning, asked a human "
        f"**{kpis['reviews_requested']:,}** times, and paid for **{kpis['false_alarm']:,}** false "
        f"alarms along the way ({kpis.get('outcome_pending', 0):,} recent actions still await "
        "their 30-day outcome). Net, under the assumptions in the sidebar, that is "
        f"**{c.money(savings)}** less than replacing drives after they fail."
    )
    st.caption(
        "Failures are real and land on their recorded dates; the agent's actions are simulated; "
        'costs are illustrative assumptions (sidebar). See "How the savings are calculated" '
        "under the charts."
    )


# --- controls ------------------------------------------------------------------------------


def _toggle_play() -> None:
    if ss.day >= n_days - 1:
        ss.day = 0
    ss.playing = not ss.playing
    ss.stop_at = None


def _current_moment() -> int | None:
    """The moment on screen, if the presenter stepped to one and is still on its day."""
    k = ss.moment
    return k if k is not None and k < len(tour) and tour_day[k] == ss.day else None


def _previous_stop() -> None:
    cur = _current_moment()
    earlier = [
        k
        for k in range(len(tour))
        if tour_day[k] < ss.day or (tour_day[k] == ss.day and cur is not None and k < cur)
    ]
    k = earlier[-1] if earlier else (0 if tour else None)
    ss.day = tour_day[k] if k is not None else 0
    ss.moment, ss.playing, ss.stop_at, ss.target_moment = k, False, None, None


def _next_stop() -> None:
    cur = _current_moment()
    later = [
        k
        for k in range(len(tour))
        if tour_day[k] > ss.day or (tour_day[k] == ss.day and cur is not None and k > cur)
    ]
    if not later:  # past the last moment: back to the start
        _restart()
        return
    k = later[0]
    if tour_day[k] == ss.day:  # another moment on the same day: just show it
        ss.moment, ss.playing, ss.stop_at = k, False, None
        return
    ss.stop_at, ss.target_moment, ss.playing = tour_day[k], k, True


def _restart() -> None:
    ss.day, ss.playing, ss.stop_at = 0, False, None
    ss.moment, ss.target_moment = (0 if tour else None), None


def _scrubbed() -> None:
    # At speed, a timer tick queued in the browser can still carry the slider at the frame
    # before last; it is an echo of playback, not the presenter dragging, so ignore it.
    now = time.monotonic()
    if any(f == ss.scrub and f != ss.day and now - t < 2.0 for f, t in ss.frames):
        return
    ss.day = ss.scrub
    ss.playing = False
    ss.stop_at = None


b1, b2, b3, b4, b5, b6 = st.columns([1.1, 1.3, 1.2, 1.1, 2.2, 4.1], vertical_alignment="center")
b1.button(
    "⏸ Pause" if ss.playing else "▶ Play", on_click=_toggle_play, type="primary", width="stretch"
)
b2.button(
    "⏮ Previous step",
    on_click=_previous_stop,
    width="stretch",
    help="Back to the previous story moment",
    disabled=ss.day == 0 and not ss.moment,
)
b3.button(
    "Next step ⏭",
    on_click=_next_stop,
    width="stretch",
    help="Play on to the next story moment",
)
b4.button("⟲ Restart", on_click=_restart, width="stretch")
b5.segmented_control("Speed", list(SPEEDS), key="speed", label_visibility="collapsed")
if b6.button("🔎 Open spotlight", help="Open the drive picked in the sidebar"):
    s = featured[pick]
    open_spotlight(s["drive_id"], s["reason"])

interval = 1.0 / SPEEDS.get(ss.speed or "2×", 2.0)

if ss.show_summary:  # playback just reached the last day
    ss.show_summary = False
    quarter_summary()


# --- the stage -------------------------------------------------------------------------------


@st.fragment(run_every=interval if ss.playing else None)
def stage() -> None:
    advanced = False
    if ss.playing:
        if ss.day < n_days - 1:
            ss.day += 1
            advanced = True
        if ss.day >= n_days - 1 or (ss.stop_at is not None and ss.day >= ss.stop_at):
            if ss.stop_at is not None and ss.day >= ss.stop_at:
                ss.moment = ss.target_moment
            ss.playing = False
            ss.stop_at = None
            ss.target_moment = None
            ss.show_summary = ss.day >= n_days - 1
            st.rerun()  # the whole page, so the timer stops and the buttons update
    i = ss.day
    ss.frames = [*ss.frames[-3:], (i, time.monotonic())]
    day = dates[i]
    day_events = bundle.events.filter(pl.col("date") == day)
    if advanced:
        for icon, text in c.toast_lines(day_events):
            st.toast(text, icon=icon)

    slot = view.header(
        "Self-healing storage: Q3 2026 replay",
        f"{bundle.meta['summary']['drives'] / 1000:.0f},000 drives · every failure real · "
        "every action the agent's own decision",
        day,
        i + 1,
        n_days,
    )
    ss.scrub = i
    slot.select_slider(
        "Day",
        options=list(range(n_days)),
        key="scrub",
        format_func=lambda k: f"{dates[k]:%b %d}",
        on_change=_scrubbed,
        label_visibility="collapsed",
    )

    if captions:
        # One fixed-height slot, so the page below never jumps when a caption comes or goes.
        shown = _current_moment()
        selected = tour[shown] if shown is not None else None
        st.markdown(c.story_slot_html(tour, day, selected=selected), unsafe_allow_html=True)

    kpis = bundle.days.row(i, named=True)
    prev = bundle.days.row(i - 1, named=True) if i else None
    savings = float(timeline["savings"][i])
    prev_savings = float(timeline["savings"][i - 1]) if i else 0.0
    view.kpi_row(kpis, prev, savings, prev_savings, costs)

    risk_today = risk.get(day, pl.DataFrame(schema={"drive_idx": pl.Int32, "bucket": pl.Int8}))
    view.fleet_and_feed(
        layout,
        bundle.states[i],
        risk_today,
        day_events,
        kpis,
        model=bundle.model,
        feed_height=c.MAP_HEIGHT + 30,
        # paused: the map becomes hoverable (each risky or eventful drive shows its score)
        hover=None
        if ss.playing
        else c.hover_points(bundle.drives, risk_today, day_events, bundle.states[i]),
    )
    view.charts(bundle.events, timeline, dates, day, risk_counts=risk_levels(bundle))
    savings_col, more_col = st.columns(2)
    with savings_col:
        view.savings_explainer(bundle.events, day, costs)
    with more_col:
        if i == n_days - 1:
            if st.button("📊 The quarter in review", type="primary", width="stretch"):
                quarter_summary()
        elif not ss.playing:
            explorer(i)
    if show_performance:
        view.performance_panel(bundle.events, kpis, day, dates)


def explorer(i: int) -> None:
    with st.expander("Every decision and outcome so far: click a row to open the drive"):
        shown = (
            bundle.events.filter((pl.col("date") <= dates[i]) & (pl.col("kind") != "warn"))
            .sort(["date", "kind"], descending=[True, False])
            .select(
                "date",
                "kind",
                "drive_id",
                "tier",
                "p_fail",
                "lead_days",
                "drive_model",
                "datacenter",
                "detail",
            )
        )
        picked = st.dataframe(
            shown,
            hide_index=True,
            height=320,
            on_select="rerun",
            selection_mode="single-row",
            key=f"events_{i}",
        )
        rows = picked.selection.rows if picked else []
        if rows:
            open_spotlight(shown["drive_id"][rows[0]])


stage()
view.footer(dates)
