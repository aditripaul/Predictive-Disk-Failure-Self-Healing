"""Pure functions of the replay demo app (src/dashboards/demo/components.py), and the
three pages rendered by Streamlit's AppTest on a tiny recorded bundle."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.dashboards.demo import components as c
from src.simulator.replay import STATE_CODES
from tests import replay_fixtures as fx

PAGES = Path(__file__).resolve().parents[2] / "src" / "dashboards" / "demo" / "pages"


@pytest.fixture
def bundle_dir(tmp_path):
    from pipelines.replay_quarter import record

    data = fx.replay_data(tmp_path)
    out = tmp_path / "bundle"
    record(data, fx.settings(), fx.DEMO_CONFIG, data.scores_dir, out)
    pit = {
        "thresholds": fx.THRESHOLDS,
        "dates": [str(fx.day(k)) for k in range(5)],
        "pooled": {"base_rate": 0.01, "tiers": {}, "ci": {}},
        "per_date": [
            {
                "date": str(fx.day(k)),
                "alive": 9,
                "failing": 1,
                **{
                    t: {"flagged": 2, "caught": 1, "precision": 0.5, "recall": 1.0, "lift": 50.0}
                    for t in fx.THRESHOLDS
                },
            }
            for k in range(5)
        ],
    }
    (out / "pit.json").write_text(json.dumps(pit))
    return out


def test_bundle_round_trips(bundle_dir):
    b = c.load_bundle(bundle_dir)
    assert len(b.dates) == 5
    assert b.states.shape == (5, b.drives.height)
    assert b.meta["summary"]["prevented"] == 1
    assert {s["drive_id"] for s in b.meta["spotlights"]} >= {"A"}
    assert "/home/" not in (bundle_dir / "meta.json").read_text()  # abs-path-ok


def test_fleet_raster_paints_each_drive_its_state_colour(bundle_dir):
    b = c.load_bundle(bundle_dir)
    m = b.meta["map"]
    layout = c.fleet_layout(b.drives, m["height"], m["width"], m["labels"])
    states = np.zeros(b.drives.height, dtype=np.int8)
    a = int(b.drives.filter(pl.col("drive_id") == "A")["drive_idx"].item())
    states[a] = STATE_CODES["prevented"]
    image = np.asarray(c.render_fleet(layout, states))
    assert image.shape == (
        (m["height"] + c.HEADER) * c.SCALE,
        (m["width"] + c.GUTTER) * c.SCALE,
        3,
    )
    y = (int(layout.rows[a]) + c.HEADER) * c.SCALE
    x = (int(layout.cols[a]) + c.GUTTER) * c.SCALE
    assert tuple(image[y, x]) == c._rgb(c.GOOD)


def test_savings_tooltip_shows_unit_values_and_matches_the_card(bundle_dir):
    b = c.load_bundle(bundle_dir)
    costs = fx.DEMO_CONFIG["costs"]
    timeline = c.costs_of(b.events, b.dates, costs)
    kpis = b.days.row(-1, named=True)
    card = next(
        k
        for k in c.kpi_values(kpis, None, float(timeline["savings"][-1]), 0.0, costs)
        if k["label"] == "Net savings vs. reactive"
    )
    assert r"\$4,000" in card["help"] and "90%" in card["help"] and r"\$3,600" in card["help"]
    assert r"cordon \$60" in card["help"]
    net = c.savings_breakdown(b.events, b.dates[-1], costs)["savings"]
    assert f"= **\\${net:,.0f}**" in card["help"]
    # every dollar sign is escaped, or Streamlit renders the text between two as maths
    assert "$" not in card["help"].replace(r"\$", "")


def test_drive_counts_read_as_drives():
    assert c.drive_count(116_102) == "116k drives"
    assert c.drive_count(432) == "432 drives"
    assert c.drive_count(1) == "1 drive"


def test_savings_breakdown_matches_the_cost_timeline(bundle_dir):
    b = c.load_bundle(bundle_dir)
    costs = fx.DEMO_CONFIG["costs"]
    timeline = c.costs_of(b.events, b.dates, costs)
    for i, d in enumerate(b.dates):
        parts = c.savings_breakdown(b.events, d, costs)
        assert parts["savings"] == pytest.approx(timeline["savings"][i])
        assert parts["agent"] == pytest.approx(
            sum(parts["action_spend"].values()) + parts["residual"] + parts["unplanned_cost"]
        )


def test_feed_puts_outcomes_first_and_folds_watches():
    events = pl.DataFrame(
        {
            "date": [dt.date(2026, 7, 17)] * 3,
            "kind": ["warn", "cordon", "prevented"],
            "drive_id": ["W", "C", "P"],
            "p_fail": [0.6, 0.8, None],
            "lead_days": [None, None, 4],
            "detail": ["", "", "data already moved off"],
            "drive_model": ["M"] * 3,
            "capacity_gb": [16000.0] * 3,
            "datacenter": ["phx1"] * 3,
            "vault": ["1000"] * 3,
            "pod": [1] * 3,
        }
    )
    items, warns = c.feed_items(events)
    assert warns == 1
    assert [i["drive"] for i in items] == ["P", "C"]
    assert "4 days of warning" in items[0]["meta"]
    assert "16 TB" in items[0]["meta"]


def test_agent_precision_waits_for_a_full_outcome_window():
    events = pl.DataFrame(
        {
            "date": [
                dt.date(2026, 7, 1),
                dt.date(2026, 7, 1),
                dt.date(2026, 7, 20),
                dt.date(2026, 7, 5),
            ],
            "kind": ["cordon", "cordon", "cordon", "prevented"],
            "drive_id": ["X", "Y", "Z", "X"],
        }
    )
    kpis = {"prevented": 1, "failures": 2, "false_alarm": 0, "in_service_acted": 2}
    precision, cohort, recall, pending = c.agent_hit_rate(events, kpis, dt.date(2026, 7, 31))
    assert (precision, cohort) == (0.5, 2)  # Z is younger than 30 days: left out
    assert recall == 0.5 and pending == 2
    assert c.agent_hit_rate(events, kpis, dt.date(2026, 7, 10))[:2] == (None, 0)


def test_story_slot_holds_a_moment_then_names_the_next_one():
    tour = [
        {"date": "2026-07-01", "title": "Day one", "text": "hello"},
        {"date": "2026-07-09", "title": "Backlog cleared", "text": "done"},
        {"date": "2026-07-20", "title": "The quarter in review", "text": ""},
    ]
    assert "Day one" in c.story_slot_html(tour, dt.date(2026, 7, 4))
    later = c.story_slot_html(tour, dt.date(2026, 7, 5))
    assert "Next: Backlog cleared" in later and "Jul 09" in later
    assert "The quarter in review" in c.story_slot_html(tour, dt.date(2026, 7, 20))
    assert all('class="story-slot"' in c.story_slot_html(tour, dt.date(2026, 7, d)) for d in (1, 5))


def test_pit_daily_reads_every_tier():
    pit = {
        "per_date": [
            {
                "date": "2026-07-17",
                "alive": 10,
                "failing": 2,
                "cordon": {
                    "flagged": 4,
                    "caught": 1,
                    "precision": 0.25,
                    "recall": 0.5,
                    "lift": 1.25,
                },
            }
        ]
    }
    daily = c.pit_daily(pit)
    assert daily.height == 1 and daily["tier"][0] == "cordon"
    assert c.pit_daily({}).is_empty()


@pytest.mark.parametrize("page", ["replay.py", "under_the_hood.py", "live.py"])
def test_pages_render_without_errors(bundle_dir, page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_BUNDLE_DIR", str(bundle_dir))
    monkeypatch.setenv("DEMO_SCORES_DIR", str(bundle_dir.parent / "scores"))
    at = AppTest.from_file(str(PAGES / page), default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    if page == "replay.py":
        assert at.metric[0].label == "Failures prevented"
        at.session_state.day = 4
        at.run()
        assert not at.exception
        assert at.metric[0].value == "1"
        # reaching the last day by playback opens the quarter summary in a dialog
        at.session_state.show_summary = True
        at.run()
        assert not at.exception, [e.message for e in at.exception]
        assert "Net savings vs. reactive" in [m.label for m in at.metric]
        # previous step jumps back to the story moment before the current day, paused
        prev = next(b for b in at.button if b.label == "⏮ Previous step")
        prev.click().run()
        assert not at.exception
        assert at.session_state.day < 4 and not at.session_state.playing
        labels = [b.label for b in at.button]
        assert "Next step ⏭" in labels and "⏭ Next story moment" not in labels


@pytest.mark.parametrize("flag", [None, "1"])
def test_precision_recall_is_hidden_unless_the_flag_is_on(bundle_dir, flag, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_BUNDLE_DIR", str(bundle_dir))
    monkeypatch.setenv("DEMO_SCORES_DIR", str(bundle_dir.parent / "scores"))
    if flag is None:
        monkeypatch.delenv("DEMO_SHOW_MODEL_PERFORMANCE", raising=False)
    else:
        monkeypatch.setenv("DEMO_SHOW_MODEL_PERFORMANCE", flag)
    at = AppTest.from_file(str(PAGES / "under_the_hood.py"), default_timeout=60).run()
    assert not at.exception
    toggle = next(t for t in at.toggle if t.label == "Show precision / recall")
    assert toggle.value == (flag is not None)
    shown = any("precision" in str(d.value.columns.tolist()) for d in at.dataframe)
    assert not shown or flag is not None


def test_steps_move_moment_by_moment_even_on_one_day(bundle_dir, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_BUNDLE_DIR", str(bundle_dir))
    monkeypatch.setenv("DEMO_SCORES_DIR", str(bundle_dir.parent / "scores"))
    at = AppTest.from_file(str(PAGES / "replay.py"), default_timeout=60).run()

    def click(label):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception, [e.message for e in at.exception]

    def caption():
        return " ".join(m.value for m in at.markdown if "story-slot" in m.value)

    # the fixture has three moments on its first day: each is its own step
    assert at.session_state.moment == 0 and "Day one" in caption()
    click("Next step ⏭")
    assert (at.session_state.day, at.session_state.moment) == (0, 1)
    assert "Guardrails keep a human in the loop" in caption()
    click("Next step ⏭")
    assert (at.session_state.day, at.session_state.moment) == (0, 2)
    click("⏮ Previous step")
    assert at.session_state.moment == 1 and not at.session_state.playing
    click("Next step ⏭")
    click("Next step ⏭")  # the next moment is on a later day: play on to it
    assert at.session_state.playing and at.session_state.target_moment == 3


def test_footer_names_the_replay_window():
    html = c.footer_html(dt.date(2026, 7, 1), dt.date(2026, 9, 30))
    assert "Jul 01 – Sep 30 2026" in html and "pending" in html


MODEL = {
    "name": "Stacked two-stage scorer",
    "folder": "stack_test",
    "horizon_days": 30,
    "windows": {
        "train_start": "2026-01-01",
        "train_end": "2026-04-20",
        "validation_start": "2026-05-21",
        "validation_end": "2026-06-16",
    },
    "features": 246,
    "stage1": {"kind": "LightGBM", "trees": 396, "candidate_threshold": 0.13},
    "stage2": [
        {"kind": "lightgbm", "weight": 0.6, "trees": 142},
        {"kind": "cox", "weight": 0.4, "trees": 272},
    ],
    "tiers": {"warn": 0.914, "cordon": 0.965, "migrate": 0.984, "drain": 0.995},
    "top_features": [
        {"name": "active_defect_total", "share": 0.44},
        {"name": "reallocated_sector_count_30d_positive_count", "share": 0.02},
    ],
}


@pytest.mark.parametrize(
    ("raw", "readable"),
    [
        ("active_defect_total", "Active defects"),
        ("active_defect_velocity_30d", "Active defects · rate of rise, 30 days"),
        ("reallocated_sector_count_30d_max", "Reallocated sectors · 30-day maximum"),
        (
            "reallocated_sector_count_30d_positive_count",
            "Reallocated sectors · days above zero in 30",
        ),
        (
            "current_pending_sector_count_days_since_last_increase",
            "Pending sectors · days since it last rose",
        ),
        ("active_defect_acceleration_7d_vs_30d", "Active defects · acceleration, 7 vs 30 days"),
        ("some_unknown_column", "Some unknown column"),
    ],
)
def test_feature_names_read_as_words(raw, readable):
    assert c.humanize_feature(raw) == readable


def test_model_card_and_feature_bars_say_what_the_model_is():
    card = c.model_card_html(MODEL)
    assert "within 30 days" in card and "Jan 01 – Apr 20 2026" in card
    assert "396 trees" in card and "Cox survival (272 trees, 40%)" in card
    assert "Drain ≥ 0.995" in card
    bars = c.features_html(MODEL)
    assert "Active defects" in bars and "44%" in bars and "width:100.0%" in bars


def test_risk_counts_per_day_and_level():
    risk = pl.DataFrame(
        {
            "date": [dt.date(2026, 7, 1)] * 3 + [dt.date(2026, 7, 2)],
            "drive_idx": [1, 2, 3, 1],
            "bucket": [1, 1, 4, 2],
        },
        schema_overrides={"bucket": pl.Int8},
    )
    counts = c.risk_counts(risk)
    assert counts.rows() == [
        (dt.date(2026, 7, 1), 1, 2),
        (dt.date(2026, 7, 1), 4, 1),
        (dt.date(2026, 7, 2), 2, 1),
    ]


def test_replay_page_shows_the_model_panel_when_the_recording_has_one(bundle_dir, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    (bundle_dir / "model.json").write_text(json.dumps(MODEL))
    from src.dashboards.demo import view

    # view reads DEMO_BUNDLE_DIR once, at import, and the page caches the recording it
    # loaded, so point both at this test's recording
    monkeypatch.setattr(view, "BUNDLE_DIR", bundle_dir)
    st.cache_resource.clear()
    monkeypatch.setenv("DEMO_BUNDLE_DIR", str(bundle_dir))
    monkeypatch.setenv("DEMO_SCORES_DIR", str(bundle_dir.parent / "scores"))
    at = AppTest.from_file(str(PAGES / "replay.py"), default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Stacked two-stage scorer" in text and "What it looks at most" in text
    assert "Risk the model sees" in text


def test_hover_points_cover_risky_and_eventful_drives_with_their_scores(bundle_dir):
    b = c.load_bundle(bundle_dir)
    day = b.dates[0]
    risk_today = b.risk.filter(pl.col("date") == day).drop("date")
    events_today = b.events.filter(pl.col("date") == day)
    pts = c.hover_points(b.drives, risk_today, events_today, b.states[0])
    risky = set(b.drives.join(risk_today, on="drive_idx")["drive_id"])
    eventful = set(events_today["drive_id"].drop_nulls())
    assert set(pts["drive"]) == risky | eventful
    a = pts.filter(pl.col("drive").is_in(list(risky))).row(0, named=True)
    assert a["score"] != "not scored today" and a["level"] in c.RISK_LEVELS.values()
    # positions are the rendered map's pixel centres
    row = b.drives.filter(pl.col("drive_id") == a["drive"]).row(0, named=True)
    assert a["x"] == (row["col"] + c.GUTTER) * c.SCALE + c.SCALE / 2
    assert a["y"] == (row["row"] + c.HEADER) * c.SCALE + c.SCALE / 2


def test_fleet_hover_chart_puts_the_map_behind_hover_targets(bundle_dir):
    b = c.load_bundle(bundle_dir)
    m = b.meta["map"]
    layout = c.fleet_layout(b.drives, m["height"], m["width"], m["labels"])
    image = c.render_fleet(layout, b.states[0])
    pts = c.hover_points(
        b.drives,
        b.risk.filter(pl.col("date") == b.dates[0]).drop("date"),
        b.events.head(0),
        b.states[0],
    )
    spec = c.fleet_hover_chart(image, pts).to_dict()
    background, targets = spec["layer"]
    assert background["mark"]["type"] == "image" and background["mark"]["tooltip"] is None
    assert background["encoding"]["x"]["scale"]["domain"] == [0, image.size[0]]
    assert [t["title"] for t in targets["encoding"]["tooltip"]][3] == "risk score"
