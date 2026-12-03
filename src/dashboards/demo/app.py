"""The Q3 2026 replay demo (`make demo-q3-app`; docs/demo_q3_replay.md).

Three pages: the recorded replay (the presentation), the live agent (step it yourself,
approve what the guardrails stop), and under the hood (model quality, guardrails, caveats).
Run from the repository root so the relative data paths resolve.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.resource_limits import apply_memory_limit_from_config

apply_memory_limit_from_config()

st.set_page_config(
    page_title="Self-healing storage · Q3 2026 replay",
    page_icon=":material/storage:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pages = Path(__file__).parent / "pages"
st.navigation(
    [
        st.Page(
            pages / "replay.py", title="Q3 replay", icon=":material/play_circle:", default=True
        ),
        st.Page(pages / "live.py", title="Live agent", icon=":material/smart_toy:"),
        st.Page(pages / "under_the_hood.py", title="Under the hood", icon=":material/insights:"),
    ],
    position="top",
).run()
