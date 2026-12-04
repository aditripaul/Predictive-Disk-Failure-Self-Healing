# The Q3 2026 replay demo

A visual, day-by-day replay of the predictive model and the self-healing agent on real
Backblaze telemetry over the whole of Q3 2026, 1 July to 30 September. Under the chronological
split (`configs/model.yaml` `splits`), 1–16 July is the embargo gap after validation and
17 July – 31 August is the test split; the model was trained on none of the quarter. The data
ends on 30 September, so an action taken in September has no complete 30-day outcome yet (see
"The end of the quarter" below). It is a Streamlit app with three pages:

| Page | What it shows | Use it for |
|---|---|---|
| **Q3 replay** | The recorded replay played back on one screen: a simulated-date clock, KPIs, a fleet map of every drive (hover a drive for its score when paused), the model panel, the agent's decisions as they happen, cost, failure and model-risk charts, story captions, drive spotlights, a closing summary, and (behind a flag) the model's daily precision and recall | The presentation |
| **Live agent** | The same engine stepped one day per click, with you as the operator approving or declining what the guardrails stop | Showing it really runs |
| **Under the hood** | The replay in numbers, model quality (behind the flag), the guardrail rules, the caveats | Questions afterwards |

Every failure in the replay is real: a drive fails on the day Backblaze recorded it failing.
Every action is the agent's own decision, made by the real MAPE-K graph and guardrails
(`src/agent/graph.py`, `src/guardrails/`) on that day's model scores. What is simulated is
the execution: no real drive was cordoned.

To present it, see [How to give the replay demo](#how-to-give-the-replay-demo).

## Running it

```bash
make demo-q3        # once: daily scores (a few minutes) and the recorded replay (~1 minute)
make demo-q3-app    # opens the app, by default on http://localhost:8501
```

| Step | Command | Writes |
|---|---|---|
| Daily scores | `make demo-q3-scores` | `data/tmp/demo_q3/daily_scores/` (`pipelines/score_replay_days.py`: one parquet per day, 1 July – 30 September, every reporting drive's score, SMART counters and 30-day label where known), `data/demo/q3_replay/pit.json` (`pipelines/run_point_in_time.py`: the model's daily precision and recall, 1 July – 31 August, the days whose 30-day outcome is observable) |
| Replay | `make demo-q3-replay` (`ARGS="--overwrite"` to redo it) | `data/demo/q3_replay/` (`meta.json`, `days.parquet`, `events.parquet`, `drives.parquet`, `states.npy`, `risk.parquet` (each drive-day above the watch line, its risk level and score), `spotlight.parquet`, `model.json` (the scorer's description for the model panel)) |
| Model card only | `uv run python pipelines/replay_quarter.py --model-card-only` | `data/demo/q3_replay/model.json` alone: no replay run, no data scored, no test-access line |
| App | `make demo-q3-app` | nothing |

The scorer is the frozen seed-0 stack (`frozen_runs/stack_chrono_h30_seed0`), trained and
calibrated on data before the window. Settings are in `configs/demo.yaml`: the window, the
daily action capacity, what the simulated operator does with a review, the cost
assumptions, and the precision / recall flag.

Two scoring steps, because they answer different questions. The replay needs the fleet as the
agent saw it each day, outcome known or not, so `score_replay_days.py` scores every reporting
drive. The point-in-time run keeps only drives whose 30-day outcome is observable, so it refuses
September and is used only for the model-performance panel.

**Precision / recall is off by default.** The model-performance panel (replay and live pages)
and the precision table on Under the hood are hidden unless `ui.show_model_performance: true`
in `configs/demo.yaml`, or the app is started with `DEMO_SHOW_MODEL_PERFORMANCE=1`
(`0` forces it off). The presenter can also switch it on during the demo with the sidebar
toggle "Show precision / recall".

**Test-window access.** The scores step adds two lines to `data/audit/test_access_log.jsonl` (the daily scores and the point-in-time run).
Each replay run, and each "Start a live run" on the live page, adds one more. The test window
has been looked at many times before (runbook 1.4), so the replay **demonstrates** the system
and is not new evidence about the model. The first Q4 2026 data is the clean test.

## How the replay works

`src/simulator/replay.py` (`ReplayEngine`) moves a clock one day at a time. Each day:

1. **Housekeeping.** A drain started the day before finishes, freeing the one concurrent-drain
   slot (`HARD_MAX_DRAINS`). Actions waiting for a person are decided: the recorded replay's
   simulated operator approves them at the start of the next day (`review_policy`); on the
   live page you decide.
2. **Real failures land.** Every drive whose recorded failure date is today fails. Its outcome
   depends on what the agent had done first:
   - **prevented**: the agent had already cordoned, migrated or drained it, so the data was
     safe and the swap is planned. The *warning* (lead time) is the days between the action
     and the failure.
   - **failed after a warning**: the drive was put on watch but never reached an action tier.
   - **unplanned**: the agent had not flagged it at all.
3. **False alarms resolve.** An action on a drive that has not failed within 30 days (the
   model's horizon) becomes a false alarm. If the drive fails later, its spotlight says so.
4. **The agent decides.** That day's scores form the pool: drives at or above the watch line
   that are still serving and have not been acted on. The agent decides them one per cycle,
   highest score first, through the real graph and guardrails. At most `actions_per_day`
   (120, the guardrail rate limit of 5 an hour over 24 hours) cordon, migrate or drain actions
   are taken a day. Higher-risk drives beyond that wait for the next day. On day one the agent
   meets 2,028 drives above the watch line, defers 652 of them, and clears the backlog by
   9 July.

The fleet map uses Backblaze's own layout from the raw daily files (dropped at ingest):
datacenter, then vault (20 storage pods), then pod (60 slots). A replication group is the
"tome": one drive in the same slot of each of a vault's 20 pods, 17 of which must stay
healthy (`src/simulator/topology.py`). The quorum and last-node guardrails check against it.

Feature maturity is computed as of each day. The metadata's own column is assigned from the
dataset's last date and would mark every drive that later failed as decommissioned
(runbook 4.7).

## How the savings are calculated

The savings figure compares two ways of running **the same fleet through the same failures**:

- **Replace on failure**, today's practice: every failure is an unplanned incident.
- **With the agent**: pay for every action the agent takes, including false alarms and actions
  whose outcome is not known yet. A failure the agent got ahead of costs only the part that
  moving the data early does not avoid. A failure it missed costs the same as without it.

With

| Symbol | Meaning | Default (`configs/demo.yaml` `costs`) |
|---|---|---|
| F | cost of one unplanned failure: emergency swap, rebuild with reduced redundancy, on-call time | $4,000 |
| s | share of F avoided when the data was moved off first | 0.9 |
| c(t) | cost of one action of tier t | watch $5, cordon $60, migrate $180, drain $250 |
| N | failures in the window | |
| P | failures prevented | |
| U | unplanned failures (no warning, or a warning that never became an action); N = P + U | |
| n(t) | actions of tier t taken | |

the two costs are

```
cost replacing on failure = N × F
cost with the agent       = Σ n(t) × c(t)  +  P × (1 − s) × F  +  U × F
savings                   = N × F − cost with the agent
                          = P × s × F − Σ n(t) × c(t)
```

So the agent earns `s × F` for each failure it prevents and pays for every action it takes.
This is the value rule the project already uses to set cost-based tiers
(`src/models/threshold.py` `cost_ratios_from_costs`): acting on a drive that then fails is
worth `s × F − c(t)`, and acting on one that does not fail costs `c(t)`.

Costs are counted **on the day they happen**: an action when it is taken, a failure when it
lands. The savings curve therefore starts negative (day one: 120 actions and 1,164 watches
paid for, nothing prevented yet, −$19k), bottoms out at about −$56k on 3 July while the
day-one backlog is worked through, turns positive on 8 July and keeps widening as the
failures the agent got ahead of arrive.

**The whole quarter at the default assumptions** (`data/demo/q3_replay`, 1 July to 30 September):

| Term | Calculation | Amount |
|---|---|---|
| Replace on failure | 1,003 failures × $4,000 | $4,012,000 |
| With the agent: actions | 5,547 watch × $5 + 3,356 cordon × $60 + 513 migrate × $180 + 116 drain × $250 | $350,435 |
| With the agent: prevented failures | 421 × (1 − 0.9) × $4,000 | $168,400 |
| With the agent: unplanned failures | 582 × $4,000 | $2,328,000 |
| With the agent: total | | $2,846,835 |
| **Net savings** | $4,012,000 − $2,846,835 | **$1,165,165** |

The same, written the short way: 421 × 0.9 × $4,000 − $350,435 = $1,165,165.

What it rests on:

- **The counts are measured and the money is assumed.** Prevented, unplanned, the action
  counts and the 2,747 false alarms come from the replay. F, s and c(t) are illustrative: the
  project has no measured costs (`configs/model.yaml` `threshold.cost_model` is null). The
  app's sidebar changes them, and every figure updates.
- **Break-even.** At these action costs the agent pays for itself whenever an unplanned
  failure costs more than $350,435 / (421 × 0.9) ≈ **$925**. Below that, the false alarms
  cost more than the prevented failures save.
- **False alarms are paid for in full.** 2,747 actions saw no failure within 30 days. Each
  one's action cost is in the agent's column. 127 of those drives did fail later in the
  quarter, after the 30 days; they get no credit.
- **Prevented means the data was safe, not that the drive survived.** The drive is still
  replaced. What is saved is the share s of the incident cost: no emergency, no rebuild on
  reduced redundancy.
- **The end of the quarter: outcome pending.** The data ends on 30 September, so an action
  taken after 31 August whose drive has not failed by then has no complete 30-day outcome.
  Those 817 actions are counted as **outcome pending** on the last day: their cost is paid,
  but they are neither prevented failures nor false alarms (`ReplayEngine.finalize`,
  `outcome_known_until` in `src/simulator/replay_data.py`). Calling them false alarms would
  understate the agent; calling them hits would overstate it. Some of them would turn into
  prevented failures in October, so the savings figure is, if anything, conservative.

In the app, the "How the savings are calculated" panel under the charts shows this table for
the day the replay is on, with the costs set in the sidebar.

## How model performance is shown

With the flag on (see "Running it"), the replay page has a "Model performance, day by day"
panel. It updates as the replay plays, and stops at 31 August, the last day with an
observable 30-day outcome; after that it says so instead of showing a figure.

- **The model, each day** (from `pit.json`, `src/agent/point_in_time.py`). On each day, every
  drive the model scores at or above a tier's line is checked against what really happened in
  the next 30 days. **Precision** is the share of flagged drives that failed. **Recall** is the
  share of failing drives that were flagged. **Better than random** is precision divided by the
  base rate. Pick the tier with the Watch / Cordon / Migrate / Drain control. Pooled over
  1 July – 31 August: watch 7.2% precision and 49% recall, cordon 13% and 36%, migrate 21% and
  25%, drain 34% and 13%.
- **The agent, outcomes known so far.**
  - **Actions that were right**: of the actions taken at least 30 days earlier (outcome fully
    known), the share on drives that failed within 30 days. Younger actions are left out,
    because a prevented failure is known the day it happens but a false alarm only after 30
    days, so including them would overstate the figure. It first appears on 31 July, at 35%
    on day one's 120 highest-risk drives, and settles at 12% by 30 September.
  - **Failures caught**: prevented divided by all failures so far, 42% over the quarter.
  - **Awaiting outcome**: drives acted on that have neither failed nor passed 30 days; on
    the last day, the 817 outcome-pending actions.

The model's figures are per drive-day on a fixed tier; the agent's are per action, after
capacity, guardrails and one action per drive. The two are close but not the same measure.

## The replay controls

| Control | What it does |
|---|---|
| **▶ Play / ⏸ Pause** | Plays the quarter one day per tick at the chosen speed (1×, 2×, 4×, 8× days a second) |
| **Next step ⏭** | Moves to the next story moment: plays on to it, animated, if it is on a later day, and stops there |
| **⏮ Previous step** | Jumps straight back to the previous story moment, paused |
| **⟲ Restart** | Back to 1 July, paused |
| Date slider | Jumps to any day |
| **🔎 Open spotlight** | Opens the drive picked in the sidebar in a dialog |

The story moments are recorded with the bundle (`pipelines/replay_quarter.py`
`tour_moments`): day one, the first guardrail stop, the first prevented failure, the backlog
cleared, an honest false alarm, the longest warning, and the quarter in review. The caption
area under the clock has a fixed height: a moment's caption stays up for four days, and
between moments the area names the next one.

When playback reaches 30 September, the **quarter in review** opens in a dialog: failures
prevented and unplanned, net savings, average warning, protective actions, human approvals,
false alarms and pending outcomes, at the costs set in the sidebar. On the last day a "The
quarter in review" button opens it again.

Playback reruns only the stage (a Streamlit fragment), not the page. The page's CSS turns off
Streamlit's grey-out of elements during a rerun, and the KPI cards, caption area and fleet map
keep a fixed height, so nothing below them jumps from day to day.

## The page at a glance

The replay page is laid out to fit one 1080p screen at 100% zoom, with no scrolling:

| Row | What it holds |
|---|---|
| Controls | Play / pause, previous and next step, restart, speed, spotlight |
| Header | Title, the date slider, the simulated-date clock |
| Story | The current story moment's caption (fixed height) |
| KPIs | Failures prevented, unplanned failures, net savings, failures caught early, average warning, human approvals |
| Main | **The fleet** map, **the model** panel, **what the agent did today** (the decision feed) |
| Charts | Cumulative cost, failures each day, **risk the model sees** |
| Details | "How the savings are calculated" and the table of every decision, side by side; the footer |

**The fleet map.** One pixel per drive: a band per data center (the DATA CENTER column), a tile
per vault (18 tiles to a row, `configs/demo.yaml` `replay.tiles_per_row`; fewer makes the map
narrower and taller), a row per pod. Rings mark the day's events. **When the replay is paused,
hover over a drive** to see its id, model, data center / vault / pod, its risk score that day,
its risk level, its status (watched, cordoned, failed and prevented, …) and what happened to it
that day. Every drive above the watch line and every drive with an event that day can be
hovered. During playback the map is a plain image, which keeps playback smooth.

**The model panel** describes the frozen scorer (`model.json`, written by
`pipelines/replay_quarter.py` from `src/simulator/scorer_card.py`):

- what it predicts (failure within 30 days), the dates it learned from (1 January – 20 April
  2026, tuned on 21 May – 16 June) and that it was frozen before the quarter it replays;
- how it decides: Stage 1, a LightGBM model of 396 trees, screens every drive on 246
  SMART-derived features; Stage 2, LightGBM (142 trees, 60%) and a Cox survival model (272
  trees, 40%), re-ranks the risky few;
- the action lines on its score: watch 0.914, cordon 0.965, migrate 0.984, drain 0.995;
- **what it looks at most**: the six features with the largest share of Stage 1's gain, in
  words (active defects alone are 44%; their 30-day rate of rise 10%; days since pending
  sectors last rose 4%; …). Hover a bar for the column name.

**Risk the model sees** charts, day by day, how many drives the model puts at each risk level
(watch, cordon, migrate, drain), from the recorded risk layer. It shows the model's view of the
fleet as the quarter unfolds, independent of what the agent then does.

## How to give the replay demo

This is the presenter's guide for the **Q3 replay** page: what to prepare, what to click, what
to say, and what to answer. It runs about ten minutes and needs nothing but the browser once
the app is up. The audience it was written for is product people: lead with outcomes (failures
that never became incidents, money, people's time) and keep model metrics for questions.

**The one sentence to land:** every failure on screen is real and every decision is the
agent's own; only the hands on the hardware are simulated, and the money is an assumption
anyone can change.

### Before the meeting

1. **Build it once** (the day before; a few minutes): `make demo-q3`. It needs the gold
   features and labels and the raw Backblaze daily CSVs. It ends with
   `replay 2026-07-01..2026-09-30: 1003 failures, 421 prevented, …` and writes
   `data/demo/q3_replay/`.
2. **Start the app** a few minutes early: `make demo-q3-app` (http://localhost:8501), or
   `uv run streamlit run src/dashboards/demo/app.py --server.port 8599` for another port.
   Open the page once so the recorded replay is loaded and cached; the first load takes a few
   seconds, later ones are instant.
3. **Check the starting state.** The page opens on 1 July, paused, at 2× with the sidebar
   closed. Open the sidebar (› at the top left) and check: costs at their defaults ($4,000,
   0.90, and in "Cost of each action" watch $5, cordon $60, migrate $180, drain $250), "Show
   story captions" on, "Show precision / recall" off. Close it again so the map gets the
   width. If anything was changed, reload the page: that resets everything to the start.
4. **Set up the screen.** Share the browser tab, not the desktop, and turn notifications off.
   Full screen (F11). On a 1080p display, zoom to 90% so the controls, KPI row, map and feed
   fit without scrolling.
5. **Rehearse once** with Next step through all seven moments, then press Restart.

### The walkthrough

Next step moves one story moment at a time. When the next moment is on a later day it plays
on to it, animated, at the chosen speed, and stops; Previous step jumps straight back. You
never need the date slider, but you can drag it to any day and Next step carries on from
there.

| # | Click | On screen | Say |
|---|---|---|---|
| 1 | Nothing: the page opens here | **1 July**, "Day one: the agent meets the fleet" | "Every drive in a 374,000-drive fleet, laid out the way Backblaze racks them: a band per data center (the DATA CENTER column), a tile per vault, a row per pod, a pixel per drive. Today 2,028 look risky. The team can absorb 120 actions a day, so the agent starts with the riskiest." Hover a ringed drive on the map: its risk score and what the agent did. Point at Net savings, −$19k: day one pays for actions and has prevented nothing yet. Hover its ⓘ: the formula and the unit costs behind the figure. |
| 1a | Nothing | The model panel, beside the map | "The model never saw this quarter: it learned from January to April and was frozen in June. It screens every drive, then re-ranks the risky few. What it leans on most is active defects (reallocated, pending and uncorrectable sectors) and how fast they are rising." Below, "Risk the model sees": how many drives it puts at each level each day. |
| 2 | **Next step** | Same day, "Guardrails keep a human in the loop" | "It wanted to drain a second drive at once. A guardrail allows one drain at a time, so it asked a person instead of acting alone." Point at Human approvals. |
| 3 | **Next step** | **2 July**, "The first failure that didn't hurt" | A drive fails, but its data had already been moved off: a green ring on the map, a green card in the feed, Failures prevented ticks up. |
| 4 | **Next step** | **9 July**, "Backlog cleared" | "From here it handles every high-risk drive on the day it appears." Net savings turned positive on 8 July; in the cost chart the gap between the two lines starts to open. |
| 5 | Optional: **4×**, **▶ Play** for ten seconds, **⏸ Pause** | Late July | Let the map fill with blue (protected) and green (prevented); the pop-ups name each day's prevented and unplanned failures. |
| 6 | **Next step** | **31 July**, "An honest false alarm" | Be straight about it: most actions are on drives that do not fail within 30 days, 2,747 over the quarter. Open "How the savings are calculated" under the charts: every one of them is paid for. In the sidebar, slide "Cost of an unplanned failure" down to $1,000: the savings almost vanish (+$28k; break-even is about $925). At $750 the agent costs more than it saves. Put it back to $4,000. |
| 7 | **Next step**, then **🔎 Open spotlight** | **1 August**, "Spotted 30 days early" | The spotlight opens on this drive (first in the sidebar's featured list): its risk score crossing the action lines, the agent's migrate on 2 July, the failure a month later, its SMART counters. |
| 8 | **8×**, then **Next step** | Plays to **30 September** (about 8 s); "The quarter in review" opens as a dialog | "421 of 1,003 real failures, 42%, never became an incident, with 13 days' warning on average. Net, at these costs, $1.17M less than replacing drives after they fail." The 817 September actions are still waiting for their 30-day outcome, so they count as neither hits nor false alarms. Close with ✕ or Esc; the "The quarter in review" button reopens it. |

At 2× the plays in steps 6 and 8 take about 11 s and 30 s; raise the speed first if you would
rather not wait.

Afterwards, for questions: **Under the hood** has the replay in numbers, the guardrail rules
and the caveats. **Live agent** shows that it really runs: Start a live run, Run next day,
then approve one of the actions a guardrail stopped and watch it execute. Each live run adds a
line to the test-access log.

### Questions you will get

| Question | Answer |
|---|---|
| Is this real data? | Yes: Backblaze's public drive telemetry. Every failure lands on the day Backblaze recorded it. The agent's decisions are real (the production graph and guardrails); executing them on hardware is simulated. |
| Was the model trained on this quarter? | No. It was frozen on data before 1 July; 1–16 July is the embargo gap and 17 July – 31 August the test split. But this quarter has been looked at during development, so the replay demonstrates the system rather than proving it; the clean test is Q4 2026. |
| Where do the dollar figures come from? | Assumptions, not measurements: the sidebar's failure cost, share saved and cost per action. The ⓘ on Net savings and "How the savings are calculated" show every term. The agent comes out ahead whenever an unplanned failure costs more than about $925. |
| Why so many false alarms? | Drive failures are rare, so even a good model flags many drives that survive the next 30 days. A false alarm costs a planned action ($5–$250); a prevented failure saves $3,600. Every one is in the cost. |
| Why only 42%? | Capacity (120 actions a day), failures that give little or no warning in their SMART data (361 had none at all), and warnings that never reached an action tier (221). |
| What does a person still do? | Approve what a guardrail stops: a second drain at once, a risk to data redundancy, low confidence in the data. 90 approvals in the quarter; in the replay a simulated operator approves them the next morning. On Live agent you are the operator. |
| What is "outcome pending"? | The data ends on 30 September, so an action taken in September has not had its 30 days yet. Counting those as false alarms would understate the agent; counting them as hits would overstate it. |
| How accurate is the model? | Switch on "Show precision / recall" in the sidebar: the model's daily precision and recall per tier (to 31 August, the last day with a known outcome) and the agent's hit rate. Higher tiers are more precise and catch less. |

### If something goes wrong

| Problem | Fix |
|---|---|
| "No recorded replay found" | Run `make demo-q3` (or `make demo-q3-replay` if the daily scores exist). |
| Lost on the timeline | **⟲ Restart**, or drag the date slider; Next step continues from wherever you are. |
| Playback stutters | Lower the speed, close other tabs, or reload the page (back to 1 July). |
| A sidebar value was changed by accident | Reload the page: everything returns to the defaults in `configs/demo.yaml`. |
| An error after the code was changed | Restart the app (Ctrl+C, then `make demo-q3-app`): a running Streamlit server reloads the pages but not always the modules they import. |

## Files

| File | Role |
|---|---|
| `configs/demo.yaml` | Window, scorer, capacity, review policy, cost assumptions, `ui.show_model_performance` |
| `pipelines/score_replay_days.py` | Scores every reporting drive each day of the window (the replay's input) |
| `src/simulator/replay.py` | The day-by-day engine, event log, `cost_timeline` |
| `src/simulator/replay_data.py` | Loads scores, topology, failures, gold context (cached in `data/tmp/demo_q3/`) |
| `src/simulator/topology.py` | Backblaze datacenter / vault / pod layout, fleet-map positions, simulator |
| `src/simulator/scorer_card.py` | Describes the frozen scorer for the model panel (`model.json`) |
| `pipelines/replay_quarter.py` | Records the bundle the replay page plays, and `model.json` |
| `src/dashboards/demo/` | The Streamlit app: `app.py`, `pages/`, `view.py` (layout), `components.py` (pure functions) |
| `.streamlit/config.toml` | Dark theme |
