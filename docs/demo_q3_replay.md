# The Q3 2026 replay demo

A visual, day-by-day replay of the predictive model and the self-healing agent on real
Backblaze telemetry over the whole of Q3 2026, 1 July to 30 September. Under the chronological
split (`configs/model.yaml` `splits`), 1–16 July is the embargo gap after validation and
17 July – 31 August is the test split; the model was trained on none of the quarter. The data
ends on 30 September, so an action taken in September has no complete 30-day outcome yet (see
"The end of the quarter" below). It is a Streamlit app with three pages:

| Page | What it shows | Use it for |
|---|---|---|
| **Q3 replay** | The recorded replay played back: a simulated-date clock, KPIs, a fleet map of every drive, the agent's decisions as they happen, cost and failure charts, story captions, drive spotlights, a closing summary, and (behind a flag) the model's daily precision and recall | The presentation |
| **Live agent** | The same engine stepped one day per click, with you as the operator approving or declining what the guardrails stop | Showing it really runs |
| **Under the hood** | The replay in numbers, model quality (behind the flag), the guardrail rules, the caveats | Questions afterwards |

Every failure in the replay is real: a drive fails on the day Backblaze recorded it failing.
Every action is the agent's own decision, made by the real MAPE-K graph and guardrails
(`src/agent/graph.py`, `src/guardrails/`) on that day's model scores. What is simulated is
the execution: no real drive was cordoned.

## Running it

```bash
make demo-q3        # once: daily scores (a few minutes) and the recorded replay (~1 minute)
make demo-q3-app    # opens the app, by default on http://localhost:8501
```

| Step | Command | Writes |
|---|---|---|
| Daily scores | `make demo-q3-scores` | `data/tmp/demo_q3/daily_scores/` (`pipelines/score_replay_days.py`: one parquet per day, 1 July – 30 September, every reporting drive's score, SMART counters and 30-day label where known), `data/demo/q3_replay/pit.json` (`pipelines/run_point_in_time.py`: the model's daily precision and recall, 1 July – 31 August, the days whose 30-day outcome is observable) |
| Replay | `make demo-q3-replay` (`ARGS="--overwrite"` to redo it) | `data/demo/q3_replay/` (`meta.json`, `days.parquet`, `events.parquet`, `drives.parquet`, `states.npy`, `risk.parquet`, `spotlight.parquet`) |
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
| **Next step ⏭** | Plays on, animated, to the next story moment and stops there |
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
Streamlit's grey-out of elements during a rerun, and the KPI cards and caption area keep a
fixed height, so nothing below them jumps from day to day.

## A presentation

1. **Open on day one** (Q3 replay, story captions on). "This is every drive in a 374,000-drive
   fleet, laid out the way Backblaze racks them. Today 2,028 look risky. The team can act on
   120 a day, so the agent starts with the riskiest." Point at the KPI row: −$19k, nothing
   prevented yet.
2. **Next step ×2.** The guardrail stop: the agent wanted a second drain, and the
   one-at-a-time rule sent it to a person. Then the first prevented failure.
3. **Play at 4×.** Let the map fill with blue (protected) and green (prevented). Toasts call
   out each day's prevented and unplanned failures. The savings curve dips while the backlog
   is worked through, turns positive on 8 July, and the gap keeps widening.
4. **Next step ×2: "An honest false alarm", then "Spotted 30 days early".** On the second,
   open the spotlight for that drive: its risk score crossing the lines, the action, the
   failure a month later, its SMART counters.
5. **Previous step, back to the false alarm.** Be straight about it: most actions are on drives that do not
   fail within 30 days. Open "How the savings are calculated" and show they are paid for.
   Move the failure-cost slider down to about $925 to find break-even, then back.
6. **Model performance panel** (only if asked: switch on "Show precision / recall" in the
   sidebar). Switch between tiers: higher tiers are more precise and catch less. The agent's
   30-day-cohort figure matches the model's.
7. **Next step to the end: "The quarter in review"** opens as a dialog. The summary: 421 of 1,003 failures (42%) never
   became incidents, with an average of 13 days' warning; 817 September actions still await
   their outcome.
8. **Live agent** (if time). Start a run, step a day, approve one of the drains a guardrail
   stopped, and watch it execute.

## Files

| File | Role |
|---|---|
| `configs/demo.yaml` | Window, scorer, capacity, review policy, cost assumptions, `ui.show_model_performance` |
| `pipelines/score_replay_days.py` | Scores every reporting drive each day of the window (the replay's input) |
| `src/simulator/replay.py` | The day-by-day engine, event log, `cost_timeline` |
| `src/simulator/replay_data.py` | Loads scores, topology, failures, gold context (cached in `data/tmp/demo_q3/`) |
| `src/simulator/topology.py` | Backblaze datacenter / vault / pod layout, fleet-map positions, simulator |
| `pipelines/replay_quarter.py` | Records the bundle the replay page plays |
| `src/dashboards/demo/` | The Streamlit app: `app.py`, `pages/`, `view.py` (layout), `components.py` (pure functions) |
| `.streamlit/config.toml` | Dark theme |
