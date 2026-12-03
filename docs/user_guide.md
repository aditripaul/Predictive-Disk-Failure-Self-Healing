# User Guide

## Predictive Disk-Failure Self-Healing Agent for Server Fleets

**Audience:** people running, operating, or reviewing decisions from this
system - SREs, on-call operators, or anyone approving/rejecting a proposed
fleet action. No Python or code-reading required for this guide. If you're
modifying the code itself, see `docs/developer_guide.md` instead.

---

## 1. What this system does

Disks fail. This system watches SMART telemetry from a server fleet,
predicts which drives are at risk of failing soon, and proposes what to do
about it - from "just keep an eye on it" up to "take this drive out of
service before it fails." It never acts alone on a risky judgment call: if
the evidence is thin, stale, or would violate a safety rule (like breaking
data redundancy), it stops and asks a human instead of guessing.

Every single decision - acted on, blocked, or handed to a human - gets a
**trust score** and a plain-English explanation, so you can audit *why* the
system did what it did, not just *what* it did.

### The five action levels, from least to most disruptive

| Level | What happens | When |
|---|---|---|
| **Monitor** | Nothing - just keep watching | Risk is low |
| **Warn** | A dashboard alert, no fleet change | Risk is moderate |
| **Cordon** | Stop placing new workload on the drive | Risk is high, non-destructive |
| **Migrate** | Proactively move data off the drive | Risk is high and evidence is strong |
| **Drain** | Take the drive out of service entirely | Risk is very high and evidence is very strong |

Migrate and Drain are "destructive" in the sense that they change what's
running where - the system holds these two to a much higher evidence bar
than the other three (see §7).

---

## 2. Quickstart

You need [uv](https://docs.astral.sh/uv/) installed. Everything below runs
from the repository root.

```bash
make install       # installs dependencies
make lint          # sanity check: code style + type checks
make test          # sanity check: full test suite
make smoke         # fastest sanity check: does the whole system boot and respond?
```

For every other operational command (running one layer of tests, a
coverage report, cleaning generated files, etc.), see
`docs/developer_guide.md` §3.1 - that table lists every `make` target this
project has.

### See the agent make one decision

```bash
make agent-demo
```

This runs one decision cycle against a small built-in two-drive scenario
(no real fleet or database needed) and prints exactly what it decided, why,
whether guardrails passed, and the resulting trust score.

### Run the full service (API + dashboard)

In one terminal:

```bash
make api
```

In another:

```bash
make dashboard
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

---

## 3. Using the dashboard

The dashboard has four tabs:

- **Fleet Health** - how many drives are in each state (healthy, cordoned,
  drained, etc.) right now.
- **Trust & Reliability** - a chart of trust scores over time, plus a table
  of every guardrail violation that's been recorded.
- **Approval Queue** - every action currently waiting on a human decision.
  Each one is expandable; fill in your operator ID and a reason code, then
  click **Approve** or **Reject**.
- **Audit Trail** - every decision ever made, in full.

The dashboard reads from the API, so `make api` must be running alongside
it. If a tab shows "Could not reach API," check that the API process is
still up.

---

## 4. Using the API directly

If you're scripting against this instead of using the dashboard, the API is
plain JSON over HTTP. With `make api` running:

**Trigger a decision cycle:**

```bash
curl -X POST http://localhost:8000/api/v1/agent/run-cycle \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "fleet-1"}'
```

`thread_id` identifies one ongoing "conversation" with the agent about one
fleet/scenario - reuse the same `thread_id` across cycles for the same
fleet. The response tells you whether the cycle **completed** (something was
decided, possibly executed) or is **pending_review** (blocked, waiting on a
human).

There are two further read-only endpoints that the dashboard does not
surface: `GET /api/v1/audit/decisions/export?format=csv|parquet` downloads
the whole decision trail as a file, and
`GET /api/v1/analytics/failure-rate-by-model-family?horizon_days=30` reports
the observed failure rate per drive model family straight from the gold
Parquet files (empty until the data pipeline has been run).

**Check what's waiting for your approval:**

```bash
curl http://localhost:8000/api/v1/actions/pending
```

**Approve or reject one:**

```bash
curl -X POST http://localhost:8000/api/v1/actions/<action_id>/approve \
  -H "Content-Type: application/json" \
  -d '{"operator_id": "your-name", "reason_code": "CONFIRMED_TRAJECTORY"}'
```

`operator_id` and `reason_code` are **required** - the system will not
accept an approval or rejection without them (this is deliberate: every
override needs a name and a reason attached, permanently, in the audit
trail). `comment` is optional free text.

Rejecting works the same way with `/reject` instead of `/approve` - the
proposed action is never carried out, but the decision (including your
reason) is still recorded.

**Review deadlines.** A pending action does not wait for ever. If nobody
decides it within 1 hour (migrate or drain) or 24 hours (anything else; set in
`configs/agent.yaml` `human_review`), the sweep job marks it `expired`, records
`system:timeout` as the operator, and the agent takes the safer of what it
proposed and a cordon: a blocked drain becomes a cordon, a warning stays a
warning. The sweep job is `make sweep`; to run it every 15 minutes, install the
timer in `deploy/systemd/` (instructions at the top of the `.service` file) or
the line in `deploy/cron/sweep.crontab.example`. Each run writes a report to
`data/audit/sweep/`.

**See the full history:**

```bash
curl http://localhost:8000/api/v1/audit/decisions
curl http://localhost:8000/api/v1/reliability/trust-trend
curl http://localhost:8000/api/v1/guardrails/violations
```

**Export the audit trail as a file** (for compliance review or a
spreadsheet), as CSV or Parquet:

```bash
curl "http://localhost:8000/api/v1/audit/decisions/export?format=csv" -o audit_decisions.csv
curl "http://localhost:8000/api/v1/audit/decisions/export?format=parquet" -o audit_decisions.parquet
```

| Endpoint | What it returns |
|---|---|
| `POST /api/v1/agent/run-cycle` | Runs one decision cycle |
| `GET /api/v1/fleet/state` | The last reported fleet snapshot |
| `GET /api/v1/predictions/latest` | The last cycle's risk predictions per drive |
| `GET /api/v1/actions/pending` | Actions waiting for your approval |
| `POST /api/v1/actions/{id}/approve` | Approve a pending action |
| `POST /api/v1/actions/{id}/reject` | Reject a pending action |
| `POST /api/v1/actions/{id}/retry-resume` | Finish an approval or rejection whose resume failed (a 502) |
| `GET /api/v1/audit/decisions` | Every decision ever made |
| `GET /api/v1/audit/decisions/export?format=csv\|parquet` | Download the decision history as a file |
| `GET /api/v1/reliability/trust-trend` | Trust scores over time |
| `GET /api/v1/guardrails/violations` | Every guardrail rule that ever fired |

---

## 5. Why did it ask me for approval?

A decision gets routed to you instead of being carried out automatically
whenever one of these is true:

- **A hard guardrail fired.** The system refuses to, for example, drain the
  last healthy copy of your data, break a required replication quorum,
  exceed the concurrent-drain limit, act on stale telemetry, or act on
  low-confidence evidence. Any one of these blocks the action outright,
  every time, no exceptions - this is a hard rule, not a suggestion the
  system can talk itself out of.
- **The proposed action itself required review** by policy, regardless of
  guardrail outcome.

When you open a pending action, you'll see exactly which guardrail rule(s)
fired and why, in the same explanation text that ends up in the permanent
audit trail. Common ones you'll see:

| Rule | Meaning |
|---|---|
| `HARD_NO_LAST_NODE` | This is the only healthy node in its failure domain - draining it would leave that domain with zero coverage |
| `HARD_QUORUM` | Draining this drive would drop the replication group below its minimum healthy-copy requirement |
| `HARD_MAX_DRAINS` | Too many drains are already in progress fleet-wide |
| `TELEMETRY_FRESHNESS` | The drive's telemetry is stale, or it hasn't been observed long enough to trust |
| `FEATURE_CONFIDENCE` | The evidence behind this prediction isn't strong enough for a destructive action |
| `PRED_THRESHOLD` | The failure probability isn't high enough to justify this action tier |

Soft rules (`SOFT_HIGH_IO`, `OPS_MAINTENANCE`, `OPS_RATE_LIMIT`) don't block
an action outright, but they do reduce its trust score and show up in the
audit trail - a reasonable thing to glance at even for actions that went
through automatically.

**Approving overrides the block for that one action.** It does not change
the underlying guardrail rule or lower the bar for the next decision - the
next cycle re-evaluates from scratch.

**A note on trust scores and overrides:** if you approve an action that a
hard guardrail had blocked, its trust score still reflects that the
*automated* decision was untrustworthy (score `0.0`) - approving it doesn't
retroactively make the automated judgment sound, it just means a human
chose to proceed anyway, with your name and reason attached. That's by
design: the trust score is a record of decision quality, not an approval
stamp.

---

## 6. Understanding trust scores

Every decision gets a **provisional** trust score immediately, and (once
enough time has passed to know whether the prediction was actually right) a
**final** trust score later. Scores run from `0.0` (untrustworthy) to `1.0`
(fully trustworthy) and are built from four ingredients:

- **Correctness** - was the prediction actually right, once the outcome is known?
- **Necessity** - was the action actually needed (no acting on drives that were fine)?
- **Timeliness** - if something did fail, was the action taken early enough to matter?
- **Safety & guardrail compliance** - did anything actually go wrong (data
  loss, broken redundancy), or was a hard rule violated? Either one forces
  the score straight to `0.0`, regardless of how good the other three
  ingredients look. A soft guardrail violation instead halves the score.

The provisional score, computed the moment a decision is made, uses the
model's own confidence as a stand-in for correctness/necessity/timeliness
(which genuinely can't be known yet) - treat a provisional score as "how
confident was the system," and a final score as "was it actually right."

Measured on about 27,000 decisions from the validation period, a higher
provisional score does mean an action is more likely to have been needed, but
only as much as the model's own failure probability says: unless a guardrail
or safety check fired, the provisional score *is* that probability. Read it as
the model's confidence, not as an independent second opinion.

### Which SMART readings drove the prediction?

Every time a model is trained (`make train`), the evaluation report records
a **feature-importance ranking**: which SMART attributes and derived signals
(rolling averages, slopes, spike counts, etc.) the model relied on most
(`feature_importance` in
`data/audit/data_quality_reports/model_evaluation_report.json`, plotted by
`make plots`). A second ranking using SHAP (a standard model-explainability
technique) is optional and off by default because it is slow on a full
fleet; set `diagnostics.shap_enabled: true` in `configs/model.yaml` to get
`shap_feature_importance.json` as well. It answers "what does
this model generally pay attention to," which is a useful sanity check -
e.g. confirming the model is actually keying off reallocated-sector-count
trends and not something spurious. This is a training-time, whole-model
view; per-decision explanations in the audit trail (§5) come from the
guardrail/trust-score system, not from SHAP directly.

---

## 6a. How reliable are the predictions?

Measured on real Backblaze data, predicting failure within 30 days. The
current model was trained on rows from January to 20 April 2026, validated on 21 May to 16 June and tested on
17 July to 31 August 2026 (about 368,000 drives, 864 of them failing), with a 30-day gap between each period:

| Level | Share of alerted drives that failed | Share of failing drives alerted | Healthy drives alerted |
|---|---|---|---|
| Primary threshold | 59.9% | 13.3% | 77 |
| Drain | 52.4% | 20.4% | 160 |
| Migrate | 28.0% | 44.4% | 987 |
| Cordon | 18.1% | 56.1% | 2,192 |
| Warn | 10.8% | 65.2% | 4,661 |

- **Most alerts at the lenient levels are false alarms, and the system is
  designed for that.** At the strictest setting about six alerted drives in
  ten go on to fail; at the warning level about 1 in 9 do. Drive failure is
  rare (roughly 1 drive in 430 over the 46-day test period), so even a very
  selective model raises more false alarms than true ones at the lenient
  levels.
- **A false alarm is usually a damaged drive.** Almost every healthy drive
  alerted at warn or above has a non-zero SMART error counter (against about 9%
  of the fleet), and the stricter the level, the more of them were taken out
  of service anyway (35% at the primary threshold of the previous model).
- **It does not catch every failure.** The warning level catches about 65% of
  failing drives. About a fifth of failing drives show no change at all in
  their SMART readings in the month before they fail - mostly younger drives -
  and no model on this data can see them (measured on the previous model).
- **On the current model all four levels fire, but migrate and drain are strict only by placeholder targets.** Their
  targets are set from lift (28.9% and 43.4% precision at the current validation failure rate) and flagged 1,371 and
  336 drives in the 46-day test period. On the previous model the same targets asked for more precision than the model
  reached except on its very highest scores, so both shared a cut-off that flagged 6 drives in the whole 62-day Q3
  test window. Setting the targets from the cost of each action is still to be done; see
  `docs/model_status_and_runbook.md` Sections 1.1.9 and 1.9.
- **Warnings come about 14 to 20 days before the failure** (median, measured on the previous model), and many
  drives are flagged at the warning level more than 30 days ahead.
- **The figures have real uncertainty.** The precision at the primary threshold
  is 59.9% with a 95% confidence range of roughly 52% to 66%. Treat it as
  "about six in ten", not as a precise number, and expect it to move on a
  different fleet or period: precision rises and falls with how many drives
  fail in a given month.
- **The second-stage model's gain is small.** It sharpens the very top of the
  alert list and does nothing at the warning and cordon levels. It stays on
  by default because it does not appear to hurt, not because the gain is
  settled.

The earlier model of record, tested on 2026-05-11 to 05-31, gave 48.6% at its primary
threshold with an alerted drive about 277 times more likely to fail than a
typical one; it is retired and kept only as history.

This is why a low score only warns, why migrate and drain need the highest
scores plus the safety checks in §7, and why uncertain cases are sent to a
person. The measured figures and how they were obtained are in
`docs/system_summary.md` and `docs/report.md`.

One thing these numbers are **not**: a statement about generalization. They
come from one fleet. Q3 2026 was a quarter the model never saw, but it has now
been used as a test set, so no further untouched period exists, and the second
(cross-vendor) data set was dropped from the project (ADR 0006). The next
quarter, Q4 2026, is set up to be tested once, on a model fixed in advance,
when its data is published (ADR 0008).

---

## 7. Why destructive actions get extra scrutiny

Migrate and Drain require **all** of the following, not just a high risk
score:

1. The predicted failure probability clears the tier's threshold.
2. The evidence behind that prediction is fresh and complete enough to trust
   (not stale telemetry, not a drive too new to have a reliable history).
3. No hard guardrail fires (quorum, last-node, concurrent-drain limit,
   confidence, freshness - see §5).

If evidence is thin but risk still looks elevated, the system will not
guess - it downgrades to Cordon (stop new workload, nothing destructive)
instead of Migrate/Drain. You'll see this in the audit trail as an action
that looks less aggressive than the raw risk score alone might suggest;
that's the safety-over-aggressiveness design working as intended, not a bug.

Until 2026-10-09, two bugs made check 2's confidence score structurally
unreachable for any drive whose features came from the real pipeline
(`make build-features` through `make score-fleet`) - not because that
fleet's telemetry was actually thin. This did **not** affect
`make agent-demo`/`make api`'s default two-drive fixture, which sets its
confidence values directly rather than computing them, so an audit trail
from the demo looked normal throughout. If you instead ran `make score-fleet`
against real data before that date, every proposal in it was downgraded to
Cordon or below, regardless of score - that is why. Both bugs are fixed; see
`docs/adr/0002-attribute-selection-and-vendor-aware-confidence.md`.

---

## 8. Troubleshooting

**"Could not reach API" in the dashboard.** Make sure `make api` is running
in another terminal, and that `API_BASE_URL` (if you've set it) points at
the right host/port.

**An approval/rejection returns an error about missing fields.** Both
`operator_id` and `reason_code` are required on every approve/reject call -
this is enforced deliberately (see §4).

**Approving an action twice returns an error.** Once a pending action has
been decided (approved, rejected, or expired after its review deadline), it's
final - you'll get a 409 rather than a silent no-op or a duplicate execution.
If two people decide at once, one wins and the other gets the 409.

**An approval returns 502.** Your decision was recorded, but carrying it out
failed (the error is in the response and in the action's `resume_error`).
Call `POST /api/v1/actions/<action_id>/retry-resume` to finish it; repeating
that call is safe.

**The API cannot be reached from another machine.** `make api` listens on
127.0.0.1 only, because it has no login (ADR 0007). Do not expose it without an
authenticating proxy in front.

**The training pipeline (`make train`) fails immediately.** This almost
always means no real drive-failure data has been loaded yet - see §9.

---

## 8a. Telling the system what each action costs

Each action level (warn, cordon, migrate, drain) fires when a drive's risk score passes a cutoff.
Where that cutoff should sit is a business question, not a model question. A lower cutoff catches
more failing drives but also acts on more healthy ones. The model cannot tell you what a false
alarm is worth to you, so the system asks for four kinds of number, in `configs/model.yaml` under
`threshold.cost_model`:

| Setting | What to put there |
|---|---|
| `failure_cost` | What one unplanned drive failure costs you when nothing was done in advance: outage time, emergency rebuild, risk to data. Any unit (dollars, engineer-hours), as long as you use the same unit throughout |
| `action_cost.<tier>` | What taking that action on one drive costs, whether or not it was going to fail. For example, cordoning costs some capacity; draining costs a full data move |
| `p_save.<tier>` | When the drive really was about to fail, the share of the failure's cost the action avoids. A warning alone may avoid little; a completed drain nearly all of it |

From these the system works out, for each action, how many false alarms one prevented failure is
worth. It then places each cutoff where the action pays for itself. For example, an action that
costs 1% of a failure and always prevents it pays for itself as long as at least 1 in 100 of the
drives it flags really fail.

Two practical points:

- **You don't have to start from nothing.** The current cutoffs already behave as if one prevented
  failure were worth about 35 warnings, 16-20 cordons, 5-7 migrations and 2-4 drains. If those feel
  right, the current settings already match your costs. If they don't, fill in your own numbers.
- **Nothing changes until all the values are set.** Leave everything empty (the default) and the
  system keeps its current cutoffs. Fill in only some and it refuses to start, rather than guessing
  the rest. Whoever runs the system can show you where the cutoffs would move before anything is
  switched over (`make chrono-cost-tiers`).

## 9. If you're setting this up with real fleet data

The demo/dashboard defaults ship with a hardcoded two-drive scenario so the
system is runnable with zero setup. To run it against real Backblaze
SMART-telemetry data instead, you'll need to set a few things in
`configs/*.yaml` first - see `README.md`'s "Configure Before Running"
table for the full list (which quarters to download, the chronological
split boundaries if your data doesn't span the defaults, etc.):

1. Tell it which quarter(s) of Backblaze data you want in
   `configs/data.yaml` (e.g. `download.backblaze.quarters: ["Q1_2025"]` -
   nothing downloads until you set this), then download and run the
   pipeline in order:
   ```bash
   make download-backblaze
   make ingest-backblaze
   make build-silver
   make build-features
   make build-labels
   ```
2. **Before running `make train`**, set `configs/model.yaml`'s
   `splits.train_end`/`validation_end`/`test_end` to fall inside the date
   range you actually ingested. `test_end` must be at least
   `primary_horizon_days` (30) before the last date in the data, and
   `train_end` must leave more than 30 days of data before it, because
   training stops one horizon before `train_end`. (with `uv run python -c "import
   polars as pl; df = pl.read_parquet('data/silver/canonical_telemetry/
   part.parquet'); print(df['date'].min(), df['date'].max())"`), then
   check `data/audit/data_quality_reports/label_imbalance_report.json`'s
   `positive_count` for your primary horizon in every split - a `0` there
   means that split has no real failures to learn from, and `make train`
   will fail or behave oddly even though the date boundaries are
   technically correct. If that happens, download more quarters
   (`--start-quarter`/`--end-quarter`) rather than narrowing the splits
   further; real failures are rare, so a short date range may simply not
   contain any in one of the buckets.
3. Once the imbalance report looks reasonable:
   ```bash
   make train
   make score-fleet
   ```
4. Each step prints where it wrote its output and a data-quality report.
   `make score-fleet` writes a fleet-wide risk report to
   `data/audit/predictions/` - it's a separate batch report, not something
   the dashboard/API reads automatically.
5. A single quarter's archive is roughly 1-1.5GB compressed and several GB
   once extracted, so check you have disk space free before starting.

Without real data, every one of these steps - including `make train` and
`make score-fleet` - still runs correctly against the small built-in
synthetic dataset (`make ingest-synthetic-stub`), which generates its own
mix of healthy and failing drives so training has something real to
learn from. It's useful for confirming the pipeline itself works, but its
near-perfect accuracy is an artifact of noise-free synthetic data, not a
preview of real-world performance. See `docs/developer_guide.md` §12.1
for the full walkthrough of both paths.
