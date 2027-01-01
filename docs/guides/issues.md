# The Issues inbox: fiden issues

`fiden monitor` scores production traffic. The Issues inbox turns what the monitor found into a
short list of what to fix first. Each issue shows:

- its share of runs, with a 95% interval;
- the users it reached;
- a severity, with the reasons for it;
- how often its failures are real to people;
- the deploy its rate rose at, if a test supports naming one.

[Issues](../concepts/issues.md) covers how each number is computed and how often it is wrong.

```bash
fiden ui --demo              # a realistic inbox from two weeks of planted traffic (no model, no network)
fiden monitor --every 60     # each run updates the inbox and sends the alerts it owes
fiden issues                 # the active issues, most urgent first
fiden issues show ISS-6      # one issue in full: numbers, detection, confidence, caused-by, blame, runs
fiden issues ack ISS-6 --note "on it"
fiden issues resolve ISS-6 --note "fixed in #412"    # the monitor confirms it, or marks it regressed
fiden issues ignore ISS-2    # no more alerts
fiden issues reopen ISS-2
fiden issues tag ISS-6 money # tags route alerts and can raise severity
fiden issues --json          # every command takes --json
```

An inbox looks like this:

```text
id       severity  status          runs  users  trend    title
ISS-6    critical  open            4.5%     47  new      Issued a refund without a supervisor's approval
ISS-3    high      acknowledged    4.6%     45  steady   States the plan without looking it up
ISS-1    medium    open            3.5%     37  steady   Misquotes the refund window
```

`fiden issues show ISS-6` prints each part of the evidence:

```text
  47 of 1043 scored runs in the last 7 days: 4.5% [3.3, 5.9] (95% exact interval)
  detection: the drift test alarmed 2026-12-30 05:28 (new): 0.0% -> 9.2%, change [3.3, 17.0] pts at 99.958%
    at most 5% chance of any false alarm per 7-day epoch, over every metric the monitor tests, however often it looks
  confidence: 82% [56.6, 96.2] of its failures real (judge-wide: 17 labels)
  caused by: deploy v44 (commit e5a9d4c2b716), p = 6.8e-08 (adjusted)
    0/238 runs on v43 (0.0% [0.0, 1.5]) -> 30/311 on v44 (9.6% [6.6, 13.5]); Fisher's exact, one-sided
  blame: no blame result: ...
    fiden blame --traces .fiden/issues/runs/ISS-6.jsonl
```

## What the inbox needs from your traces

The inbox works from what `fiden monitor` scores. Some fields need more from your traces:

- **Users affected** needs a user id on each trace.
- **Caused by deploy** needs the deploy id or commit.

fiden's SDK and OpenTelemetry attributes carry both ([production context](../concepts/production-context.md)).

**Confidence** needs random-sample labels. Without them, an issue's confidence is "uncalibrated".
To label:

```bash
fiden judge label --queue    # label, blind, what the annotation queue says to label next
```

## In fiden ui

The **Issues** tab (key `2`) shows the inbox. Each row has:

- the severity;
- the share of runs and its interval;
- the users affected;
- a 30-day sparkline of failing runs;
- the deploy it is caused by;
- its confidence.

An issue's page has:

- stat tiles;
- users affected per day, with the deploy marked;
- the evidence behind detection, caused-by, confidence and blame, each with its interval or stated
  error rate;
- example runs, which open in the run view;
- its history.

You can ack, resolve, ignore or reopen an issue there, with a note. With `--read-only`, the page
changes nothing.

## From a coding agent

`fiden mcp` serves three tools:

- `list_issues` and `show_issue` are read-only. Their output is filtered by `[privacy]`.
- `update_issue` changes an issue's status, note or tags. It needs `confirm=true`, and its changes
  are recorded as made by "mcp".

## Configuration

```toml
[issues]
importance = { money = 1, safety = 2 }     # a tag -> severity levels it adds
tags = { "issue_refund*" = "money" }       # a tool (glob) the failing runs called -> a tag
repo_url = "https://github.com/acme/agent" # links the commit a deploy is named for
ui_url = "http://127.0.0.1:4318"           # where alerts link an issue
# min_events = 3, window_days = 7, horizon_days = 30, caused_by_alpha = 0.05,
# caused_by_hours = 48, caused_by_min_runs = 20, regress_after = 3, quiet_runs = 200, users_high = 25

[[alerts.destinations]]
name = "oncall"
kind = "slack"                  # or "webhook": a generic JSON body (schema fiden.issues.alert/1)
url_env = "FIDEN_SLACK_WEBHOOK" # the URL, from the environment (or url = "https://...")
min_severity = "high"           # low, medium, high, critical
tags = ["money"]                # only issues with one of these tags (default: any)
events = ["new", "spike", "regressed", "escalated"]   # add "resolved" to hear about fixes
max_per_hour = 10               # over the limit, the rest go as one digest
digest = false                  # true: one message per monitor run
mention = "<!here>"             # Slack only
```

To check the destinations without sending anything:

```bash
fiden issues alerts          # each destination, whether its URL is set (never the URL), what it sent or holds
fiden issues refresh --no-alerts   # recompute the inbox from what the monitor scored (no judge calls)
```
