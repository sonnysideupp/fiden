# On its own: fiden loop

`fiden loop` runs the whole cycle next to your production agent, with nobody running commands:

```bash
fiden loop --every 60          # or one run per cron job: fiden loop --once
fiden loop --status            # what it has seen and done
```

Each run reads the traces that arrived since the last one (from `fiden collect` or an import),
grades a sample of the unscored ones with your project's scorer (an `fd.llm_judge`, say), sorts
failures into types, and reports the types that are new or growing (to a Slack-compatible webhook
if you set one). It drafts tests for those failures and waits for people to confirm them in
`fiden review`. Once enough are confirmed it searches for a fix; when the gate accepts one, it
opens a pull request (or a local branch) that changes your config file, then waits until that
change is merged or closed before searching again.

```toml
[loop]
every = 60                           # minutes
min_cases = 5                        # failures of a type before it is reported
min_confirmed = 10                   # confirmed tests since the last search before the next one
judge_sample = 0.2                   # share of unscored traffic graded
config_file = "agent_config.json"    # where your agent reads its config; changes are made here
github_repo = "acme/support-agent"   # open pull requests (token in $GITHUB_TOKEN); else a local branch
webhook = "https://hooks.slack.com/services/..."
```

Nothing reaches production without two people steps: confirming tests and merging the change. A
budget (`[budget]`) caps each run; when it runs out the run stops cleanly and the rest waits.

**fiden cloud.** `fiden worker --server <url>` runs the same loop as jobs from a control plane
(schedules, a team dashboard, alerts), inside your infrastructure: your code, traces and keys stay
there, and only redacted summaries are sent: pass rates (from the random sample when traces say how
they were picked), latency percentiles, cancellations, tokens and cost, failure types, the judge's
audit and agreement with labels, and the label queue's size. `[judge]` in fiden.toml names the
production judge's model and its view (for the audit); a project with no agent to run can set
`name` instead of `project` and only monitor. A job's settings can only tighten your own: the
worker needs a local `[budget]` (model calls or dollars, and agent runs when it optimizes) and never
spends past it, whatever the server asks. It checks its job's lease before opening a pull request,
and a report the server never received is made again from the same traffic. The protocol is in
[docs/worker-protocol.md](../worker-protocol.md). For drift alarms with a stated false-alarm rate
and an annotation queue, see [production monitoring](monitoring.md).
