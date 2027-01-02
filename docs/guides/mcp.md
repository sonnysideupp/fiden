# From a coding agent: fiden setup and fiden mcp

`fiden mcp` serves fiden to coding agents (Claude Code, Codex, Cursor, OpenCode and any other MCP
host) as tools, and fiden's skills teach an agent the work: `fiden-instrument` traces the agent and
shows its failure types, `fiden-setup` makes fiden able to run it, and `fiden` is the loop (check
power, read the failure types, propose a change, try it on validation, then gate it once). It never
claims an improvement without an ACCEPTED verdict.

## Install: fiden setup

```bash
curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh   # fiden, with the MCP extra
cd your-agent-repo
fiden setup                 # every coding agent found here or on this machine, for this project
fiden setup --global        # or for every project on this machine
fiden setup --agent codex   # or only the ones named (claude, codex, cursor, opencode)
```

For each agent it installs the skills and registers the MCP server, in the files that agent reads:

| Agent | Skills | MCP server (project) | MCP server (`--global`) |
|---|---|---|---|
| Claude Code | `.claude/skills/` | `.mcp.json` | `claude mcp add-json --scope user` (else `~/.claude.json`) |
| Codex | `.agents/skills/` (invoke as `$fiden-instrument`) | `.codex/config.toml` (trusted projects) | `$CODEX_HOME/config.toml` (`~/.codex`) |
| Cursor | `.claude/skills/` or `.agents/skills/` | `.cursor/mcp.json` | `~/.cursor/mcp.json` |
| OpenCode | `.claude/skills/` or `.agents/skills/`, plus `/` commands in `.opencode/commands/` | `opencode.json(c)` | `~/.config/opencode/opencode.json` |

Config files are edited, never rewritten: fiden's one entry is inserted or replaced in the text, so
comments, formatting and your other servers stay byte for byte; each file is backed up under
`.fiden/backups/` before its first change. A second run changes nothing. An entry or skill that
is not fiden's (or a fiden skill you edited) is left alone unless you pass `--force`; a file fiden
cannot edit safely is left alone too, with the snippet to add by hand. `--dry-run` shows what would
change, and `fiden setup --uninstall` (with `--global` for the machine-wide one) takes out exactly
what it added. Claude Code asks once before it starts a project's `.mcp.json` server; Codex reads
`.codex/config.toml` only in projects you trust.

By hand, the server is `fiden mcp` over stdio; e.g. `.cursor/mcp.json`:
`{"mcpServers": {"fiden": {"type": "stdio", "command": "fiden", "args": ["mcp"]}}}`. It needs the
`mcp` extra (the installer includes it; `fiden doctor` says when it is missing).

## The server

The server reads the nearest `fiden.toml` from the directory it starts in (`fiden --settings
path/to/fiden.toml mcp` names another), and it reads settings and the project again on every call,
so edits are seen without a restart. `fiden mcp --transport streamable-http --port 8000` serves the
same tools over HTTP.

| Tool | |
|---|---|
| `power_check` | Can a gate decide on this test split: `yes`, `possible`, `unknown`, `unlikely` or `no`? It uses an earlier gate's base results, else cached base runs, else the split sizes. |
| `failure_clusters` | Failure types, largest first: counts, case ids, example trace ids, and the span evidence that separates them from passing runs. |
| `show_trace` | One run as readable lines, spans trimmed; `raw=true` returns all of it. |
| `show_project` | The base config, the parameters a candidate may change, and the gate's run count. |
| `evaluate` | Score a candidate on `train` or `val` (never `test`). On `val` it records the result for the gate's val check, and scores the base config too when its result is not recorded yet. |
| `gate` | The held-out gate for one candidate, the same procedure and verdict as `fiden gate`, answered as a verdict and a coarse reason. It refuses, spending nothing, a candidate with no recorded `evaluate(split="val")` result on the current code or a worse one than the base config's ([the val check](../concepts/test-set-ledger.md#the-val-check)); `skip_val_check=true` gates it anyway, on the record. |
| `show_report`, `list_runs` | Gate, optimize and eval reports and their history; `wait_seconds` waits for a running run. |
| `judge_audit`, `judge_agreement` | Is the LLM judge shown the facts the agent saw, and does it agree with people's labels? |
| `optimize_dry_run` | The most agent runs `fiden optimize` could take, by phase, and the cost per run from cached runs. |

What the tools hold to:

- **Read-only by default.** Only `evaluate` and `gate` run the agent. Both refuse without
  `confirm=true` and a `max_runs` that covers the most runs they could make, and the refusal says
  how many that is. Nothing calls a model to cluster, draft or propose.
- **Background runs.** `evaluate` and `gate` return a run id at once. The run's record is kept in
  `.fiden/mcp/runs/`, under the same id as its history entry, so it outlives the server. One run
  goes at a time.
- **Verdicts, not scores.** A gate's result, whichever tool reads it (`gate`, `show_report`,
  `list_runs`), is its verdict (ACCEPTED, REJECTED or INCONCLUSIVE), a coarse reason and the change
  it judged. It carries no test score, interval, check detail or test case, and `show_report`
  withholds the `report.md` of any run that had a test gate. An agent that proposes changes could fit
  the test set to any of those. People read the full report with `fiden gate` in a terminal or with
  `fiden seal report`. For a sealed project ([the sealed gate](../concepts/sealed-gate.md)), the gate
  runs in a process of its own, and the server never holds a held-out case.
- **Summaries and ids, not raw traces.** Excerpts from traces go through the `[privacy]` filter
  (the agent reading them is a model too), and a whole trace is returned only when asked for.
- **Structured results.** Every tool has an output schema. Each result carries the JSON, plus a
  one-line summary for the model to read first.

A session on `examples/tiny_sql_agent` (summaries as the agent sees them):

```
> power_check()
  can the gate decide? unknown (split sizes): the gate needs at least 5 of 10 test groups to improve;
  run the base config on train and validation (an eval) to estimate the chance
> failure_clusters(limit=3)
  36 failed of 48 traces in 3 failure types; largest: 12 after: tool TinySQLAgent.execute returned
  '[[8]]', 12 tool:TinySQLAgent.execute OperationalError: no such column:…, 12 wrong: result ...
> show_trace(trace_id='9b2f02d0abf0')
  trace 9b2f02d0abf04190 (tiny-sql:primary) failed, 3 spans, 0.0s, case count-0-Engineering
> show_project()
  tiny-sql: 3 parameters a candidate may change (instructions, few_shot_k, max_attempts); ...
> gate(candidate={'few_shot_k': 4}, confirm=True, max_runs=26)
  Error executing tool gate: the gate refused, nothing was run: the candidate has no recorded
  validation result on this code, and a gate would spend one of the test set's limited looks on a
  candidate nobody checked. Check it on validation first, which spends no look: ...
> evaluate(candidate={'few_shot_k': 4}, confirm=True, max_runs=28)
  evaluate abf164ce3a4c started on val (28 runs at most); read it with show_report(...)
> show_report(run_id='abf164ce3a4c', wait_seconds=60)
  val: 10/14 passed = 71.4% (95% CI 45.4%-88.3%); 1 failure type; 14 runs made, 0 cached; the base
  config too, for the val check: 14 runs made, 0 cached; val check: passed: validation mean base
  28.6%, candidate 71.4%, +42.9 pts over 14 cases
> gate(candidate={'few_shot_k': 4})
  Error executing tool gate: the gate runs the agent up to 26 times, spending its model calls (and
  an LLM judge's). Call again with confirm=true and max_runs=26 (or more) to start it.
> gate(candidate={'few_shot_k': 4}, confirm=True, max_runs=26)
  gate b6f831e6edc6 started (26 runs at most); read the verdict with show_report(...)
> show_report(run_id='b6f831e6edc6', wait_seconds=60)
  ACCEPTED: improved: shown better than the champion by more than the margin
```

The same checks are available without an MCP host: `fiden power` says whether a gate could
decide (exit 3 when it can't) and runs nothing.
