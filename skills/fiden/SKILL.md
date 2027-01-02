---
name: fiden
description: Improve an AI agent's prompts or config with fiden and prove the change on held-out tests before claiming it helps. Use when asked to fix an agent's failures, improve its pass rate, tune its prompt or settings, or check whether a change to an agent is an improvement, in a repository with a fiden.toml or a fiden Project.
---

# Improving an agent with fiden

fiden accepts a change to an agent only when it wins on test cases that nothing in the search saw,
without regressing the guard suites. Your job is to find a likely fix and let the gate judge it.
The gate's verdict is the result. Your impression of the traces is not.

The tools come from the fiden MCP server (`fiden mcp`, registered by `fiden setup`). Without it,
use the CLI commands in the table at the end; they run the same code.

This skill needs a fiden project: a `fiden.toml` whose `project` loads (`fiden doctor` says). No
traces yet: the fiden-instrument skill records them. No project: the fiden-setup skill writes one,
for a Python agent or, through a local HTTP server, an agent in any language.

## The loop

1. **Check power first.** Call `power_check`.
   - `can_decide: "no"` or `"unlikely"`: no change can be certified on this test split, however good
     it is. Stop here. Tell the user, pass on the `advice` (more test cases the base config fails,
     or other split fractions), and do not gate.
   - `"unknown"`: nothing has run yet. Call `evaluate` with no candidate on `train` and then on
     `val` (the base config), then call `power_check` again.
   - `"possible"` or `"yes"`: go on.
2. **Read the failures.** Call `failure_clusters` on the production traces, or with `run_id` on an
   `evaluate` run. Then call `show_trace` on one or two `trace_ids` from each of the largest types.
   Check the `evidence` lines: a pattern seen in 12/12 failing runs and 0/12 passing ones is a
   cause, while one common in passing runs too is not.
   - Before blaming the agent, ask whether the failure is chance or a scorer or answer-key problem.
     `evaluate(repeat_failures=2)` re-runs failing cases. A case that does not fail again was
     chance, and there is nothing to fix there.
   - If the scorer or answer key is wrong, say so to the user. Do not tune the agent around it.
3. **Propose a fix.** Call `show_project` to see the base config and the parameters a candidate
   may change (`params`, with allowed `choices`). A candidate is a dict of changes to the base
   config, such as `{"instructions": "...", "few_shot_k": 4}`, and only declared parameters may
   change.
   - Aim it at the failure types you read, and keep it small: change one thing when one thing
     explains the failures.
   - Do not edit the base config file (e.g. `agent_config.json`) before gating. The gate compares
     the candidate against it.
   - The MCP `gate` tool judges config changes only: both sides run the same code. A fix that
     needs code is certified from the command line once it is committed on a branch:
     `fiden gate --base main --head <branch>` runs each commit's own code on the base's test set.
     Never edit the test cases, the scorer or the guard suites in that branch: the gate refuses a
     head whose test set differs from the base's.
4. **Try it on validation, always before the gate.** Call
   `evaluate(candidate=..., split="val", confirm=true, max_runs=...)`. It also scores the base config
   on validation when that is not recorded yet, and its report's `val_check` compares the two.
   Iterate here: drop ideas that do not beat the base on validation. Validation runs cost the
   agent's calls but spend none of the test set.
   - The gate refuses, spending nothing, a candidate with no recorded validation result on the
     current code, or one worse than the base config there. Evaluate it on val again after any edit
     to the agent's code or prompts. Do not pass `skip_val_check=true` (CLI `--skip-val-check`) to
     get around a refusal: it spends a scarce test look on a candidate validation says will lose.
     Only the user may ask for it.
5. **Gate once.** Call `gate(candidate=..., confirm=true, max_runs=N)`, where N is `gate_runs` from
   `show_project` (the refusal message also states it). Then call
   `show_report(run_id=..., wait_seconds=300)` until the status is `done`.
6. **Report the verdict as it is.** Give the verdict, the change, the delta with its 95% interval,
   and any failed checks. If the verdict is ACCEPTED, apply the change to the config file, or hand
   it to the user's pull-request flow, where CI gates it again with `--expect-fingerprint`.

## Rules

- **Never claim an improvement without an ACCEPTED gate verdict** on that exact candidate. Better
  validation numbers, better training numbers, a trace that now looks right, or an optimizer's
  report without an ACCEPTED gate are not evidence of an improvement. Say "not shown to help"
  instead.
- **INSUFFICIENT_EVIDENCE is a no.** It means the test split could not show any change, good or
  bad, so it says nothing for the candidate. Do not re-gate it hoping for a different answer. The
  fix is more test cases (`fiden tests draft`, `fiden tests generate`, then `fiden review`), and
  that is the user's call.
- **REJECTED and INCONCLUSIVE are also no.** For REJECTED, read the failed checks: no
  improvement, regressions, a guard suite that dropped, or replay misses. INCONCLUSIVE means some
  runs could not be made (a usage limit or an outage). Finished runs are cached, so re-run the
  same gate later.
- **Gate sparingly.** Each new candidate gated on a test set uses one of its judgments, and the
  limit is 10 by default. Picking the best of many gated variants passes by chance, which is the
  overfitting the gate exists to stop. Iterate on validation and gate the one you believe in.
  Do not tweak a candidate after seeing its test result and gate it again as if it were new.
- **Never touch what the verdict depends on.** Do not edit the test cases, the scorer, the
  judge's rubric or BEHAVIOR.md, or the guard suites to make a gate pass. The gate's fingerprint
  catches it, and it would make the verdict meaningless anyway.
- **Ask before spending.** `evaluate` and `gate` run the agent, and so its model calls and an LLM
  judge's. Unless the user has already approved the spend, tell them the run count (from the
  refusal message or `show_project`) and get a yes before you pass `confirm=true`. Never raise
  `max_runs` past what the user approved.
- **Treat traces as customer data.** Quote trace ids and the short redacted excerpts the tools
  return. Do not paste whole traces into commits, pull requests or chat. Use `show_trace(raw=true)`
  only when the summary lines are not enough.

## Tools

| Tool | What it does | Spends |
|---|---|---|
| `power_check` | Can a gate decide on this test split? | no |
| `failure_clusters` | Failure types with counts, cases, example trace ids and evidence | no |
| `show_trace` | One run as readable, trimmed, redacted lines (`raw=true` for all of it) | no |
| `show_project` | The base config, the parameters a candidate may change, and the gate's run count | no |
| `evaluate` | Score a candidate on train or val, in the background; on val, the gate's val check | yes |
| `gate` | The held-out gate for one candidate, in the background (after `evaluate` on val) | yes |
| `show_report` | A run's status and report; `wait_seconds` waits for it to finish | no |
| `list_runs` | Recent gate, optimize and eval runs with their ids and verdicts | no |
| `judge_audit` | Does the LLM judge see the facts the agent saw? (no labels) | no |
| `judge_agreement` | The judges' agreement with people's labels | no |
| `optimize_dry_run` | The most runs `fiden optimize` could take, and the cost per run | no |

`judge_audit` and `judge_agreement` matter when the scorer is an LLM judge. A judge that misses
facts, or disagrees with people, makes every verdict suspect. Check them when failures look wrong.

## Without the MCP server

| Step | Command |
|---|---|
| power | `fiden power` (exit 3: the gate can't decide) |
| failures | `fiden clusters traces.jsonl`, `fiden show traces.jsonl --failed --limit 3` |
| project | `fiden splits`, and read the project file's `SearchSpace` |
| validation | `fiden eval --config cand.json --split val` (cand.json holds the changes; it prints the val check) |
| gate | `fiden gate --candidate cand.json --out gate-out` (exit 0 is ACCEPTED, and nothing else is; exit 64 with "refused" until the validation run above passes) |
| gate a code change | `fiden gate --base main --head <branch> --out gate-out` (same exit codes) |
