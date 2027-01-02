"""fiden command line.

  fiden setup     [--agent NAME] [--global] [--uninstall]   (fiden's skills and MCP server for Claude
                             Code, Codex, Cursor, OpenCode; merges their config files, backed up)
  fiden start     [PLATFORM | --traces FILE | --demo]   (a first verdict on traces you have: failure
                             types, judge trust, power, replay coverage; no agent code)
  fiden doctor    (environment, keys present, project, replay coverage, ledger, cache: PASS/WARN/FAIL)
  fiden verify    A B   (recompute an A/B you already ran: the gate's permutation test, power; exit
                             0 helps, 1 hurts, 2 not shown)
  fiden eval      PROJECT [--config c.json] [--split val|train|test|all [--spend-test-look]] [--traces out.jsonl]
                             [--repeat-failures K]   (re-run failures: which repeat, which were chance)
  fiden splits    PROJECT            (sizes, near-duplicate merges, strata without val/test cases)
  fiden optimize  PROJECT [--rounds N] [--proposers sweep,reflect,gepa,fewshot,code] [--llm SPEC] [--out DIR]
  fiden simplify  PROJECT --candidate c.json [--max-runs N] [--out DIR]
                                    (revert what a candidate doesn't need, on validation only)
  fiden gate      PROJECT --candidate c.json [--out DIR]     (exit 1 rejected, 2 inconclusive,
                                                             3 insufficient evidence: no change could pass)
  fiden compare   DIR [--sort regressions|delta|case] [--only regressions|improvements|tradeoffs] [--html F]
                                    (a saved gate, case by case: deltas with their intervals)
  fiden gate      PROJECT --base REF [--head REF]   (certify any change between two commits: code,
                                                     prompts, models; the base's test set, pinned)
  fiden checks synth PROJECT --traces T.jsonl --llm SPEC [--checks F] [--brief TEXT]
  fiden checks ci    PROJECT [--checks F] [--split S] [--limit N] [--update | --accept]
                                    (agent runs + deterministic checks only; exit 1 on new failures)
  fiden tests draft  [--traces T] --llm SPEC [--failed] [-n N]   (draft expected outcomes from traces)
  fiden tests list | stats         (drafted / confirmed ground truth and what it cost)
  fiden tests spec INTENTS | generate -n N  (ground truth from the architecture, no trace)
  fiden tests corrections [--out F] (reviewer decisions as drafter training data)
  fiden review   [--port P]        (local page: confirm tests, label outputs, dashboard)
  fiden reviewers add NAME | remove NAME | list   (who may sign in to a shared review server)
  fiden loop     [--once | --every MIN] [--status]   (watch new traces, report failure types, draft
                                    tests, ship gated fixes)
  fiden worker   --server URL [--once]   (run jobs for a control plane; fiden cloud's is not public yet)
  fiden monitor  [--every MIN] [--status] [--rebaseline] [--improve [METRIC]]
                                    (score a sample of new traces online, test for drift, flag failure types
                                     the test set misses, keep the annotation queue filled)
  fiden issues   [list | show ID | ack | resolve | ignore | reopen ID | tag ID TAG | refresh | alerts]
                                    (the Issues inbox: failure types and drift alarms, severity, users affected,
                                     confidence, caused by deploy; fiden monitor keeps it updated)
  fiden judge queue [-n N] | label --queue   (the annotation queue: outputs worth labeling next)
  fiden init                       (write a fiden.toml)
  fiden comment  GATE.md           (post / update the gate's pull-request comment in CI)
  fiden import    [FORMAT] EXPORT.json | DIR | URL [--feedback NAME] [--dry-run]   (OTLP/JSON, OpenInference,
                             OpenLLMetry, ATIF, LangSmith, Langfuse, OpenAI Agents SDK, promptfoo, ...;
                             prints what mapped and what was left out)
  fiden import    langfuse | langsmith | phoenix | braintrust | raindrop [--since 7d]   (read the service's API)
  fiden push langfuse | langsmith | phoenix | braintrust | raindrop --run DIR | --scores T.jsonl [--dry-run]
  fiden collect   [--port 4318]   (OTLP/HTTP endpoint for any OpenTelemetry exporter, any language)
  fiden ui        [--port 4318] [--demo]   (watch runs live in a local page, and the graph, blame,
                             failure types and gate verdicts; collects OTLP like fiden collect)
  fiden seal      [migrate | add F | refresh F | status | report [RUN] | approve]   (held-out cases outside
                             the repo, read only by the gate's own process; verdict-only answers)
  fiden fingerprint [PROJECT]   (what a verdict depends on: test cases, scorer, guards)
  fiden power     [PROJECT]     (could a gate decide at all? from earlier runs; runs nothing; exit 3: no)
  fiden power     [PROJECT] --plan [--gate DIR] [--effect E]   (groups / trials for 80% power, their cost)
  fiden tests generate --to-power [--gate DIR] [--accept]   (held-out cases aimed at failures, new version)
  fiden gate      [PROJECT] --continue DIR   (continue an INSUFFICIENT / INCONCLUSIVE gate on added evidence)
  fiden mcp       [--transport stdio|streamable-http]   (fiden's tools for coding agents; needs fiden[mcp])
  fiden clusters  TRACES.jsonl [--llm SPEC] [--min-fail-rate 0.5] [--blame BLAME.json]
  fiden blame     PROJECT --traces T.jsonl [--component NAME ...] [--stronger-config NAME:KEY=VALUE]
                             [--max-runs N]  (which component caused each failure: counterfactual swaps)
  fiden optimize  PROJECT --component NAME --component-traces T.jsonl ...  (optimize one component:
                             its own cases with the upstream replayed, gated with the end-to-end guard)
  fiden graph     [TRACES.jsonl] [--blame B.json] [--format text|json|mermaid] [--diff A B]
                             (the system graph: components, calls, data flow, per-node stats)
  fiden sandbox   build --traces PROD.jsonl | status | fidelity [PROJECT] | sync --traces NEW.jsonl [--measure]
                             (an environment per case from production traces; how often the unchanged
                             production config reproduces production's outcome; stale after a release)
  fiden improve   PROJECT --traces T.jsonl [--blame B.json] --llm SPEC [--max-runs N] [--max-steps K]
                             [--plan]  (optimize one component at a time in blame order, each gated)
  fiden train export PROJECT --component NAME --component-traces T.jsonl --format sft|dpo --out DIR
                             [--teacher KEY=VALUE]  (training rows from train-split runs only)
  fiden train run --data DIR --base MODEL --name NAME   (LoRA adapter -> local:NAME@DIGEST)
  fiden train register | serve | models   (local open models on 127.0.0.1)
  fiden rescore   [PROJECT] TRACES.jsonl [--out F | --in-place]   (current scorer, recorded outputs)
  fiden show      TRACES.jsonl [--failed] [--limit N]
  fiden export    TRACES.jsonl OUT.atif.jsonl [--format atif|otlp]
  fiden export    CASES.jsonl TESTS.yaml --format promptfoo   (test cases as promptfoo tests)
  fiden otlp      TRACES.jsonl OUT.json
  fiden plugins   [--kind K] [--check]   (platforms, trace sources, sinks, trainers, model providers)

eval, optimize and gate wait out a usage limit that says when it resets, then rerun what it left
unscored (--no-wait leaves it unscored; --max-wait caps a wait, default 6h).

Exit codes (fiden.exit_codes): 0 accepted or done, 1 rejected, 2 inconclusive, 3 insufficient
evidence, 4 optimize stopped (no change could pass); never a verdict: 64 a usage or configuration
error, 70 an internal error (traceback on stderr), 130 interrupted.

PROJECT is `module:attr` or `file.py:attr` naming a fiden Project; it, and every path, defaults
from the nearest fiden.toml (see `fiden init`). An LLM SPEC is `anthropic:<model>`,
`claude-code:<model>`, `openai:<model>[@<base_url>]` or `local:<name>[@<digest>]` (an open model,
fine-tuned or not, served on this machine)."""

from __future__ import annotations

import argparse
import sys

from fiden.cli import (
    blame,
    checks,
    eval,
    gate,
    graph,
    improve,
    issues,
    judge,
    loop,
    mcp,
    monitor,
    onboard,
    optimize,
    plugins,
    review,
    reviewers,
    sandbox,
    seal,
    ship,
    splits,
    tests,
    traces,
    train,
    ui,
    worker,
)


class _Parser(argparse.ArgumentParser):
    """argparse, with a usage error exiting 64 (EX_USAGE) instead of 2, which is INCONCLUSIVE."""

    def error(self, message: str):
        from fiden.exit_codes import USAGE

        self.print_usage(sys.stderr)
        self.exit(USAGE, f"{self.prog}: error: {message}\n")


def build() -> argparse.ArgumentParser:
    """The `fiden` parser: every command, each with its handler as `fn`."""
    ap = _Parser(prog="fiden", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", help="fiden.toml to use (default: the nearest one)")
    from fiden import __version__

    ap.add_argument("--version", action="version", version=f"fiden {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    onboard.register(sub)
    eval.register(sub)
    optimize.register(sub)
    gate.register(sub)
    seal.register(sub)
    mcp.register(sub)
    splits.register(sub)
    checks.register(sub)
    judge.register(sub)
    tests.register(sub)
    ship.register(sub)
    review.register(sub)
    loop.register(sub)
    monitor.register(sub)
    issues.register(sub)
    worker.register(sub)
    reviewers.register(sub)
    blame.register(sub)
    graph.register(sub)
    sandbox.register(sub)
    improve.register(sub)
    train.register(sub)
    traces.register(sub)
    plugins.register(sub)
    ui.register(sub)
    return ap
