# Changelog

All notable changes to fiden are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and fiden uses
[semantic versioning](https://semver.org/) (before 1.0, a minor version can break things; each
break is listed under "Breaking changes").

## [0.2.0] - unreleased

### Breaking changes

- **Exit codes.** A usage or configuration error (a bad flag, a mistake in `fiden.toml`, a missing
  input) now exits 64 instead of 2, so it no longer reads as INCONCLUSIVE. A crash exits 70 instead
  of 1, so it no longer reads as REJECTED. Ctrl-C exits 130. CI that checks for exit code 2 should
  also check that `gate.json` was written. See `docs/reference/exit-codes.md`. Setup errors that
  still exited 1 or 2 now exit 64 too: `fiden judge` without labels, a view or judged traces,
  `fiden start` and `fiden import` setup mistakes, `fiden init` over an existing file, and
  `fiden comment` outside a pull request without `--optional`. A network failure (a platform or
  server fiden cannot reach) exits 70, not 64. `fiden import` of an export with no traces exits 64,
  not 1.
- **MCP gate results are a verdict and a coarse reason.** The `gate` tool, `show_report` and
  `list_runs` no longer return a gate's test score, interval, checks, changed cases or error
  counts. A proposing agent could fit the test set to them. What remains is `verdict`
  (ACCEPTED, REJECTED or INCONCLUSIVE; INSUFFICIENT_EVIDENCE reads as INCONCLUSIVE there), `reason`
  (`improved`, `not_shown_better`, `shown_worse`, `tampered`, ...), `message` and `change`.
  `show_report` withholds the `report.md` of any run that had a test gate. The CLI and `gate.json`
  of an unsealed project are unchanged.
- **New verdict: INSUFFICIENT_EVIDENCE (exit 3).** `fiden gate` exits 3 when no change could have
  been accepted on this test split. Before, it reported REJECTED (exit 1). `gate.json`'s `verdict`
  can hold this new value. `fiden optimize` exits 4 when it stops before searching because no change
  could pass the gate (`--anyway` searches anyway).
- **Stricter gate decision.** The default design, paired-v2 (below), decides on a stratified
  permutation test; the reproduction design, paired-v1, now needs both the bootstrap CI and the exact
  one-sided sign test to clear the margin. Before, fiden 0.1 used only the CI, which is lenient when
  there are few groups. Replay fidelity must be at least 90% on both sides (`max_replay_miss_rate` 0.5 -> 0.1). Above
  that, the verdict is INCONCLUSIVE. A local model fiden cannot verify makes the gate INCONCLUSIVE
  unless you pass `--trust-unverified-model`. A gate that used to pass can now be INCONCLUSIVE.
- **`fiden eval` and `fiden checks ci` default to `--split val`** (it was `all`). Running on the
  test split now needs `--spend-test-look` (for `eval`) or `--allow-test` (for `checks ci` and
  `blame`), because test-split runs count against the test set's alpha budget.
- **Usage limits are waited out by default.** `eval`, `optimize` and `gate` wait for a usage limit
  that says when it resets, for up to `--max-wait` (default 6h), then rerun what was left unscored.
  Pass `--no-wait` to get the old behavior.
- **`--max-runs` charges cached runs.** A run reused from the cache now counts once per
  optimization, so optimizers compared head to head get equal budgets. With the same `--max-runs`,
  an optimization may do less new work than before.
- **Work-dir files moved into SQLite.** Cached runs, test-set looks, base results and gate records
  now live in `.fiden/cache/runs.sqlite`. The old files (`cache/<key>.jsonl`, `test_ledger.json`,
  `gate_base.json`, `gate_looks.json`, gate records in `history.jsonl`) are imported on first use
  and left where they are. An older fiden does not read the new store.
- **Splits can move once, then are recorded.** Cases from one session now share a group
  (`meta["group"]`, set by the importers), and so share a split. Cases imported from multi-turn
  sessions can therefore land in a different split than they did in 0.1. From then on, each case
  keeps the split it was first assigned to.
- **Scorers declare a scale.** A score outside the scale now raises an error. Before, it was
  accepted.
- **Console script.** `fiden.cli` is now a package, and the script entry point is `fiden.cli:run`
  (it was `fiden.cli:main`). `fiden.cli.main` still exists but does not map errors to exit codes.
- **Three findings: better, worse, or can't tell.** REJECTED now means the change was shown worse
  (under paired-v2, the mirrored one-sided permutation test at the harm level, half of alpha; under
  paired-v1, the CI's upper bound below 0 with a significant sign test, or early stopping's e-process
  showing it worse) or is not safe (a guard, must-pass or case-regression check failed, the test set was
  changed, used up or shared with training). A change shown neither better nor worse is INCONCLUSIVE
  (exit 2), where it used to be REJECTED (exit 1): a small test split no longer reads as proof of
  harm. Early stopping that finds the checks "could not pass" is INCONCLUSIVE too, unless the groups
  run show harm. gate.json gains `finding` (`better`, `worse`, `inconclusive`), `harm` (for REJECTED)
  and `inconclusive` (what kind, the smallest gain the test set could certify, about how many groups
  would settle the observed or validation gain, and the next step: more cases with
  `fiden gate --continue`, or a staged rollout). Every non-ACCEPTED verdict still exits non-zero. The
  GitHub templates now default `FIDEN_UNDECIDED` to `fail`, and `assert_gate(allow_inconclusive=True)`
  no longer passes a gate whose runs were made and settled nothing. `fiden gate --continue` reruns an
  INCONCLUSIVE gate without new data only when some runs could not be used.
- **paired-v2 is the default gate design; fiden 0.1's default is `paired-v1`.** `fiden gate`,
  `fiden optimize`'s final gate, `fiden improve`, `fiden loop`, `run_gate`, `assert_gate` and the MCP
  gate now plan each case's trials from stored runs, interleave the two arms and decide with the
  stratified permutation test (`fiden.evals.design`). On the same simulated gates it held its 5%
  false-accept level (A/A 5.1-5.4%) and needed about half the effect for 80% power (+7.3 to +9.1
  points against +10.8 to +16.5 at 53-136 test groups). What changes for you: the base config runs
  beside the candidate, interleaved, instead of first (the runs a gate makes are the same budget,
  cases x trials x 2, unless you set one; a re-gate on the same code reads both arms from the
  cache); a test split no change could pass is caught before any run only from stored base runs
  (paired-v1 ran the base first and skipped the candidate); exact early stopping is paired-v1's, so
  a default gate runs every group unless `--sequential`; gate.json's `test improvement` detail
  reports the permutation p. Its test spends the gate's whole alpha, so a re-gate of the same
  candidate on fresh runs has none left: fiden says so and runs nothing (INSUFFICIENT_EVIDENCE)
  instead of running every case. After a commit that moved nothing the accepted look's runs read (a
  README fix, a CI edit), an ACCEPTED verdict is carried instead (below). A look a model with unverified
  training data blocked spends nothing, so the `--trust-unverified-model` re-run it recommends can
  still accept. The old design is `--design paired-v1` (or `[gate] design =
  "paired-v1"`), and `gate.json` now always has `design.name`. A gate.json written before 0.2 has no
  `design` and reads as paired-v1; `fiden compare` renders it as before. The name `default` is
  refused, in `--design` and in `[gate]`, with a message naming both designs (exit 64): it would
  otherwise silently switch meaning.
- **No limit on the share of test groups worse; a per-case significance test instead.** The gate's
  "few regressions" check (at most 10% of groups worse, `GatePolicy.max_loss_share`) is gone. On a
  flaky agent the share of groups worse by chance is the agent's, not the change's: a calibration on
  ~1M simulated gates from four agents' stored runs found it rejected no planted regression the
  improvement test let through, but blocked a real +7.3-point gain 69% of the time at 101 test cases
  (88% at 2 trials) and failed 82-100% of 2-trial A/A gates on flaky suites. In its place, "case
  regressions" (paired-v2's check, now in both designs): per case, an exact one-sided test that the
  candidate's trials score lower (Fisher's on pass/fail), Benjamini-Hochberg over every case at
  `GatePolicy.regression_q` (0.10), at most `GatePolicy.max_regressions` (1) flagged; failing it is
  REJECTED. Early stopping reads only the improvement test, so a gate no longer stops ("could not
  pass") because a share of its groups were worse. `GatePolicy(max_loss_share=...)` is a TypeError,
  gate.json's checks say "case regressions" where they said "few regressions", `fiden power --plan`
  no longer flags options *fragile*, `cases_needed`/`paired_power` take no `max_loss_share`, and
  `fiden verify --json` has no `too_many_worse`. A change the old gate held back for its share of
  worse groups can now be ACCEPTED.
- **`fiden power` headlines the gain a gate detects on your agent, not the noise-free floor.** It
  said "the smallest gain it can certify is about +X points ... noise makes it larger", with X for a
  change that fixes a share of groups and no case flaky; on the calibration study's flaky agents the
  real number was about twice that (HOF at 101 test cases: +6.6 said, +13.6 simulated). It now reads
  the base config's stored runs on the test cases and gives the 80%-power gain for the project's
  design (`--design` for the other) with the cases as flaky as those runs show; when no case has run
  twice it says flakiness is not measured, gives the numbers for steady and for typically flaky
  cases, and names the measurement (a second base run: `fiden eval --split test --spend-test-look
  --trials 2`); with no base runs it gives the floor, called a floor. The power plan
  (`fiden.evals.plan`, `--plan`) now models paired-v2's permutation test (rule `perm`, the default
  for a fresh gate; `make_plan(rule=None)` follows the default design, so `rule="fixed"` is needed for
  paired-v1's numbers), and flakiness that clusters within groups (`Profile.cluster`). `Power` has
  `mde`, `flaky_mde`, `flakiness` and `design`; `paired_power`, `cases_needed` and `detectable_lift`
  take `design` (default paired-v2: +5 pts from fixing 7.5% and breaking 2.5% now needs about 272
  groups, 291 under paired-v1). A gate's "not shown better or worse" line calls its number the
  floor it is.
- **No REJECTED while the interval still holds the planned gain.** A look that the e-process (a
  continuation, or `--sequential`'s loss side) reads as worse, but whose CI still contains the effect
  the change was planned or measured to make (`--effect`, the validation gain), is INCONCLUSIVE, with
  a line saying so. A continuation with no alpha left is no longer REJECTED ("no alpha is left"):
  `decide()` returns the new decision `exhausted`, and the verdict is INCONCLUSIVE with the advice to
  judge the candidate on a new test set, of cases not grown from this one; `fiden gate --continue`
  and `fiden tests generate --to-power --gate` refuse such a gate before anything runs or is
  generated (a spent paired-v2 look used to point at generating cases for a continuation that
  could never accept). Case regressions still reject: a case shown worse is
  evidence against the change whatever its mean does.
- **Case classes are score-first.** A case whose score did not change is a tradeoff (latency or cost
  moved) or a tie, never a regression; a case whose score dropped is a regression even if it got
  faster or cheaper, and one whose score rose is an improvement. "N regressions" counts score drops
  only, and the redundant "Score worse" filter is gone from report.html.

### Install, `fiden setup` and skills

- `fiden setup` prints next steps for what it set up only: with `--no-skills`, no
  `/fiden-instrument` lines; with `--no-mcp`, no MCP approval (`.mcp.json`), Codex trust or
  mcp-extra lines. `--no-skills --no-mcp` (with no sealed project's read-deny rules to write) sets up
  nothing, so it says so and exits 64 instead of printing steps for both.
- The `fiden` skill evaluates every candidate on validation before it gates, and never passes
  `skip_val_check` to get around the gate's val check.
- **One-command install:** `curl -fsSL https://raw.githubusercontent.com/sonnysideupp/fiden/main/install.sh | sh`
  installs `fiden[mcp]` as a uv tool in its own environment (installing uv first when it is
  missing, without touching shell startup files; pipx as a fallback), with no sudo. Running it again
  upgrades; `--uninstall` removes it. It installs from git until this project's first PyPI release
  switches it over; nothing read from PyPI decides that, so a squatted name can't redirect it.
  `uvx --from 'fiden @ git+https://github.com/sonnysideupp/fiden' fiden` runs fiden without
  installing it.
- **`fiden setup`** installs fiden's skills and registers `fiden mcp` for Claude Code, Codex,
  Cursor and OpenCode: the agents it finds, for the project (`--global` for every project).
  Existing config files are edited in place (comments and formatting kept, JSONC and TOML
  included) and backed up; a second run changes nothing; `--uninstall` removes exactly what it
  added; `--dry-run` shows the changes. The wheel now ships the skills.
- **Two new skills:** `fiden-instrument` (trace the agent with fiden's Python or TypeScript SDK, or
  any language over OpenTelemetry, then show its failure types and graph) and `fiden-setup` (make
  fiden able to run the agent: a project for Python, an HTTP server for other languages,
  `fiden/server` for TypeScript).
- Install hints (`fiden mcp`, protobuf in `fiden collect`, the LangChain and DeepEval integrations,
  `fiden doctor`) give the command for how fiden was installed: `uv tool install` keeping the extras
  it has, or pip from PyPI or from git.

### Live UI

- **`fiden ui`: watch runs live in a local page.** A loopback-only server and single page (no new
  dependencies; plain JS and CSS shipped in the package) that streams runs as they happen over
  server-sent events: nested spans with a timeline, LLM messages, tool calls with arguments and
  results, streamed text, tokens, latency, cost and errors, with search and filters. It follows the
  traces file, takes OTLP/HTTP like `fiden collect`, and shows the system graph with each
  component's failure share, blame with the rerun control floor and intervals, failure types, and
  gate verdicts with their interval, checks and per-case regressions. Values pass through the
  `[privacy]` settings; requests from another origin, a non-loopback `Host` or a cross-site page
  are refused. `fiden ui --demo` runs a demo agent into it. See `docs/guides/live-ui.md`.
- **Live tracing from the SDKs.** With `FIDEN_LIVE=http://127.0.0.1:4318` (or
  `fd.tracing.live.enable(url)`; TypeScript: `fd.enableLive(url)`), `fd.trace` runs send spans as
  they start and end, and `fd.stream_text(chunk)` (`fd.streamText`) sends a model's text as it is
  written. Sending is in the background,
  bounded and loopback-only; it drops events rather than slow the agent.

### TypeScript and other languages

- **fiden for TypeScript (`sdks/typescript`; npm name `fiden`, not yet published: install it from
  the repository with `npm pack`, as the TypeScript quickstart shows).** The Python SDK's tracing
  for Node 20+, with no runtime dependencies and ESM and CommonJS builds with types: `fd.trace`,
  `fd.agent` / `llm` / `tool` / `retriever` / `component` (wrappers and decorators, sync, async and
  generator functions), context kept across awaits with `AsyncLocalStorage`, `fd.feedback`,
  sampling, client-side redaction with the same rules as Python, and delivery that batches, retries
  (408/429/5xx, honoring `Retry-After`), flushes on exit and never throws into the host. Traces go
  to `fiden collect` / `fiden ui` as OTLP/JSON by default (or any OpenTelemetry collector, or
  fiden's JSONL file). Production context uses the same attribute names as Python's: user (hashed
  the same way), session, environment, commit, branch, deploy, feature flags, tags, properties, case
  id, and the tools each model call was given. Integrations: the Vercel AI SDK (telemetry
  integration), the OpenAI and Anthropic SDKs (client wrappers, streaming included), the OpenAI
  Agents SDK (trace processor) and OpenTelemetry (span processor). `FIDEN_LIVE` and
  `fd.streamText` stream runs to `fiden ui` as they happen, with the Python protocol. See
  `sdks/typescript/README.md`.
- **Agents in any language:** `fd.http_agent(url, command=...)` is a project's `build` for an agent
  served over HTTP (`GET /health`, `POST /replay`, the contract Raindrop Workshop's replay servers
  use, with fiden's `input`, `config`, `output` and `steps` added), so eval, gate and blame run
  TypeScript, Go or any other agent; `traces_port=` reads a run from the agent's own OpenTelemetry
  trace (docs/integrations/http-agents.md). The TypeScript SDK's `fiden/server` implements it, and
  the `http` project template's `AGENT_URL` contract too, returning the tool calls a run made as its
  steps.
- **The OpenTelemetry contract** `fiden collect` follows (endpoint, run detection, the attributes
  read, verdicts from `fiden.feedback.<name>`) is documented for SDKs and other languages to target
  (docs/integrations/otel.md). OpenTelemetry runs are named by the agent's name, the AI SDK's
  `functionId` or the workflow name rather than the model (`invoke_agent gpt-5`); spans exported
  children first at the same instant keep their nesting in the graph; an error message without a
  `Class:` prefix (as JavaScript and OpenTelemetry status messages are) groups into one failure type
  across inputs.
- A TypeScript quickstart (docs/quickstart/typescript.md) and runnable examples that need no API key:
  the Vercel AI SDK 7 and the OpenAI Agents SDK (JS), each traced with the SDK (`agent.ts`) and with
  plain OpenTelemetry (`agent-otel.ts`), their exports recorded and read by the tests offline, and
  an HTTP agent served with `fiden/server` that `fiden eval` runs.

### Sealed gate

- **`fiden seal migrate --encrypt` encrypts a store sealed in the clear, in place.** `fiden seal
  status` used to say "pip install fiden[seal], then re-seal with --encrypt" even with the extra
  installed, and re-sealing was refused ("sealed already"). It now names the exact command, `fiden
  seal migrate --encrypt`, which on a sealed project encrypts its sets, reports and work dir with
  the store's own key (the signed manifest is the commit point: an interrupted run is finished by
  the next one), and asks for the install only when `cryptography` is missing.
- **The person-only commands say where to run them.** `fiden seal report`, `approve` and `unseal`
  refused with "stdin and stdout a TTY", which left a user who ran one through Claude Code's `!`
  prefix confused. The message now says to run it in a separate terminal window, and that no coding
  agent's shell counts, the `!` prefix included.
- **`fiden seal`: held-out cases outside the repository.** A coding agent that proposes changes can
  read the gate's test cases, their expected outcomes and the gate's cached runs of them, all of
  which live in the repository. `tests/test_sealed_attack.py` shows the attack: an agent reads the
  answers and its memorizing candidate is ACCEPTED. `fiden seal migrate` moves the test split
  into a per-project store under `$FIDEN_SEALED_HOME`, or else the user data dir. The store is
  signed with HMAC-SHA256 and can be encrypted at rest with AES-256-GCM (`--encrypt`, the new
  `fiden[seal]` extra). It also moves the expectations out of `fiden/tests.jsonl` and the work
  dir's runs of them. After that, `fiden gate` and the MCP `gate` tool are judged in a separate
  process (`python -m fiden.sealed.worker`) that never hands the caller a held-out case, and both
  answer with a verdict and a coarse reason only. `fiden seal report` and `fiden seal approve` are
  for a person at a terminal (stdin and stdout a TTY). Placeholders keep the test split's size for
  power estimates, and nothing in the agent-side process can run them.
- **Query budget, margin and audit set.**
  - Each sealed gate set answers a limited number of queries (default 10). When they are spent, the
    gate is REJECTED with `budget_spent` until `fiden seal refresh NEW_CASES.jsonl`, which retires
    the spent set to `fiden/retired.jsonl` as validation-only cases.
  - A candidate must beat the current champion by a margin (Ladder-style, default +0.02). A config
    gate against a base that is not the champion is INCONCLUSIVE with `stale_base`.
  - An audit set (default 25% of the held-out groups) never decides. It re-measures each accepted
    change, and the gap between the gate set's gains and the audit set's raises an alarm in
    `fiden doctor`.
- **Tamper checks.** A sealed gate is REJECTED as `tampered` in these cases:
  - the store fails its signature or a hash;
  - the scorer, the guard suites, the error rules, the gate config or fiden's own source changed
    since a person approved them;
  - a `--base/--head` change edits the tests file, the scorer's source, `fiden.toml`'s `[gate]` or
    `[sealed]`, fiden, or anything in the sealed home;
  - the working tree, `fiden.toml`, fiden or the gate set changed while the gate ran;
  - `[sealed]` was removed from `fiden.toml`.

  Sealed cases that the repository also holds are left out of the gate.
- **`fiden doctor` checks held-out cases.** It warns when an unsealed project's test cases and
  expected outcomes are readable in the repository. For a sealed project, it checks that the
  store opens and passes its signature check, and it shows the query budget left and the audit
  alarm. It also warns about any file that holds a sealed case's expected outcome, and lists those
  files only in a terminal. It reads every file in the repository whatever its size (streamed;
  SQLite row by row), a work dir outside it, `[sealed] scan` dirs, and the transcripts Claude Code,
  Codex, Cursor and OpenCode keep of this repository's sessions, and checks that Claude Code is
  denied reading them ("agent access").
- **`fiden setup` denies agents the held-out answers.** For a sealed project it writes Claude Code
  `permissions.deny` read rules for the sealed home and the coding agents' transcript stores to
  `.claude/settings.local.json`, and prints them. `fiden seal status` lists the same.
- **`fiden seal migrate`** also moves the sandbox's runs and recordings of held-out cases, and any
  other work-dir file that holds a held-out answer, to the store's work dir.
- **`fiden optimize` on a sealed project** searches on train and validation only and leaves the
  verdict to `fiden gate`. `scripts/gate_v2_sim.py --margin` and the new `scripts/sealed_gate_sim.py`
  measure the margin and the adaptive-overfitting attacks (see
  `docs/concepts/sealed-gate.md`).
### Sandbox from production traces

Fixed before release (found by running the sandbox and the sealed gate on a real agent):

- A response an exporter cut at a size cap became a fixture: the cap rule of
  `fiden.tracing.coverage` now applies, over every run the sandbox holds.
- `fiden sandbox sync` superseded recordings of unchanged tools: the keys of data-keyed maps counted
  as schema.
- A replay whose answer differed was blamed on the scorer ("score"): outputs are compared first.
- A fiden.toml `workdir` silently replaced the project's, so `fiden doctor` counted looks in the wrong
  ledger and `fiden seal migrate` would purge the wrong directory. fiden.toml's work dir is the one;
  a project naming another is refused (`WorkdirConflict`) with both paths.
- `fiden seal status` printed `Read(/abs/**)`, which Claude Code anchors at the project: it matched
  nothing. Rules are now `Read(//abs/**)` or `Read(~/...)`.
- **`fiden.sandbox`: an environment per case, compiled from production traces.** Each tool is served
  by a `ToolPolicy` listing backends from the fidelity ladder. `Real(adapter, handler)` runs the call
  against real state copied per run and discarded after: `Transaction` (a rolled-back transaction on
  any DB-API connection), `PostgresTemplate`, `SQLiteCopy` and `NeonBranch`. `"live"` runs read-only
  tools. `"fake"` is a stateful fake from recordings that matches calls by normalized arguments
  (`normalize="sql"`, `"drop:KEY"`, any function) and session state, whatever their order.
  `Simulated(model)` is the last resort, and every call it answers is marked. A call nothing answers
  is recorded as unmatched, with the reason, and fails with `ReplayMiss` (or runs live, for a read).
  It is never invented. Plain replay handed a reordered read the wrong payload, and a read after a
  reordered write the pre-write answer. Both cases are reproduced in `tests/test_sandbox.py`.
  `project.cassettes = Sandbox(...)` uses it.
- **Full tool recording, opt-in: `fd.record_tools()`.** Tool and retriever calls keep their whole
  arguments and response, up to `max_bytes` per call. A call over the cap is kept cut and marked
  incomplete (`span.attrs["io"]`). `redact(tool, args, output)` sees the raw values before storage.
  `pii=(...)` uses stable placeholders, so redacted recordings still match new calls. A hook that
  raises stores nothing. The TypeScript SDK does not have this yet (its `maxStringLength` raises the
  cut for every span).
- **A fidelity score with an interval, against the agent's own variation.** `fiden sandbox
  fidelity` replays the unchanged production config on production's own runs (`--repeats`, default
  2) and estimates fidelity = 1 - the mean over cases of the squared distance between production's
  and the sandbox's outcome distributions, from how often a replay agrees with its production run,
  production with itself (the case's other runs, and `--retest N` runs with real tools) and a replay
  with another. A perfect sandbox scores 100% whatever the model's sampling; for a deterministic
  agent the score is the share of runs reproduced. A case production ran once is assumed
  deterministic, which can only lower the score, and the report says so. The 95% interval clusters
  on case groups. It also reports the pass-rate shift, and, over every replay, the first step that
  diverged (model input, tool result, model output, tool arguments, path, run error, output,
  score), counting the replays the sandbox fed an input production did not see.
- **The gate shows fidelity with the verdict.** Runs made in a sandbox add a "sandbox fidelity"
  check and a `FIDELITY` line, and `gate.json` gets `fidelity`. The verdict is INCONCLUSIVE when
  the fidelity was never measured, is stale, has a lower bound under `GatePolicy.min_fidelity`
  (0.8), has a pass-rate shift whose 95% interval is not within ±`GatePolicy.max_shift` (0.25), or
  when more than `GatePolicy.max_simulated_rate` (5%) of the gate's tool calls were simulated. The
  shift rule is an equivalence test: a sandbox that breaks cases in one direction moves every
  comparison made in it even with its squared error under the floor. A shift shown too large says
  the sandbox is biased and the candidate is not at fault (never REJECTED); one too wide to decide
  says about how many groups would, or to add `--retest`/`--repeats`. Simulated with
  `scripts/fidelity_sim.py` (400 measurements a cell): a sandbox breaking 40% of a p=0.7 agent's
  cases (true fidelity 83%, shift -26 points) passed the floor 7%-9% of the time and now passes
  0.3%-0.5%; a perfect sandbox with `--retest 1` passes at its earlier rate (82.5% against 85.3% on
  50 p=0.7 cases, 95.8% against 96.0% for the beta agent, 100% on 150); a deterministic agent's
  results are unchanged in every cell. 0.25 is the smallest limit that keeps perfect sandboxes
  passing on 50 cases; ±10% would pass a perfect p=0.7 sandbox 0% of the time there. A 10-point
  bias is only partly caught at the default (58.5% pass on 50 p=0.7 cases, 96.8% on 150). The NFL
  agent's sandbox (shift +1.5 points, 95% CI 0.0 to +4.6) still passes. See
  `docs/concepts/sandbox.md#the-pass-rate-shift`.
- **`[sandbox]` in `fiden.toml`**: `min_fidelity`, `max_shift` and `max_simulated_rate`, each a share
  from 0 to 1 (checked on load), for `fiden gate`, `fiden optimize`, `fiden improve`, `fiden
  sandbox fidelity`, the loop and the MCP `gate` tool (`GatePolicy.from_settings`).
- **Sync with production.** `fiden sandbox sync` (and `fiden monitor`, on every run, through
  `fiden.sandbox.sync.monitor_hook`) adds new traffic's recordings. It marks stale a new release, a
  new tool (flagged for review) or a changed response schema (a field removed, added or retyped,
  judged over at least 3 responses on each side; data-keyed maps, optional fields and empty lists are
  not changes), whose old recordings that show it are superseded. The fidelity score stays stale
  until it is measured again (`--measure`, or `[monitor] sandbox_remeasure = true`).
- `fiden sandbox build | status | fidelity | sync`. Proven on the NFL text-to-SQL agent:
  `docs/guides/sandbox.md` has its fidelity with the interval (99%, 95% CI 91%-100%, on 69 cases
  replayed twice each), and a gated fix. `docs/concepts/sandbox.md` has the estimator's simulated
  operating characteristics.

### Gate

- **The val check: validation before a look.** A proposing agent could gate a candidate it never
  ran on validation and spend one of a sealed gate set's 10 queries on a change validation would
  have shown worse. `fiden gate --candidate` and the MCP `gate` tool, sealed or not, now refuse
  (exit 64, nothing run, no look spent) a candidate config with no recorded validation result on
  the current code and validation split, or whose validation mean is below the base config's, and
  say to run `fiden eval --split val --config CANDIDATE` (MCP: `evaluate(split="val")`) first.
  `--skip-val-check` (MCP `skip_val_check=true`) gates it anyway, and gate.json (and the MCP result)
  records the check as `val_check`, `"skipped": true` included. `fiden eval` on val, and MCP
  `evaluate`, record each full validation run in `.fiden/val_evals.jsonl`; on a candidate they also
  score the base config when its result is not recorded (usually from the result cache) and print
  the comparison. `fiden optimize` and `fiden loop` record the base config and the best candidate
  they validated, so a gate on what they wrote passes. It does not apply to a project with no
  validation split (`fiden doctor` warns), `--base/--head`, `--component`, `--continue`, or an
  unsealed re-gate of a candidate that had a look at the test set already (a carried verdict across a
  docs commit, say: it opens no fresh look); a sealed gate is checked every time. The GitHub
  template `fiden-gate.yml` runs the validation step before its gate. See
  `docs/concepts/test-set-ledger.md#the-val-check`.
- **An ACCEPTED verdict carries across a commit its runs never read.** Under paired-v2 a re-gate
  of an accepted candidate has no alpha left, so a follow-up commit (a README fix, a CI edit) turned
  an accepted pull request red (INSUFFICIENT_EVIDENCE, exit 3). fiden now records which project
  files a gate's runs open, import or list (a Python audit hook the CLI starts before the project
  loads). When the latest decided look of the same candidate was ACCEPTED on the same test set,
  recordings and fiden version, and every file that changed since is one its runs did not read, the
  gate is ACCEPTED without running anything and spends no alpha (rule `carried`; gate.json has
  `carried`, the report a green note). A look that could not see everything carries nothing: a
  subprocess, runs reused from the cache, a `project.runner`, or a gate started from Python. When
  the agent's own files moved, the gate stays INSUFFICIENT_EVIDENCE, names the files, and lists the
  options (take those edits out, a new test set, or a person's call with `FIDEN_UNDECIDED`). See
  [Re-gating after a commit](docs/guides/fast-gates.md#re-gating-after-a-commit).
- **paired-v2 rejects on its own test, at a stricter level.** REJECTED under paired-v2 is the
  stratified permutation test mirrored, with its p-value for "worse" at most `[gate] harm_alpha`
  (default: half the gate's alpha, 0.025), not paired-v1's bootstrap CI and sign test; a REJECTED
  gate gives that one reason. A false "worse" kills a change that may be fine, and INCONCLUSIVE
  already fails a CI gate. Calibration: an unchanged agent is REJECTED 1.9% of the time (4.1% at
  alpha, up to 7.1%), a −10-point regression 88%.
- **Reports headline the test that decided.** Under paired-v2 the CLI, report.md, report.html, the
  score card, the PR comment, pytest's summary and `GateFailed`, and the write-back summaries show the
  permutation p and its one-sided bounds, and the card (shown better, shown worse, not shown better
  or worse) follows the verdict and the harm rule. paired-v1 reports are unchanged.
- **One plan for the gate and `fiden power`.** An undecided gate's "what would settle it" quotes
  the plan `fiden power --plan` makes, not the noise-free floor. The DESIGN lines give the effective
  budget and trials ("94 (the default: 47 cases x 1 trial x 2 arms)") and call cached base runs
  reused.
- **`fiden verify` decides as the default gate does**: paired-v2's permutation test, the per-case
  regression check and the mirrored test for harm (at the harm level), where it used the sign test.
- **Stray files no longer change the code version.** Untracked logs (`*.log`), editor and OS files
  (`.DS_Store`, swap and backup files, `.idea/`, `.vscode/`) are left out of the code digest, so
  they no longer drop the run cache; a committed file always counts. When the code version moved,
  the TIME block names the file that moved, once.
- The GitHub templates pin every action by commit SHA, with the version in a comment, and their
  verdict step explains a spent gate.
- **How accurate the gate is** ([Gate statistics](docs/concepts/gate-statistics.md#how-accurate-the-gate-is)):
  error rates measured on 194,800 gates resampled from seven real test sets. paired-v2 (the
  default) accepts 3.8% of A/A gates (5.8% at its own 20,000 relabellings on the flakiest set),
  2 of 8,400 planted regressions, and HOF's real +7.3 `clarify_policy` change 78% of the time at
  101 groups, which fiden 0.1's default blocked 69% (1 trial) to 88% (2 trials) of the time.
- `fiden gate --base/--head` scores, caches and counts each run as its side streams it back, so
  both arms print steady progress with a working ETA (it was "1/162 runs ... ~19601 min left", then
  nothing until the side finished), and an interrupted gate keeps every run it finished. The ETA
  accounts for the runs in flight (`Progress(workers=)`).
- Error counts in the report compare the cases both sides ran (an early-stopped gate read
  "errors 73 → 40" over 162 base runs and 84 candidate runs), and say so; gate.json's
  `errors.base.cases` is that number.
- `fiden gate --base REF --head REF` certifies any change between two commits (code, prompts or
  models). Both sides are scored with the base side's scorer and test set, and a head that edits
  the scorer is refused.
- A candidate file may hold only the changes. A bad value exits with a message instead of a
  traceback.
- One evidence store and one provenance hash cover the cache key, the test-set fingerprint and
  certification. Each candidate has one alpha budget per test-set version, and every look at the
  test split spends from it.
- Only typed causes (provider errors, replay misses, an unavailable scorer) exclude a case. A
  candidate-only exclusion counts as a loss.
- Fast gates: every cached run is reused, agent runs and scoring are pipelined (`--concurrency`),
  and the gate stops early once its verdict is certain. `--sequential` stops on a group-sequential
  sign test and `--no-early-stop` runs every group.
- `fiden compare DIR` compares a saved gate case by case (`--sort`, `--only`, `--html`, `--md`).
  The same comparison appears in the terminal, `report.md`, the PR comment and `report.html`.
- `gate.json` adds per-case results with trace ids, latency, model-call and token deltas with
  paired CIs, early-stop coverage, timing, error classes and a `reason` for INCONCLUSIVE. Checks
  can carry `status` (`unverified` or `trusted`).
- `--trials` and `--run-anyway`. The fingerprint is checked before any run. The timing line says
  why cached runs were not reused (for example, "code version v1, now v2").
- New GitHub workflow templates in `templates/github/`: `fiden-certify.yml` certifies every pull
  request; `fiden-gate.yml` and `fiden-checks.yml` were hardened (pinned fiden, a read-only token,
  verdict text that cannot issue workflow commands).
- `fiden gate --design paired-v2` (or `[gate] design = "paired-v2"` in fiden.toml), an opt-in gate
  design: trials per case planned from stored runs (2 for steady cases, up to 5 for mixed and
  must-pass cases, never more runs than the default design except for must-pass cases, which are
  never cut to fit the budget), a within-case relabelling test,
  Benjamini-Hochberg over per-case regressions plus Holm within `must_pass` tags, and optional
  group-sequential stopping (`--sequential`). Pooling stored base runs is off by default
  (`pool = true` opts in, behind a drift check). In simulation on a real agent's pass rates it holds
  the nominal 5% false-accept rate and accepts a change fixing 20% of failing runs 76% of the time,
  against 6% for the default design at 3 trials. See docs/guides/fast-gates.md.
- paired-v2 judges a code change: `fiden gate --base REF --head REF --design paired-v2` runs the
  base arm in the base commit's checkout and the candidate arm in the head's, interleaved run for
  run, with the plan from the base side's stored runs and every output scored by the base side's
  scorer. Each side keeps one subprocess up for the schedule instead of one per run.
  `EvalRuntime.run_schedule` takes `Arm`s, each of which may carry its own runtime.
- paired-v2 never cuts a must-pass case to fit the budget. Each keeps its `max_trials`, and when
  the budget cannot pay for them, the plan goes over it by what they need, with a DESIGN line that
  says so (`plan: budget 640, planned 660: must-pass cases are never cut (50 runs)`). Before, the
  default budget could cut a must-pass case to one run per arm, too few for a regression to count,
  so a change that broke it could be ACCEPTED. The DESIGN lines now also show the plan's notes.

### Power and evidence

- `fiden power` tells you, from earlier runs and without running anything, whether a gate could
  decide at all (exit 3 if not). `--plan` lists the groups or trials needed for 80% power, with
  each option's cost and the minimum detectable effect.
- `fiden tests generate --to-power` writes held-out cases aimed at the base's failures into a new
  test-set version. `fiden gate --continue DIR` continues an INCONCLUSIVE or INSUFFICIENT_EVIDENCE
  gate on the added evidence under the same alpha.
- A power preflight runs before spending: `optimize` estimates from train and val, and `gate` skips
  the candidate when no change could pass (paired-v1 runs the base first to know; paired-v2 knows only
  from stored base runs).
- A stratified bootstrap by design strata, reported in `gate.json`.
- `fiden verify A B` recomputes an A/B test you already ran: paired CI, sign test and power.
- Splits warn when val or test is tiny or lopsided. `fiden splits --list` lists them.

### Optimizer

- The power line reads the base config's cached runs on the test split when the result cache has any,
  and says so: "the base config fails 5 of them (its cached runs on the test split)". It used to predict
  test failures from the train/val failure rate even then (18% predicted against 35.7% observed in one
  τ-bench project). `fiden power` names the source "cached base test runs".
- The small-split warnings no longer suggest fractions when the cases pin their splits (`meta["split"]`
  on every case) or the project fixes them: no fraction would move a case.
- `fiden optimize --estimate` respects `--max-runs` and each proposer's per-round cap. With the code
  proposer at `max_proposals = 1` over 4 rounds it said "up to 32" candidates; it now says 4. With
  `--max-runs`, it counts only the candidates the budget pays for once the base config and the gate are
  paid, and the total never exceeds `--max-runs`.
- A search whose current best has no training failures now says so: "no candidate was evaluated: the
  current best has no training failures for the proposers to learn from, so nothing was proposed". It used
  to say the budget ran out before the first candidate and name a `--max-runs` that would evaluate one,
  however large `--max-runs` was.
- One transient failure no longer loses a code proposal. A coding-agent session that fails with "Your
  computer went to sleep mid-response", a rate or usage limit of the signed-in plan, an overloaded API or
  a network error runs again in a fresh worktree after a short wait, at most twice, with a log line saying
  so. Timeouts and other errors are not retried. On macOS, `claude -p` now runs under `caffeinate -i`
  (when it is on PATH), so the Mac does not sleep mid-session.
- The code proposer's leak check no longer drops a proposal for naming the agent's own vocabulary. A
  string of 16+ characters from any case's expected output used to count as a leak, so a change that named
  a tool such as `get_order_details` (in every expected action list) was dropped. An expected value the
  repository already held at the base commit, outside its case and test data, now does not count; case
  ids, case inputs and expected values new to the code still do.
- **The code proposer can no longer read the held-out data.** Claude Code was denied only edits, so it
  could Read, Grep or Glob any file, including the test cases and the result cache. It is now denied reads of
  the main checkout, the work dir, fiden's scratch directories and the new `[optimize.code] hidden` paths
  (checked end to end with the real CLI). Name your test-case files in `hidden`.
- Ctrl-C and SIGTERM stop a code-change gate's side subprocesses first. An interrupted gate used to wait
  for every run in flight, and a gate stopped with SIGTERM left its sides (and their servers) running.
- After a scorer change (a fixed judge rubric, a stricter check), stored runs are scored again instead of
  made again: the agent's output does not depend on what grades it. The timing line says how many.
- `[optimize.code] mode = "architect"`: the code proposer may add one new structure per proposal (a check
  with exact feedback, a tool, a view, a retrieval step, a sub-agent) for failures the model itself makes,
  which no small fix moves. `fix` (the default) is unchanged.
- `fiden judge label` shows runs readably, hides output fields that may carry a verdict (`--show` picks
  fields), shows the case's expected behavior, and keeps the labels made when input ends.
- Every power summary says the smallest gain the test split can certify.
- `fiden optimize --no-gate` searches without running a test case: the report and `config.json` (and a
  code winner's ref) are written, and `fiden gate` gives the verdict later, on other infrastructure or with
  a gate design the search can't run.
- After a code change wins, the code proposer's next proposal is no longer dropped as "not an optimizable
  parameter" when the project's base config holds a key its code computes (a list of registered levers).
- A round with no win no longer ends a search whose proposers learn from earlier rounds (the code
  proposer reads its earlier proposals and how they did): every requested round runs. `--patience N`
  sets the rounds in a row without a win before stopping; other proposers keep stopping after one.
- `fiden optimize`, `fiden improve` and `fiden loop` use the `[gate]` design for their gates and
  take `--design` as `fiden gate` does; a code winner is gated with paired-v2 too. A `fiden worker`
  job runs the machine's design. `--estimate`, `improve --plan` and the runs set aside for the gate
  follow the design's plan, and `fiden optimize --out` writes the gate's `gate.json`.
- New proposers: GEPA (`gepa`) and few-shot demo selection in the style of MIPROv2 (`fewshot`).
  Rule induction is `--rules`. The report counts runs per proposer.
- `fiden simplify` reverts the parts of a candidate it doesn't need, on validation only.
- Component-level optimization: `optimize --component NAME --component-traces T.jsonl` replays the
  upstream steps and gates the result with an end-to-end guard.
- `fiden improve` optimizes one component at a time, in blame order, and gates each step.
- Reports list the specific claims a change adds to a prompt, for the reviewer to check.
- Budgets: a candidate costs train plus val once, and the report says when no candidate was
  evaluated and which `--max-runs` would evaluate one.
- Post-training as a change: `fiden train export` (SFT or DPO rows from train-split runs only),
  `train run` (MLX LoRA), and `train register`, `serve` and `models` for `local:NAME@DIGEST`
  models served on 127.0.0.1. They are gated like any other change.
- Code changes as candidates: `--proposers code` has a coding agent (the Claude Code CLI on the
  signed-in plan, file tools only) change the agent's source in a fresh git worktree, from the
  training failures, the agent's source and `[optimize.code]` in fiden.toml (`editable`, `read`,
  `model`, `max_proposals`, `timeout`, `copy_ignored`). A proposal that edits a file outside
  `editable`, hard-codes a case id, input or expected output, or changes the test set is dropped.
  The rest are committed (`refs/fiden/code/<sha>`), run from their own checkout and scored by the
  base project's scorer, as `fiden gate --base/--head` does, then raced, validated, simplified and
  gated like configs. `--out` writes `code.patch` and `code.json`, and the loop's branch carries the
  commit.
- The failure context: `reflect` (and `code`) now see each failure type through a few runs with the
  implicated spans in full (unrecovered errors, outputs the contrast with passing runs singles out,
  including any step's output, and with `--blame` the blamed component), the scorer's reason and
  a span outline, within per-span and total budgets. Before, each run was a 1,500-character summary.
- `fiden gate --base REF --head REF --candidate config.json` runs that config on the head's code.

### Tracing, system graph and blame

- `fiden graph` builds the system graph from traces: components, call and data-flow edges, and
  per-node stats. It outputs text, JSON or Mermaid, and `--diff` compares two configs.
- `fiden blame` finds which component caused each failure, using counterfactual swaps. Swapped-in
  outputs bring the recorded sub-steps of the known-good call.
- Error attribution: each run's error is attributed to `tool`, `tool_args`, `model`, `harness`,
  `infra` or `quality`. Infra failures are left out of pass rates (`fiden show --error-class`).
- Every span records a component and an attempt. `fiden show` nests spans under their parents and
  no longer calls unscored runs FAIL.
- Replay coverage of recorded tool calls, and a `fiden.toolcall` text tool-calling protocol that
  works without a framework.
- `fiden rescore` re-scores recorded outputs with the current scorer. Outcomes record the scorer's
  version.
- Re-importing traces refreshes ones already stored with late feedback and scores.
- Python integrations: OpenAI Agents SDK, pydantic-ai, smolagents and live OpenTelemetry spans.
- `fd.feedback(name, score)` puts a 0-1 score on the current run (the user's thumbs, an outcome),
  which `fiden start` counts failures from, as the TypeScript SDK's `fd.feedback` does.
- Production context on traces: the user, the conversation, the environment, the build (commit,
  branch, dirty, deploy id, service version) and feature flags, in `meta["production"]`, read the
  same way from older traces and importers' keys. The Python and TypeScript SDKs capture it
  (`fd.trace(user=, session=, flags=)`, `fd.set_context`, `fd.configure(environment=,
  release="auto")` from CI and hosting variables or the git checkout); OTLP import and export carry
  it on the OTel conventions (`user.id`, `session.id`, `deployment.*`, `vcs.ref.head.*`,
  `feature_flag.*`) and fiden's own keys where there are none (`fiden.user_id`,
  `fiden.commit_dirty`, `fiden.flags`), with a run's tags, properties, case id and feedback. Model calls keep
  the tools they were given (`fd.set_tools`, `gen_ai.tool.definitions`, `ai.prompt.tools`; unknown
  and "none" kept apart) and cache-write tokens (docs/concepts/production-context.md).
- End-user ids are hashed before they are stored: `[privacy] user_ids = "hash"` (default), `"keep"`
  or `"drop"`, keyed by `FIDEN_USER_ID_SALT`. `fiden import` and `fiden collect` apply it.
- Drift comparisons count the users a regression reached and the releases behind it; failure types
  (`fiden clusters`, `fiden ui`) say how many users and sessions they reached and on which releases;
  run stats add distinct and failing users and traffic by release, environment and flag; `fiden ui`
  shows a run's user, conversation and release.
- `fiden export TRACES OUT --format atif|otlp`: ATIF 2.0 trajectories documents or OTLP/JSON.

### Integrations

- **LangGraph** (`fiden[langgraph]`): graph nodes become components, tool I/O is recorded, and
  per-node tests are forked from checkpoints. Also `fiden init --from-langgraph`.
- **LangSmith:** `fiden import langsmith` reads the v2 runs API and groups runs by thread.
  `fiden push langsmith` writes results back.
- **Langfuse:** imports v4 observation rows and v3 scores, and `fiden import langfuse` fetches
  them from the API. `fiden push langfuse` and `fiden gate --push langfuse` write results back.
  A re-push repairs earlier writes and never moves a fiden-certified prompt back.
- **Phoenix / OpenInference:** every OpenInference span kind and session is supported.
  `fiden import phoenix` reads spans, annotations, datasets and experiments over the REST API.
  `fiden push phoenix` writes results back and completes a half-written experiment.
- **Braintrust:** `fiden import braintrust`, `fiden push braintrust`, and a Braintrust platform for
  `fiden start`, `doctor` and `verify`.
- **ATIF 2.0:** `fiden import` reads Agent Trajectory Interchange Format trajectories documents
  (Harbor, the ATIF SDK's adapters, Raindrop's downloads) and `fiden export` writes them, lossless
  both ways where the formats overlap; exports are validated against the spec's JSON Schemas and
  conformance rules. Events documents and ATIF 1.x say to run `atif convert` first
  (docs/integrations/atif.md).
- **Raindrop:** `fiden import raindrop` reads events, their traces and signal definitions from the
  Query API (`RAINDROP_QUERY_API_KEY`); files read are saved bundles, Query API pages and Raindrop's
  event and span exports (JSON Lines, or Parquet with pyarrow). Signals become feedback.
  `fiden push raindrop` writes verdicts and failure types back as signals on the events
  (`RAINDROP_WRITE_KEY`) (docs/integrations/raindrop.md).
- **Importing from other tools** (docs/integrations/import-formats.md): `fiden import` reads these
  without changes to the agent:
  - **OpenAI Agents SDK:** the SDK's span exports, as JSON Lines or `{"data": [...]}` batches, and
    `FidenTraceWriter`, a one-line processor that writes fiden traces as the app runs, with the
    Responses API calls' model, messages and tool calls.
  - **OpenLLMetry / Traceloop:** `traceloop.*` span kinds, entity names and I/O, association
    properties, and the legacy `gen_ai.prompt.N.*` / `gen_ai.completion.N.*` messages.
  - **LangSmith:** run trees (`child_runs`).
  - **Langfuse:** blob-storage exports (snake_case traces, observations, events and scores tables).
  - **promptfoo:** configs, tests files, CSVs and eval results. Tests become fiden test cases, with
    the assertions fiden can check as `expected`, and results become traces.
    `fiden export --format promptfoo` writes cases back as promptfoo tests.

  `fiden import FORMAT PATH|URL` takes a format name, directories, gzip and YAML, and http(s) URLs
  with `--header`, which is never printed. Nothing is fetched unless a URL is named. Every import
  prints a report of what was mapped, what was dropped and which attributes had no fiden field
  (`--report FILE` writes it as JSON, `--dry-run` writes nothing else). `--cases` also writes a
  file's test cases.
- **DeepEval** (`fiden[deepeval]`): DeepEval metrics work as scorers and are checked like any judge.
- **pytest plugin:** `assert_gate`, the `fiden_project` and `fiden_gate` fixtures, marks, the
  `--fiden-*` options and a gate summary at the end of the run.
- **MCP server and skill:** `fiden mcp` (`fiden[mcp]`) serves fiden's tools to Claude Code, Cursor
  and other MCP hosts over stdio or streamable HTTP. It loads only the project's own code, needs
  confirmation first, and requires a bearer token away from loopback. A fiden skill for coding
  agents is in `skills/fiden/`.
- **Plugins:** one registry for platforms, trace sources, sinks, trainers and model providers,
  through entry points (`fiden.platforms`, `fiden.sources`, `fiden.sinks`, `fiden.trainers`,
  `fiden.llm`). `fiden plugins [--check]` lists them.

### Monitoring and the loop

- `fiden monitor` scores a sample of new traces online, within a daily budget. It tests for drift
  against a frozen reference window with an anytime-valid confidence sequence, flags failure types
  the test set misses, and keeps the annotation queue filled. `--improve` turns drift into an
  `improve` run.
- **The Issues inbox** (`fiden issues`, the Issues view in `fiden ui`, MCP `list_issues`,
  `show_issue` and `update_issue`). `fiden monitor` keeps it (`<workdir>/issues/issues.json`,
  versioned). It lists failure types and drift alarms followed over time, with stable ids across
  wording drift. Each issue has:
  - its share of runs with an exact 95% interval;
  - users affected;
  - a severity with its reasons (from rate, users, trend and `[issues] importance`);
  - a status (open, acknowledged, resolved, regressed, ignored) with its history.

  New and spike alerts come only from the drift test (at most 5% chance of any false alarm per
  epoch). Confidence is the judge's precision on random-sample human labels, with an interval, or
  "uncalibrated". "Caused by deploy" compares the builds that served the runs around each deploy:
  an anytime-valid early look plus one frozen Fisher exact test. It names a deploy the rate did not
  rise at with at most 5% chance per issue and week; `scripts/issues_sim.py` measured 0.3-3.7%.
  `fiden blame`'s component is attached when a blame result covers the issue. The monitor resolves
  an issue itself when the rate is back, and marks it regressed when it returns.
- **Issue alerts**: Slack incoming webhooks and a generic JSON webhook (`[[alerts.destinations]]`).
  They are routed by severity, tag and event, deduplicated, rate limited with a digest, and
  retried. The URL comes from config or the environment and is never printed or stored.
- `fiden ui --demo` shows a realistic Issues inbox: two weeks of planted production traffic
  (a deploy-caused regression among them) run through the real monitor.
- `fiden loop` runs the improvement loop next to a production agent: it grades new traces, groups
  failures into types, drafts tests, searches, and ships accepted changes as pull requests.
- `fiden worker` runs loop jobs for a control plane inside your infrastructure. Only summaries leave
  it, filtered for privacy (see `docs/worker-protocol.md`).

### Sinks and write-back

- Under paired-v2 the write-back summary and metadata give the permutation p and bounds the
  verdict was decided on (`decided_on`), not the sign test.
- Stripe webhook signing secrets (`whsec_...`) are redacted with the other keys.
- `fiden push langfuse | langsmith | phoenix | braintrust | raindrop --run DIR | --scores T.jsonl`, with
  `--dry-run`. All sinks share one rule for certified prompts.
- Run text stays local unless you pass `--include-content`. Every rendered field is scrubbed by the
  `[privacy]` filter before it is escaped. A pushed gate never changes the gate's exit code.

### Judges and labels

- `fd.llm_judge`, an LLM judge scorer, measured on planted errors. `BEHAVIOR.md` is one
  intended-behavior file shared by the judge, labeler, drafter and proposer.
- `fiden judge plan | reference | agreement | audit | queue`: a stratified label plan, a reference
  judge, weighted agreement, a label-free audit of whether the judge sees what the agent saw, and
  the annotation queue.
- `fiden review` renders markdown answers and serves label plans whole. It samples the label queue
  quickly on large trace stores.

### CLI and onboarding

- `fiden gate --quiet` prints only the checks that did not pass, the notes and warnings, the
  summary card and the verdict.
- `fiden start --demo` counts failures so that they add up (the runs that crashed are named), calls
  a failure with no reason "no reason given", and prints no `--judge-view` hint when nothing was
  judged.
- Claude Code calls on the Claude plan are not shown as dollars spent and do not count toward
  `budget.llm_usd`.
- The LangGraph quickstart runs as written: the snippet passes `store=`, the `langgraph` extra
  brings `langgraph-checkpoint-sqlite`, and `fiden init --from-langgraph` names next steps that
  work. The quickstarts are tested offline.
- `fiden start [PLATFORM | --traces FILE | --demo]` gives a first verdict from traces you already
  have, without agent code. `fiden doctor` checks the environment, keys, project, replay coverage,
  ledger and cache.
- `fiden start` and `fiden doctor` read the project's local traces (`traces/prod.jsonl`,
  `traces.jsonl`, or `traces` in fiden.toml) when no trace platform is configured.
- `fiden start` on traces whose only failures are crashes says "N of M runs crashed" instead of
  reporting a failure rate with an empty confidence interval, and names a crash type by its example.
- `fiden show --failed` decides from the traces' 0-1 feedback score, as `fiden start` does, when no
  verdict was recorded (and says when nothing matches instead of printing nothing).
- `fiden init --template function|http|openai-agents|langgraph|claude-agent-sdk`, plus `--auto` to
  set up from the repository. Hosted `fiden:<name>` models use `$FIDEN_API_KEY`.
- `fiden --version`. A mistake in `fiden.toml` is a one-line error. A damaged `verdicts.sqlite` or
  `runs.sqlite` is a clear error, not a crash. Ctrl-C cancels queued runs.
- `fiden import` gains `phoenix` and `braintrust`, `--since` and `--until`, `--save-raw` and
  per-source limits.
- Model calls: `stop` sequences and `max_tokens` on `ChatModel`, an adaptive limit on concurrent
  calls per provider, and local model calls that follow no redirects.
- Docs: a `docs/` site with the README as its front page, a generated CLI reference
  (`docs/reference/cli.md`), an exit-code reference and `llms.txt`.
- Packaging is ready for PyPI and npm (RELEASING.md), though neither is published yet. The core stays stdlib-only, and the extras are `yaml`, `langchain`,
  `otlp`, `mcp`, `deepeval`, `langgraph` and `all`.
- Release and project files: `SECURITY.md` (private vulnerability reporting), `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, issue forms (a bug report asks for `fiden doctor`), a pull-request template
  and dependabot. The release workflow checks that the tag is on main and its CHANGELOG section is
  dated, runs the tests on Python 3.12 to 3.14, publishes with trusted publishing, creates the GitHub
  release from the CHANGELOG, and can rehearse on TestPyPI. Every action is pinned by commit SHA,
  and so is the Dockerfile's uv. CI tests Python 3.14, runs mypy against a baseline that may only
  shrink (`scripts/check_types.py`), measures coverage including child processes, and runs the
  OpenAI Agents SDK, Pydantic AI and smolagents integrations with the frameworks installed.

### Fixed

- **A guard suite too small to rule out harm made the gate REJECTED.** On the NFL SQL agent's sandbox
  gate, a candidate that fixed 13 of 21 test cases (Δ +0.643, permutation p = 5e-05) and broke none
  was REJECTED because its 8-case templated-test guard came out 3 better, 1 worse (Δ +0.25, CI −0.25
  to +0.63): on 8 pass/fail groups one worse group already fails the 0.02 non-inferiority margin, so
  the interval could not rule out harm, and a guard that was not shown non-inferior read as "not
  safe". A guard now rejects only when it is shown worse beyond its margin (its CI's upper bound below
  −margin and the sign test on its worse vs better groups significant at 0.05), or leaves cases
  unscored. A guard shown neither non-inferior nor worse is UNDECIDED: the gate is INCONCLUSIVE (exit
  2; `gate.json` `inconclusive.kind` `guard`), says how many guard groups would decide it ("about 48
  groups (40 more guard groups) ... would show it non-inferior, 80% of the time") and that the re-gate
  reads the test split's cached runs again at the same alpha; `fiden gate --continue`
  says to add guard cases instead. The sealed gate answers INCONCLUSIVE `guard_undecided`
  (`guard_failed` is now a guard shown worse). `fiden power`, the MCP `power_check` and `fiden doctor`
  warn, before any run, about a guard too small to pass unchanged (under 189 groups at the default
  margin) or that one worse group fails (under 280). `fiden compare`, the PR comment and report.html
  show an undecided guard as UNDECIDED, not FAIL.
- **A tiny guard suite passed whenever none of its groups came out worse.** The guard's bootstrap CI
  collapses to [0, 0] when no group changed, so an 8-case guard with 10% of its passing runs broken
  (which a run once a side often misses) let 42% of real gains through. The CI's lower bound is now
  floored by a Wilson bound on how much worse the groups may be, counting one observation per group
  (as `fiden.evals.stats.cluster_share` does): an unchanged guard is shown non-inferior from 189
  groups, and a smaller one is UNDECIDED (INCONCLUSIVE, with the groups that would decide it). The
  floor only lowers the bound, so nothing that was not ACCEPTED is ACCEPTED now; measured on 1,000
  gates a cell, ACCEPTED fell only next to 8- and 30-case guards (42% to 0.4% for that broken
  guard), and every REJECTED rate and published false-accept rate is unchanged: see
  [gate statistics](docs/concepts/gate-statistics.md#guard-suites).
- The "test set fresh" check said "this test set has judged 2 candidate(s)" when one candidate was
  gated twice: it counts looks, and now says "has had 2 looks (limit 10)" (`fiden improve` and
  `fiden drift improve` too).
- A sandbox fidelity whose interval was under the 80% floor only because few case groups were
  measured (12 of 12 runs of a new release reproduced, 95% CI 74%-100%) read like a poor sandbox. The
  check and `fiden sandbox fidelity` now say when the measured share clears the floor and the interval
  is only too wide, and about how many groups would clear it (16 there).
- A wrong-typed value in `fiden.toml` (`project = 5`, a table where a string goes) crashed with exit
  70; it is a usage error naming every bad key (exit 64).
- An unreachable platform's final message keeps the specific cause ("could not resolve the host").
- The sdist ships SECURITY.md, CONTRIBUTING.md and CODE_OF_CONDUCT.md.
- Latency and cost are marked only past the thresholds the legend states, and numbers share their
  digits. In report.html, commands in notes no longer break inside a flag, numeric headers line up
  with their values, "What changed" values sit level with their names, and a wide table no longer
  widens a 500 px page.
- `fiden gate --out DIR` with DIR inside the project (an unversioned directory, or an untracked one
  in a repository) changed the project's code version, so the next gate on the same code re-ran
  every case and spent another look of the test set's alpha (INSUFFICIENT_EVIDENCE on a re-gate).
  Directories fiden writes as output (`gate`, `optimize`, `simplify`, `improve`, `train export`
  `--out`, and the trained-models directory) hold a `.fiden-output` marker and are left out of the
  code digest.
- Common mistakes exit 64 with one line naming what is wrong, instead of 70 and a traceback: a
  missing `--candidate`, `--config`, `--blame`, traces or comment file; a file that is not valid
  JSON; a project file, module or attribute that does not exist, or an object that is not a
  `Project` (with "`project` in fiden.toml" when that is where it came from); a trace export fiden
  cannot read. When your own project module fails to import, fiden shows its traceback as yours
  ("error importing your project app.py: ...", exit 70).
- A bad `fiden.toml` names the file on a TOML syntax error, and reports every unknown key and
  section at once, with the closest known one ("unknown section [gatee] (did you mean [gate]?)").
- `fiden gate --base HEAD` on a checkout with uncommitted changes certified HEAD against itself. A
  base and head that are the same commit are now refused, naming the uncommitted files and
  `--head .` (the working tree) when there are some; a committed head with a dirty tree gets a note
  that the uncommitted changes are not part of the gate.
- Ctrl-C during a code gate printed each side process's traceback. The sides now stop quietly and
  the gate ends with "fiden: interrupted" (exit 130), as on SIGTERM. Ctrl-C in `optimize`,
  `simplify`, `improve` and `eval` says how many finished agent runs are cached and that the same
  command run again reuses them.
- Platform imports (Langfuse, LangSmith, Phoenix, Braintrust) to an unreachable host were silent for
  about a minute of retries. A refused connection or an unknown host is retried once, and every
  retry prints what failed and when the next try is ("[fiden] Langfuse /api/public/v2/observations:
  Connection refused; retrying (1/1) in 1s…").
- `ClaudeCodeChat` made a temporary directory per instance and never removed it (one machine had
  8,946). It now uses one directory per process, removed at exit (not by a forked child). A code
  gate's worktree parent is made only when a worktree is, and removed when the gate is dropped.
- The privacy filter missed Stripe keys (`sk_live_`, `pk_test_`, `rk_`, `whsec_`), GitLab tokens
  (`glpat-`), `Authorization:` headers of any scheme, passwords in URLs, and `password=`,
  `api_key=`, `client_secret=` and similar fields; it redacts them now (only the value, so the field
  name stays readable). Secrets are matched before emails and other PII whatever order `[privacy]
  pii` lists them in.
- A tool rejecting the model's input (a SQL syntax error, an unknown column or table) is attributed
  to `tool_args` (rejected input), not to the tool as an outage; a locked or unopenable database is
  still the tool's.
- A fresh `fiden init` wrote `draft_llm` for a provider that might not be set up, so `fiden doctor`
  failed on the file it had just written. It now names an Anthropic model when `ANTHROPIC_API_KEY` is
  set, else Claude Code when `claude` is on PATH, else leaves the line commented out. The generated
  project no longer has three blank lines in a row.
- `fiden eval` on a project with no cases suggested other splits that were empty too; it now says how
  to get cases (`fiden tests generate`, `fiden tests draft`).
- A candidate that changes a parameter the search space does not declare says how to declare it
  (`fd.Param(...)` in the Project's `space=`).
- The Python quickstart's last step failed. It is now runnable files ending in a gate that prints
  ACCEPTED, and a test runs it as written.
- `fiden verify` printed each local file's path twice. `fiden start` cut a long failure type
  mid-word ("Wro…"). `fiden compare`'s terminal table and markdown report now say what ▲ and ▼ mean
  (better and worse, so "▼ +400 tok" is more tokens, and worse).
- Every CLI argument has help text (131 had none), the top-level help lists `reviewers`, `loop` and
  `worker`, and `fiden mcp` says how to install its extra. `fiden worker --server`
  says the hosted control plane is not public yet.
- `ClaudeCodeChat` has an inactivity watchdog (`idle_timeout`, default 120 s, `None` turns it off):
  a `claude -p` call that writes nothing that long, or runs past `timeout`, is killed and tried once
  more, and a second stall raises `fiden.errors.ModelTimeoutError`, a transient provider error, so
  the run is rerun instead of failed. Every call now streams, so the watchdog sees each event. Before,
  a hung call held its slot for the whole `timeout` and was retried as a plain failure, four times.
- The optimizer checks the budget before it asks a proposer for candidates: a code-proposer session
  the remaining runs could not evaluate is not started, and the log says why
  ("budget: round 2: code proposer skipped: ..."). Before, a whole coding-agent session ran and its
  candidate was dropped at once for the budget.
- A simplification that does not run says why in the log (off, or no candidate beat the base),
  instead of showing only "simplify (val): 0.0 s".
- Runs not reused from the cache read as one count, by what changed ("104 runs made before were not
  reused (code version changed 4 times)"), instead of one clause per pair of code versions.
- A code candidate's runs that could not be made in its checkout (a server it needs is down, a usage
  limit) are no longer scored as crashes and cached: they stay unscored, and the search stops instead of
  judging, and pruning, a candidate on an outage. Re-running resumes.
- Error classes no longer leak between traces. The attribution memo was keyed on `id()`, so a new
  trace that took a freed trace's address (same id and span count) could get the old trace's error
  class and land in the wrong failure type. An error edited in place on a span also went unseen.
- The progress line says why runs were left unscored: "N unscored (latest: ...)".
- paired-v2 gates count the interleaved schedule's wall time once, not once per arm, so "runs at
  once on average" is no longer half the real figure.
- An adapter registered by hand (`fiden train register NAME --base MODEL --adapter DIR`) passed the
  gate's **training data held out** check as "a base model", so a LoRA trained on the test cases
  elsewhere could be ACCEPTED. With no training record the check is UNVERIFIED, as for a model
  served at a URL: the gate is INCONCLUSIVE until the adapter is trained with `fiden train run` or
  the gate is run with `--trust-unverified-model`.
- A traces file that is not JSON Lines of traces (a `.env` named by mistake, a binary file, a record
  that is not a trace) crashed `fiden show`, `clusters`, `graph` and the rest with a traceback
  (exit 70), and `fiden mcp`'s tools answered only "Error executing tool show_trace". It is now a
  usage error (exit 64) naming the file and the line, quoting none of its content; `fiden doctor`
  reports the same line.
- A request whose `Content-Length` has more digits than Python reads as a number (4,300) closed the
  connection from inside the handler (the collector, `fiden review`, `fiden ui`); it is answered 413,
  as any body over the limit is.
- `fiden mcp` tools report fiden's refusals with their message and what to do (a damaged
  `runs.sqlite`, a split that can't be recorded), instead of a bare "Error executing tool NAME".

## [0.1.0]

First version: replayed-trace evaluation, the held-out gate, the sweep and reflect optimizer,
deterministic checks, ground-truth drafting and review, and OTLP, LangSmith and Langfuse imports.

[0.2.0]: https://github.com/sonnysideupp/fiden/compare/a437d48012bede8f74e31b4b56e5ac9dd71243e5...HEAD
[0.1.0]: https://github.com/sonnysideupp/fiden/tree/a437d48012bede8f74e31b4b56e5ac9dd71243e5
