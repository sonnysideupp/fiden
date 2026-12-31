# Optimize and gate

```bash
fiden eval      app.py:project                 # score + failure types
fiden clusters  traces.jsonl --llm anthropic:claude-sonnet-5-5
fiden optimize  app.py:project --proposers sweep,reflect --llm anthropic:claude-sonnet-5-5
fiden gate      app.py:project --candidate .fiden/latest/config.json   # exit 1 rejected, 3 no power
```

Exit codes are in the [exit-code reference](../reference/exit-codes.md): 64 (usage) and 70 (a crash)
are never a verdict.

Each outcome records the version of the scorer that gave it (`outcome["scorer"]`, a hash of its code
and data). After a scorer fix, `fiden rescore traces.jsonl` scores the recorded outputs again,
without running the agent, writes `traces.rescored.jsonl` (or `--in-place`), and lists the verdicts
that changed and how many scores were stale. `TraceStore` skips lines that aren't traces, so the
result cache's files in `.fiden/cache/` load directly.

`fiden clusters` reads failures against the passing runs. A span error that passing runs show
about as often (a step re-prompted after a parse error) is not a cause and does not name a type; a
tool output much more common in failures (a lookup answering "I don't know") groups the failures
after it, whatever the scorer said. Each type lists that evidence ("in 14/14 failing runs, 18/106
passing") and one unmasked example; near-identical labels merge without a model, and `--llm` gets
the same counts.

Optimized prompts can absorb wrong facts from training runs (a flag attributed to the wrong
command, a setting that does not exist), and nothing in the search checks them against the agent's
tools or docs. So `report.md` has a "New factual claims introduced by this change" section: every
sentence the change adds to a text parameter that names a code span, flag, identifier, URL, path or
number, with those named, for the reviewer to check (`claims` in `run.json`). It makes no model call;
few-shot demo blocks are left out, since they are copied from passing runs.

`gate --out DIR` writes `gate.json` with every check, each test case's score on both sides with its
trace ids (changed cases first), and paired intervals for latency, model calls and tokens per run.
The same gate runs as a test with `fd.assert_gate` (see [pytest](pytest.md)).

Proposers:

- **`sweep`** is coordinate search over discrete parameters: retrieval depth, retry budgets, and which
  model each component uses.
- **`reflect`** shows an LLM the failing *training* traces, grouped by failure type, and asks for
  targeted edits to text and knobs: one reflective mutation of the current best per round. Each
  type is shown through the failure context (below): a few of its runs with the spans the evidence
  implicates in full.
  Proposals outside the search space are dropped. A text parameter is edited, not retyped: the
  model returns `{"append": ...}` or `{"replace": <exact span>, "with": ...}` and fiden applies the
  edits to the current text, so a 15k-char prompt stays intact around a one-line change. An edit
  whose span is not in the text exactly once is rejected; the model may still write a short text
  out in full.
- **`gepa`** is full GEPA (below): a pool of prompts evolved on training minibatches.
- **`fewshot`** is MIPROv2's demos plus instruction proposal (below), searched together.
- **`code`** has a coding agent (Claude Code, on your plan) change the agent's source in a git
  worktree; the candidate is the commit, run from its own checkout (below).

Every proposed text (reflect and its rules, GEPA rewrites, few-shot instruction variants) is checked
before it is raced. It is rejected, with the reason in the log, when it holds a placeholder instead of
the text (`<EXISTING system_prompt verbatim, with this bullet added>`, "rest unchanged", "... same as
before") that the original does not contain, or when it cuts a text over 1,000 chars to under half
its length and its rationale (for a few-shot variant, the prompting tip it was written under) does
not say it means to shorten it: "reflect: rejected proposal: system_prompt shrinks the text from
15,400 to 991 chars (6%) without saying it means to shorten it".

Proposers only see training data. Each gets a view of the search with every validation result
removed, and the searching ones (`gepa`, `fewshot`) run candidates through `state.train`, which
refuses any case outside the training split and charges every run to `--max-runs`, keeping back the
gate's runs and the runs needed to validate what they return. Their finalists then go through the
same validation selection and the same gate as any other candidate; a finalist already run on every
training case is not raced again. `report.md` and `run.json` record which proposer produced each
candidate (`origin`, with its `meta`) and the runs each proposer used, by phase
(`cost.by_proposer`: `search`, `race`, `val`).

## The failure context

`reflect` and `code` see each failure type (`fiden clusters`, read against the passing runs)
through a few of its training runs, and in each run the spans the evidence points at are shown
whole, not as one-line summaries:

- a span error the run did not recover from, unless passing runs show it about as often;
- a span showing a pattern the contrast singles out: a tool output much more common in failures, or
  any other step's output (`component needs_clarification returned 'true': in 20/20 failing runs,
  0/23 passing`), which is how a code path that fails without erroring shows up;
- with `--blame blame.json` (from `fiden blame`), the calls to the component whose swap fixed the
  largest share of these failures above its chance floor (re-running it as is);
- when nothing stands out, the span that gave the run its answer.

Each run also shows its input, output, expected value, the scorer's verdict with its reason (an LLM
judge's reasoning) and failure label, and a one-line-per-span outline with the shown spans starred.
Budgets: `span_chars` per span (6,000 for reflect, 8,000 for code), `total_chars` for the whole
context (30,000 and 60,000), as `ReflectiveProposer(span_chars=, total_chars=)` and
`CodeProposer(span_chars=, total_chars=)`. Runs are picked round-robin over the failure types, so one
type's large spans cannot crowd out the others. The context is a pure function of the traces: the
same failures give the same text (`fiden.optimize.context.failure_context`).

## Code changes

Some failures no prompt can fix: a gate function that asks a needless clarifying question, a parser
that drops a field, a retry loop that gives up early. `--proposers code` has a coding agent read the
failing runs and the agent's source and write a patch, and judges the patch like any other
candidate.

```toml
# fiden.toml
[optimize.code]
editable = ["agent/gates.py", "agent/prompts/"]   # the only paths it may change (files, "dir/", globs)
read = ["../shared/src"]                          # read-only roots, e.g. a library outside the repo
model = "claude-code:sonnet"                      # or claude-code:opus
max_proposals = 1                                 # coding-agent sessions per round
mode = "fix"                                      # or "architect": may add one new structure
timeout = 1800                                    # seconds per session
copy_ignored = [".env"]                           # git-ignored files each worktree needs
hidden = ["data/eval/test_*.yaml"]                # what it may not read: your held-out cases
```

`mode = "architect"` is for failures the model itself makes (a column it invents, a filter it forgets, a
tool argument it misspells), which no small fix moves: the coding agent may add one new structure per
proposal (a check that feeds back exactly what is wrong, a tool, a view or helper, a retrieval step, a
verifier sub-agent) and is told to prefer the cheapest one. The gate reports latency and tokens per run
next to quality, so a structure that costs more than it gains is visible before anyone merges it.

```bash
fiden optimize --proposers code            # or sweep,reflect,code with --llm
fiden gate --base <base sha> --head refs/fiden/code/<sha> --candidate .fiden/latest/config.json
```

Paths are relative to fiden.toml. Each round, for the current best (the commit HEAD was at when the
search started, until a code candidate wins), fiden:

1. makes a fresh `git worktree` at that commit (with the `copy_ignored` files);
2. writes a brief: the failure context of the training runs (never validation or test), BEHAVIOR.md,
   the current config and search space, the editable and read-only paths, the earlier code proposals
   of this search and how they did, and the rules: change only editable paths; small, general
   changes (no case ids, no copied test inputs or expected outputs); fail open; explain the change in
   `.fiden-proposal/rationale.md`;
3. runs Claude Code in the worktree, non-interactively: `claude -p --model M --tools
   Read,Grep,Glob,Edit,Write --permission-mode acceptEdits --add-dir <read roots>`, with edits to the
   read roots denied, no shell, no web tools, no MCP servers or user settings, and
   `ANTHROPIC_API_KEY` removed so it runs on your signed-in plan. On macOS the session runs under
   `caffeinate -i` (when it is on PATH), so the Mac does not sleep mid-session. A session that fails
   transiently (the Mac slept mid-response, a rate or usage limit of the plan, an overloaded API, a
   network error) runs again in a fresh worktree after a short wait (15 s, then 60 s), at most twice,
   and the log says so; a timeout or any other error drops the proposal. It may not read (Read, Grep or Glob)
   the main checkout (it works in its worktree), the project's work dir (the result cache holds
   every validation and test run), fiden's scratch directories, or the `hidden` paths, both where
   they are and in its worktree. Name the files that hold your held-out cases in `hidden`: fiden
   cannot tell which source files hold a test split, and a change tuned on test cases it has read
   would pass the leak check without copying a single literal. A custom coding agent receives the
   same list as `run(..., hidden=)`; one whose `run` takes no `hidden` argument runs with a warning;
4. polices the result. A proposal is dropped, with the reason in the log, when it adds, changes or
   deletes any file outside `editable` (git-ignored files included); when an added line names a case
   id or holds a case's input or expected output (any split; strings of 16 characters or more, ids
   with a digit or separator). An expected value the repository already held at the base commit,
   outside its case and test data, is the agent's own vocabulary and does not count: a tool name that
   a case's expected actions list and the tool schemas define. Case data here is the project file,
   the `hidden` paths, files under a `test`, `tests`, `eval`, `evals` or `fixtures` directory or named
   like a test, and any file that holds a case's id or input. A case id or input always counts. It is
   also dropped when the commit changes the test set (the same check `fiden gate
   --base/--head` refuses to run past: cases, scorer and what it imports, guard suites, error rules)
   or any case at all; or when the project no longer loads at the commit;
5. commits the change in the worktree (no hooks run) and keeps it as `refs/fiden/code/<sha>`.

The candidate is that commit plus a config: the commit's own config, the changes the search had made
so far, and an optional config delta the agent may write to `.fiden-proposal/config.json`
(`{"<param>": <value>}`; declared parameters only, checked against the commit's search space). The
`.fiden-proposal/` directory is read and removed before the diff check, never committed.

A code candidate runs from its own checkout: a fresh worktree of the commit, the project loaded
there, every run made in a subprocess inside it, every output scored by the base project's scorer,
exactly as `fiden gate --base/--head` runs a head. It is raced on train, chosen on validation and
gated on test like a config, and its runs count against the same `--max-runs`. Simplification also
tries the winner's config change without its code. The report's Change section shows the commit and
its diff, `--out` writes `code.patch` and `code.json` (commit, ref, base, files, the gate command),
and `fiden gate --base <base> --head <ref> --candidate config.json` judges it again. The `fiden loop`
shippers make their branch on top of the commit, so the pull request carries the code diff.

The final gate uses the design `[gate]` in fiden.toml names (`--design` overrides it, as for `fiden
gate`): with `design = "paired-v2"` a code winner is judged with paired-v2, its base arm on the base
commit and its candidate arm on the winner's checkout, interleaved run for run
([fast gates](fast-gates.md)). `--estimate` counts the gate's runs as that design plans them, and the
optimizer sets them aside from `--max-runs` the same way. `--out` also writes the gate's `gate.json`.

Each session's brief, reply and patch are kept in `.fiden/code/<time>-<n>/`. The base runs on your
working tree and candidates on commits, so tracked files must have no uncommitted changes (fiden
refuses to start otherwise). In Python, `CodeProposer(project, Checkouts(spec, start), editable=[...])`
takes any `CodingAgent` (an object with `run(brief, cwd=, read=, timeout=) -> AgentReply`) in place
of Claude Code.

## GEPA

`--proposers gepa --llm ...` (Agrawal et al., 2025). The proposer keeps a pool of configs with each
one's score on every training case. Each iteration it picks a parent from the Pareto front (the
candidates that are best on at least one case; dominated ones are pruned, the rest sampled in
proportion to how many cases they win), picks one text parameter (round-robin, or the one the
failing spans point at), and shows an LLM the parent's runs on a minibatch of three training cases:
inputs, steps, output, the scorer's feedback (`outcome.detail`, an LLM judge's rationale, its failure
label) and BEHAVIOR.md. The prompt states the parameter's length limit (`Param.max_chars`) and the
current length; a rewrite that still comes back too long gets one cheap call asking for it shorter,
and is dropped only if that fails too (`stats.shortened`, `stats.too_long`). The rewritten parameter
joins the pool only if it beats the parent on that minibatch, and is then scored on all of train. After each accepted mutation a merge is tried: two
Pareto candidates from different lineages that changed different parameters are combined
parameter by parameter, and kept if they score at least as well as the better parent on a few
cases where the parents differ, against their nearest common ancestor. When the budget runs out,
the best pool members by training mean are the finalists, each described by its own step first ("#4
merge of #2 and #3 (...); built on #1 edit ..."), with every step of its lineage in the report.

Use it when the agent's behavior lives in prompts, and failures are varied enough that one round of
reflection does not cover them: the Pareto pool keeps a prompt that fixes a minority of hard cases
alive instead of averaging it away. It spends rollouts freely, up to whatever `--max-runs` allows
(without a budget it stops after 30 iterations; `GEPAProposer(max_iterations=, max_rollouts=)` in
Python). Where it differs from the paper: the Pareto set is the training split (validation stays
the engine's), the parent's minibatch scores come from its earlier runs instead of a re-run, only
text parameters are mutated (knobs are the sweep's), and the final pick is made on validation by
the engine. The module docstring (`fiden/optimize/gepa.py`) has the details.

## Few-shot demos and instructions (MIPROv2)

`--proposers fewshot [--llm ...]` (Opsahl-Ong et al., 2024). Demos are bootstrapped from the
current best's **passing** training runs: the input, the agent's final output and a compact
excerpt of its steps. Training case groups are split in two: demos come from one half, the search
is scored on the other, so a demo is never graded on its own case. Validation and test cases never
become demos. With `--llm`, one call per text parameter proposes instruction variants grounded in a
sample of training inputs, outputs and feedback, a summary of the agent (its parameters, the shape
of a run) and BEHAVIOR.md, each under a different tip (concise, descriptive, persona, ...); without
one, only demos are searched. The search runs successive halving over (instruction variant × demo
set) per text parameter on growing training minibatches, adding after each rung the combination
of each dimension's best value so far (a factored model like the univariate TPE MIPROv2 uses). The
finalists must beat the current best on the search half, and are then scored on all of train. The
search keeps back, from the start, what its finalists need afterwards (their runs on the rest of
train and their validation), so every finalist it returns gets validated.

The report's "Few-shot search" section lists every combination scored, with the instruction
variants and demos it used and its score on each rung, and a summary by kind of change (neither,
instructions only, demos only, both) on the first rung, where every combination ran on the same
cases: the search's own evidence on whether demos or instructions did the work. The simplify step's
demo ablations (below) measure it on validation.

Which parameters get demos: instruction-like ones. A name with `role`, `name`, `title`, `persona` or
`label` in it gets none (agents render a role as "You are {role}" or use it as a coworker's name); a
name with `instruction(s)`, `prompt`, `system`, `description`, `goal` or `task` gets them; any other
text parameter gets them when its base text is at least 200 characters
(`FewShotProposer(min_demo_chars=)`). `Param(..., demos=True)` or `demos=False` decides it for one
parameter. Every text parameter still gets instruction variants.

Where demos go: if the space declares a text parameter `<param>__examples`, demos are written there
and the instruction is left alone (your agent decides where they go in its prompt). Otherwise they
are appended to the instruction between `[fiden:examples]` and `[/fiden:examples]` lines. A later
search replaces that block, and `fiden.optimize.text.strip_block(text, "examples")` removes it.

Use it when a model does better from seeing correct runs than from rules, for example for output
formats, tool-call shapes or house style, and when passing training runs exist to copy from.

## Rules from failure types (InferRules)

`--rules` makes `reflect` add one candidate per round, and makes every `gepa` mutation write
numbered rules (from the failure types it sees) into a `[fiden:rules]` block at the end of an
instruction instead of rewriting it. The rest of the prompt stays verbatim, a later induction
replaces the block, and the simplify step can revert it exactly. Use it when you want edits a
reviewer can read rule by rule.

## Head to head

Run each optimizer alone with the same budget and compare the reports:

```bash
for p in sweep reflect gepa fewshot; do
  fiden optimize app.py:project --proposers $p --llm anthropic:claude-sonnet-5-5 \
    --max-runs 2000 --rounds 10 --out .fiden/h2h-$p
done
```

`--max-runs` caps all agent runs, the gate's included (they are set aside first), so every run
ends with a verdict. Runs read from the result cache count against it like runs made now, so the loop
is fair as written: the first optimizer makes the base config's runs and the gate's base runs, the
next ones reuse them, and every one is charged the same for them and searches with the same budget.
Each report's Cost section says how many runs were charged, how many were made, and how many reused.
Warming the cache before a head-to-head saves time, not budget. `gepa` and `fewshot` spend most of it in their own search in the first round;
`sweep` and `reflect` spend it over rounds, so give enough `--rounds` that the budget, not the round
count, is what stops them. The "runs charged by proposer" line in each report says what was actually used.

**Stronger search overfits more.** GEPA and the few-shot search try many more candidates than one
reflective edit, and the more you try, the likelier one of them looks better on a small validation
set by chance. That is why the choice is made on validation and then checked, once, on test cases
nothing in the search saw: a lucky winner is rejected by the gate, not shipped. When the test split
is too small to certify anything, the power check says so before the search starts, and the gate
says INSUFFICIENT_EVIDENCE instead of a verdict; more test case groups, not a stronger optimizer,
is the fix then.

Candidates are raced on the training cases and abandoned early once their paired CI against the
incumbent is entirely below zero. Every evaluation is cached by config, cases, scorer and code
version, so the baseline is never paid for twice. A cached run is free in time and money but not in
budget: `--max-runs` charges it, so how far a search gets never depends on what the cache held.

Before the gate, the winner is simplified on validation, one step at a time, and a step that scores
no lower than the best so far is kept. When the winner carries few-shot demos, the first two steps
drop every demo, then keep only the demos (instructions back to base): they say whether demos or
instructions did the work. Then each changed parameter is reverted to its base value in turn. A
proposal that changed four settings when two did the work ships as a two-setting change. Each step
costs at most one run of the config on the validation cases (stopped early once clearly worse; no
training runs), and the steps run only while the budget has room: the ones it has none for are named
in the log with what they would cost. `fiden simplify app.py:project --candidate
.fiden/latest/config.json --max-runs N` runs the steps on their own later (validation runs only) and
writes the simplified `config.json`, which then goes through `fiden gate` like any candidate. Pass
`simplify=False` to skip this.
