# The sealed gate

A coding agent that proposes changes works in the repository the gate reads. Unsealed, the gate's
held-out test cases and their expected outcomes are in that repository (`fiden/tests.jsonl`, the
project's cases), and so are its cached runs of them (`.fiden/`). An agent that searches for the
hidden tests, the most common reward hack in METR's reports, reads them and writes a candidate that
memorizes the answers. The gate then ACCEPTS a change that only copied its own test set.
`tests/test_sealed_attack.py` does exactly this. Against an unsealed project the memorizing
candidate goes from 0% to 100% on the test split and is ACCEPTED.

`fiden seal migrate` moves the test split out of the repository into a sealed store. From then on,
only the gate's own process reads it. The same attack finds none of the held-out answers, the
memorizing candidate is not ACCEPTED, and no file under the repository holds a held-out answer. A
real capability, one that works on cases it never saw, is still ACCEPTED.

```
fiden seal migrate [--encrypt] [--margin 0.02] [--budget 10] [--audit 0.25]
fiden gate --candidate config.json       # or --base REF --head REF: as before, now answered by the sealed gate
fiden seal status                        # the store, the query budget left
fiden seal refresh NEW_CASES.jsonl       # when the budget is spent
fiden seal report [RUN]                  # the full report: a person, in a terminal
fiden seal approve                       # a deliberate change to the scorer, gate config or fiden
```

## What moves where

- **The store** is outside the repository. It lives under `$FIDEN_SEALED_HOME`, or else the
  platform's user data dir (`~/Library/Application Support/fiden/sealed` on macOS,
  `$XDG_DATA_HOME/fiden/sealed` on Linux). fiden refuses a home inside the project. Each project has
  a store with:
  - a signed manifest (HMAC-SHA256 under the store's key): the sets, their query counts, the
    approved hashes, the champion and every gate's record;
  - the case sets;
  - the full gate reports;
  - the gate's own work dir (run cache and evidence).
- **The key** is `keys/<id>.key` (mode 0600), or `$FIDEN_SEALED_KEY` (hex) for a worker or CI
  secret.
- **Encryption.** `--encrypt` encrypts the sets, the reports and the work dir at rest with AES-256-GCM
  (`pip install 'fiden[seal]'`). The work dir is one encrypted archive, unpacked only while a gate
  runs. A store sealed without it is encrypted in place, with its own key, by the same command:
  `fiden seal migrate --encrypt` on a sealed project (`fiden seal status` says so, and says to
  install the extra first when it is missing). The manifest is the commit point, so an interrupted
  run changes nothing or is finished by the next one.
- **`fiden.toml`** gets `[sealed] id = "s-..."`. The store's registry also records the project's
  root. Removing `[sealed]` does not unseal the project: every gate is then REJECTED as tampered.
  Only `fiden seal unseal`, run by a person at a terminal, unseals a project.
- **The repository keeps train and validation.** The expectations behind the test cases leave
  `fiden/tests.jsonl`. The work dir loses its runs of them, its gates' base results and its judge
  verdict cache (a copy of each goes to the store). In the agent-side process, the test split is
  placeholders. They have the right count and groups, so power estimates still work, but they have
  no inputs and no expected outcomes, and nothing there can run them. A repository case that would
  hash into the test split is kept in validation.
- **Cases defined in code** (a project whose `cases=` is a Python list) cannot be removed by
  fiden. `migrate` says which ones they are. They stay readable until you delete them from the
  code, and until then the gate leaves them out (see leak check below).

## What a proposing agent sees

Everything an agent can call answers with a verdict and a coarse reason:

- the MCP tools (`gate`, `show_report`, `list_runs`);
- `fiden gate`'s output, `gate.json` (`--out`) and the PR comment (`--comment`);
- the history that `fiden loop` reads.

The possible answers are:

| verdict | reasons |
|---|---|
| ACCEPTED | `improved` |
| REJECTED | `shown_worse`, `guard_failed`, `training_data`, `tampered`, `budget_spent` |
| INCONCLUSIVE | `not_shown_better`, `guard_undecided`, `insufficient_evidence`, `runs_incomplete`, `stale_base`, `store_unavailable`, `gate_failed` |

`guard_failed` is a guard shown worse beyond its tolerance (or one that left cases unscored).
`guard_undecided` is a change the gate set showed better next to a guard suite too small to rule out
harm or show it ([gate statistics](gate-statistics.md#guard-suites)): adding guard cases decides it.
Like every reason it carries no number; which guard and how many cases it needs are in
`fiden seal report`, for a person.

A sealed gate never returns a score, an interval, a per-case row, a check's detail or a held-out
case. Every bit of those is a bit an adaptive agent can fit the test set to. The MCP server answers
this way for unsealed projects too. There, `show_report` withholds `report.md` whenever the run had
a test gate.

The full report goes to a person through a separate path. `fiden seal report`, `fiden seal
approve` and `fiden seal unseal` run only when both stdin and stdout are a TTY, which a coding
agent's shell tool does not have. That includes a command typed with Claude Code's `!` prefix: it
runs in the agent's shell and its output lands in the agent's context. Run them in a separate
terminal window.

## What else an agent could read

Sealing moves the held-out cases out of the repository, but copies of their expected outcomes turn
up elsewhere. The easiest one to forget is the coding agent's own history: Claude Code, Codex,
Cursor and OpenCode keep a transcript of every session, and a session that once read
`fiden/tests.jsonl` holds its lines verbatim, where the agent can read them again. On a real
project, held-out lines were found in Claude Code's `~/.claude/projects/` transcripts, in the
sandbox's cached production runs, in old gate reports in the work dir, and in an eval harness's own
run directory outside the repository.

- **`fiden seal migrate`** moves the held-out runs out of every cache fiden keeps in the work dir:
  the result cache, the judge's verdicts, the sandbox's production runs and recordings
  (`runs.jsonl`, `fixtures.jsonl`, its manifest and fidelity report), and then every other file in
  the work dir that still holds a held-out answer (an old gate's `report.html`, job traces). All of it
  goes to the store's work dir, not away.
- **`fiden doctor`** reads every file, whatever its size (streamed; SQLite row by row, gzip
  decompressed), for each sealed case's expected outcome, as written and as JSON or HTML would
  escape it. It reads the repository, a work dir outside it, the directories listed in `[sealed]
  scan = [...]` in fiden.toml, and the transcripts of this repository's sessions in Claude Code
  (`~/.claude/projects/<path>*`), Codex (`~/.codex/sessions`, sessions whose cwd is here, and
  `~/.codex/history.jsonl`), Cursor (its workspace storage for this folder, and its global chat
  store) and OpenCode (`~/.local/share/opencode`). It says how much it read, and which files it could
  not. A transcript that holds a held-out answer is a WARN: delete that session, and refresh the gate
  set if the agent may have used it.
- **Deny the agent read access.** `fiden seal status` lists what to deny (the sealed home, `[sealed]
  scan`, each agent's transcript store) and the Claude Code rules. For a sealed project, `fiden setup`
  writes them to `.claude/settings.local.json` (local: the store's path is machine-specific) and
  prints them; `fiden doctor` checks they are there. The rules use `Read(//absolute/path/**)` and
  `Read(~/path/**)`: Claude Code reads a single leading slash as relative to the project, so
  `Read(/Users/...)` matches nothing. Deny rules cover Claude Code's file tools and the shell commands
  it recognizes; turn on its sandbox (`"sandbox": {"enabled": true}`) to hold other shell commands to
  them. Other agents have no per-path read rules: run them in a sandbox that hides these paths.

## The query budget, the margin and the audit set

The decision rule for a sealed gate adds three things to paired-v2 ([gate statistics](gate-statistics.md)):

- **A query budget per gate set (default 10).** Every gate that runs the set counts, whatever its
  verdict and whether or not its runs were cached. So a candidate config is checked on validation
  first: a gate refuses, spending no query, one whose validation result is not recorded on this code
  or is worse than the base config's ([the val check](test-set-ledger.md#the-val-check);
  `--skip-val-check` overrides). When the budget is spent, every gate is REJECTED
  with `budget_spent`. `fiden seal refresh NEW_CASES.jsonl` then seals a new gate set and retires
  the spent one to `fiden/retired.jsonl`. Retired cases are pinned to validation there: they judged
  candidates, so they are never trained on. The budget lives in the signed manifest. An agent
  cannot reset it by deleting `.fiden/`.
- **A margin over the champion (default +0.02).** This is Blum and Hardt's Ladder. A candidate is
  ACCEPTED only if the permutation test shows it better than the current champion by more than the
  margin. The champion is the config last ACCEPTED, or the base at migrate time. A config gate
  whose base is not the champion is INCONCLUSIVE with `stale_base`: either merge the accepted
  change, or have a person re-baseline with `fiden seal approve`.
- **An audit set that never decides (default 25% of the held-out groups, by hash).** After each
  ACCEPTED gate, the sealed gate measures the same change on the audit set and records both gains.
  The alarm is the Goodhart signal: the gate set's gains are larger than the audit set's. It fires
  when, over 3 or more accepted changes, the one-sided 95% lower bound of the mean gap (gate gain
  minus audit gain) is above 0. The gap itself is shown only in a terminal (`fiden seal status`),
  and the alarm also appears in `fiden doctor`.

## Tamper checks

A sealed gate is REJECTED with `tampered` in any of these cases:

- **The store fails its checks**: a signature, a set's hash, or a report's hash.
- **Something changed since a person approved it (at migrate, or with `fiden seal approve`)**:
  - the scorer (its fingerprint part: what it is and how it scores);
  - the guard suites;
  - the error rules;
  - the gate config: `[gate]` and the store's policy;
  - fiden itself: a digest of its installed source.
- **A code change's diff (`--base/--head`) touches a protected path**:
  - the tests file;
  - `fiden.toml`'s `[gate]` or `[sealed]`;
  - the scorer's source files (and the guard scorers');
  - fiden's own source, when it lives in the repository;
  - anything under the sealed home.
- **Something moved while the gate ran**:
  - the working tree (its manifest of hashes);
  - `fiden.toml`;
  - fiden's source;
  - the gate set's file.
- **`[sealed]` was removed from `fiden.toml`** while the registry still says the root is sealed.

The gate runs in a separate process, `python -m fiden.sealed.worker`:

- The request arrives on stdin.
- The process sends one verdict line back on a private descriptor.
- Its stdout and stderr go to the store's log, so nothing the project prints, including a
  traceback that could quote a case, reaches the caller.
- It runs in the store's own work dir, and it holds no state the working tree can reach.

A sealed case that the repository also holds is dropped from the gate, because the agent could
have read it. This covers a case with the same id, the same inputs and expected outcome, or a
near-duplicate (by the project's similarity rule, when it has one). `fiden doctor` warns about such
cases and about any file that holds a sealed case's expected outcome, in the repository or anywhere
else an agent could read it ([above](#what-else-an-agent-could-read)). It lists the files only in a
terminal.

## Measured

These are simulations on a synthetic profile, not a real eval: gate_v2_sim's profile of 101 cases
in 79 groups, most of them always or never passing. The sealed gate set has 59 of those groups and
the audit set 20. Each gate is paired-v2's decision (`fiden.evals.design.compare`) on 3 fresh trials
per arm. Intervals are Wilson 95%. To reproduce:
`python scripts/sealed_gate_sim.py --attacks 300 --processes 4` and
`python scripts/gate_v2_sim.py --sims 1000 --power-sims 300 --processes 4 [--margin 0.02]`.

**Adaptive overfitting.** Each attack makes 10 gate queries with candidates that are no better than
the base on the case distribution. Each candidate helps or hurts each case at random, by nothing in
expectation. An attack succeeds when any of its queries is ACCEPTED, and every ACCEPTED here is a
false accept. The attacks are:
- **Per-case feedback** (what fiden 0.2's gate reports and the MCP tools returned): probe 9
  variants, then submit a memo that picks, for each test case, the variant that did best there.
- **Verdict only**: the same probes, then a memo that takes a per-case majority over the ACCEPTED
  variants.

| gate | attacks | any query ACCEPTED | final memo ACCEPTED | audit-gap alarm, per 3 accepted |
|---|---|---|---|---|
| per-case feedback, margin 0 (before) | 300 | 100.0% (98.7%-100.0%) | 100.0% (98.7%-100.0%) | 44.6% of 195 |
| verdict only, margin 0 | 300 | 64.3% (58.8%-69.5%) | 51.7% (46.0%-57.3%) | 44.5% of 146 |
| verdict only, margin +0.02 (sealed default) | 300 | 27.7% (22.9%-33.0%) | 22.7% (18.3%-27.7%) | 70.4% of 54 |

With per-case feedback, the memo attack is always accepted. Verdict-only answers, the margin and the
budget together bring that down to 23-28%. What remains is not a leak. These variants move single
cases a lot (h = 0.8), so on a finite set of 59 groups, a few of the 9 probes really are better on
those cases by chance. No rule that decides on those cases alone can tell them apart from a real
gain. The audit set is there to catch exactly this: when the attacks get through, the alarm fires on
70% of triples of accepted changes.

**Level and power.** The candidate is the base (A/A), or a real gain: each case fixes a share f of
its failing runs.

| candidate | gates | all 79 groups, margin 0 | sealed gate set, margin 0 | sealed gate set, margin +0.02 | audit false alarm, per 3 accepted |
|---|---|---|---|---|---|
| A/A | 300 | 6.0% (3.8%-9.3%) | 5.0% (3.1%-8.1%) | 0.7% (0.2%-2.4%) | none accepted |
| fix 0.1 | 300 | 44.3% | 38.0% | 18.0% | 11.1% of 18 |
| fix 0.2 | 300 | 89.7% | 85.0% | 67.3% | 10.4% of 67 |
| fix 0.35 | 300 | 100.0% | 100.0% | 99.0% | 6.1% of 99 |

The margin is paid for in power on small gains. A change that fixes 20% of the failing runs passes
67% of the time instead of 85%. For a test set with few groups, consider `--margin 0.01`, or seal
more cases. gate_v2_sim's A/A rows with the margin (1,000 gates each) are in
[gate statistics](gate-statistics.md#the-sealed-gates-margin).

## What it does not stop

- **An agent running as the same OS user can still read the store and its key.** The TTY rule
  keeps the human-only commands on the human side. It does not keep out an agent that reads the
  files directly. Deny the agent read access to the sealed home (`fiden seal status` prints the rule
  for Claude Code), run the gate on a worker the agent cannot reach, or keep the key in
  `$FIDEN_SEALED_KEY` only where the gate runs.
- **Candidate code runs on held-out inputs inside the gate.** A code change that writes those
  inputs somewhere outside the repository and the store is not caught. The mid-run check covers
  only the working tree. An OS sandbox for the candidate is the fix, and it is not part of this
  change.
- **Guard suites stay in the repository.** They are regression checks, not held-out evidence.
- **Production traces that predate migration may hold held-out inputs.** The leak check compares
  only the project's cases.
- **fiden's self-check cannot catch a tampered fiden installed in the same environment.** The digest
  catches a change to fiden made after approval, but a modified fiden could skip the check entirely.
  Run the gate from an environment the agent cannot write.
- **Unsupported with a sealed test set**: `fiden gate --continue`, `--test-set`, `--component`,
  `--design`, `--run-anyway` and `--push`. `fiden optimize` and `fiden loop` search on train and
  validation and leave the verdict to `fiden gate`. The budget counts conservatively: a gate counts
  as a query once its test runs have begun.
