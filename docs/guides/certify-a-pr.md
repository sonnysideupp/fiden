# Certify any PR

Every observability platform now proposes fixes (LangSmith, Arize, Braintrust, Langfuse), and coding
agents write them too. Whoever wrote a pull request, fiden can certify it with the same held-out
gate, on the base branch's test set:

```bash
fiden gate app.py:project --base main --head my-branch --out gate --comment gate/comment.md
```

- **Any change.** `--base` and `--head` are git refs (or directories holding a checkout; `--head .`
  is the working tree, uncommitted edits included). Each ref is checked out in a temporary
  `git worktree`, removed with `git worktree remove` afterwards. The project is loaded from each
  side as that commit has it, with its own build, config and code version, so a prompt edited in
  code, a new verifier, a model swap and a config edit are all just a change.
- **Each side runs its own code.** Every agent run happens in a subprocess inside its side's
  checkout (`fiden.certify.WorktreeRunner`): its own imports, files and module state, never the
  other side's. Results are cached per commit, so the base's runs are reused by every pull request
  on it.
- **The test set is pinned to the base.** A head whose test cases, scorer (with every helper,
  class and data it reaches in your modules) or guard suites differ from the base's is rejected
  before anything runs, and the report names the part that changed; `--run-anyway` does not
  override it: a change must not edit the tests that judge it. Land test changes in their own pull
  request first.
- **The base scores both sides.** Each side's agent runs in its own checkout, unscored; then the
  base side's scorer, in the base checkout, scores both sides' outputs. A file the scorer reads at
  run time (a gold answers file) is the base's too, so a change cannot loosen what judges it.
- **Each head is one look.** A head's fresh runs on the test cases are one look at the test set
  ([the test-set ledger](../concepts/test-set-ledger.md)); the same head gated again from the cache
  is not.
- **The report says what changed:** the files, and the prompts, models and parameters found
  changed, in the config, in prompt files, and in string and number constants in Python files
  (`SYSTEM_PROMPT = ...`, `model="..."`, `temperature=0.2`). A prompt built at run time is only a
  changed file. The terminal, `gate.json` (`diff`) and the pull-request comment all show it.
- `--candidate` stays the way to gate a config-only change on the current checkout. With
  `--base/--head` it names the config the head's code runs (default: the head's own), for a change
  that is both a commit and a config: `fiden optimize --proposers code` prints the command for its
  winner. `--max-runs N` caps the agent runs either gate may make: a gate that needs more runs
  nothing and is INCONCLUSIVE.

Both sides run in the current Python environment, so a head that adds a dependency needs it
installed. The agent code is imported from each side's checkout, including a `src/` layout
installed in editable mode from the caller's checkout.

**In CI**, [`templates/github/fiden-certify.yml`](https://raw.githubusercontent.com/sonnysideupp/fiden/main/templates/github/fiden-certify.yml) (not in the installed
package: `curl -O https://raw.githubusercontent.com/sonnysideupp/fiden/main/templates/github/fiden-certify.yml` into `.github/workflows/`) runs on every pull request: `fiden power` first (it
runs nothing), then `fiden gate --base <the PR's base commit> --head <the commit under test>`, posts
the verdict as one pull-request comment that updates in place, and uploads `gate.json`. ACCEPTED
(shown better) passes the check, REJECTED (shown worse, or not safe) fails it, and INCONCLUSIVE and
INSUFFICIENT_EVIDENCE (can't tell) fail it too, with the comment saying what would settle it: how
many more groups, or a staged rollout. `FIDEN_UNDECIDED: neutral` passes them with a warning
instead. The model
usage-limit wait is capped at `FIDEN_MAX_WAIT` (30m) and the runs at `FIDEN_MAX_RUNS`. Nothing is
hardcoded: the agent's provider keys come from repository secrets (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, or whichever your agent and judge read; add them to the gate step's `env`), and
the comment is posted with the workflow's own `GITHUB_TOKEN`. Pull requests from forks get neither,
so the gate runs on branches of the repository itself.
