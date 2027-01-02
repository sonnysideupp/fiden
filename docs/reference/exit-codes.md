# Exit codes

What every `fiden` command exits with (`fiden.exit_codes`). The verdict codes 0 to 3 are the ones
fiden has always used; 64, 70 and 130 are never a verdict.

| code | meaning |
|------|---------|
| 0 | ACCEPTED: shown better (or the command succeeded) |
| 1 | REJECTED: shown worse (paired-v2: the mirrored one-sided permutation test at the harm level, half of alpha by default; paired-v1: the CI's upper bound below 0 with a significant sign test, or early stopping showed it worse), or not safe (a guard shown worse beyond its margin, a must-pass or case-regression check failed, the test set was changed or is used up) (`fiden checks ci`: new failures) |
| 2 | INCONCLUSIVE: shown neither better nor worse (a wide interval, too few groups, a guard suite too small to rule out harm, unscored runs, infra errors, over `--max-runs`). gate.json's `inconclusive` says what would settle it |
| 3 | INSUFFICIENT_EVIDENCE: the test split could not show any change to be better |
| 4 | `fiden optimize` stopped before searching: no change could pass the gate (`fiden verify`: could not read a side) |
| 64 | usage error: a bad flag or value, a mistake in fiden.toml, a project or input file that isn't there, a missing setup step (no trace platform configured, no judge view, outside a pull request) (`fiden train run`: rows changed since export, an unknown backend, a Python without the backend's library such as `$FIDEN_MLX_PYTHON`, free disk under `--min-free-gb`; `fiden plugins --check`: a plugin that does not load; `fiden gate`: the val check refused a candidate config, nothing run) |
| 70 | internal error: fiden or the project's code crashed (the traceback is on stderr), or a service fiden reads or writes could not be reached (a network failure: refused, unresolved, reset; one line, no traceback) (`fiden train run`: a training run that started and produced no adapter, with a one-line reason and the trainer's log path) |
| 130 | interrupted (Ctrl-C) |

gate.json's `finding` reads the verdict in one word: `better` (ACCEPTED), `worse` (REJECTED) or
`inconclusive` (INCONCLUSIVE, INSUFFICIENT_EVIDENCE). Anything but ACCEPTED exits non-zero, so a CI
step that only checks for 0 never merges a change that was not shown better. For an INCONCLUSIVE
gate, `inconclusive` holds `kind` (`runs`: some runs could not be used, so rerun them; `power`: no
change could pass; `evidence`: the runs were made and did not settle it; `guard`: the test split showed
the change better, and a guard suite was too small to rule out harm or show it), and for `evidence` also
`smallest_gain` (the gain a gate on this test set detects 80% of the time if the cases are steady, the
number `fiden power --plan` gives), `smallest_gain_if_flaky` (the same if they are as flaky as a real
agent's, when it differs), `groups_needed` (about how many groups
would settle a gain the size of the one observed, or the one measured on validation) and
`next_step` (add cases and `fiden gate --continue`, or check it in a staged rollout). For `guard` it
holds `guards` (each undecided guard's `groups`, `groups_needed`, `more` and `to_show`) and
`next_step`: add that many cases to the guard and gate again. The test split's runs come from the
result cache and are decided at the same alpha; the grown guard changes the test set's fingerprint,
so the [ledger](../concepts/test-set-ledger.md) counts the re-gate as one more look.

64 and 70 are never a verdict, so a crash can't read as REJECTED or a typo as INCONCLUSIVE. A CI
step that reads the code should also check gate.json's `verdict` agrees (the workflow template does).

Before 64 and 70 existed, a usage error exited 2 (argparse's code, which read as INCONCLUSIVE) and a
crash 1 (which read as REJECTED). The [certify workflow template](https://raw.githubusercontent.com/sonnysideupp/fiden/main/templates/github/fiden-certify.yml)
believes a verdict code only when gate.json says the same verdict, and fails the check on any other
code as "the gate did not finish".
