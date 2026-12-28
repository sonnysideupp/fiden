# Exit codes

What every `fiden` command exits with (`fiden.exit_codes`). The verdict codes 0 to 3 are the ones
fiden has always used; 64, 70 and 130 are never a verdict.

| code | meaning |
|------|---------|
| 0 | ACCEPTED, or the command succeeded |
| 1 | REJECTED (`fiden checks ci`: new failures) |
| 2 | INCONCLUSIVE: no verdict either way (unscored runs, over `--max-runs`) |
| 3 | INSUFFICIENT_EVIDENCE: the test split could not show any change to be better |
| 4 | `fiden optimize` stopped before searching: no change could pass the gate (`fiden verify`: could not read a side) |
| 64 | usage error: a bad flag or value, a mistake in fiden.toml, a project that isn't there (`fiden train run`: rows changed since export, an unknown backend, a Python without the backend's library such as `$FIDEN_MLX_PYTHON`, free disk under `--min-free-gb`; `fiden plugins --check`: a plugin that does not load) |
| 70 | internal error: fiden or the project's code crashed (the traceback is on stderr; `fiden train run`: a training run that started and produced no adapter, with a one-line reason and the trainer's log path) |
| 130 | interrupted (Ctrl-C) |

64 and 70 are never a verdict, so a crash can't read as REJECTED or a typo as INCONCLUSIVE. A CI
step that reads the code should also check gate.json's `verdict` agrees (the workflow template does).

Before 64 and 70 existed, a usage error exited 2 (argparse's code, which read as INCONCLUSIVE) and a
crash 1 (which read as REJECTED). The [certify workflow template](https://github.com/sonnysideupp/fiden/blob/main/templates/github/fiden-certify.yml)
believes a verdict code only when gate.json says the same verdict, and fails the check on any other
code as "the gate did not finish".
