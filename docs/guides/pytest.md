# pytest

fiden installs a pytest plugin (it loads itself, and does nothing in tests that don't use it).
`fd.assert_gate(project, config)` runs the held-out gate, the same as `fiden gate`: the base config
and the candidate on the test split and every guard suite, the paired confidence interval, the sign
test, the tamper and replay checks. The test fails, with the gate's reasons, unless the verdict is
ACCEPTED:

```python
import fiden as fd
import pytest


def test_prompt_fix_is_proven():
    fd.assert_gate("fiden_project.py:project", ".fiden/latest/config.json")


@pytest.mark.fiden_gate(project="fiden_project.py:project", allow_insufficient=True)
def test_retry_budget(fiden_gate):
    fiden_gate({"max_attempts": 3})  # a dict of changes, or a config.json path
```

```
E       fiden.testing.GateFailed: fiden gate on support: REJECTED: test 61.5% -> 69.2%, Δ +0.077, 95% CI [-0.038, +0.192] over 13 case groups; 2 better, 1 worse
E         change: system_prompt
E         - test improvement: Δ +0.077, 95% CI [-0.038, +0.192], n=13; 2 better / 1 worse, one-sided sign-test p=0.5 (must be <= 0.05)
```

- INCONCLUSIVE (unscored test cases, replays that ran live, a run cap too small for the gate) and
  INSUFFICIENT_EVIDENCE (no change could be accepted on this test split) fail the test by default.
  `allow_inconclusive=True` and `allow_insufficient=True` let them pass.
- `expected_fingerprint=` (from `fiden fingerprint` on the base branch) fails a change that also edits
  the tests or the scorer. A `config.json` from `fiden optimize --out` brings its own fingerprint.
- `--fiden-max-runs N` caps the agent runs each gate may make. Cached results are free, and a gate
  that needs more runs runs nothing and is INCONCLUSIVE. `--fiden-no-wait` leaves runs that a usage
  limit stopped unscored, instead of waiting for the limit to reset.
- The fixtures are `fiden_project` and `fiden_gate`. The project comes from the mark's `project=`,
  else `--fiden-project`, else `fiden_project` in the pytest ini, else `project` in `fiden.toml`. Tests
  that use `fiden_gate` are marked `fiden_gate`, so `-m "not fiden_gate"` skips them.
- At the end of the run, the terminal summary prints each gate's verdict with its confidence interval:

```
================================== fiden gate ==================================
test_agent.py::test_retry_budget
  ACCEPTED: test 38.5% -> 76.9%, Δ +0.385, 95% CI [+0.154, +0.615] over 13 case groups; 5 better, 0 worse
```

**Per-case checks are not a gate.** `@pytest.mark.fiden_case` runs a test once per case, the way
DeepEval's `assert_test` does, and hands it the case already run and scored. Each pass means one
output passed one scorer. A per-case check has no baseline, no interval and no held-out split, so a
row of green cases does not show that a change is better. Use these checks to see failures while you
work; `assert_gate` is the check that means something statistically. They run on the training split
by default (`split="val"`, `"test"` or `"all"` to change it): looking at test cases one at a time leaks
the test set the gate depends on.

```python
from fiden.testing import assert_case


@pytest.mark.fiden_case(project="fiden_project.py:project", scorer=correctness, config={"max_attempts": 3})
def test_case(fiden_case):  # test_case[refund-07], test_case[refund-12], ...
    assert_case(fiden_case)  # fails with the scorer's reason
```
