# Deterministic checks in CI

An LLM judge is slow, costs money and is noisy. Many judged failures have a mechanical signature,
and those belong in a free check that runs on every pull request.

- **Checks are data, not code.** A check is a kind from a fixed catalog (`regex_absent`,
  `regex_present`, `contains_none`, `max_chars`, `max_count`, `json_keys`, `tool_called`,
  `tool_not_called`, `max_tool_calls`, `not_empty`) plus parameters, stored in a JSON file and
  reviewed like a test. Regexes are length-bounded and nested quantifiers are refused, so a
  generated check cannot hang CI. Projects register their own kinds with `@primitive`.
- **Synthesized from judged traces.** `fiden checks synth` shows a model the judge's failures
  and reasons, and keeps a proposed check only if it fires on no output the judge passed, catches
  failures on held-out examples (split by case group), and catches something the existing checks
  miss. Each kept check records its evidence, including the 95% upper bound on its false-alarm
  rate. Edit a check by hand, then validate it again.
- **Before the judge.** `with_checks(scorer, "fiden_checks.json")` fails an output on a check
  without calling the judge. The checks are part of the test fingerprint.
- **A ratchet in CI.** `fiden checks ci` runs the agent and applies only the checks. Each check
  lists its known failures; only new ones fail the build, and only if they reproduce on re-runs.
  `--update` drops known failures that now pass, so the baseline only tightens. See
  [`templates/github/fiden-checks.yml`](https://raw.githubusercontent.com/sonnysideupp/fiden/main/templates/github/fiden-checks.yml).
