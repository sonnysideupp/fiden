# An LLM judge

When there is no checkable answer, `fd.llm_judge` is a ready scorer:

```python
judge = fd.llm_judge(
    "anthropic:claude-sonnet-5-5",
    rubric="Resolves the customer's request with exactly the right changes, within policy.",
    policy=open("docs/agent_policy.md").read(),  # optional: the rules the agent works under
)
project = fd.Project(..., scorer=judge)
```

With no `policy=`, the judge reads `BEHAVIOR.md` (see below); `policy=""` turns that off.

## BEHAVIOR.md: the intended behavior, written once

Put what the agent should and should not do in `BEHAVIOR.md` beside `fiden.toml` (or name another
file with `behavior = "docs/agent.md"`). The judge uses it as its policy, `fiden clusters --llm`
names failures against it, `fiden tests draft` and the loop add it to the drafting brief, and the
reflective, GEPA and few-shot proposers are asked to move the agent toward it. It is part of the judge's version, so
editing it changes the gate's fingerprint and invalidates cached verdicts. Without the file nothing
changes.

- **What it reads.** The rubric (a case's own `meta["rubric"]` or `expected["rubric"]` wins), extra
  `criteria=[...]`, the policy, a reference answer when the case has one, the request, every tool call
  with its result, and the reply. `render=(case, output, trace) -> str` replaces the run section for
  conversations or outputs the default does not show well.
- **The prompt is in the open** (`fiden/judge/scorer.py`): outcome first, then every action, then
  every claim against the tool results; no credit for length or tone; text from the run is treated
  as data, not instructions.
- **Strict reading.** The verdict is JSON (pass/fail, a reason, a confidence, and for a fail a
  short name for the problem, such as "refund sent to the wrong card", which becomes the run's
  failure label so failures group by what went wrong). An unreadable reply is
  asked for once more, then the run is recorded as unscored rather than failed.
- **Cached** by the exact prompt in `.fiden/verdicts.sqlite`, so an unchanged output is never judged
  twice.
- **Measured.** On 40 τ-bench retail runs that passed, each also shown with one realistic error
  planted in the agent's last change (a requested item dropped, a different variant, a different
  payment method, while the reply still claims success), the default prompt with Claude Haiku caught
  all 40 errors and passed 37 of the 40 originals (judge-v3; false-fail 95% CI 3-20%). The three it
  failed are borderline runs where Haiku's verdict varies between calls: judged three more times
  each, the earlier prompt (judge-v2, which passed all 40 the first time) passed them 7 of 9 times
  and judge-v3 6 of 9. Sonnet caught fewer dropped items (1 of 4, judge-v2). Against τ-bench's own reward agreement is only about 60%, and the reason
  matters: most runs the reward fails did exactly what the simulated customer asked in the
  conversation (the simulator strayed from its hidden instructions), so no judge reading the
  conversation should fail them. Check the judge on your own labels before trusting it
  (`fiden judge calibrate`). Scripts: `judge_mutants.py`, `judge_eval.py` in the τ-bench harness.
- **Part of the tamper check.** The judge model, rubric, criteria and prompt are in the fingerprint:
  a pull request that loosens the judge fails the gate.
