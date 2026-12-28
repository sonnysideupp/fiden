# Judge audit

An LLM judge measures everything else, so its mistakes become the optimizer's target. The most common
one needs no labels to find: **the judge was not shown what the agent saw**. A judge given the
question and the answer, but not the tool results, fails correct answers as "unsupported", and a
prompt change that makes the agent repeat its evidence in the answer "improves" the score.

## Without labels: in `fiden start`

`fiden start` checks every failed verdict that carries a reason (a platform evaluator's comment, an
annotation's explanation, or fiden's own judge):

- **Contradicted reasons.** A reason that says support was missing ("not supported by the
  documents", "no evidence", "cannot be verified") while the facts it cites (numbers, ids, quoted values)
  are in the agent's tool results. On the bundled demo: "10 of 40 failed verdicts say support was
  missing; 10 of them cite facts that are in the agent's tool results".
- **The judge's input**, when it is known (`--judge-view file.py:fn`, the judge of `--project`, or
  fd.llm_judge's own view for verdicts it made): the share of the facts in the tool results that the
  judge's text contains, the views that leave tool calls out, and the failed verdicts that cite facts
  the judge was never shown.

Neither needs a person: both compare text the run already holds. They find a blind judge, not a
wrong one; for that, label a sample.

## With labels

The LLM judge measures everything else, so an optimizer can learn to please the judge instead of
people. `fiden.judge` keeps it honest with a small number of human labels:

- `fiden judge label --traces ...` shows a random sample of judged outputs without the judge's
  verdict, so the verdict cannot anchor the labeler.
- `fiden judge calibrate` reports agreement, Cohen's kappa, and false-pass and false-fail
  rates with confidence intervals, plus the pass rate corrected for the judge's errors.
- `ppi_mean` and `ppi_paired` use prediction-powered inference: the judge scores every output,
  people label a random sample, and the estimate is unbiased for what people would say. The paired
  form checks a candidate's gain, so a gain only the judge sees is caught.
- `judge_project` turns the judge into a fiden project, scored on agreement with the labels,
  so the optimizer can find the cheapest judge model and rubric that still agrees with people.
- `fiden judge audit` needs no labels. It checks whether the judge sees what the agent saw: for
  each judged trace it compares the facts in the tool results and the output (numbers, ids) with
  the text the judge was given, and counts the failed verdicts that say support was missing where
  the judge's view lacked the evidence. The view defaults to `fd.llm_judge`'s own prompt (for a
  [DeepEval metric](../integrations/deepeval.md), the test case fields it reads); for another
  outside judge, pass `--view file.py:fn`, a function that renders a trace the way that judge's code
  does. On a production chat agent whose judge cut tool results to 900 characters, the audit found
  that the judge saw on average 55% of the facts in the tool results, and that 172 of its 262
  failures said support was missing on turns where its view lacked the evidence. `fd.llm_judge`
  now shows tool results whole while the run fits a 24,000-character budget, and cuts each result
  to an equal share past it.
- Fewer labels, aimed where they tell the most. `fiden judge reference --grader file.py:fn` grades
  every output with a reference judge (ideally a stronger model from another family than the agent's,
  shown the whole run) twice, with a third vote on a split. `fiden judge plan -n 30 [--check
  file.py:fn]` picks the outputs to label: mostly *disputed* ones (the reference votes split, or the
  reference, the production judge and an optional code check disagree), a few *agreed* ones, each
  with its stratum weight. `fiden review` serves that plan in its label queue. `fiden judge
  agreement` then estimates each grader's agreement with people over all outputs from the weighted
  labels, so oversampling the hard cases does not bias it. A reference judge that agrees with people
  well (kappa >= 0.8) can grade from then on, with a small random spot-check.
