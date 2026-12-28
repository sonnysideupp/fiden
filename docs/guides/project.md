# Describing the project

```python
project = fd.Project(
    name="support-agent",
    build=lambda config: Agent(config).ask,  # a config dict -> a callable target
    base_config={"instructions": "...", "few_shot_k": 0, "model": "small"},
    cases=[fd.Case("c1", {"question": "..."}, expected=...)],
    scorer=lambda case, output, trace: ...,  # bool, float or fd.Score
    space=fd.SearchSpace(
        [
            fd.Param("instructions", text=True, describe="system prompt"),
            fd.Param("few_shot_k", [0, 2, 4, 8]),
            fd.Param("model", ["small", "large"], model=True),
        ]
    ),
    guards=[fd.Suite("end-to-end", e2e_cases, e2e_scorer)],
)
```

Prefer checkable scorers, such as executing the SQL or running the tests, over LLM judges.

A scorer on a scale other than 0 to 1 declares it, so the gate knows the best and worst score a
case can get (early stopping and power depend on both); `version` marks a change to what it does
that its source does not show (a model behind it, a rubric file). Both are part of the test set's
fingerprint:

```python
from fiden.evals.scoring import declare

scorer = declare(rubric_scorer, scale=(0, 5), version="rubric-2")
```

An undeclared scorer is taken to score in [0, 1]; a graded one gets a warning saying so, and a
score outside the scale stops the gate with an error rather than a wrong verdict.

## Generating more cases

These live in `fiden.evals`:

- **Entity swaps:** `substitute({"team": [["CHI", "Chicago Bears"], ...]})` creates variants by
  swapping an entity consistently in both the input and the expected answer.
- **Paraphrases:** `paraphrase(llm, "question")` rewrites the input and keeps the expected answer.
- **From production:** `cases_from_traces(traces)` turns failed production traces into regression cases.
