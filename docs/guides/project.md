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

## Generating more cases

These live in `fiden.evals`:

- **Entity swaps:** `substitute({"team": [["CHI", "Chicago Bears"], ...]})` creates variants by
  swapping an entity consistently in both the input and the expected answer.
- **Paraphrases:** `paraphrase(llm, "question")` rewrites the input and keeps the expected answer.
- **From production:** `cases_from_traces(traces)` turns failed production traces into regression cases.
