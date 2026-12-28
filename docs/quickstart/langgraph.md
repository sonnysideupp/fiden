# Quickstart: LangGraph

You have a compiled LangGraph graph. fiden wraps it, records node and tool I/O, and can replay any
node from its checkpoint.

```bash
pip install "fiden[langgraph] @ git+https://github.com/sonnysideupp/fiden"
fiden init --from-langgraph my_agent.graph:graph   # fiden_project.py, agent_config.json, BEHAVIOR.md
fiden doctor                                        # the project loads; cases and splits
```

`fiden_project.py` lists the cases to score and how. With no cases yet, trace real runs and draft
tests from them:

```python
import fiden as fd
from fiden.integrations import langgraph as fl

graph = fl.instrument(compiled, checkpointer=fl.checkpointer(".fiden/checkpoints.sqlite"))
with fd.trace("run", {"question": q}):
    graph.invoke({"messages": [("user", q)]})
```

```bash
fiden start --traces .fiden/traces.jsonl           # failure types, judge trust, replay coverage
fiden eval --repeat-failures 2                     # which failures repeat
fiden optimize --out out && fiden gate --candidate out/config.json
```

Per-node work: `fiden blame` swaps one node's output for a known-good one to find which node causes a
failure, and `--component NODE` optimizes and gates a single node with everything upstream replayed
([Blame](../concepts/blame.md)). Already on LangSmith? Start with the
[LangSmith quickstart](langsmith.md). Full details: [LangGraph](../integrations/langgraph.md).
