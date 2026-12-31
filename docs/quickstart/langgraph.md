# Quickstart: LangGraph

You have a compiled LangGraph graph. fiden wraps it, records node and tool I/O, and can replay any
node from its checkpoint.

```bash
pip install "fiden[langgraph] @ git+https://github.com/sonnysideupp/fiden"
fiden init --from-langgraph my_agent.graph:graph   # fiden_project.py, agent_config.json, BEHAVIOR.md
fiden doctor                                        # the project loads; cases and splits
```

`fiden_project.py` lists the cases to score and how. With no cases yet, record real runs into the
traces file `fiden.toml` names (`traces/prod.jsonl`), and get a first verdict on them. Each run is
one `fd.trace` block, saved to that file by its `store`:

```python
# record.py
import fiden as fd
from fiden.integrations import langgraph as fl
from my_agent.graph import graph as compiled  # your compiled graph

graph = fl.instrument(compiled, checkpointer=fl.checkpointer(".fiden/checkpoints.sqlite"))
store = fd.TraceStore("traces/prod.jsonl")  # the traces file fiden.toml names
for q in ["Where is order 4?", "Can I return shoes I bought 40 days ago?"]:  # or wrap your real calls
    with fd.trace("run", {"question": q}, store=store):
        graph.invoke({"messages": [("user", q)]})
```

```bash
python record.py
fiden start --traces traces/prod.jsonl   # failure types, judge trust, power, replay coverage
```

`fiden.integrations.langgraph`'s `checkpointer` keeps checkpoints in SQLite (the `langgraph` extra
installs `langgraph-checkpoint-sqlite`), so a later `fiden optimize --component NODE` can fork a
per-node test from a run recorded here. `fd.configure("traces/prod.jsonl")` records `@fd.agent`
calls the same way, without a `with` block; a graph you only `invoke` needs the block.

Then turn the runs into tests and gate a change. Fill in the rubric in `fiden_project.py` first: its
judge model scores every run, so these steps call a model.

```bash
fiden tests draft --traces traces/prod.jsonl && fiden review   # drafted tests, confirmed by you
fiden eval --repeat-failures 2                                 # which failures repeat
fiden optimize --out out && fiden gate --candidate out/config.json
```

Per-node work: `fiden blame` swaps one node's output for a known-good one to find which node causes a
failure, and `--component NODE` optimizes and gates a single node with everything upstream replayed
([Blame](../concepts/blame.md)). Already on LangSmith? Start with the
[LangSmith quickstart](langsmith.md). Full details: [LangGraph](../integrations/langgraph.md).
