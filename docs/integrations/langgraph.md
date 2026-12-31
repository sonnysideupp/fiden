# LangGraph

`fiden init --from-langgraph my_agent.graph:graph` sets up a LangGraph project in one step. It writes
three files:

- `fiden_project.py`, which wraps the compiled graph;
- `agent_config.json`, with the prompts and models found in the nodes as params;
- a `BEHAVIOR.md` stub that lists the nodes and tools.

Tool I/O is recorded from the first run, so there is no wiring to write by hand. In your own code,
wrap the compiled graph, and save each run to the traces file `fiden.toml` names (a trace block
without a `store` keeps the run only in the `Trace` it yields):

```python
import fiden as fd
from fiden.integrations import langgraph as fl

graph = fl.instrument(compiled, checkpointer=fl.checkpointer(".fiden/checkpoints.sqlite"))
store = fd.TraceStore("traces/prod.jsonl")
with fd.trace("run", {"question": q}, store=store):
    graph.invoke({"messages": [("user", q)]})
```

`instrument` returns a copy of the graph of the same class, so every LangGraph API still works. It
records three things:

- **Nodes.** Each node call is a component span named by the node, with its step and the checkpoint
  it started from. So `--component NODE` works for `fiden blame`, `optimize`, `gate` and `judge`.
  Some nodes write to the state directly (`CONFIG_KEY_SEND`; deepagents writes files this way)
  instead of returning an update. Those writes are recorded under the node too, and made again when
  the node is replayed.
- **Tools.** Each `ToolNode` call is keyed by the tool name and the arguments the model wrote, and it
  is replayable. A replayed result gets the new call's `tool_call_id`. A tool that reads the graph
  state, the store or the runtime (`InjectedState`, `ToolRuntime`) is recorded but runs live, since
  its result depends on more than its arguments. To replay it anyway, pass `replay_tools={...}`.
- **Model calls.** Each one is an observed span under its node, with its messages and tokens.

**Per-node tests fork from the checkpoint.** A component test of node N at call k
(`Cassette.upstream(trace, "N", k)`, which `--component` builds per case) starts from the checkpoint
just before that call. It uses LangGraph time travel, `invoke(None, {thread_id, checkpoint_id})`.
Nothing upstream runs, not even replayed, and N gets its exact recorded state. The recorded upstream
spans are copied into the new trace, marked replayed, so judges read the same run. N runs live, and so
do the nodes after it; their tool calls come from the cassette where the arguments match. With
`instrument(..., downstream=False)`, the test stops after N's step.

If the graph has no checkpointer, or the checkpointer no longer holds the checkpoint, the test falls
back to upstream replay: the graph runs from the start, with the earlier nodes replayed by name and
exact input state. The graph span's `fork` attribute says which of the two happened.

- **Checkpointer.** Forking needs a checkpointer that outlives the process that recorded the run, so a
  later `fiden optimize` can read it. `fl.checkpointer(path)` gives SQLite (`pip install
  langgraph-checkpoint-sqlite`); Postgres works the same. `MemorySaver` works within one process. A
  graph with no checkpointer gets an in-memory one.
- **Subgraphs.** A subgraph is one opaque node: its own nodes get no spans, and a test forks at the
  parent's checkpoint before it. A subgraph compiled with its own checkpointer (`checkpointer=True`)
  keeps checkpoints of its own steps. So its inner nodes get spans (`inner/agent`), and a test of one
  forks inside the subgraph. A graph that a node or tool invokes (a deepagents sub-agent behind its
  `task` tool) is part of that call.
- **Params.** `fl.knobs(graph)` finds the system prompts and chat models that nodes use, as closure
  variables or module globals. `fl.configure(graph, config)` returns a copy that uses other values.
  A model spec goes through `fl.make_model`: fiden's own adapters (`claude-code:haiku`) or LangChain's
  `init_chat_model`. Call `configure` before `instrument`.

On the deepagents research agent (`create_deep_agent`, LangGraph 1.3.6), we replayed a cached Haiku
run into the instrumented graph, with every model call answered from the recording. The report came
out identical, and checkpoints went into SQLite. Forking at the orchestrator's last `model` call then
gave the node its exact recorded input state; with the replayed model, it returned the same output.
On live Haiku, that one-node test took 8.0 s and 1 model call. The full run had taken 70.9 s and 12
model calls, so the test was 8.9× faster in wall time and used 12× fewer calls. On four cached runs
(11 to 22 model calls each), the replayed reports matched and every forked node got its exact input
state. The upstream-replay fallback reached the same node with no replay misses.
