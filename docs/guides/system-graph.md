# The system graph

```bash
fiden graph traces.jsonl                                  # tree of components, data flow, per-node stats
fiden graph traces.jsonl --blame .fiden/blame.json --clusters   # with blame shares and failure types
fiden graph traces.jsonl --format json --out graph.json   # or --format mermaid
fiden graph --diff before.jsonl after.jsonl               # two configs or code versions (traces or saved graphs)
```

`fiden graph` derives the system's structure from its traces; nothing is declared. Nodes are the
components the runs recorded: agents, LLM calls, tools, retrievers and `@fd.component` spans. Edges
are calls (span nesting) and data flow: a component's output (32 characters or more) that appears
in a later component's input, whole or as at least 3 of 5 evenly spaced 64-character windows, found
with a bounded scan per run. Of nested producers and consumers only the outermost pair is kept (the
drafter handed its draft to the reviewer, not its last model call to the reviewer's model call),
except that a tool never stands in for the agent it ran (a code tool that runs a sub-agent). The
graph is the union over the runs: per node, the runs it appears in and its calls; per edge, how
often it was used. Loops, repeated calls and recursion are kept.

Names are stable across runs: ids, counters and step numbers are masked as in `fiden clusters`
("Step 3" → "Step <n>", "call_8f2a9c1e4b7d" → "<id>"). Agents and components are named globally; a
model call, tool or retriever that fiden did not record by name is named under its agent
(`searcher/web_search`), since frameworks give every agent's model call the same span name. A
framework's own spans that start and end with a component fiden recorded (CrewAI's task and agent
spans around `@fd.agent(name="qa")`) are folded into it, and framework step spans are transparent. When a trace says which node of the agent's own
graph a span is, that comes first: OpenInference's `graph.node.id` (named by `graph.node.name`,
placed under the span with its `graph.node.parent_id`) and LangGraph's node spans name the node as
the graph does, unmasked, and the model calls and tools inside it are named under it. A call no
agent span encloses, whose trace says which agent it ran for (each span's `component`: GenAI's
`gen_ai.agent.name`, OpenInference's `agent.name`, LangGraph's `langgraph_node` in LangSmith,
Langfuse or Braintrust metadata), is named under that agent the same way.

Per node: runs and calls a run, the pass rate of the runs through it, error rate, latency p50/p90,
tokens a run (its own model calls and those nested in it), cost when spans carry `cost_usd`, and
replay fidelity (of its calls in replayed runs, the share served from the recording). With
`--blame`, each blamed component's share of the failing runs its swap fixed, with its 95% interval;
with a project (`--project`, or `project` in fiden.toml), the parameters that tune it and the
accepted changes to it from the run history; and the failure types of the failing runs through it
(`--clusters` prints those that are about one component: its error signature names it, or its swap
fixed most of them). The fingerprint covers the topology only (node ids and kinds, edges), so two
configs with the same structure share it; `optimize`, `gate` and `improve` store it in their history
records and `run.json`, and `--diff` lists the nodes and edges added or removed and the stats that
moved. `fiden loop` sends each tick's graph to fiden cloud (names, counts and rates only).

The CrewAI support crew from above, 46 train runs, with blame:

```
system graph over 46 runs, 9/46 passed (fingerprint cd2c4e7f4125f6d8): 4 tools, 3 agents, 2 llms
  component                                       kind        runs calls/run   pass   err   p50 s   p90 s  tok/run  blame
  crew:crew                                       agent         46      1.00    20%    0%    31.8    61.6   27,765
  ├─ support                                      agent         46      1.35    20%    0%    15.9    28.9   19,326  41% [24%, 57%] of 37
  │  ├─ llm:Senior Support Representative         llm           46      4.15    20%    0%     4.2    10.7   19,326
  │  ├─ tool:search_crew_ai_docs                  tool          46      1.59    20%    0%     0.0     0.0        0
  │  └─ tool:read_crew_ai_docs_page               tool          30      1.87    23%    0%     0.0     0.0        0
  └─ qa                                           agent         46      1.00    20%    0%    12.6    42.6    9,843  59% [39%, 77%] of 37
     ├─ support (↺ above)
     ├─ llm:Support Quality Assurance Specialist  llm           46      1.39    20%    0%    10.8    13.3    8,439
     ├─ tool:ask_question_to_coworker             tool           8      1.88    12%   40%     7.4    16.6        0
     └─ tool:delegate_work_to_coworker            tool           6      1.17    17%    0%    11.5    17.0        0
data flow (an output consumed by a later input):
  support → qa  in 46 of 46 runs
  ...
```

Support drafts with its two doc tools, QA reads the draft (the data edge in every run) and, in a
few runs, delegates back to support or asks it a question. The smolagents manager and its search
agent (120 runs) come out as the manager calling its code tool, which runs the sub-agent, whose
report the manager's next model call reads:

```
  CodeAgent.run                 agent        120      1.00    88%    0%    30.5    67.3   47,934
  ├─ FidenModel.generate        llm          120      2.72    88%    0%     2.6     4.6   15,414
  └─ python_interpreter         tool         120      2.37    88%    2%    10.8    31.2   32,520
     ├─ web_search_agent.run    agent        120      1.32    88%    0%    19.9    35.5   32,520
     │  ├─ FidenModel.generate  llm          120      6.97    88%    0%     3.1     7.9   32,520
     │  ├─ web_search           tool         120      2.13    88%    0%     0.0     0.0        0
     │  ├─ visit_webpage        tool         112      2.79    88%    0%     0.0     0.0        0
     │  └─ final_answer         tool         120      1.00    88%    0%     0.0     0.0        0
     └─ final_answer            tool         120      1.00    88%    0%     0.0     0.0        0
data flow (an output consumed by a later input):
  web_search_agent.run → CodeAgent.run/FidenModel.generate  in 85 of 120 runs, 150 hand-offs
```

## Improving node by node

```bash
fiden improve app.py:project --traces runs.jsonl --blame .fiden/blame.json \
    --llm claude-code:sonnet --proposers reflect --max-runs 300 --max-steps 2 --plan   # then without --plan
```

`fiden improve` optimizes one component at a time, in the order blame gives, from the base config's
recorded runs on every split (`--traces`, as for `optimize --component`). Each step:

1. blames the failing training runs (a `--blame` file of those runs is reused for the first ranking;
   later blames reuse the result cache);
2. ranks the components by blame share × fixability: the share of failing runs the component's swap
   fixed, for components the search space can change (`Param(component=...)`);
3. optimizes the top one alone, its own calls with the upstream replayed (`optimize --component`),
   with a component judge whose rubric is drafted into `.fiden/components/NAME/rubric.md` or given
   with `--rubric NAME=FILE`;
4. gates it on that component's test calls plus the end-to-end test set as a guard;
5. on ACCEPTED, adopts the change, runs the new config on train and val (its test runs are the
   guard's, already made) and blames again, since the ranking shifts; otherwise sets the component
   aside for this config and tries the next;
6. stops when no component is left, the runs are spent, `--max-steps` gates were made, the test
   set has no look left, or blame is too thin to rank on.

A ranking from fewer than `--min-failing` failing train runs (default 10) is not trusted: with a
handful, each share is 0%, 50% or 100% with an interval across most of the range, and the little
headroom left gives a component's test calls almost no power. The loop neither guesses nor falls
back to graph order, which would spend a test-set look on a component nothing points at: it refuses
to start, or stops after a re-blame, and says so. Each gate is `fiden gate`'s own (`run_gate`): the
result cache, `--concurrency`, and early stopping (`--sequential`, `--no-early-stop`) apply.

`--max-runs` caps the agent runs made by the whole loop (blame, measuring, searches and gates); the
recorded runs and cached results are free. Each gate is one more look at the end-to-end test set,
which judges at most `GatePolicy.max_test_uses` (10) candidates before it must be refreshed. The
loop refuses to start when the looks left can't cover `--max-steps`, and says how many are left;
`--plan` prints the looks, the ranking and the first step's run estimate without running anything.
Everything goes into one experiment record (`history.jsonl`, kind `improve`) and into
`--out` (default `.fiden/improve`): `improve.json`, `config.json` (all accepted changes) and one
`report.md` for one pull request, the accepted component changes in the order they were made, each
step's own optimizer report beside it.
