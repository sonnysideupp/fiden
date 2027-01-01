# ATIF: the Agent Trajectory Interchange Format

[ATIF](https://atif.harborframework.com/spec/v2.0) is the open, Apache-2.0 format Harbor, the ATIF
SDK's adapters (Claude Code, Codex, Cursor, Antigravity, OpenTelemetry) and Raindrop's trace
downloads write. fiden reads and writes ATIF 2.0 `trajectories` documents (`.atif.jsonl`), following
the spec text and its JSON Schemas; the tests validate every document fiden writes against those
schemas and the spec's conformance rules.

```bash
fiden import run.atif.jsonl                     # detected; or --format atif
fiden export traces.jsonl out.atif.jsonl        # *.atif.jsonl is written as ATIF (--format atif|otlp)
```

## How the two map

| ATIF | fiden |
|---|---|
| trajectory (`trajectory_id`) | a trace (its id) |
| `agent.name` | the trace's name |
| envelope `session_id` | the trace's session (`meta.session`: one statistical unit) |
| the first `user` step | the trace's input |
| an `agent` step | an `llm` span: content the output, `model.name` (else `agent.model`) the model, `stop_reason` the finish reason, `metrics` the usage and cost |
| `metrics.input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cost_usd`, `cost_source` | `usage` and `attrs.cost_usd` / `cost_source`, inclusive counts as ATIF defines them |
| an action | a span beside its step: `tool` for `type: tool`, `component` for internal, system and policy actions; `arguments` the inputs, `output` the output, `errored` / `error` the error, `parent_action_id` the parent |
| later `user` and `system` steps | `component` spans named `user` and `system` |
| the last agent content | the trace's output |
| a `subagent` child trajectory | an `agent` span under the action that started it, its steps under it |
| any other child (fork, retry, rewind, candidate, continuation, compaction) | a trace of its own, in the same session, its lineage kept |
| `status: failed`, `error` | a crashed run (`trace.error`); `cancelled` is kept as `meta.cancelled` |
| `principal.identifier` | the user (hashed on import, as `[privacy] user_ids` says) |
| `environments[].vcs` | the commit, branch and dirty flag |
| `agent.tools` | each model call's tool list, `tools_source: atif.agent.tools` (a catalog) |
| `extensions["ai.raindrop"]` | a Raindrop trace: `fiden push raindrop` writes to its `event_ids` |

## Lossless where the formats overlap

Reading a document and writing it back gives the same records (times compared as instants, integer
text as integers). What fiden has no field for is kept with the trace, as the difference from what
fiden would write, and put back on export:

- environments other than `vcs` (OS, working directory, sandbox);
- agent metadata beyond its name and model (version, role, system instructions, skills, MCP servers);
- canonical actions, approvals, citations, compaction, `modified_fields`, blob references;
- steps copied from another trajectory (`original_trajectory_id`);
- session records, extension records and `event_ids`;
- `final_metrics`, `step_count` and `first_step_id` as the document had them.

Writing fiden traces and reading them back gives the same traces. What ATIF has no field for (the
case, the outcome and its feedback, fiden's meta, replay state, components, encoded Python values,
span ids that are not step ids) travels in `extensions["ai.fiden"]` on the trajectory, step or
action, again only as the difference from what the standard fields give. A fiden trace with one root
span (the SDK's agent span around a run) is the trajectory itself, not a step of it; model calls open
steps and the spans after each are its actions. A user id is written once, as stored (hashed by
default), in `principal.identifier`.

## What does not map

- **Events documents** (`.atif-e.jsonl`) are not read: consolidate them first with the ATIF Python
  SDK, `pip install atif` then `atif convert FILE -o FILE.atif.jsonl`. The same command upgrades
  ATIF 1.x files, which fiden does not read either. `fiden import` says so.
- **Archives** (`.atif.tar.zst`) and gzip are not read: unpack them. Offloaded blobs stay references.
- **The document's meta record** (its `manifest`, `create_time`) is written fresh.
- **fiden's subagent trajectories** are written only for traces read from ATIF: an `agent` span
  recorded by fiden's SDK becomes an internal action with its children under it, not a child
  trajectory.
- **Times** are kept to the microsecond.
- **One trajectory id per document**: `fiden export` writes the first trace of each id and says how
  many it left out.
