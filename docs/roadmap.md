# Roadmap

Planned work, not yet built. Each item says what it is for.

## Link graph nodes to source, without reading the source

`fiden graph` builds the agent's graph from traces alone: spans are nodes, their nesting and data flow
are edges. It never needs the repository. But a failing node is named only by its span name
(`link_entities`), not by where it lives in the code.

OpenTelemetry's semantic conventions put the code location on a span: `code.filepath`, `code.function`
and `code.lineno` (newer conventions also use `code.file.path`, `code.function.name` and
`code.line.number`). Plan:

- Read those attributes when importing traces (OTLP, OpenInference, Langfuse, Braintrust, LangSmith),
  and record them for spans fiden instruments itself (`fd.component`, `fd.instrument`).
- Show the location next to each node in `fiden graph` and in failure clusters, e.g.
  "`link_entities` (agent/linking.py:42)".
- Give the code proposer, running in the worker beside the checkout, the implicated locations as
  starting points, so it reads the right file first.

So fiden cloud can say which file and function a failure comes from, while the code itself stays in the
team's infrastructure.

## Full tool recording in the TypeScript SDK

The Python SDK's `fd.record_tools()` keeps a tool call's whole arguments and response (up to a size
cap, marked incomplete past it), with redaction hooks and stable placeholders, so a
[sandbox](concepts/sandbox.md) can serve the call back. The TypeScript SDK has only `maxStringLength`,
which raises the cut for every span. Plan: a `recordTools({ maxBytes, redact, pii, tools })` option
that applies to `fd.tool` and `fd.retriever` spans only. It would write the same `fiden.io` attribute
(`complete`, `bytes`, `sha`, `redacted`) over OTLP, and use the same placeholder scheme (a salted
SHA-256 of the value), so recordings from either SDK match each other's calls.

## A conformance check for simulated tools

`fiden.sandbox.Simulated` marks every response it writes, and the gate limits how many it may lean
on. Before it can stand in for a tool that writes, it needs a conformance check. Replay the tool's
recorded calls through the simulator, including its error states, and report agreement per tool,
as fidelity is reported for the sandbox as a whole.
