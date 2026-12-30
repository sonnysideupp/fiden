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
