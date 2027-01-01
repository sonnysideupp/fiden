# Watching runs live: fiden ui

`fiden ui` serves a page on this machine that shows your agent's runs the moment they happen:
each span as it starts and ends, the LLM messages and tool calls with their arguments and results,
text as the model writes it, tokens, latency, cost and errors. Beside the runs it shows what fiden
works out from them: the system graph with each component's share of the failing runs, blame
(which component costs how many points, against the rerun control), failure types, and gate
verdicts.

```bash
fiden ui            # opens http://127.0.0.1:4318/
fiden ui --demo     # a demo agent that streams runs into the page (no keys, no network)
```

It reads the traces file (`traces` in fiden.toml, `--traces FILE`, or `.fiden/traces.jsonl`) and
follows it: a run appended by `fiden eval`, `fd.configure(...)` or anything else shows without a
reload. It also listens where `fiden collect` does, so it can take its place while you work.

## Sending runs to it while they happen

**From the SDK.** Set `FIDEN_LIVE` to the page's address and run your agent as usual:

```bash
FIDEN_LIVE=http://127.0.0.1:4318 python my_agent.py
FIDEN_LIVE=http://127.0.0.1:4318 node agent.ts        # the TypeScript SDK, the same way
```

or call `fd.tracing.live.enable("http://127.0.0.1:4318")` in code (TypeScript:
`fd.enableLive("http://127.0.0.1:4318")`). Every `fd.trace` run then sends its spans as they start
and end. To stream a model's text token by token, call `fd.stream_text(chunk)` (TypeScript:
`fd.streamText(chunk)`) inside the `@fd.llm` span as chunks arrive:

```python
@fd.llm
def answer(self, prompt: str) -> str:
    parts = []
    for chunk in client.stream(prompt):
        fd.stream_text(chunk)
        parts.append(chunk)
    return "".join(parts)
```

Sending never slows or breaks the agent: events go from a background thread through a bounded
queue, and when the page is not running (or cannot keep up) they are dropped. Only a loopback
address is accepted, and no proxy is used.

**From OpenTelemetry.** Point any OTLP/HTTP exporter at `http://127.0.0.1:4318/v1/traces`, as for
[`fiden collect`](../reference/cli.md#fiden-collect). A run shows as soon as its first span
arrives; finished runs are written to the traces file. OTLP exporters send a span only when it
ends, so these runs fill in span by span rather than token by token.

## The views

- **Runs.** Search (`/`) across names, inputs, outputs and errors; filter by running, failed,
  crashed or passed. A run opens as a span tree with a timeline; pick a span (arrow keys or
  `j`/`k`) to see its messages, tool calls, output, error and attributes. Links are stable
  (`#/runs/<id>/<span>`), so a run can be reopened after a reload.
- **Graph.** The components and how they call each other (`fiden graph`), each with the share of
  failing runs that went through it, its error rate and latency.
- **Blame.** From `.fiden/blame.json` (`fiden blame`, or `--blame FILE`): for each component, the
  share of failing runs that swapping it for a known-good version fixed, with its interval, next
  to the control: the same component re-run as it was, which fixes some runs by chance. A
  component's blame means something only where its interval clears the control's. The points
  column is blame times the failure rate, and assumes the failing runs blame tried stand for all
  of them.
- **Issues.** The production inbox that `fiden monitor` keeps ([the Issues inbox](issues.md)). Each
  issue shows its severity, its share of runs with a 95% interval, the users affected, a trend
  sparkline, the deploy it is caused by, and its confidence from human labels. An issue's page has
  the users affected per day with the deploy marked, the evidence for each claim, example runs
  that open in the run view, and its history. You can ack, resolve, ignore or reopen an issue
  there; this and the traces file are the only things the page changes, and with `--read-only`
  it changes neither. `fiden ui --demo` builds a realistic inbox: two weeks of planted traffic run
  through the real monitor.
- **Failure types.** Failing runs grouped by what went wrong (`fiden clusters`), with example runs.
- **Gates.** Each `gate.json` found under the work dir and in the gate history (or `--gate DIR`):
  the verdict (ACCEPTED, REJECTED, INCONCLUSIVE, INSUFFICIENT_EVIDENCE), the interval it was
  decided on, the checks, and the cases that got worse, better, or traded off.

The analysis views are computed from the runs in the traces file, and update when it grows or
when a new blame or gate result is written.

## Privacy and safety

Nothing leaves the machine. The server listens on a loopback address only (`--host` takes
127.0.0.1, localhost or ::1), and the page loads nothing from the web. Every value is passed
through the `[privacy]` settings before it is served: PII patterns are replaced (`<email_1>`) and
hidden keys (`redact` in fiden.toml, such as a grader's gold answer) are dropped, including in
streamed text. The header shows what is redacted.

Because a page in your browser on another site could otherwise reach a local server, every request
is checked: the `Host` must be a loopback name (against DNS rebinding), a request from another
origin or marked cross-site is refused, and writes need a JSON (or protobuf) body, which a plain
form cannot send. The page runs under a strict content security policy with no inline script or
style.

## Arguments

See [`fiden ui`](../reference/cli.md#fiden-ui). `--read-only` serves the page without taking
traces in; `--no-browser` does not open a browser; when the port is taken, a free one is used.
