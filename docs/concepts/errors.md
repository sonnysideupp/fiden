# Where errors come from

Every run, live, replayed or imported, gets an error class naming the span the error started in, with
the evidence: the span's id, the error type and a short message.

| class | what |
|---|---|
| `tool` | a tool raised, timed out, or returned an error-shaped result (`{"error": ...}`, an HTTP status, MCP `isError`) |
| `tool_args` | the model called a tool with bad arguments, or one that doesn't exist, or sent it input it rejected (`rejected_input`: a SQL query naming a column that isn't there, a syntax error) |
| `model` | a refusal, a reply cut off at max tokens, output the framework couldn't parse |
| `harness` | the agent's own code raised, or hit a recursion, step or context limit |
| `infra` | provider rate limit, overload, 5xx, auth or network; a replay miss; the scorer failing; a worker crash: not run, not counted |
| `quality` | no error: the scorer failed the answer |

A tool error the agent got past (a retry that worked, another tool) is recorded as recovered and
doesn't class the run. A call that was tried again (its span's `attempt`, from LangGraph's retry
policy, an HTTP resend count or fiden's own export, or the same call repeated with the same inputs
after it failed) is recovered only if a later try succeeded: a call whose every try failed is not,
whatever else ran after it. Errors are read from exception type names and messages (anthropic, openai,
httpx, litellm, LangChain, LangGraph, CrewAI, smolagents, pydantic-ai, OpenAI Agents), without
importing them. An error's origin is also named by its [system graph](../guides/system-graph.md)
component, so it reads the same in every run.

## Where it shows

- `fiden show` prints each run's `error:` line; `fiden show --error-class tool` shows only those runs.
- `fiden eval` and `fiden gate` print the breakdown, which is also in `gate.json`, the history,
  report.md, report.html and the pull-request comment. Tool outages still count as failures,
  reported apart: "15% of failures: a tool raised or timed out". A tool that rejected the agent's own
  input (bad SQL) is the agent's error (`tool_args`), never an outage.
- Failure types (`fiden clusters`) never mix classes, and infra runs are left out of them.
- `fiden blame --error-class tool` blames only those failures.
- `fiden push` writes `fiden.error_class` on each run ([Writing results back](../guides/writing-back.md)).

Infra runs are not evidence either way: the gate leaves them out of the scores and has a floor on
them ([Gate statistics](gate-statistics.md#infra-noise)).

## Ungrounded passes

A judged pass whose answer says the data couldn't load or asks the user to try again, after a tool
error or a replay miss, is an *ungrounded pass*: the judge passed an apology. It is flagged and
counted, not failed, unless you set `fail_ungrounded`: the check reads the answer's wording, and
owning up to a real outage can be the right reply.

## Settings

```toml
[errors]
error_patterns = ["^no data recorded"]  # tool outputs that are errors, beyond the defaults
expect_data = ["search_*"]              # tools whose empty result is an error
failure_claims = ["data is unavailable"]  # more ways your agent says it failed
fail_ungrounded = false
retries = 2                             # transient infra errors, with backoff
backoff = 2.0
```
