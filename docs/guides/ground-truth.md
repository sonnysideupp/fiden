# Ground truth

## Ground truth from traces

Most agents have no labeled answers, and an LLM judge alone is a noisy scorer. fiden drafts
expected outcomes from real traces and has a person confirm them: what a correct run must say
(`facts`, `answer`), the tool calls it must and must not make, and the state it must leave.

```bash
fiden tests draft --failed -n 50     # an LLM drafts an expectation per trace
fiden review                          # confirm, edit or reject them in the browser
fiden tests stats                     # what is confirmed and what it cost in review time
```

- **Drafts are derived, not copied.** The drafter is told the run may be wrong and must justify each
  expectation from the request and the tool results. `GroundTruthSpec(brief=...)` gives it the
  agent's real policy; `verify=` checks a draft against the live system (run the gold SQL, say)
  before anyone looks at it.
- **Reviewers look where it matters.** Drafts whose check failed come first, then the least
  confident, marked "look carefully". On 30 τ-bench retail traces (Claude Sonnet, answer key hidden)
  83% of drafts could be confirmed unchanged: 92% from runs that passed, none from runs that
  failed, where the agent had steered the simulated customer and the trace no longer shows what
  they wanted. Confidence helps but is no guarantee: 21 of 24 drafts at 85% or above were exact.
- **Answer keys stay hidden.** `redact = ["reward", "expected_actions"]` in `fiden.toml` strips a
  grader's fields from what drafters and reviewers see.
- **Confirmed tests become cases.** `cases_from(store)` yields `fd.Case`s scored by
  `expectation_scorer` (partial credit per key), split and gated like any other case.

## Ground truth from the architecture

A trace shows what an agent did, not what the user wanted. When the agent steers a customer, the
trace no longer holds their real intent, and a drafter reading it copies the mistake: on τ-bench
retail, trace drafting got 0 of 3 failing runs right. So fiden can also start from a known
intent and the system itself, with no trace at all:

```python
from fiden.groundtruth import GroundTruthSpec
from fiden.groundtruth.spec import Architecture, ToolSpec

arch = Architecture(
    policy=POLICY,  # what the agent must follow
    tools=[ToolSpec("get_order", ..., writes=False), ToolSpec("cancel_order", ..., writes=True)],
    new_world=load_snapshot,  # a fresh, mutable copy of the starting state
    call=lambda world, name, args: TOOLS[name](world, **args),
    seed=pick_a_customer,  # a slice of real data to anchor scenarios on
)
groundtruth = GroundTruthSpec(architecture=arch, categories=[...], complications=[...])
```

Or build it from the tool definitions you already have: OpenAI function schemas, Anthropic tools,
MCP tools, LangChain tools or plain Python functions (schema from the signature and docstring):

```python
arch = Architecture.from_tools(POLICY, [get_order, cancel_order], writes=["cancel_order"])
```

`writes` names the tools that change state. Without it, MCP's `readOnlyHint`/`destructiveHint`
decide, then the name (`get_`, `list_`, `search_`... read; anything else is assumed to write).
Without `new_world`, there is no sandboxed copy of your system, so **write tools are never run**:
drafting must not issue real refunds. Drafts then name the actions a correct agent takes, two
solvers must agree on those actions, and no end state is claimed. Give `new_world` and a `call`
that acts on it to have writes executed and end states checked.

```bash
fiden tests spec intents.txt     # expected outcomes for intents you know (one per line)
fiden tests generate -n 50       # invent scenarios from real data, each solved twice
fiden tests corrections --out pairs.jsonl   # reviewer decisions as drafter training data
```

- **The spec drafter** looks things up with the read-only tools, proposes the state-changing calls a
  correct agent must make by the end of the conversation, and has them run on a copy of the system.
  A failed call comes back as feedback; the exact state change becomes the expected end state.
- **The scenario generator** invents a request from a slice of real data, solves it, and has an
  independent spec drafter solve it again from the request text alone. Agreed scenarios come first
  in review; disagreements are flagged with both answers.
- **Replay verification.** With an architecture set, every draft (trace-drafted ones too) is checked
  by running its tool calls on a fresh copy and comparing the end state.

Measured where the real answers are known (Claude Sonnet drafting; the drafter sees only the policy,
tool schemas, read-only lookups and the intent):

| agent | tasks | exact | at confidence ≥ 0.85 |
|---|---|---|---|
| τ-bench retail, tasks trace drafting was measured on | 29 | 93% (trace drafting: 83%) | 25/25 |
| τ-bench retail, 30 random test tasks | 30 | 100% and 97% (two runs) | 16/16 and 20/20 |
| τ-bench airline, all test tasks | 50 | 62%, 68% after a prompt fix found on these tasks | 20/22 |
| NFL text-to-SQL, one question per template | 55 | 89% | 46/48 |

"Exact" is τ-bench's own check (the database after the drafted calls hashes the same as after the
true ones) and, for SQL, the agent's execution-accuracy rule. What the numbers do not show:

- **Misses are mostly ambiguity, and are flagged.** Retail misses were all requests like "exchange
  it for the same one", which the drafter read as no change; NFL misses were regular season vs.
  playoffs and similar conventions. Nearly every miss had confidence under 0.85.
- **Airline is hard.** Most misses apply the cancellation and compensation rules more strictly than
  τ-bench's labels; which side is right was not adjudicated.
- **Agreement between two runs of the same model is weak evidence.** On airline, two runs drafted
  the same calls on 43 tasks, of which 30 were exact: shared misreadings agree too. Review stays.
- **Replay verification finds bad ground truth, including human-written.** Replaying τ-bench's own
  answers, 19 of 500 retail train and 4 of 115 test tasks expect a call that its tools reject (an
  insufficient gift-card balance, an exchange of an undelivered order). It catches invalid calls,
  not valid-but-wrong ones: none of the wrong trace drafts were caught.
- **Generated scenarios are valid, but not yet hard.** 40 retail scenarios (20 plain, 20 with a
  complication such as several items, a price question first, or a change of mind): 37 were agreed
  by a second solver and by an independent Claude Opus audit; the other 3 reached the same end
  state but were marked as disagreements by a fact-matching bug, now fixed (regenerated from the
  same seeds, they were agreed and audited). τ-bench's own agent (Claude Haiku) passed every agreed
  scenario, against 73% on τ-bench's test tasks; its single failure was a fact phrased too
  literally to check.
- **Aiming at failure types found nothing to aim at, because the failures did not repeat.**
  `generate --aim` clusters failing traces and aims scenarios at each type. On 40 τ-bench train
  tasks the agent failed 5 (three types); 20 scenarios aimed at those types were all agreed and
  audited, and the agent passed all 20. Re-running the 5 failed tasks 3 times each explains it:
  three never failed again, and the two that did both expect an item to be "exchanged" for the
  identical item, a τ-bench convention (47 of its 500 train tasks) that its simulated customer
  reads as a request for a different variant. Before aiming at a failure type, re-run its
  failures: aim only at those that repeat.
