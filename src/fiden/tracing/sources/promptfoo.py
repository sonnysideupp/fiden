"""promptfoo (https://github.com/promptfoo/promptfoo, MIT): test suites and eval results in, test cases out.

What is read (the names are promptfoo's `src/types/index.ts` at 22b0bad, promptfoo 0.128):

- A config (`promptfooconfig.yaml`, `TestSuiteConfigSchema`): its `tests` (inline `TestCase`s, or
  `file://` / plain paths to YAML, JSON, JSON Lines or CSV files of them, next to the config) with
  `defaultTest` merged in as promptfoo merges it (its vars under the test's, its assertions first).
  Array vars expand into one case per combination, as promptfoo expands them, unless the test says
  `options.disableVarExpansion`. A tests file alone (a list of `TestCase`s) reads the same way.
- A CSV of tests (`src/csv.ts`): each column is a var, except `__expected` / `__expectedN` (an
  assertion as `type:value`, `not-type:value`, `type(threshold):value`, the legacy `fn:`,
  `javascript:`, `grade:` prefixes, or a bare value for `equals`), `__description`, `__threshold`,
  `__metric`, `__prefix` / `__suffix`, `__metadata:key` and `__metadata:key[]` (comma separated).
- An eval's output file (`promptfoo eval -o out.json`, `OutputFile`: `results` is an
  `EvaluateSummaryV3`), or its JSON Lines form (`-o out.jsonl`, one `EvaluateResult` per line).
  Each result becomes a trace: the test's vars as the input, the provider's output, one span for
  the provider call (the rendered prompt, the output, token counts, cost, latency), and promptfoo's
  verdict as the outcome (`success`, `score`, the grader's reason, `namedScores` as feedback). A
  result that errored (`failureReason` 2) is a crashed run; a failed assertion is a failed one.
  Each test also becomes a test case.

A test case is a `fiden.evals.Case`: `inputs` are the vars, `id` is stable over the vars and
assertions (`pf-` and 16 hex characters), and `meta["promptfoo"]` keeps the test as promptfoo
wrote it, so that `to_promptfoo` gives it back unchanged. The assertions fiden's expectation scorer
can check become `expected` (`fiden.groundtruth`):

    equals                          -> answer (exact)
    icontains, icontains-all        -> facts (fiden also ignores runs of whitespace)
    contains, contains-all          -> facts (looser: fiden's facts ignore case)
    trajectory:tool-used NAME       -> tool_calls [{"name": NAME}]
    trajectory:tool-args-match      -> tool_calls [{"name", "args"}] (promptfoo's default "partial"
                                       mode, a subset match like fiden's; "exact" is not mapped)
    trajectory:tool-sequence        -> tool_calls in order, tool_calls_ordered (mode in_order)
    not-trajectory:tool-used NAME   -> forbidden_tools

Every other assertion (model-graded ones such as llm-rubric, javascript, regex, similarity, cost,
latency, assert-sets, any with a `transform`) has no deterministic fiden check: it is kept in
`meta["promptfoo"]` and named in the import report, never silently dropped. A test's `threshold`
(pass on a partial score) is kept too: fiden's expectation scorer passes a case only when every
check passes.

`to_promptfoo(cases)` writes cases back as a list of promptfoo tests (for `tests: file://...` in a
config): the inverse of the table above, `answer` with `match: normalized` or `number` as a
`javascript` assertion that checks exactly what fiden checks, and facts as `icontains`. A case
imported from promptfoo and not changed since is written as it was read."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import re
from pathlib import Path
from typing import Any

from fiden.evals.cases import Case
from fiden.tracing.codec import encode, plain
from fiden.tracing.sources import TraceSource, parse_records, report
from fiden.tracing.sources._common import finish_trace, parse_time
from fiden.tracing.span import Span, Trace

_TEST_KEYS = {"description", "vars", "provider", "providers", "prompts", "providerOutput", "assert",
              "assertScoringFunction", "options", "threshold", "metadata"}  # fmt: skip
# providers that run the team's own code (an agent) rather than a model: their call is an agent span
_CODE_PROVIDERS = ("python:", "file://", "http:", "https:", "exec:", "webhook:", "golang:", "ruby:", "mcp",
                   "websocket:", "browser", "javascript:")  # fmt: skip


# -- detection -------------------------------------------------------------------------------------------


def is_output(d: Any) -> bool:
    """An eval's output file (`OutputFile`, or a `ResultsFile` from the database)."""
    return isinstance(d, dict) and isinstance(d.get("results"), dict) and isinstance(d["results"].get("results"), list) \
        and "version" in d["results"]  # fmt: skip


def is_result(d: Any) -> bool:
    """One `EvaluateResult` (a line of `-o out.jsonl`)."""
    return isinstance(d, dict) and "testCase" in d and "promptIdx" in d and "success" in d


def is_config(d: Any) -> bool:
    return isinstance(d, dict) and ("providers" in d or "targets" in d) and ("tests" in d or "prompts" in d)


def is_test(d: Any) -> bool:
    """A `TestCase` in a tests file: only promptfoo's test keys, with vars or assertions."""
    return isinstance(d, dict) and bool(d) and set(d) <= _TEST_KEYS and ("vars" in d or "assert" in d)


def _detect(first: dict) -> bool:
    return is_output(first) or is_result(first) or is_config(first) or is_test(first)


# -- tests: reading the suite ----------------------------------------------------------------------------


def _load_tests(ref: str, base: Path | None) -> list[Any]:
    """The tests a `tests:` path names (a local file only: never a URL)."""
    path = ref.removeprefix("file://")
    if re.match(r"^[a-z]+://", path) or path.startswith(("http:", "https:")):
        report.dropped(f"tests at a remote location ({ref}); download them and import the file")
        return []
    if any(ch in path for ch in "*?["):  # a glob of test files
        files = sorted((base or Path(".")).glob(path))
        return [t for f in files for t in _load_tests(str(f), None)]
    p = Path(path) if base is None or Path(path).is_absolute() else base / path
    if not p.is_file():
        report.dropped(f"tests in a file that is not there ({ref})")
        return []
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return _csv_tests(p.read_text(encoding="utf-8-sig"))
    if suffix in (".py", ".js", ".ts", ".mjs", ".cjs"):
        report.dropped(f"tests generated by code ({ref}); run promptfoo and import its output file instead")
        return []
    return parse_records(p.read_bytes(), suffix)


def _csv_tests(text: str) -> list[dict]:
    """promptfoo's CSV test format (`testCaseFromCsvRow`, src/csv.ts)."""
    return [_csv_test(row) for row in csv.DictReader(io.StringIO(text))]


def _csv_test(row: dict) -> dict:
    vars_: dict[str, str] = {}
    asserts: list[dict] = []
    options: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    configs: dict[int, dict[str, float]] = {}
    test: dict[str, Any] = {}
    metric = None
    for key, value in row.items():
        key, value = (key or "").strip(), value or ""
        if key.startswith("__expected"):
            if value.strip():
                asserts.append(assertion_from_string(value.strip()))
        elif key in ("__prefix", "__suffix"):
            options[key[2:]] = value
        elif key == "__description":
            test["description"] = value
        elif key == "__providerOutput":
            test["providerOutput"] = value
        elif key == "__metric":
            metric = value
        elif key == "__threshold":
            if (x := _finite(value)) is not None:
                test["threshold"] = x
        elif key.startswith("__metadata:"):
            name = key[len("__metadata:") :]
            if name.endswith("[]") and value.strip():
                metadata[name[:-2]] = [v.strip().replace("\\,", ",") for v in re.split(r"(?<!\\),", value)]
            elif name and not name.endswith("[]") and value.strip():
                metadata[name] = value
        elif key.startswith("__config:"):  # __config:__expected[N]:threshold
            m = re.fullmatch(r"__config:__expected(\d*):threshold", key)
            n = int(m.group(1) or 1) if m else 0
            if n < 1 or (x := _finite(value)) is None:
                raise ValueError(
                    f"promptfoo CSV: {key} = {value!r} is not a __config:__expected<N>:threshold number"
                )
            configs[n - 1] = {"threshold": x}
        elif key.startswith("__"):
            report.unmapped(f"CSV column {key}")
        else:
            vars_[key] = value
    for i, a in enumerate(asserts):
        if metric is not None:
            a["metric"] = metric
        for k, v in configs.get(i, {}).items():
            a[k] = metadata[k] = v
    test = {"vars": vars_, "assert": asserts, "options": options, **test}
    if metadata:
        test["metadata"] = metadata
    return test


def _finite(value: str) -> float | None:
    v = value.strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", v):
        return None
    return float(v)


# BaseAssertionTypesSchema (src/types/index.ts), longest first so `similar:cosine` wins over `similar`
_ASSERTION_TYPES = """agent-rubric answer-relevance bleu classifier contains contains-all contains-any contains-html contains-json
contains-sql contains-xml context-faithfulness context-recall context-relevance conversation-relevance cost
equals factuality finish-reason g-eval gleu guardrails icontains icontains-all icontains-any is-html is-json
is-refusal is-sql is-valid-function-call is-valid-openai-function-call is-valid-openai-tools-call is-xml
javascript latency levenshtein llm-rubric pi meteor model-graded-closedqa model-graded-factuality moderation
perplexity perplexity-score python regex rouge-l rouge-n rouge-s ruby similar similar:cosine similar:dot
similar:euclidean starts-with tool-call-f1 skill-used trajectory:goal-success trajectory:tool-args-match
trajectory:step-count trajectory:tool-sequence trajectory:tool-used trace-error-spans trace-span-count
trace-span-duration search-rubric webhook word-count"""
_TYPES = sorted(_ASSERTION_TYPES.split(), key=len, reverse=True)
_ASSERTION = re.compile(
    r"^(not-)?(" + "|".join(map(re.escape, _TYPES)) + r")(?:\((\d+(?:\.\d+)?)\))?(?::([\s\S]*))?$"
)
_LIST_TYPES = ("contains-all", "contains-any", "icontains-all", "icontains-any")
_DEFAULT_THRESHOLD = ("answer-relevance", "classifier", "context-faithfulness", "context-recall", "context-relevance",
                      "cost", "latency", "perplexity-score", "perplexity", "rouge-l", "rouge-n", "rouge-s", "similar",
                      "starts-with")  # fmt: skip


def assertion_from_string(expected: str) -> dict:
    """promptfoo's `assertionFromString` (src/csv.ts): a CSV cell as an assertion."""
    for prefix in ("javascript:", "fn:", "eval:"):
        if expected.startswith(prefix):
            return {"type": "javascript", "value": expected[len(prefix) :].strip()}
    if expected.startswith("file://") and expected.split("?")[0].endswith((".js", ".mjs", ".cjs", ".ts")):
        return {"type": "javascript", "value": expected}
    if expected.startswith(("grade:", "llm-rubric:")):
        return {"type": "llm-rubric", "value": expected[6 if expected.startswith("grade:") else 11 :]}
    if expected.startswith("file://") and (expected.endswith(".py") or ".py:" in expected):
        return {"type": "python", "value": expected}
    m = _ASSERTION.match(expected)
    if m:
        neg, typ, thr, value = m.groups()
        full = f"not-{typ}" if neg else typ
        if typ in _LIST_TYPES:
            return {"type": full, "value": _comma_values(value) if value else value}
        if typ in ("contains-json", "is-json"):
            return {"type": full, "value": value}
        if typ in _DEFAULT_THRESHOLD:
            default = 0.8 if typ == "similar" else 0.75
            return {"type": full, "value": value.strip() if value else value,
                    "threshold": float(thr) if thr is not None else default}  # fmt: skip
        out: dict[str, Any] = {"type": full, "value": value.strip() if value else value}
        if thr is not None:
            out["threshold"] = float(thr)
        return out
    return {"type": "equals", "value": expected}


def _comma_values(value: str) -> list[str]:
    """promptfoo's `parseCommaSeparatedValues`: commas split, a double-quoted field keeps its commas
    (backslash or doubled quotes escape a quote), whitespace around commas and empty fields go."""
    fields = next(csv.reader([value], skipinitialspace=True, escapechar="\\"), [])
    return [f.strip() for f in fields if f.strip()]


def _merge_default(test: dict, default: dict) -> dict:
    """A test with `defaultTest` applied, as promptfoo's evaluator applies it."""
    if not default:
        return dict(test)
    out = {**{k: v for k, v in default.items() if k not in ("vars", "assert", "options", "metadata")}, **test}
    out["vars"] = {**(default.get("vars") or {}), **(test.get("vars") or {})}
    options = {**(default.get("options") or {}), **(test.get("options") or {})}
    if options:
        out["options"] = options
    metadata = {**(default.get("metadata") or {}), **(test.get("metadata") or {})}
    if metadata:
        out["metadata"] = metadata
    own = list(test.get("assert") or [])
    inherited = [] if options.get("disableDefaultAsserts") else list(default.get("assert") or [])
    if inherited or own:
        out["assert"] = inherited + own
    return out


def _expand_vars(test: dict) -> list[dict]:
    """One test per combination of array vars (promptfoo's var expansion), unless disabled."""
    vars_ = test.get("vars") if isinstance(test.get("vars"), dict) else {}
    arrays = {k: v for k, v in vars_.items() if isinstance(v, list)}
    if not arrays or (test.get("options") or {}).get("disableVarExpansion"):
        return [test]
    keys = list(arrays)
    return [{**test, "vars": {**vars_, **dict(zip(keys, combo, strict=True))}}
            for combo in itertools.product(*(arrays[k] for k in keys))]  # fmt: skip


def suite_tests(records: list[Any], base: Path | None = None) -> list[dict]:
    """Every test of a promptfoo file, `defaultTest` merged and vars expanded: from a config, an output
    file (the tests as run, each once), result lines, or a tests file."""
    tests: list[dict] = []
    seen: set[str] = set()
    for r in records:
        if is_output(r):
            for res in r["results"]["results"]:
                _add_result_test(res, tests, seen)
        elif is_result(r):
            _add_result_test(r, tests, seen)
        elif is_config(r):
            default = r.get("defaultTest") if isinstance(r.get("defaultTest"), dict) else {}
            if isinstance(r.get("defaultTest"), str):
                loaded = _load_tests(r["defaultTest"], base)
                default = loaded[0] if loaded and isinstance(loaded[0], dict) else {}
            if r.get("scenarios"):
                report.dropped(
                    "scenarios (run promptfoo and import its output file to get their tests)",
                    len(r["scenarios"]),
                )
            raw = r.get("tests")
            items = [raw] if isinstance(raw, (str, dict)) else list(raw or [])
            for item in items:
                for t in _load_tests(item, base) if isinstance(item, str) else [item]:
                    if not is_test(t) and isinstance(t, dict) and ("path" in t or "config" in t):
                        report.dropped("test generators (run promptfoo and import its output file instead)")
                        continue
                    if isinstance(t, dict):
                        tests += _expand_vars(_merge_default(t, default))
        elif is_test(r):
            tests += _expand_vars(dict(r))
        else:
            report.dropped("records that are not a promptfoo config, test, output file or result")
    return tests


def _add_result_test(res: dict, tests: list[dict], seen: set[str]) -> None:
    tc = res.get("testCase") if isinstance(res.get("testCase"), dict) else None
    if tc is None:
        return
    tc = {k: v for k, v in tc.items() if k in _TEST_KEYS}
    key = case_id(tc)
    if key not in seen:  # a test run against several prompts or providers, or repeated, is one case
        seen.add(key)
        tests.append(tc)


# -- tests as fiden cases --------------------------------------------------------------------------------


def case_id(test: dict) -> str:
    """A test's stable id: its vars and assertions (the same test read twice is one case)."""
    body = json.dumps({"vars": plain(test.get("vars") or {}), "assert": plain(test.get("assert") or [])},
                      sort_keys=True, default=str)  # fmt: skip
    return "pf-" + hashlib.sha256(body.encode()).hexdigest()[:16]


def _tool_name(v: Any) -> str | None:
    """A tool matcher that names exactly one tool (no pattern wildcards, no count bounds)."""
    if isinstance(v, dict):
        if set(v) - {"name", "pattern", "type"} or v.get("type") not in (None, "tool"):
            return None
        v = v.get("name") or v.get("pattern")
    return v if isinstance(v, str) and v.strip() and not any(c in v for c in "*?[") else None


def expected_of(asserts: list[Any]) -> tuple[dict, list[int]]:
    """(fiden's expected outcome from the assertions it can check, the indexes of those it cannot)."""
    exp: dict[str, Any] = {}
    facts: list[str] = []
    calls: list[dict] = []
    sequence: list[str] | None = None
    forbidden: list[str] = []
    unmapped: list[int] = []
    for i, a in enumerate(asserts):
        if not isinstance(a, dict) or any(a.get(k) for k in ("transform", "contextTransform", "config")):
            unmapped.append(i)
            continue
        typ, v = str(a.get("type") or ""), a.get("value")
        if typ == "equals" and "answer" not in exp and v is not None and not callable(v):
            exp["answer"] = v
        elif typ in ("icontains", "contains") and isinstance(v, (str, int, float)) and str(v).strip():
            facts.append(str(v))
        elif typ in ("icontains-all", "contains-all") and isinstance(v, list) and v and all(
                isinstance(x, (str, int, float)) and str(x).strip() for x in v):  # fmt: skip
            facts += [str(x) for x in v]
        elif typ == "trajectory:tool-used" and (names := [_tool_name(x) for x in (v if isinstance(v, list) else [v])]) \
                and all(names):  # fmt: skip
            calls += [{"name": n} for n in names]
        elif typ == "trajectory:tool-args-match" and isinstance(v, dict) and (name := _tool_name(
                {k: x for k, x in v.items() if k in ("name", "pattern", "type")})) and v.get("mode", "partial") == "partial" \
                and isinstance(v.get("args", v.get("arguments")), dict) and not v.get("defaults") and not v.get("ignore"):  # fmt: skip
            calls.append({"name": name, "args": v.get("args", v.get("arguments"))})
        elif typ == "trajectory:tool-sequence" and sequence is None:
            steps = v if isinstance(v, list) else v.get("steps") if isinstance(v, dict) else None
            mode = (
                "in_order"
                if isinstance(v, list)
                else (v.get("mode") or "in_order")
                if isinstance(v, dict)
                else None
            )
            names = [_tool_name(s) for s in steps or []]
            if mode == "in_order" and names and all(names):
                sequence = names  # type: ignore[assignment]
            else:
                unmapped.append(i)
        elif typ == "not-trajectory:tool-used" and (name := _tool_name(v)):
            forbidden.append(name)
        else:
            unmapped.append(i)
    if facts:
        exp["facts"] = facts
    if sequence is not None and calls and [c["name"] for c in calls] != sequence:
        # fiden orders every expected call or none: a sequence over other calls stays promptfoo's
        unmapped += [
            i
            for i, a in enumerate(asserts)
            if isinstance(a, dict) and a.get("type") == "trajectory:tool-sequence"
        ]
        sequence = None
    if sequence is not None:  # the sequence alone, or ordering exactly the calls expected
        exp["tool_calls"] = calls or [{"name": n} for n in sequence]
        exp["tool_calls_ordered"] = True
    elif calls:
        exp["tool_calls"] = calls
    if forbidden:
        exp["forbidden_tools"] = forbidden
    return exp, sorted(unmapped)


def _canonical(value: Any) -> str:
    return json.dumps(plain(value), sort_keys=True, default=str)


def test_case(test: dict) -> Case:
    """A promptfoo test as a fiden case (the module doc has the mapping)."""
    asserts = list(test.get("assert") or [])
    expected, unmapped = expected_of(asserts)
    for i in unmapped:
        a = asserts[i]
        report.unmapped(f"assertion {a.get('type') if isinstance(a, dict) else type(a).__name__}")
    if test.get("threshold") is not None:
        report.note("a test's threshold (pass on a partial score) is kept in meta; fiden's expectation scorer "
                    "passes a case only when all its checks pass")  # fmt: skip
    if any(isinstance(a, dict) and a.get("type") in ("contains", "contains-all") for a in asserts):
        report.note("contains and contains-all became facts, which fiden matches ignoring case")
    vars_ = test.get("vars") if isinstance(test.get("vars"), dict) else {"vars": test.get("vars")}
    meta: dict[str, Any] = {"source": "promptfoo",
                            "promptfoo": {"test": plain(test), "unmapped": unmapped, "expected": plain(expected)}}  # fmt: skip
    if test.get("description"):
        meta["description"] = str(test["description"])
    return Case(id=case_id(test), inputs=dict(vars_), expected=expected or None, meta=meta)


def _to_cases(records: list[Any], base: Path | None = None, **_: Any) -> list[Case]:
    return [test_case(t) for t in suite_tests(records, base)]


# -- results as traces -----------------------------------------------------------------------------------


def _usage(u: Any) -> dict | None:
    """promptfoo's `TokenUsage` (prompt, completion, total, completionDetails.reasoning) in fiden's names."""
    if not isinstance(u, dict) or not any(
        isinstance(u.get(k), int) for k in ("prompt", "completion", "total")
    ):
        return None
    out = {"input_tokens": int(u.get("prompt") or 0), "output_tokens": int(u.get("completion") or 0)}
    if isinstance(u.get("total"), int):
        out["total_tokens"] = u["total"]
    details = u.get("completionDetails") if isinstance(u.get("completionDetails"), dict) else {}
    for key, field in (("reasoning_tokens", "reasoning"), ("cache_read_input_tokens", "cacheReadInputTokens"),
                       ("cache_write_input_tokens", "cacheCreationInputTokens")):  # fmt: skip
        if isinstance(details.get(field), int) and details[field]:
            out[key] = details[field]
    return out


def _result_trace(res: dict, eval_id: str | None, at: float) -> Trace:
    tc = {k: v for k, v in (res.get("testCase") or {}).items() if k in _TEST_KEYS}
    cid = case_id(tc) if tc else None
    provider = (
        res.get("provider") if isinstance(res.get("provider"), dict) else {"id": str(res.get("provider"))}
    )
    pid = str(provider.get("id") or "provider")
    response = res.get("response") if isinstance(res.get("response"), dict) else {}
    prompt = res.get("prompt") if isinstance(res.get("prompt"), dict) else {}
    latency = (res.get("latencyMs") or response.get("latencyMs") or 0) / 1000
    error = res.get("error") or response.get("error") if res.get("failureReason") == 2 else None
    attrs: dict[str, Any] = {"provider": pid}
    if pid and not pid.startswith(_CODE_PROVIDERS):
        attrs["model"] = pid
    if (u := _usage(response.get("tokenUsage") or res.get("tokenUsage"))) is not None:
        attrs["usage"] = encode(u)
    cost = res.get("cost", response.get("cost"))
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        attrs["cost_usd"] = float(cost)
    if response.get("cached"):
        attrs["cached"] = True
    if prompt.get("label"):
        attrs["prompt"] = {"name": prompt["label"]}
    span = Span(span_id=f"{res.get('id') or cid}-call", parent_id=None,
                name=str(provider.get("label") or pid), kind="agent" if pid.startswith(_CODE_PROVIDERS) else "llm",
                inputs=encode(prompt.get("raw")), output=encode(response.get("output")), error=error,
                start=at, end=at + latency, attrs=attrs)  # fmt: skip
    grading = res.get("gradingResult") if isinstance(res.get("gradingResult"), dict) else {}
    outcome: dict[str, Any] = {"passed": bool(res.get("success")), "score": float(res.get("score") or 0.0),
                               "detail": str(grading.get("reason") or res.get("error") or "")[:500]}  # fmt: skip
    named = {k: float(v) for k, v in (res.get("namedScores") or {}).items() if isinstance(v, (int, float))}
    if named:
        outcome["feedback"] = named
    checks = [{"type": (c.get("assertion") or {}).get("type"), "pass": c.get("pass"), "score": c.get("score"),
               "reason": c.get("reason")} for c in grading.get("componentResults") or [] if isinstance(c, dict)]  # fmt: skip
    if checks:
        outcome["assertions"] = checks
    if error:
        outcome.update(passed=False, score=0.0, detail=f"crashed: {error}"[:500])
    if tc and (exp := expected_of(list(tc.get("assert") or []))[0]):
        outcome["expected"] = exp
    meta: dict[str, Any] = {"source": "promptfoo", "provider": pid}
    if eval_id:
        meta["eval_id"] = eval_id
    if prompt.get("label"):
        meta["prompt"] = prompt["label"]
    if cid:  # every run of one test (prompts, providers, repeats) is one statistical unit
        meta["group"] = f"promptfoo-case:{cid}"
    if isinstance(res.get("repeatIndex"), int):
        meta["repeat"] = res["repeatIndex"]
    if res.get("traceId"):
        meta["otel_trace_id"] = res["traceId"]  # promptfoo's W3C trace of the call, when tracing was on
    if attrs.get("cost_usd") is not None:
        meta["cost_usd"] = attrs["cost_usd"]
    trace_id = str(res.get("id") or f"{eval_id}:{res.get('testIdx')}:{res.get('promptIdx')}:{pid}")
    trace = Trace(trace_id=trace_id, name=str(tc.get("description") or res.get("description") or prompt.get("label") or "promptfoo"),
                  inputs=encode(res.get("vars") or tc.get("vars")), output=encode(response.get("output")), error=error,
                  start=at, end=at + latency, spans=[span], case_id=cid, outcome=outcome, meta=meta)  # fmt: skip
    return finish_trace(trace)


def from_promptfoo(
    records: list[Any], feedback: str | None = None, threshold: float = 0.5, **_: Any
) -> list[Trace]:
    """Traces from an eval's results (an output file, or its JSON Lines); a config alone has none."""
    traces: list[Trace] = []
    for r in records:
        if is_output(r):
            summary = r["results"]
            at = parse_time(summary.get("timestamp"))
            for res in summary["results"]:
                if isinstance(res, dict):
                    traces.append(_result_trace(res, r.get("evalId") or r.get("id"), at))
            if summary.get("version") != 3:
                report.note(f"an output file of results version {summary.get('version')}: read as version 3")
        elif is_result(r):
            traces.append(_result_trace(r, r.get("evaluationId"), 0.0))
    if not traces and records:
        report.note("a promptfoo config or tests file: test cases, no runs (so no traces)")
    return traces


# -- fiden cases as promptfoo tests ----------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _answer_assertion(spec: Any) -> dict:
    """fiden's answer check as the promptfoo assertion that checks the same (`fiden.groundtruth._answer_ok`)."""
    if isinstance(spec, dict) and "value" in spec:
        want, match, tol = spec["value"], spec.get("match", "exact"), float(spec.get("tol", 1e-6))
    else:
        want, match, tol = spec, "exact", 1e-6
    if match == "normalized":
        return {"type": "javascript",
                "value": f"String(output).replace(/\\s+/g, ' ').trim().toLowerCase() === {json.dumps(_norm(want))}"}  # fmt: skip
    if match == "number":
        from fiden.groundtruth import _number

        w = _number(want)
        if w is None:
            return {"type": "equals", "value": want}
        return {"type": "javascript", "value": (
            "(() => { const m = String(output).match(/^\\s*[$€£]?\\s*(-?[\\d,]*\\.?\\d+)\\s*%?\\s*$/); "
            f"if (!m) return false; const got = parseFloat(m[1].replace(/,/g, '')); "
            f"return Math.abs(got - ({w!r})) <= {tol!r} * Math.max(1, Math.abs({w!r})); }})()")}  # fmt: skip
    return {"type": "equals", "value": want}


def assertions_of(expected: Any) -> tuple[list[dict], list[str]]:
    """(promptfoo assertions for fiden's expected outcome, the keys that have none)."""
    if not isinstance(expected, dict):
        return ([{"type": "equals", "value": expected}] if expected is not None else []), []
    out: list[dict] = []
    left: list[str] = []
    if "answer" in expected:
        out.append(_answer_assertion(expected["answer"]))
    out += [{"type": "icontains", "value": f} for f in expected.get("facts") or []]
    calls = expected.get("tool_calls") or []
    for c in calls:
        if c.get("args"):
            out.append(
                {"type": "trajectory:tool-args-match", "value": {"name": c["name"], "args": c["args"]}}
            )
        else:
            out.append({"type": "trajectory:tool-used", "value": c["name"]})
    if expected.get("tool_calls_ordered") and len(calls) > 1:
        out.append(
            {
                "type": "trajectory:tool-sequence",
                "value": {"mode": "in_order", "steps": [c["name"] for c in calls]},
            }
        )
    out += [{"type": "not-trajectory:tool-used", "value": n} for n in expected.get("forbidden_tools") or []]
    left += [
        k
        for k in expected
        if k not in ("answer", "facts", "tool_calls", "tool_calls_ordered", "forbidden_tools")
    ]
    return out, left


def to_promptfoo(cases: list[Case]) -> tuple[list[dict], dict[str, int]]:
    """(promptfoo tests for `cases`, the expected keys left out and how often). A case imported from
    promptfoo whose expected outcome has not changed is written as it was read; a changed one gets
    assertions for what it expects now, plus its original assertions fiden could not check."""
    tests: list[dict] = []
    left_out: dict[str, int] = {}
    for c in cases:
        pf = c.meta.get("promptfoo") if isinstance(c.meta.get("promptfoo"), dict) else None
        original = pf.get("test") if pf and isinstance(pf.get("test"), dict) else None
        if original is not None and _canonical(pf.get("expected") or {}) == _canonical(c.expected or {}) \
                and _canonical(original.get("vars") or {}) == _canonical(c.inputs):  # fmt: skip
            tests.append(plain(original))
            continue
        asserts, left = assertions_of(plain(c.expected))
        for k in left:
            left_out[k] = left_out.get(k, 0) + 1
        if original is not None:  # changed since import: what fiden could not check still goes back
            old = list(original.get("assert") or [])
            asserts += [old[i] for i in pf.get("unmapped") or [] if i < len(old)]
        inputs = plain(c.inputs)
        test: dict[str, Any] = {"description": str(c.meta.get("description") or (original or {}).get("description") or c.id),
                                "vars": inputs if isinstance(inputs, dict) else {"input": inputs}}  # fmt: skip
        if asserts:
            test["assert"] = asserts
        metadata = {**((original or {}).get("metadata") or {}), "fiden_case_id": c.id}
        if c.tags:
            metadata["fiden_tags"] = list(c.tags)
        test["metadata"] = metadata
        for k in ("threshold", "options", "provider", "providers", "prompts"):
            if original is not None and original.get(k) is not None:
                test[k] = original[k]
        tests.append(test)
    return tests, left_out


def dumps(tests: list[dict], path: str | Path) -> str:
    """The tests as the file `path` names: YAML for .yaml / .yml (needs pyyaml), else JSON."""
    if Path(path).suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            raise ValueError(
                "writing YAML needs pyyaml: pip install 'fiden[yaml]', or name a .json file"
            ) from None
        head = ("# promptfoo tests written by fiden (fiden export --format promptfoo). Use them from a config:\n"
                "#   tests: file://" + Path(path).name + "\n")  # fmt: skip
        return head + yaml.safe_dump(tests, sort_keys=False, allow_unicode=True, width=120)
    return json.dumps(tests, indent=2, ensure_ascii=False) + "\n"


SOURCE = TraceSource("promptfoo", "a promptfoo file", _detect, from_promptfoo, order=35, to_cases=_to_cases)
