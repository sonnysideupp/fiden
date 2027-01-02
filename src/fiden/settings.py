"""`fiden.toml`: one file that says where everything for a project lives, so commands need no paths.

    project = "app.py:project"         # the Project (module:attr or file.py:attr)
    name = "support-agent"             # without a project: the name fiden worker announces
    traces = "traces/prod.jsonl"         # production traces to draft tests from and to label
    tests = "fiden/tests.jsonl"      # drafted and confirmed expected outcomes
    labels = "fiden/labels.jsonl"    # human pass/fail labels on judged outputs
    checks = "fiden_checks.json"     # deterministic checks
    workdir = ".fiden"               # caches, gate ledger, run history (the one work dir: a project
                                     # that sets another is refused, fiden.actions.workdir_of)

    [draft]
    llm = "anthropic:claude-sonnet-5-5"
    brief_file = "docs/agent_policy.md"  # or brief = "..."
    blind = false

    [review]
    port = 8765
    by = "your-name"

    [judge]                            # what fiden cloud's Judge health page reports
    model = "gpt-5"                    # the production judge's model (unknown when unset)
    agent_model = "gpt-5"              # default: the model in the traces' meta
    view = "judge_view.py:view"        # trace -> the text the judge is given, for the audit

    [worker]
    examples = false                   # send short redacted failure examples to fiden cloud
    annotation = false                 # send the annotation queue's outputs (redacted) to fiden cloud
    jobs_per_day = 200                 # the most jobs fiden worker runs per UTC day

    [monitor]                          # fiden monitor: online scoring, drift, the annotation queue
    sample_rate = 0.1                  # share of new traces the judges score
    daily_budget = 2000                # judge calls per UTC day, at most
    components = ["planner"]           # components with their own judge (rubric in .fiden/components/)
    sessions = true                    # also judge each finished conversation as a unit

    [concurrency]                      # how many at once (fiden.concurrency)
    runs = 8                           # agent runs; the agent must be thread-safe above 1
    claude-code = 2                    # model calls per provider

    [gate]                             # the gate's design (fiden.evals.design); default: "paired-v2"
    design = "paired-v2"               # or "paired-v1", fiden 0.1's default (bootstrap CI + sign test)
    must_pass = ["category:adversarial"]   # tags whose significant regressions reject on their own
    max_trials = 5                     # and min_trials, budget, pool, harm_alpha, regression_q, looks, seed, ...

    [sealed]                           # the held-out cases live outside the repo (fiden seal migrate)
    id = "s-0123456789abcdef"          # the sealed store, under $FIDEN_SEALED_HOME
    scan = ["~/.my_eval_runs"]         # other dirs that may hold held-out answers: fiden doctor reads them

    [errors]                           # what counts as a tool error (fiden.attribution.ErrorRules)
    error_patterns = ["no data recorded"]   # tool outputs matching these are error results
    expect_data = ["search_*"]         # tools whose empty result is an error
    fail_ungrounded = false            # fail judged passes that mask a tool error (default: report)

    [sandbox]                          # gates run in a sandbox (fiden.sandbox): what a verdict needs
    min_fidelity = 0.8                 # the fidelity interval's lower bound reaches this
    max_shift = 0.25                   # the pass-rate shift's interval lies within ±this
    max_simulated_rate = 0.05          # at most this share of tool calls simulated by a model

    [optimize.code]                    # `fiden optimize --proposers code` (fiden.optimize.code)
    editable = ["agent/gates.py"]      # what the coding agent may change: files, "dir/", globs
    read = ["../shared/src"]           # read-only roots it may read (outside the repository)
    model = "claude-code:sonnet"       # or claude-code:opus, or module:attr naming a CodingAgent
    max_proposals = 1                  # coding-agent sessions per round
    timeout = 1800                     # seconds per session

Paths are relative to the file. Commands look for it in the current directory and its parents;
explicit command-line arguments always win."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from fiden.attribution import ErrorRules

FILENAME = "fiden.toml"

TEMPLATE = """# fiden project file. Paths are relative to this file.
project = "app.py:project"
traces = "traces/prod.jsonl"
tests = "fiden/tests.jsonl"
labels = "fiden/labels.jsonl"
checks = "fiden_checks.json"
workdir = ".fiden"
# What the agent should and should not do, read by the judge, labeler, drafter and proposer.
# behavior = "BEHAVIOR.md"
# Output keys that carry the answer (a grader's reward, the expected actions): kept from reviewers
# and drafters, who would otherwise just copy them.
# redact = ["reward", "expected_actions"]

[draft]
{draft_llm}
# brief_file = "docs/agent_policy.md"
blind = false

[review]
port = 8765
by = "{by}"
# A shared server (fiden review --host 0.0.0.0): sign in with access keys (fiden reviewers add),
# with Google through a Supabase project, or both. allow is who may sign in with Google.
# url = "https://review.example.com"
# allow = ["ana@example.com", "@example.com"]
# [review.supabase]
# url = "https://<project-ref>.supabase.co"   # or $FIDEN_SUPABASE_URL
# anon_key = "..."                             # public; or $FIDEN_SUPABASE_ANON_KEY

[privacy]
# Replaced with placeholders before anything is sent to a model; replies are restored locally.
# Default: all of these. pii = [] turns it off.
# pii = ["secret", "email", "card", "ssn", "phone", "ip"]
# patterns = {{ account = "ACC-\\d{{8}}" }}   # your own formats
# user_ids = "hash"   # end-user ids on traces: hash (default; key from $FIDEN_USER_ID_SALT), keep or drop

[loop]
# fiden loop / fiden worker: watch new traces, report new failure types, draft tests, and search for
# a fix once enough tests are confirmed. Accepted changes go to a branch or a pull request.
# every = 60                    # minutes between runs of `fiden loop --every`
# min_cases = 5                 # failures of a type before it is reported
# min_confirmed = 10            # confirmed tests since the last search before the next one
# judge_sample = 0.2            # share of unscored traces the project's scorer grades
# config_file = "agent_config.json"   # where the agent's config lives in the repo
# github_repo = "acme/support-agent"  # open pull requests there (token from $GITHUB_TOKEN)
# webhook = "https://hooks.slack.com/services/..."   # alerts for new failure types and changes

[judge]
# For fiden cloud's Judge health page and fiden worker's report.
# model = "gpt-5"                      # the production judge's model: checked against the agent's family
# agent_model = "gpt-5"                # default: the model recorded in the traces
# view = "judge_view.py:view"          # trace -> the text your judge is given (for the input audit)

[worker]
# examples = false                     # send up to 2 short, redacted failure examples per type to fiden cloud
# annotation = false                   # send the annotation queue's outputs (redacted) to fiden cloud, to label there
# jobs_per_day = 200                   # the most jobs this worker runs per UTC day (each within [budget])

[monitor]
# fiden monitor / fiden worker (job kind "monitor"): score a random sample of new traces, test for drift,
# flag failure types the test set misses, keep the annotation queue filled.
# sample_rate = 0.1             # share of new traces scored
# daily_budget = 2000           # judge calls per UTC day (run, component and session judges together)
# components = ["planner"]      # components with their own judge (rubric: .fiden/components/NAME/rubric.md)
# sessions = false              # also judge each finished conversation (session) as a unit
# alpha = 0.05                  # chance of any false drift alarm per epoch, over every metric and look
# min_samples = 50              # scored runs on each side before anything may alarm
# judge = "claude-code:haiku"   # without a project: the judge model, with rubric = "..."
# sandbox_remeasure = false     # after syncing the sandbox with new traffic, measure its fidelity again (agent runs)

[issues]
# The Issues inbox (fiden issues, fiden ui): the failure types and drift alarms fiden monitor follows.
# importance = {{ money = 1, safety = 2 }}     # a tag -> severity levels it adds
# tags = {{ "refund*" = "money" }}             # a tool (glob) its failing runs called -> a tag
# repo_url = "https://github.com/acme/agent"   # links the commit a deploy is named for

# [[alerts.destinations]]                      # issue alerts: new, spike, regressed, escalated
# name = "oncall"
# kind = "slack"                               # slack (an incoming webhook) or webhook (generic JSON)
# url_env = "FIDEN_SLACK_WEBHOOK"              # the URL, from this environment variable
# min_severity = "high"                        # and digest = true, max_per_hour = 10, tags = ["money"]

[concurrency]
# runs = 8                     # agent runs at once (default: the project's workers); the agent must be thread-safe
# claude-code = 2              # model calls at once per provider (default 4; or $FIDEN_CLAUDE_CODE_WORKERS)
# anthropic = 16               # hosted APIs: anthropic, openai, fiden (default 16)
# local = 8                    # an OpenAI-compatible server on localhost (default 8)

[errors]
# Every run is given an error class (tool, tool_args, model, harness, infra, quality; see
# fiden.attribution). Infra runs (a provider's rate limit, a replay miss) are left out of pass rates.
# error_patterns = []          # regexes: tool outputs matching one are error results
# expect_data = []             # tools (fnmatch, "*" for all) whose empty result is an error
# failure_claims = []          # regexes: answers that say the data could not be loaded
# fail_ungrounded = false      # also fail judged passes whose answer reports a tool failure
# retries = 2                  # reruns of a run a transient infra error stopped (rate limit, overload)
# backoff = 2.0                # seconds before the first rerun; doubles each time

[sandbox]
# Gates run in a sandbox (fiden sandbox) have a verdict only while it is measured faithful to production.
# min_fidelity = 0.8           # the fidelity interval's lower bound reaches this
# max_shift = 0.25             # the pass-rate shift's interval (sandbox - production) lies within ±this
# max_simulated_rate = 0.05    # at most this share of the gate's tool calls simulated by a model

[optimize.code]
# fiden optimize --proposers code: a coding agent (Claude Code on your plan) edits these files in a
# git worktree; each commit is raced, validated and gated like a config. Paths are relative to this file.
# editable = ["agent/gates.py", "agent/prompts/"]   # the only files it may change
# read = ["../shared/src"]                          # read-only roots outside the repository
# model = "claude-code:sonnet"                      # or claude-code:opus
# max_proposals = 1                                 # sessions per round
# timeout = 1800                                    # seconds per session
# copy_ignored = [".env"]                           # git-ignored files each worktree needs

[budget]
# Limits per command; reaching one stops cleanly and leaves unrun cases unscored.
# llm_calls = 2000
# llm_usd = 20.0
# price = {{ input = 3.0, output = 15.0 }}   # USD per million tokens, for providers that report no cost
# agent_runs = 5000                         # per optimize; the gate's runs are reserved
"""


MONITOR_KEYS = {
    "sample_rate", "daily_budget", "components", "component_calls", "sessions", "session_idle_minutes",
    "min_failures", "coverage_similarity", "queue_size", "random_share", "rebuild_queue_at", "horizon_days",
    "alpha", "min_samples", "min_effect", "reference_days", "epoch_days",
    "slot_after",
    "store", "judge", "rubric", "component_judge", "session_judge", "every",
    "sandbox_remeasure",
}  # fmt: skip


@dataclass
class Settings:
    root: Path = field(default_factory=Path.cwd)
    project: str | None = None
    name: str | None = None  # the project's name when there is no `project` (a monitoring-only worker)
    traces: Path | None = None
    tests: Path = Path("fiden/tests.jsonl")
    labels: Path = Path("fiden/labels.jsonl")
    checks: Path = Path("fiden_checks.json")
    workdir: Path = Path(".fiden")
    workdir_set: bool = False  # fiden.toml sets `workdir` (else it is the default, .fiden beside it)
    draft_llm: str | None = None
    draft_brief: str = ""
    draft_blind: bool = False
    review_port: int = 8765
    review_by: str = "human"
    review_host: str = "127.0.0.1"
    review_hosts: list[str] = field(default_factory=list)  # host names a shared server answers to
    review_url: str | None = None  # the address people open, when a proxy is in front
    review_allow: list[str] = field(default_factory=list)  # who may sign in with Google: emails, @domains
    review_supabase: dict = field(default_factory=dict)  # url, anon_key, provider
    loop: dict = field(default_factory=dict)  # [loop]: policy, schedule, where changes go
    judge: dict = field(default_factory=dict)  # [judge]: model, agent_model, view
    worker: dict = field(default_factory=dict)  # [worker]: examples, annotation, jobs_per_day
    monitor: dict = field(default_factory=dict)  # [monitor]: online scoring, drift, the annotation queue
    issues: dict = field(default_factory=dict)  # [issues]: the Issues inbox (fiden.issues.IssuesPolicy)
    alerts: dict = field(default_factory=dict)  # [alerts]: where issue alerts go (fiden.issues.alerts)
    redact: tuple[str, ...] = ()  # output keys people and drafters must not see (e.g. a grader's answer key)
    pii: tuple[str, ...] = (
        "secret",
        "email",
        "card",
        "ssn",
        "phone",
        "ip",
    )  # kept from models (fiden.redact)
    pii_patterns: dict[str, str] = field(default_factory=dict)
    # how end-user ids are stored on traces: hash (default; salt from FIDEN_USER_ID_SALT), keep or drop
    # (fiden.tracing.production)
    user_ids: str = "hash"
    budget_llm_calls: int | None = None
    budget_llm_usd: float | None = None
    budget_price: dict[str, float] = field(default_factory=dict)  # input / output, USD per million tokens
    budget_agent_runs: int | None = None
    concurrency: dict[str, int] = field(default_factory=dict)  # [concurrency]: runs, and calls per provider
    errors: ErrorRules | None = None  # [errors]: what counts as a tool error, infra retries
    gate: dict = field(
        default_factory=dict
    )  # [gate]: the gate's design and its settings (fiden.evals.design)
    behavior: Path | None = None  # the intended-behavior file (default: BEHAVIOR.md beside this file)
    # [optimize]: proposer settings; "code" is a fiden.optimize.code.CodeSettings ([optimize.code])
    optimize: dict = field(default_factory=dict)
    # [sealed]: the sealed store holding the held-out cases (fiden.sealed), by id; the store itself is
    # under $FIDEN_SEALED_HOME (the user's data directory), never in the repository
    sealed: dict = field(default_factory=dict)
    # [sandbox]: min_fidelity, max_shift, max_simulated_rate for gates run in a sandbox (GatePolicy's
    # fields of those names; `fiden.evals.gate.GatePolicy.from_settings`)
    sandbox: dict = field(default_factory=dict)
    path: Path | None = None  # the file these came from, if any

    @property
    def history(self) -> Path:
        return self.workdir / "history.jsonl"


def draft_llm_line(environ=None, which=None) -> str:
    """fiden.toml's `[draft] llm` line for `fiden init`: a model this machine can use (what `fiden
    doctor` checks: an Anthropic key, else a signed-in Claude Code), else the line commented out, so a
    fresh fiden.toml never names a model doctor then fails on."""
    import os
    import shutil

    environ = os.environ if environ is None else environ
    which = shutil.which if which is None else which
    if (environ.get("ANTHROPIC_API_KEY") or "").strip():
        return 'llm = "anthropic:claude-sonnet-5-5"   # drafts tests and proposes changes'
    if which("claude"):
        return 'llm = "claude-code:sonnet"   # drafts tests and proposes changes, on your Claude plan'
    return ('# llm = "anthropic:claude-sonnet-5-5"   # the model that drafts tests and proposes changes: '
            "set one `fiden doctor` finds usable")  # fmt: skip


def template(by: str) -> str:
    """The fiden.toml `fiden init` writes, for reviewer `by`."""
    return TEMPLATE.format(by=by, draft_llm=draft_llm_line())


def find(start: str | Path | None = None) -> Path | None:
    here = Path(start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / FILENAME).is_file():
            return d / FILENAME
    return None


# [sandbox]: what a gate's runs in a sandbox need for a verdict (fiden.evals.gate.GatePolicy's fields of these
# names), each a share in [0, 1], max_shift above 0 (no interval lies within ±0)
SANDBOX_LIMITS = ("min_fidelity", "max_shift", "max_simulated_rate")

# Every key fiden.toml may have, per table: checked all at once, so one run reports every mistake.
_KEYS: dict[str, set[str]] = {
    "": {"project", "name", "traces", "tests", "labels", "checks", "workdir", "redact", "draft", "review",
         "privacy", "budget", "loop", "judge", "worker", "monitor", "behavior", "concurrency", "errors",
         "gate", "optimize", "issues", "alerts", "sealed", "sandbox"},
    "review": {"port", "by", "host", "hosts", "url", "allow", "supabase"},
    "loop": {"window", "min_cases", "growth", "judge_sample", "draft_per_tick", "min_confirmed", "rounds",
             "max_runs", "every", "config_file", "github_repo", "base", "remote", "token_env", "webhook",
             "github_api"},
    "budget": {"llm_calls", "llm_usd", "price", "agent_runs"},
    "judge": {"model", "agent_model", "view"},
    "worker": {"examples", "annotation", "jobs_per_day"},
    "monitor": MONITOR_KEYS,
    "optimize": {"code"},
    "privacy": {"pii", "patterns", "user_ids"},
    "sealed": {"id", "scan"},
    "sandbox": set(SANDBOX_LIMITS),
}  # fmt: skip


# What each value must be, where a wrong type would otherwise crash later (`project = 5` has no
# `.partition`): one line per mistake, reported with the unknown keys
_STRINGS = {
    "project": "a string, file.py:attr or module:attr",
    **{k: "a string, a path relative to fiden.toml" for k in ("traces", "tests", "labels", "checks", "workdir",
                                                              "behavior")},
}  # fmt: skip
_TABLES = ("draft", "review", "privacy", "budget", "loop", "judge", "worker", "monitor", "concurrency", "errors",
           "gate", "optimize", "issues", "alerts")  # fmt: skip
_REVIEW = {"port": int, "by": str, "host": str, "url": str}


def _mistyped(data: dict) -> list[str]:
    out = [f"{key} must be {what}, not {_kind(data[key])}" for key, what in _STRINGS.items()
           if key in data and not isinstance(data[key], str)]  # fmt: skip
    # (the tables in _KEYS are checked by _unknown)
    out += [f"[{t}] must be a table, not {_kind(data[t])}" for t in _TABLES
            if t in data and not isinstance(data[t], dict) and t not in _KEYS]  # fmt: skip
    review = data.get("review")
    if isinstance(review, dict):
        out += [f"review.{k} must be {'a whole number' if typ is int else 'a string'}, not {_kind(review[k])}"
                for k, typ in _REVIEW.items()
                if k in review and (not isinstance(review[k], typ) or isinstance(review[k], bool))]  # fmt: skip
    draft = data.get("draft")
    if isinstance(draft, dict):
        out += [f"draft.{k} must be a string, not {_kind(draft[k])}" for k in ("llm", "brief", "brief_file")
                if k in draft and not isinstance(draft[k], str)]  # fmt: skip
    return out


def _sandbox_limits(table: dict, file: Path) -> dict[str, float]:
    """[sandbox]'s limits, each a number in [0, 1] (max_shift above 0), as floats."""
    out: dict[str, float] = {}
    for key in SANDBOX_LIMITS:
        if key not in table:
            continue
        v = table[key]
        number = isinstance(v, (int, float)) and not isinstance(v, bool)
        if not number or not (v > 0 if key == "max_shift" else v >= 0) or v > 1:
            span = "above 0 and at most 1" if key == "max_shift" else "from 0 to 1"
            raise ValueError(f"{file}: sandbox.{key} must be a share {span}, not {_kind(v)}")
        out[key] = float(v)
    return out


def _kind(value) -> str:
    """How TOML wrote `value`: a table, an array, a number, true/false."""
    if isinstance(value, dict):
        return "a table"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, (int, float)):
        return f"the number {value}"
    return f"{value!r}"


def _unknown(data: dict) -> list[str]:
    """One line per table with keys fiden does not know (or a table that is not a table), with the
    closest known key as a hint: `unknown section [gatee] (did you mean [gate]?)`."""
    import difflib

    out = []
    for table, known in _KEYS.items():
        section = data if not table else data.get(table, {})
        if not isinstance(section, dict):
            out.append(f"[{table}] must be a table")
            continue
        for key in sorted(set(section) - known):
            near = difflib.get_close_matches(key, sorted(known), n=1)
            if not table and isinstance(section[key], dict):
                what, hint = f"unknown section [{key}]", near and f"[{near[0]}]"
            else:
                what, hint = (
                    f"unknown key {key!r}" + (f" in [{table}]" if table else ""),
                    near and repr(near[0]),
                )
            out.append(what + (f" (did you mean {hint}?)" if hint else ""))
    return out


def load(start: str | Path | None = None, path: str | Path | None = None) -> Settings:
    """Settings from `path`, or from the nearest fiden.toml; defaults when there is none."""
    file = Path(path) if path else find(start)
    if file is None:
        root = Path(start or Path.cwd()).resolve()
        s = Settings(root=root)
        s.tests, s.labels, s.checks, s.workdir = (root / p for p in (s.tests, s.labels, s.checks, s.workdir))
        return s
    try:
        data = tomllib.loads(file.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{file}: not valid TOML: {exc}") from None
    root = file.parent.resolve()
    problems = _unknown(data) + _mistyped(data)
    if problems:
        raise ValueError(f"{file}: " + "; ".join(problems))

    def rel(key: str, default: str | None) -> Path | None:
        value = data.get(key, default)
        return None if value is None else (root / value).resolve()

    draft, review = data.get("draft", {}), data.get("review", {})
    redact = data.get("redact", [])
    if not isinstance(redact, list) or not all(isinstance(k, str) for k in redact):
        raise ValueError(f"{file}: redact must be a list of output keys")
    privacy = data.get("privacy", {})
    pii = privacy.get("pii", list(Settings.pii))
    patterns = privacy.get("patterns", {})
    if not isinstance(pii, list) or not all(isinstance(k, str) for k in pii):
        raise ValueError(f"{file}: privacy.pii must be a list of kinds")
    if not isinstance(patterns, dict) or not all(isinstance(v, str) for v in patterns.values()):
        raise ValueError(f"{file}: privacy.patterns must map names to regular expressions")
    from fiden.redact import Redactor

    try:
        Redactor(pii, patterns)
    except (ValueError, Exception) as exc:  # noqa: BLE001 - re.error included: a bad pattern
        raise ValueError(f"{file}: [privacy] {exc}") from exc
    user_ids = privacy.get("user_ids", "hash")
    if user_ids not in ("hash", "keep", "drop"):
        raise ValueError(f'{file}: privacy.user_ids must be "hash", "keep" or "drop", not {user_ids!r}')
    supa = review.get("supabase", {})
    if not isinstance(supa, dict) or set(supa) - {"url", "anon_key", "provider"}:
        raise ValueError(f"{file}: [review.supabase] has url, anon_key and provider")
    allow = review.get("allow", [])
    if not isinstance(allow, list) or not all(isinstance(e, str) for e in allow):
        raise ValueError(f"{file}: review.allow must be a list of emails or @domains")
    loop = data.get("loop", {})
    budget = data.get("budget", {})
    price = budget.get("price", {})
    if not isinstance(price, dict) or set(price) - {"input", "output"}:
        raise ValueError(f"{file}: budget.price is {{ input = <USD per Mtok>, output = <USD per Mtok> }}")
    judge = data.get("judge", {})
    if not all(isinstance(v, str) for v in judge.values()):
        raise ValueError(f"{file}: [judge] values are strings")
    judge = dict(judge)
    if judge.get("view"):  # file.py:attr is relative to the settings file, like project
        target, sep, attr = judge["view"].partition(":")
        if target.endswith(".py"):
            judge["view"] = str((root / target).resolve()) + sep + attr
    worker = data.get("worker", {})
    for k in ("examples", "annotation"):
        if not isinstance(worker.get(k, False), bool):
            raise ValueError(f"{file}: worker.{k} is true or false")
    jpd = worker.get("jobs_per_day", 1)
    if isinstance(jpd, bool) or not isinstance(jpd, int) or jpd < 1:
        raise ValueError(f"{file}: worker.jobs_per_day is a whole number of at least 1")
    monitor = dict(data.get("monitor", {}))
    if monitor.get("store"):
        monitor["store"] = str((root / str(monitor["store"])).resolve())
    conc = data.get("concurrency", {})
    if not isinstance(conc, dict) or not all(
        isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in conc.values()
    ):
        raise ValueError(
            f"{file}: [concurrency] maps runs or a provider (claude-code, anthropic, ...) to a count >= 1"
        )
    gate = data.get("gate", {})
    if not isinstance(gate, dict):
        raise ValueError(f"{file}: [gate] is a table")
    from fiden.evals.design import DEFAULT_DESIGN, PairedV2, check_design

    try:
        check_design(gate.get("design", DEFAULT_DESIGN))
    except ValueError as exc:
        raise ValueError(f"{file}: [gate] {exc}") from None
    try:
        PairedV2.from_dict(gate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{file}: {exc}") from None
    optimize = data.get("optimize", {})
    optimize = dict(optimize)
    if optimize.get("code") == {}:  # the template's commented-out table: not set up
        del optimize["code"]
    if "code" in optimize:
        from fiden.optimize.code import CodeSettings

        if not isinstance(optimize["code"], dict):
            raise ValueError(f"{file}: [optimize.code] is a table")
        optimize["code"] = CodeSettings.from_table(optimize["code"], f"{file}: [optimize.code]")
    errors = None
    if "errors" in data:
        try:
            errors = ErrorRules.from_dict(data["errors"])
        except ValueError as exc:
            raise ValueError(f"{file}: {exc}") from None
    issues, alerts = dict(data.get("issues", {})), dict(data.get("alerts", {}))
    from fiden.issues.alerts import destinations
    from fiden.issues.analysis import IssuesPolicy

    try:
        IssuesPolicy.from_table(issues)
        destinations(alerts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{file}: {exc}") from None
    sealed = data.get("sealed", {})
    if not isinstance(sealed.get("id", ""), str):
        raise ValueError(f"{file}: sealed.id must be a string, the store id `fiden seal migrate` wrote")
    scan = sealed.get("scan", [])
    if not isinstance(scan, list) or not all(isinstance(x, str) for x in scan):
        raise ValueError(f"{file}: sealed.scan must be a list of paths (strings)")
    sandbox = _sandbox_limits(data.get("sandbox", {}), file)
    name = data.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"{file}: name must be a non-empty string")
    brief = draft.get("brief", "")
    if draft.get("brief_file"):
        brief = (root / draft["brief_file"]).read_text()
    project = data.get("project")
    if project:  # a file path in `file.py:attr` is relative to the settings file too
        target, sep, attr = project.partition(":")
        if target.endswith(".py"):
            project = str((root / target).resolve()) + sep + attr
    return Settings(
        root=root,
        project=project,
        name=name.strip() if name else None,
        traces=rel("traces", None),
        tests=rel("tests", "fiden/tests.jsonl"),
        labels=rel("labels", "fiden/labels.jsonl"),
        checks=rel("checks", "fiden_checks.json"),
        workdir=rel("workdir", ".fiden"),
        workdir_set="workdir" in data,
        draft_llm=draft.get("llm"),
        draft_brief=brief,
        draft_blind=bool(draft.get("blind", False)),
        review_port=int(review.get("port", 8765)),
        review_by=str(review.get("by", "human")),
        review_host=str(review.get("host", "127.0.0.1")),
        review_hosts=[str(h) for h in review.get("hosts", [])],
        review_url=review.get("url"),
        review_allow=list(allow),
        review_supabase={k: str(v) for k, v in supa.items()},
        redact=tuple(redact),
        pii=tuple(pii),
        pii_patterns=dict(patterns),
        user_ids=user_ids,
        budget_llm_calls=budget.get("llm_calls"),
        budget_llm_usd=budget.get("llm_usd"),
        budget_price={k: float(v) for k, v in price.items()},
        budget_agent_runs=budget.get("agent_runs"),
        behavior=rel("behavior", None),
        loop=dict(loop),
        judge=judge,
        worker=dict(worker),
        monitor=monitor,
        issues=issues,
        alerts=alerts,
        concurrency=dict(conc),
        errors=errors,
        gate=dict(gate),
        optimize=optimize,
        sealed=dict(sealed),
        sandbox=sandbox,
        path=file,
    )
