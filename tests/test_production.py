"""Production context on traces (`fiden.tracing.production`): who, which conversation, which build,
which flags, which tools and what it used; hashed user ids; capture from the SDK and OTel; what
drift, clusters and monitoring make of it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import fiden as fd
from fiden import settings as settings_mod
from fiden.cli import main
from fiden.cluster import Cluster
from fiden.drift import DriftPolicy, Observation, Tracker, new_epoch
from fiden.monitor import run_stats
from fiden.tracing import production as prod
from fiden.tracing.codec import plain
from fiden.tracing.otel import to_otlp
from fiden.tracing.production import Production, UserIds, apply_user_ids, production
from fiden.tracing.sources.otlp import from_otlp
from fiden.tracing.span import Span, Trace
from fiden.tracing.store import TraceStore

OTLP = Path(__file__).parent / "fixtures" / "openinference" / "otlp_export.jsonl"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(prod.SALT_ENV, raising=False)
    yield
    fd.configure(None)
    prod.configure(release=None)


def test_user_ids_are_hashed_the_same_way_every_time():
    a, b = prod.hash_user("alice@example.com"), prod.hash_user("alice@example.com")
    assert a == b and a.startswith("u_") and len(a) == 18 and "alice" not in a
    assert prod.hash_user("alice@example.com", salt="s1") != a  # the salt is the key
    assert prod.hash_user("bob@example.com") != a


@pytest.mark.parametrize(
    ("mode", "want"), [("hash", ("u_", "hashed")), ("keep", ("alice", "raw")), ("drop", None)]
)
def test_the_user_id_policy(mode, want):
    t = Trace("t", "run", meta={"user": "alice"})  # an importer's raw id
    apply_user_ids([t], UserIds(mode))
    assert "user" not in t.meta
    p = production(t)
    if want is None:
        assert p.user is None and "production" not in t.meta
    else:
        assert p.user.startswith(want[0]) and p.user_id == want[1]
    assert apply_user_ids([t], UserIds(mode)) == 0  # stored ids are left as they are
    with pytest.raises(ValueError, match="user_ids"):
        UserIds("maybe")


def test_privacy_user_ids_in_fiden_toml(tmp_path):
    (tmp_path / "fiden.toml").write_text('[privacy]\nuser_ids = "drop"\n')
    assert settings_mod.load(path=tmp_path / "fiden.toml").user_ids == "drop"
    (tmp_path / "fiden.toml").write_text('[privacy]\nuser_ids = "plain"\n')
    with pytest.raises(ValueError, match="privacy.user_ids"):
        settings_mod.load(path=tmp_path / "fiden.toml")
    (tmp_path / "fiden.toml").write_text('[privacy]\nuser_id = "hash"\n')
    with pytest.raises(ValueError, match="user_ids"):  # a misspelled key says what it meant
        settings_mod.load(path=tmp_path / "fiden.toml")


def test_old_traces_and_importer_keys_read_as_context():
    t = Trace("t", "run", meta={"session": "s1", "environment": "prod", "release": "1.2.3", "service": "bot",
                                "user": "u-1"})  # fmt: skip
    p = production(t)
    assert (p.session, p.environment, p.version, p.service, p.user, p.user_id) == ("s1", "prod", "1.2.3", "bot",
                                                                                  "u-1", "raw")  # fmt: skip
    assert p.release == "1.2.3"
    assert production(Trace("t", "run")).to_dict() == {}
    assert Production(commit="0123456789abcdef", deploy=None).release == "0123456789ab"
    assert Production(commit="0123456789abcdef", deploy="dpl_9").release == "dpl_9"


def test_flags_are_text():
    assert prod.normalize_flags({"new_ui": True, "model": "b", "pct": 20}) == {"new_ui": "true", "model": "b",
                                                                              "pct": "20"}  # fmt: skip
    assert prod.normalize_flags(["beta", "dark"]) == {"beta": "true", "dark": "true"}  # Raindrop's array form
    assert prod.normalize_flags(None) == {}


def test_the_build_is_found_in_the_environment_or_the_checkout(tmp_path):
    env = {
        "GITHUB_SHA": "a" * 40,
        "GITHUB_REF_NAME": "main",
        "VERCEL_DEPLOYMENT_ID": "dpl_1",
        "VERCEL_ENV": "production",
    }
    p = prod.discover(env, tmp_path)
    assert (p.commit, p.branch, p.deploy, p.environment) == ("a" * 40, "main", "dpl_1", "production")
    git = tmp_path / "repo" / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/feature\n")
    (git / "refs" / "heads" / "feature").write_text("b" * 40 + "\n")
    (tmp_path / "repo" / "src").mkdir()
    p = prod.discover({}, tmp_path / "repo" / "src")
    assert (p.commit, p.branch) == ("b" * 40, "feature")
    (git / "refs" / "heads" / "feature").unlink()
    (git / "packed-refs").write_text("# pack-refs\n" + "c" * 40 + " refs/heads/feature\n")
    assert prod.discover({}, tmp_path / "repo").commit == "c" * 40
    wt = tmp_path / "wt"  # a worktree: .git is a file pointing at the real one
    wt.mkdir()
    (git / "worktrees" / "wt").mkdir(parents=True)
    (git / "worktrees" / "wt" / "HEAD").write_text("d" * 40 + "\n")
    (wt / ".git").write_text(f"gitdir: {git / 'worktrees' / 'wt'}\n")
    assert prod.discover({}, wt).commit == "d" * 40
    assert prod.discover({}, tmp_path).commit is None


@pytest.mark.parametrize(
    "tools",
    [
        [
            {
                "type": "function",
                "function": {"name": "search", "description": "Find", "parameters": {"type": "object"}},
            }
        ],
        [{"name": "search", "description": "Find", "input_schema": {"type": "object"}}],
        [{"name": "search", "description": "Find", "inputSchema": {"type": "object"}}],
        [
            json.dumps(
                {
                    "type": "function",
                    "name": "search",
                    "description": "Find",
                    "inputSchema": {"type": "object"},
                }
            )
        ],
        json.dumps(
            [{"type": "function", "name": "search", "description": "Find", "parameters": {"type": "object"}}]
        ),
    ],
    ids=["openai", "anthropic", "mcp", "raindrop", "genai"],
)
def test_tool_lists_in_every_common_shape(tools):
    (t,) = prod.tool_definitions(tools)
    assert (t["name"], t["description"], t["input_schema"]) == ("search", "Find", {"type": "object"})


def test_no_tool_list_is_unknown_and_an_empty_one_is_none():
    assert prod.tool_definitions(None) is None and prod.tool_definitions([]) == []


def test_token_counts_are_inclusive_of_cache_and_reasoning():
    assert prod.span_tokens({"input_tokens": 20, "cache_read_input_tokens": 100, "output_tokens": 5,
                             "reasoning_tokens": 30}) == {"input_tokens": 120, "output_tokens": 35,
                                                          "cache_read_tokens": 100, "reasoning_tokens": 30}  # fmt: skip
    t = Trace("t", "run", spans=[Span("a", None, "m", "llm"), Span("b", None, "m", "llm")])
    t.spans[0].set({"usage": {"input_tokens": 100, "output_tokens": 10}, "cost_usd": 0.01})
    t.spans[1].set({"usage": {"input_tokens": 50, "output_tokens": 5}})
    u = prod.usage(t)
    assert (u.calls, u.input_tokens, u.output_tokens, u.cost_usd, u.complete) == (2, 150, 15, 0.01, False)


# -- the SDK ---------------------------------------------------------------------------------------


def test_a_trace_block_records_who_and_which_flags(tmp_path):
    store = TraceStore(tmp_path / "t.jsonl")
    with fd.trace("turn", user="alice@example.com", session="c1", flags={"new_ui": True}, store=store) as t:
        fd.set_context(flags=["beta"])
    p = production(t)
    assert p.user == prod.hash_user("alice@example.com") and p.user_id == "hashed"
    assert (p.session, p.flags) == ("c1", {"new_ui": "true", "beta": "true"})
    assert t.meta["session"] == "c1" and t.meta["group"] == "session:c1"
    assert "alice@example.com" not in (tmp_path / "t.jsonl").read_text()


def test_fidens_own_runs_get_no_context():
    with fd.trace("case") as t:
        pass
    assert "production" not in t.meta


def test_production_runs_carry_the_build(tmp_path, monkeypatch):
    monkeypatch.setenv("FIDEN_COMMIT_SHA", "e" * 40)
    monkeypatch.setenv("FIDEN_DEPLOY_ID", "dpl_7")
    fd.configure(str(tmp_path / "prod.jsonl"), environment="production")

    @fd.agent
    def answer(q):
        fd.set_context(user="bob", session="c9")
        return "ok"

    answer("hi")
    (t,) = TraceStore(tmp_path / "prod.jsonl").load()
    p = production(t)
    assert (p.environment, p.commit, p.deploy, p.release, p.session) == (
        "production",
        "e" * 40,
        "dpl_7",
        "dpl_7",
        "c9",
    )
    assert p.user == prod.hash_user("bob")


def test_set_context_rejects_unknown_fields():
    with fd.trace("x"), pytest.raises(TypeError, match="unknown"):
        fd.set_context(usr="typo")


def test_set_tools_records_the_model_calls_tools():
    @fd.llm
    def gpt(q):
        fd.set_tools([{"name": "search"}], source="catalog")
        return "ok"

    with fd.trace("x") as t:
        gpt("hi")
    (s,) = t.spans
    assert plain(s.attrs["tools"]) == [{"name": "search"}] and s.attrs["tools_source"] == "catalog"


# -- OpenTelemetry ---------------------------------------------------------------------------------


def test_context_round_trips_through_otlp():
    t = Trace("t1", "run", start=1.0, end=2.0, spans=[Span("r", None, "run", "agent", start=1.0, end=2.0),
                                                     Span("l", "r", "gpt", "llm", start=1.1, end=1.9)])  # fmt: skip
    t.spans[1].set({"model": "gpt", "usage": {"input_tokens": 100, "output_tokens": 5, "cache_read_input_tokens": 80},
                    "tools": [{"name": "search"}], "cost_usd": 0.002, "cost_source": "estimated"})  # fmt: skip
    prod.set_production(t, user=prod.hash_user("alice"), user_id="hashed", session="c1", environment="prod",
                        commit="f" * 40, branch="main", deploy="dpl_2", flags={"x": "on"})  # fmt: skip
    (back,) = from_otlp([to_otlp(t)])
    p = production(back)
    assert p.user == prod.hash_user("alice") and p.user_id == "hashed"  # not hashed a second time
    assert "user" not in back.meta
    assert (p.session, p.environment, p.commit, p.branch, p.deploy, p.flags) == ("c1", "prod", "f" * 40, "main",
                                                                                 "dpl_2", {"x": "on"})  # fmt: skip
    llm = next(s for s in back.spans if s.kind == "llm")
    assert plain(llm.usage)["cache_read_input_tokens"] == 80
    assert plain(llm.attrs["tools"]) == [{"name": "search"}]
    assert (llm.attrs["cost_usd"], llm.attrs["cost_source"]) == (0.002, "estimated")


def test_tags_properties_and_case_id_round_trip_through_otlp():
    # the TypeScript SDK writes a run's tags, properties and case id as `tag.tags`, `fiden.properties`
    # and `fiden.case_id`; fiden read only the tags, and its own export wrote none of them
    t = Trace("t2", "run", start=1.0, end=2.0, spans=[Span("r", None, "run", "agent", start=1.0, end=2.0),
                                                     Span("x", "r", "lookup", "tool", start=1.1, end=1.9)])  # fmt: skip
    t.case_id = "refund-7"
    t.meta.update(tags=["beta", "eu"], properties={"plan": "pro", "seats": 3})
    (back,) = from_otlp([to_otlp(t)])
    assert back.case_id == "refund-7"
    assert back.meta["tags"] == ["beta", "eu"]
    assert back.meta["properties"] == {"plan": "pro", "seats": 3}


def test_feedback_is_a_score_on_the_run_and_survives_otlp():
    # the TypeScript SDK had fd.feedback and Python had none: a verdict meant setting t.outcome by hand
    fd.feedback("thumbs", 0)  # outside a run: nothing to score, and no error
    lookup = fd.tool(lambda order: None)
    with fd.trace("support", {"question": "where is 7?"}) as t:
        lookup("7")
        fd.feedback("thumbs", False, label="down", explanation="said an unknown order ships")
        fd.feedback("csat", 0.8)
    assert t.outcome["feedback"] == {"thumbs": 0.0, "csat": 0.8}
    assert t.outcome["feedback_labels"] == {"thumbs": "down"}
    assert t.outcome["feedback_reasons"] == {"thumbs": "said an unknown order ships"}
    (back,) = from_otlp([to_otlp(t)], feedback="thumbs")
    assert back.outcome["feedback"] == {"thumbs": 0.0, "csat": 0.8} and back.passed is False


def test_genai_semconv_attributes_are_read():
    span = {"traceId": "ab" * 16, "spanId": "cd" * 8, "name": "chat gpt-5", "startTimeUnixNano": "1000000000",
            "endTimeUnixNano": "2000000000", "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-5"}},
                {"key": "gen_ai.conversation.id", "value": {"stringValue": "conv-3"}},
                {"key": "user.id", "value": {"stringValue": "carol"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "300"}},
                {"key": "gen_ai.usage.cache_write.input_tokens", "value": {"intValue": "40"}},
                {"key": "gen_ai.tool.definitions", "value": {"stringValue": json.dumps(
                    [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}])}},
                {"key": "feature_flag.key", "value": {"stringValue": "ranker"}},
                {"key": "feature_flag.result.variant", "value": {"stringValue": "v2"}}]}  # fmt: skip
    resource = {"attributes": [{"key": "deployment.environment.name", "value": {"stringValue": "staging"}},
                               {"key": "vcs.ref.head.revision", "value": {"stringValue": "1" * 40}}]}  # fmt: skip
    (t,) = from_otlp([{"resourceSpans": [{"resource": resource, "scopeSpans": [{"spans": [span]}]}]}])
    p = production(t)
    assert (p.session, p.environment, p.commit, p.flags) == ("conv-3", "staging", "1" * 40, {"ranker": "v2"})
    assert t.meta["user"] == "carol" and p.user_id == "raw"  # raw until import or collect applies the policy
    (s,) = t.spans
    assert plain(s.usage)["cache_write_input_tokens"] == 40 and plain(s.attrs["tools"])[0]["name"] == "lookup"


def test_fiden_import_hashes_user_ids(tmp_path, capsys):
    assert main(["import", str(OTLP), "--out", str(tmp_path / "t.jsonl")]) == 0
    text = (tmp_path / "t.jsonl").read_text()
    assert '"u-7"' not in text
    t = next(t for t in TraceStore(tmp_path / "t.jsonl").load() if t.trace_id == "T1")
    assert production(t).user == prod.hash_user("u-7")


# -- what consumers make of it ---------------------------------------------------------------------


def test_drift_counts_the_users_a_regression_reached():
    pol = DriftPolicy(min_samples=5)
    ref = [Observation(float(i), "trace", True) for i in range(1, 41)]
    epoch = new_epoch(ref, 41.0, pol, [], False)
    tr = Tracker(epoch, pol)
    for i in range(30):
        tr.add(
            Observation(
                42.0 + i, "trace", i % 3 != 0, user=f"u{i % 4}", release="dpl_2" if i > 10 else "dpl_1"
            )
        )
    c = next(c for c in tr.comparisons() if c.key == "pass_rate")
    assert c.users == 4 and c.releases == {"dpl_2": 6, "dpl_1": 4}
    assert "4 users affected" in c.line() and c.to_dict()["users"] == 4
    bare = Tracker(epoch, pol)
    bare.add(Observation(50.0, "trace", False))
    c = next(c for c in bare.comparisons() if c.key == "pass_rate")
    assert c.users is None and "users" not in c.to_dict()  # no run said who: unknown, not zero


def test_a_cluster_says_who_it_reached():
    traces = []
    for i, (user, commit) in enumerate([("u1", "a" * 40), ("u1", "a" * 40), ("u2", "b" * 40)]):
        t = Trace(f"t{i}", "run", start=100.0 + i, end=101.0 + i)
        prod.set_production(t, user=prod.hash_user(user), user_id="hashed", session=f"s{i}", commit=commit)
        traces.append(t)
    c = Cluster("k", "wrong refund", traces)
    assert c.to_dict()["production"] == {"users": 2, "sessions": 3, "releases": {"aaaaaaaaaaaa": 2, "bbbbbbbbbbbb": 1},
                                         "first_seen": 101.0, "last_seen": 103.0}  # fmt: skip
    assert "production" not in Cluster("k", "x", [Trace("t", "run")]).to_dict()


def test_run_stats_say_who_the_traffic_was_for():
    a, b = Trace("a", "run"), Trace("b", "run", error="boom")
    prod.set_production(a, user="u_1", user_id="hashed", environment="production", deploy="dpl_1")
    prod.set_production(b, user="u_2", user_id="hashed", environment="production", deploy="dpl_1")
    p = run_stats([a, b])["production"]
    assert (p["users"], p["failed_users"], p["releases"], p["environments"]) == (2, 1, {"dpl_1": 2},
                                                                                 {"production": 2})  # fmt: skip
    assert "production" not in run_stats([Trace("c", "run")])
