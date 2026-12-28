"""What every sink does the same way, against each tool's spec-checking fake:

- the certified prompt never moves back (`fiden.sinks.base.certify_refusal`, applied once by
  `CertifiesPrompts`): pushing an older accepted run after a newer one leaves the newer run's
  prompt certified and adds no version, and pushing a run again adds nothing;
- a push that failed part-way is repaired by pushing again."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import pytest
import test_writeback as lf
import test_writeback_langsmith as ls
import test_writeback_phoenix as px
from braintrust_fake import FakeBraintrust
from test_writeback_braintrust import sink as bt_sink
from writeback_support import GOOD, run_gate

from fiden.redact import DEFAULT_KINDS
from fiden.sinks import push_gate
from fiden.sinks.base import Certified, PromptVersion, Scrub, certify_refusal
from fiden.sinks.records import experiment_id


@dataclass
class Tool:
    """One sink against its fake: the prompt to certify, the certified prompt's text now, and how many
    versions the prompt has."""

    fake: Any
    sink: Any
    prompt: str
    certified: Any  # () -> str | None
    versions: Any  # () -> int


def _langfuse() -> Tool:
    f = lf.FakeLangfuse()

    def certified():
        hit = [v for v in f.prompts["support/system"] if "fiden-certified" in v["labels"]]
        return hit[0]["prompt"] if hit else None

    return Tool(f, lf.LangfuseSink(lf._api(f.url)), "support/system", certified,
                lambda: len(f.prompts["support/system"]))  # fmt: skip


def _langsmith() -> Tool:
    f = ls.FakeLangSmith()
    repo = f.repos["support-system"]

    def certified():
        c = repo["tags"].get("fiden-certified")
        return c["manifest"]["kwargs"]["template"] if c else None

    return Tool(f, ls.sink(f), "support-system", certified, lambda: len(repo["commits"]))


def _phoenix() -> Tool:
    f = px.FakePhoenix()

    def certified():
        hit = [v for v in f.prompts["support-system"] if "fiden-certified" in v["tag_names"]]
        return hit[0]["template"]["template"] if hit else None

    return Tool(f, px.sink(f), "support-system", certified, lambda: len(f.prompts["support-system"]))


def _braintrust() -> Tool:
    f = FakeBraintrust(fetch_page=0)
    versions = f.prompts["support-system"]

    def certified():  # no labels: the current version is the certified one, if fiden made it
        v = versions[-1]
        return (
            v["prompt_data"]["prompt"]["content"]
            if "[fiden-certified]" in str(v.get("description"))
            else None
        )

    return Tool(f, bt_sink(f), "support-system", certified, lambda: len(versions))


TOOLS = {"langfuse": _langfuse, "langsmith": _langsmith, "phoenix": _phoenix, "braintrust": _braintrust}


@pytest.fixture(params=sorted(TOOLS))
def tool(request):
    t = TOOLS[request.param]()
    yield t
    t.fake.close()


def _accepted(rec: dict, run_id: str, at: float, prompt: str) -> dict:
    return {**rec, "run_id": run_id, "at": at, "candidate": {**rec["candidate"], "system_prompt": prompt}}


def test_the_certified_prompt_never_moves_back_to_an_older_run(proj, capsys, tool):
    rec = run_gate(proj, capsys)
    assert rec["verdict"] == "ACCEPTED"
    older = _accepted(rec, "run-older", rec["at"], GOOD + " (older)")
    newer = _accepted(rec, "run-newer", rec["at"] + 3600, GOOD + " (newer)")
    prompts = {tool.prompt: "system_prompt"}

    first = push_gate(tool.sink, older, prompts=prompts)
    assert not first.errors and tool.certified() == GOOD + " (older)"
    second = push_gate(tool.sink, newer, prompts=prompts)
    assert not second.errors and tool.certified() == GOOD + " (newer)"
    n = tool.versions()

    again = push_gate(tool.sink, older, prompts=prompts)  # the older run pushed again, after the newer
    assert not again.errors
    assert tool.certified() == GOOD + " (newer)" and tool.versions() == n
    assert any("never moves back to an older run's" in x for x in again.notes)

    same = push_gate(tool.sink, newer, prompts=prompts)  # the newer one again: nothing to do
    assert not same.errors and tool.versions() == n
    assert any("already certified by run run-newer" in x for x in same.notes)
    if hasattr(tool.fake, "invalid"):
        assert tool.fake.invalid == []  # every body was valid for the tool's spec


def _v(run: str, at: float | None) -> PromptVersion:
    return PromptVersion("p", "text", run, "m", {"run": run, "at": at})


def test_the_rule_in_one_place():
    assert certify_refusal(None, _v("a", 10)) is None
    assert "already certified" in certify_refusal(Certified("v1", "a", 5), _v("a", 10))
    assert "never moves back" in certify_refusal(Certified("v1", "b", 20), _v("a", 10))
    assert "never moves back" in certify_refusal(Certified("v1", "b", 10), _v("a", 10))  # a tie stays put
    assert certify_refusal(Certified("v1", "b", 5), _v("a", 10)) is None
    # no evidence on the version holding it: judged by when the tool made it
    assert "not by fiden" in certify_refusal(Certified.of("v1", None, "1970-01-01T00:00:20Z"), _v("a", 10))
    assert certify_refusal(Certified.of("v1", None, 5), _v("a", 10)) is None
    # unknown either way: go ahead
    assert certify_refusal(Certified("v1"), _v("a", 10)) is None
    assert certify_refusal(Certified("v1", "b", 20), _v("a", None)) is None


def test_a_phoenix_experiment_cut_off_part_way_is_completed_by_pushing_again(proj, capsys):
    rec = run_gate(proj, capsys)
    fake = px.FakePhoenix()
    try:
        runs = "/v1/experiments/{experiment_id}/runs"
        real = fake.route
        n = {"runs": 0}

        def cut_off(req):  # the 8th run fails: the baseline is left with 7 of its 20
            if req["method"] == "POST" and req["path"].endswith("/runs"):
                n["runs"] += 1
                if n["runs"] == 8:
                    return 400, {"detail": "payload rejected"}
            return real(req)

        fake.route = cut_off
        first = push_gate(px.sink(fake), rec)
        assert first.errors and runs not in first.errors[0]
        base = next(e for e in fake.experiments.values() if e["name"] == experiment_id(rec, "baseline"))
        of = lambda e: [r for r in fake.runs.values() if r["experiment_id"] == e["id"]]  # noqa: E731
        assert len(of(base)) == 7
        evaluations = len(fake.evaluations)

        second = push_gate(px.sink(fake), rec)
        assert not second.errors
        assert all(len(of(e)) == 20 for e in fake.experiments.values()) and len(fake.experiments) == 2
        assert len(fake.evaluations) == 2 * 40 > evaluations  # every run scored, none twice
        assert any("the 13 missing were written" in x for x in second.notes)

        third = push_gate(px.sink(fake), rec)  # complete now: nothing added
        assert not third.errors and len(fake.runs) == 40 and len(fake.evaluations) == 80
        assert sum("with every run" in x for x in third.notes) == 2
        assert fake.invalid == []
    finally:
        fake.close()


def _leaky(rec: dict) -> dict:
    """The gate record with a scorer detail and an error that quote the run, and a case id that is an
    email address."""
    rows = rec["runs"]["candidate"]
    rows[0] = {**rows[0], "case": "jane.doe@customer-corp.example", "error_class": "tool/raised",
               "detail": "expected 'ok' got: SECRET-OUTPUT-QUOTE", "error": "RuntimeError: SECRET-ERROR-QUOTE"}  # fmt: skip
    return rec


@pytest.mark.parametrize("include_content", [False, True])
def test_run_text_leaves_only_with_include_content(proj, capsys, tool, include_content):
    rec = _leaky(run_gate(proj, capsys))
    tool.sink.scrub = Scrub(DEFAULT_KINDS)  # the default [privacy] filter, as `fiden push` builds it
    res = push_gate(tool.sink, rec, include_content=include_content)
    assert not res.errors
    sent = json.dumps([r.get("body") for r in tool.fake.requests])
    assert ("SECRET-OUTPUT-QUOTE" in sent) is include_content
    assert ("SECRET-ERROR-QUOTE" in sent) is include_content
    assert "jane.doe@customer-corp.example" not in sent  # never: the [privacy] filter catches it
    assert "case-" + hashlib.sha256(b"jane.doe@customer-corp.example").hexdigest()[:12] in sent
    assert "bob@example.com" not in sent and "ana@example.com" not in sent
    if hasattr(tool.fake, "invalid"):
        assert tool.fake.invalid == []
