"""A review server shared by a team: sign-in, attribution, conflicting reviews, revocation; and
JSONL files written by several processes at once."""

import http.client
import json
import multiprocessing
import re
import threading

import pytest

from fiden import jsonl, settings
from fiden.groundtruth import Expectation, ExpectationStore
from fiden.review import App, Reviewers, make_server


@pytest.fixture
def team(tmp_path):
    tests = ExpectationStore(tmp_path / "tests.jsonl")
    tests.add(Expectation("t1", {"q": "refund order 7"}, {"facts": ["refunded"]}, confidence=0.9))
    s = settings.Settings(root=tmp_path, tests=tmp_path / "tests.jsonl", labels=tmp_path / "labels.jsonl",
                          traces=tmp_path / "traces.jsonl", workdir=tmp_path / ".fiden")  # fmt: skip
    reviewers = Reviewers(s.workdir / "reviewers.json")
    keys = {"ana": reviewers.add("ana"), "bo": reviewers.add("bo")}
    server = make_server(App(s, [], "shop-agent"), 0, reviewers=reviewers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, tests, reviewers, keys
    server.shutdown()
    server.server_close()


def _req(server, method, path, body=None, headers=None, form=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    h = {"Host": f"127.0.0.1:{server.server_address[1]}", **(headers or {})}
    data = None
    if form is not None:
        data, h["Content-Type"] = form, "application/x-www-form-urlencoded"
    elif body is not None:
        data, h["Content-Type"] = json.dumps(body), "application/json"
    conn.request(method, path, data, h)
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read().decode()


def _sign_in(server, key):
    status, headers, _ = _req(server, "POST", "/login", form=f"key={key}")
    assert status == 303 and headers["Location"] == "/"
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Secure" not in cookie
    # other apps on localhost share the cookie header; one with raw JSON must not hide ours
    session = {"Cookie": 'g_state={"i_l":0,"i_ll":1}; ' + cookie.split(";")[0] + "; theme=dark"}
    _, _, page = _req(server, "GET", "/", headers=session)
    token = re.search(r'const TOKEN = "([^"]+)"', page).group(1)
    return {**session, "X-Fiden-Token": token}


def test_nothing_without_signing_in(team):
    server, *_ = team
    assert _req(server, "GET", "/")[1]["Location"] == "/login"
    assert _req(server, "GET", "/api/tests")[0] == 401
    status, _, page = _req(server, "GET", "/login")
    assert status == 200 and "shop-agent" in page and "__" not in page
    status, _, page = _req(server, "POST", "/login", form="key=fdn_guess")
    assert status == 401 and "not valid" in page
    assert _req(server, "POST", "/api/tests/t1", {"action": "confirm"})[0] == 401


def test_decisions_are_the_signed_in_reviewers_and_conflicts_are_refused(team):
    server, tests, _, keys = team
    ana, bo = _sign_in(server, keys["ana"]), _sign_in(server, keys["bo"])
    assert json.loads(_req(server, "GET", "/api/dashboard", headers=ana)[2])["by"] == "ana"
    seen = json.loads(_req(server, "GET", "/api/tests/t1", headers=bo)[2])["expectation"]["at"]
    bad_token = {**ana, "X-Fiden-Token": bo["X-Fiden-Token"]}
    assert _req(server, "POST", "/api/tests/t1", {"action": "confirm"}, headers=bad_token)[0] == 403
    status, _, out = _req(server, "POST", "/api/tests/t1", {"action": "confirm", "by": "mallory", "seen_at": seen},
                          headers=ana)  # fmt: skip
    assert status == 200 and json.loads(out)["reviewed_by"] == "ana"
    status, _, out = _req(server, "POST", "/api/tests/t1", {"action": "reject", "seen_at": seen}, headers=bo)
    assert status == 409 and "ana confirmed this" in json.loads(out)["error"]
    assert tests.get("t1").status == "confirmed" and tests.get("t1").reviewed_by == "ana"


def test_revoked_and_signed_out_sessions_stop_working(team):
    server, _, reviewers, keys = team
    ana, bo = _sign_in(server, keys["ana"]), _sign_in(server, keys["bo"])
    reviewers.remove("bo")
    assert _req(server, "GET", "/api/tests", headers=bo)[0] == 401
    status, headers, _ = _req(server, "POST", "/logout", {}, headers=ana)
    assert status == 200 and "Max-Age=0" in headers["Set-Cookie"]
    assert _req(server, "GET", "/api/tests", headers=ana)[0] == 401


def test_a_reachable_server_requires_reviewers(tmp_path):
    with pytest.raises(ValueError, match="needs reviewers"):
        make_server(App(settings.Settings(root=tmp_path)), 0, host="0.0.0.0")


def test_reviewer_keys_are_stored_only_as_hashes(tmp_path):
    r = Reviewers(tmp_path / "reviewers.json")
    key = r.add("Ana Li")
    assert key not in r.path.read_text() and r.check(key) == "Ana Li" and r.check(key + "x") is None
    assert oct(r.path.stat().st_mode & 0o777) == "0o600"
    with pytest.raises(ValueError):
        r.add("bad\nname")


def _writer(path, n, i):
    for j in range(n):
        jsonl.append(path, {"w": i, "j": j, "pad": "x" * 20_000})  # far over any write buffer


def test_concurrent_processes_never_interleave_records(tmp_path):
    path = tmp_path / "shared.jsonl"
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(path, 50, i)) for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    recs = [json.loads(line) for line in jsonl.lines(path)]
    assert len(recs) == 200 and len({(r["w"], r["j"]) for r in recs}) == 200
    with path.open("a") as f:
        f.write('{"torn": ')  # a writer killed mid-record
    assert len(jsonl.lines(path)) == 200
