"""Google sign-in for a shared review server through a Supabase project, against a fake Supabase that
checks the PKCE challenge the way the real one does; and sessions that outlive a restart."""

import base64
import hashlib
import http.client
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from fiden import settings
from fiden.groundtruth import Expectation, ExpectationStore
from fiden.review import App, Reviewers, Sessions, make_server
from fiden.review.supabase import SupabaseAuth

ANON = "anon-test-key"


class FakeSupabase:
    """/auth/v1/token?grant_type=pkce: the code is the person's email, issued for one challenge."""

    def __init__(self):
        self.challenges: dict[str, str] = {}  # code -> code_challenge it was issued for
        self.users = {
            "ana@acme.com": {"email": "ana@acme.com", "email_confirmed_at": "2026-01-01T00:00:00Z",
                             "user_metadata": {"full_name": "Ana Lima"}},
            "eve@evil.com": {"email": "eve@evil.com", "email_confirmed_at": "2026-01-01T00:00:00Z"},
            "new@acme.com": {"email": "new@acme.com", "email_confirmed_at": None},
        }  # fmt: skip
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                ok_key = self.headers.get("apikey") == ANON
                code, verifier = body.get("auth_code", ""), body.get("code_verifier", "")
                digest = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
                if not ok_key or fake.challenges.get(code) != digest.decode():
                    out, status = {"error_description": "invalid flow state, no valid flow state found"}, 400
                else:
                    out, status = {"access_token": "at", "user": fake.users[code]}, 200
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def authorize(self, location: str, email: str) -> str:
        """What Supabase and Google do in between: the callback URL the browser comes back to."""
        q = {k: v[0] for k, v in parse_qs(urlparse(location).query).items()}
        assert q["provider"] == "google" and q["code_challenge_method"] == "s256"
        self.challenges[email] = q["code_challenge"]
        return f"{urlparse(q['redirect_to']).path}?code={email}"


@pytest.fixture
def fake():
    f = FakeSupabase()
    yield f
    f.server.shutdown()


def _settings(tmp_path):
    ExpectationStore(tmp_path / "tests.jsonl").add(
        Expectation("t1", {"q": "refund order 7"}, {"facts": ["x"]})
    )
    return settings.Settings(root=tmp_path, tests=tmp_path / "tests.jsonl", labels=tmp_path / "labels.jsonl",
                             traces=tmp_path / "traces.jsonl", workdir=tmp_path / ".fiden")  # fmt: skip


def _serve(s, **kw):
    server = make_server(App(s, [], "shop-agent"), 0, **kw)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _req(server, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    h = {"Host": f"127.0.0.1:{server.server_address[1]}", **(headers or {})}
    data = None if body is None else json.dumps(body)
    conn.request(method, path, data, h)
    r = conn.getresponse()
    return r.status, r.getheaders(), r.read().decode()


def _cookies(headers) -> dict[str, str]:
    return {v.split("=", 1)[0]: v for k, v in headers if k == "Set-Cookie"}


def _google(server, fake, email):
    status, headers, _ = _req(server, "GET", "/auth/google")
    assert status == 303
    pkce = _cookies(headers)["fiden_pkce"]
    assert "SameSite=Lax" in pkce and "Path=/auth" in pkce and "HttpOnly" in pkce
    back = fake.authorize(dict(headers)["Location"], email)
    return _req(server, "GET", back, {"Cookie": pkce.split(";")[0]})


def test_google_sign_in_records_decisions_under_the_email(tmp_path, fake):
    s = _settings(tmp_path)
    auth = SupabaseAuth(fake.url, ANON, ("@acme.com",))
    server = _serve(s, auth=auth, sessions=Sessions(s.workdir / "sessions.json"))
    try:
        assert dict(_req(server, "GET", "/")[1])["Location"] == "/login"
        page = _req(server, "GET", "/login")[2]
        assert 'href="/auth/google"' in page and 'name="key"' not in page  # no access keys on this server

        status, headers, body = _google(server, fake, "ana@acme.com")
        assert (
            status == 200 and 'http-equiv="refresh" content="0;url=/"' in body
        )  # not a 303: see the handler
        cookies = _cookies(headers)
        assert "Max-Age=0" in cookies["fiden_pkce"] and "SameSite=Strict" in cookies["fiden_session"]
        session = {"Cookie": cookies["fiden_session"].split(";")[0]}
        token = re.search(r'const TOKEN = "([^"]+)"', _req(server, "GET", "/", session)[2]).group(1)
        dash = json.loads(_req(server, "GET", "/api/dashboard", session)[2])
        assert dash["by"] == "Ana Lima" and dash["team"] is True

        h = {**session, "X-Fiden-Token": token, "Content-Type": "application/json"}
        status, _, _ = _req(server, "POST", "/api/tests/t1", h, {"action": "confirm", "by": "someone else"})
        assert status == 200
        assert ExpectationStore(s.tests).get("t1").reviewed_by == "ana@acme.com"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("email", "message"),
    [("eve@evil.com", "eve@evil.com is not on this review server&#x27;s list"),  # escaped: html_text
     ("new@acme.com", "is not confirmed yet")],
)  # fmt: skip
def test_google_sign_in_refuses_people_not_on_the_list(tmp_path, fake, email, message):
    s = _settings(tmp_path)
    server = _serve(s, auth=SupabaseAuth(fake.url, ANON, ("@acme.com",)))
    try:
        status, headers, page = _google(server, fake, email)
        assert status == 401 and re.search(message, page)
        assert "fiden_session" not in _cookies(headers)
    finally:
        server.shutdown()
        server.server_close()


def test_a_callback_without_this_browsers_verifier_is_refused(tmp_path, fake):
    """Someone else's sign-in link (a login-CSRF attempt) cannot sign this browser in."""
    s = _settings(tmp_path)
    server = _serve(s, auth=SupabaseAuth(fake.url, ANON, ("@acme.com",)))
    try:
        _, headers, _ = _req(server, "GET", "/auth/google")
        back = fake.authorize(dict(headers)["Location"], "ana@acme.com")
        status, headers, page = _req(server, "GET", back)  # no fiden_pkce cookie
        assert status == 401 and "Try again" in page and "fiden_session" not in _cookies(headers)
        status, _, page = _req(server, "GET", back, {"Cookie": "fiden_pkce=someone-elses-verifier"})
        assert status == 401 and "invalid flow state" in page
        assert _req(server, "GET", "/auth/callback?error=access_denied&error_description=User+said+no")[
            2
        ].count("User said no")
    finally:
        server.shutdown()
        server.server_close()


def test_sessions_outlive_a_restart_and_end_when_access_does(tmp_path, fake):
    s = _settings(tmp_path)
    path = s.workdir / "sessions.json"
    reviewers = Reviewers(s.workdir / "reviewers.json")
    key = reviewers.add("bo")
    auth = SupabaseAuth(fake.url, ANON, ("ana@acme.com",))
    server = _serve(s, auth=auth, reviewers=reviewers, sessions=Sessions(path))
    try:
        page = _req(server, "GET", "/login")[2]
        assert 'href="/auth/google"' in page and "or use an access key" in page and 'name="key"' in page
        _, headers, _ = _google(server, fake, "ana@acme.com")
        ana = {"Cookie": _cookies(headers)["fiden_session"].split(";")[0]}
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.request("POST", "/login", f"key={key}", {"Content-Type": "application/x-www-form-urlencoded",
                                                      "Host": f"127.0.0.1:{server.server_address[1]}"})  # fmt: skip
        bo = {"Cookie": conn.getresponse().getheader("Set-Cookie").split(";")[0]}
    finally:
        server.shutdown()
        server.server_close()
    stored = path.read_text()
    assert ana["Cookie"].split("=", 1)[1] not in stored and oct(path.stat().st_mode & 0o777) == "0o600"

    server = _serve(s, auth=auth, reviewers=reviewers, sessions=Sessions(path))  # restarted
    try:
        assert _req(server, "GET", "/api/dashboard", ana)[0] == 200
        assert _req(server, "GET", "/api/dashboard", bo)[0] == 200
    finally:
        server.shutdown()
        server.server_close()

    reviewers.remove("bo")
    narrower = SupabaseAuth(fake.url, ANON, ("someone@acme.com",))  # ana taken off the list
    server = _serve(s, auth=narrower, reviewers=reviewers, sessions=Sessions(path))
    try:
        assert _req(server, "GET", "/api/dashboard", ana)[0] == 401
        assert _req(server, "GET", "/api/dashboard", bo)[0] == 401
    finally:
        server.shutdown()
        server.server_close()


def test_allow_entries_and_settings(tmp_path):
    auth = SupabaseAuth("https://abc.supabase.co/", "k", (" Ana@Acme.com", "@corp.io"))
    assert auth.url == "https://abc.supabase.co"
    assert auth.allowed("ana@acme.com") and auth.allowed("x@CORP.io") and not auth.allowed("x@acme.com")
    assert not auth.allowed("x@notcorp.io")
    with pytest.raises(ValueError):
        SupabaseAuth("https://abc.supabase.co", "k", ("acme.com",))
    (tmp_path / "fiden.toml").write_text(
        '[review]\nallow = ["@acme.com"]\nurl = "https://review.acme.com"\n'
        '[review.supabase]\nurl = "https://abc.supabase.co"\nanon_key = "k"\n'
    )
    st = settings.load(tmp_path)
    assert st.review_allow == ["@acme.com"] and st.review_supabase["url"] == "https://abc.supabase.co"
    assert st.review_url == "https://review.acme.com"
    (tmp_path / "fiden.toml").write_text('[review]\nalow = ["@acme.com"]\n')
    with pytest.raises(ValueError, match="alow"):
        settings.load(tmp_path)
