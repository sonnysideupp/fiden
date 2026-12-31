"""`fiden review`."""

from __future__ import annotations

import os
from pathlib import Path

from fiden.cli._common import _project, _settings


def cmd_review(a) -> int:
    import webbrowser

    from fiden.review import App, make_server

    st = _settings(a)
    for key in ("tests", "labels", "traces"):
        value = getattr(a, key, None)
        if value:
            setattr(st, key, Path(value).resolve())
    name, extra = None, []
    if getattr(a, "project", None) or st.project:
        try:
            p = _project(a)
            name, extra = p.name, list(getattr(p.groundtruth, "extra_keys", None) or {})
            st.workdir = Path(p.workdir)
        except (SystemExit, ImportError, AttributeError) as exc:
            print(f"(could not load the project, showing files only: {exc})")
    import errno

    from fiden.review import LOOPBACK, Reviewers, Sessions
    from fiden.review.supabase import SupabaseAuth

    host = a.host or st.review_host
    team = a.team or host not in LOOPBACK
    reviewers = Reviewers(st.workdir / "reviewers.json") if team else None
    auth = None
    supa = {**st.review_supabase}
    supa["url"] = os.environ.get("FIDEN_SUPABASE_URL") or supa.get("url", "")
    supa["anon_key"] = os.environ.get("FIDEN_SUPABASE_ANON_KEY") or supa.get("anon_key", "")
    if team and supa["url"]:
        if not st.review_allow:
            raise SystemExit(
                "[review.supabase] is set but [review] allow is empty, so nobody could sign in with Google:"
                ' add emails or "@yourcompany.com"'
            )
        try:
            auth = SupabaseAuth(supa["url"], supa["anon_key"], tuple(st.review_allow),
                                supa.get("provider") or "google")  # fmt: skip
        except ValueError as exc:
            raise SystemExit(f"{st.path or 'fiden.toml'}: {exc}") from exc
    if team and auth is None and not reviewers.load():  # type: ignore[union-attr]
        raise SystemExit(
            "a shared review server needs people to sign in: add them first with fiden reviewers add NAME,"
            " or set [review.supabase] and [review] allow for Google sign-in"
        )
    opts = {"host": host, "reviewers": reviewers, "hosts": a.allow_host or st.review_hosts or None,
            "secure_cookie": a.secure_cookie, "auth": auth, "public_url": a.url or st.review_url,
            "sessions": Sessions(st.workdir / "review_sessions.json") if team else None}  # fmt: skip
    app, port = App(st, extra, name), a.port or st.review_port
    try:
        server = make_server(app, port, **opts)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        server = make_server(app, 0, **opts)  # busy: any free port, and say which
        print(f"port {port} is in use; using {server.server_address[1]} instead", flush=True)
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host  # noqa: S104 - compares a host name, binds nothing
    url = f"http://{shown}:{server.server_address[1]}/"
    ways = []
    if auth is not None:
        ways.append(f"Google sign-in for {', '.join(st.review_allow)}")
    if reviewers is not None and reviewers.load():
        ways.append(f"{len(reviewers.load())} access keys")
    who = "sign in with " + " or ".join(ways) if ways else "just you"
    print(f"fiden review at {url}  ({who}; Ctrl-C to stop)", flush=True)
    if not a.no_browser and not team:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def register(sub) -> None:
    p = sub.add_parser("review", help="open the local review page: tests, labels, dashboard")
    p.add_argument(
        "--project", help="the project, as file.py:attr or module:attr (default: project in fiden.toml)"
    )
    p.add_argument("--traces", help="traces file (default: traces in fiden.toml)")
    p.add_argument("--tests", help="ground-truth tests file (default: tests in fiden.toml)")
    p.add_argument("--labels", help="labels file (default: labels in fiden.toml)")
    p.add_argument("--port", type=int, help="port on 127.0.0.1 (default: review_port in fiden.toml)")
    p.add_argument("--no-browser", action="store_true", help="print the URL, do not open a browser")
    p.add_argument(
        "--host", help="address to listen on (default 127.0.0.1; 0.0.0.0 for a team: sign-in required)"
    )
    p.add_argument("--team", action="store_true", help="require sign-in even on 127.0.0.1 (behind a proxy)")
    p.add_argument(
        "--allow-host", action="append", metavar="NAME", help="only answer to this host name (repeatable)"
    )
    p.add_argument(
        "--secure-cookie", action="store_true", help="mark the sign-in cookie Secure (served over HTTPS)"
    )
    p.add_argument("--url", help="the address people open, when a proxy is in front (for Google sign-in)")
    p.set_defaults(fn=cmd_review)
