"""The gate's verdict as one pull-request comment that updates in place.

`gate_comment` and `stopped_comment` render the verdict as markdown (through `fiden.compare`: the
regressions table first, the rest folded, under GitHub's size limit); `upsert_comment` posts it to a pull request through
the GitHub REST API, editing fiden's earlier comment (found by a hidden marker) instead of adding
a new one on every push. `pr_from_env` reads the repository and pull-request number from a GitHub
Actions run. Only the standard library is used; the token is the workflow's GITHUB_TOKEN."""

from __future__ import annotations

import json
import os
import urllib.parse
from collections.abc import Callable
from typing import Any

from fiden.text import md_code, md_text
from fiden.tracing.http_api import JSONAPI, APIError

MARKER = "<!-- fiden-gate -->"
MAX_COMMENT_PAGES = 50  # 5,000 comments: past that, post a new one rather than page on
COMMENT_LIMIT = 65_536  # characters GitHub accepts in one comment


def gate_comment(
    project: str,
    base: dict,
    candidate: dict,
    result,
    details_url: str | None = None,
    diff: dict | None = None,
    scrub=None,
) -> str:
    """Markdown for a pull request from a `GateResult` (see `fiden.compare.markdown.comment`, which
    `fiden gate --comment` renders from the whole gate run)."""
    from fiden.compare import build
    from fiden.compare.markdown import comment

    changed = {
        k: candidate.get(k) for k in sorted(set(base) | set(candidate)) if base.get(k) != candidate.get(k)
    }
    gate = {**result.to_dict(), **({"diff": diff} if diff else {})}
    comp = build(gate, {"project": project, "change": changed, "base_values": base}, project=project)
    return comment(comp, scrub=scrub, details_url=details_url)


def stopped_comment(
    project: str, run, base: dict | None = None, details_url: str | None = None, scrub=None
) -> str:
    """Markdown for a gate decided before the candidate ran (`fiden.actions.GateRun` with no result)."""
    from fiden.compare import from_run
    from fiden.compare.markdown import comment

    return comment(from_run(run, project), scrub=scrub, details_url=details_url)


def _plain(value: Any) -> str:
    return "" if value is None else str(value)


def change_section(diff: dict, limit: int = 30, clean: Callable[[Any], str] = _plain) -> list[str]:
    """A code change (fiden.certify): base and head, the files, and the prompts, models and
    parameters found changed. `clean` is applied to every value from the diff before it is escaped:
    the `[privacy]` filter, which must see the text as it is (escaping first puts a zero-width space
    after each `@`, and an email no longer matches)."""

    def side(s: dict) -> str:
        if s.get("commit"):
            return f"{md_code(clean(s['ref']), 40)} ({md_text(clean(s['commit'])[:12])})"
        return md_code(clean(s["ref"]), 60)

    files = diff.get("files", [])
    lines = [
        f"{side(diff['base'])} → {side(diff['head'])}: {len(files)} file{'s' * (len(files) != 1)} changed",
        "",
    ]
    found = [(kind, e) for kind in ("prompts", "models", "params") for e in diff.get(kind, [])]
    if found:
        lines += ["| what | where | base | this change |", "|---|---|---|---|"]
        lines += [f"| {kind[:-1]} | {md_code(clean(e['where']), 60)} | {md_text(clean(e['base']) or '(none)', 60)} | "
                  f"{md_text(clean(e['head']) or '(none)', 60)} |" for kind, e in found[:limit]]  # fmt: skip
        lines.append("")
    lines += [
        f"- {md_text(clean(f['status']), 20)} {md_code(clean(f['path']), 100, table=False)}"
        for f in files[:limit]
    ]
    if len(files) > limit:
        lines.append(f"- … {len(files) - limit} more (gate.json)")
    return lines


def pr_from_env(env: dict | None = None) -> tuple[str, int] | None:
    """(owner/repo, pull-request number) inside a GitHub Actions pull_request run, else None."""
    env = os.environ if env is None else env
    repo, event_path = env.get("GITHUB_REPOSITORY"), env.get("GITHUB_EVENT_PATH")
    if not repo or not event_path or not os.path.exists(event_path):
        return None
    with open(event_path) as f:
        event = json.load(f)
    number = (event.get("pull_request") or {}).get("number") or event.get("number")
    return (repo, int(number)) if number else None


class GitHubError(APIError):
    pass


class GitHubAPI(JSONAPI):
    """The GitHub REST API on fiden's one HTTP client (`fiden.tracing.http_api`): http(s) only, the
    token never sent across a redirect to another origin, a bounded Retry-After, errors typed."""

    error = GitHubError
    name = "GitHub API"

    def __init__(self, token: str, api: str = "https://api.github.com", **kw: Any):
        headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
                   "X-GitHub-Api-Version": "2022-11-28"}  # fmt: skip
        kw.setdefault("per_minute", 0)  # GitHub's limits are per hour; a 429/403 says when
        kw.setdefault("retries", 3)
        kw.setdefault("timeout", 30)
        super().__init__(api, headers, secrets=(token,), **kw)


def _request(method: str, url: str, token: str, body: dict | None = None) -> Any:
    """One GitHub API call by full URL (a thin wrapper over `GitHubAPI.send`): the parsed body, or None.
    A POST is not retried after a dropped connection (it may have been applied)."""
    u = urllib.parse.urlsplit(url)
    api = GitHubAPI(token, f"{u.scheme}://{u.netloc}")
    path = u.path + (f"?{u.query}" if u.query else "")
    res = api.send(method, path, body=body, idempotent=method != "POST")
    return res.body if res.body != {} else None


ACTIONS_BOT = "github-actions[bot]"


def comment_authors(token: str, api: str = "https://api.github.com") -> set[str]:
    """The logins whose comment fiden may take over as its own: the token's user (a personal or app
    token can say who it is), and the GitHub Actions bot that a workflow's GITHUB_TOKEN posts as (that
    token cannot read /user)."""
    who = {ACTIONS_BOT}
    try:
        me = _request("GET", f"{api.rstrip('/')}/user", token) or {}
    except GitHubError:
        return who
    if isinstance(me, dict) and me.get("login"):
        who.add(str(me["login"]))
    return who


def _ours(c: Any, authors: set[str]) -> bool:
    """fiden's own earlier comment: the hidden marker, written by one of `authors`. Anyone can paste
    the marker into a comment; only one we wrote ourselves is edited, and only one that starts with
    it (as fiden writes it): a bot's comment that quotes the marker is someone else's."""
    if not isinstance(c, dict) or not (c.get("body") or "").startswith(MARKER):
        return False
    return str((c.get("user") or {}).get("login") or "") in authors


def upsert_comment(repo: str, pr: int, body: str, token: str, api: str = "https://api.github.com") -> dict:
    """Edit fiden's existing comment on the pull request, or post one. Returns
    {"action": "updated" | "created", "url": ...}. The comment edited is the first with the marker
    whose author is this token's user or the Actions bot (`comment_authors`), never someone else's."""
    if not body.startswith(MARKER):
        body = MARKER + "\n" + body
    if len(body.encode("utf-16-le")) // 2 > COMMENT_LIMIT:
        raise ValueError(f"the comment is longer than GitHub's {COMMENT_LIMIT:,} characters")
    authors = comment_authors(token, api)
    base = f"{api.rstrip('/')}/repos/{repo}/issues/{pr}/comments"
    for page in range(1, MAX_COMMENT_PAGES + 1):  # bounded: a server that never ends a listing can't hang us
        comments = _request("GET", f"{base}?per_page=100&page={page}", token) or []
        if not isinstance(comments, list):
            raise GitHubError(f"GitHub API {base}: expected a list of comments")
        mine = next((c for c in comments if _ours(c, authors)), None)
        if mine is not None:
            out = _request(
                "PATCH", f"{api.rstrip('/')}/repos/{repo}/issues/comments/{mine['id']}", token, {"body": body}
            )
            return {"action": "updated", "url": (out or {}).get("html_url")}
        if len(comments) < 100:
            break
    out = _request("POST", base, token, {"body": body})
    return {"action": "created", "url": (out or {}).get("html_url")}
