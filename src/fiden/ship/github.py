"""The gate's verdict as one pull-request comment that updates in place.

`gate_comment` and `stopped_comment` render the verdict as markdown (through `fiden.compare`: the
regressions table first, the rest folded, under GitHub's size limit); `upsert_comment` posts it to a pull request through
the GitHub REST API, editing fiden's earlier comment (found by a hidden marker) instead of adding
a new one on every push. `pr_from_env` reads the repository and pull-request number from a GitHub
Actions run. Only the standard library is used; the token is the workflow's GITHUB_TOKEN."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

MARKER = "<!-- fiden-gate -->"
COMMENT_LIMIT = 65_536  # characters GitHub accepts in one comment


def _val(v: Any, n: int = 60) -> str:
    """A value for a code span in a table: one line, pipes escaped, backticks defused, cut to n."""
    text = v if isinstance(v, str) else json.dumps(v, default=str)
    text = " ".join(text.split()).replace("|", "\\|").replace("`", "'")
    return text if len(text) <= n else text[:n] + "…"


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


def _side(s: dict) -> str:
    return f"`{_val(s['ref'], 40)}` ({s['commit'][:12]})" if s.get("commit") else f"`{_val(s['ref'], 60)}`"


def change_section(diff: dict, limit: int = 30) -> list[str]:
    """A code change (fiden.certify): base and head, the files, and the prompts, models and
    parameters found changed."""
    files = diff.get("files", [])
    lines = [
        f"{_side(diff['base'])} → {_side(diff['head'])}: {len(files)} file{'s' * (len(files) != 1)} changed",
        "",
    ]
    found = [(kind, e) for kind in ("prompts", "models", "params") for e in diff.get(kind, [])]
    if found:
        lines += ["| what | where | base | this change |", "|---|---|---|---|"]
        lines += [f"| {kind[:-1]} | `{_val(e['where'], 60)}` | {_val(e['base'] or '(none)')} | {_val(e['head'] or '(none)')} |"
                  for kind, e in found[:limit]]  # fmt: skip
        lines.append("")
    lines += [f"- {f['status']} `{_val(f['path'], 100)}`" for f in files[:limit]]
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


def _request(method: str, url: str, token: str, body: dict | None = None) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "fiden",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
            return json.loads(data) if data else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"GitHub API {method} {url}: {exc.code} {detail}") from exc


def upsert_comment(repo: str, pr: int, body: str, token: str, api: str = "https://api.github.com") -> dict:
    """Edit fiden's existing comment on the pull request, or post one. Returns
    {"action": "updated" | "created", "url": ...}."""
    if MARKER not in body:
        body = MARKER + "\n" + body
    if len(body.encode("utf-16-le")) // 2 > COMMENT_LIMIT:
        raise ValueError(f"the comment is longer than GitHub's {COMMENT_LIMIT:,} characters")
    base = f"{api.rstrip('/')}/repos/{repo}/issues/{pr}/comments"
    page = 1
    while True:
        comments = _request("GET", f"{base}?per_page=100&page={page}", token) or []
        mine = next((c for c in comments if MARKER in (c.get("body") or "")), None)
        if mine is not None:
            out = _request(
                "PATCH", f"{api.rstrip('/')}/repos/{repo}/issues/comments/{mine['id']}", token, {"body": body}
            )
            return {"action": "updated", "url": (out or {}).get("html_url")}
        if len(comments) < 100:
            break
        page += 1
    out = _request("POST", base, token, {"body": body})
    return {"action": "created", "url": (out or {}).get("html_url")}
