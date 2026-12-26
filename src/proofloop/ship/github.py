"""The gate's verdict as one pull-request comment that updates in place.

`gate_comment` renders the verdict as markdown; `upsert_comment` posts it to a pull request through
the GitHub REST API, editing proofloop's earlier comment (found by a hidden marker) instead of adding
a new one on every push. `pr_from_env` reads the repository and pull-request number from a GitHub
Actions run. Only the standard library is used; the token is the workflow's GITHUB_TOKEN."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

MARKER = "<!-- proofloop-gate -->"
_ICON = {"ACCEPTED": "✅", "REJECTED": "❌", "INCONCLUSIVE": "⚠️"}
_WHY = {
    "ACCEPTED": "better on held-out test cases, with no guard regressions.",
    "REJECTED": "not shown to be better on held-out test cases, or a check failed. Don't merge on this evidence.",
    "INCONCLUSIVE": "some test cases could not be scored (model budget, outage). Re-run the gate.",
}


def _val(v: Any, n: int = 60) -> str:
    text = v if isinstance(v, str) else json.dumps(v, default=str)
    text = " ".join(text.split()).replace("|", "\\|").replace("`", "'")
    return text if len(text) <= n else text[:n] + "…"


def gate_comment(project: str, base: dict, candidate: dict, result, details_url: str | None = None) -> str:
    """Markdown for a pull request: verdict, the change, the test numbers, every check."""
    p = result.primary
    lines = [
        MARKER,
        f"### {_ICON.get(result.verdict, '')} proofloop gate: {result.verdict.lower()}",
        "",
        f"**{project}**: {_WHY.get(result.verdict, '')}",
        "",
        "| | base | this change | difference (95% CI) | groups better / worse |",
        "|---|---|---|---|---|",
        f"| test cases | {p.baseline:.1%} | {p.candidate:.1%} | {p.delta:+.1%} ({p.ci_low:+.1%} to {p.ci_high:+.1%}) | {p.wins} / {p.losses} of {p.n} |",
    ]
    for name, g in result.guards.items():
        lines.append(
            f"| guard: {_val(name, 40)} | {g.baseline:.1%} | {g.candidate:.1%} | {g.delta:+.1%} ({g.ci_low:+.1%} to {g.ci_high:+.1%}) | {g.wins} / {g.losses} of {g.n} |"
        )
    changed = {
        k: (base.get(k), candidate.get(k))
        for k in sorted(set(base) | set(candidate))
        if base.get(k) != candidate.get(k)
    }
    lines += ["", "<details><summary>What changed</summary>", ""]
    if changed:
        lines += ["| setting | base | this change |", "|---|---|---|"]
        lines += [f"| `{k}` | {_val(a)} | {_val(b)} |" for k, (a, b) in changed.items()]
    else:
        lines.append("No setting differs from the base config.")
    lines += ["", "</details>", "", "<details><summary>Checks</summary>", ""]
    lines += [f"- {'✅' if c.passed else '❌'} **{c.name}**: {_val(c.detail, 300)}" for c in result.checks]
    lines += ["", "</details>"]
    if details_url:
        lines += ["", f"[Full gate output]({details_url})"]
    return "\n".join(lines) + "\n"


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
            "User-Agent": "proofloop",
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
    """Edit proofloop's existing comment on the pull request, or post one. Returns
    {"action": "updated" | "created", "url": ...}."""
    if MARKER not in body:
        body = MARKER + "\n" + body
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
