"""The gate's verdict as one pull-request comment that updates in place.

`gate_comment` renders the verdict as markdown (`stopped_comment` when it was decided before the
candidate ran: changed tests, a run budget too small, a test split that could not accept anything); `upsert_comment` posts it to a pull request through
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
_ICON = {"ACCEPTED": "✅", "REJECTED": "❌", "INCONCLUSIVE": "⚠️", "INSUFFICIENT_EVIDENCE": "⚠️"}
_WHY = {
    "ACCEPTED": "better on held-out test cases, with no guard regressions.",
    "REJECTED": "not shown to be better on held-out test cases, or a check failed. Don't merge on this evidence.",
    "INCONCLUSIVE": "no verdict: some test cases could not be scored (model budget, outage), or too many "
    "tool calls ran live instead of replaying. Re-run the gate once that is fixed.",
    "INSUFFICIENT_EVIDENCE": "the test split could not have shown any change to be better (too few test "
    "cases the base config fails). Add test cases; this is not evidence against the change.",
}


def _val(v: Any, n: int = 60) -> str:
    text = v if isinstance(v, str) else json.dumps(v, default=str)
    text = " ".join(text.split()).replace("|", "\\|").replace("`", "'")
    return text if len(text) <= n else text[:n] + "…"


def _signed(x: float) -> str:
    """+1.25 / -0.40, with a difference that rounds to zero shown as +0.00, never -0.00."""
    text = f"{x:+,.2f}"
    return "+0.00" if text == "-0.00" else text


def _sentence(text: str) -> str:
    text = text.strip()
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else text


def gate_comment(
    project: str,
    base: dict,
    candidate: dict,
    result,
    details_url: str | None = None,
    diff: dict | None = None,
) -> str:
    """Markdown for a pull request: verdict, the change, the test numbers, every check. With `diff`
    (a code change, `fiden gate --base/--head`), the change shown is that diff."""
    p = result.primary
    lines = [
        MARKER,
        f"### {_ICON.get(result.verdict, '')} fiden gate: {result.verdict.lower()}",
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
    from fiden.evals.costs import LABELS

    for metric, r in (getattr(result, "costs", None) or {}).items():
        lines.append(f"| {LABELS[metric]} per run | {r.baseline:,.2f} | {r.candidate:,.2f} | "
                     f"{_signed(r.delta)} ({_signed(r.ci_low)} to {_signed(r.ci_high)}) | |")  # fmt: skip
    if getattr(result, "reason", None):
        lines += ["", f"⚠️ {_val(result.reason, 400)}"]
    if getattr(result, "power", None) is not None and result.power.possible is False:
        lines += ["", f"⚠️ {result.power.summary()}"]
    moved = [c for c in getattr(result, "cases", None) or [] if c.get("change")]
    changed = {
        k: (base.get(k), candidate.get(k))
        for k in sorted(set(base) | set(candidate))
        if base.get(k) != candidate.get(k)
    }
    lines += ["", "<details><summary>What changed</summary>", ""]
    if diff is not None:
        lines += change_section(diff)
    elif changed:
        lines += ["| setting | base | this change |", "|---|---|---|"]
        lines += [f"| `{k}` | {_val(a)} | {_val(b)} |" for k, (a, b) in changed.items()]
    else:
        lines.append("No setting differs from the base config.")
    if moved:
        lines += ["", "</details>", "", f"<details><summary>Cases that changed ({len(moved)})</summary>", ""]
        lines += [f"- `{_val(c['case'], 60)}`: {c['base']:.2f} → {c['candidate']:.2f}" for c in moved[:20]]
    lines += ["", "</details>", "", "<details><summary>Checks</summary>", ""]
    lines += [f"- {'✅' if c.passed else '❌'} **{c.name}**: {_val(c.detail, 300)}" for c in result.checks]
    lines += ["", "</details>"]
    if details_url:
        lines += ["", f"[Full gate output]({details_url})"]
    return "\n".join(lines) + "\n"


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


def stopped_comment(project: str, run, base: dict | None = None, details_url: str | None = None) -> str:
    """Markdown for a gate decided before the candidate ran (`fiden.actions.GateRun` with no result):
    the verdict, why, and what to do."""
    lines = [
        MARKER,
        f"### {_ICON.get(run.verdict, '')} fiden gate: {run.verdict.lower()}",
        "",
        f"**{project}**: {_val(run.headline or run.verdict, 300)}.",
    ]
    if run.note:
        lines += ["", _sentence(_val(run.note, 600))]
    if run.power is not None and run.stopped == "power":
        lines += ["", f"⚠️ {run.power.summary()}"]
    if run.diff is not None:
        lines += [
            "",
            "<details><summary>What changed</summary>",
            "",
            *change_section(run.diff),
            "",
            "</details>",
        ]
    elif base is not None and run.change:
        lines += [
            "",
            "<details><summary>What changed</summary>",
            "",
            "| setting | base | this change |",
            "|---|---|---|",
        ]
        lines += [f"| `{k}` | {_val(base.get(k))} | {_val(v)} |" for k, v in sorted(run.change.items())]
        lines += ["", "</details>"]
    if run.checks:
        lines += [
            "",
            *[f"- {'✅' if c.passed else '❌'} **{c.name}**: {_val(c.detail, 300)}" for c in run.checks],
        ]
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
