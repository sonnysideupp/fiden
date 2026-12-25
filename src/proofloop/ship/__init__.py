"""Turn an optimization run into something a reviewer can merge: a config file and an evidence report
(markdown, for a PR description), committed on a local branch. Nothing is pushed: opening the PR is
left to the user or their CI."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

from proofloop.cluster import cluster_failures
from proofloop.evals.stats import wilson
from proofloop.optimize.engine import OptimizationReport
from proofloop.optimize.space import diff


def _fmt(v, n: int = 70) -> str:
    text = json.dumps(v) if not isinstance(v, str) else v
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "…"


def _rate(run) -> str:
    scored = run.scored
    passed, n = sum(bool(t.passed) for t in scored), len(scored)
    lo, hi = wilson(passed, n)
    text = f"{passed}/{n} = {passed / n:.1%} (95% CI {lo:.0%}–{hi:.0%})" if n else "n/a"
    return text + (f", {run.unscored} unscored (scorer error)" if run.unscored else "")


def _cluster_delta(base_run, best_run, limit: int = 8) -> list[str]:
    before = {c.label: c.size for c in cluster_failures(base_run.traces)}
    after = {c.label: c.size for c in cluster_failures(best_run.traces)}
    rows = []
    for label in sorted(set(before) | set(after), key=lambda k: -(before.get(k, 0) + after.get(k, 0)))[
        :limit
    ]:
        rows.append(f"| {_fmt(label, 80)} | {before.get(label, 0)} | {after.get(label, 0)} |")
    return rows


def _tag_rows(base_run, best_run) -> list[str]:
    tot, b_ok, c_ok = Counter(), Counter(), Counter()
    for runs, ok in ((base_run, b_ok), (best_run, c_ok)):
        for t in runs.traces:
            for tag in t.meta.get("case_tags") or ["(untagged)"]:
                if runs is base_run:
                    tot[tag] += 1
                ok[tag] += bool(t.passed)
    return [
        f"| {tag} | {tot[tag]} | {b_ok[tag] / tot[tag]:.0%} | {c_ok[tag] / tot[tag]:.0%} |"
        for tag in sorted(tot)
        if b_ok[tag] != c_ok[tag]
    ]


def lineage(r: OptimizationReport) -> list:
    """The accepted steps from the base config to the best one, in order."""
    by_key = {}
    for e in r.history:
        by_key.setdefault(e.key, e)
    best = next((e for e in r.history if e.config == r.best_config), None)
    steps = []
    while best is not None and best.candidate.origin != "base":
        steps.append(best)
        best = by_key.get(best.candidate.parent)
    return steps[::-1]


def render_report(r: OptimizationReport) -> str:
    out = [f"# proofloop: {r.project}", ""]
    if not r.improved or r.gate is None:
        out += ["No candidate beat the current config on the training cases, so nothing is proposed.", ""]
    else:
        verdict = "✅ **Accepted**" if r.gate.accepted else "❌ **Rejected**"
        g = r.gate.primary
        out += [
            f"{verdict}: held-out score {g.baseline:.1%} → {g.candidate:.1%} "
            f"(Δ {g.delta:+.1%}, 95% CI [{g.ci_low:+.1%}, {g.ci_high:+.1%}], {g.wins} better / {g.losses} worse "
            f"of {g.n} case groups, sign-test p = {g.p_value:.2g}).",
            "",
            "The held-out cases were fixed before optimizing and never shown to the optimizer.",
            "",
            "## Change",
            "",
            "| parameter | before | after |",
            "|---|---|---|",
        ]
        for k, (a, b) in diff(r.base_config, r.best_config).items():
            out.append(f"| `{k}` | {_fmt(a)} | {_fmt(b)} |")
        steps = lineage(r)
        if steps:
            out += ["", "How it was found:", ""]
            out += [f"{i}. [{e.candidate.origin}] {e.candidate.rationale}" for i, e in enumerate(steps, 1)]
        out += ["", "## Checks", "", "| check | result | detail |", "|---|---|---|"]
        for c in r.gate.checks:
            out.append(f"| {c.name} | {'pass' if c.passed else '**FAIL**'} | {c.detail} |")
        out += [
            "",
            "## Held-out results",
            "",
            f"- before: {_rate(r.baseline_heldout)}",
            f"- after: {_rate(r.best_heldout)}",
        ]
        bc, cc = r.baseline_heldout.cost, r.best_heldout.cost
        out.append(
            f"- cost per run: {bc['mean_latency_s']:.2f}s → {cc['mean_latency_s']:.2f}s, "
            f"LLM calls {bc['llm_calls_per_run']:.2f} → {cc['llm_calls_per_run']:.2f}"
        )
        tags = _tag_rows(r.baseline_heldout, r.best_heldout)
        if tags:
            out += ["", "| tag | cases | before | after |", "|---|---|---|---|", *tags]
        rows = _cluster_delta(r.baseline_heldout, r.best_heldout)
        if rows:
            out += [
                "",
                "### Failure types (held-out)",
                "",
                "| failure | before | after |",
                "|---|---|---|",
                *rows,
            ]
        for name, (gb, gc) in r.guards.items():
            out += ["", f"### Guard: {name}", "", f"- before: {_rate(gb)}", f"- after: {_rate(gc)}"]
    out += ["", "## Search", "", "| # | origin | change | train score | status |", "|---|---|---|---|---|"]
    for i, e in enumerate(r.history):
        change = ", ".join(f"{k}" for k in diff(r.base_config, e.config)) or "(base)"
        status = "pruned" if e.pruned else ("**best**" if e.config == r.best_config else "")
        out.append(f"| {i} | {e.candidate.origin} | {_fmt(change, 50)} | {e.result.mean:.1%} | {status} |")
    out += [
        "",
        f"{len(r.train_ids)} training / {len(r.heldout_ids)} held-out cases · held-out fingerprint `{r.fingerprint}` · "
        f"{r.elapsed_s / 60:.1f} min",
    ]
    return "\n".join(out) + "\n"


def write_outputs(r: OptimizationReport, outdir: str | Path) -> dict[str, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {"report": outdir / "report.md", "config": outdir / "config.json", "run": outdir / "run.json"}
    paths["report"].write_text(render_report(r))
    paths["config"].write_text(json.dumps(r.best_config, indent=2) + "\n")
    paths["run"].write_text(
        json.dumps(
            {
                "project": r.project,
                "accepted": bool(r.gate and r.gate.accepted),
                "gate": r.gate.to_dict() if r.gate else None,
                "base_config": r.base_config,
                "best_config": r.best_config,
                "train_ids": r.train_ids,
                "heldout_ids": r.heldout_ids,
                "fingerprint": r.fingerprint,
                "history": [
                    {
                        "origin": e.candidate.origin,
                        "rationale": e.candidate.rationale,
                        "config": e.config,
                        "train_score": e.result.mean,
                        "pruned": e.pruned,
                        "vs_parent": e.vs_parent,
                    }
                    for e in r.history
                ],
                "log": r.messages,
            },
            indent=2,
            default=str,
        )
    )
    return paths


def commit_branch(repo: str | Path, branch: str, files: dict[str, str], message: str) -> str:
    """Write `files` (repo-relative path -> content) on a new local branch and commit. Never pushes.
    Refuses to run on a dirty tree, so unrelated work is never swept into the commit."""
    repo = Path(repo)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{repo} has uncommitted changes; commit or stash them first")
    start = git("rev-parse", "--abbrev-ref", "HEAD")
    git("switch", "-c", branch)
    try:
        for rel, content in files.items():
            path = repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            git("add", "--", rel)
        git("commit", "-m", message)
        return git("rev-parse", "HEAD")
    finally:
        git("switch", start)
