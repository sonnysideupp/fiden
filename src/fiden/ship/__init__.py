"""Turn an optimization run into something a reviewer can merge: a config file and an evidence report
(markdown, for a PR description), committed on a local branch. Nothing is pushed: opening the PR is
left to the user or their CI. A code change (`fiden optimize --proposers code`) also carries its
commit: the report shows its diff, `--out` writes it as `code.patch` (and `code.json`), and the
branch is made on top of that commit."""

from __future__ import annotations

import difflib
import json
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from fiden.cluster import cluster_failures
from fiden.evals.costs import describe
from fiden.evals.sanity import is_binary, scorer_warnings
from fiden.evals.stats import wilson
from fiden.optimize.engine import Evaluated, OptimizationReport, not_run
from fiden.optimize.space import diff
from fiden.ship.claims import new_claims
from fiden.text import html_text, md_code, md_fence, md_text


def _fmt(v, n: int = 70) -> str:
    """A value as escaped markdown text, one line, cut to `n` (`fiden.text.md_text`)."""
    return md_text(v, n)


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
        f"| {md_text(tag, 60)} | {tot[tag]} | {b_ok[tag] / tot[tag]:.0%} | {c_ok[tag] / tot[tag]:.0%} |"
        for tag in sorted(tot)
        if b_ok[tag] != c_ok[tag]
    ]


def lineage(r: OptimizationReport) -> list:
    """The accepted steps from the base config to the best one, in order."""
    by_key = {}
    for e in r.history:
        by_key.setdefault(e.key, e)
    best = r.best()
    steps = []
    while best is not None and best.candidate.origin != "base":
        steps.append(best)
        best = by_key.get(best.candidate.parent)
    return steps[::-1]


def _mean_or_dash(run) -> str:
    """A run's mean, or "–" when it was not run (a simplify step is scored on validation only)."""
    return f"{run.mean:.1%}" if run is not None and (run.traces or run.imputed) else "–"


def _split_table(r: OptimizationReport) -> list[str]:
    """Base vs best on all three splits: a train gain that val and test don't show is overfitting."""
    base = r.history[0]
    best = r.best()
    if best is None or best.val is None or base.val is None:
        return []

    def cell(e: Evaluated, which: str) -> str:
        run = {"train": e.result, "val": e.val}.get(which)
        if which == "test":
            run = r.baseline_test if e is base else r.best_test
        return _mean_or_dash(run)

    runs = [x for x in (base.result, base.val, best.result, best.val, r.baseline_test, r.best_test) if x]
    title = "Pass rate" if all(is_binary(x.traces) for x in runs) else "Mean score (partial credit)"
    rows = [f"{title} per split:", "", "| | train | val | test |", "|---|---|---|---|"]
    for label, e in (("before", base), ("after", best)):
        rows.append(f"| {label} | {cell(e, 'train')} | {cell(e, 'val')} | {cell(e, 'test')} |")
    return [*rows, ""]


def _text_diff(a, b, name: str) -> list[str]:
    """A unified diff of a changed text parameter: prompts often share a long prefix, so a table cell
    showing the first 70 characters of each looks unchanged."""
    if not (isinstance(a, str) and isinstance(b, str)) or ("\n" not in a + b and len(a) + len(b) < 140):
        return []
    lines = list(
        difflib.unified_diff(
            a.splitlines(), b.splitlines(), f"{name} (before)", f"{name} (after)", lineterm=""
        )
    )
    return [
        "",
        f"<details><summary><code>{html_text(name)}</code> diff</summary>",
        "",
        *md_fence("\n".join(lines), "diff"),  # a fence longer than any ``` in the prompts
        "",
        "</details>",
    ]


def _fewshot_search(r: OptimizationReport) -> list[str]:
    """What the few-shot search scored, combination by combination, and by kind of change: whether
    demos or new instructions did the work, as far as the search itself can tell."""
    searches = (r.proposers.get("fewshot") or {}).get("searches") or []
    out: list[str] = []
    for n, s in enumerate(searches, 1):
        scored = s.get("scored") or []
        if not scored:
            continue
        rungs = [x["cases"] for x in s["rungs"]]
        tried = ", ".join(
            f"{x['evaluated']} on {x['cases']}" + (" cases" if k == 0 else "")
            for k, x in enumerate(s["rungs"])
        )
        out += [
            "",
            "## Few-shot search" + (f" {n}" if len(searches) > 1 else ""),
            "",
            f"{s['tried']} of {s['combinations']:,} combinations scored on growing training minibatches "
            f"(successive halving: {tried}).",
        ]
        if s.get("ingredients"):
            out += [
                "",
                f"By kind of change, on the first rung ({s['ingredients'][0]['cases']} cases, the same for each "
                "combination; suggestive only, the combinations differ in more than this):",
                "",
                "| combinations with | how many | mean |",
                "|---|---|---|",
                *[f"| {x['kind']} | {x['combinations']} | {x['mean']:.1%} |" for x in s["ingredients"]],
            ]
        out += [
            "",
            "<details><summary>Every combination scored</summary>",
            "",
            "| # | new instructions (variant) | demos (set: how many) | "
            + " | ".join(f"{c} cases" for c in rungs)
            + " |",
            "|" + "---|" * (3 + len(rungs)),
        ]
        for i, row in enumerate(scored, 1):
            at = {x["cases"]: x["mean"] for x in row["scores"]}
            instr = ", ".join(f"`{k}` v{v}" for k, v in row["instructions"].items()) or "–"
            demos = ", ".join(f"`{k}` set {j}: {n}" for k, (j, n) in row["demos"].items()) or "–"
            cells = " | ".join(f"{at[c]:.1%}" if c in at else "" for c in rungs)
            mark = " (finalist)" if row.get("finalist") else ""
            out.append(f"| {i}{mark} | {instr} | {demos} | {cells} |")
        out += ["", "</details>"]
    return out


def _claims(r: OptimizationReport, limit: int = 40) -> list[str]:
    """The sentences the change adds that name something checkable (see `fiden.ship.claims`)."""
    texts = [k for k, (a, b) in diff(r.base_config, r.best_config).items() if isinstance(b, str)]
    if not texts:
        return []
    claims = new_claims(r.base_config, r.best_config, texts)
    out = ["", "### New factual claims introduced by this change", ""]
    if not claims:
        return out + [
            "No sentence this change adds names a specific command, flag, identifier, path or number."
        ]
    out += [
        "Sentences the change adds that name a specific command, flag, identifier, path or number. Nothing "
        "in the optimization checked them against the agent's tools or docs, and a wrong one ships in "
        "every run: check each before merging. (Few-shot demo blocks are left out: they are copied from "
        "passing training runs.)",
        "",
    ]
    for c in claims[:limit]:
        what = ", ".join(md_code(m.strip("`"), 80, table=False) for m in c.markers)
        out.append(f"- {md_code(c.param, 80, table=False)}: “{_fmt(c.sentence, 300)}” ({what})")
    if len(claims) > limit:
        out.append(f"- … {len(claims) - limit} more in run.json (`claims`)")
    return out


def gate_command(code: dict, config_file: str = "config.json") -> str:
    """The `fiden gate` command that judges a code winner again, from its base commit."""
    ref = code.get("ref") or code.get("commit", "")
    return f"fiden gate --base {code.get('base', 'BASE')[:12]} --head {ref} --candidate {config_file}"


def _code_change(code: dict | None, limit: int = 60_000) -> list[str]:
    """The code part of a change: its commit, the files it changes and its diff (collapsed)."""
    if not code:
        return []
    ref = code.get("ref") or code["commit"]
    lines = [f"Code: commit `{code['commit'][:12]}` (`{md_text(ref, 80)}`) on base `{str(code.get('base', ''))[:12]}`, "
             f"changing {', '.join(md_code(f, 80) for f in code.get('files') or []) or 'no file'}.", ""]  # fmt: skip
    if code.get("stat"):
        lines += md_fence(code["stat"], "") + [""]
    patch = code.get("patch") or ""
    if patch:
        cut = (
            patch
            if len(patch) <= limit
            else patch[:limit] + f"\n... [{len(patch) - limit} more characters in code.patch]"
        )
        lines += ["<details><summary>code diff</summary>", "", *md_fence(cut, "diff"), "", "</details>", ""]
    lines.append(f"Gate it again (with this report's `config.json`): `{gate_command(code)}`")
    return lines


def _change_section(r: OptimizationReport) -> list[str]:
    """The change (code and config), its new claims and how it was found."""
    out = _code_change(r.best_code)
    changed = diff(r.base_config, r.best_config)
    if changed or not r.best_code:
        out += [""] * bool(r.best_code) + ["| parameter | before | after |", "|---|---|---|"]
    diffs = []
    for k, (a, b) in changed.items():
        out.append(f"| {md_code(k, 80)} | {_fmt(a)} | {_fmt(b)} |")
        diffs += _text_diff(a, b, k)
    out += diffs
    out += _claims(r)
    steps = lineage(r)
    if steps:
        out += ["", "How it was found:", ""]
        for i, e in enumerate(steps, 1):
            out.append(f"{i}. \\[{md_text(e.candidate.origin, 40)}\\] {md_text(e.candidate.rationale, 600)}")
            inner = e.candidate.meta.get("lineage") or []  # a searching proposer's own steps (GEPA)
            if len(inner) > 1:
                out += [f"   - {_fmt(step, 300)}" for step in inner]
    return out


def render_report(r: OptimizationReport) -> str:
    out = [f"# fiden: {r.project}", ""]
    if r.stopped:
        out += [f"⚠️ **Stopped without a verdict**: {r.stopped}", ""]
    if r.power is not None and r.power.unlikely:
        advice = r.power.advice()
        out += [f"⚠️ **Low power**: {r.power.summary()}. {advice[:1].upper() + advice[1:]}.", ""]
    elif r.power is not None and r.power.detectable is not None:
        out += [f"Power: {r.power.summary()}.", ""]
    if r.stopped:
        pass
    elif r.improved and r.gate is None:  # --no-gate: a validation winner, with no verdict yet
        out += ["🔎 **Not gated**: a candidate beat the current config on the validation cases. No test case was "
                "run (`--no-gate`); `fiden gate` gives the verdict.", "", *_split_table(r), "## Change", "",
                *_change_section(r)]  # fmt: skip
        if not r.best_code:
            out += ["", "Gate it with this report's `config.json`: `fiden gate --candidate config.json`"]
        out.append("")
    elif not r.improved or r.gate is None:
        out += ["No candidate beat the current config on the validation cases, so nothing is proposed.", ""]
    else:
        verdict = {
            "ACCEPTED": "✅ **Accepted**",
            "REJECTED": "❌ **Rejected**",
            "INSUFFICIENT_EVIDENCE": "⚠️ **Insufficient evidence** (no change could have been accepted on "
            "this test split; not a rejection of this one)",
        }.get(
            r.gate.verdict,
            f"⚠️ **Inconclusive** (no verdict: {r.gate.reason or 'some test cases were not scored'})",
        )
        g = r.gate.primary
        missing, total, reason = not_run(r.baseline_test, r.best_test)
        if g.n == 0:
            out += [
                f"{verdict}: nothing to compare. {missing} of {total} test runs could not be run ({reason}).",
                "",
            ]
            return "\n".join(out)
        measure = "pass rate" if is_binary(r.baseline_test.traces + r.best_test.traces) else "mean score"
        out += [
            f"{verdict}: test {measure} {g.baseline:.1%} → {g.candidate:.1%} averaged over {g.n} case groups "
            f"(Δ {g.delta:+.1%}, 95% CI [{g.ci_low:+.1%}, {g.ci_high:+.1%}], {g.wins} better / {g.losses} worse, "
            f"one-sided sign-test p = {g.p_better:.2g}).",
            "",
            "The optimizer learned from the training cases and chose between candidates on the validation "
            "cases; the test cases were fixed before optimizing and used only for this verdict.",
            "",
            *_split_table(r),
            "## Change",
            "",
        ]
        out += _change_section(r)
        out += ["", "## Checks", "", "| check | result | detail |", "|---|---|---|"]
        for c in r.gate.checks:
            out.append(
                f"| {md_text(c.name, 60)} | { {'UNVERIFIED': '**unverified**', 'TRUSTED': 'trusted, not verified'}.get(c.label, 'pass' if c.passed else '**FAIL**') } | {md_text(c.detail, 400)} |"
            )
        out += [
            "",
            "## Test results",
            "",
        ]
        early = r.gate.early if r.gate.early is not None and r.gate.early.stopped else None
        if early is None:
            out += [f"- before: {_rate(r.baseline_test)}", f"- after: {_rate(r.best_test)}"]
        else:  # both sides over the groups the candidate ran, so the two rates compare
            ran = {t.case_id for t in r.best_test.traces}
            same = replace(r.baseline_test, traces=[t for t in r.baseline_test.traces if t.case_id in ran])
            out += [
                f"- {early.summary()} ({early.mode} early stopping); "
                + (
                    "the verdict is the full gate's"
                    if early.mode == "exact"
                    else "the verdict is the sequential test's"
                ),
                f"- before, on those groups: {_rate(same)} (all {early.total_groups} groups: "
                f"{_rate(r.baseline_test)})",
                f"- after, on those groups: {_rate(r.best_test)}",
            ]
        if r.gate.costs:
            out += [f"- {describe(m, c)}" for m, c in r.gate.costs.items()]
        else:
            bc, cc = r.baseline_test.cost, r.best_test.cost
            out.append(
                f"- cost per run: {bc['mean_latency_s']:.2f}s → {cc['mean_latency_s']:.2f}s, "
                f"LLM calls {bc['llm_calls_per_run']:.2f} → {cc['llm_calls_per_run']:.2f}"
            )
        comp = comparison(r)
        if comp is not None and comp.cases:  # case by case, regressions first (fiden.compare)
            from fiden.compare.markdown import case_table

            out += [
                "",
                f"Cases: {comp.counts_phrase()}.",
                "",
                *case_table(comp, limit=25, more="in report.html"),
            ]
        warn = scorer_warnings(r.baseline_test.traces + r.best_test.traces)
        out += [f"- ⚠️ {w}" for w in warn]
        tags = _tag_rows(r.baseline_test, r.best_test)
        if tags:
            out += ["", "| tag | cases | before | after |", "|---|---|---|---|", *tags]
        rows = _cluster_delta(r.baseline_test, r.best_test)
        if rows:
            out += [
                "",
                "### Failure types (test)",
                "",
                "| failure | before | after |",
                "|---|---|---|",
                *rows,
            ]
        for name, (gb, gc) in r.guards.items():
            out += [
                "",
                f"### Guard: {md_text(name, 80)}",
                "",
                f"- before: {_rate(gb)}",
                f"- after: {_rate(gc)}",
            ]
    if r.history:
        out += [
            "",
            "## Search",
            "",
            "| # | origin | change | train | val | status |",
            "|---|---|---|---|---|---|",
        ]
    for i, e in enumerate(r.history):
        change = ", ".join(f"{k}" for k in diff(r.base_config, e.config))
        if e.candidate.code:
            files = (e.candidate.meta.get("code") or {}).get("files") or []
            change = ", ".join(x for x in (f"code {e.candidate.code[:12]} ({', '.join(files)})", change) if x)
        change = change or "(base)"
        if e.candidate.origin == "simplify":  # what the step tried, not what is left
            change = e.candidate.rationale
        status = "pruned" if e.pruned else ("**best**" if e.key == r.best_key else "")
        if not status and e.candidate.meta.get("simplify"):
            status = e.candidate.meta["simplify"]  # "needed" (kept the change) or "not needed"
        elif not status and e.vs_parent_val and e.vs_parent_val["delta"] <= 0:
            status = "train only"
        out.append(
            f"| {i} | {md_text(e.candidate.origin, 40)} | {_fmt(change, 50)} | {_mean_or_dash(e.result)} | "
            f"{_mean_or_dash(e.val)} | {status} |"
        )
    out += _fewshot_search(r)
    out += [
        "",
        f"{len(r.train_ids)} train / {len(r.val_ids)} val / {len(r.test_ids)} test cases · "
        f"test fingerprint `{r.fingerprint}` · {r.elapsed_s / 60:.1f} min",
    ]
    out += [f"- {line}" for line in r.split_summary[1:]]
    if r.cost:
        c = r.cost
        saved = 1 - c["runs"] / c["exhaustive_runs"] if c["exhaustive_runs"] else 0.0
        out += [
            "",
            "## Cost",
            "",
            f"- runs: {c['runs']} of {c['exhaustive_runs']} an exhaustive search would make ({saved:.0%} saved by "
            f"stopping clear losers and winners early, skipping {c['settled_skipped']} settled training runs, "
            "and reusing cached results)",
        ]
        if "charged" in c:
            cap = f" of {c['max_runs']}" if c.get("max_runs") else ""
            out.append(
                f"- budget: {c['charged']}{cap} runs charged ({c['runs']} made now, {c['cached']} reused from "
                "the cache; cached runs count against --max-runs too, so the search does not depend on "
                "what the cache held)"
            )
        spent = c.get("by_proposer") or {}
        if spent:
            parts = []
            for who, phases in spent.items():
                total = sum(phases.values())
                detail = ", ".join(f"{k} {v}" for k, v in phases.items()) if len(phases) > 1 else ""
                parts.append(f"{who} {total}" + (f" ({detail})" if detail else ""))
            out.append("- runs charged by proposer: " + "; ".join(parts))
        if c["judged"] or c["verdicts_reused"]:
            out.append(
                f"- judge calls: {c['judged']}; {c['verdicts_reused']} verdicts reused for outputs already judged"
            )
        if c.get("timing"):
            from fiden.evals.timing import lines

            out += ["", "## Time", ""] + [f"- {line}" for line in lines(c["timing"])]
    return "\n".join(out) + "\n"


def comparison(r: OptimizationReport):
    """The gate's baseline vs candidate comparison (`fiden.compare`), from the test runs it judged."""
    if r.gate is None:
        return None
    from fiden.compare import build
    from fiden.sinks.records import run_row

    runs = {side: [run_row(t) for t in res.traces] for side, res in (("baseline", r.baseline_test),
                                                                     ("candidate", r.best_test)) if res is not None}  # fmt: skip
    changed = diff(r.base_config, r.best_config)
    record = {"project": r.project, "runs": runs, "change": {k: b for k, (_, b) in changed.items()},
              "base_values": {k: a for k, (a, _) in changed.items()}, "fingerprint": r.fingerprint}  # fmt: skip
    gate = r.gate.to_dict()
    if r.gate.early is not None:
        gate["early_stop"] = r.gate.early.to_dict()
    return build(gate, record, project=r.project)


def write_outputs(r: OptimizationReport, outdir: str | Path, gate_run=None) -> dict[str, Path]:
    """report.md, config.json, run.json (and report.html); with the final gate's `gate_run`
    (`Optimizer.gate_run`), gate.json as `fiden gate --out` writes it, so a gate without a verdict can
    be continued on added evidence (`fiden gate --continue DIR`)."""
    from fiden.graph import fingerprint_of
    from fiden.provenance import output_dir

    outdir = output_dir(outdir)
    paths = {"report": outdir / "report.md", "config": outdir / "config.json", "run": outdir / "run.json"}
    if gate_run is not None:
        paths["gate"] = outdir / "gate.json"
        paths["gate"].write_text(json.dumps(gate_run.report(), indent=2, default=str))
    paths["report"].write_text(render_report(r))
    comp = comparison(r)
    if comp is not None:  # local: it holds each test case's input and outputs
        from fiden.compare.html import render

        paths["html"] = outdir / "report.html"
        paths["html"].write_text(render(comp))
    paths["config"].write_text(json.dumps(r.best_config, indent=2) + "\n")
    if r.best_code:  # the code winner's diff from its base commit, and how to gate it again
        paths["patch"] = outdir / "code.patch"
        paths["patch"].write_text(r.best_code.get("patch") or "")
        paths["code"] = outdir / "code.json"
        code = {k: v for k, v in r.best_code.items() if k != "patch"}
        paths["code"].write_text(json.dumps({**code, "gate": gate_command(code, str(paths["config"]))},
                                            indent=2, default=str) + "\n")  # fmt: skip
    paths["run"].write_text(
        json.dumps(
            {
                "project": r.project,
                "accepted": bool(r.gate and r.gate.accepted),
                "gate": r.gate.to_dict() if r.gate else None,
                "base_config": r.base_config,
                "best_config": r.best_config,
                # a code winner: its commit, ref, base commit and files (the diff is code.patch)
                "best_code": {k: v for k, v in r.best_code.items() if k != "patch"} if r.best_code else None,
                "train_ids": r.train_ids,
                "val_ids": r.val_ids,
                "test_ids": r.test_ids,
                "splits": r.split_summary,
                "fingerprint": r.fingerprint,
                # the system graph's topology in the base config's runs (fiden.graph)
                "graph": fingerprint_of([t for e in r.history[:1] for t in e.result.traces]),
                "power": r.power.to_dict() if r.power is not None else None,
                "stopped": r.stopped,
                "cost": r.cost,  # cost["by_proposer"]: agent runs per proposer and phase
                "proposers": r.proposers,
                # sentences the change adds that name something checkable (fiden.ship.claims)
                "claims": [c.to_dict() for c in new_claims(r.base_config, r.best_config)]
                if r.improved
                else [],
                "history": [
                    {
                        "origin": e.candidate.origin,  # the proposer that produced it
                        "rationale": e.candidate.rationale,
                        "meta": e.candidate.meta,
                        "config": e.config,
                        "code": e.candidate.code,
                        "train_score": e.result.mean,
                        "val_score": e.val.mean if e.val is not None else None,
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


def commit_branch(repo: str | Path, branch: str, files: dict[str, str], message: str,
                  parent: str | None = None) -> str:  # fmt: skip
    """Commit `files` (repo-relative path -> content) on top of HEAD (or `parent`: a code change's
    commit) as a new local branch, and return the commit. Never pushes.

    The working tree, the index and HEAD are never touched: the commit is built with git plumbing
    (`hash-object`, a temporary index, `write-tree`, `commit-tree`) and the branch is created last,
    in one step that fails if it already exists. So it works on a detached HEAD (a CI checkout), never
    sweeps uncommitted work into the commit, and a failure at any point (no identity, a bad path)
    leaves nothing behind but unreferenced objects git collects itself. No hooks run: nothing is
    checked out to run them on."""
    import os
    import tempfile

    repo = Path(repo)

    def git(*args: str, input: str | None = None, env: dict | None = None) -> str:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, input=input,  # noqa: S603, S607 - argument list, no shell; the program is fiden's own choice; git/claude from PATH, as the user's shell finds them
                             env={**os.environ, **(env or {})})  # fmt: skip
        if out.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {(out.stderr or out.stdout).strip()[:500]}")
        return out.stdout.strip()

    ref = f"refs/heads/{branch}"
    git("check-ref-format", ref)
    probe = ["git", "rev-parse", "--verify", "--quiet", ref]
    if subprocess.run(probe, cwd=repo, capture_output=True).returncode == 0:  # noqa: S603 - no shell
        raise RuntimeError(f"branch {branch} already exists in {repo}")
    head = git("rev-parse", "--verify", f"{parent or 'HEAD'}^{{commit}}")
    top = Path(git("rev-parse", "--show-toplevel")).resolve()
    with tempfile.TemporaryDirectory(prefix="fiden-index-") as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        git("read-tree", head, env=env)
        for rel, content in files.items():
            path = (repo / rel).resolve()
            if not path.is_relative_to(top):
                raise RuntimeError(f"{rel} is outside the repository {top}")
            name = path.relative_to(top).as_posix()
            blob = git("hash-object", "-w", "--stdin", f"--path={name}", input=content)
            mode = (git("ls-tree", head, "--", name).split(" ", 1) or [""])[0]
            git("update-index", "--add", "--cacheinfo", f"{mode if mode in ('100644', '100755') else '100644'},{blob},{name}",
                env=env)  # fmt: skip
        tree = git("write-tree", env=env)
    commit = git("commit-tree", tree, "-p", head, "-F", "-", input=message)
    git("update-ref", "-m", "fiden: commit_branch", ref, commit, "")  # "": only if it does not exist yet
    return commit
