"""What a gate says about a change that swaps in a local or fine-tuned model: which model, what it
was trained on, a check that none of that is a case the gate judges on, and what serving it cost
(calls, tokens, generation speed; zero API dollars)."""

from __future__ import annotations

from typing import Any

from fiden.evals.gate import Check
from fiden.train.local import is_local, load_model, resolve

UNSEEN = (
    "fiden can't see the weights behind a server URL, so its runs are never cached and every one "
    "counts as fresh evidence"
)


def unseen_note(models: list[dict]) -> str | None:
    """One line for a gate whose change names a local model by its server's URL, else None."""
    specs = [m["spec"] for m in models if m.get("cached") is False]
    if not specs:
        return None
    return (
        f"{', '.join(specs)}: {UNSEEN}; register the model (fiden train register) to key runs on its weights"
    )


def models_in(change: dict, where=None) -> list[dict]:
    """One record per config value in `change` that is a `local:` model."""
    out = []
    for param, value in sorted(change.items()):
        if not is_local(value):
            continue
        row: dict[str, Any] = {"param": param, "spec": value}
        if "://" in value:  # a server started by hand: nothing known about its weights
            name = value[len("local:") :].partition("@")[0]
            try:
                base = load_model(name, where).base_model
            except (ValueError, OSError):
                base = "an unregistered model"
            row.update(name=name, base_model=base, cached=False)
            out.append(row)
            continue
        try:
            m = resolve(value, where)
        except ValueError as exc:
            row["error"] = str(exc)
            out.append(row)
            continue
        row.update(name=m.name, base_model=m.base_model, adapter=m.adapter_path, digest=m.digest,
                   backend=m.backend, serve=m.serve)  # fmt: skip
        if m.training:
            row["training"] = m.training
        out.append(row)
    return out


def _held_out(project) -> tuple[set[str], set[str]]:
    """Case ids (and the cases they come from) and groups the gate judges on or selected with."""
    s = project.splits()
    held = [*s.val, *s.test, *(c for g in project.guards for c in g.cases)]
    ids = {c.id for c in held} | {c.meta.get("source_case") for c in held}
    return ids - {None}, {c.group for c in held}


TRUST_FLAG = "--trust-unverified-model"


def held_out_check(models: list[dict], project, trust_unverified: bool = False) -> Check | None:
    """Fails when a model in the change was trained on a validation or test case (or one of their
    groups), or when its record can't be read. A model served at a URL, or an adapter registered by
    hand (no training record), can't be checked: the check is then UNVERIFIED (the gate can't accept
    the change), or, with `trust_unverified`, TRUSTED (passed, and recorded as trusted rather than
    verified). None when the change holds no local model."""
    if not models:
        return None
    ids, groups = _held_out(project)
    problems, notes, unseen = [], [], []
    for m in models:
        if "error" in m:
            problems.append(f"{m['spec']}: {m['error']}")
            continue
        if m.get("cached") is False:
            unseen.append((f"{m['spec']}: served at a URL, so its training data can't be checked",
                           "register the model (fiden train register NAME --base MODEL [--adapter DIR]) "
                           "so fiden can check it"))  # fmt: skip
            m["verified"], m["trusted"] = False, trust_unverified
            continue
        data = (m.get("training") or {}).get("data")
        if not data and m.get("adapter"):  # registered by hand: trained somewhere, on who knows what
            unseen.append((f"{m['spec']}: an adapter with no training record, so what it was trained on "
                           "can't be checked", "train it with fiden train run, which records its data"))  # fmt: skip
            m["verified"], m["trusted"] = False, trust_unverified
            continue
        if not data:
            notes.append(f"{m['spec']}: no training record (a base model)")
            continue
        trained = set(data.get("cases", [])) | set(data.get("source_cases", []))
        leaked = sorted(trained & ids)
        shared = sorted(set(data.get("groups", [])) & groups)
        if leaked or shared:
            what = ", ".join(leaked[:5]) or "groups " + ", ".join(shared[:5])
            problems.append(f"{m['spec']} was trained on held-out cases: {what}")
        else:
            rows = data.get("rows", {})
            notes.append(
                f"{m['spec']}: {rows.get('train', 0) + rows.get('valid', 0)} rows from "
                f"{len(data.get('cases', []))} train-split calls ({len(data.get('source_cases', []))} cases), "
                f"split {data.get('split_fingerprint')}; none is a validation or test case"
            )
    name = "training data held out"
    if problems:
        return Check(name, False, "; ".join(problems))
    if unseen:
        if trust_unverified:
            detail = f"{'; '.join(what for what, _ in unseen)}; trusted, not verified ({TRUST_FLAG})"
            return Check(name, True, "; ".join([detail, *notes]), status="trusted")
        detail = "; ".join(f"{what}; {advice}" for what, advice in unseen)
        detail += f", or pass {TRUST_FLAG} to accept it anyway"
        return Check(name, False, "; ".join([detail, *notes]), status="unverified")
    return Check(name, True, "; ".join(notes))


def describe(m: dict) -> str:
    """'qa_model = local:x@ab12: mlx-community/Qwen3-8B-4bit + LoRA (mlx, rank 8, 300 steps, 41 min,
    peak 14.2 GB) on 73 rows from 46 train calls; teacher qa_model=sonnet (41 rows)'."""
    if "error" in m:
        return f"{m['param']} = {m['spec']}: {m['error']}"
    head = f"{m['param']} = {m['spec']}: {m.get('base_model')}"
    if m.get("cached") is False:
        trust = "; trusted, not verified" if m.get("trusted") else ""
        return f"{head} (served at a URL: {UNSEEN}{trust})"
    t = m.get("training")
    if not t:
        return head + (" (no adapter)" if not m.get("adapter") else " + adapter")
    job, met, data = t.get("job", {}), t.get("metrics", {}), t.get("data", {})
    mins = f"{met['seconds'] / 60:.0f} min" if met.get("seconds") else "?"
    peak = f", peak {met['peak_memory_gb']} GB" if met.get("peak_memory_gb") else ""
    rows = data.get("rows", {})
    teacher = data.get("teacher") or {}
    tconf = ", ".join(f"{k}={v}" for k, v in (teacher.get("config") or {}).items())
    origin = ", ".join(f"{k} {v}" for k, v in (data.get("by_origin") or {}).items())
    return (
        f"{head} + LoRA ({m.get('backend')}, rank {job.get('rank')}, {met.get('steps')} steps, {mins}{peak}) "
        f"on {rows.get('train', 0)} + {rows.get('valid', 0)} rows ({origin}) from "
        f"{len(data.get('cases', []))} train calls"
        + (f"; teacher {tconf}" if tconf else "")
        + f"; data manifest split {data.get('split_fingerprint')}"
    )


def local_usage(traces) -> dict[str, dict]:
    """Per local model: calls, tokens and generation time over these runs (from
    `trace.meta["local_models"]`), with tokens per second and seconds per call."""
    out: dict[str, dict] = {}
    for t in traces:
        for spec, row in ((t.meta or {}).get("local_models") or {}).items():
            acc = out.setdefault(
                spec, {"runs": 0, "calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
            )
            acc["runs"] += 1
            for k in ("calls", "input_tokens", "output_tokens", "seconds"):
                acc[k] += row.get(k, 0)
    for acc in out.values():
        secs = acc["seconds"]
        acc["output_tokens_per_s"] = round(acc["output_tokens"] / secs, 1) if secs else None
        acc["seconds_per_call"] = round(secs / acc["calls"], 2) if acc["calls"] else None
        acc["seconds"] = round(secs, 1)
        acc["api_usd"] = 0.0
    return out


def usage_line(spec: str, u: dict) -> str:
    return (
        f"{spec}: {u['calls']} calls in {u['runs']} runs, {u['input_tokens']:,} prompt + "
        f"{u['output_tokens']:,} completion tokens, {_or_dash(u.get('output_tokens_per_s'))} tok/s generated, "
        f"{_or_dash(u.get('seconds_per_call'))} s/call; API cost $0.00 (served on this machine)"
    )


def _or_dash(v) -> str:
    return "–" if v is None else f"{v:g}"
