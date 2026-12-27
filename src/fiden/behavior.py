"""The agent's intended behavior, written once by people, read by every model fiden asks.

`BEHAVIOR.md` next to `fiden.toml` (or the file `behavior = "docs/agent.md"` names) says what the
agent should and should not do: its scope, its rules, what a good answer looks like, what it must
never do. It reaches:

- the judge: `llm_judge(...)` with no `policy=` uses it as the policy (so it is part of the judge's
  version and of the gate's fingerprint: editing it invalidates cached verdicts);
- the failure labeler (`fiden clusters --llm`), to name failures against what was intended;
- the test drafter (`fiden tests draft`, the loop), after the draft brief;
- the reflective, GEPA and few-shot proposers, so edits move the agent toward the stated behavior.

Without the file nothing changes. `policy=""` keeps a judge from reading it."""

from __future__ import annotations

from pathlib import Path

FILENAME = "BEHAVIOR.md"
MAX_CHARS = 12_000  # a page or two: it goes into every judge and proposer prompt


def find(start: str | Path | None = None, settings=None) -> Path | None:
    """The intended-behavior file: the one fiden.toml names, else BEHAVIOR.md beside fiden.toml (or
    in the current directory when there is none)."""
    from fiden import settings as settings_mod

    if settings is None:
        try:
            settings = settings_mod.load(start)
        except (ValueError, OSError):  # a broken fiden.toml is reported by the command that needs it
            return None
    if settings.behavior is not None:
        if not settings.behavior.is_file():
            raise FileNotFoundError(f"fiden.toml names behavior = {settings.behavior}, which does not exist")
        return settings.behavior
    path = Path(settings.root) / FILENAME
    return path if path.is_file() else None


def text(start: str | Path | None = None, settings=None) -> str | None:
    """The file's text (cut to MAX_CHARS), or None when there is none."""
    path = find(start, settings)
    if path is None:
        return None
    body = path.read_text().strip()
    if len(body) > MAX_CHARS:
        body = body[:MAX_CHARS] + "\n[... cut: BEHAVIOR.md is longer than fiden reads]"
    return body or None


def section(behavior: str | None, title: str = "Intended behavior") -> str:
    """A prompt section, or "" when there is no behavior."""
    return f"## {title} (written by the agent's owners)\n{behavior.strip()}\n\n" if behavior else ""


def with_brief(brief: str | None, behavior: str | None) -> str | None:
    """A drafting brief with the intended behavior after it."""
    if not behavior:
        return brief
    return (
        f"{brief.strip()}\n\nIntended behavior:\n{behavior}" if brief else f"Intended behavior:\n{behavior}"
    )
