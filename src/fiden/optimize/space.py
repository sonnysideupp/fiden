"""What the optimizer may change. Everything a fix can touch is a declared parameter of the agent's
config: discrete knobs (retrieval depth, retry budget, which model a component uses) and text fields
(an instruction block, a tool description). A candidate outside the space is rejected, which is what
keeps the optimizer from "fixing" the agent by editing its tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Param:
    name: str
    choices: list | None = None  # discrete values; None for a free-text param
    text: bool = False
    describe: str = ""
    component: str | None = None  # the component this configures (shown in reports)
    model: bool = False  # this choice is which model a component runs on
    max_chars: int = 8000  # text params only
    # few-shot demos may be appended to this text param: True, False, or None to let the proposer decide
    # (by default only for instruction-length text; a short `role` or name field gets none)
    demos: bool | None = None

    def check(self, value: Any) -> None:
        if self.text:
            if not isinstance(value, str):
                raise ValueError(f"{self.name}: expected text, got {type(value).__name__}")
            if len(value) > self.max_chars:
                raise ValueError(f"{self.name}: {len(value)} chars exceeds {self.max_chars}")
        elif self.choices is not None and value not in self.choices:
            raise ValueError(f"{self.name}: {value!r} not in {self.choices}")


@dataclass
class SearchSpace:
    params: list[Param] = field(default_factory=list)

    def __post_init__(self):
        names = [p.name for p in self.params]
        if len(names) != len(set(names)):
            raise ValueError("duplicate parameter names")

    def __getitem__(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def validate(self, config: dict, base: dict) -> None:
        """A candidate may only differ from the base config in declared parameters, with legal values."""
        for key in set(config) | set(base):
            if config.get(key) == base.get(key):
                continue
            if key not in self.names:
                declared = ", ".join(self.names) if self.names else "none"
                kind = "text=True" if isinstance(base.get(key, config.get(key)), str) else "choices=[...]"
                raise ValueError(
                    f"{key!r} is not an optimizable parameter (the project's space declares {declared}): "
                    f"to let a candidate change it, add fd.Param({key!r}, {kind}) to the Project's "
                    "space=fd.SearchSpace([...])"
                )
            self[key].check(config[key])

    def describe(self) -> str:
        lines = []
        for p in self.params:
            kind = f"text, at most {p.max_chars} chars" if p.text else f"one of {p.choices}"
            lines.append(f"- {p.name} ({kind})" + (f": {p.describe}" if p.describe else ""))
        return "\n".join(lines)


def config_key(config: dict) -> str:
    from fiden.provenance import config_json

    return hashlib.sha256(config_json(config).encode()).hexdigest()[:12]


def diff(base: dict, config: dict) -> dict[str, tuple[Any, Any]]:
    return {
        k: (base.get(k), config.get(k))
        for k in sorted(set(base) | set(config))
        if base.get(k) != config.get(k)
    }
