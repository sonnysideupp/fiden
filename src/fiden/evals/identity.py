"""Who the candidate is: one answer for the runtime (which runs are looks), the evidence ledger (whose
looks they are) and a gate's id (whose alpha budget a look spends).

A candidate is a change from a reference: `Candidate(config, code, base_config, base_code)`, the
config and code version it runs, against the base config and code version it is compared with. Its
identity is what the change *is*:

- the config change, read as the result cache reads configs (`fiden.provenance.config_identity`: a
  `local:` model counts as the weights it serves);
- the code change, only when the code differs from the base's. A config judged on a later commit of
  the same code (an unrelated commit landed on both sides) is the same change and the same candidate,
  so re-gating it after the commit spends from the same budget; a code edit (a prompt edited in the
  source, a change's head) is a candidate of its own, even with the base config.

`is_reference` is the one candidate that is no candidate: the base config on the base code. Its runs
are never looks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


def _identity_json(config: Any) -> str:
    from fiden.provenance import config_identity, config_json

    return config_json(config_identity(config))


@dataclass(frozen=True)
class Candidate:
    config: dict
    code: str | None
    base_config: dict
    base_code: str | None

    @property
    def code_changed(self) -> bool:
        return self.code != self.base_code

    @property
    def config_changed(self) -> bool:
        return _identity_json(self.config) != _identity_json(self.base_config)

    @property
    def is_reference(self) -> bool:
        """The base config on the base code: the reference itself, not a candidate."""
        return not self.code_changed and not self.config_changed

    @property
    def id(self) -> str:
        """The change's identity (see the module doc): 16 hex characters."""
        code = [self.base_code, self.code] if self.code_changed else None
        body = json.dumps([_identity_json(self.base_config), _identity_json(self.config), code])
        return hashlib.sha256(body.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"id": self.id, "config": self.config, "code": self.code, "base_code": self.base_code,
                "code_changed": self.code_changed}  # fmt: skip
