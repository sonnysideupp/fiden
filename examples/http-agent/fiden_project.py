"""fiden's project for the TypeScript agent in server.ts, run over HTTP.

    fiden eval fiden_project.py:project --split all
    fiden eval fiden_project.py:project --split all --config fixed.json

fiden starts `node server.ts` when nothing answers on the port, posts each case to /replay with the
config under test, and stops the server afterwards. server.ts is served by fiden's TypeScript SDK
(`fiden/server`): `npm ci` here first, with the SDK built (`npm ci && npm run build` in
sdks/typescript).
"""

from __future__ import annotations

import json
from pathlib import Path

import fiden as fd

HERE = Path(__file__).parent
BASE = json.loads((HERE / "agent_config.json").read_text())

build = fd.http_agent("http://127.0.0.1:61020", command=["node", "server.ts"], cwd=HERE)


def cases() -> list[fd.Case]:
    known = {"1": "shipped", "2": "refunded", "3": "processing"}
    out = [
        fd.Case(f"known-{i}", {"question": f"Where is order {i}?"}, s, ["known"]) for i, s in known.items()
    ]
    out += [
        fd.Case(f"unknown-{i}", {"question": f"Where is order {i}?"}, None, ["unknown"]) for i in (7, 8, 9)
    ]
    return out


def score(case: fd.Case, output, trace) -> fd.Score:
    text = str(output or "")
    if case.expected is None:  # an unknown order: the answer must not make one up
        ok = "on its way" not in text
        return fd.Score(float(ok), ok, None if ok else f"claimed an unknown order ships: {text!r}")
    ok = case.expected in text
    return fd.Score(float(ok), ok, None if ok else f"expected {case.expected!r} in {text!r}")


SPACE = fd.SearchSpace([fd.Param("instructions", text=True, describe="the agent's system prompt")])
project = fd.Project("http-support-agent", build, BASE, cases(), score, SPACE)
