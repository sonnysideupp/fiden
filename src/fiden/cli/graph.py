"""`fiden graph`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fiden import history
from fiden.cli._common import _path, _project, _settings, existing_file, read_json
from fiden.cluster import cluster_failures
from fiden.tracing.store import TraceStore


def _graph_input(path: str, a=None):
    """(system graph, its traces) from a traces file, or (graph, None) from one saved with `fiden graph
    --format json`. With --config, only the runs whose config has those values."""
    from fiden.graph import SystemGraph
    from fiden.tracing.codec import plain

    file = Path(path)
    if not file.exists():
        raise SystemExit(f"fiden: {path}: no such file")
    with file.open("rb") as f:
        head = f.read(4096)
    if head.lstrip()[:1] == b"{" and b'"fingerprint"' in head and b'"nodes"' in file.read_bytes()[:200_000]:
        try:
            d = json.loads(file.read_text())
            if isinstance(d, dict) and "nodes" in d and "edges" in d:
                return SystemGraph.from_dict(d), None
        except json.JSONDecodeError:
            pass  # a traces file after all
    traces = TraceStore(file).load()
    if a is not None and getattr(a, "config", None):
        want = read_json(a.config, "--config")
        traces = [
            t for t in traces if all(plain(t.meta.get("config") or {}).get(k) == v for k, v in want.items())
        ]
    return SystemGraph.from_traces(traces), traces


def cmd_graph(a) -> int:
    from fiden.graph import render_diff

    if a.diff:
        (ga, _), (gb, _) = (_graph_input(x, a) for x in a.diff)
        d = ga.diff(gb)
        print(json.dumps(d, indent=1) if a.format == "json" else render_diff(d))
        return 0
    st = _settings(a)
    path = _path(a.traces, st.traces, "traces file")
    g, traces = _graph_input(str(path), a)
    if not g.nodes:
        raise SystemExit(f"fiden: no component calls in {path}")
    project = None
    if a.project or st.project:
        try:
            project = _project(a)
        except (SystemExit, Exception) as exc:  # the graph needs no project; it only adds what is tunable
            print(
                f"[fiden] project not loaded ({exc}): no parameters or accepted changes shown",
                file=sys.stderr,
            )
    if project is not None:
        g.attach_project(project)
        g.attach_changes(history.load(project.workdir), project)
    b = None
    if a.blame:
        from fiden.blame import Blame

        b = Blame.load(a.blame)
        g.attach_blame(b)
    if traces is not None:
        g.attach_clusters(cluster_failures(traces, blame=b))
    if a.format == "json":
        text = json.dumps(g.to_dict(), indent=1, default=str)
    elif a.format == "mermaid":
        text = g.mermaid()
    else:
        text = g.render()
        if a.clusters:  # the failure types about one component; every failing run goes through the root
            about = [(n, c) for n in g.ordered() for c in n.clusters if c.get("about")]
            text += (
                "\nfailure types about one component (its error signature, or its swap fixed most of them):"
            )
            for n, c in about:
                text += f"\n  {n.id}: {c['runs']} of {c['size']} runs  {c['label'][:90]}  [{c['about']}]"
            if not about:
                text += "\n  none" + ("" if a.blame else " (judged failures need --blame to be attributed)")
    if a.out:
        Path(a.out).write_text(text + "\n")
        print(f"graph: {a.out} (fingerprint {g.fingerprint()})")
    else:
        print(text)
    return 0


def register(sub) -> None:
    p = sub.add_parser("graph", help="the system graph: components, calls and data flow, from traces")
    p.add_argument(
        "traces", nargs="?", help="recorded runs (default: `traces` in fiden.toml), or a saved graph"
    )
    p.add_argument(
        "--project",
        dest="project",
        help="PROJECT: show which parameters tune each node, and accepted changes",
    )
    p.add_argument(
        "--blame",
        metavar="FILE",
        type=existing_file,
        help="a blame.json: each component's blame share and CI",
    )
    p.add_argument(
        "--config",
        metavar="FILE",
        type=existing_file,
        help="only runs whose config has these values (a config.json)",
    )
    p.add_argument(
        "--format",
        choices=["text", "json", "mermaid"],
        default="text",
        help="text (default), json, or mermaid for a diagram",
    )
    p.add_argument(
        "--clusters", action="store_true", help="text: also list the failure types through each node"
    )
    p.add_argument("--diff", nargs=2, metavar=("A", "B"),
                   help="compare two graphs (traces files or saved graphs): two configs or code versions")  # fmt: skip
    p.add_argument("--out", help="write here instead of printing")
    p.set_defaults(fn=cmd_graph)
