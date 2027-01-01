"""`fiden mcp`."""

from __future__ import annotations

import os


def cmd_mcp(a) -> int:
    """fiden's tools over MCP, for coding agents: stdio for a local agent, or streamable HTTP."""
    try:
        from fiden.mcp import serve
    except ImportError as exc:
        if (exc.name or "").split(".")[0] not in ("mcp", "pydantic"):
            raise
        from fiden.onboard.install import install_command

        raise SystemExit(f"fiden mcp needs the MCP SDK: {install_command('mcp')}") from None
    token = os.environ.get(a.token_env) if a.token_env else None
    if a.token_env and not token:
        raise SystemExit(f"fiden mcp: ${a.token_env} is not set")
    try:
        serve(a.settings, a.transport, a.host, a.port, token=token)
    except ValueError as exc:
        raise SystemExit(f"fiden mcp: {exc}") from None
    return 0


def register(sub) -> None:
    p = sub.add_parser("mcp", help="serve fiden's tools to coding agents over MCP (needs fiden[mcp])")
    p.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="stdio (default: for a local client) or streamable-http",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="streamable-http only; an address other than loopback needs --token-env")  # fmt: skip
    p.add_argument("--token-env", metavar="NAME",
                   help="streamable-http: the environment variable holding a bearer token every request must send")  # fmt: skip
    p.add_argument("--port", type=int, default=8000, help="streamable-http only")
    p.set_defaults(fn=cmd_mcp)
