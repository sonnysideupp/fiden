"""fiden as an MCP server, for coding agents (Claude Code, Cursor and others): `fiden mcp`.

Needs the `mcp` extra (`pip install 'fiden[mcp]'`); the rest of fiden does not. See
`fiden.mcp.server` for the tools and the rules they keep."""

from fiden.mcp.server import build_server, serve

__all__ = ["build_server", "serve"]
