"""Helpers for calling MCP tools in tests the way an agent sees the result."""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


def text_of(result: object) -> str:
    blocks = getattr(result, "content", None)
    assert isinstance(blocks, list), f"unexpected tool result: {result!r}"
    return "".join(str(getattr(block, "text", "")) for block in blocks)


async def call_json(server: MCPServer[None], name: str, args: dict[str, object]) -> object:
    """The parsed JSON a successful call returns, or ``{"error": message}`` when the tool
    failed (which a client receives as ``isError: true``)."""
    try:
        result = await server.call_tool(name, args)
    except ToolError as exc:
        return {"error": str(exc)}
    payload: object = json.loads(text_of(result))
    return payload
