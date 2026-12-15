"""MCP tools for walking the graph: traversal trees, call chains and minimal context."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from codegraph.analysis.context import minimal_context
from codegraph.analysis.navigation import (
    MAX_TRACE_DEPTH,
    Direction,
    Mode,
    TraceDirection,
    trace_paths,
    traverse,
)
from codegraph.graph import GraphView
from codegraph.models import EdgeKind
from codegraph.tools import ToolContext, fail, resolve, tool

MAX_TRAVERSE_DEPTH = 10


def register(server: MCPServer[None], ctx: ToolContext) -> None:
    @tool(server)
    def traverse_graph(
        start: str,
        edge_kinds: list[EdgeKind] | None = None,
        direction: Direction = "out",
        depth: int = 3,
        mode: Mode = "bfs",
        max_nodes: int = 200,
    ) -> object:
        """Spanning tree from a symbol over chosen edge kinds (default: all present).
        direction: out, in, both; mode: bfs or dfs."""
        if not 1 <= depth <= MAX_TRAVERSE_DEPTH:
            fail(f"depth must be between 1 and {MAX_TRAVERSE_DEPTH}")
        with ctx.open_store() as store:
            node = resolve(store, start)
            view = GraphView.load(store)
        result = traverse(
            view,
            node.qname,
            edge_kinds=tuple(edge_kinds) if edge_kinds is not None else None,
            direction=direction,
            depth=depth,
            mode=mode,
            max_nodes=max_nodes,
        )
        return result

    @tool(server)
    def trace_path(
        target: str,
        to: str | None = None,
        direction: TraceDirection = "both",
        depth: int = 3,
        max_paths: int = 50,
        include_tests: bool = False,
    ) -> object:
        """Inbound and/or outbound call chains of a symbol (depth 1-5), callers ranked
        by hop risk, and the shortest path to `to` when given."""
        if not 1 <= depth <= MAX_TRACE_DEPTH:
            fail(f"depth must be between 1 and {MAX_TRACE_DEPTH}")
        with ctx.open_store() as store:
            node = resolve(store, target)
            other = resolve(store, to) if to is not None else None
            view = GraphView.load(store)
        result = trace_paths(
            view,
            node.qname,
            direction=direction,
            depth=depth,
            max_paths=max_paths,
            include_tests=include_tests,
            to=other.qname if other is not None else None,
        )
        return result

    @tool(server)
    def get_minimal_context(
        target: str | None = None, task: str | None = None, max_tokens: int = 800
    ) -> object:
        """Token-bounded starting bundle for a symbol or a free-text task: signature,
        callers, callees, tests, community, flows and the tools to call next."""
        if not target and not task:
            fail("give a target, a task, or both")
        if max_tokens < 50:
            fail("max_tokens must be at least 50")
        with ctx.open_store() as store:
            if target and not task:
                resolve(store, target)
            bundle = minimal_context(
                store, ctx.root, target=target, task=task, max_tokens=max_tokens
            )
        if bundle is None:
            fail(f"nothing in the graph matches the task {task!r}")
        return bundle
