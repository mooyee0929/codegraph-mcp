"""MCP tools for graph insights: hubs, bridges, gaps, surprises, questions, large code."""

from __future__ import annotations

from dataclasses import asdict

from mcp.server.mcpserver import MCPServer

from codegraph.analysis.centrality import DEFAULT_MAX_SOURCES, bridge_nodes, hub_nodes
from codegraph.analysis.common import SYMBOL_KINDS
from codegraph.analysis.insights import (
    knowledge_gaps,
    large_functions,
    suggested_questions,
    surprising_connections,
)
from codegraph.analysis.present import flows_of, snapshot
from codegraph.models import NodeKind
from codegraph.tools import ToolContext, fail, tool


def register(server: MCPServer[None], ctx: ToolContext) -> None:
    @tool(server)
    def get_hub_nodes(top: int = 10, kinds: list[NodeKind] | None = None) -> object:
        """Most connected production symbols (fan-in excludes tests). kinds defaults to
        class, function, method."""
        wanted = tuple(kinds) if kinds else SYMBOL_KINDS
        with ctx.open_store() as store:
            snap = snapshot(store)
        return hub_nodes(snap.view, top=top, kinds=wanted, membership=snap.report.membership)

    @tool(server)
    def get_bridge_nodes(top: int = 10, max_sources: int = DEFAULT_MAX_SOURCES) -> object:
        """Chokepoints by betweenness centrality; sampled deterministically above
        max_sources nodes."""
        if max_sources < 1:
            fail("max_sources must be at least 1")
        with ctx.open_store() as store:
            snap = snapshot(store)
        return bridge_nodes(
            snap.view, top=top, max_sources=max_sources, membership=snap.report.membership
        )

    @tool(server)
    def get_knowledge_gaps(limit: int = 20) -> object:
        """Untested hubs, isolated code, tiny communities, undocumented modules and files
        full of unresolved calls."""
        with ctx.open_store() as store:
            snap = snapshot(store)
        gaps = knowledge_gaps(snap.view, snap.report, limit=limit)
        return {"total": gaps.total, **asdict(gaps)}

    @tool(server)
    def get_surprising_connections(top: int = 15) -> object:
        """Edges between weakly coupled communities or distant packages, most
        unexpected first."""
        with ctx.open_store() as store:
            snap = snapshot(store)
        return surprising_connections(snap.view, snap.report, top=top)

    @tool(server)
    def get_suggested_questions(limit: int = 15) -> object:
        """Review questions generated from bridges, untested hubs, critical flows,
        surprising couplings and knowledge gaps."""
        with ctx.open_store() as store:
            snap = snapshot(store)
            flows = flows_of(store, ctx.root, snap)
        membership = snap.report.membership
        questions = suggested_questions(
            snap.view,
            snap.report,
            hubs=hub_nodes(snap.view, top=5, membership=membership),
            bridges=bridge_nodes(snap.view, top=3, membership=membership),
            flows=flows,
            gaps=knowledge_gaps(snap.view, snap.report),
            surprises=surprising_connections(snap.view, snap.report, top=3),
            limit=limit,
        )
        return questions

    @tool(server)
    def find_large_functions(
        min_lines: int = 50,
        kinds: list[NodeKind] | None = None,
        path: str | None = None,
        language: str | None = None,
        include_tests: bool = False,
        limit: int = 30,
    ) -> object:
        """Definitions spanning at least min_lines lines. kinds defaults to function and
        method; path is a prefix or a glob."""
        if min_lines < 1:
            fail("min_lines must be at least 1")
        wanted: tuple[NodeKind, ...] = tuple(kinds) if kinds else ("function", "method")
        with ctx.open_store() as store:
            nodes = store.all_nodes(kinds=wanted)
        return large_functions(
            nodes,
            min_lines=min_lines,
            kinds=wanted,
            path=path,
            language=language,
            include_tests=include_tests,
            limit=limit,
        )
