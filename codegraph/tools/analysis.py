"""MCP tools for communities, flows, architecture and change impact.

Insight tools (hubs, bridges, gaps, ...) live in :mod:`codegraph.tools.analysis_insights`
and navigation tools in :mod:`codegraph.tools.analysis_navigation`. All of them read the
tables the communities and flows passes wrote, and compute in memory when those passes
have not run yet.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from mcp.server.mcpserver import MCPServer

from codegraph.analysis.architecture import architecture, change_impact
from codegraph.analysis.communities import find_community
from codegraph.analysis.flows import affected_flows, changed_qnames, find_flow
from codegraph.analysis.present import (
    communities_payload,
    community_detail_payload,
    flow_detail,
    flow_summary,
    flows_of,
    snapshot,
    sort_flows,
)
from codegraph.review import GitError
from codegraph.tools import ToolContext, fail, tool

FlowSort = Literal["criticality", "depth", "node_count", "file_count", "name"]


def register(server: MCPServer[None], ctx: ToolContext) -> None:
    @tool(server)
    def list_communities(min_size: int = 2, limit: int = 30) -> object:
        """Code communities (Louvain over calls, imports, inheritance and derived edges):
        name, size, cohesion, top members, plus the heaviest cross-community boundaries."""
        with ctx.open_store() as store:
            report = snapshot(store).report
        return communities_payload(report, min_size=min_size, limit=limit)

    @tool(server)
    def get_community(community: str, limit: int = 100) -> object:
        """One community by id, name, name fragment or member qname: members and the
        communities it is coupled to."""
        with ctx.open_store() as store:
            snap = snapshot(store)
        found = find_community(snap.report, community)
        if found is None:
            fail(f"no community matches {community!r}")
        return community_detail_payload(snap.view, snap.report, found, limit=limit)

    @tool(server)
    def list_flows(limit: int = 20, sort_by: FlowSort = "criticality") -> object:
        """Execution flows from entry points (routes, scripts, main, framework hooks,
        uncalled roots), most critical first unless sort_by says otherwise."""
        with ctx.open_store() as store:
            flows = flows_of(store, ctx.root, snapshot(store))
        try:
            ordered = sort_flows(flows, sort_by)
        except ValueError as exc:
            fail(str(exc))
        return {"total": len(flows), "flows": [flow_summary(f) for f in ordered[: max(limit, 0)]]}

    @tool(server)
    def get_flow(flow: str) -> object:
        """One flow by id, entry-point qname or name, with every step in BFS order."""
        with ctx.open_store() as store:
            snap = snapshot(store)
            flows = flows_of(store, ctx.root, snap)
        found = find_flow(flows, flow)
        if found is None:
            fail(f"no flow matches {flow!r}")
        return flow_detail(snap.view, found)

    @tool(server)
    def get_affected_flows(base: str | None = None, limit: int = 20) -> object:
        """Flows that pass through code changed in the diff (working tree vs HEAD, or
        base...HEAD when base is given)."""
        with ctx.open_store() as store:
            try:
                changed = changed_qnames(store, ctx.root, base)
            except GitError as exc:
                fail(str(exc))
            flows = flows_of(store, ctx.root, snapshot(store))
        hits = affected_flows(flows, changed)
        return {
            "changed": changed,
            "total": len(hits),
            "flows": [
                {**flow_summary(h.flow), "touched": list(h.touched)} for h in hits[: max(limit, 0)]
            ],
        }

    @tool(server)
    def get_architecture(top: int = 10) -> object:
        """Languages, packages with layers, entry points, routes, hubs, communities with
        their boundaries, and churn hotspots when git history has been indexed."""
        with ctx.open_store() as store:
            return asdict(architecture(store, ctx.root, top=top))

    @tool(server)
    def get_change_impact(base: str | None = None) -> object:
        """Changed symbols with risk, affected flows, communities touched, untested
        changes and an overall risk level for the diff."""
        with ctx.open_store() as store:
            try:
                impact = change_impact(store, ctx.root, base)
            except GitError as exc:
                fail(str(exc))
        return asdict(impact)
