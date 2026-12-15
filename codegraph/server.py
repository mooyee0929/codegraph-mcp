"""MCP server exposing the graph over stdio.

Run with ``codegraph-mcp --root /path/to/repo`` (or let it default to the current
directory). Every tool takes and returns plain JSON so any MCP client can use it.

Tools are contributed by the modules in :mod:`codegraph.tools`, plus the original core
tools defined here. ``--profile core`` (the default) exposes only the consolidated tools
in :data:`codegraph.tools.CORE_TOOLS`; ``--profile full`` exposes every tool;
``--tools a,b,c`` (or ``CODEGRAPH_TOOLS``) exposes exactly the named ones.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Literal, cast

from mcp.server.mcpserver import MCPServer

from codegraph.queries import (
    PATTERNS,
    answer_side,
    architecture_overview,
    dead_code,
    impact_radius,
    query,
    resolve_target,
)
from codegraph.review import GitError, detect_changes, review_context
from codegraph.store import GraphStore, StoreError
from codegraph.tools import (
    CORE_TOOLS,
    PROFILES,
    Profile,
    ToolContext,
    fail,
    register_all,
    resolve,
    tool,
)
from codegraph.tools import node_summary as _node_summary
from codegraph.tools.core import index_payload
from codegraph.watch import AUTO_INDEX_ENV, WATCH_ENV, env_flag, start_background_sync

QueryPattern = Literal[
    "callers_of",
    "callees_of",
    "imports_of",
    "imported_by",
    "tests_for",
    "subclasses_of",
    "defines",
    "defined_in",
]


def build_server(
    root: Path, tools: frozenset[str] | None = None, profile: Profile = "full"
) -> MCPServer[None]:
    """Build the server for ``root``.

    ``profile`` picks the tool set: ``core`` exposes :data:`CORE_TOOLS`, ``full`` every
    tool. ``tools`` names an exact set instead and overrides ``profile``.
    """
    root = root.resolve()
    ctx = ToolContext(root=root)
    server: MCPServer[None] = MCPServer("codegraph", instructions=_instructions(root))

    def _store() -> GraphStore:
        return ctx.open_store()

    @tool(server, read_only=False)
    def index_repository_tool(force: bool = False) -> object:
        """Index or refresh the repository graph. Incremental unless force=true."""
        return index_payload(ctx, force)

    @tool(server)
    def graph_status() -> object:
        """Row counts and where the database lives."""
        try:
            with _store() as store:
                return {"db": str(store.db_path), "root": str(root), **store.counts()}
        except StoreError as exc:
            fail(str(exc))

    @tool(server)
    def search_nodes(query_text: str, limit: int = 20) -> object:
        """Find functions, classes and modules by name, signature or docstring keyword."""
        with _store() as store:
            hits = store.search_nodes(query_text, limit=limit)
        return [_node_summary(n) for n in hits]

    @tool(server)
    def get_node(target: str) -> object:
        """Look up one symbol by qname, unique bare name, or path:line."""
        with _store() as store:
            node = resolve(store, target)
            outgoing = [asdict(e) for e in store.edges_from(node.qname)]
            incoming = [asdict(e) for e in store.edges_to(node.qname)]
        return {**_node_summary(node), "outgoing": outgoing, "incoming": incoming}

    @tool(server)
    def query_graph(pattern: QueryPattern, target: str) -> object:
        """Trace one relationship. Patterns: callers_of, callees_of, imports_of, imported_by,
        tests_for, subclasses_of, defines, defined_in."""
        with _store() as store:
            edges = query(store, pattern, target)
            if not edges and resolve_target(store, target) is None:
                resolve(store, target)
            side = answer_side(pattern)
            names = sorted({e.src if side == "src" else e.dst for e in edges})
            details = [asdict(e) for e in edges]
        return {"pattern": pattern, "target": target, "results": names, "edges": details}

    @tool(server)
    def get_impact_radius(target: str, depth: int = 3) -> object:
        """Blast radius of changing a symbol: direct and transitive callers, importers, tests."""
        with _store() as store:
            resolve(store, target)
            report = impact_radius(store, target, depth=depth)
        if report is None:
            fail(f"no node matches {target!r}")
        return {**asdict(report), "total_affected": report.total_affected}

    @tool(server)
    def detect_changes_tool(base: str | None = None) -> object:
        """Risk-ranked symbols touched by the current diff (working tree vs HEAD, or
        base..HEAD when base is given)."""
        with _store() as store:
            try:
                changed = detect_changes(store, root, base)
            except GitError as exc:
                fail(str(exc))
        return [
            {
                **_node_summary(c.node),
                "changed_lines": list(c.changed_lines),
                "fan_in": c.fan_in,
                "fan_out": c.fan_out,
                "covering_tests": list(c.covering_tests),
                "risk": c.risk,
                "reasons": list(c.reasons),
            }
            for c in changed
        ]

    @tool(server)
    def get_review_context(qnames: list[str], context_lines: int = 2) -> object:
        """Source snippets plus callers and tests for the given symbols."""
        with _store() as store:
            return review_context(store, root, qnames, context_lines=context_lines)

    @tool(server)
    def get_architecture_overview(top: int = 10) -> object:
        """Languages, top-level packages, hub functions, entry points and external deps."""
        with _store() as store:
            return architecture_overview(store, top=top)

    @tool(server)
    def find_dead_code(limit: int = 50) -> object:
        """Callables with no callers, tests or subclasses. Candidates, not verdicts."""
        with _store() as store:
            return [_node_summary(n) for n in dead_code(store)[:limit]]

    register_all(server, ctx)
    allowed = tools if tools is not None else (CORE_TOOLS if profile == "core" else None)
    if allowed is not None:
        _restrict_tools(server, allowed)
    return server


def _instructions(root: Path) -> str:
    return (
        f"Structural knowledge of the repository at {root}. Prefer these tools over grep "
        "and reading whole files for questions about callers, callees, imports, tests, "
        "routes and blast radius: answers carry exact path:line locations. Symbols can be "
        "named by full qname, unique bare name, suffix (Invoice.total) or path:line; an "
        "ambiguous name fails with the candidate qnames to retry with. Call "
        "index_repository first if graph_status reports zero files."
    )


def _registered_tool_names(server: MCPServer[None]) -> set[str]:
    # MCPServer.list_tools is async; build_server may run inside an event loop, so
    # read the synchronous tool manager instead.
    manager = getattr(server, "_tool_manager", None)
    list_tools = getattr(manager, "list_tools", None)
    if not callable(list_tools):
        raise RuntimeError("cannot enumerate tools on this mcp version; drop --tools")
    listed: list[object] = list_tools()
    return {str(getattr(tool, "name", "")) for tool in listed}


def _restrict_tools(server: MCPServer[None], allowed: frozenset[str]) -> None:
    registered = _registered_tool_names(server)
    unknown = allowed - registered
    if unknown:
        raise ValueError(f"unknown tool(s) in --tools: {', '.join(sorted(unknown))}")
    for name in registered - allowed:
        server.remove_tool(name)


def parse_tool_filter(raw: str | None) -> frozenset[str] | None:
    """``"a, b"`` -> ``{"a", "b"}``; empty or missing -> None (expose everything)."""
    if not raw:
        return None
    names = frozenset(part.strip() for part in raw.split(",") if part.strip())
    return names or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="codegraph-mcp", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository to serve")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default=os.environ.get("CODEGRAPH_PROFILE", "core"),
        help="core: about a dozen tools covering most jobs (default); full: every tool "
        "(env CODEGRAPH_PROFILE)",
    )
    parser.add_argument(
        "--tools",
        default=os.environ.get("CODEGRAPH_TOOLS"),
        help="comma-separated tool names to expose; overrides --profile (env CODEGRAPH_TOOLS)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        default=env_flag(WATCH_ENV),
        help=f"re-index in the background when files change (env {WATCH_ENV}=1)",
    )
    parser.add_argument(
        "--auto-index",
        action="store_true",
        default=env_flag(AUTO_INDEX_ENV),
        help="index on startup when the graph is missing, empty or stale, restoring "
        f".codegraph/graph.db.gz first when there is no database (env {AUTO_INDEX_ENV}=1)",
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"not a directory: {args.root}", file=sys.stderr)
        return 2
    try:
        server = build_server(
            args.root, tools=parse_tool_filter(args.tools), profile=args.profile
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    sync = start_background_sync(args.root.resolve(), auto=args.auto_index, watch=args.watch)
    try:
        server.run(transport=cast(Literal["stdio", "sse", "streamable-http"], args.transport))
    finally:
        if sync is not None:
            sync.stop()
    return 0


__all__ = ["PATTERNS", "build_server", "main", "parse_tool_filter"]


if __name__ == "__main__":
    raise SystemExit(main())
