"""The consolidated tools ``--profile core`` is built around.

Each one answers a whole job and dispatches to the specialised implementation the
``full`` profile also exposes under its own name:

- ``search``: symbol ranking (``semantic_search_nodes``), name regex (``search_graph``)
  or source grep (``search_code``), chosen by ``mode``.
- ``get_symbol``: one symbol with its source, callers, callees and tests (``get_node``,
  ``get_code_snippet``, ``get_review_context``).
- ``traverse``: walk any relationship, or find the call path to another symbol
  (``query_graph``, ``traverse_graph``, ``trace_path``).
- ``impact``: blast radius of one symbol, or the risk of the current diff
  (``get_impact_radius``, ``get_change_impact``).
- ``architecture``: a short overview or the full report (``get_architecture_overview``,
  ``get_architecture``).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from mcp.server.mcpserver import MCPServer

from codegraph.analysis.architecture import architecture as full_architecture
from codegraph.analysis.architecture import change_impact
from codegraph.analysis.navigation import MAX_TRACE_DEPTH, trace_paths
from codegraph.analysis.navigation import traverse as traverse_view
from codegraph.graph import GraphView
from codegraph.indexer import index_repository as run_index
from codegraph.models import Edge, EdgeKind
from codegraph.queries import architecture_overview, impact_radius
from codegraph.review import GitError, review_context
from codegraph.search import embeddings
from codegraph.search.grep import grep_code
from codegraph.search.hybrid import hybrid_search
from codegraph.search.structured import GraphQuery, parse_kinds
from codegraph.search.structured import search_graph as structured_search
from codegraph.store import GraphStore
from codegraph.tools import ToolContext, fail, node_summary, resolve, tool

SearchMode = Literal["symbols", "name", "code", "code_regex"]
Include = Literal["source", "callers", "callees", "tests", "edges"]
Relation = Literal["calls", "imports", "inherits", "tests", "defines", "all"]
WalkDirection = Literal["in", "out", "both"]
ArchitectureDetail = Literal["overview", "full"]

DEFAULT_INCLUDE: tuple[Include, ...] = ("source", "callers", "callees", "tests")
MAX_DEPTH = 10

_TRACE_DIRECTION: dict[WalkDirection, Literal["inbound", "outbound", "both"]] = {
    "in": "inbound",
    "out": "outbound",
    "both": "both",
}


def index_payload(ctx: ToolContext, force: bool) -> dict[str, object]:
    with ctx.open_store() as store:
        stats = run_index(ctx.root, store, force=force)
    return {"summary": stats.summary(), **asdict(stats)}


def call_site(edge: Edge, other: str) -> dict[str, object]:
    """One end of a call edge with where the call happens."""
    site: dict[str, object] = {"qname": other, "at": f"{edge.path}:{edge.line}"}
    if not edge.resolved:
        site["resolved"] = False
    return site


def search_payload(
    store: GraphStore,
    ctx: ToolContext,
    query: str,
    mode: SearchMode,
    kind: str | None,
    file_glob: str | None,
    limit: int,
) -> dict[str, object]:
    if not query.strip():
        fail("query must not be empty")
    if limit < 1:
        fail("limit must be at least 1")
    try:
        if mode == "symbols":
            encoder, note = embeddings.search_encoder(store)
            kinds = parse_kinds(kind)
            payload = hybrid_search(
                store, query, limit=limit, kinds=kinds or None, encoder=encoder
            ).as_dict()
            if note:
                earlier = payload.get("notes")
                payload["notes"] = [*(earlier if isinstance(earlier, list) else []), note]
            return {"mode": mode, **payload}
        if mode == "name":
            page = structured_search(
                store,
                GraphQuery(
                    name_pattern=query,
                    kinds=parse_kinds(kind),
                    file_glob=file_glob,
                    limit=limit,
                ),
            )
            return {"mode": mode, **page.as_dict()}
        result = grep_code(
            store,
            ctx.root,
            query,
            regex=mode == "code_regex",
            file_glob=file_glob,
            max_total=limit,
        )
        return {"mode": mode, **result.as_dict()}
    except (ValueError, embeddings.EmbeddingsUnavailable) as exc:
        fail(str(exc))


def symbol_payload(
    store: GraphStore,
    ctx: ToolContext,
    target: str,
    include: tuple[Include, ...],
    context_lines: int,
    max_lines: int,
) -> dict[str, object]:
    if context_lines < 0 or max_lines < 1:
        fail("context_lines must be >= 0 and max_lines >= 1")
    node = resolve(store, target)
    payload: dict[str, object] = node_summary(node)
    if "source" in include:
        snippets = review_context(
            store, ctx.root, [node.qname], context_lines=context_lines, max_lines=max_lines
        )
        payload["source"] = (
            snippets[0].source if snippets else f"cannot read {node.path}; re-index if it moved"
        )
    if "callers" in include:
        payload["callers"] = [call_site(e, e.src) for e in store.edges_to(node.qname, "calls")]
    if "callees" in include:
        payload["callees"] = [
            call_site(e, e.dst) for e in store.edges_from(node.qname, "calls")
        ]
    if "tests" in include:
        payload["tests"] = sorted({e.src for e in store.edges_to(node.qname, "tests")})
    if "edges" in include:
        payload["outgoing"] = [asdict(e) for e in store.edges_from(node.qname)]
        payload["incoming"] = [asdict(e) for e in store.edges_to(node.qname)]
    return payload


def register(server: MCPServer[None], ctx: ToolContext) -> None:
    @tool(server, read_only=False)
    def index_repository(force: bool = False) -> object:
        """Build or refresh the graph after files change. Incremental (only changed
        files are re-parsed) unless force=true. Run it first when graph_status reports
        zero files."""
        return index_payload(ctx, force)

    @tool(server)
    def search(
        query: str,
        mode: SearchMode = "symbols",
        kind: str | None = None,
        file_glob: str | None = None,
        limit: int = 20,
    ) -> object:
        """Find symbols by meaning or name, or grep source lines. mode=symbols ranks
        functions, classes, routes ... by words in their names, signatures and
        docstrings ('retry payment' finds retryFailedPayment);
        name matches a regex against symbol names; code greps source lines (literal),
        code_regex the same with a Python regex, each hit naming its enclosing symbol.
        kind filters symbols (function, method, class, module, route, channel, resource,
        Callable; comma-separated); file_glob filters paths (e.g. 'src/api/*')."""
        with ctx.open_store() as store:
            return search_payload(store, ctx, query, mode, kind, file_glob, limit)

    @tool(server)
    def get_symbol(
        target: str,
        include: list[Include] | None = None,
        context_lines: int = 0,
        max_lines: int = 200,
    ) -> object:
        """Everything about one symbol in one call: kind, path, lines, signature,
        docstring, plus by default its source, callers and callees (with path:line of
        each call) and covering tests. include picks parts: source, callers, callees,
        tests, edges (every raw edge both ways). target: qname, unique bare name, suffix
        (Invoice.total) or path:line."""
        wanted = tuple(include) if include else DEFAULT_INCLUDE
        with ctx.open_store() as store:
            return symbol_payload(store, ctx, target, wanted, context_lines, max_lines)

    @tool(server)
    def traverse(
        target: str,
        relation: Relation = "calls",
        direction: WalkDirection = "in",
        depth: int = 1,
        to: str | None = None,
        max_nodes: int = 100,
    ) -> object:
        """Walk the graph from a symbol: callers, callees, importers, subclasses or tests
        at any depth, or the call chain to another symbol. Defaults answer 'who calls
        this'. direction=in follows edges into target (callers, importers, subclasses,
        tests), out follows edges out of it (callees, imports), both does both; depth is
        hops (1-10). relation=all walks every edge kind. With to, returns the call chains between
        target and to instead (relation must be calls, depth up to 5)."""
        if not 1 <= depth <= MAX_DEPTH:
            fail(f"depth must be between 1 and {MAX_DEPTH}")
        if to is not None and relation != "calls":
            fail("to finds call chains; use it with relation=calls")
        if to is not None and depth > MAX_TRACE_DEPTH:
            fail(f"with to, depth must be at most {MAX_TRACE_DEPTH}")
        with ctx.open_store() as store:
            node = resolve(store, target)
            other = resolve(store, to) if to is not None else None
            view = GraphView.load(store)
        if other is not None:
            return trace_paths(
                view,
                node.qname,
                direction=_TRACE_DIRECTION[direction],
                depth=depth,
                to=other.qname,
            )
        kinds: tuple[EdgeKind, ...] | None = None if relation == "all" else (relation,)
        return traverse_view(
            view,
            node.qname,
            edge_kinds=kinds,
            direction=direction,
            depth=depth,
            max_nodes=max_nodes,
        )

    @tool(server)
    def impact(target: str | None = None, base: str | None = None, depth: int = 3) -> object:
        """What could break: one symbol's blast radius, or the risk of the current diff.
        With target: the symbol's direct and transitive callers,
        importers and covering tests up to depth hops. Without target: the current diff
        (working tree vs HEAD, or base...HEAD when base is given) as risk-ranked changed
        symbols, affected flows, communities touched, untested changes and an overall
        risk level."""
        if depth < 1:
            fail("depth must be at least 1")
        with ctx.open_store() as store:
            if target is not None:
                node = resolve(store, target)
                report = impact_radius(store, node.qname, depth=depth)
                if report is None:
                    fail(f"no node matches {target!r}")
                return {
                    "target": node.qname,
                    **asdict(report),
                    "total_affected": report.total_affected,
                }
            try:
                return {"base": base, **asdict(change_impact(store, ctx.root, base))}
            except GitError as exc:
                fail(str(exc))

    @tool(server)
    def architecture(detail: ArchitectureDetail = "overview", top: int = 10) -> object:
        """The shape of the repository: languages, packages, hubs and entry points.
        overview: languages, top-level packages, hub
        functions, entry points and external dependencies. full adds layers, routes,
        communities with their boundaries and churn hotspots (slower)."""
        if top < 1:
            fail("top must be at least 1")
        with ctx.open_store() as store:
            if detail == "overview":
                return architecture_overview(store, top=top)
            return full_architecture(store, ctx.root, top=top)


__all__ = ["call_site", "index_payload", "register", "search_payload", "symbol_payload"]
