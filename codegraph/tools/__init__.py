"""MCP tool modules.

Every module in this package that defines ``register(server, ctx)`` contributes tools
(and optionally prompts or resources) to the server built by
:func:`codegraph.server.build_server`. Modules are imported in name order, so a module
never depends on another module's registration having happened.

Conventions every tool follows:

- Register with :func:`tool` instead of ``server.tool()``. It declares the MCP
  annotations (read-only, destructive, idempotent), and turns the plain JSON value the
  function returns into a result that carries both compact JSON text and
  ``structuredContent``.
- Return plain values: dicts, lists, dataclasses, tuples, sets and paths.
- Report bad input or a failed lookup by raising :class:`ToolError` (or calling
  :func:`fail`). The client receives ``isError: true`` with the message, so an agent
  can tell a failure from an empty answer.
- Open the store per call with ``with ctx.open_store() as store:`` — the server is
  long-lived and other processes (the CLI, the watcher) write the same database.
- Name tools in ``snake_case``; prefer a verb (``find_``, ``get_``, ``list_``).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import ModuleType
from typing import Literal, NoReturn, ParamSpec

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from codegraph.models import Node
from codegraph.queries import resolve_target
from codegraph.search.snippet import MAX_CANDIDATES, candidates_for
from codegraph.store import GraphStore, default_db_path

P = ParamSpec("P")

Profile = Literal["core", "full"]
PROFILES: tuple[Profile, ...] = ("core", "full")

CORE_TOOLS: frozenset[str] = frozenset(
    {
        "index_repository",
        "graph_status",
        "search",
        "get_symbol",
        "traverse",
        "impact",
        "architecture",
        "get_minimal_context",
        "run_cypher",
        "get_graph_schema",
        "list_routes",
        "list_channels",
    }
)
"""The tools ``--profile core`` exposes: one per job, enough for most agent sessions."""


@dataclass(frozen=True, slots=True)
class ToolContext:
    root: Path

    def open_store(self) -> GraphStore:
        return GraphStore(default_db_path(self.root))


Register = Callable[[MCPServer[None], ToolContext], None]


def _json_default(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, set | frozenset):
        return sorted(obj, key=str)
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def dump(value: object) -> str:
    """JSON-encode for people: indented. The CLI prints this."""
    return json.dumps(value, default=_json_default, indent=2)


def compact(value: object) -> str:
    """JSON-encode for agents: no indentation or spaces, non-ASCII kept as is."""
    return json.dumps(value, default=_json_default, separators=(",", ":"), ensure_ascii=False)


def to_result(value: object) -> CallToolResult:
    """A tool's return value as compact JSON text plus ``structuredContent``.

    Structured content must be a JSON object, so anything else is wrapped as
    ``{"result": value}``; the text block keeps the value unwrapped.
    """
    text = compact(value)
    plain: object = json.loads(text)
    structured = plain if isinstance(plain, dict) else {"result": plain}
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=structured
    )


def fail(message: str) -> NoReturn:
    """End a tool call as a failure the agent can read (``isError: true``)."""
    raise ToolError(message)


def with_candidates(message: str, candidates: Iterable[str]) -> str:
    """``message`` followed by up to :data:`MAX_CANDIDATES` names to retry with."""
    names = list(candidates)
    if not names:
        return message
    shown = ", ".join(names[:MAX_CANDIDATES])
    more = f" (+{len(names) - MAX_CANDIDATES} more)" if len(names) > MAX_CANDIDATES else ""
    return f"{message}; candidates: {shown}{more}"


def not_found(what: str, target: str, candidates: Iterable[str] = ()) -> NoReturn:
    """Fail a lookup, naming the candidates when the target was ambiguous."""
    names = list(candidates)
    if names:
        fail(with_candidates(f"{target!r} matches several {what}s; pass a full qname", names))
    fail(f"no {what} matches {target!r}")


def resolve(store: GraphStore, target: str) -> Node:
    """The node ``target`` names, or a failure listing the qnames it could mean."""
    node = resolve_target(store, target)
    if node is None:
        not_found("symbol", target, candidates_for(store, target))
    return node


def tool(
    server: MCPServer[None],
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = True,
    destructive: bool = False,
    idempotent: bool = True,
    open_world: bool = False,
) -> Callable[[Callable[P, object]], Callable[P, CallToolResult]]:
    """Register a tool that returns a plain JSON value.

    ``read_only`` tools never write anything. A tool that writes is ``read_only=False``;
    ``destructive`` marks one that overwrites or deletes what it did not create (source
    files, the graph database); ``idempotent`` says repeating the call changes nothing
    more. Clients use these hints to decide what to run without asking.
    """
    annotations = ToolAnnotations(
        read_only_hint=read_only,
        destructive_hint=destructive if not read_only else False,
        idempotent_hint=idempotent,
        open_world_hint=open_world,
    )

    def decorate(fn: Callable[P, object]) -> Callable[P, CallToolResult]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> CallToolResult:
            return to_result(fn(*args, **kwargs))

        signature = inspect.signature(fn, eval_str=True)
        wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
            return_annotation=CallToolResult
        )
        wrapper.__annotations__ = {
            **{k: p.annotation for k, p in signature.parameters.items()},
            "return": CallToolResult,
        }
        server.tool(name=name, description=description, annotations=annotations)(wrapper)
        return wrapper

    return decorate


def node_summary(node: Node) -> dict[str, object]:
    return {
        "qname": node.qname,
        "kind": node.kind,
        "path": node.path,
        "lines": [node.line_start, node.line_end],
        "signature": node.signature,
        "docstring": node.docstring,
    }


def tool_modules() -> list[ModuleType]:
    modules: list[ModuleType] = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        if callable(getattr(module, "register", None)):
            modules.append(module)
    return modules


def register_all(server: MCPServer[None], ctx: ToolContext) -> None:
    for module in tool_modules():
        register: Register = module.register
        register(server, ctx)


__all__ = [
    "CORE_TOOLS",
    "PROFILES",
    "Profile",
    "ToolContext",
    "ToolError",
    "compact",
    "dump",
    "fail",
    "node_summary",
    "not_found",
    "register_all",
    "resolve",
    "to_result",
    "with_candidates",
    "tool",
    "tool_modules",
]
