"""A markdown briefing for coding agents, generated from the live tool definitions.

``codegraph agents-md`` prints it so it can be pasted into ``AGENTS.md``, ``CLAUDE.md``,
``GEMINI.md`` or ``.cursor/rules``. Agents that speak MCP learn which core tool answers
which question; agents that only run shell commands get the equivalent CLI call. The
tool descriptions come from the server itself, so the briefing cannot drift from what
the tools actually do.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from codegraph.server import build_server
from codegraph.tools import CORE_TOOLS

CLI_EQUIVALENTS: dict[str, str] = {
    "index_repository": "codegraph index",
    "graph_status": "codegraph status --json",
    "search": "codegraph semantic QUERY --json · codegraph find --name REGEX --json · "
    "codegraph grep TEXT --json",
    "get_symbol": "codegraph show TARGET --json",
    "traverse": "codegraph traverse TARGET --direction in --json · "
    "codegraph trace TARGET --to OTHER --json",
    "impact": "codegraph impact TARGET --json · codegraph change-impact --base REV --json",
    "architecture": "codegraph arch --json · codegraph architecture --json",
    "get_minimal_context": "codegraph context TARGET --json · "
    'codegraph context --task "..." --json',
    "run_cypher": 'codegraph cypher "MATCH ... RETURN ..." --json',
    "get_graph_schema": "codegraph schema --json",
    "list_routes": "codegraph routes --json",
    "list_channels": "codegraph channels --json",
}

ORDER: tuple[str, ...] = (
    "get_minimal_context",
    "search",
    "get_symbol",
    "traverse",
    "impact",
    "architecture",
    "list_routes",
    "list_channels",
    "get_graph_schema",
    "run_cypher",
    "graph_status",
    "index_repository",
)


def _first_sentence(text: str) -> str:
    flat = " ".join(text.split())
    end = flat.find(". ")
    return flat if end == -1 else flat[: end + 1]


async def _descriptions(root: Path) -> dict[str, str]:
    tools = await build_server(root, profile="core").list_tools()
    return {t.name: t.description or "" for t in tools}


def agent_guide(root: Path) -> str:
    """The briefing for the repository at ``root``."""
    described = asyncio.run(_descriptions(root))
    missing = sorted(CORE_TOOLS - set(ORDER))
    if missing:
        raise RuntimeError(f"agent guide has no place for core tool(s): {', '.join(missing)}")
    rows = [
        f"| `{name}` | {_first_sentence(described[name])} | `{CLI_EQUIVALENTS[name]}` |"
        for name in ORDER
    ]
    return "\n".join(
        [
            "## Code graph (codegraph)",
            "",
            "This repository is indexed by codegraph. Before grepping or reading whole files to "
            "find callers, callees, tests, routes or the blast radius of a change, ask the "
            "graph: answers come back with exact `path:line` locations for a few hundred "
            "tokens.",
            "",
            "- With MCP: the `codegraph` server exposes the tools below.",
            "- Without MCP: run the CLI command in the last column; `--json` gives "
            "machine-readable output.",
            "- Name a symbol by full qname (`pkg.billing.Invoice.total`), unique bare name "
            "(`total`), suffix (`Invoice.total`) or `path:line`. An ambiguous name fails with "
            "the qnames to retry with.",
            "- After editing files, re-index (`index_repository` or `codegraph index`); it only "
            "re-parses what changed.",
            "",
            "| Tool | What it answers | CLI |",
            "| --- | --- | --- |",
            *rows,
            "",
            "Start with `get_minimal_context` (a target or a free-text task) when unsure where "
            "to look; use `impact` before changing anything with many callers.",
            "",
        ]
    )


__all__ = ["CLI_EQUIVALENTS", "ORDER", "agent_guide"]
