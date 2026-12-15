"""The agent-facing contract: result shape, failures, annotations, profiles, core tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer
from mcp_helpers import call_json, text_of

from codegraph import prompts
from codegraph.cli import main
from codegraph.cypher import CypherError
from codegraph.server import build_server
from codegraph.server import main as server_main
from codegraph.tools import CORE_TOOLS, compact, not_found, to_result, with_candidates
from codegraph.tools.query import describe

WRITE_TOOLS = {
    "index_repository",
    "index_repository_tool",
    "embed_graph",
    "manage_adr",
    "save_note",
    "generate_wiki",
    "generate_visualization",
    "export_graph",
    "register_repo",
    "delete_project",
    "export_snapshot",
    "import_snapshot",
    "refactor_preview",
    "apply_refactor",
    "ingest_traces",
}
DESTRUCTIVE_TOOLS = {
    "delete_project",
    "import_snapshot",
    "apply_refactor",
    "generate_visualization",
}


@pytest.fixture
def indexed(repo: Path) -> Path:
    assert main(["--root", str(repo), "index"]) == 0
    return repo


@pytest.fixture
def core(indexed: Path) -> MCPServer[None]:
    return build_server(indexed, profile="core")


async def _json(server: MCPServer[None], name: str, args: dict[str, object]) -> dict[str, object]:
    payload = await call_json(server, name, args)
    assert isinstance(payload, dict), payload
    return payload


# -- result shape ------------------------------------------------------------------


@dataclass(frozen=True)
class _Point:
    x: int
    tags: tuple[str, ...]


def test_to_result_carries_compact_text_and_structured_content() -> None:
    result = to_result({"point": _Point(1, ("a",)), "where": Path("a/b.py")})
    assert text_of(result) == '{"point":{"x":1,"tags":["a"]},"where":"a/b.py"}'
    assert result.structured_content == {"point": {"x": 1, "tags": ["a"]}, "where": "a/b.py"}
    assert not result.is_error


def test_to_result_wraps_non_objects_for_structured_content() -> None:
    result = to_result([1, 2])
    assert text_of(result) == "[1,2]"
    assert result.structured_content == {"result": [1, 2]}


def test_compact_keeps_non_ascii() -> None:
    assert compact({"name": "發票"}) == '{"name":"發票"}'


def test_with_candidates_lists_and_caps_names() -> None:
    assert with_candidates("no match", []) == "no match"
    message = with_candidates("no match", [f"q{i}" for i in range(25)])
    assert message.startswith("no match; candidates: q0, q1") and "(+15 more)" in message


def test_not_found_names_ambiguity() -> None:
    with pytest.raises(Exception, match="matches several symbols.*candidates: a.f, b.f"):
        not_found("symbol", "f", ["a.f", "b.f"])
    with pytest.raises(Exception, match="no symbol matches 'f'"):
        not_found("symbol", "f")


def test_describe_cypher_error_points_at_the_problem() -> None:
    text = describe(CypherError("unexpected token", 10).locate("MATCH (n) SET n"))
    assert text.count("(line 1, column 11)") == 1 and text.endswith("^")
    assert describe(CypherError("bad")) == "bad"


async def test_failures_reach_the_client_as_is_error(indexed: Path) -> None:
    async with Client(build_server(indexed, profile="core")) as client:
        failed = await client.call_tool("get_symbol", {"target": "zzz_nothing"})
        assert failed.is_error
        assert "zzz_nothing" in text_of(failed)
        ok = await client.call_tool("get_symbol", {"target": "charge"})
        assert not ok.is_error
        assert isinstance(ok.structured_content, dict)
        assert ok.structured_content["qname"] == "pkg.billing.charge"


# -- annotations and schemas -------------------------------------------------------


async def test_every_tool_declares_annotations(indexed: Path) -> None:
    tools = await build_server(indexed).list_tools()
    assert len(tools) > 60
    for listed in tools:
        hints = listed.annotations
        assert hints is not None, listed.name
        assert hints.read_only_hint is (listed.name not in WRITE_TOOLS), listed.name
        assert bool(hints.destructive_hint) is (listed.name in DESTRUCTIVE_TOOLS), listed.name


async def test_enumerated_parameters_appear_in_the_schema(indexed: Path) -> None:
    tools = {t.name: t for t in await build_server(indexed).list_tools()}
    traverse = tools["traverse"].input_schema["properties"]
    assert traverse["direction"]["enum"] == ["in", "out", "both"]
    assert "calls" in traverse["relation"]["enum"]
    flows = tools["list_flows"].input_schema["properties"]
    assert "criticality" in flows["sort_by"]["enum"]


# -- profiles ----------------------------------------------------------------------


async def test_core_profile_exposes_exactly_the_core_tools(indexed: Path) -> None:
    names = {t.name for t in await build_server(indexed, profile="core").list_tools()}
    assert names == CORE_TOOLS


async def test_full_profile_keeps_every_tool(indexed: Path) -> None:
    names = {t.name for t in await build_server(indexed, profile="full").list_tools()}
    assert names > CORE_TOOLS and {"trace_path", "search_graph", "get_node"} <= names


async def test_tools_filter_overrides_profile(indexed: Path) -> None:
    server = build_server(indexed, tools=frozenset({"trace_path"}), profile="core")
    assert {t.name for t in await server.list_tools()} == {"trace_path"}


def test_server_rejects_unknown_profile(indexed: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        server_main(["--root", str(indexed), "--profile", "tiny"])
    assert "invalid choice" in capsys.readouterr().err


# -- core tools --------------------------------------------------------------------


async def test_index_repository_reports_what_changed(repo: Path) -> None:
    server = build_server(repo, profile="core")
    first = await _json(server, "index_repository", {})
    assert first["parsed"] == 8
    again = await _json(server, "index_repository", {})
    assert again["parsed"] == 0 and again["unchanged"] == 8


async def test_search_modes(core: MCPServer[None]) -> None:
    symbols = await _json(core, "search", {"query": "invoice total"})
    assert symbols["mode"] == "symbols"
    assert any(r["qname"] == "pkg.billing.Invoice.total" for r in symbols["results"])

    by_name = await _json(core, "search", {"query": "^ch", "mode": "name", "kind": "function"})
    assert [r["qname"] for r in by_name["results"]] == ["pkg.billing.charge"]

    code = await _json(core, "search", {"query": "inv.save()", "mode": "code"})
    assert code["matches"][0]["symbol"] == "pkg.billing.charge"

    regex = await _json(core, "search", {"query": r"return \d+", "mode": "code_regex"})
    assert any(m["path"] == "web/app.ts" for m in regex["matches"])


async def test_search_rejects_bad_input(core: MCPServer[None]) -> None:
    assert "empty" in str((await _json(core, "search", {"query": "  "}))["error"])
    assert "limit" in str((await _json(core, "search", {"query": "x", "limit": 0}))["error"])
    bad_regex = await _json(core, "search", {"query": "(", "mode": "code_regex"})
    assert "error" in bad_regex


async def test_get_symbol_bundles_source_callers_callees_and_tests(core: MCPServer[None]) -> None:
    symbol = await _json(core, "get_symbol", {"target": "charge"})
    assert symbol["qname"] == "pkg.billing.charge"
    assert "def charge" in str(symbol["source"])
    assert {"qname": "tests.test_billing.test_charge", "at": "tests/test_billing.py:5"} in symbol[
        "callers"
    ]
    assert any(c["qname"] == "pkg.util.fmt" for c in symbol["callees"])
    assert symbol["tests"] == ["tests.test_billing.test_charge"]
    assert "outgoing" not in symbol


async def test_get_symbol_include_picks_parts(core: MCPServer[None]) -> None:
    symbol = await _json(core, "get_symbol", {"target": "Invoice.rate", "include": ["edges"]})
    assert "source" not in symbol and "callers" not in symbol
    assert any(e["kind"] == "calls" for e in symbol["incoming"])


async def test_ambiguous_target_lists_candidates(indexed: Path) -> None:
    (indexed / "pkg" / "other.py").write_text("def fmt(value: int) -> str:\n    return ''\n")
    assert main(["--root", str(indexed), "index"]) == 0
    server = build_server(indexed, profile="core")
    failed = await _json(server, "get_symbol", {"target": "fmt"})
    message = str(failed["error"])
    assert "candidates" in message and "pkg.other.fmt" in message and "pkg.util.fmt" in message
    assert (await _json(server, "get_symbol", {"target": "util.fmt"}))["qname"] == "pkg.util.fmt"


async def test_traverse_defaults_to_callers(core: MCPServer[None]) -> None:
    walk = await _json(core, "traverse", {"target": "Invoice.rate"})
    text = json.dumps(walk)
    assert "pkg.billing.Invoice.total" in text and "pkg.billing.charge" not in text
    deeper = json.dumps(await _json(core, "traverse", {"target": "Invoice.rate", "depth": 2}))
    assert "pkg.billing.charge" in deeper


async def test_traverse_other_relations_and_paths(core: MCPServer[None]) -> None:
    imports = json.dumps(
        await _json(
            core, "traverse", {"target": "pkg.billing", "relation": "imports", "direction": "out"}
        )
    )
    assert "pkg.util" in imports
    path = json.dumps(
        await _json(
            core,
            "traverse",
            {"target": "charge", "to": "Invoice.rate", "direction": "out", "depth": 3},
        )
    )
    assert "pkg.billing.Invoice.total" in path


async def test_traverse_rejects_bad_input(core: MCPServer[None]) -> None:
    for bad in (
        {"target": "charge", "depth": 0},
        {"target": "charge", "to": "fmt", "relation": "imports"},
        {"target": "charge", "to": "fmt", "depth": 9},
        {"target": "charge", "direction": "sideways"},
    ):
        assert "error" in await _json(core, "traverse", bad), bad


async def test_impact_of_a_symbol_and_of_the_diff(core: MCPServer[None], indexed: Path) -> None:
    radius = await _json(core, "impact", {"target": "Invoice.rate"})
    assert radius["target"] == "pkg.billing.Invoice.rate"
    assert int(str(radius["total_affected"])) >= 2

    billing = indexed / "pkg" / "billing.py"
    billing.write_text(billing.read_text().replace("return 1", "return 3"))
    diff = await _json(core, "impact", {})
    assert diff["base"] is None
    assert "pkg.billing.Invoice.rate" in json.dumps(diff["changed"])

    assert "error" in await _json(core, "impact", {"base": "no-such-ref"})
    assert "error" in await _json(core, "impact", {"target": "charge", "depth": 0})


async def test_architecture_overview_and_full(core: MCPServer[None]) -> None:
    overview = await _json(core, "architecture", {})
    assert "languages" in overview
    full = await _json(core, "architecture", {"detail": "full", "top": 3})
    assert "communities" in full and "languages" in full
    assert "error" in await _json(core, "architecture", {"top": 0})


async def test_prompts_name_only_registered_tools(indexed: Path) -> None:
    full = {t.name for t in await build_server(indexed, profile="full").list_tools()}
    for name in prompts.PROMPT_NAMES:
        text = getattr(prompts, name)()
        named = set(re.findall(r"`([a-z_]+)`", text))
        assert named and named <= full, (name, named - full)
        assert named & CORE_TOOLS, name
