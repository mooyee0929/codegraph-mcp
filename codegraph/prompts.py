"""Canned workflows: which codegraph tools to call, in which order, for common jobs.

Each function returns the text of one MCP prompt. They are deliberately short — an
ordered tool plan plus what to report — because the value is in steering the agent to
the cheap structural answer before it starts reading files. Tools contributed by
optional modules may be missing (``--tools`` filtering, or a feature not installed),
so every prompt tells the agent to skip a step whose tool is not listed.
"""

from __future__ import annotations

_PREAMBLE = (
    "Use the codegraph MCP tools before reading files; they return exact path:line "
    "locations for a few hundred tokens. If a tool named below is not in your tool "
    "list (the server runs --profile core by default), skip that step and continue.\n\n"
)


def _steps(title: str, steps: list[str], outcome: str) -> str:
    body = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
    return f"{_PREAMBLE}## {title}\n\n{body}\n\n{outcome}"


def review_changes(base: str = "") -> str:
    scope = f"base={base!r}" if base else "no base (working tree against HEAD)"
    return _steps(
        "Review the current changes",
        [
            f"`impact` with {scope}: risk-ranked changed symbols, affected flows, "
            "communities touched and untested changes.",
            "`get_symbol` on the three riskiest symbols for their source, callers and tests.",
            "`impact` with target=<qname> on any changed symbol with many callers.",
            "`traverse` with direction=in and depth=2 when a caller chain needs checking.",
            "`search_notes` with the changed symbol names, in case an earlier answer applies.",
        ],
        "Report: what changed, the riskiest symbols and why, callers or flows that may "
        "break, and the test gaps (changed callables with no covering tests).",
    )


def architecture_map() -> str:
    return _steps(
        "Map the architecture",
        [
            "`architecture` with detail=full for languages, layers, hubs, entry points, "
            "routes and communities.",
            "`list_communities` to see how the code clusters into subsystems.",
            "`traverse` with to=<hub> from the main entry points to see how they connect.",
            "`list_routes` and `list_channels` for the service boundaries.",
            "`manage_adr` with action=list to read the recorded decisions.",
        ],
        "Produce a short overview: the subsystems, how they depend on each other, the "
        "entry points, and a Mermaid diagram of communities with the main dependencies.",
    )


def debug_issue(description: str = "") -> str:
    issue = description.strip() or "<describe the issue>"
    return _steps(
        f"Debug: {issue}",
        [
            "`search_notes` with the symptom, in case this was answered before.",
            "`get_minimal_context` with task=<the description> for a starting bundle.",
            "`search` with keywords from the description (mode=code for an error message) "
            "to find candidate symbols.",
            "`traverse` with to=<candidate> from the entry point that shows the symptom.",
            "`get_symbol` on the two or three most likely culprits.",
            "`impact` with target=<culprit> before proposing a fix.",
            "`save_note` with the question, the root cause and the qnames involved.",
        ],
        "Report the most likely root cause with path:line evidence, the fix, and what "
        "else the fix could affect.",
    )


def onboard_developer() -> str:
    return _steps(
        "Onboard a new developer",
        [
            "`graph_status` for the size of the codebase.",
            "`architecture` for the 30-second model, then detail=full for the subsystems.",
            "`list_communities` and present them as a table of subsystem, size, key modules.",
            "`manage_adr` with action=list for the decisions behind the current shape.",
            "`run_cypher` (after `get_graph_schema`) or `search` to answer follow-up "
            "questions precisely.",
        ],
        "Give a guided tour: where to start reading, the three most important flows, "
        "the hubs to be careful with, and where the tests live.",
    )


def pre_merge_check(base: str = "main") -> str:
    return _steps(
        f"Pre-merge check against {base}",
        [
            f"`impact` with base={base!r} for the risk-ranked changed symbols, affected "
            "flows and an overall risk level.",
            "`impact` with target=<qname> on any changed symbol with five or more callers.",
            "`get_symbol` on high-risk symbols that have no covering tests.",
            "`suggest_refactorings` to spot new dead code, duplicates or oversized functions.",
        ],
        "Answer GO or NO-GO with a one-sentence reason, then list the required "
        "follow-ups (missing tests, unreviewed high-fan-in symbols, broken flows).",
    )


PROMPT_NAMES: tuple[str, ...] = (
    "review_changes",
    "architecture_map",
    "debug_issue",
    "onboard_developer",
    "pre_merge_check",
)

__all__ = [
    "PROMPT_NAMES",
    "architecture_map",
    "debug_issue",
    "onboard_developer",
    "pre_merge_check",
    "review_changes",
]
