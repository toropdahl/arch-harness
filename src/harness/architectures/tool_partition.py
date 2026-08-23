"""Tool partition for multi-agent architectures.

Splits a tau-bench domain's toolset between specialist agents by verb
prefix, which cleanly separates read-only tools from state-mutating ones
in both the retail and airline domains:

    lookup       get_*, find_*, list_*, search_*, calculate
    transaction  cancel_*, exchange_*, modify_*, return_*, book_*,
                 update_*, send_*

Special cases:
    think                    no-op scratchpad; given to every agent
    transfer_to_human_agents escalation; reserved for the orchestrator

The partition is validated at runtime: every tool in the environment must
be assigned to exactly one specialist (plus the shared/orchestrator sets),
so a future tau-bench version with new tool names fails loudly instead of
silently dropping a tool.
"""

from __future__ import annotations

READ_PREFIXES = ("get_", "find_", "list_", "search_", "calculate")
WRITE_PREFIXES = ("cancel_", "exchange_", "modify_", "return_", "book_",
                  "update_", "send_")
SHARED_TOOLS = {"think"}
ORCHESTRATOR_TOOLS = {"transfer_to_human_agents"}


def partition_tools(tools_info: list[dict]) -> dict[str, list[dict]]:
    """Split OpenAI-format tool schemas into named groups.

    Returns {"lookup": [...], "transaction": [...], "shared": [...],
             "orchestrator": [...]}. Raises if any tool is unassigned.
    """
    groups: dict[str, list[dict]] = {
        "lookup": [], "transaction": [], "shared": [], "orchestrator": []
    }
    unassigned = []
    for info in tools_info:
        name = info["function"]["name"]
        if name in SHARED_TOOLS:
            groups["shared"].append(info)
        elif name in ORCHESTRATOR_TOOLS:
            groups["orchestrator"].append(info)
        elif name.startswith(READ_PREFIXES):
            groups["lookup"].append(info)
        elif name.startswith(WRITE_PREFIXES):
            groups["transaction"].append(info)
        else:
            unassigned.append(name)
    if unassigned:
        raise ValueError(f"tools not covered by partition rules: {unassigned}")
    return groups
