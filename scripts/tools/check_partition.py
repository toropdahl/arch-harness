"""Verify the multi-agent tool partition against the live tau-bench envs.

Two kinds of check:

  structural  every tool in the domain is assigned to exactly one group
              (insurance: a future tau-bench with new tool names fails
              loudly here instead of silently misfiling a tool)
  placement   the tools whose group placement is a *design decision* land
              where the design says. Structural checks alone would not
              catch a misfiled tool, only a dropped one.

Needs no API key and costs nothing: user_strategy="human" means no LLM
user simulator is constructed.

Run:  python scripts/tools/check_partition.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tau_bench.envs import get_env

from harness.architectures.multi_common import partition_tools

DOMAINS = ("retail", "airline")

EXPECTED_GROUPS = {"lookup", "transaction", "shared", "orchestrator"}

# Tools whose placement is a deliberate design decision, not a prefix rule.
EXPECTED_PLACEMENT = {
    "think": "shared",                      # no-op scratchpad; every role gets it
    "calculate": "shared",                  # pure arithmetic; every role gets it
    "transfer_to_human_agents": "orchestrator",  # escalation belongs to the supervisor
}


def load_tools(env_name: str) -> list[dict]:
    env = get_env(
        env_name,
        user_strategy="human",
        user_model="gpt-4o",
        user_provider="openai",
        task_split="test",
        task_index=0,
    )
    return env.tools_info


def names(tools: list[dict]) -> list[str]:
    return [t["function"]["name"] for t in tools]


def check_domain(env_name: str) -> list[str]:
    """Return a list of failure messages (empty == passed)."""
    tools = load_tools(env_name)
    groups = partition_tools(tools)
    failures = []

    print(f"\n=== {env_name} ({len(tools)} tools) ===")
    for group in sorted(groups):
        print(f"  {group:13} {', '.join(names(groups[group])) or '-'}")

    # -- structural --------------------------------------------------------
    missing_groups = EXPECTED_GROUPS - set(groups)
    if missing_groups:
        failures.append(f"{env_name}: missing groups {sorted(missing_groups)}")

    all_names = set(names(tools))
    assigned: dict[str, list[str]] = {}
    for group, members in groups.items():
        for n in names(members):
            assigned.setdefault(n, []).append(group)

    unassigned = all_names - set(assigned)
    if unassigned:
        failures.append(f"{env_name}: unassigned tools {sorted(unassigned)}")

    duplicated = {n: g for n, g in assigned.items() if len(g) > 1}
    if duplicated:
        failures.append(f"{env_name}: tools in >1 group {duplicated}")

    # -- placement ---------------------------------------------------------
    for tool, want in EXPECTED_PLACEMENT.items():
        if tool not in all_names:
            continue  # domain simply does not have this tool
        got = assigned.get(tool, [])
        if got != [want]:
            failures.append(
                f"{env_name}: {tool} should be in '{want}', found in {got}"
            )

    return failures


if __name__ == "__main__":
    failures = []
    for domain in DOMAINS:
        failures += check_domain(domain)

    print()
    if failures:
        print(f"FAIL ({len(failures)})")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("OK: partition is complete, disjoint, and correctly placed")
