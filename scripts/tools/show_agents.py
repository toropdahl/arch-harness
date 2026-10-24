#!/usr/bin/env python3
"""Show exactly what every agent in a multi-agent arm sees. No API calls.

Prints, per role: its tools, the size and slice of domain policy it receives,
and whether that policy still contains instructions it cannot follow. Then
runs one mock delegation through the real delegation shim with a stub model,
so the hand-off path is exercised without a network.

Usage:
    python scripts/tools/show_agents.py                      # both layouts
    python scripts/tools/show_agents.py --layout orchestrator_writes
    python scripts/tools/show_agents.py --env airline --full-prompt supervisor
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness.architectures import langgraph_multi as lm          # noqa: E402
from harness.architectures.multi_common import (                 # noqa: E402
    LOOKUP, ORCHESTRATOR_WRITES, STRICT, SUPERVISOR, TRANSACTION,
    TRANSACTION_READS, TRANSACTION_VERIFY, WORKERS_FOR_LAYOUT, partition_tools, policy_for_role,
    supervisor_prompt, tools_for_role, worker_prompt,
)
# phrases a worker cannot act on: it has no customer and no identity tools
IMPOSSIBLE_FOR_WORKER = ("authenticate", "user identity", "ask the user",
                         "transfer the user")


class FakeSession:
    """Stands in for TauSession. Records tool calls instead of stepping an env."""

    def __init__(self, tools_info, wiki):
        self.tools_info, self.wiki = tools_info, wiki
        self.calls, self.log = [], []

    def call_tool(self, name, kwargs):
        self.calls.append((name, kwargs))
        return f'(mock) {name} ok'

    def log_delegation_start(self, role, instruction):
        self.log.append(("start", role, instruction))

    def log_delegation_end(self, role, report):
        self.log.append(("end", role, report))


def load_env(env_name):
    wiki = __import__(f"tau_bench.envs.{env_name}.wiki", fromlist=["WIKI"]).WIKI
    tools = __import__(f"tau_bench.envs.{env_name}.tools",
                       fromlist=["ALL_TOOLS"]).ALL_TOOLS
    return wiki, [t.get_info() for t in tools]


def report_layout(layout, wiki, tools_info):
    print(f"\n{'='*74}\nLAYOUT: {layout}\n{'='*74}")
    groups = partition_tools(tools_info)
    roles = [SUPERVISOR, *WORKERS_FOR_LAYOUT[layout]]

    for role in roles:
        tools = [t["function"]["name"] for t in tools_for_role(groups, role, layout)]
        policy = policy_for_role(role, wiki)
        prompt = (supervisor_prompt(layout, wiki) if role == SUPERVISOR
                  else worker_prompt(role, wiki))
        bad = [p for p in IMPOSSIBLE_FOR_WORKER if p in policy.lower()]
        writes = [t for t in tools if t.startswith(
            ("cancel_", "exchange_", "modify_", "return_", "book_", "update_", "send_"))]
        print(f"\n  {role.upper()}")
        print(f"    tools ({len(tools)}): {', '.join(tools) or '-'}")
        print(f"    write tools: {', '.join(writes) or 'NONE'}")
        print(f"    policy: {len(policy)} chars "
              f"({100*len(policy)//len(wiki)}% of full)")
        print(f"    full system prompt: {len(prompt)} chars")
        if role != SUPERVISOR:
            print(f"    unfollowable instructions left in policy: "
                  f"{bad if bad else 'none'}")
    missing = [r for r in (LOOKUP, TRANSACTION) if r not in roles]
    if missing:
        print(f"\n  (no {', '.join(missing)} worker under this layout)")


def mock_delegation(layout, wiki, tools_info):
    """Drive the real delegation shim with a stub agent -- no network."""
    print(f"\n  --- mock delegation through the real shim ({layout}) ---")
    session = FakeSession(tools_info, wiki)

    class StubMsg:
        content = ("Order #W2378156 is delivered. Smart Thermostat item_id "
                   "4983901480, Mechanical Keyboard item_id 1151293680.")

    class StubAgent:
        """Mimics a compiled create_agent: state dict in, state dict out."""
        def invoke(self, state):
            session.call_tool("get_order_details", {"order_id": "#W2378156"})
            return {"messages": [*state["messages"], StubMsg()]}

    workers = {r: StubAgent() for r in WORKERS_FOR_LAYOUT[layout]}
    for tool in lm._make_delegation_tools(workers, session, layout):
        out = tool.func(instruction="Look up order #W2378156 for Yusuf Rossi")
        print(f"    {tool.name} -> {out[:72]}")
    print(f"    tools reaching the session: {[n for n, _ in session.calls]}")
    print(f"    delegation log: {[(k, r) for k, r, _ in session.log]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="retail", choices=("retail", "airline"))
    ap.add_argument("--layout", default="all",
                    choices=(STRICT, ORCHESTRATOR_WRITES, TRANSACTION_READS,
                             TRANSACTION_VERIFY, "all"))
    ap.add_argument("--full-prompt", default=None,
                    choices=(SUPERVISOR, LOOKUP, TRANSACTION),
                    help="also dump this role's entire system prompt")
    args = ap.parse_args()

    wiki, tools_info = load_env(args.env)
    layouts = ((STRICT, ORCHESTRATOR_WRITES, TRANSACTION_READS,
                TRANSACTION_VERIFY) if args.layout == "all" else (args.layout,))
    print(f"env={args.env}  tools={len(tools_info)}  wiki={len(wiki)} chars")

    for layout in layouts:
        report_layout(layout, wiki, tools_info)
        mock_delegation(layout, wiki, tools_info)
        if args.full_prompt:
            role = args.full_prompt
            if role not in (SUPERVISOR, *WORKERS_FOR_LAYOUT[layout]):
                continue
            prompt = (supervisor_prompt(layout, wiki) if role == SUPERVISOR
                      else worker_prompt(role, wiki))
            print(f"\n  ----- full system prompt: {role} ({layout}) -----")
            print("\n".join("    " + ln for ln in prompt.splitlines()))


if __name__ == "__main__":
    main()
