#!/usr/bin/env python3
"""Strict offline end-to-end test for the multi-agent arms. No API keys.

A scripted mock model plays all three roles -- supervisor, lookup worker,
transaction worker -- replaying a task's ground-truth actions through the real
harness path:

    runner -> solver -> supervisor -> delegation tool -> worker
           -> tool shims -> env.step -> session.respond
           -> user simulator (mock) -> ###STOP### -> reward

The mock tells the roles apart by the tools each request was offered, because
in a homogeneous run every role shares one model name.

Strict, in the sense that it fails on anything short of a clean episode:

    * no exception may escape the solver (terminated_by must not be agent_error)
    * tau-bench's reward must be exactly 1.0
    * both workers must actually have been delegated to
    * every role must have been metered separately
    * no role may overrun its script (that would mean the agent took more
      turns than the architecture should need)

Run:  python tests/test_e2e_multi_mock.py
      python tests/test_e2e_multi_mock.py --framework langgraph
      python tests/test_e2e_multi_mock.py --layout orchestrator_writes
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_openai import MockOpenAIServer, text_response, tool_call_response

from harness.architectures.multi_common import (
    LOOKUP, ORCHESTRATOR_WRITES, READ_PREFIXES, STRICT, SUPERVISOR,
    TRANSACTION, TRANSACTION_READS,
)

AGENT_MODEL = "mock-agent"
TASK_INDEX = 0
OPENING = "Hi, I'm Yusuf Rossi, zip 19122. I need to exchange two items."


def ground_truth_actions(task_index: int):
    """(read actions, write actions) from a task's ground truth."""
    from tau_bench.envs import get_env
    from tau_bench.types import RESPOND_ACTION_NAME

    env = get_env("retail", user_strategy="human", user_model="gpt-4o",
                  task_split="test", user_provider="openai",
                  task_index=task_index)
    actions = [a for a in env.tasks[task_index].actions
               if a.name != RESPOND_ACTION_NAME]
    reads = [a for a in actions if a.name.startswith(READ_PREFIXES)]
    writes = [a for a in actions if not a.name.startswith(READ_PREFIXES)]
    return reads, writes


def build_scripts(task_index: int, layout: str) -> dict[str, list[dict]]:
    """One script per role. Each entry is one model response."""
    reads, writes = ground_truth_actions(task_index)
    report = text_response("STATUS: DONE\nFACTS: see tool output\nMISSING: NONE")

    scripts: dict[str, list[dict]] = {
        LOOKUP: [tool_call_response(a.name, a.kwargs) for a in reads] + [report],
    }
    if layout == ORCHESTRATOR_WRITES:
        # the supervisor performs the writes itself
        scripts[SUPERVISOR] = (
            [tool_call_response("call_lookup_agent",
                                {"instruction": "Look up the order and items."})]
            + [tool_call_response(a.name, a.kwargs) for a in writes]
            + [text_response("Your exchange has been processed. Anything else?")]
        )
    else:
        scripts[SUPERVISOR] = [
            tool_call_response("call_lookup_agent",
                               {"instruction": "Look up the order and items."}),
            tool_call_response("call_transaction_agent",
                               {"instruction": "Perform the exchange."}),
            text_response("Your exchange has been processed. Anything else?"),
        ]
        scripts[TRANSACTION] = (
            [tool_call_response(a.name, a.kwargs) for a in writes] + [report]
        )
    return scripts


def run(framework: str, layout: str, task_index: int):
    from harness.architectures import get_solver
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    architecture = {STRICT: "multi_homogeneous",
                    ORCHESTRATOR_WRITES: "multi_orchestrator_writes",
                    TRANSACTION_READS: "multi_transaction_reads"}[layout]
    scripts = build_scripts(task_index, layout)
    server = MockOpenAIServer(AGENT_MODEL, [], OPENING,
                              role_scripts=scripts).start()
    # point the tau-bench user simulator (litellm) at the mock too
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name=f"e2e_multi_{framework}_{layout}",
            framework=framework,
            architecture=architecture,
            env="retail",
            task_indices=[task_index],
            max_turns=10,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
        )
        record = _run_episode(cfg, get_solver(framework, architecture),
                              task_index, trial=0)
    finally:
        server.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return record, server


def check(framework: str, layout: str, task_index: int) -> bool:
    print(f"=== {framework} / {layout} / task {task_index}")
    rec, server = run(framework, layout, task_index)
    roles = {c["role"] for c in rec["calls"]}
    expected_roles = ({SUPERVISOR, LOOKUP} if layout == ORCHESTRATOR_WRITES
                      else {SUPERVISOR, LOOKUP, TRANSACTION})
    expected_delegations = 1 if layout == ORCHESTRATOR_WRITES else 2

    print(f"    reward={rec['reward']}  terminated_by={rec['terminated_by']}  "
          f"delegations={rec['n_delegations']}  tool_calls={rec['n_tool_calls']}")
    print(f"    llm calls by role: "
          f"{ {r: sum(1 for c in rec['calls'] if c['role'] == r) for r in sorted(roles)} }")
    print(f"    mock served: {server.served}")

    failures = []
    if rec["error"]:
        failures.append("solver raised:\n" + rec["error"])
    if rec["terminated_by"] == "agent_error":
        failures.append("terminated_by == agent_error")
    if rec["reward"] != 1.0:
        failures.append(f"reward {rec['reward']} != 1.0")
    if rec["n_delegations"] != expected_delegations:
        failures.append(f"n_delegations {rec['n_delegations']} "
                        f"!= {expected_delegations}")
    if roles != expected_roles:
        failures.append(f"metered roles {sorted(roles)} "
                        f"!= {sorted(expected_roles)}")
    if server.overruns:
        failures.append(f"roles overran their script: {server.overruns}")
    # the delegation log must pair up
    traj = rec["trajectory"]
    starts = [s for s in traj if s["role"] == "delegation_start"]
    ends = [s for s in traj if s["role"] == "delegation_end"]
    if len(starts) != len(ends) != expected_delegations:
        failures.append(f"delegation log unbalanced: "
                        f"{len(starts)} starts, {len(ends)} ends")

    if failures:
        print("    FAIL")
        for f in failures:
            print("      - " + f.replace("\n", "\n        "))
        return False
    print("    PASS")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", default="openai_sdk",
                    choices=("openai_sdk", "langgraph", "both"))
    ap.add_argument("--layout", default=STRICT,
                    choices=(STRICT, ORCHESTRATOR_WRITES, TRANSACTION_READS,
                             "all"))
    ap.add_argument("--task", type=int, default=TASK_INDEX)
    args = ap.parse_args()

    frameworks = (("openai_sdk", "langgraph") if args.framework == "both"
                  else (args.framework,))
    layouts = ((STRICT, ORCHESTRATOR_WRITES, TRANSACTION_READS)
               if args.layout == "all" else (args.layout,))

    results = {}
    for fw in frameworks:
        for lo in layouts:
            results[f"{fw}/{lo}"] = check(fw, lo, args.task)
    print("\nRESULT:", results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
