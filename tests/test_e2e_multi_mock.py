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
      python tests/test_e2e_multi_mock.py --fanout     # multi_fanout (langgraph)
      python tests/test_e2e_multi_mock.py --handoff --framework both
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_openai import (MockOpenAIServer, parallel_tool_calls_response,
                         text_response, tool_call_response)

from harness.architectures.multi_common import (
    LOOKUP, MEMORY_DIGEST, MEMORY_FULL, MEMORY_NONE, ORCHESTRATOR_WRITES,
    READ_PREFIXES, STRICT, SUPERVISOR, TRANSACTION, TRANSACTION_READS,
    TRANSACTION_VERIFY,
)

MEMORY_LEDGER = "ledger"   # digest conversation + attempt ledger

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


def build_scripts(task_index: int, layout: str,
                  split_lookup: bool = False) -> dict[str, list[dict]]:
    """One script per role. Each entry is one model response.

    split_lookup sends two lookup delegations instead of one, which is what
    gives a stateful worker a second turn to remember anything into.
    """
    reads, writes = ground_truth_actions(task_index)
    report = text_response("STATUS: DONE\nFACTS: see tool output\nMISSING: NONE")

    if split_lookup:
        half = max(1, len(reads) // 2)
        lookup_script = (
            [tool_call_response(a.name, a.kwargs) for a in reads[:half]]
            + [report]
            + [tool_call_response(a.name, a.kwargs) for a in reads[half:]]
            + [report])
    else:
        lookup_script = [tool_call_response(a.name, a.kwargs)
                         for a in reads] + [report]
    scripts: dict[str, list[dict]] = {LOOKUP: lookup_script}
    n_lookups = 2 if split_lookup else 1
    lookups = [tool_call_response(
        "call_lookup_agent",
        {"instruction": f"Look up the order and items (part {i})."})
        for i in range(1, n_lookups + 1)]

    if layout == ORCHESTRATOR_WRITES:
        # the supervisor performs the writes itself
        scripts[SUPERVISOR] = (
            lookups
            + [tool_call_response(a.name, a.kwargs) for a in writes]
            + [text_response("Your exchange has been processed. Anything else?")]
        )
    else:
        scripts[SUPERVISOR] = lookups + [
            tool_call_response("call_transaction_agent",
                               {"instruction": "Perform the exchange."}),
            text_response("Your exchange has been processed. Anything else?"),
        ]
        scripts[TRANSACTION] = (
            [tool_call_response(a.name, a.kwargs) for a in writes] + [report]
        )
    return scripts


def run(framework: str, layout: str, task_index: int,
        memory: str = MEMORY_NONE):
    from harness.architectures import get_solver
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    architecture = {
        (STRICT, MEMORY_NONE): "multi_homogeneous",
        (STRICT, MEMORY_FULL): "multi_stateful_full",
        (STRICT, MEMORY_DIGEST): "multi_stateful_digest",
        (STRICT, MEMORY_LEDGER): "multi_stateful_ledger",
        (ORCHESTRATOR_WRITES, MEMORY_NONE): "multi_orchestrator_writes",
        (TRANSACTION_READS, MEMORY_NONE): "multi_transaction_reads",
        (TRANSACTION_VERIFY, MEMORY_NONE): "multi_transaction_verify",
    }[(layout, memory)]
    scripts = build_scripts(task_index, layout, split_lookup=True)
    server = MockOpenAIServer(AGENT_MODEL, [], OPENING,
                              role_scripts=scripts).start()
    # point the tau-bench user simulator (litellm) at the mock too
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name=f"e2e_multi_{framework}_{layout}_{memory}",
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


def check_fanout(task_index: int) -> bool:
    """multi_fanout: one call_lookup_agents call fans the reads out over
    several fresh workers, then the transaction worker writes.

    Beyond the strict checks in check(): every fan-out task must reach its own
    worker starting from the same context size (no worker inherits another's
    reads), and the delegation count must be one per task plus the write.

    The first task issues its reads plus extra calls IN ONE TURN, past the
    tool-call budget, as qwen did in the first smoke run. The calls past the
    budget must be refused before env.step, so the reward is unaffected.
    """
    from harness.architectures import FANOUT_WORKER_STEPS, get_solver
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    print(f"=== langgraph / multi_fanout / task {task_index}")
    reads, writes = ground_truth_actions(task_index)
    report = text_response("STATUS: DONE\nFACTS: see tool output\nMISSING: NONE")
    size = FANOUT_WORKER_STEPS   # sequential tasks use the full budget
    chunks = [reads[i:i + size] for i in range(0, len(reads), size)]
    first = chunks[0]
    user_id = next((a.kwargs["user_id"] for a in reads if "user_id" in a.kwargs),
                   "yusuf_rossi_9620")
    extra = [("get_user_details", {"user_id": user_id})] * (
        FANOUT_WORKER_STEPS - len(first) + 2)
    scripts = {
        LOOKUP: ([parallel_tool_calls_response(
                     [(a.name, a.kwargs) for a in first] + extra), report]
                 # later tasks: the full budget sequentially, then a call past
                 # it (refused) and a think, as qwen does, before the report
                 + [step for chunk in chunks[1:]
                    for step in [tool_call_response(a.name, a.kwargs)
                                 for a in chunk]
                    + [tool_call_response(chunk[0].name, chunk[0].kwargs),
                       tool_call_response("think", {"thought": "done"}),
                       report]]),
        SUPERVISOR: [
            tool_call_response("call_lookup_agents", {"tasks": [
                f"Look up entity {i}." for i in range(1, len(chunks) + 1)]}),
            tool_call_response("call_transaction_agent",
                               {"instruction": "Perform the exchange."}),
            text_response("Your exchange has been processed. Anything else?"),
        ],
        TRANSACTION: [tool_call_response(a.name, a.kwargs)
                      for a in writes] + [report],
    }
    server = MockOpenAIServer(AGENT_MODEL, [], OPENING,
                              role_scripts=scripts).start()
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name="e2e_multi_langgraph_fanout", framework="langgraph",
            architecture="multi_fanout", env="retail",
            task_indices=[task_index], max_turns=10,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
        )
        rec = _run_episode(cfg, get_solver("langgraph", "multi_fanout"),
                           task_index, trial=0)
    finally:
        server.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print(f"    reward={rec['reward']}  terminated_by={rec['terminated_by']}  "
          f"delegations={rec['n_delegations']}  fan-out tasks={len(chunks)}")
    failures = []
    if rec["error"]:
        failures.append("solver raised:\n" + rec["error"])
    if rec["reward"] != 1.0:
        failures.append(f"reward {rec['reward']} != 1.0")
    if rec["n_delegations"] != len(chunks) + 1:
        failures.append(f"n_delegations {rec['n_delegations']} "
                        f"!= {len(chunks) + 1}")
    if server.overruns:
        failures.append(f"roles overran their script: {server.overruns}")
    # each fan-out task starts a fresh worker: the first request of every
    # task carries the same number of messages
    seen = server.msgs_seen.get(LOOKUP, [])
    starts, k = [], 0
    for i, chunk in enumerate(chunks):
        starts.append(seen[k] if k < len(seen) else None)
        k += 2 if i == 0 else len(chunk) + 3
    if len(set(starts)) != 1 or None in starts:
        failures.append(f"fan-out workers did not start fresh: {starts}")
    # the budget: tool calls that reached env inside the first delegation
    traj, inside, n_first = rec["trajectory"], False, 0
    for s in traj:
        if s["role"] == "delegation_start":
            inside = s["worker"] == LOOKUP
        elif s["role"] == "delegation_end":
            if inside:
                break
        elif inside and s.get("name"):
            n_first += 1
    print(f"    first task: {len(first) + len(extra)} calls issued in one turn, "
          f"{n_first} reached env (budget {FANOUT_WORKER_STEPS})")
    if n_first != FANOUT_WORKER_STEPS:
        failures.append(f"first fan-out task ran {n_first} tool calls; "
                        f"budget is {FANOUT_WORKER_STEPS}")
    lookup_ends = [s for s in rec["trajectory"]
                   if s["role"] == "delegation_end" and s["worker"] == LOOKUP]
    for e in lookup_ends:
        if e["report"].startswith("Error: the lookup agent hit"):
            failures.append(f"a fan-out task ran out of steps: {e['report']}")
    if len(lookup_ends) != len(chunks):
        failures.append(f"{len(lookup_ends)} lookup delegations logged, "
                        f"expected {len(chunks)}")
    if failures:
        print("    FAIL")
        for f in failures:
            print("      - " + f.replace("\n", "\n        "))
        return False
    print("    PASS")
    return True


def check_handoff(framework: str, task_index: int) -> bool:
    """multi_handoff: triage does the reads and hands off; action asks the
    customer to confirm, then does the writes and replies.

    Beyond the strict checks in check(): the action agent's first request must
    carry only the customer transcript and the handoff note -- none of
    triage's tool calls or output, which is the whole point of the arm -- and
    after the customer's next message it must continue from that same context
    (the SDK's to_input_list must not bring the pre-handoff history back).
    """
    from harness.architectures import get_solver
    from harness.architectures.roles import ACTION, TRIAGE
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    print(f"=== {framework} / multi_handoff / task {task_index}")
    reads, writes = ground_truth_actions(task_index)
    scripts = {
        TRIAGE: [tool_call_response(a.name, a.kwargs) for a in reads]
                + [tool_call_response("transfer_to_action_agent",
                                      {"note": "Exchange; ids in tool output."})],
        ACTION: [text_response("Shall I go ahead with the exchange?")]
                + [tool_call_response(a.name, a.kwargs) for a in writes]
                + [text_response("Your exchange has been processed. "
                                 "Anything else?")],
    }

    def role_of(body: dict) -> str:
        names = {(t.get("function") or {}).get("name")
                 for t in body.get("tools") or []}
        return TRIAGE if "transfer_to_action_agent" in names else ACTION

    server = MockOpenAIServer(AGENT_MODEL, [], OPENING, role_scripts=scripts,
                              role_of=role_of,
                              user_replies=["Yes, go ahead."]).start()
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name=f"e2e_multi_{framework}_handoff", framework=framework,
            architecture="multi_handoff", env="retail",
            task_indices=[task_index], max_turns=10,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
        )
        rec = _run_episode(cfg, get_solver(framework, "multi_handoff"),
                           task_index, trial=0)
    finally:
        server.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    roles = {c["role"] for c in rec["calls"]}
    print(f"    reward={rec['reward']}  terminated_by={rec['terminated_by']}  "
          f"handoffs={rec['n_delegations']}  tool_calls={rec['n_tool_calls']}")
    print(f"    messages per request: {server.msgs_seen}")
    failures = []
    if rec["error"]:
        failures.append("solver raised:\n" + rec["error"])
    if rec["reward"] != 1.0:
        failures.append(f"reward {rec['reward']} != 1.0")
    if rec["n_delegations"] != 1:
        failures.append(f"n_delegations {rec['n_delegations']} != 1 handoff")
    if roles != {TRIAGE, ACTION}:
        failures.append(f"metered roles {sorted(roles)} != triage, action")
    if server.overruns:
        failures.append(f"roles overran their script: {server.overruns}")
    # system prompt + customer opening + handoff note, nothing of triage's
    seen = server.msgs_seen.get(ACTION) or []
    if seen[:1] != [3]:
        failures.append(f"action agent started with {seen[:1]} messages, "
                        f"expected 3: it inherited triage's tool history")
    # ... + its question to the customer + the customer's answer
    if seen[1:2] != [5]:
        failures.append(f"action agent's second turn carried {seen[1:2]} "
                        f"messages, expected 5: its context was not continued "
                        f"from the handoff")
    handoffs = [s for s in rec["trajectory"] if s["role"] == "handoff"]
    if [(h["from"], h["to"]) for h in handoffs] != [(TRIAGE, ACTION)]:
        failures.append(f"handoff log wrong: {handoffs}")
    if failures:
        print("    FAIL")
        for f in failures:
            print("      - " + f.replace("\n", "\n        "))
        return False
    print("    PASS")
    return True


def check(framework: str, layout: str, task_index: int,
          memory: str = MEMORY_NONE) -> bool:
    print(f"=== {framework} / {layout} / memory={memory} / task {task_index}")
    rec, server = run(framework, layout, task_index, memory)
    roles = {c["role"] for c in rec["calls"]}
    expected_roles = ({SUPERVISOR, LOOKUP} if layout == ORCHESTRATOR_WRITES
                      else {SUPERVISOR, LOOKUP, TRANSACTION})
    expected_delegations = 2 if layout == ORCHESTRATOR_WRITES else 3

    print(f"    reward={rec['reward']}  terminated_by={rec['terminated_by']}  "
          f"delegations={rec['n_delegations']}  tool_calls={rec['n_tool_calls']}")
    print(f"    llm calls by role: "
          f"{ {r: sum(1 for c in rec['calls'] if c['role'] == r) for r in sorted(roles)} }")
    print(f"    mock served: {server.served}")
    print(f"    messages per lookup request: {server.msgs_seen.get(LOOKUP)}")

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

    # memory check: split the lookup worker's requests into delegations (a
    # delegation boundary is where the message count drops) and compare how
    # much context each one STARTED with. Stateless must restart at the same
    # size; stateful must start larger because its history was prepended.
    seen = server.msgs_seen.get(LOOKUP, [])
    reads, _ = ground_truth_actions(task_index)
    first_delegation_requests = max(1, len(reads) // 2) + 1   # reads + report
    if len(seen) <= first_delegation_requests:
        failures.append(f"only one lookup delegation reached the model "
                        f"({len(seen)} requests); memory cannot be exercised")
    else:
        first, second = seen[0], seen[first_delegation_requests]
        if memory == MEMORY_NONE and second != first:
            failures.append(f"stateless worker carried context between "
                            f"delegations: started at {first} then {second}")
        if memory != MEMORY_NONE and second <= first:
            failures.append(f"stateful worker ({memory}) did not carry "
                            f"history: started at {first} then {second}")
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
                             TRANSACTION_VERIFY, "all"))
    ap.add_argument("--memory", default=MEMORY_NONE,
                    choices=(MEMORY_NONE, MEMORY_FULL, MEMORY_DIGEST,
                             MEMORY_LEDGER, "all"))
    ap.add_argument("--task", type=int, default=TASK_INDEX)
    ap.add_argument("--fanout", action="store_true",
                    help="test multi_fanout only (langgraph)")
    ap.add_argument("--handoff", action="store_true",
                    help="test multi_handoff only (--framework, or both)")
    args = ap.parse_args()
    if args.fanout:
        sys.exit(0 if check_fanout(args.task) else 1)
    if args.handoff:
        fws = (("langgraph", "openai_sdk") if args.framework == "both"
               else (args.framework,))
        sys.exit(0 if all([check_handoff(fw, args.task) for fw in fws]) else 1)

    frameworks = (("openai_sdk", "langgraph") if args.framework == "both"
                  else (args.framework,))
    layouts = ((STRICT, ORCHESTRATOR_WRITES, TRANSACTION_READS,
                TRANSACTION_VERIFY) if args.layout == "all" else (args.layout,))

    memories = ((MEMORY_NONE, MEMORY_DIGEST, MEMORY_FULL, MEMORY_LEDGER)
                if args.memory == "all" else (args.memory,))
    results = {}
    for fw in frameworks:
        for lo in layouts:
            for mem in memories:
                if mem != MEMORY_NONE and lo != STRICT:
                    continue  # memory arms are registered on strict only
                results[f"{fw}/{lo}/{mem}"] = check(fw, lo, args.task, mem)
    print("\nRESULT:", results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
