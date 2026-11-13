#!/usr/bin/env python3
"""Offline test of the rules that stop the two handoff agents passing the
conversation back and forth (notes/2026-11-04-handoff-arm.md, deviation 5),
in both frameworks. No API keys: the scripted mock model of mock_openai.

    bounce   the action agent tries to hand straight back after receiving
             the conversation. Refused (one handoff per customer message),
             it reads the refusal as a tool result in its own context,
             replies itself, and the episode still ends at reward 1.0 with
             one handoff and one refusal in the log
    cap      with max_delegations=1 the first handoff uses the cap; the next
             one is refused with the cap message and the episode goes on
    runaway  an agent that calls its handoff tool again after every refusal
             is stopped by the per-turn call budget (LangGraph:
             GraphRecursionError, SDK: MaxTurnsExceeded; the episode is an
             agent_error), not by the episode clock and not by the script
             running out

Until 7 Nov 2026 the SDK crashed instead of refusing: its handoff tool is
hidden while a rule applies, and a call to it raised ModelBehaviorError
("Tool transfer_to_triage_agent not found in agent action_agent"), 3 of 345
GPU-simulator episodes. And LangGraph re-invoked a refused agent with a fresh
budget every time, so a runaway was bounded by the episode clock alone.

Run:  python tests/test_handoff_refusal.py
      python tests/test_handoff_refusal.py --framework langgraph
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_openai import MockOpenAIServer, text_response, tool_call_response

AGENT_MODEL = "mock-agent"
TASK_INDEX = 0
OPENING = "Hi, I'm Yusuf Rossi, zip 19122. I need to exchange two items."
MAX_TURNS = 10
HANDOFF = tool_call_response("transfer_to_action_agent",
                             {"note": "Exchange; ids in tool output."})
BOUNCE = tool_call_response("transfer_to_triage_agent",
                            {"note": "Please take this back."})
CONFIRM = text_response("Shall I go ahead with the exchange?")
DONE = text_response("Your exchange has been processed. Anything else?")


def ground_truth(task_index: int) -> tuple[list[dict], list[dict]]:
    """(read calls, write calls) scripted from a task's ground truth."""
    from tau_bench.envs import get_env
    from tau_bench.types import RESPOND_ACTION_NAME
    from harness.architectures.roles import READ_PREFIXES

    env = get_env("retail", user_strategy="human", user_model="gpt-4o",
                  task_split="test", user_provider="openai",
                  task_index=task_index)
    actions = [a for a in env.tasks[task_index].actions
               if a.name != RESPOND_ACTION_NAME]
    return ([tool_call_response(a.name, a.kwargs) for a in actions
             if a.name.startswith(READ_PREFIXES)],
            [tool_call_response(a.name, a.kwargs) for a in actions
             if not a.name.startswith(READ_PREFIXES)])


def role_of(body: dict) -> str:
    """Triage is the agent offered the search tools. The handoff tool names
    cannot tell the roles apart here: the SDK hides an agent's handoff tool
    while a handoff would be refused, which is the case under test."""
    from harness.architectures.roles import ACTION, TRIAGE
    names = {(t.get("function") or {}).get("name", "")
             for t in body.get("tools") or []}
    return TRIAGE if any(n.startswith("find_") for n in names) else ACTION


class RecordingServer(MockOpenAIServer):
    """Keeps every agent request body per role: what the model saw."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bodies: dict[str, list[dict]] = {}

    def _respond(self, body: dict) -> dict:
        if body.get("model") == self.agent_model:
            with self._lock:
                self.bodies.setdefault(role_of(body), []).append(body)
        return super()._respond(body)


def run(framework: str, scripts: dict, max_delegations: int = 20,
        user_replies: list[str] | None = None):
    from harness.architectures import get_solver
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    server = RecordingServer(AGENT_MODEL, [], OPENING, role_scripts=scripts,
                             role_of=role_of,
                             user_replies=user_replies or []).start()
    # the tau-bench user simulator (litellm) goes to the mock too
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_BASE", "OPENAI_API_KEY")}
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name=f"handoff_refusal_{framework}", framework=framework,
            architecture="multi_handoff", env="retail",
            task_indices=[TASK_INDEX], max_turns=MAX_TURNS,
            max_delegations=max_delegations,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
        )
        rec = _run_episode(cfg, get_solver(framework, "multi_handoff"),
                           TASK_INDEX, trial=0)
    finally:
        server.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return rec, server


def refusals(rec) -> list[str]:
    return [s["note"] for s in rec["trajectory"]
            if s["role"] == "delegation_refused"]


def saw_tool_result(server, role: str, text: str) -> bool:
    """Did any request of this role carry text as a tool result?"""
    return any(m.get("role") == "tool" and m.get("content") == text
               for body in server.bodies.get(role, [])
               for m in body.get("messages", []))


def report(name: str, rec, failures: list[str]) -> bool:
    print(f"=== {name}: reward={rec['reward']} "
          f"terminated_by={rec['terminated_by']} "
          f"handoffs={rec['n_delegations']} "
          f"refused={rec['n_delegations_refused']} "
          f"llm_calls={rec['metrics']['n_llm_calls']}")
    if failures:
        print("    FAIL")
        for f in failures:
            print("      - " + f.replace("\n", "\n        "))
        return False
    print("    PASS")
    return True


def clean(rec, server, handoffs: int, refused: int) -> list[str]:
    f = []
    if rec["error"]:
        f.append("solver raised:\n" + rec["error"])
    if rec["reward"] != 1.0:
        f.append(f"reward {rec['reward']} != 1.0")
    if rec["n_delegations"] != handoffs:
        f.append(f"n_delegations {rec['n_delegations']} != {handoffs}")
    if rec["n_delegations_refused"] != refused:
        f.append(f"n_delegations_refused {rec['n_delegations_refused']} "
                 f"!= {refused}")
    if server.overruns:
        f.append(f"roles overran their script: {server.overruns}")
    return f


def check_bounce(framework: str) -> bool:
    from harness.architectures.prompts import (HANDOFF_REFUSED_TURN,
                                               HANDOFF_REFUSED_TURN_NOTE)
    from harness.architectures.roles import ACTION, TRIAGE

    reads, writes = ground_truth(TASK_INDEX)
    scripts = {TRIAGE: reads + [HANDOFF],
               ACTION: [BOUNCE, CONFIRM] + writes + [DONE]}
    rec, server = run(framework, scripts, user_replies=["Yes, go ahead."])
    f = clean(rec, server, handoffs=1, refused=1)
    if refusals(rec) != [HANDOFF_REFUSED_TURN_NOTE]:
        f.append(f"refusal log {refusals(rec)} != "
                 f"[{HANDOFF_REFUSED_TURN_NOTE!r}]")
    # the action agent's requests: the note (3 messages), then the refusal it
    # has to read (its call and the result: 5), then its reply and the
    # customer's answer (7)
    seen = server.msgs_seen.get(ACTION) or []
    if seen[:3] != [3, 5, 7]:
        f.append(f"action agent's requests carried {seen[:3]} messages, "
                 f"expected [3, 5, 7]: the refusal did not reach it as a "
                 f"tool result in its own context")
    if not saw_tool_result(server, ACTION, HANDOFF_REFUSED_TURN):
        f.append("the action agent never saw HANDOFF_REFUSED_TURN verbatim")
    return report(f"{framework} / bounce", rec, f)


def check_cap(framework: str) -> bool:
    from harness.architectures.prompts import HANDOFF_REFUSED_CAP
    from harness.architectures.roles import ACTION, TRIAGE

    reads, writes = ground_truth(TASK_INDEX)
    scripts = {TRIAGE: reads + [HANDOFF],
               ACTION: [CONFIRM, BOUNCE] + writes + [DONE]}
    rec, server = run(framework, scripts, max_delegations=1,
                      user_replies=["Yes, go ahead."])
    f = clean(rec, server, handoffs=1, refused=1)
    if refusals(rec) != ["delegation cap of 1 reached"]:
        f.append(f"refusal log {refusals(rec)} != ['delegation cap of 1 "
                 f"reached']")
    want = HANDOFF_REFUSED_CAP.format(max_delegations=1)
    if not saw_tool_result(server, ACTION, want):
        f.append("the action agent never saw HANDOFF_REFUSED_CAP verbatim")
    return report(f"{framework} / cap", rec, f)


def check_runaway(framework: str) -> bool:
    from harness.architectures import agent_call_budget
    from harness.architectures.roles import ACTION, TRIAGE

    reads, _ = ground_truth(TASK_INDEX)
    budget = agent_call_budget(MAX_TURNS)
    # far more bounces than the budget allows; the script must not run out
    scripts = {TRIAGE: reads + [HANDOFF], ACTION: [BOUNCE] * (4 * budget)}
    rec, server = run(framework, scripts)
    f = []
    if rec["terminated_by"] != "agent_error":
        f.append(f"terminated_by {rec['terminated_by']} != agent_error: the "
                 f"per-turn budget did not stop the runaway")
    if server.overruns:
        f.append(f"the script ran out before the budget did: "
                 f"{server.overruns}")
    # budget cycles of call + tool, then one more call that the limit cuts
    # before its tool runs: the same allowance the single agent's limit gives
    action_calls = sum(1 for c in rec["calls"] if c["role"] == ACTION)
    if action_calls > budget + 1:
        f.append(f"the action agent made {action_calls} model calls in one "
                 f"customer turn; the budget is {budget}")
    if rec["n_delegations_refused"] < 2:
        f.append(f"only {rec['n_delegations_refused']} refusals logged")
    print(f"    action agent: {action_calls} model calls, budget {budget}")
    return report(f"{framework} / runaway", rec, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", default="both",
                    choices=("langgraph", "openai_sdk", "both"))
    args = ap.parse_args()
    frameworks = (("langgraph", "openai_sdk") if args.framework == "both"
                  else (args.framework,))
    results = {}
    for fw in frameworks:
        results[f"{fw}/bounce"] = check_bounce(fw)
        results[f"{fw}/cap"] = check_cap(fw)
        results[f"{fw}/runaway"] = check_runaway(fw)
    print("\nRESULT:", results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
