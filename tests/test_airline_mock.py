"""Airline domain and the configurable user simulator, with no API keys.

A scripted mock model replays one airline task's ground-truth actions through
the real harness, for each airline arm and both frameworks:

    single            the whole script, plus one padded read at 2000 tokens
    multi_homogeneous supervisor -> lookup (reads) -> transaction (writes)
    multi_handoff     triage (reads) -> transfer_to_action_agent -> action

tau-bench's database-hash reward must come out as exactly 1.0. The user
simulator is reached only through cfg.user_base_url (OPENAI_API_BASE is
unset), so user_sim.configure_user_simulator is what routes it, and its cost
must be the SUM over every simulator call, not the last call's.

Offline checks on top: airline prompts and delegation tools use airline's
nouns, the handoff partition, config defaults, and results-dir naming.

Run:  python tests/test_airline_mock.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mock_openai import MockOpenAIServer, text_response, tool_call_response

AGENT_MODEL = "mock-agent"
USER_MODEL = "gpt-4o"        # priced by litellm, so accumulation is visible
OPENING = "Hi, I need help with my reservation."
REPORT = text_response("STATUS: DONE\nFACTS: see tool output\nMISSING: NONE")


def pick_task():
    """The first airline task with both reads and writes and no required
    outputs (the scripted replies cannot know them)."""
    from tau_bench.envs.airline.tasks_test import TASKS
    from tau_bench.types import RESPOND_ACTION_NAME
    from harness.architectures.roles import READ_PREFIXES

    for i, task in enumerate(TASKS):
        actions = [a for a in task.actions if a.name != RESPOND_ACTION_NAME]
        reads = [a for a in actions if a.name.startswith(READ_PREFIXES)]
        writes = [a for a in actions if not a.name.startswith(READ_PREFIXES)]
        if reads and writes and not task.outputs:
            return i, task.user_id, reads, writes
    raise AssertionError("no airline task with reads, writes and no outputs")


def run_episode(framework: str, architecture: str, scripts: dict | list,
                task_index: int, role_of=None, user_replies=None,
                context_load=None):
    from harness.architectures import get_solver
    from harness.config import ContextLoad, ModelSpec, RunConfig
    from harness.runner import _run_episode
    from harness.user_sim import configure_user_simulator

    role_scripts = scripts if isinstance(scripts, dict) else None
    server = MockOpenAIServer(AGENT_MODEL, [] if role_scripts else scripts,
                              OPENING, role_scripts=role_scripts,
                              role_of=role_of,
                              user_replies=user_replies).start()
    # the simulator must be routed by the config alone
    saved = {k: os.environ.pop(k, None)
             for k in ("OPENAI_API_BASE", "OPENAI_BASE_URL")}
    try:
        cfg = RunConfig(
            run_name=f"airline_mock_{framework}_{architecture}",
            framework=framework, architecture=architecture, env="airline",
            task_indices=[task_index], max_turns=10,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
            user_model=USER_MODEL, user_base_url=server.base_url,
            user_api_key_env="MOCK_USER_KEY",
            context_load=context_load or ContextLoad(),
        )
        configure_user_simulator(cfg)
        rec = _run_episode(cfg, get_solver(framework, architecture),
                           task_index, trial=0)
    finally:
        server.stop()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    return rec, server


def common_failures(rec, server) -> list[str]:
    import litellm

    failures = []
    if rec["error"]:
        failures.append("solver raised:\n" + rec["error"])
    if rec["reward"] != 1.0:
        failures.append(f"reward {rec['reward']} != 1.0")
    if server.overruns:
        failures.append(f"roles overran their script: {server.overruns}")
    # one simulator call in tau-bench's constructor, one at env.reset, one per
    # agent reply; each costs the same (the mock's fixed usage)
    per_call = sum(litellm.cost_per_token(model=USER_MODEL, prompt_tokens=100,
                                          completion_tokens=25))
    want = (2 + rec["n_agent_turns"]) * per_call
    if not math.isclose(rec["user_cost"] or 0.0, want, rel_tol=1e-6):
        failures.append(f"user_cost {rec['user_cost']} != {want} "
                        f"({2 + rec['n_agent_turns']} calls x {per_call})")
    return failures


def report(name: str, rec, failures: list[str]) -> bool:
    print(f"=== {name}: reward={rec['reward']} "
          f"terminated_by={rec['terminated_by']} "
          f"tool_calls={rec['n_tool_calls']} user_cost={rec['user_cost']}")
    if failures:
        print("    FAIL")
        for f in failures:
            print("      - " + f.replace("\n", "\n        "))
        return False
    print("    PASS")
    return True


def check_single(framework: str) -> bool:
    from harness.config import CONTEXT_LOAD_DEFAULTS, ContextLoad

    task_index, user_id, reads, writes = pick_task()
    # a get_user_details first, so a padded read is guaranteed; reads never
    # change the database
    script = ([tool_call_response("get_user_details", {"user_id": user_id})]
              + [tool_call_response(a.name, a.kwargs) for a in reads + writes]
              + [text_response("Done. Anything else?")])
    load = ContextLoad(pad_tokens=2000, **CONTEXT_LOAD_DEFAULTS["airline"])
    rec, server = run_episode(framework, "single", script, task_index,
                              context_load=load)
    failures = common_failures(rec, server)
    padded = [s for s in rec["trajectory"]
              if s.get("role") == "tool" and "pad_flight_numbers" in s]
    if not padded:
        failures.append("no tool observation was padded")
    elif '"related_flights"' not in padded[0]["observation"]:
        failures.append("padded observation has no related_flights key")
    else:
        import json
        own = json.loads(padded[0]["observation"])
        own.pop("related_flights")
        if any(f in json.dumps(own) for f in padded[0]["pad_flight_numbers"]):
            failures.append("padding reused a flight the observation is about")
    return report(f"{framework} / single / airline task {task_index} "
                  f"(pad 2000)", rec, failures)


def check_supervisor(framework: str) -> bool:
    from harness.architectures.roles import LOOKUP, SUPERVISOR, TRANSACTION

    task_index, _, reads, writes = pick_task()
    scripts = {
        SUPERVISOR: [
            tool_call_response("call_lookup_agent",
                               {"instruction": "Look up the reservation."}),
            tool_call_response("call_transaction_agent",
                               {"instruction": "Make the change."}),
            text_response("Done. Anything else?")],
        LOOKUP: [tool_call_response(a.name, a.kwargs) for a in reads] + [REPORT],
        TRANSACTION: [tool_call_response(a.name, a.kwargs) for a in writes]
                     + [REPORT],
    }
    rec, server = run_episode(framework, "multi_homogeneous", scripts,
                              task_index)
    failures = common_failures(rec, server)
    if rec["n_delegations"] != 2:
        failures.append(f"n_delegations {rec['n_delegations']} != 2")
    return report(f"{framework} / multi_homogeneous / airline task "
                  f"{task_index}", rec, failures)


def check_handoff(framework: str) -> bool:
    from harness.architectures.roles import ACTION, TRIAGE

    task_index, _, reads, writes = pick_task()
    scripts = {
        TRIAGE: [tool_call_response(a.name, a.kwargs) for a in reads]
                + [tool_call_response("transfer_to_action_agent",
                                      {"note": "ids in tool output"})],
        ACTION: [text_response("Shall I go ahead?")]
                + [tool_call_response(a.name, a.kwargs) for a in writes]
                + [text_response("Done. Anything else?")],
    }

    def role_of(body: dict) -> str:
        names = {(t.get("function") or {}).get("name")
                 for t in body.get("tools") or []}
        return TRIAGE if "transfer_to_action_agent" in names else ACTION

    rec, server = run_episode(framework, "multi_handoff", scripts, task_index,
                              role_of=role_of, user_replies=["Yes, go ahead."])
    failures = common_failures(rec, server)
    if rec["n_delegations"] != 1:
        failures.append(f"n_delegations {rec['n_delegations']} != 1 handoff")
    # system prompt + customer opening + handoff note, nothing of triage's
    if (server.msgs_seen.get(ACTION) or [None])[0] != 3:
        failures.append(f"action agent started with "
                        f"{server.msgs_seen.get(ACTION)} messages, expected 3")
    return report(f"{framework} / multi_handoff / airline task {task_index}",
                  rec, failures)


def check_offline() -> bool:
    """Prompts, tools, partition, config and naming; no episode."""
    import tempfile

    from tau_bench.envs.airline.tools import ALL_TOOLS
    from tau_bench.envs.airline.wiki import WIKI
    from harness.architectures.prompts import (handoff_prompt,
                                               supervisor_prompt,
                                               worker_prompt)
    from harness.architectures.roles import (ACTION, LOOKUP, STRICT, TRIAGE,
                                             TRANSACTION,
                                             delegation_tools_for_layout,
                                             partition_tools,
                                             tools_for_handoff_role)
    from harness.config import load_config
    from run import apply_overrides, build_parser

    failures = []
    def no_wiki(prompt: str) -> str:
        # the text before the policy, minus the non-noun uses of "order"
        text = prompt.split("# Domain policy")[0]
        return text.replace("in order to", "").replace("in this order", "")
    texts = {"supervisor": supervisor_prompt(STRICT, WIKI, domain="airline"),
             "lookup": worker_prompt(LOOKUP, WIKI, domain="airline"),
             "transaction": worker_prompt(TRANSACTION, WIKI, domain="airline"),
             "triage": handoff_prompt(TRIAGE, WIKI, "airline"),
             "action": handoff_prompt(ACTION, WIKI, "airline")}
    for name, text in texts.items():
        for word in ("order", "product", "exchange"):
            if word in no_wiki(text).lower():
                failures.append(f"airline {name} prompt says {word!r}")
    for t in delegation_tools_for_layout(STRICT, "airline"):
        if "order" in t["function"]["description"]:
            failures.append(f"{t['function']['name']} describes orders")
    for bad in ({"fanout": True}, {"layout": "orchestrator_writes"}):
        try:
            supervisor_prompt(bad.get("layout", STRICT), WIKI,
                              fanout=bad.get("fanout", False), domain="airline")
            failures.append(f"airline supervisor_prompt accepted {bad}")
        except ValueError:
            pass

    groups = partition_tools([t.get_info() for t in ALL_TOOLS])
    names = lambda ts: {t["function"]["name"] for t in ts}   # noqa: E731
    action = names(tools_for_handoff_role(groups, ACTION))
    want = {"book_reservation", "cancel_reservation", "send_certificate",
            "update_reservation_baggages", "update_reservation_flights",
            "update_reservation_passengers", "get_user_details",
            "get_reservation_details", "search_direct_flight",
            "search_onestop_flight", "transfer_to_human_agents", "think",
            "calculate"}
    if action != want:
        failures.append(f"airline action tools {sorted(action ^ want)} differ")
    if "list_all_airports" not in names(tools_for_handoff_role(groups, TRIAGE)):
        failures.append("triage lacks list_all_airports")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.yaml"
        p.write_text("run_name: t\nframework: langgraph\narchitecture: single\n"
                     "env: airline\nmodels:\n  agent: {name: m}\n"
                     "pricing:\n  m: {input: 1, output: 1}\n")
        cfg = load_config(p)
        if (cfg.context_load.pad_source != "flights"
                or "get_reservation_details" not in cfg.context_load.pad_tools):
            failures.append(f"airline padding defaults: {cfg.context_load}")
        args = build_parser().parse_args(
            [str(p), "--architecture", "multi_handoff", "--pad-tokens", "8000",
             "--name-prefix", "small_load_"])
        name = apply_overrides(cfg, args).run_name
        if name != "small_load_airline_test_langgraph_multi_handoff_pad8000":
            failures.append(f"airline run_name {name}")
        args = build_parser().parse_args([str(p), "--architecture",
                                          "multi_fanout"])
        try:
            apply_overrides(load_config(p), args)
            failures.append("multi_fanout accepted for airline")
        except SystemExit:
            pass

    print("=== offline: prompts, tools, config, naming")
    for f in failures:
        print("      - " + f)
    print("    FAIL" if failures else "    PASS")
    return not failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", default="both",
                    choices=("langgraph", "openai_sdk", "both"))
    args = ap.parse_args()
    frameworks = (("langgraph", "openai_sdk") if args.framework == "both"
                  else (args.framework,))
    results = {"offline": check_offline()}
    for fw in frameworks:
        results[f"{fw}/single"] = check_single(fw)
        results[f"{fw}/multi_homogeneous"] = check_supervisor(fw)
        results[f"{fw}/multi_handoff"] = check_handoff(fw)
    print("\nRESULT:", results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
