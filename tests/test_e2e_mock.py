"""End-to-end integration test with no API keys.

For each framework, a scripted mock model replays retail task 0's
ground-truth actions through the real harness path:

    runner -> solver -> framework agent -> tool shims -> env.step
           -> session.respond -> user simulator (mock LLM) -> ###STOP###

If the adapter preserves the env.step invariant correctly, tau-bench's
database-hash reward must come out as exactly 1.0.

Run:  python tests/test_e2e_mock.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_openai import MockOpenAIServer, text_response, tool_call_response

AGENT_MODEL = "mock-agent"
TASK_INDEX = 0


def build_script():
    """Read task 0's ground-truth actions to build the agent script."""
    from tau_bench.envs import get_env
    from tau_bench.types import RESPOND_ACTION_NAME

    env = get_env("retail", user_strategy="human", user_model="gpt-4o",
                  task_split="test", user_provider="openai",
                  task_index=TASK_INDEX)
    task = env.tasks[TASK_INDEX]
    script = [
        tool_call_response(a.name, a.kwargs)
        for a in task.actions
        if a.name != RESPOND_ACTION_NAME
    ]
    script.append(text_response(
        "Your exchange has been processed. Anything else?"
    ))
    opening = "Hi, I'm Yusuf Rossi, zip 19122. I need to exchange two items."
    return script, opening


def run_framework(framework: str, context_load=None,
                  architecture: str = "single") -> dict:
    from harness.architectures import get_solver
    from harness.config import ContextLoad, ModelSpec, RunConfig
    from harness.runner import _run_episode

    script, opening = build_script()
    server = MockOpenAIServer(AGENT_MODEL, script, opening).start()
    # redirect the tau-bench user simulator (litellm, openai provider)
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name=f"e2e_mock_{framework}",
            framework=framework,
            architecture=architecture,
            env="retail",
            task_indices=[TASK_INDEX],
            max_turns=10,
            models={"agent": ModelSpec(
                name=AGENT_MODEL,
                base_url=server.base_url,
                api_key_env="MOCK_KEY",
            )},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
            context_load=context_load or ContextLoad(),
        )
        solver = get_solver(framework, architecture)
        record = _run_episode(cfg, solver, TASK_INDEX, trial=0)
    finally:
        server.stop()
    return record


def check(framework: str) -> bool:
    print(f"=== {framework} ===")
    r = run_framework(framework)
    ok = True
    if r["error"]:
        print("AGENT ERROR:\n", r["error"])
        ok = False
    print(f"reward={r['reward']}  terminated_by={r['terminated_by']}  "
          f"tool_calls={r['n_tool_calls']}  llm_calls={r['metrics']['n_llm_calls']}  "
          f"cost=${r['metrics']['cost_usd']}")
    if r["reward"] != 1.0:
        print("FAIL: expected reward 1.0")
        for step in r["trajectory"]:
            print("  ", {k: str(v)[:80] for k, v in step.items()})
        ok = False
    if r["metrics"]["n_llm_calls"] == 0:
        print("FAIL: serving meter captured no calls")
        ok = False
    return ok


if __name__ == "__main__":
    results = {fw: check(fw) for fw in ("langgraph", "openai_sdk")}
    print("\nRESULT:", results)
    sys.exit(0 if all(results.values()) else 1)
