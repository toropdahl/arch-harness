"""The reasoning switch and the empty-message nudge, offline.

A mock server that answers like vLLM with thinking on (every agent message
carries a `reasoning` field) and records every request, so the test can read
what each framework sent back:

    reasoning   langgraph          openai_sdk
    default     not sent back      sent back      (each framework's own)
    keep        sent back          sent back
    drop        not sent back      not sent back

and, for nudge_empty, that a closing message with no text is answered with
EMPTY_NUDGE and never reaches the customer.

Run:  python tests/test_reasoning.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_openai import MockOpenAIServer, text_response, tool_call_response
from test_e2e_mock import AGENT_MODEL, TASK_INDEX, build_script
from test_e2e_multi_mock import OPENING, build_scripts

THOUGHT = "mock thinking, step "


class ReasoningServer(MockOpenAIServer):
    """MockOpenAIServer whose agent messages carry `reasoning`, as vLLM's do,
    and which keeps the body of every agent request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests: list[dict] = []

    def _respond(self, body: dict) -> dict:
        payload = super()._respond(body)
        if body.get("model") == self.agent_model:
            with self._lock:
                self.requests.append(body)
                payload["choices"][0]["message"]["reasoning"] = (
                    THOUGHT + str(len(self.requests)))
        return payload


def play(framework: str, architecture: str, server: ReasoningServer,
         reasoning: str = "default", nudge_empty: bool = False) -> dict:
    from harness.architectures import get_solver
    from harness.config import ModelSpec, RunConfig
    from harness.runner import _run_episode

    server.start()
    os.environ["OPENAI_API_BASE"] = server.base_url
    os.environ["OPENAI_API_KEY"] = "mock"
    try:
        cfg = RunConfig(
            run_name="reasoning_mock", framework=framework,
            architecture=architecture, env="retail",
            task_indices=[TASK_INDEX], max_turns=10,
            models={"agent": ModelSpec(name=AGENT_MODEL,
                                       base_url=server.base_url,
                                       api_key_env="MOCK_KEY")},
            pricing={AGENT_MODEL: {"input": 1.0, "output": 2.0}},
            reasoning=reasoning, nudge_empty=nudge_empty)
        return _run_episode(cfg, get_solver(framework, architecture),
                            TASK_INDEX, trial=0)
    finally:
        server.stop()


def sent_back(server: ReasoningServer) -> tuple[int, int]:
    """(assistant messages in the requests, those carrying the thinking)."""
    msgs = [m for body in server.requests for m in body["messages"]
            if m.get("role") == "assistant"]
    return len(msgs), sum(1 for m in msgs
                          if str(m.get("reasoning", "")).startswith(THOUGHT))


def check_reasoning(framework: str, architecture: str, reasoning: str,
                    expect_sent: bool) -> bool:
    if architecture == "single":
        script, opening = build_script()
        server = ReasoningServer(AGENT_MODEL, script, opening)
    else:
        server = ReasoningServer(
            AGENT_MODEL, [], OPENING,
            role_scripts=build_scripts(TASK_INDEX, "strict"))
    r = play(framework, architecture, server, reasoning)
    n, with_thinking = sent_back(server)
    ok = (not r["error"] and r["reward"] == 1.0 and n > 0
          and with_thinking == (n if expect_sent else 0))
    print(f"{'ok  ' if ok else 'FAIL'} {framework}/{architecture} "
          f"reasoning={reasoning}: reward {r['reward']}, {with_thinking} of "
          f"{n} assistant messages sent back with thinking "
          f"(want {'all' if expect_sent else 'none'})")
    if r["error"]:
        print(r["error"])
    return ok


def check_nudge(nudge_empty: bool) -> bool:
    """The single agent's closing message is empty once. Without the nudge it
    goes to the customer as it is; with it, the agent is told and the
    customer gets the next, real reply."""
    script, opening = build_script()
    closing = script.pop()
    script += [text_response(""), closing]
    server = ReasoningServer(AGENT_MODEL, script, opening)
    r = play("langgraph", "single", server, nudge_empty=nudge_empty)

    from harness.architectures.langgraph_single import EMPTY_NUDGE
    replies = [s["content"] for s in r["trajectory"]
               if s.get("role") == "assistant"]
    nudges = sum(1 for s in r["trajectory"] if s.get("role") == "empty_nudge")
    nudged_requests = sum(
        1 for body in server.requests
        if any(m.get("content") == EMPTY_NUDGE for m in body["messages"]))
    if nudge_empty:
        ok = (not r["error"] and nudges == 1 and nudged_requests >= 1
              and replies and replies[0] == closing["content"])
    else:
        ok = (not r["error"] and nudges == 0 and nudged_requests == 0
              and replies and replies[0] == "")
    print(f"{'ok  ' if ok else 'FAIL'} langgraph/single "
          f"nudge_empty={nudge_empty}: first reply {replies[:1]!r}, "
          f"{nudges} nudge(s) logged")
    if r["error"]:
        print(r["error"])
    return ok


def check_worker_nudge() -> bool:
    """A lookup worker's report is empty once; with the nudge the supervisor
    receives the real report."""
    scripts = build_scripts(TASK_INDEX, "strict")
    scripts["lookup"].insert(len(scripts["lookup"]) - 1, text_response(""))
    server = ReasoningServer(AGENT_MODEL, [], OPENING, role_scripts=scripts)
    r = play("langgraph", "multi_homogeneous", server, nudge_empty=True)
    reports = [s["report"] for s in r["trajectory"]
               if s.get("role") == "delegation_end"]
    nudges = [s["agent"] for s in r["trajectory"]
              if s.get("role") == "empty_nudge"]
    ok = (not r["error"] and nudges == ["lookup"]
          and all(rep.strip() for rep in reports))
    print(f"{'ok  ' if ok else 'FAIL'} langgraph/multi_homogeneous "
          f"nudge_empty=True: nudges {nudges}, "
          f"{sum(1 for rep in reports if not rep.strip())} empty report(s) "
          f"of {len(reports)}")
    if r["error"]:
        print(r["error"])
    return ok


if __name__ == "__main__":
    results = [
        check_reasoning(fw, arch, mode, sent)
        for arch in ("single", "multi_homogeneous")
        for fw, mode, sent in (
            ("langgraph", "default", False), ("langgraph", "keep", True),
            ("langgraph", "drop", False),
            ("openai_sdk", "default", True), ("openai_sdk", "keep", True),
            ("openai_sdk", "drop", False))
    ]
    results += [check_nudge(False), check_nudge(True), check_worker_nudge()]
    print("\nRESULT:", "all passed" if all(results) else "FAILED")
    sys.exit(0 if all(results) else 1)
