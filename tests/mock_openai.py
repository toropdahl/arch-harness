"""Scripted OpenAI-compatible chat-completions server for offline testing.

Serves POST /v1/chat/completions and routes by requested model name:

* agent model  -> replays a fixed script of responses (tool calls, then a
  final text reply), one per request, in order
* user model   -> plays the tau-bench user simulator's model: first call
  returns the opening customer message, later calls return ###STOP###

This lets the entire integration layer (framework agent -> tool shims ->
env.step -> user simulator loop -> reward) run end to end with zero API
keys and fully deterministic behavior. Responses include a usage block so
the serving-layer meter is exercised too.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def tool_call_response(name: str, kwargs: dict) -> dict:
    return {"tool_call": {"name": name, "arguments": json.dumps(kwargs)}}


def parallel_tool_calls_response(calls: list[tuple[str, dict]]) -> dict:
    """One assistant turn issuing several tool calls at once."""
    return {"tool_calls": [{"name": n, "arguments": json.dumps(k)}
                           for n, k in calls]}


def text_response(content: str) -> dict:
    return {"content": content}


# write-tool prefixes, mirroring harness.architectures.multi_common. Kept
# local so this mock stays importable without the harness on the path.
_WRITE_PREFIXES = ("cancel_", "exchange_", "modify_", "return_", "book_",
                   "update_", "send_")


def _default_role_of(body: dict) -> str:
    """Infer which agent issued a request from the tools it was offered.

    A delegation tool (call_*) is only ever given to the supervisor, and it is
    checked first because under the orchestrator-writes layout the supervisor
    holds write tools too.
    """
    names = {(t.get("function") or {}).get("name", "")
             for t in (body.get("tools") or [])}
    if any(n.startswith("call_") for n in names):
        return "supervisor"
    if any(n.startswith(_WRITE_PREFIXES) for n in names):
        return "transaction"
    if names:
        return "lookup"
    return "supervisor"


class MockOpenAIServer:
    """agent_script: list of dicts from tool_call_response()/text_response().
    If the script runs out, further agent calls get a plain text reply.

    Multi-agent arms give every role the same model name, so the model name
    alone cannot say who is calling. Pass `role_scripts` (one script per role)
    plus `role_of`, a callable taking the request body and returning a role
    name, and each role is served its own script independently. `served`
    records how many responses each role consumed, so a test can assert that
    the workers were actually reached."""

    def __init__(self, agent_model: str, agent_script: list[dict],
                 user_opening: str, port: int = 0,
                 role_scripts: dict[str, list[dict]] | None = None,
                 role_of=None, user_replies: list[str] | None = None):
        self.agent_model = agent_model
        self.agent_script = list(agent_script)
        self.user_opening = user_opening
        self.role_scripts = {k: list(v) for k, v in (role_scripts or {}).items()}
        self.role_of = role_of
        # what the simulated user says after its opening, one per agent
        # reply, before it sends ###STOP###
        self.user_replies = list(user_replies or [])
        self.served: dict[str, int] = {}
        self.overruns: dict[str, int] = {}
        # messages carried by each request, per role: lets a test verify that
        # a stateful worker really received its earlier history
        self.msgs_seen: dict[str, list[int]] = {}
        self._agent_i = 0
        self._role_i: dict[str, int] = {}
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence request logging
                pass

            def do_POST(self):
                if not self.path.endswith("/chat/completions"):
                    self.send_error(404)
                    return
                body = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                payload = outer._respond(body)
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()

    # ------------------------------------------------------------------

    def _respond(self, body: dict) -> dict:
        model = body.get("model", "")
        messages = body.get("messages", [])
        if model == self.agent_model and self.role_scripts:
            role = (self.role_of or _default_role_of)(body)
            with self._lock:
                self.served[role] = self.served.get(role, 0) + 1
                self.msgs_seen.setdefault(role, []).append(len(messages))
                i = self._role_i.get(role, 0)
                script = self.role_scripts.get(role, [])
                if i < len(script):
                    step = script[i]
                    self._role_i[role] = i + 1
                else:
                    # the script for this role is exhausted: the agent asked
                    # for more turns than the test expected. Record it so the
                    # test can fail loudly instead of silently passing.
                    self.overruns[role] = self.overruns.get(role, 0) + 1
                    step = text_response(
                        f"STATUS: DONE\nFACTS: NONE\nMISSING: NONE")
        elif model == self.agent_model:
            with self._lock:
                if self._agent_i < len(self.agent_script):
                    step = self.agent_script[self._agent_i]
                    self._agent_i += 1
                else:
                    step = text_response("Is there anything else I can help with?")
        else:
            # user-simulator model: its "user" role messages are the agent's
            # replies; after the agent has replied once, end the episode
            agent_msgs = sum(1 for m in messages if m.get("role") == "user")
            if agent_msgs <= 1:
                step = text_response(self.user_opening)
            elif agent_msgs - 2 < len(self.user_replies):
                step = text_response(self.user_replies[agent_msgs - 2])
            else:
                step = text_response("###STOP###")
        return self._wrap(model, step)

    @staticmethod
    def _wrap(model: str, step: dict) -> dict:
        if "tool_call" in step or "tool_calls" in step:
            fns = step.get("tool_calls") or [step["tool_call"]]
            base = int(time.time() * 1e6)
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call_{base}_{i}",
                    "type": "function",
                    "function": fn,
                } for i, fn in enumerate(fns)],
            }
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": step["content"]}
            finish = "stop"
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish}
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_tokens": 125,
            },
        }
