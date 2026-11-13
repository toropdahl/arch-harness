#!/usr/bin/env python3
"""Offline test: infrastructure failures are never scored, and max_tokens
reaches the model in both frameworks. No model, no API keys.

    server_errors   the agent's endpoint answers 500: the episodes go to
                    episodes_infra.jsonl, not episodes.jsonl, and after
                    runner.INFRA_ABORT_AFTER in a row the run stops with
                    runner.INFRA_EXIT_CODE
    resume          run.py --resume treats those tasks as not done
    overflow        a 400 for a prompt over the context window is an outcome
                    (context_overflow), scored in episodes.jsonl as before
    sim_down        the simulator failing while the episode starts counts as
                    infrastructure too
    max_tokens      a config max_tokens is sent by LangGraph and by the SDK

Run:  python tests/test_infra_failures.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

AGENT = "mock-agent"


class Server:
    """Agent requests get `mode`'s answer; simulator requests (any other model)
    get an opening line, then ###STOP###, unless sim_down. Records the
    agent's request bodies."""

    def __init__(self):
        self.mode = "ok"          # ok | 500 | overflow
        self.sim_down = False
        self.bodies: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if body.get("model") == AGENT:
                    outer.bodies.append(body)
                    if outer.mode == "500":
                        return self._send(500, {"error": {"message": "engine died"}})
                    if outer.mode == "overflow":
                        return self._send(400, {"error": {"message":
                            "This model's maximum context length is 131072 tokens."}})
                    msg = {"role": "assistant", "content": "Done. Anything else?"}
                else:
                    if outer.sim_down:
                        return self._send(503, {"error": {"message": "unavailable"}})
                    n_user = sum(1 for m in body["messages"] if m["role"] == "user")
                    msg = {"role": "assistant",
                           "content": "Hi, I need help." if n_user <= 1 else "###STOP###"}
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0,
                                 "model": body["model"],
                                 "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                           "total_tokens": 15}})

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def make_cfg(server, out_dir, name, framework="langgraph", tasks=(0, 1, 2, 3, 4),
             max_tokens=None):
    from harness.config import ModelSpec, RunConfig
    return RunConfig(
        run_name=name, framework=framework, architecture="single", env="retail",
        task_indices=list(tasks), max_turns=5, concurrency=1,
        models={"agent": ModelSpec(name=AGENT, base_url=server.base_url,
                                   api_key_env="MOCK_KEY", temperature=0.0,
                                   max_tokens=max_tokens, max_retries=0)},
        pricing={AGENT: {"input": 1.0, "output": 2.0}},
        results_dir=str(out_dir))


def lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] \
        if path.exists() else []


def main() -> None:
    from harness import runner
    import run as RUN
    from harness.config import load_config

    server = Server()
    os.environ["OPENAI_API_BASE"] = server.base_url   # the simulator's endpoint
    os.environ["OPENAI_API_KEY"] = "mock"
    tmp = Path(tempfile.mkdtemp())
    ok = {}

    # server_errors: 500 on every agent call
    server.mode = "500"
    cfg = make_cfg(server, tmp, "infra")
    code = None
    try:
        runner.run(cfg)
    except SystemExit as e:
        code = e.code
    eps = lines(tmp / "infra" / "episodes.jsonl")
    bad = lines(tmp / "infra" / "episodes_infra.jsonl")
    ok["server_errors"] = (code == runner.INFRA_EXIT_CODE and not eps
                           and len(bad) == runner.INFRA_ABORT_AFTER)
    print(f"server_errors: exit {code}, scored {len(eps)}, infra {len(bad)}")

    # resume: run.py --resume skips exactly the tasks in episodes.jsonl
    cfg.task_indices = list(cfg.task_indices)
    args = RUN.build_parser().parse_args(
        ["configs/thesis_retail.yaml", "--run-name", "infra", "--resume"])
    cfg_r = load_config("configs/thesis_retail.yaml")
    cfg_r.results_dir, cfg_r.task_indices = str(tmp), list(cfg.task_indices)
    todo = RUN.apply_overrides(cfg_r, args).task_indices
    ok["resume"] = todo == cfg.task_indices
    print(f"resume: {len(todo)} of {len(cfg.task_indices)} tasks still to run")

    # overflow: an outcome, scored as before
    server.mode = "overflow"
    cfg = make_cfg(server, tmp, "overflow", tasks=(0, 1))
    runner.run(cfg)
    eps = lines(tmp / "overflow" / "episodes.jsonl")
    ok["overflow"] = (len(eps) == 2 and all(e["terminated_by"] == "context_overflow"
                                            for e in eps)
                      and not lines(tmp / "overflow" / "episodes_infra.jsonl"))
    print(f"overflow: scored {[e['terminated_by'] for e in eps]}")

    # sim_down: the episode cannot start
    server.mode, server.sim_down = "ok", True
    cfg = make_cfg(server, tmp, "simdown", tasks=(0, 1, 2, 3))
    code = None
    try:
        runner.run(cfg)
    except SystemExit as e:
        code = e.code
    bad = lines(tmp / "simdown" / "episodes_infra.jsonl")
    ok["sim_down"] = (code == runner.INFRA_EXIT_CODE
                      and not lines(tmp / "simdown" / "episodes.jsonl")
                      and all(b["terminated_by"] == "start_failed" for b in bad))
    print(f"sim_down: exit {code}, infra {[b['terminated_by'] for b in bad]}")
    server.sim_down = False

    # max_tokens: in the agent's requests, both frameworks
    for fw in ("langgraph", "openai_sdk"):
        server.bodies.clear()
        cfg = make_cfg(server, tmp, f"mt_{fw}", framework=fw, tasks=(0,),
                       max_tokens=16384)
        runner.run(cfg)
        # LangChain sends it as max_completion_tokens, the SDK as max_tokens;
        # vLLM 0.28 reads either (max_completion_tokens first)
        sent = {b.get("max_completion_tokens", b.get("max_tokens"))
                for b in server.bodies}
        ok[f"max_tokens/{fw}"] = sent == {16384}
        print(f"max_tokens/{fw}: sent {sent}")
    for fw in ("langgraph", "openai_sdk"):
        server.bodies.clear()
        runner.run(make_cfg(server, tmp, f"mt_none_{fw}", framework=fw, tasks=(0,)))
        ok[f"max_tokens/unset/{fw}"] = all(
            "max_tokens" not in b and "max_completion_tokens" not in b
            for b in server.bodies)

    for k, v in ok.items():
        print(f"{k:18s} {'PASS' if v else 'FAIL'}")
    print("RESULT:", ok)
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
