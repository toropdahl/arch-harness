"""Experiment runner.

Executes num_trials trials of every task index in the config, one episode
at a time, and writes:

    results/<run_name>/config.yaml      exact config snapshot
    results/<run_name>/episodes.jsonl   one line per episode
    results/<run_name>/summary.json     aggregates

Episodes are independent; a crash in one is recorded as reward 0 with
terminated_by=agent_error and the run continues.
"""

from __future__ import annotations

import dataclasses
import json
import random
import time
import traceback
from pathlib import Path

import yaml

from .architectures import get_solver
from .config import RunConfig
from .metrics import ServingMeter, summarize_calls
from .tau_adapter import TauSession


def run(cfg: RunConfig) -> Path:
    out = Path(cfg.results_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(
        yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
    )
    solver = get_solver(cfg.framework, cfg.architecture)
    episodes_path = out / "episodes.jsonl"

    results = []
    with episodes_path.open("a") as f:
        for trial in range(cfg.num_trials):
            random.seed(cfg.seed + trial)
            for task_index in cfg.task_indices:
                record = _run_episode(cfg, solver, task_index, trial)
                f.write(json.dumps(record) + "\n")
                f.flush()
                results.append(record)
                print(
                    f"[{cfg.run_name}] trial={trial} task={task_index} "
                    f"reward={record['reward']} "
                    f"cost=${record['metrics']['cost_usd']:.4f} "
                    f"({record['terminated_by']})"
                )

    summary = _summarize(results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return out


def _run_episode(cfg: RunConfig, solver, task_index: int, trial: int) -> dict:
    meters = {
        role: ServingMeter(role=role, model=spec.name)
        for role, spec in cfg.models.items()
    }
    session = TauSession.start(cfg, task_index)
    t0 = time.perf_counter()
    error = None
    try:
        solver(session, cfg, meters)
    except Exception:
        error = traceback.format_exc()
    wall = time.perf_counter() - t0
    ep = session.finish(error=error)

    calls = [c for m in meters.values() for c in m.drain()]
    calls.sort(key=lambda c: c["ts"])
    metrics = summarize_calls(calls, cfg.pricing)
    metrics["wall_time_s"] = round(wall, 3)

    return {
        "run_name": cfg.run_name,
        "framework": cfg.framework,
        "architecture": cfg.architecture,
        "env": cfg.env,
        "task_index": task_index,
        "trial": trial,
        "reward": ep.reward,
        "terminated_by": ep.terminated_by,
        "n_agent_turns": ep.n_agent_turns,
        "n_tool_calls": ep.n_tool_calls,
        "metrics": metrics,
        "calls": calls,
        "trajectory": ep.trajectory,
        "error": error,
    }


def _summarize(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"n_episodes": 0}
    return {
        "n_episodes": n,
        "success_rate": sum(r["reward"] for r in results) / n,
        "mean_cost_usd": sum(r["metrics"]["cost_usd"] for r in results) / n,
        "mean_wall_time_s": sum(r["metrics"]["wall_time_s"] for r in results) / n,
        "mean_llm_calls": sum(r["metrics"]["n_llm_calls"] for r in results) / n,
        "mean_prompt_tokens": sum(r["metrics"]["prompt_tokens"] for r in results) / n,
        "mean_completion_tokens": (
            sum(r["metrics"]["completion_tokens"] for r in results) / n
        ),
        "terminated_by": {
            k: sum(1 for r in results if r["terminated_by"] == k)
            for k in {r["terminated_by"] for r in results}
        },
    }
