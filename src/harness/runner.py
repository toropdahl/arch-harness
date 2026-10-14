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
import statistics
import threading
import time
import traceback
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .architectures import get_solver
from .config import RunConfig
from .metrics import ServingMeter, summarize_calls
from .tau_adapter import TauSession


def run(cfg: RunConfig) -> Path:
    out = Path(cfg.results_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    # episodes.jsonl is append-mode, so two executions of the same config land
    # in one file. run_id identifies this execution so analysis can separate
    # them; without it, re-running a config silently blends the results.
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = dataclasses.asdict(cfg)
    snapshot["_run_id"] = run_id
    (out / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False))
    solver = get_solver(cfg.framework, cfg.architecture)
    episodes_path = out / "episodes.jsonl"

    # cfg.seed is deliberately not applied to Python's RNG: nothing in the
    # agent path uses it, the nondeterminism lives in the model API, and
    # run-to-run variance is a quantity we measure rather than suppress.
    jobs = [(trial, task)
            for trial in range(cfg.num_trials)
            for task in cfg.task_indices]
    results: list[dict] = []
    lock = threading.Lock()

    with episodes_path.open("a") as f:
        def play(job: tuple[int, int]) -> dict:
            trial, task_index = job
            record = _run_episode(cfg, solver, task_index, trial)
            record["run_id"] = run_id
            # one writer at a time: episodes run concurrently but the JSONL and
            # the progress line must stay intact
            with lock:
                f.write(json.dumps(record) + "\n")
                f.flush()
                results.append(record)
                print(
                    f"[{cfg.run_name}] {len(results)}/{len(jobs)} "
                    f"trial={trial} task={task_index} "
                    f"reward={record['reward']} "
                    f"cost=${record['metrics']['cost_usd']:.4f} "
                    f"({record['terminated_by']})"
                )
            return record

        if cfg.concurrency > 1:
            with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
                list(pool.map(play, jobs))
        else:
            for job in jobs:
                play(job)

    # episodes finish out of order under concurrency; the summary does not care
    # but a readable results list does
    results.sort(key=lambda r: (r["trial"], r["task_index"]))

    summary = _summarize(results)
    summary["run_id"] = run_id
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    # keep a history: summary.json is overwritten by the next execution
    with (out / "summaries.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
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
        "n_delegations": ep.n_delegations,
        "n_delegations_refused": ep.n_delegations_refused,
        "reward_info": ep.reward_info,
        "user_cost": ep.user_cost,
        "metrics": metrics,
        "calls": calls,
        "trajectory": ep.trajectory,
        "error": error,
    }


def _per_task(results: list[dict], value) -> dict[int, list[float]]:
    """Group a per-episode value by task index."""
    out: dict[int, list[float]] = {}
    for r in results:
        out.setdefault(r["task_index"], []).append(value(r))
    return out


def _bootstrap_ci(task_means: list[float], reps: int = 2000,
                  seed: int = 0) -> list[float | None]:
    """95% percentile CI, resampling TASKS rather than episodes.

    Trials of the same task are correlated -- a hard task is hard every time --
    so episodes are not independent samples. The task is the independent unit,
    and each task contributes its mean across trials (a clustered bootstrap).
    Treating all episodes as independent would shrink the interval by roughly
    sqrt(num_trials) and overstate confidence.
    """
    vals = list(task_means)
    if len(vals) < 2:
        return [None, None]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return [round(means[int(0.025 * reps)], 4),
            round(means[min(reps - 1, int(0.975 * reps))], 4)]


def _summarize(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"n_episodes": 0}

    # episodes lost to provider rate limits are measurement artifacts: they are
    # counted and reported, but excluded from the success estimate, because
    # scoring them 0 penalises whichever arm makes the most LLM calls
    rate_limited = [r for r in results if r["terminated_by"] == "rate_limited"]
    scored = [r for r in results if r["terminated_by"] != "rate_limited"]
    if not scored:
        return {"n_episodes": n, "n_rate_limited": len(rate_limited),
                "error": "every episode was rate limited"}
    results = scored

    reward_by_task = _per_task(results, lambda r: r["reward"])
    task_means = [statistics.fmean(v) for v in reward_by_task.values()]
    cost_by_task = _per_task(results, lambda r: r["metrics"]["cost_usd"])
    cost_means = [statistics.fmean(v) for v in cost_by_task.values()]

    trials = sorted({r["trial"] for r in results})
    per_trial = [
        round(statistics.fmean([r["reward"] for r in results
                                if r["trial"] == t]), 4)
        for t in trials
    ]

    return {
        "n_episodes": n,
        "n_scored_episodes": len(results),
        "n_rate_limited": len(rate_limited),
        "n_tasks": len(reward_by_task),
        "n_trials": len(trials),
        # task is the unit of analysis; identical to the flat episode mean
        # whenever every task ran in every trial
        "success_rate": statistics.fmean(task_means),
        "success_rate_ci95": _bootstrap_ci(task_means),
        # the reproducibility measurement: one success rate per trial
        "success_rate_per_trial": per_trial,
        "success_rate_trial_spread": (round(max(per_trial) - min(per_trial), 4)
                                      if len(per_trial) > 1 else None),
        "cost_usd_sd_over_tasks": (round(statistics.stdev(cost_means), 6)
                                   if len(cost_means) > 1 else None),
        "success_rate": sum(r["reward"] for r in results) / n,
        "mean_cost_usd": sum(r["metrics"]["cost_usd"] for r in results) / n,
        "mean_wall_time_s": sum(r["metrics"]["wall_time_s"] for r in results) / n,
        "mean_llm_calls": sum(r["metrics"]["n_llm_calls"] for r in results) / n,
        "mean_delegations": sum(r["n_delegations"] for r in results) / n,
        "episodes_hitting_delegation_cap": sum(
            1 for r in results if r.get("n_delegations_refused", 0)),
        "mean_user_cost_usd": (
            sum(r["user_cost"] or 0.0 for r in results) / n
        ),
        # tau-bench reports these gates as 0.0/1.0 floats, not booleans.
        # Note: when a task has required outputs, tau-bench REPLACES the
        # action info with the output info, so r_actions is unavailable for
        # those 37/115 retail tasks.
        "failed_gate": {
            gate: sum(1 for r in results
                      if not (r.get("reward_info") or {})
                              .get("info", {}).get(gate, 1.0))
            for gate in ("r_actions", "r_outputs")
        },
        "mean_prompt_tokens": sum(r["metrics"]["prompt_tokens"] for r in results) / n,
        "mean_completion_tokens": (
            sum(r["metrics"]["completion_tokens"] for r in results) / n
        ),
        "terminated_by": {
            k: sum(1 for r in results if r["terminated_by"] == k)
            for k in {r["terminated_by"] for r in results}
        },
    }
