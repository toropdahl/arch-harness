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
import os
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
    # redirect the user simulator before any env is constructed: tau-bench
    # builds it inside get_env, and litellm resolves the endpoint from these
    if cfg.user_base_url:
        os.environ["OPENAI_API_BASE"] = cfg.user_base_url
        os.environ["OPENAI_BASE_URL"] = cfg.user_base_url
        os.environ.setdefault("OPENAI_API_KEY",
                              os.environ.get(cfg.user_api_key_env) or "EMPTY")
        print(f"[{cfg.run_name}] user simulator -> {cfg.user_base_url} "
              f"({cfg.user_model})")

    if cfg.user_request_timeout is not None:
        # litellm reads this module attribute for calls that pass no timeout;
        # tau-bench's user simulator passes none
        import litellm
        litellm.request_timeout = cfg.user_request_timeout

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
                line = (f"[{cfg.run_name}] {len(results)}/{len(jobs)} "
                        f"trial={trial} task={task_index} "
                        f"reward={record['reward']} "
                        f"cost=${record['metrics']['cost_usd']:.4f} "
                        f"({record['terminated_by']})")
                # surface the cause: a traceback buried in episodes.jsonl is
                # invisible exactly when something is systematically wrong
                cause = _error_cause(record["error"])
                if cause:
                    line += f"\n    {cause}"
                print(line)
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
    frac = summary.get("truncated_fraction") or 0.0
    if frac > 0.05:
        print(f"\n!!  {summary['n_truncated']}/{summary['n_episodes']} episodes "
              f"({100*frac:.0f}%) were cut short by the harness "
              f"({summary['n_time_limited']} time_limit, "
              f"{summary['n_rate_limited']} rate_limited, "
              f"{summary['n_context_overflow']} context_overflow).")
        print(f"!!  success_rate {summary['success_rate']:.3f} excludes them; "
              f"counting them as failures gives "
              f"{summary['success_rate_pessimistic']:.3f}.")
        print(f"!!  Truncated episodes are usually the long ones, so neither "
              f"number is trustworthy. Raise max_episode_seconds "
              f"(currently {cfg.max_episode_seconds}s) and re-run.\n")
    lp = summary.get("leader_peak_prompt_tokens")
    if lp:
        # the manipulation check, surfaced at the end of every run so a load
        # that did not take is visible immediately, not at analysis time
        print(f"[{cfg.run_name}] leader peak prompt tokens: median "
              f"{lp['median']}, p90 {lp['p90']}, max {lp['max']} "
              f"(pad_tokens={cfg.context_load.pad_tokens})")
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


def _error_cause(error: str | None, width: int = 200) -> str | None:
    """The most informative line of a traceback.

    LangGraph appends "During task with name 'model' and id ..." after the real
    exception, so the last line of a traceback is usually the least useful one.
    Prefer the deepest line that actually names an exception.
    """
    if not error:
        return None
    lines = [l.strip() for l in error.strip().splitlines() if l.strip()]
    if not lines:
        return None
    useful = [l for l in lines
              if not l.startswith(("During task with name", "File \"", "^",
                                   "~", "Traceback"))
              and ("Error" in l or "Exception" in l or "Exceeded" in l)]
    return (useful[-1] if useful else lines[-1])[:width]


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

    # Episodes the HARNESS cut short are measurement artifacts, not results.
    # Two kinds: provider rate limits, and our own per-episode wall-clock cap.
    # Scoring them 0 penalises whichever arm makes the most LLM calls, which is
    # exactly the variable under test.
    #
    # Excluding them is not neutral either: a truncated episode is usually a
    # LONG one, and long tasks are harder, so the excluded estimate is biased
    # UPWARD. Both numbers are therefore reported -- success_rate over the
    # episodes that ran to completion, and success_rate_pessimistic counting
    # every truncation as a failure. The truth lies between them, and when
    # truncation is common they are far apart and neither should be quoted
    # alone.
    # context_overflow (prompt outgrew the serving window) is bracketed the
    # same way: under the context-load experiment it is real harm to a loaded
    # agent but its threshold is a serving setting, so neither reading alone
    # is right.
    truncated = [r for r in results
                 if r["terminated_by"] in ("rate_limited", "time_limit",
                                           "context_overflow")]
    rate_limited = [r for r in results if r["terminated_by"] == "rate_limited"]
    time_limited = [r for r in results if r["terminated_by"] == "time_limit"]
    overflowed = [r for r in results if r["terminated_by"] == "context_overflow"]
    pessimistic = statistics.fmean(
        statistics.fmean(v) for v in
        _per_task(results, lambda r: r["reward"]).values())
    scored = [r for r in results if r not in truncated]
    if not scored:
        return {"n_episodes": n, "n_truncated": len(truncated),
                "n_rate_limited": len(rate_limited),
                "n_time_limited": len(time_limited),
                "n_context_overflow": len(overflowed),
                "error": "every episode was cut short by the harness"}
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
        "n_truncated": len(truncated),
        "truncated_fraction": round(len(truncated) / n, 4),
        "n_rate_limited": len(rate_limited),
        "n_time_limited": len(time_limited),
        "n_context_overflow": len(overflowed),
        "success_rate_pessimistic": round(pessimistic, 4),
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
        **_context_stats(results),
    }


LEADER_ROLES = ("agent", "supervisor",   # whoever talks to the customer;
                "triage", "action")     # multi_handoff: both, in turn


def _context_stats(results: list[dict]) -> dict:
    """How full each agent's context got -- the manipulation check of the
    context-load experiment. The hypothesis is about the LEADER (the single
    agent, or the multi supervisor): its peak prompt per episode is the number
    that must differ between arms under load, or nothing can be concluded.

    Workers are summarised by their largest call in the episode: a stateless
    worker's context resets every delegation, so that is the fullest single
    delegation any worker had.
    """
    def dist(vals: list[int]) -> dict | None:
        if not vals:
            return None
        s = sorted(vals)
        return {"mean": round(statistics.fmean(s)), "median": s[len(s) // 2],
                "p90": s[min(len(s) - 1, int(0.9 * len(s)))], "max": s[-1]}

    leader_peak, worker_peak, pad_chars = [], [], []
    for r in results:
        calls = r.get("calls") or []
        lead = [c["prompt_tokens"] for c in calls if c.get("role") in LEADER_ROLES]
        work = [c["prompt_tokens"] for c in calls
                if c.get("role") not in LEADER_ROLES]
        if lead:
            leader_peak.append(max(lead))
        if work:
            worker_peak.append(max(work))
        pad_chars.append(sum(e.get("pad_chars", 0)
                             for e in r.get("trajectory") or []))
    return {"leader_peak_prompt_tokens": dist(leader_peak),
            "worker_peak_prompt_tokens": dist(worker_peak),
            "mean_pad_chars_per_episode": round(statistics.fmean(pad_chars))
            if pad_chars else 0}
