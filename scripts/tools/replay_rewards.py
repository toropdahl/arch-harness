#!/usr/bin/env python3
"""Recompute every episode's reward from its trajectory and compare it with the log.

    python scripts/tools/replay_rewards.py                    # thesis_* and reason_* runs
    python scripts/tools/replay_rewards.py results/RUN ...    # the runs named

For each episode tau-bench scored, the logged tool calls are replayed into a
fresh database (stopping at the transfer tool, as the benchmark does), the
reference actions into another, and the reward is 1 if the two hashes match and
every required output string occurs in a reply to the customer. Episodes the
environment never scored carry reward 0 and are only counted.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
from pathlib import Path

from tau_bench.envs.base import consistent_hash, to_hashable
from tau_bench.types import RESPOND_ACTION_NAME

RESULTS = Path("results")
TERMINAL = "transfer_to_human_agents"
SCORED = ("user_stop", "terminal_tool")


def domain(name: str):
    """(data loader, tools by name, tasks) of one tau-bench domain."""
    if name == "airline":
        from tau_bench.envs.airline.data import load_data
        from tau_bench.envs.airline.tasks_test import TASKS
        from tau_bench.envs.airline.tools import ALL_TOOLS
    else:
        from tau_bench.envs.retail.data import load_data
        from tau_bench.envs.retail.tasks_test import TASKS_TEST as TASKS
        from tau_bench.envs.retail.tools import ALL_TOOLS
    return load_data, {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}, TASKS


def replay(load_data, tools: dict, calls: list[tuple[str, dict]]) -> str:
    """The database hash after the calls, as Env.step applies them."""
    data = load_data()
    for name, kwargs in calls:
        if name == TERMINAL:
            break
        if name in tools:
            try:
                tools[name].invoke(data=data, **kwargs)
            except Exception:  # noqa: BLE001 - Env.step turns it into an observation
                pass
    return consistent_hash(to_hashable(data))


def kwargs_of(k) -> dict | None:
    if isinstance(k, dict):
        return k
    try:
        return ast.literal_eval(k)
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", type=Path,
                    help="run directories (default: results/thesis_t* and results/reason_t*)")
    args = ap.parse_args()
    runs = args.runs or sorted(d for pre in ("thesis_t", "reason_t")
                               for d in RESULTS.glob(f"{pre}[0-9]_*"))

    domains: dict[str, tuple] = {}
    gold: dict[tuple[str, int], str] = {}
    total = collections.Counter()
    flagged: list[str] = []
    for d in runs:
        if not (d / "episodes.jsonl").is_file():
            continue
        dom = "airline" if "_airline_" in d.name else "retail"
        if dom not in domains:
            domains[dom] = domain(dom)
        load_data, tools, tasks = domains[dom]
        eps = {}
        for line in (d / "episodes.jsonl").open():
            if line.strip():
                e = json.loads(line)
                eps[e["task_index"]] = e        # a resumed run: the latest per task
        c = collections.Counter()
        for ti, e in sorted(eps.items()):
            c["episodes"] += 1
            if e["terminated_by"] not in SCORED:
                c["not scored"] += 1
                if e["reward"]:
                    flagged.append(f"{d.name} task {ti}: reward {e['reward']} on "
                                   f"{e['terminated_by']}")
                continue
            task = tasks[ti]
            if (dom, ti) not in gold:
                gold[(dom, ti)] = replay(load_data, tools, [
                    (a.name, dict(a.kwargs)) for a in task.actions
                    if a.name != RESPOND_ACTION_NAME])
            calls = [(s["name"], kwargs_of(s.get("kwargs")))
                     for s in e["trajectory"] if s.get("role") == "tool"]
            if any(kw is None for _, kw in calls):
                c["arguments not readable"] += 1
                continue
            reward = float(replay(load_data, tools, calls) == gold[(dom, ti)])
            if reward and task.outputs:
                said = [str(s.get("content", "")).lower().replace(",", "")
                        for s in e["trajectory"] if s.get("role") == "assistant"]
                reward = float(all(any(o.lower() in m for m in said) for o in task.outputs))
            c["replayed"] += 1
            if reward != e["reward"]:
                c["mismatch"] += 1
                flagged.append(f"{d.name} task {ti}: recorded {e['reward']}, replayed "
                               f"{reward} ({e['terminated_by']})")
        total.update(c)
        print(f"{d.name}: " + ", ".join(f"{k} {v}" for k, v in c.items()), flush=True)

    print("\ntotal: " + ", ".join(f"{k} {v}" for k, v in total.items()))
    print(f"mismatches and other flags: {len(flagged)}")
    for line in flagged:
        print("  " + line)


if __name__ == "__main__":
    main()
