#!/usr/bin/env python3
"""Run several arms from one config, sequentially or in parallel.

    python scripts/sweep.py configs/retail_dev.yaml --trials 3
    python scripts/sweep.py configs/retail_dev.yaml --arms single multi_homogeneous
    python scripts/sweep.py configs/retail_test.yaml --trials 3 --parallel

--dry-run prints the episode count and nothing else, which is the cheap way to
check what a sweep would cost before starting it.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.config import REASONING_MODES, load_config

RUN = Path(__file__).resolve().parent / "run.py"
ARMS = ("single", "single_compact", "multi_homogeneous", "multi_fanout", "multi_handoff",
        "multi_orchestrator_writes",
        "multi_transaction_reads",
    "multi_transaction_verify", "multi_stateful_digest",
        "multi_stateful_full", "multi_stateful_ledger")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--frameworks", nargs="+", default=["langgraph"],
                    choices=("langgraph", "openai_sdk"))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--tasks", type=int)
    ap.add_argument("--concurrency", type=int,
                    help="episodes at once WITHIN each arm")
    ap.add_argument("--parallel", action="store_true",
                    help="run every arm at once; each writes its own results "
                         "dir. Combines with --concurrency: total in-flight "
                         "episodes is arms x concurrency.")
    ap.add_argument("--pad-tokens", type=int, nargs="+",
                    help="context-load levels to sweep (one run per level per "
                         "arm); omit to use the config's context_load")
    ap.add_argument("--name-prefix", default="",
                    help="passed to run.py: prefix for every run_name")
    ap.add_argument("--resume", action="store_true",
                    help="passed to run.py: skip tasks already in each arm's "
                         "episodes.jsonl (1-trial runs)")
    ap.add_argument("--task-ids",
                    help="passed to run.py: comma-separated task indices")
    ap.add_argument("--reasoning", choices=REASONING_MODES,
                    help="passed to run.py: keep or drop the model's thinking "
                         "between steps, in every arm of this sweep")
    ap.add_argument("--nudge-empty", action="store_true",
                    help="passed to run.py: nudge an agent whose closing "
                         "message is empty (LangGraph single/supervisor arms)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.task_ids:
        cfg.task_indices = [int(t) for t in args.task_ids.split(",")]
    n_tasks = args.tasks or len(cfg.task_indices)
    levels = args.pad_tokens or [None]
    jobs = [(fw, arm, lvl) for lvl in levels
            for fw in args.frameworks for arm in args.arms]
    episodes = len(jobs) * n_tasks * args.trials
    inflight = len(jobs) * (args.concurrency or 1) if args.parallel \
        else (args.concurrency or 1)
    print(f"{len(jobs)} arms x {n_tasks} tasks x {args.trials} trials "
          f"= {episodes} episodes  ({inflight} in flight at once)")
    for fw, arm, lvl in jobs:
        print(f"    {fw}/{arm}" + (f"  pad_tokens={lvl}" if lvl is not None else ""))
    if args.dry_run:
        return

    cmds = []
    for fw, arm, lvl in jobs:
        cmd = [sys.executable, str(RUN), str(args.config),
               "--framework", fw, "--architecture", arm,
               "--trials", str(args.trials)]
        if lvl is not None:
            cmd += ["--pad-tokens", str(lvl)]
        if args.name_prefix:
            cmd += ["--name-prefix", args.name_prefix]
        if args.tasks:
            cmd += ["--tasks", str(args.tasks)]
        if args.resume:
            cmd += ["--resume"]
        if args.task_ids:
            cmd += ["--task-ids", args.task_ids]
        if args.concurrency:
            cmd += ["--concurrency", str(args.concurrency)]
        if args.reasoning:
            cmd += ["--reasoning", args.reasoning]
        if args.nudge_empty:
            cmd += ["--nudge-empty"]
        cmds.append(cmd)

    logs = Path("logs"); logs.mkdir(exist_ok=True)
    if args.parallel:
        procs = []
        for (fw, arm, lvl), cmd in zip(jobs, cmds):
            tag = "" if lvl is None else f"_pad{lvl}"
            f = (logs / f"{cfg.task_split}_{fw}_{arm}{tag}.log").open("w")
            procs.append((f"{fw}/{arm}{tag}",
                          subprocess.Popen(cmd, stdout=f, stderr=f)))
        print(f"\nlaunched {len(procs)} arms; logs in {logs}/")
        failed = [n for n, p in procs if p.wait() != 0]
        print("failed arms:", failed or "none")
        sys.exit(1 if failed else 0)

    for (fw, arm, lvl), cmd in zip(jobs, cmds):
        tag = "" if lvl is None else f" pad_tokens={lvl}"
        print(f"\n=== {fw}/{arm}{tag}")
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            # pass run.py's code on: 75 (runner.INFRA_EXIT_CODE) tells
            # shell_scripts/run_night.sh the endpoint is down, not the arm
            print(f"arm {fw}/{arm}{tag} failed (exit {rc})", file=sys.stderr)
            sys.exit(rc)


if __name__ == "__main__":
    main()
