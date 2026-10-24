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

from harness.config import load_config

RUN = Path(__file__).resolve().parent / "run.py"
ARMS = ("single", "multi_homogeneous", "multi_orchestrator_writes",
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
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    n_tasks = args.tasks or len(cfg.task_indices)
    jobs = [(fw, arm) for fw in args.frameworks for arm in args.arms]
    episodes = len(jobs) * n_tasks * args.trials
    inflight = len(jobs) * (args.concurrency or 1) if args.parallel \
        else (args.concurrency or 1)
    print(f"{len(jobs)} arms x {n_tasks} tasks x {args.trials} trials "
          f"= {episodes} episodes  ({inflight} in flight at once)")
    for fw, arm in jobs:
        print(f"    {fw}/{arm}")
    if args.dry_run:
        return

    cmds = []
    for fw, arm in jobs:
        cmd = [sys.executable, str(RUN), str(args.config),
               "--framework", fw, "--architecture", arm,
               "--trials", str(args.trials)]
        if args.tasks:
            cmd += ["--tasks", str(args.tasks)]
        if args.concurrency:
            cmd += ["--concurrency", str(args.concurrency)]
        cmds.append(cmd)

    logs = Path("logs"); logs.mkdir(exist_ok=True)
    if args.parallel:
        procs = []
        for (fw, arm), cmd in zip(jobs, cmds):
            f = (logs / f"{cfg.task_split}_{fw}_{arm}.log").open("w")
            procs.append((f"{fw}/{arm}", subprocess.Popen(cmd, stdout=f, stderr=f)))
        print(f"\nlaunched {len(procs)} arms; logs in {logs}/")
        failed = [n for n, p in procs if p.wait() != 0]
        print("failed arms:", failed or "none")
        sys.exit(1 if failed else 0)

    for (fw, arm), cmd in zip(jobs, cmds):
        print(f"\n=== {fw}/{arm}")
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"arm {fw}/{arm} failed")


if __name__ == "__main__":
    main()
