#!/usr/bin/env python3
"""Run one experiment config.

    python scripts/run.py configs/<file>.yaml
    python scripts/run.py configs/<file>.yaml --trials 3
    python scripts/run.py configs/<file>.yaml --trials 3 --run-name dev_strict_t3

--trials overrides num_trials without needing a second config file. Use
--run-name to send the results to a fresh directory instead of appending to an
existing one.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.config import load_config
from harness.runner import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--trials", type=int, default=None,
                    help="override num_trials")
    ap.add_argument("--run-name", default=None,
                    help="override run_name (results/<run_name>/)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.trials is not None:
        cfg.num_trials = args.trials
    if args.run_name:
        cfg.run_name = args.run_name
    print(f"[{cfg.run_name}] {cfg.framework}/{cfg.architecture} "
          f"{len(cfg.task_indices)} tasks x {cfg.num_trials} trials "
          f"= {len(cfg.task_indices) * cfg.num_trials} episodes")
    run(cfg)
