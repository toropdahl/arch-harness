#!/usr/bin/env python3
"""Correct rewards in runs made before the terminal-tool fix.

    python scripts/tools/rescore.py results/*/episodes.jsonl
    python scripts/tools/rescore.py --write results/oa_multi_mini/episodes.jsonl

THE BUG. tau-bench's Env.calculate_reward() builds its reference hash by
reloading the database and replaying the gold actions, and never restores the
agent's state:

    data_hash = self.get_data_hash()      # agent state
    self.data = self.data_load_func()     # reset
    for action in self.task.actions: self.step(action)
    gt_data_hash = self.get_data_hash()   # env.data is now GOLD

Stock tau-bench calls it once, at episode end, so that is harmless. This
harness used to ignore `done` when a terminal tool (transfer_to_human_agents)
fired, letting the episode continue. The env therefore scored twice: correctly
at the terminal tool, then again at ###STOP### comparing gold against gold,
where r_actions was automatically true. 178 episodes across 20 runs were
affected and 158 of them scored 1.0 -- biasing results toward whichever arm
escalated most, which is the multi-agent arms.

THE CORRECTION. In stock tau-bench the episode ends at the terminal tool, so
the correct reward is the one computed there. That value is logged as
`reward_at_terminal_tool` in the `env_terminal` trajectory entry, and it is
sound: the first calculate_reward() ran on the agent's true state, before the
mutation.

Episodes that called a terminal tool in runs predating the `env_terminal`
logging cannot be corrected -- they are reported as UNRESCORABLE and must be
excluded rather than used.

--write rewrites the file in place (a .bak copy is kept) and marks each
corrected episode with "rescored": true.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

TERMINAL = "transfer_to_human_agents"


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def correct(ep: dict) -> tuple[float | None, str]:
    """(corrected reward, status). None reward means unrescorable."""
    term = [s for s in ep["trajectory"] if s.get("role") == "env_terminal"]
    if term:
        r = term[0]["reward_at_terminal_tool"]
        return r, ("corrected" if r != ep["reward"] else "unchanged")
    called = any(s.get("role") == "tool" and s.get("name") == TERMINAL
                 for s in ep["trajectory"])
    if called:
        return None, "unrescorable"
    return ep["reward"], "unaffected"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--write", action="store_true",
                    help="rewrite the files in place (keeps a .bak)")
    args = ap.parse_args()

    print(f"{'run':38} {'n':>4} {'reported':>9} {'rescored':>9} {'delta':>7} "
          f"{'fixed':>6} {'UNRESC':>7}")
    any_unrescorable = False
    for f in args.files:
        if not f.is_file():
            continue
        eps = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if not eps:
            continue
        rid = eps[-1].get("run_id")
        latest = [e for e in eps if e.get("run_id") == rid] or eps

        fixed = unresc = 0
        kept: list[float] = []
        for e in eps:
            r, status = correct(e)
            if status == "corrected":
                fixed += 1
            if status == "unrescorable":
                unresc += 1
            if e in latest and r is not None:
                kept.append(r)
            if args.write and r is not None:
                if r != e["reward"]:
                    e["rescored"] = True
                    e["reward_as_logged"] = e["reward"]
                    e["reward"] = r

        reported = statistics.fmean(e["reward"] for e in latest)
        new = statistics.fmean(kept) if kept else float("nan")
        lo, hi = wilson(round(new * len(kept)), len(kept)) if kept else (0, 0)
        flag = "  <-- EXCLUDE" if unresc else ""
        print(f"{f.parent.name[:38]:38} {len(latest):4} {reported:9.3f} "
              f"{new:9.3f} {new - reported:+7.3f} {fixed:6} {unresc:7}{flag}")
        if kept:
            print(f"{'':38} rescored 95% CI [{lo:.3f}, {hi:.3f}]")
        any_unrescorable |= unresc > 0

        if args.write:
            shutil.copy(f, f.with_suffix(".jsonl.bak"))
            f.write_text("".join(json.dumps(e) + "\n" for e in eps))

    if args.write:
        print("\nfiles rewritten in place (.bak kept); corrected episodes carry "
              '"rescored": true and "reward_as_logged"')
    if any_unrescorable:
        print("\nWARNING: UNRESC episodes predate the env_terminal logging and "
              "cannot be corrected. Exclude those runs rather than quoting them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
