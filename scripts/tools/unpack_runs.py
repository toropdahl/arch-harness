#!/usr/bin/env python3
"""Rebuild results/<run>/episodes.jsonl from the published episodes in data/.

    python scripts/tools/unpack_runs.py                  # every run in data/
    python scripts/tools/unpack_runs.py 'thesis_t1_*'    # the runs matching a pattern

The analysis scripts read results/<run>/episodes.jsonl, the format the harness
writes. data/<run>/episodes/ holds the same episodes one file each, numbered in
the order they were logged; this joins them back, byte for byte, and copies the
run's config.yaml, summary files and episodes_infra.jsonl beside it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COPIED = ("config.yaml", "summary.json", "summaries.jsonl", "episodes_infra.jsonl")


def unpack(run: Path, out: Path) -> int:
    """Write out/episodes.jsonl from run/episodes/; returns the episode count."""
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((run / "episodes").glob("*.json"))
    with (out / "episodes.jsonl").open("w") as f:
        for path in files:
            # the harness writes each record with json.dumps' defaults
            f.write(json.dumps(json.loads(path.read_text())) + "\n")
    for name in COPIED:
        if (run / name).exists():
            shutil.copyfile(run / name, out / name)
    return len(files)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("patterns", nargs="*", default=["*"],
                    help="run names or shell-style patterns (default: all)")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--force", action="store_true",
                    help="overwrite runs that already exist under --out")
    args = ap.parse_args()

    runs = [d for d in sorted(args.data.iterdir())
            if (d / "episodes").is_dir()
            and any(fnmatch.fnmatch(d.name, p) for p in args.patterns)]
    for run in runs:
        out = args.out / run.name
        if (out / "episodes.jsonl").exists() and not args.force:
            print(f"skip {run.name}: {out}/episodes.jsonl exists (--force)")
            continue
        print(f"{run.name}: {unpack(run, out)} episodes")


if __name__ == "__main__":
    main()
