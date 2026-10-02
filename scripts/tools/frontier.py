#!/usr/bin/env python3
"""Cost-quality frontier across runs: a text table and a dependency-free SVG.

Reads one or more results/<run_name>/ directories, groups episodes by run_id
(so two executions of the same config are never blended), and reports success
rate with a task-clustered bootstrap interval against cost per episode.

    python scripts/tools/frontier.py                      # every run found
    python scripts/tools/frontier.py results/dev_*        # a subset
    python scripts/tools/frontier.py --out notes/frontier.svg

Warns when n_episodes != n_tasks x n_trials, which means a directory holds
episodes from more than one execution without run_id to separate them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness.runner import _bootstrap_ci, _per_task  # noqa: E402
import statistics  # noqa: E402

W, H = 720, 460
PAD = {"l": 78, "r": 150, "t": 34, "b": 56}
# one colour per architecture; shape-free so it reads in print too
COLOURS = {"single": "#1F6FB2", "multi_homogeneous": "#B4571A",
           "multi_orchestrator_writes": "#157F6B"}
FALLBACK = "#6B7585"


def load_groups(dirs: list[Path]) -> list[dict]:
    groups: list[dict] = []
    for d in dirs:
        f = d / "episodes.jsonl"
        if not f.is_file():
            continue
        eps = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if not eps:
            continue
        by_run: dict[str, list[dict]] = {}
        for e in eps:
            by_run.setdefault(e.get("run_id") or "unlabelled", []).append(e)
        for run_id, rows in by_run.items():
            rewards = _per_task(rows, lambda r: r["reward"])
            task_means = [statistics.fmean(v) for v in rewards.values()]
            costs = _per_task(rows, lambda r: r["metrics"]["cost_usd"])
            trials = sorted({r["trial"] for r in rows})
            per_trial = [statistics.fmean([r["reward"] for r in rows
                                           if r["trial"] == t]) for t in trials]
            lo, hi = _bootstrap_ci(task_means)
            groups.append({
                "label": d.name + ("" if len(by_run) == 1 else f" [{run_id}]"),
                "arch": rows[0].get("architecture", "?"),
                "framework": rows[0].get("framework", "?"),
                "run_id": run_id,
                "n_episodes": len(rows),
                "n_tasks": len(rewards),
                "n_trials": len(trials),
                "success": statistics.fmean(task_means),
                "ci": (lo, hi),
                "per_trial": [round(p, 3) for p in per_trial],
                "cost": statistics.fmean(
                    [statistics.fmean(v) for v in costs.values()]),
            })
    return sorted(groups, key=lambda g: g["cost"])


def table(groups: list[dict]) -> None:
    print(f"{'run':44} {'fw':11} {'eps':>4} {'tsk':>4} {'tr':>3} "
          f"{'success':>8} {'95% CI':>16} {'$/ep':>9}")
    for g in groups:
        lo, hi = g["ci"]
        ci = f"[{lo:.2f}, {hi:.2f}]" if lo is not None else "n/a"
        print(f"{g['label'][:44]:44} {g['framework'][:11]:11} "
              f"{g['n_episodes']:4} {g['n_tasks']:4} {g['n_trials']:3} "
              f"{g['success']:8.2f} {ci:>16} {g['cost']:9.4f}")
        if g["n_trials"] > 1:
            print(f"{'':44} per trial: {g['per_trial']}")
        expected = g["n_tasks"] * g["n_trials"]
        if g["n_episodes"] != expected:
            print(f"{'':44} !! {g['n_episodes']} episodes but "
                  f"{g['n_tasks']} tasks x {g['n_trials']} trials = {expected}"
                  f" -- this directory likely blends separate executions")


def svg(groups: list[dict], out: Path) -> None:
    xs = [g["cost"] for g in groups]
    ys = [g["success"] for g in groups] + \
         [v for g in groups for v in g["ci"] if v is not None]
    x0, x1 = 0.0, (max(xs) * 1.15 if xs else 1)
    y0, y1 = 0.0, min(1.0, max(ys + [0.1]) * 1.15)

    def px(v): return PAD["l"] + (v - x0) / (x1 - x0) * (W - PAD["l"] - PAD["r"])
    def py(v): return H - PAD["b"] - (v - y0) / (y1 - y0) * (H - PAD["t"] - PAD["b"])

    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{PAD["l"]}" y="20" font-size="14" font-weight="600" '
        f'fill="#171B22">Cost-quality frontier</text>',
    ]
    # gridlines + y ticks
    for i in range(6):
        v = y0 + (y1 - y0) * i / 5
        y = py(v)
        p.append(f'<line x1="{PAD["l"]}" y1="{y:.1f}" x2="{W-PAD["r"]}" '
                 f'y2="{y:.1f}" stroke="#E6EAEF"/>')
        p.append(f'<text x="{PAD["l"]-8}" y="{y+4:.1f}" font-size="11" '
                 f'text-anchor="end" fill="#6B7585">{v:.2f}</text>')
    # x ticks
    for i in range(6):
        v = x0 + (x1 - x0) * i / 5
        x = px(v)
        p.append(f'<line x1="{x:.1f}" y1="{H-PAD["b"]}" x2="{x:.1f}" '
                 f'y2="{H-PAD["b"]+4}" stroke="#C2CAD4"/>')
        p.append(f'<text x="{x:.1f}" y="{H-PAD["b"]+18}" font-size="11" '
                 f'text-anchor="middle" fill="#6B7585">${v:.4f}</text>')
    p.append(f'<line x1="{PAD["l"]}" y1="{H-PAD["b"]}" x2="{W-PAD["r"]}" '
             f'y2="{H-PAD["b"]}" stroke="#A9B2BF"/>')
    p.append(f'<line x1="{PAD["l"]}" y1="{PAD["t"]}" x2="{PAD["l"]}" '
             f'y2="{H-PAD["b"]}" stroke="#A9B2BF"/>')
    p.append(f'<text x="{(PAD["l"]+W-PAD["r"])/2}" y="{H-10}" font-size="12" '
             f'text-anchor="middle" fill="#434C59">cost per episode (USD)</text>')
    p.append(f'<text transform="translate(18,{(PAD["t"]+H-PAD["b"])/2}) '
             f'rotate(-90)" font-size="12" text-anchor="middle" '
             f'fill="#434C59">tau-bench success rate</text>')

    for i, g in enumerate(groups):
        c = COLOURS.get(g["arch"], FALLBACK)
        x, y = px(g["cost"]), py(g["success"])
        lo, hi = g["ci"]
        if lo is not None:
            p.append(f'<line x1="{x:.1f}" y1="{py(lo):.1f}" x2="{x:.1f}" '
                     f'y2="{py(hi):.1f}" stroke="{c}" stroke-width="1.5"/>')
            for v in (lo, hi):
                p.append(f'<line x1="{x-4:.1f}" y1="{py(v):.1f}" '
                         f'x2="{x+4:.1f}" y2="{py(v):.1f}" stroke="{c}" '
                         f'stroke-width="1.5"/>')
        marker = "4.5" if g["framework"] == "langgraph" else "3"
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{marker}" fill="{c}"/>'
                 if g["framework"] == "langgraph" else
                 f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" '
                 f'fill="none" stroke="{c}" stroke-width="2"/>')
        p.append(f'<text x="{W-PAD["r"]+12}" y="{PAD["t"]+14+i*16}" '
                 f'font-size="10.5" fill="{c}">{g["label"][:26]}</text>')
    p.append(f'<text x="{W-PAD["r"]+12}" y="{H-PAD["b"]-4}" font-size="9.5" '
             f'fill="#6B7585">circle=langgraph square=sdk</text>')
    p.append('<text x="%d" y="%d" font-size="9.5" fill="#6B7585">'
             'bars: 95%% bootstrap CI over tasks</text>'
             % (W - PAD["r"] + 12, H - PAD["b"] + 12))
    p.append("</svg>")
    out.write_text("\n".join(p), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=Path("notes/frontier.svg"))
    args = ap.parse_args()
    dirs = args.dirs or sorted(d for d in Path("results").iterdir() if d.is_dir())
    groups = load_groups(dirs)
    if not groups:
        sys.exit("no episodes found")
    table(groups)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    svg(groups, args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
