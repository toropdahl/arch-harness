#!/usr/bin/env python3
"""Figures for the handoff arm against the trial-1 arms on the same tasks
(notes/2026-11-04-handoff-arm.md).

    python scripts/tools/plot_handoff.py results/small_load_test_*  \
        --out notes/figures/handoff-qwen

Each argument is a results/<run>/ directory holding config.yaml and
episodes.jsonl; all runs must share one padding level. An arm is
(framework, architecture), read from the config snapshot. Writes:

  handoff_success.svg   success per arm with 95% Wilson interval
  handoff_paired.svg    tasks solved by only one side, handoff vs each arm,
                        with the exact McNemar p
  handoff_tokens.svg    mean prompt and completion tokens per episode
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test_runs import (GRID, INK, INK2, MUTED, Svg,  # noqa: E402
                               mcnemar_exact, tint, wilson)

# same hues as analyze_load.ARM_COLOUR; the SDK handoff keeps the handoff hue,
# tinted, since it is the same arm in another framework
ARMS = {
    ("langgraph", "single"):            ("Single", "#2a78d6"),
    ("langgraph", "single_compact"):    ("Single + trimming", "#1baf7a"),
    ("langgraph", "multi_homogeneous"): ("Supervisor", "#eb6834"),
    ("langgraph", "multi_fanout"):      ("Fan-out", "#eda100"),
    ("langgraph", "multi_handoff"):     ("Handoff (LangGraph)", "#8c5cd6"),
    ("openai_sdk", "multi_handoff"):    ("Handoff (Agents SDK)", tint("#8c5cd6", 0.4)),
}
HANDOFFS = [("langgraph", "multi_handoff"), ("openai_sdk", "multi_handoff")]
OTHERS = [a for a in ARMS if a not in HANDOFFS]


def load(dirs: list[Path]) -> tuple[dict, int]:
    runs, levels = {}, set()
    for d in dirs:
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        arm = (cfg["framework"], cfg["architecture"])
        if arm not in ARMS:
            continue
        levels.add(cfg.get("pad_tokens") or 0)
        eps = [json.loads(l) for l in (d / "episodes.jsonl").open()]
        runs[arm] = {
            "solved": {e["task_index"]: (e.get("reward") or 0) >= 1 for e in eps},
            "prompt": statistics.mean(e["metrics"]["prompt_tokens"] for e in eps),
            "completion": statistics.mean(e["metrics"]["completion_tokens"]
                                          for e in eps),
        }
    if len(levels) != 1:
        sys.exit(f"runs must share one padding level, got {sorted(levels)}")
    return runs, levels.pop()


def fig_success(runs, level, out: Path) -> None:
    arms = [a for a in ARMS if a in runs]
    n = len(next(iter(runs.values()))["solved"])
    s = Svg(760, 90 + 36 * len(arms), "Task success with 95% Wilson interval",
            f"{n} retail test tasks, 1 trial, qwen3.5-35b-a3b, padding {level}. "
            "Dashed line: single.")
    L, R, T = 190, 700, 70
    x = lambda v: L + (v - 0.4) / 0.5 * (R - L)
    for v in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s.line(x(v), T - 8, x(v), T + 36 * len(arms) - 8)
        s.text(x(v), T + 36 * len(arms) + 6, f"{v:.0%}", anchor="middle")
    ref = runs[("langgraph", "single")]["solved"]
    ref_rate = sum(ref.values()) / len(ref)
    s.add(f'<line x1="{x(ref_rate):.1f}" y1="{T - 8}" x2="{x(ref_rate):.1f}" '
          f'y2="{T + 36 * len(arms) - 8}" stroke="{MUTED}" stroke-width="1" '
          f'stroke-dasharray="4 3"/>')
    for i, a in enumerate(arms):
        label, c = ARMS[a]
        k = sum(runs[a]["solved"].values())
        lo, hi = wilson(k, n)
        y = T + 36 * i + 8
        s.text(L - 12, y + 4, label, size=12, fill=INK, anchor="end")
        s.line(x(lo), y, x(hi), y, stroke=c, width=2)
        s.dot(x(k / n), y, c, tip=f"{label}: {k}/{n} [{lo:.2f}, {hi:.2f}]")
        s.text(x(hi) + 8, y + 4, f"{k / n:.1%}", size=11, fill=INK2)
    s.save(out / "handoff_success.svg")


def fig_paired(runs, level, out: Path) -> None:
    rows = [(h, o) for h in HANDOFFS if h in runs for o in OTHERS if o in runs]
    s = Svg(760, 110 + 30 * len(rows) + 34 * len(HANDOFFS),
            "Tasks solved by only one side",
            f"Handoff vs each trial-1 arm on the same tasks, padding {level}. "
            "Exact McNemar p.")
    C, half, T = 400, 210, 80
    unit = half / 30
    s.text(C - 8, T - 12, "← only the other arm", size=11, anchor="end")
    s.text(C + 8, T - 12, "only handoff →", size=11)
    y = T
    for j, (h, o) in enumerate(rows):
        if not j or rows[j - 1][0] != h:
            y += 14 if j else 0
            s.text(24, y + 14, ARMS[h][0], size=12, fill=INK, weight="600")
            y += 22
        a, b = runs[h]["solved"], runs[o]["solved"]
        only_h = sum(a[t] and not b[t] for t in a)
        only_o = sum(b[t] and not a[t] for t in a)
        p = mcnemar_exact(only_h, only_o)
        s.text(C - half + 30, y + 16, f"vs {ARMS[o][0]}", size=11.5,
               fill=INK, anchor="end")
        s.bar(C - only_o * unit - 1, y + 4, only_o * unit, 16, ARMS[o][1],
              tip=f"only {ARMS[o][0]}: {only_o}")
        s.bar(C + 1, y + 4, only_h * unit, 16, ARMS[h][1],
              tip=f"only {ARMS[h][0]}: {only_h}")
        s.text(C - only_o * unit - 6, y + 16, str(only_o), size=11, fill=INK2,
               anchor="end")
        s.text(C + only_h * unit + 6, y + 16, str(only_h), size=11, fill=INK2)
        s.text(C + half + 40, y + 16, f"p = {p:.3f}" if p >= 0.001 else "p < 0.001",
               size=11, fill=INK if p < 0.05 else INK2,
               weight="600" if p < 0.05 else "400")
        y += 30
    s.line(C, T - 4, C, y + 2, stroke=MUTED)
    s.save(out / "handoff_paired.svg")


def fig_tokens(runs, level, out: Path) -> None:
    arms = [a for a in ARMS if a in runs]
    s = Svg(760, 90 + 30 * len(arms), "Tokens per episode",
            f"Mean over episodes, padding {level}. Prompt tokens are re-read "
            "context; completion tokens are generated text.")
    T = 72
    for p, (key, title, L, W, top) in enumerate([
            ("prompt", "prompt tokens (thousands)", 190, 260, 150),
            ("completion", "completion tokens (thousands)", 500, 230, 25)]):
        x = lambda v: L + v / top * W
        for v in range(0, top + 1, top // 5 if top >= 50 else 5):
            s.line(x(v), T - 6, x(v), T + 30 * len(arms) - 6)
            s.text(x(v), T + 30 * len(arms) + 8, str(v), anchor="middle")
        s.text(L, T - 14, title, size=11)
        for i, a in enumerate(arms):
            label, c = ARMS[a]
            y = T + 30 * i
            v = runs[a][key] / 1000
            if p == 0:
                s.text(L - 12, y + 12, label, size=12, fill=INK, anchor="end")
            s.bar(L, y, x(v) - L, 16, c, tip=f"{label}: {v:.1f}k {key}")
            s.text(x(v) + 6, y + 12, f"{v:.1f}", size=11, fill=INK2)
    s.save(out / "handoff_tokens.svg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs, level = load(args.dirs)
    missing = [ARMS[a][0] for a in [("langgraph", "single")] + HANDOFFS
               if a not in runs]
    if missing:
        sys.exit(f"missing runs: {missing}")
    args.out.mkdir(parents=True, exist_ok=True)
    fig_success(runs, level, args.out)
    fig_paired(runs, level, args.out)
    fig_tokens(runs, level, args.out)
    print(f"wrote 3 figures to {args.out}")


if __name__ == "__main__":
    main()
