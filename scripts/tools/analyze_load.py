#!/usr/bin/env python3
"""Analysis of the context-load experiment (notes/2026-10-25-context-load-plan.md).

    python scripts/tools/analyze_load.py results/pilot_dev_*
    python scripts/tools/analyze_load.py results/test_langgraph_* \
        --out notes/figures/load --json notes/figures/load/stats.json

Each argument is a results/<run>/ directory holding config.yaml and
episodes.jsonl. A cell is (architecture, pad_tokens), read from the config
snapshot, so run names do not matter. Reports, per cell:

  outcome        success with Wilson CI, escalations, cost, LLM calls, wall time
  manipulation   leader peak prompt tokens (H2), worker peak, padding chars
  communication  what the agents send each other -- see below
  interference   padding ids that the agent USED, i.e. load that acted as
                 distraction rather than as length
  H1             difference-in-differences of single vs multi between the
                 lowest and highest level, paired bootstrap CI over tasks

Communication (multi-agent cells only). The hypothesis says workers keep the
supervisor's context small by absorbing tool traffic and returning compact
reports. That is a claim about the CHANNEL between agents, so it is measured
directly:

  instruction chars      supervisor -> worker, per delegation
  report chars           worker -> supervisor, per delegation (mean, p90)
  compression            report chars / tool-observation chars inside the same
                         delegation; the share of tool traffic that crosses the
                         boundary
  report leakage         share of reports carrying an id that exists ONLY in
                         padding: the worker passed load through to the leader
  BLOCKED / zero-tool    worker status and work per delegation
  delegations/episode    round trips

"Padding-only" ids: ids found in related_products blocks that never occur in
any unpadded observation, user message or instruction of the episode. An id
that is both padding and legitimately relevant (a product the customer later
asks about) is excluded, so leakage and interference are not over-counted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test_runs import (AXIS, GRID, INK, INK2, MUTED, Svg,  # noqa: E402
                               mcnemar_exact, wilson)

IDS = re.compile(r"(?<!\d)\d{10}(?!\d)|#W\d{7}")
PAD_KEY = "related_products"
LEADER_ROLES = ("agent", "supervisor", "triage", "action")   # see runner.py
ARM_COLOUR = {"single": "#2a78d6", "multi_homogeneous": "#eb6834",
              "single_compact": "#1baf7a", "multi_fanout": "#eda100",
              "multi_handoff": "#8c5cd6"}
FALLBACK = "#898781"


# --- loading ---------------------------------------------------------------

def load_cells(dirs: list[Path]) -> dict[tuple[str, int], list[dict]]:
    cells: dict[tuple[str, int], list[dict]] = {}
    for d in dirs:
        cfg_p, ep_p = d / "config.yaml", d / "episodes.jsonl"
        if not (cfg_p.is_file() and ep_p.is_file()):
            print(f"skip {d}: needs config.yaml and episodes.jsonl")
            continue
        cfg = yaml.safe_load(cfg_p.read_text())
        pad = int(((cfg.get("context_load") or {}).get("pad_tokens")) or 0)
        eps = select_execution(
            [json.loads(l) for l in ep_p.read_text().splitlines() if l.strip()],
            d.name)
        key = (eps[0]["architecture"], pad)
        if key in cells:
            print(f"!! two dirs for cell {key}; keeping the later one ({d})")
        cells[key] = eps
    return cells


def select_execution(eps: list[dict], name: str = "") -> list[dict]:
    """The episodes of ONE logical run from a dir that may hold several.

    episodes.jsonl is append-only, so a dir can hold unrelated executions of
    the same run_name -- on the GPU box, test_langgraph_single holds the
    pre-fix Oct 19 run (3 trials) as well as the Oct 25 post-fix run. Blending
    them would put pre-fix rewards into the baseline.

    Rule: take the latest execution. An earlier execution is merged in only if
    it is a --resume partner -- none of its (task, trial) pairs appear in any
    later execution, and it used the same trials -- so a resumed run is whole
    but an old full run is never mixed in.
    """
    by_run: dict[str, list[dict]] = {}
    for e in eps:
        by_run.setdefault(e.get("run_id") or "", []).append(e)
    order = sorted(by_run, reverse=True)
    keep = list(by_run[order[0]])
    trials = {e.get("trial", 0) for e in keep}
    seen = {(e["task_index"], e.get("trial", 0)) for e in keep}
    merged, skipped = [order[0]], []
    for rid in order[1:]:
        pairs = {(e["task_index"], e.get("trial", 0)) for e in by_run[rid]}
        same_trials = {t for _, t in pairs} <= trials
        if same_trials and not (pairs & seen):
            keep += by_run[rid]
            seen |= pairs
            merged.append(rid)
        else:
            skipped.append(rid)
    if len(merged) > 1:
        print(f"note: {name} merges resumed executions {sorted(merged)}")
    if skipped:
        print(f"note: {name} ignores {len(skipped)} older execution(s) {skipped}")
    return keep


# --- per-episode measurements ---------------------------------------------

def strip_padding(obs: str) -> str:
    try:
        parsed = json.loads(obs)
    except (TypeError, ValueError):
        return obs
    if isinstance(parsed, dict) and PAD_KEY in parsed:
        parsed.pop(PAD_KEY)
        return json.dumps(parsed)
    return obs


def padding_only_ids(traj: list[dict]) -> set[str]:
    padded, legit = set(), set()
    for e in traj:
        role = e.get("role")
        if role == "tool":
            obs = str(e.get("observation", ""))
            legit |= set(IDS.findall(strip_padding(obs)))
            legit |= set(IDS.findall(json.dumps(e.get("kwargs"))))
            if e.get("pad_chars"):
                try:
                    padded |= set(IDS.findall(json.dumps(json.loads(obs).get(PAD_KEY))))
                except (TypeError, ValueError, AttributeError):
                    pass
        elif role == "user":
            legit |= set(IDS.findall(str(e.get("content"))))
    return padded - legit


def episode_stats(ep: dict) -> dict:
    traj = ep.get("trajectory") or []
    calls = ep.get("calls") or []
    lead = [c["prompt_tokens"] for c in calls if c.get("role") in LEADER_ROLES]
    work = [c["prompt_tokens"] for c in calls if c.get("role") not in LEADER_ROLES]
    pad_ids = padding_only_ids(traj)

    # The supervisor can call two workers in ONE turn; LangGraph then runs
    # them concurrently and the trajectory interleaves start, start, end, end.
    # Open delegations are therefore a list, each end is matched to the oldest
    # open delegation of the same worker, and a tool call made while more than
    # one delegation is open is attributed to the most recent one and counted
    # as ambiguous.
    delegations: list[dict] = []
    open_: list[dict] = []
    used_pad = False
    ambiguous = 0
    for e in traj:
        role = e.get("role")
        if role == "delegation_start":
            open_.append({"worker": e.get("worker"),
                          "instr": len(e.get("instruction") or ""),
                          "obs": 0, "tools": 0})
        elif role == "tool":
            kw_ids = set(IDS.findall(json.dumps(e.get("kwargs"))))
            used_pad |= bool(kw_ids & pad_ids)
            if open_:
                ambiguous += len(open_) > 1
                open_[-1]["obs"] += len(str(e.get("observation", "")))
                open_[-1]["tools"] += 1
        elif role == "delegation_end" and open_:
            i = next((k for k, d in enumerate(open_)
                      if d["worker"] == e.get("worker")), 0)
            cur = open_.pop(i)
            rep = e.get("report") or ""
            cur["report"] = len(rep)
            cur["leak"] = bool(set(IDS.findall(rep)) & pad_ids)
            cur["blocked"] = "STATUS: BLOCKED" in rep
            # a worker whose prompt outgrew the serving window: _run_worker
            # returns the exception text as the report and the episode goes on
            cur["overflow"] = "maximum context length" in rep.lower()
            delegations.append(cur)
        elif role == "assistant":
            used_pad |= bool(set(IDS.findall(str(e.get("content")))) & pad_ids)

    return {
        "task": ep["task_index"], "trial": ep.get("trial", 0),
        "reward": ep["reward"], "term": ep["terminated_by"],
        "cost": ep["metrics"]["cost_usd"], "calls": ep["metrics"]["n_llm_calls"],
        "wall": ep["metrics"]["wall_time_s"],
        "leader_peak": max(lead) if lead else None,
        "worker_peak": max(work) if work else None,
        "pad_chars": sum(e.get("pad_chars", 0) for e in traj),
        "n_pad_ids": len(pad_ids), "used_pad": used_pad,
        "delegations": delegations,
        "ambiguous_tool_calls": ambiguous,
    }


# --- aggregation -----------------------------------------------------------

def q(vals: list[float], p: float):
    s = sorted(v for v in vals if v is not None)
    return s[min(len(s) - 1, int(p * len(s)))] if s else None


def summarise(stats: list[dict]) -> dict:
    n = len(stats)
    k = sum(s["reward"] for s in stats)
    lo, hi = wilson(k, n)
    dels = [d for s in stats for d in s["delegations"]]
    out = {
        "n": n, "success": k / n, "ci": [lo, hi],
        "escalations": sum(s["term"] == "terminal_tool" for s in stats),
        "truncated": sum(s["term"] in ("time_limit", "rate_limited",
                                       "context_overflow") for s in stats),
        "context_overflow": sum(s["term"] == "context_overflow" for s in stats),
        # success over episodes that ran to completion -- the upper bracket
        "success_excl_truncated": (lambda ok: sum(s["reward"] for s in ok) / len(ok)
                                   if ok else None)(
            [s for s in stats if s["term"] not in ("time_limit", "rate_limited",
                                                   "context_overflow")]),
        "errors": sum(s["term"] == "agent_error" for s in stats),
        "cost": statistics.fmean(s["cost"] for s in stats),
        "calls": statistics.fmean(s["calls"] for s in stats),
        "wall": statistics.fmean(s["wall"] for s in stats),
        "leader_peak_median": q([s["leader_peak"] for s in stats], 0.5),
        "leader_peak_p90": q([s["leader_peak"] for s in stats], 0.9),
        "worker_peak_median": q([s["worker_peak"] for s in stats], 0.5),
        "pad_chars_mean": statistics.fmean(s["pad_chars"] for s in stats),
        "interference_eps": sum(s["used_pad"] for s in stats),
        "interference_success": (statistics.fmean(s["reward"] for s in stats
                                                  if s["used_pad"])
                                 if any(s["used_pad"] for s in stats) else None),
    }
    if dels:
        comp = [d["report"] / d["obs"] for d in dels if d["obs"]]
        out["comm"] = {
            "delegations_per_ep": len(dels) / n,
            "instruction_chars": statistics.fmean(d["instr"] for d in dels),
            "report_chars": statistics.fmean(d["report"] for d in dels),
            "report_chars_median": statistics.median(d["report"] for d in dels),
            "reports_over_5k": sum(d["report"] > 5000 for d in dels),
            "report_chars_p90": q([d["report"] for d in dels], 0.9),
            "compression": statistics.median(comp) if comp else None,
            "leak_rate": sum(d["leak"] for d in dels) / len(dels),
            "blocked_rate": sum(d["blocked"] for d in dels) / len(dels),
            "zero_tool_rate": sum(d["tools"] == 0 for d in dels) / len(dels),
            "ambiguous_tool_calls": sum(s["ambiguous_tool_calls"] for s in stats),
            "worker_overflow_reports": sum(d.get("overflow", False) for d in dels),
        }
    return out


def did(cells_stats, lo_lvl: int, hi_lvl: int, a="single", b="multi_homogeneous",
        reps: int = 4000, seed: int = 0) -> dict | None:
    """(a_lo - a_hi) - (b_lo - b_hi) on tasks present in all four cells,
    paired bootstrap over tasks. Positive = a degrades more than b (H1)."""
    keys = [(a, lo_lvl), (a, hi_lvl), (b, lo_lvl), (b, hi_lvl)]
    if not all(k in cells_stats for k in keys):
        return None
    by = {k: {} for k in keys}
    for k in keys:
        for s in cells_stats[k]:
            by[k].setdefault(s["task"], []).append(s["reward"])
    tasks = sorted(set.intersection(*(set(by[k]) for k in keys)))
    m = {k: {t: statistics.fmean(by[k][t]) for t in tasks} for k in keys}

    def est(ts):
        f = lambda k: statistics.fmean(m[k][t] for t in ts)
        return (f(keys[0]) - f(keys[1])) - (f(keys[2]) - f(keys[3]))

    rng = random.Random(seed)
    boots = sorted(est([tasks[rng.randrange(len(tasks))] for _ in tasks])
                   for _ in range(reps))
    return {"a": a, "b": b, "levels": [lo_lvl, hi_lvl], "n_tasks": len(tasks),
            "estimate": est(tasks),
            "ci95": [boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]]}


def per_level_mcnemar(cells_stats, level, a="single", b="multi_homogeneous"):
    if (a, level) not in cells_stats or (b, level) not in cells_stats:
        return None
    ra = {s["task"]: s["reward"] for s in cells_stats[(a, level)]}
    rb = {s["task"]: s["reward"] for s in cells_stats[(b, level)]}
    ts = sorted(set(ra) & set(rb))
    a_only = sum(1 for t in ts if ra[t] == 1 and rb[t] == 0)
    b_only = sum(1 for t in ts if ra[t] == 0 and rb[t] == 1)
    return {"n": len(ts), "a_only": a_only, "b_only": b_only,
            "p": mcnemar_exact(a_only, b_only)}


# --- figures ---------------------------------------------------------------

def line_chart(summ: dict, metric, title: str, subtitle: str, ylabel: str,
               out: Path, fmt=lambda v: f"{v:.2f}", ymax=None, with_ci=False):
    arms = sorted({a for a, _ in summ}, key=lambda a: list(ARM_COLOUR).index(a)
                  if a in ARM_COLOUR else 99)
    levels = sorted({l for _, l in summ})
    vals = [metric(summ[k]) for k in summ if metric(summ[k]) is not None]
    if not vals or len(levels) < 1:
        return
    top = ymax or max(vals) * 1.15
    s = Svg(760, 396, title, subtitle)
    L, R, T, B = 80, 560, 84, 330
    x = (lambda i: L + i / max(len(levels) - 1, 1) * (R - L))
    y = lambda v: B - v / top * (B - T)
    for i in range(6):
        v = top * i / 5
        s.line(L, y(v), R, y(v), stroke=GRID)
        s.text(L - 10, y(v) + 4, fmt(v), anchor="end")
    for i, lv in enumerate(levels):
        s.text(x(i), B + 18, f"{lv} tok/obs", anchor="middle", fill=INK2)
    s.text((L + R) / 2, B + 38, "padding per padded tool observation",
           anchor="middle", fill=MUTED)
    s.text(16, T - 10, ylabel, fill=INK2)
    ends = []
    for j, arm in enumerate(arms):
        c = ARM_COLOUR.get(arm, FALLBACK)
        dx = (j - (len(arms) - 1) / 2) * 7       # dodge so intervals do not overlap
        pts = [(x(i) + dx, y(metric(summ[(arm, lv)])), metric(summ[(arm, lv)]), lv)
               for i, lv in enumerate(levels)
               if (arm, lv) in summ and metric(summ[(arm, lv)]) is not None]
        if not pts:
            continue
        if with_ci:
            for (px_, _, _, lv) in pts:
                lo, hi = summ[(arm, lv)]["ci"]
                s.line(px_, y(lo), px_, y(hi), stroke=c, width=1.5)
        if len(pts) > 1:
            s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _, _ in pts)}" '
                  f'fill="none" stroke="{c}" stroke-width="2"/>')
        for px_, py_, v, lv in pts:
            s.dot(px_, py_, c, r=4.5, tip=f"{arm} @ {lv}: {fmt(v)}")
        ends.append([pts[-1][1], f"{arm} {fmt(pts[-1][2])}", c])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for ly, label, _ in ends:
        s.text(R + 14, ly + 4, label, size=11, fill=INK2)
    s.save(out)


# --- main ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, help="directory for SVG figures")
    ap.add_argument("--json", type=Path, help="write all numbers here")
    args = ap.parse_args()

    cells = load_cells(args.dirs)
    if not cells:
        sys.exit("no cells loaded")
    cell_stats = {k: [episode_stats(e) for e in eps] for k, eps in cells.items()}
    summ = {k: summarise(v) for k, v in cell_stats.items()}
    levels = sorted({l for _, l in summ})

    print(f"{'cell':34} {'n':>3} {'succ':>5} {'95% CI':>13} {'esc':>3} "
          f"{'lead pk med':>11} {'p90':>6} {'wrk pk':>6} {'pad ch':>7} "
          f"{'$/ep':>7} {'calls':>5} {'intf':>4}")
    for (arm, lv), m in sorted(summ.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{arm + ' @' + str(lv):34} {m['n']:3} {m['success']:5.2f} "
              f"[{m['ci'][0]:.2f}, {m['ci'][1]:.2f}] {m['escalations']:3} "
              f"{m['leader_peak_median'] or 0:11} {m['leader_peak_p90'] or 0:6} "
              f"{m['worker_peak_median'] or 0:6} {m['pad_chars_mean']:7.0f} "
              f"{m['cost']:7.4f} {m['calls']:5.1f} {m['interference_eps']:4}")
        if m["truncated"] or m["errors"]:
            print(f"{'':34} !! {m['truncated']} truncated "
                  f"({m['context_overflow']} context_overflow), "
                  f"{m['errors']} agent_error; success excluding truncated "
                  f"{(m['success_excl_truncated'] or 0):.2f}")

    comm_cells = {k: m["comm"] for k, m in summ.items() if "comm" in m}
    if comm_cells:
        print(f"\ncommunication  {'cell':28} {'del/ep':>6} {'instr':>6} "
              f"{'rep mean':>8} {'median':>6} {'>5k':>4} {'compr':>6} {'leak':>5} "
              f"{'BLOCK':>6} {'0-tool':>6}")
        for (arm, lv), c in sorted(comm_cells.items(), key=lambda kv: kv[0][1]):
            print(f"{'':15}{arm + ' @' + str(lv):28} {c['delegations_per_ep']:6.2f} "
                  f"{c['instruction_chars']:6.0f} {c['report_chars']:8.0f} "
                  f"{c['report_chars_median']:6.0f} {c['reports_over_5k']:4} "
                  f"{(c['compression'] or 0):6.3f} {c['leak_rate']:5.1%} "
                  f"{c['blocked_rate']:6.1%} {c['zero_tool_rate']:6.1%}")

    tests = {"did": None, "per_level": {}}
    if len(levels) >= 2:
        tests["did"] = did(cell_stats, levels[0], levels[-1])
        tests["did_compact"] = did(cell_stats, levels[0], levels[-1],
                                   a="single", b="single_compact")
    for lv in levels:
        tests["per_level"][lv] = per_level_mcnemar(cell_stats, lv)
    if tests["did"]:
        d = tests["did"]
        print(f"\nH1 DiD (single - multi), levels {d['levels']}, {d['n_tasks']} tasks: "
              f"{d['estimate']:+.3f}  95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    if tests.get("did_compact"):
        d = tests["did_compact"]
        print(f"H3 DiD (single - single_compact): {d['estimate']:+.3f}  "
              f"95% CI [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    for lv, t in tests["per_level"].items():
        if t:
            print(f"  level {lv}: single-only {t['a_only']}, multi-only {t['b_only']}, "
                  f"McNemar p = {t['p']:.3f}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        line_chart(summ, lambda m: m["success"], "Success by context load",
                   "One line per arm; bars are 95% Wilson intervals. H1: does "
                   "single fall faster than multi?", "task success",
                   args.out / "load_success.svg", ymax=1.0, with_ci=True)
        line_chart(summ, lambda m: m["leader_peak_median"],
                   "Leader context by load (manipulation check, H2)",
                   "Median per-episode peak prompt tokens of the agent that "
                   "talks to the customer.", "tokens",
                   args.out / "load_leader_peak.svg", fmt=lambda v: f"{v/1000:.0f}k")
        line_chart({k: m for k, m in summ.items() if "comm" in m},
                   lambda m: m["comm"]["report_chars"],
                   "Worker report size by load (communication)",
                   "Mean chars per worker -> supervisor report. Compare the "
                   "median in stats.json: a rising mean with a flat median is "
                   "a few raw dumps.", "chars",
                   args.out / "load_report_chars.svg", fmt=lambda v: f"{v:.0f}")
        line_chart({k: m for k, m in summ.items() if "comm" in m},
                   lambda m: m["comm"]["leak_rate"],
                   "Padding leaked through worker reports",
                   "Share of reports carrying an id that exists only in "
                   "padding.", "share of reports",
                   args.out / "load_leak.svg", fmt=lambda v: f"{v:.0%}")
        print(f"\nfigures in {args.out}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"cells": {f"{a}@{l}": m for (a, l), m in summ.items()},
             "tests": tests}, indent=1, default=str))


if __name__ == "__main__":
    main()
