#!/usr/bin/env python3
"""Analysis of the 2026-10-25 GPU test-split runs, with dependency-free SVGs.

Reads the three post-fix full runs (single, multi_homogeneous,
multi_stateful_ledger; 115 tasks x 1 trial, qwen3.5-397b), the pre-fix runs
from 2026-10-18/19 (rescored where the trajectory allows it), and every
trajectory file available, and joins them to the tau-bench task definitions.

    python scripts/tools/analyze_test_runs.py
    python scripts/tools/analyze_test_runs.py --out notes/figures/2026-10-25

Writes one SVG per figure plus stats.json (every number quoted in
notes/2026-10-25-test-runs.md) and prints a text summary.

Rescoring: an episode whose trajectory holds an env_terminal entry takes
reward_at_terminal_tool, as in scripts/tools/rescore.py. The old single run
exists only as a log, so it cannot be rescored and is an UPPER BOUND.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import statistics
from pathlib import Path

from tau_bench.envs.retail.tasks_test import TASKS_TEST

LOGS = Path("remote logs")
N_TASKS = len(TASKS_TEST)
WRITE_TOOLS = {"cancel_pending_order", "exchange_delivered_order_items",
               "modify_pending_order_items", "modify_pending_order_address",
               "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"}
TERMINAL = "transfer_to_human_agents"

# run key -> (source file, label). Order is display order.
RUNS = {
    "single":     ("20261024T222432Z_single.log", "single"),
    "homog":      ("20261024T222432Z_multi_homogeneous.log", "multi_homogeneous"),
    "ledger":     ("20261024T222432Z_multi_stateful_ledger.log", "multi_stateful_ledger"),
    "single_old": ("single.log", "single (Oct 19, not rescorable)"),
    "homog_old":  ("multi_homogenous_episodes.jsonl", "multi_homogeneous (Oct 18)"),
    "trans_old":  ("multi_transaction.jsonl", "multi_transaction_reads (Oct 19)"),
}
NEW = ["single", "homog", "ledger"]
# runs whose rewards are trustworthy (post-fix, or rescored from trajectories)
TRUSTED = ["single", "homog", "ledger", "homog_old", "trans_old"]
TRAJECTORIES = {
    "homog_old":  "multi_homogenous_episodes.jsonl",
    "trans_old":  "multi_transaction.jsonl",
    "ledger_pre": "remote_stateful_ledger.jsonl",   # 17 eps, pre-fix, rescored
    "homog_new":  "latest.jsonl",                   # first 28 eps of new homog
}
TRAJ_LABEL = {"homog_old": "homog Oct 18 (115)", "trans_old": "trans_reads Oct 19 (115)",
              "ledger_pre": "ledger Oct 24 (17)", "homog_new": "homog Oct 25 (28)"}

# reference palette (dataviz skill, light mode). Colour follows the ARM; an
# older run of the same arm keeps the hue and is drawn hollow.
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e",
                                         "#898781", "#e1e0d9", "#c3c2b7")
ARM_COLOUR = {"single": "#2a78d6", "homog": "#eb6834", "ledger": "#1baf7a",
              "trans": "#eda100"}
FONT = 'system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif'


def arm_of(key: str) -> str:
    return key.split("_")[0]


def colour(key: str) -> str:
    return ARM_COLOUR[arm_of(key)]


def hollow(key: str) -> bool:
    return key.endswith("_old") or key.endswith("_pre")


# --- loading ---------------------------------------------------------------

LINE = re.compile(r"(\d+)/(\d+) trial=(\d+) task=(\d+) reward=([\d.]+) "
                  r"cost=\$([\d.]+) \((\w+)\)")


def load_log(path: Path) -> tuple[dict[int, dict], dict]:
    """Per-episode lines plus the trailing JSON summary of a run log."""
    eps, text = {}, path.read_text()
    for line in text.splitlines():
        m = LINE.search(line)
        if m:
            eps[int(m[4])] = {"r": float(m[5]), "cost": float(m[6]),
                              "term": m[7], "order": int(m[1])}
    summary = json.loads(text[text.index("\n{") + 1:]) if "\n{" in text else {}
    return eps, summary


def load_jsonl(path: Path) -> dict[int, dict]:
    eps = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        r, term = e["reward"], e["terminated_by"]
        for t in e.get("trajectory") or []:
            if t.get("role") == "env_terminal":
                r, term = t["reward_at_terminal_tool"], "terminal_tool"
        eps[e["task_index"]] = {"r": r, "cost": e["metrics"]["cost_usd"],
                                "term": term, "e": e}
    return eps


def load_runs() -> tuple[dict[str, dict[int, dict]], dict[str, dict]]:
    runs, summaries = {}, {}
    for key, (f, _) in RUNS.items():
        p = LOGS / f
        if p.suffix == ".log":
            runs[key], summaries[key] = load_log(p)
        else:
            runs[key] = load_jsonl(p)
    return runs, summaries


def task_features() -> dict[int, dict]:
    return {i: {"outputs": bool(t.outputs),
                "n_writes": sum(a.name in WRITE_TOOLS for a in t.actions),
                "n_actions": len(t.actions),
                "gold_transfer": any(a.name == TERMINAL for a in t.actions)}
            for i, t in enumerate(TASKS_TEST)}


# --- statistics ------------------------------------------------------------

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def mcnemar_exact(b: int, c: int) -> float:
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2x2 table [[a, b], [c, d]], exact, summing tables no more likely."""
    n1, n2, m1 = a + b, c + d, a + c
    def pmf(x): return math.comb(n1, x) * math.comb(n2, m1 - x) / math.comb(n1 + n2, m1)
    p0 = pmf(a)
    lo, hi = max(0, m1 - n2), min(n1, m1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def paired(a: dict, b: dict, tasks=None) -> dict:
    tasks = sorted(set(a) & set(b)) if tasks is None else tasks
    a_only = [t for t in tasks if a[t]["r"] == 1 and b[t]["r"] == 0]
    b_only = [t for t in tasks if a[t]["r"] == 0 and b[t]["r"] == 1]
    return {"n": len(tasks), "a_only": a_only, "b_only": b_only,
            "both": sum(1 for t in tasks if a[t]["r"] == 1 and b[t]["r"] == 1),
            "neither": sum(1 for t in tasks if a[t]["r"] == 0 and b[t]["r"] == 0),
            "p": mcnemar_exact(len(a_only), len(b_only))}


def mcnemar_power(diff: float, discordance: float, n: int = N_TASKS,
                  sims: int = 4000, seed: int = 0) -> float:
    """Power of exact McNemar at alpha=.05 for a true success difference."""
    rng = random.Random(seed)
    pb, pc = (discordance + diff) / 2, (discordance - diff) / 2
    hits = 0
    for _ in range(sims):
        b = c = 0
        for _ in range(n):
            u = rng.random()
            if u < pb:
                b += 1
            elif u < pb + pc:
                c += 1
        hits += mcnemar_exact(b, c) < 0.05
    return hits / sims


# --- trajectory behaviour --------------------------------------------------

IDS = re.compile(r"(?<!\d)\d{10}(?!\d)|#W\d{7}")
ALREADY = re.compile(r"already (retrieved|called|attempted|been)", re.I)
POLICY_REFUSAL = re.compile(r"(not permitted|conflicts with domain policy|"
                            r"policy (states|prohibits)|already authenticated)", re.I)


def behaviour(eps: dict[int, dict]) -> dict:
    """Worker-level behaviour of one trajectory set.

    unsupported_ids  a report cites an order/item/product id that appeared in
                     no earlier tool observation, tool argument, user message
                     or instruction in the episode -- i.e. it was invented.
    """
    n_del = zero_tool = blocked = already = refusals = unsupported = 0
    tools = errors = dups = calc = 0
    calc_eps, unsupported_cases = [], []
    for task, ep in sorted(eps.items()):
        seen_ids: set[str] = set()
        seen_calls: collections.Counter = collections.Counter()
        cur = None
        for x in ep["e"]["trajectory"]:
            role = x.get("role")
            if role == "user":
                seen_ids |= set(IDS.findall(str(x.get("content"))))
            elif role == "delegation_start":
                cur = {"worker": x.get("worker"), "n_tools": 0}
                seen_ids |= set(IDS.findall(x.get("instruction", "")))
            elif role == "tool":
                tools += 1
                obs = str(x.get("observation", ""))
                errors += obs.startswith("Error")
                key = (x.get("name"), json.dumps(x.get("kwargs"), sort_keys=True))
                seen_calls[key] += 1
                dups += seen_calls[key] > 1
                seen_ids |= set(IDS.findall(obs)) | set(IDS.findall(key[1]))
                if x.get("name") == "calculate":
                    calc += 1
                    calc_eps.append(task)
                if cur is not None:
                    cur["n_tools"] += 1
            elif role == "delegation_end" and cur is not None:
                rep = x.get("report") or ""
                n_del += 1
                zero_tool += cur["n_tools"] == 0
                is_blocked = "STATUS: BLOCKED" in rep
                blocked += is_blocked
                already += bool(ALREADY.search(rep))
                refusals += is_blocked and bool(POLICY_REFUSAL.search(rep))
                bad = sorted(set(IDS.findall(rep)) - seen_ids)
                if bad:
                    unsupported += 1
                    unsupported_cases.append({"task": task, "worker": cur["worker"],
                                              "n_tools": cur["n_tools"], "ids": bad})
                cur = None
    n = len(eps)
    return {"episodes": n, "delegations": n_del, "delegations_per_ep": n_del / n,
            "tool_calls_per_ep": tools / n, "tool_error_rate": errors / max(tools, 1),
            "duplicate_calls_per_ep": dups / n,
            "blocked": blocked, "blocked_rate": blocked / max(n_del, 1),
            "zero_tool": zero_tool, "zero_tool_rate": zero_tool / max(n_del, 1),
            "already": already, "already_rate": already / max(n_del, 1),
            "identity_refusals": refusals,
            "unsupported_id_reports": unsupported, "unsupported_cases": unsupported_cases,
            "calculate_calls": calc, "calculate_episodes": sorted(set(calc_eps))}


# --- svg -------------------------------------------------------------------

class Svg:
    def __init__(self, w: int, h: int, title: str, subtitle: str = ""):
        self.w, self.h = w, h
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                  f'viewBox="0 0 {w} {h}" font-family=\'{FONT}\'>',
                  f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>',
                  f'<text x="16" y="24" font-size="15" font-weight="600" '
                  f'fill="{INK}">{esc(title)}</text>']
        if subtitle:
            self.p.append(f'<text x="16" y="42" font-size="11.5" fill="{INK2}">'
                          f'{esc(subtitle)}</text>')

    def add(self, s: str) -> None:
        self.p.append(s)

    def text(self, x, y, s, size=11, fill=MUTED, anchor="start", weight="400"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke}" stroke-width="{width}"/>')

    def dot(self, x, y, c, filled=True, r=5, tip=""):
        fill = c if filled else SURFACE
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{c}" '
                 f'stroke-width="2"><title>{esc(tip)}</title></circle>')

    def bar(self, x, y, w, h, c, tip="", rx=3):
        if w <= 0 or h <= 0:
            return
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                 f'rx="{min(rx, w / 2, h / 2):.1f}" fill="{c}"><title>{esc(tip)}</title></rect>')

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.p + ["</svg>"]), encoding="utf-8")


def esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def tint(hex_colour: str, amount: float) -> str:
    """Mix a colour toward the surface; amount=1 gives the surface."""
    a = [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(SURFACE[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * amount):02x}" for x, y in zip(a, b))


def fig_success(runs, out: Path) -> None:
    keys = list(RUNS)
    s = Svg(760, 330, "Task success with 95% Wilson interval",
            "115 retail test tasks, 1 trial, qwen3.5-397b. Filled = Oct 25 post-fix; "
            "hollow = earlier runs (rescored).")
    L, R, T = 270, 700, 70
    x = lambda v: L + (v - 0.3) / 0.6 * (R - L)
    for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s.line(x(v), T - 8, x(v), T + 36 * len(keys) - 8)
        s.text(x(v), T + 36 * len(keys) + 6, f"{v:.1f}", anchor="middle")
    for i, k in enumerate(keys):
        y = T + 36 * i + 8
        rr = [runs[k][t]["r"] for t in range(N_TASKS)]
        p, (lo, hi) = statistics.fmean(rr), wilson(sum(rr), N_TASKS)
        c = colour(k)
        s.text(L - 14, y + 4, RUNS[k][1], size=11.5, fill=INK, anchor="end")
        s.line(x(lo), y, x(hi), y, stroke=c, width=2)
        s.dot(x(p), y, c, filled=not hollow(k), tip=f"{RUNS[k][1]}: {p:.3f} [{lo:.3f}, {hi:.3f}]")
        s.text(x(hi) + 8, y + 4, f"{p:.3f}" + (" (upper bound)" if k == "single_old" else ""),
               size=11, fill=INK2)
    s.text(L, T + 36 * len(keys) + 24, "success rate", fill=INK2)
    s.save(out)


def fig_paired(pairs: list[tuple[str, str, str, dict]], out: Path) -> None:
    s = Svg(760, 70 + 46 * len(pairs) + 44, "Paired disagreements (exact McNemar)",
            "Bars = tasks only one side solved. The last rows re-run the SAME arm: "
            "that is the noise floor.")
    mid, scale, T = 430, 7.0, 82
    for i, (a, b, label, st) in enumerate(pairs):
        y = T + 46 * i
        if label.startswith("retest") and (i == 0 or not pairs[i - 1][2].startswith("retest")):
            s.line(16, y - 18, 744, y - 18, stroke=AXIS)
        na, nb = len(st["a_only"]), len(st["b_only"])
        s.text(16, y + 4, label, size=11.5, fill=INK)
        s.bar(mid - na * scale, y - 8, na * scale - 1, 16, colour(a), tip=f"{a} only: {na}")
        s.bar(mid + 1, y - 8, nb * scale, 16, colour(b), tip=f"{b} only: {nb}")
        name_a, name_b = st.get("names", (a.replace("_old", " (old)"),
                                          b.replace("_old", " (old)")))
        s.text(mid - na * scale - 6, y + 4, f"{name_a} {na}", size=10.5, fill=INK2,
               anchor="end")
        s.text(mid + nb * scale + 6, y + 4, f"{nb} {name_b}", size=10.5, fill=INK2)
        ptxt = f"p = {st['p']:.3f}" if st["p"] >= 0.001 else "p < 0.001"
        s.text(744, y + 4, f"{ptxt}  ({na + nb}/{st['n']} disagree)", size=10.5,
               fill=INK if st["p"] < 0.05 else MUTED, anchor="end",
               weight="600" if st["p"] < 0.05 else "400")
    s.line(mid, T - 16, mid, T + 46 * len(pairs) - 22, stroke=AXIS)
    s.text(16, T + 46 * len(pairs) + 4, "* the Oct 19 single run predates the terminal-tool "
           "fix and cannot be rescored; its wins are partly inflated.", size=10.5)
    s.save(out)


def fig_escalation(runs, out: Path) -> None:
    keys = ["single", "homog", "ledger", "homog_old", "trans_old"]
    s = Svg(760, 300, "Escalations (transfer_to_human_agents) per run",
            "Dark = escalated and scored 0; light = escalated and scored 1 "
            "(gold also transfers, or the task needed no write).")
    L, T, scale = 270, 72, 13
    for i, k in enumerate(keys):
        y = T + 40 * i
        esc_t = [t for t in runs[k] if runs[k][t]["term"] == "terminal_tool"]
        ok = sum(runs[k][t]["r"] for t in esc_t)
        bad = len(esc_t) - ok
        c = colour(k)
        s.text(L - 14, y + 5, RUNS[k][1], size=11.5, fill=INK, anchor="end")
        s.bar(L, y - 9, bad * scale - 2, 18, c, tip=f"escalated, scored 0: {bad:.0f}")
        s.bar(L + bad * scale, y - 9, ok * scale, 18, tint(c, 0.6),
              tip=f"escalated, scored 1: {ok:.0f}")
        s.text(L + len(esc_t) * scale + 8, y + 5,
               f"{len(esc_t)} escalations: {bad:.0f} lost, {ok:.0f} scored", size=11, fill=INK2)
    s.save(out)


def fig_writes(runs, feat, out: Path) -> None:
    keys = ["single", "homog", "ledger"]
    buckets = [0, 1, 2, 3]
    counts = [sum(1 for t in feat if min(feat[t]["n_writes"], 3) == b) for b in buckets]
    s = Svg(760, 380, "Success by number of write actions in the gold solution",
            "Each line is one Oct 25 run. Bucket sizes under the axis. 3+ includes 4.")
    L, R, T, B = 80, 600, 64, 320
    x = lambda i: L + i / 3 * (R - L)
    y = lambda v: B - v * (B - T)
    for v in [0, 0.25, 0.5, 0.75, 1.0]:
        s.line(L, y(v), R, y(v))
        s.text(L - 10, y(v) + 4, f"{v:.2f}", anchor="end")
    for i, b in enumerate(buckets):
        s.text(x(i), B + 18, f"{b}{'+' if b == 3 else ''} writes", anchor="middle", fill=INK2)
        s.text(x(i), B + 32, f"n={counts[i]}", anchor="middle")
    ends: list[list] = []
    for k in keys:
        pts = []
        for i, b in enumerate(buckets):
            ts = [t for t in feat if min(feat[t]["n_writes"], 3) == b]
            pts.append((x(i), y(statistics.fmean(runs[k][t]["r"] for t in ts)),
                        statistics.fmean(runs[k][t]["r"] for t in ts)))
        c = colour(k)
        s.add(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)}" '
              f'fill="none" stroke="{c}" stroke-width="2"/>')
        for px_, py_, v in pts:
            s.dot(px_, py_, c, r=4.5, tip=f"{RUNS[k][1]}: {v:.2f}")
        ends.append([pts[-1][1], f"{RUNS[k][1]} {pts[-1][2]:.2f}"])
    ends.sort()
    for i in range(1, len(ends)):            # keep end labels >= 15px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for ly, label in ends:
        s.text(R + 12, ly + 4, label, size=11, fill=INK2)
    s.save(out)


def fig_heatmap(runs, order: list[int], out: Path) -> None:
    keys = ["single", "homog", "ledger", "homog_old", "trans_old"]
    cw, ch, L, T = 5.6, 20, 230, 64
    s = Svg(int(L + cw * N_TASKS + 30), T + ch * len(keys) + 70,
            "Per-task outcome across runs",
            "Columns = tasks sorted by how many of the 5 trusted runs solved them. "
            "Filled = solved; dot = escalated.")
    for i, k in enumerate(keys):
        y = T + ch * i
        s.text(L - 10, y + ch / 2 + 4, RUNS[k][1], size=11, fill=INK, anchor="end")
        c = colour(k)
        for j, t in enumerate(order):
            ep = runs[k][t]
            x = L + cw * j
            fill = c if ep["r"] == 1 else "#efeee9"
            s.add(f'<rect x="{x:.1f}" y="{y + 2:.1f}" width="{cw - 1:.1f}" height="{ch - 4}" '
                  f'rx="1" fill="{fill}"><title>task {t}: {RUNS[k][1]} '
                  f'reward={ep["r"]:.0f} ({ep["term"]})</title></rect>')
            if ep["term"] == "terminal_tool":
                s.add(f'<circle cx="{x + (cw - 1) / 2:.1f}" cy="{y + ch / 2:.1f}" r="1.6" '
                      f'fill="{INK}"/>')
    yb = T + ch * len(keys) + 16
    k_solved = [sum(runs[k][t]["r"] for k in keys) for t in order]
    for v in range(6):
        js = [j for j, n in enumerate(k_solved) if n == v]
        if js:
            x0, x1 = L + cw * js[0], L + cw * (js[-1] + 1) - 1
            s.line(x0, yb, x1, yb, stroke=AXIS, width=2)
            s.text((x0 + x1) / 2, yb + 15, f"{v}/5", anchor="middle", fill=INK2)
    s.text(L, yb + 34, "solved by k of 5 runs  (dot inside a cell = that episode escalated)",
           fill=MUTED)
    s.save(out)


def fig_cost(runs, out: Path) -> None:
    keys = ["single", "homog", "ledger"]
    s = Svg(760, 300, "Cost per episode (placeholder vLLM rates)",
            "Each dot is one episode; filled = solved, hollow = failed. "
            "Bar = mean. Right: cost per SOLVED task.")
    L, R, T = 190, 600, 74
    xmax = 0.05
    x = lambda v: L + v / xmax * (R - L)
    for v in [0, 0.01, 0.02, 0.03, 0.04, 0.05]:
        s.line(x(v), T - 14, x(v), T + 60 * len(keys) - 20)
        s.text(x(v), T + 60 * len(keys) - 4, f"${v:.2f}", anchor="middle")
    rng = random.Random(1)
    for i, k in enumerate(keys):
        y = T + 60 * i + 8
        c = colour(k)
        eps = runs[k]
        s.text(L - 14, y + 4, RUNS[k][1], size=11.5, fill=INK, anchor="end")
        for t, ep in eps.items():
            s.add(f'<circle cx="{x(ep["cost"]):.1f}" cy="{y + rng.uniform(-13, 13):.1f}" '
                  f'r="2.6" fill="{c if ep["r"] == 1 else SURFACE}" stroke="{c}" '
                  f'stroke-width="1.2" opacity="0.85"><title>task {t}: '
                  f'${ep["cost"]:.4f}, reward {ep["r"]:.0f}</title></circle>')
        m = statistics.fmean(e["cost"] for e in eps.values())
        s.line(x(m), y - 18, x(m), y + 18, stroke=INK, width=2)
        per_success = sum(e["cost"] for e in eps.values()) / sum(e["r"] for e in eps.values())
        s.text(R + 16, y - 2, f"mean ${m:.4f}", size=11, fill=INK2)
        s.text(R + 16, y + 13, f"${per_success:.4f} / solved", size=11, fill=INK, weight="600")
    s.save(out)


def fig_power(curve: list[tuple[float, float]], observed: dict[str, float], out: Path) -> None:
    s = Svg(760, 360, "What one 115-task trial can resolve",
            "Simulated power of exact McNemar (alpha 0.05) at the observed ~30% "
            "per-task discordance.")
    L, R, T, B = 80, 640, 60, 300
    x = lambda v: L + v / 0.25 * (R - L)
    y = lambda v: B - v * (B - T)
    for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        s.line(L, y(v), R, y(v))
        s.text(L - 10, y(v) + 4, f"{v:.1f}", anchor="end")
    for v in [0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        s.text(x(v), B + 18, f"{v:.2f}", anchor="middle")
    s.text((L + R) / 2, B + 38, "true difference in success rate", anchor="middle", fill=INK2)
    s.line(L, y(0.8), R, y(0.8), stroke=AXIS)
    s.text(R + 6, y(0.8) + 4, "80% power", fill=INK2)
    s.add(f'<polyline points="{" ".join(f"{x(d):.1f},{y(p):.1f}" for d, p in curve)}" '
          f'fill="none" stroke="{ARM_COLOUR["single"]}" stroke-width="2"/>')
    for d, p in curve:
        s.dot(x(d), y(p), ARM_COLOUR["single"], r=3.5, tip=f"diff {d:.2f}: power {p:.2f}")
    for j, (label, d) in enumerate(observed.items()):
        s.line(x(d), T, x(d), B, stroke=INK2)
        s.text(x(d) + 4, T + 12 + 14 * j, f"{label} = {d:.3f}", size=10.5, fill=INK2)
    s.save(out)


def fig_behaviour(beh: dict[str, dict], out: Path) -> None:
    metrics = [("blocked_rate", "worker reports BLOCKED"),
               ("zero_tool_rate", "delegations with zero tool calls"),
               ("already_rate", "reports citing 'already retrieved/called'")]
    keys = list(TRAJECTORIES)
    pw = 236
    s = Svg(16 + pw * 3 + 10, 290, "Worker behaviour by trajectory set",
            "Share of delegations. Only the ledger's 17 episodes ever claim work is "
            "'already' done (3/101 vs 0/1,716).")
    for m, (key, label) in enumerate(metrics):
        x0 = 16 + pw * m
        vmax = max(0.15, max(beh[k][key] for k in keys) * 1.2)
        s.text(x0, 70, label, size=11.5, fill=INK, weight="600")
        for i, k in enumerate(keys):
            y = 92 + 42 * i
            v = beh[k][key]
            c = colour(k.replace("_new", "").replace("_pre", ""))
            s.text(x0, y, TRAJ_LABEL[k], size=10.5, fill=INK2)
            s.bar(x0, y + 6, max(v / vmax * (pw - 70), 1.5), 12, c, tip=f"{k}: {v:.1%}")
            s.text(x0 + max(v / vmax * (pw - 70), 1.5) + 6, y + 16, f"{v:.1%}", size=10.5,
                   fill=INK2)
    s.save(out)


# --- main ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("notes/figures/2026-10-25"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs, summaries = load_runs()
    feat = task_features()
    stats: dict = {"runs": {}, "paired": {}, "subgroups": {}, "escalation": {}}

    # 1 headline
    for k in RUNS:
        rr = [runs[k][t]["r"] for t in range(N_TASKS)]
        costs = [runs[k][t]["cost"] for t in range(N_TASKS)]
        lo, hi = wilson(sum(rr), N_TASKS)
        sm = summaries.get(k, {})
        stats["runs"][k] = {
            "label": RUNS[k][1], "success": statistics.fmean(rr), "ci": [lo, hi],
            "solved": int(sum(rr)), "mean_cost": statistics.fmean(costs),
            "median_cost": statistics.median(costs),
            "cost_per_success": sum(costs) / max(sum(rr), 1),
            "mean_cost_solved": statistics.fmean(c for c, r in zip(costs, rr) if r == 1),
            "mean_cost_failed": statistics.fmean(c for c, r in zip(costs, rr) if r == 0),
            **{f: sm[f] for f in ("mean_llm_calls", "mean_wall_time_s", "mean_delegations",
                                  "mean_prompt_tokens", "mean_completion_tokens",
                                  "failed_gate", "terminated_by", "run_id") if f in sm}}

    # 2 paired
    pair_list = [("single", "homog", "single vs homog"),
                 ("single", "ledger", "single vs ledger"),
                 ("homog", "ledger", "homog vs ledger"),
                 ("homog_old", "homog", "retest: homog Oct18 vs Oct25"),
                 ("single_old", "single", "retest: single Oct19 vs Oct25*"),
                 ("homog_old", "trans_old", "homog vs trans_reads (Oct)")]
    drawn = []
    for a, b, label in pair_list:
        st = paired(runs[a], runs[b])
        stats["paired"][f"{a}|{b}"] = st
        drawn.append((a, b, label, st))
    ledger_pre = load_jsonl(LOGS / TRAJECTORIES["ledger_pre"])
    st = paired(ledger_pre, runs["ledger"])
    stats["paired"]["ledger_pre|ledger"] = st
    drawn_order = [drawn[i] for i in (0, 1, 2, 5)] + [drawn[3], drawn[4],
                   ("ledger", "ledger", "retest: ledger Oct24 vs Oct25 (17)",
                    {**st, "names": ("Oct 24", "Oct 25")})]

    # 3 escalation
    esc = {k: {t for t in runs[k] if runs[k][t]["term"] == "terminal_tool"} for k in TRUSTED}
    for k in TRUSTED:
        e = esc[k]
        stats["escalation"][k] = {
            "n": len(e), "scored": int(sum(runs[k][t]["r"] for t in e)),
            "tasks": sorted(e),
            "success_excluding_escalations": statistics.fmean(
                runs[k][t]["r"] for t in range(N_TASKS) if t not in e)}
    L, H, S = runs["ledger"], runs["homog"], runs["single"]
    lost = [t for t in esc["ledger"] if L[t]["r"] == 0]
    stats["escalation"]["ledger_only"] = sorted(esc["ledger"] - esc["homog"] - esc["single"])
    stats["escalation"]["ledger_lost_but_other_new_arm_solved"] = sorted(
        t for t in lost if H[t]["r"] == 1 or S[t]["r"] == 1)
    stats["escalation"]["ledger_counterfactual_homog"] = statistics.fmean(
        H[t]["r"] if t in lost else L[t]["r"] for t in range(N_TASKS))
    hw = stats["paired"]["homog|ledger"]["a_only"]
    sw = stats["paired"]["single|ledger"]["a_only"]
    stats["escalation"]["share_of_ledger_losses_that_escalated"] = {
        "vs_homog": [sum(t in esc["ledger"] for t in hw), len(hw)],
        "vs_single": [sum(t in esc["ledger"] for t in sw), len(sw)]}
    stats["escalation"]["gold_transfer_tasks"] = [t for t in feat if feat[t]["gold_transfer"]]

    # 4 subgroups
    for k in RUNS:
        g = {}
        for name, pred in [("outputs", lambda f: f["outputs"]),
                           ("action_only", lambda f: not f["outputs"])] + \
                          [(f"writes_{b}", (lambda b: lambda f: min(f["n_writes"], 3) == b)(b))
                           for b in range(4)]:
            ts = [t for t in feat if pred(feat[t])]
            g[name] = {"n": len(ts), "success": statistics.fmean(runs[k][t]["r"] for t in ts)}
        stats["subgroups"][k] = g

    # 5 difficulty / unforced errors
    solved_by = {t: int(sum(runs[k][t]["r"] for k in TRUSTED)) for t in range(N_TASKS)}
    stats["difficulty_histogram"] = dict(sorted(collections.Counter(solved_by.values()).items()))
    stats["never_solved"] = [t for t, n in solved_by.items() if n == 0]
    stats["unforced"] = {}
    for k in TRUSTED:
        others = [o for o in TRUSTED if o != k]
        easy = [t for t in range(N_TASKS) if all(runs[o][t]["r"] == 1 for o in others)]
        hard = [t for t in range(N_TASKS) if all(runs[o][t]["r"] == 0 for o in others)]
        stats["unforced"][k] = {"easy": len(easy),
                                "failed": [t for t in easy if runs[k][t]["r"] == 0],
                                "hard": len(hard),
                                "hard_solved": [t for t in hard if runs[k][t]["r"] == 1]}
    # success by consensus difficulty of the OTHER new arms + old arms
    stats["by_difficulty"] = {}
    for k in NEW:
        others = [o for o in TRUSTED if o != k]
        row = {}
        for v in range(5):
            ts = [t for t in range(N_TASKS) if sum(runs[o][t]["r"] for o in others) == v]
            if ts:
                row[v] = {"n": len(ts), "success": statistics.fmean(runs[k][t]["r"] for t in ts)}
        stats["by_difficulty"][k] = row

    # 6 power
    disc = statistics.fmean(len(stats["paired"][p]["a_only"]) + len(stats["paired"][p]["b_only"])
                            for p in ("single|homog", "single|ledger", "homog|ledger",
                                      "homog_old|homog")) / N_TASKS
    curve = [(d, mcnemar_power(d, disc)) for d in
             [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25]]
    stats["power"] = {"discordance": disc, "curve": curve}

    # 7 behaviour
    beh = {k: behaviour(load_jsonl(LOGS / f)) for k, f in TRAJECTORIES.items()}
    stats["behaviour"] = beh
    others = [k for k in beh if k != "ledger_pre"]
    a_l, n_l = beh["ledger_pre"]["already"], beh["ledger_pre"]["delegations"]
    a_o = sum(beh[k]["already"] for k in others)
    n_o = sum(beh[k]["delegations"] for k in others)
    stats["behaviour_tests"] = {
        "already_fisher_p": fisher_two_sided(a_l, n_l - a_l, a_o, n_o - a_o),
        "unsupported_fisher_p": fisher_two_sided(
            beh["ledger_pre"]["unsupported_id_reports"],
            n_l - beh["ledger_pre"]["unsupported_id_reports"],
            sum(beh[k]["unsupported_id_reports"] for k in others),
            n_o - sum(beh[k]["unsupported_id_reports"] for k in others)),
        "other_delegations": n_o}

    # figures
    order = sorted(range(N_TASKS), key=lambda t: (-solved_by[t], t))
    fig_success(runs, args.out / "fig1_success.svg")
    fig_paired(drawn_order, args.out / "fig2_paired.svg")
    fig_escalation(runs, args.out / "fig3_escalation.svg")
    fig_writes(runs, feat, args.out / "fig4_writes.svg")
    fig_heatmap(runs, order, args.out / "fig5_task_grid.svg")
    fig_cost(runs, args.out / "fig6_cost.svg")
    obs = {"single - homog": stats["runs"]["single"]["success"] - stats["runs"]["homog"]["success"],
           "homog - ledger": stats["runs"]["homog"]["success"] - stats["runs"]["ledger"]["success"],
           "single - ledger": stats["runs"]["single"]["success"] - stats["runs"]["ledger"]["success"]}
    fig_power(curve, obs, args.out / "fig7_power.svg")
    fig_behaviour(beh, args.out / "fig8_behaviour.svg")

    (args.out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))

    for k, r in stats["runs"].items():
        print(f"{r['label']:36} {r['success']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] "
              f"${r['mean_cost']:.4f}/ep ${r['cost_per_success']:.4f}/solved")
    for p, st in stats["paired"].items():
        print(f"{p:22} a_only {len(st['a_only']):2} b_only {len(st['b_only']):2} p={st['p']:.4f}")
    print(f"discordance {disc:.3f}")
    print(f"wrote figures and stats.json to {args.out}")


if __name__ == "__main__":
    main()
