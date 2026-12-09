#!/usr/bin/env python3
"""pgfplots figures and numbers for the reasoning ablation.

    python scripts/tools/reasoning_figures.py          # -> report/figures/reasoning

Reads the reason_* runs (shell_scripts/plans/reasoning.txt) and the thesis cells
they are compared with; a cell is used once all three trials have every task.
Statistics as in thesis_figures.py, whose helpers it imports. Writes one
tikzpicture per figure, catalogue.tex and stats.txt; --png DIR also renders each
figure to a PNG.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_figures as tf  # noqa: E402
from thesis_figures import ARMS, STYLE, col, coords, rect, tl  # noqa: E402

RESULTS = Path("results")
RUN_RE = re.compile(r"(thesis|reason)_t(\d)_test_(langgraph|openai_sdk)_(.+?)"
                    r"(?:_pad(\d+))?(?:_r(keep|drop))?(_nudge)?$")
DEFAULT_REASONING = {"langgraph": "drop", "openai_sdk": "keep"}
N_TASKS = 115
MAX_OUT = tf.MAX_OUT
FW = {"langgraph": "LangGraph", "openai_sdk": "SDK"}

Cell = dict[int, tuple[dict, ...]]          # trial -> episodes, as thesis_figures.runs
CELLS: dict[tuple, Cell] = {}               # (framework, arch, pad, mode, nudge) -> cell
FIGS: list[tuple[str, str]] = []            # name, draft caption
STATS: list[str] = []


# --- loading -------------------------------------------------------------------

def derive(e: dict) -> dict:
    """thesis_figures.derive plus what the ablation looks at: closing messages
    with no text, nudges, escalations, and calls that ran to the output cap."""
    d = tf.derive(e)
    c = collections.Counter()
    for s in e.get("trajectory") or []:
        role = s.get("role")
        if role == "delegation_end":
            c["reports"] += 1
            c["empty_reports"] += not s["report"].strip()
        elif role == "assistant":
            c["replies"] += 1
            c["empty_replies"] += not str(s.get("content", "")).strip()
        elif role == "empty_nudge":
            c["nudges"] += 1
        elif role == "tool" and s.get("name") == "transfer_to_human_agents":
            c["escalated"] = 1
    for k in ("reports", "empty_reports", "replies", "empty_replies", "nudges", "escalated"):
        d[k] = c[k]
    d["runaway"] = sum(1 for x in e.get("calls") or []
                       if (x.get("completion_tokens") or 0) >= MAX_OUT - 1)
    d["error"] = e["terminated_by"] == "agent_error"
    return d


def load(cache: Path | None) -> None:
    if cache and cache.is_file():
        CELLS.update(pickle.loads(cache.read_bytes()))
        return
    for d in sorted(RESULTS.glob("*_t[0-9]_test_*")):
        m = RUN_RE.fullmatch(d.name)
        if not m or not (d / "episodes.jsonl").is_file():
            continue
        _, trial, fw, arch, pad, mode, nudge = m.groups()
        eps = {}
        for line in (d / "episodes.jsonl").open():
            if line.strip():
                e = json.loads(line)
                eps[e["task_index"]] = e    # a resumed run: the latest per task
        if len(eps) < N_TASKS:
            print(f"left out, {len(eps)} of {N_TASKS} tasks: {d.name}", file=sys.stderr)
            continue
        key = (fw, arch, int(pad or 0), mode or DEFAULT_REASONING[fw], bool(nudge))
        CELLS.setdefault(key, {})[int(trial)] = tuple(derive(eps[t]) for t in sorted(eps))
    for key in [k for k, v in CELLS.items() if len(v) < 3]:
        print(f"left out, {len(CELLS[key])} of 3 trials: {key}", file=sys.stderr)
        del CELLS[key]
    if cache:
        cache.write_bytes(pickle.dumps(CELLS))


def cell(arch: str, pad: int = 0, mode: str = "drop", fw: str = "langgraph",
         nudge: bool = False) -> Cell:
    return CELLS[(fw, arch, pad, mode, nudge)]


def eps_of(c: Cell) -> list[dict]:
    return tf.pooled(c)


# --- statistics -----------------------------------------------------------------

def rate(c: Cell) -> tuple[float, float, float]:
    m = list(tf.task_means(c).values())
    lo, hi = tf.boot_ci(m)
    return 100 * statistics.fmean(m), 100 * lo, 100 * hi


def diff(a: Cell, b: Cell) -> tuple[float, float, float, float]:
    """a minus b in points over the tasks, interval and Wilcoxon p."""
    ma, mb = tf.task_means(a), tf.task_means(b)
    d = [ma[t] - mb[t] for t in sorted(ma)]
    lo, hi = tf.boot_ci(d)
    return 100 * statistics.fmean(d), 100 * lo, 100 * hi, tf.wilcoxon(d)


def contrast(plus: list[Cell], minus: list[Cell], scale: float = 1.0):
    d, lo, hi = tf.interaction(plus, minus)
    return scale * d, scale * lo, scale * hi


def fmt_diff(d, lo, hi, p=None) -> str:
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (f", p={p:.3g}" if p is not None else "")


def share(c: Cell, num: str, den: str) -> tuple[int, int]:
    e = eps_of(c)
    return sum(x[num] for x in e), sum(x[den] for x in e)


def mean(c: Cell, fn) -> float:
    return statistics.fmean(fn(e) for e in eps_of(c))


# --- tex -----------------------------------------------------------------------

def save(out: Path, name: str, caption: str, tex: str) -> None:
    (out / f"{name}.tex").write_text(
        f"% {name}: generated by scripts/tools/reasoning_figures.py from results/reason_*\n"
        f"% and results/thesis_*; rerun the script rather than editing this file.\n"
        f"{tf.COLOURS}\n{tex}")
    FIGS.append((name, caption))


# a row of a horizontal dot plot: label, arm (colour), value, low, high, filled,
# trial values; None leaves a gap between groups
Row = tuple[str, str, float, float, float, bool, list[float]] | None

KEPT_LEGEND = ("\\addlegendimage{only marks, mark=*, mark size=2.3pt, black!70}"
               "\\addlegendentry{thinking kept}\n"
               "\\addlegendimage{only marks, mark=*, mark size=2.3pt, black!70, "
               "mark options={fill=white}}\\addlegendentry{thinking dropped}")
# one legend over two HALF panels that carry titles
TOP_LEGEND = "legend style={at={(1.19,1.2)}, anchor=south}"


def hdots(rows: list[Row], xlabel: str, xmin: float, xmax: float, zero: bool = False,
          legend: str = "", width: float = 7.0, extra: str = "") -> str:
    rows = list(reversed(rows))                 # pgfplots puts the first y at the bottom
    plots, ticks, labels = [], [], []
    for y, r in enumerate(rows):
        if r is None:
            continue
        label, arm, v, lo, hi, filled, trials = r
        ticks.append(str(y))
        labels.append(label)
        fill = "" if filled else ", mark options={fill=white}"
        if trials:
            plots.append(f"\\addplot[only marks, mark=o, mark size=1.1pt, color={col(arm)}!70, "
                         f"forget plot] coordinates {{{coords((t, y - 0.28) for t in trials)}}};")
        plots.append(f"\\addplot[only marks, mark=*, mark size=2.3pt, color={col(arm)}{fill}, "
                     f"forget plot, error bars/.cd, x dir=both, x explicit, error bar style="
                     f"{{line width=0.7pt}}] coordinates {{({v:.2f},{y}) += ({hi - v:.2f},0) "
                     f"-= ({v - lo:.2f},0)}};")
    line = (f"\\draw[black!55] (axis cs:0,-0.7) -- (axis cs:0,{len(rows) - 0.3});\n"
            if zero else "")
    return f"""\\begin{{axis}}[width={width}cm, height={0.44 * len(rows) + 0.3:.2f}cm, scale only axis,
  xmin={xmin}, xmax={xmax}, ymin=-0.7, ymax={len(rows) - 0.3}, ytick={{{','.join(ticks)}}},
  yticklabels={{{tl(labels)}}}, xlabel={{{xlabel}}},
  {STYLE.replace('ymajorgrids', 'xmajorgrids')}, y tick label style={{font=\\scriptsize}},
  ytick style={{draw=none}}{', ' + extra if extra else ''}]
{line}{chr(10).join(plots)}
{legend}
\\end{{axis}}"""


def rate_row(label: str, arm: str, c: Cell, filled: bool) -> Row:
    return (label, arm, *rate(c), filled, [tf.trial_rate(e) for e in c.values()])


def diff_row(label: str, arm: str, d: tuple) -> Row:
    return (label, arm, d[0], d[1], d[2], True, [])


def hbar_panels(labels: list[str], arms: list[str], panels: list[tuple[str, list[float], str]],
                width: float = 2.9) -> str:
    """Side-by-side horizontal bar panels over the same rows; each panel is
    (x label, values, number format)."""
    n = len(labels)
    axes = []
    for i, (xlabel, vals, fmt) in enumerate(panels):
        place = ("name=b0" if i == 0 else
                 f"name=b{i}, at={{(b{i - 1}.south east)}}, anchor=south west, xshift=0.8cm")
        body = []
        for j, (v, a) in enumerate(zip(vals, arms)):
            y = n - 1 - j
            if v is None:
                continue
            body.append(rect(0, v, y - 0.3, y + 0.3, f"fill={col(a)}, draw=none")
                        + f"\n\\node[font=\\scriptsize, anchor=west] at (axis cs:{v:.4g},{y}) "
                          f"{{{format(v, fmt)}}};")
        top = max(v for v in vals if v is not None) * 1.32
        yt = (f"yticklabels={{{tl(reversed(labels))}}}" if i == 0 else "yticklabels={}")
        axes.append(f"""\\begin{{axis}}[{place}, width={width}cm, height={0.44 * n + 0.2:.2f}cm,
  scale only axis, xmin=0, xmax={top:.4g}, ymin=-0.6, ymax={n - 0.4},
  ytick={{0,...,{n - 1}}}, {yt}, xlabel={{{xlabel}}}, max space between ticks=30,
  {STYLE.replace('ymajorgrids', 'xmajorgrids')}, y tick label style={{font=\\scriptsize}},
  ytick style={{draw=none}}, scaled x ticks=false]
{chr(10).join(body)}
\\end{{axis}}""")
    return tf.picture(axes)


# --- figures -------------------------------------------------------------------

BLOCK1 = [("LangGraph, dropped", "langgraph", "drop", False),
          ("LangGraph, dropped, nudge", "langgraph", "drop", True),
          ("LangGraph, kept", "langgraph", "keep", False),
          ("SDK, dropped", "openai_sdk", "drop", False),
          ("SDK, kept", "openai_sdk", "keep", False)]


def fig_cells(out: Path) -> None:
    rows: list[Row] = []
    for arch in ("single", "multi_homogeneous"):
        if rows:
            rows.append(None)
        for label, fw, mode, nudge in BLOCK1:
            c = cell(arch, 0, mode, fw, nudge)
            r = rate_row(f"{ARMS[arch][0]}: {label}", arch, c, mode == "keep")
            rows.append(r)
            STATS.append(f"cell {arch} {fw} pad0 {mode}{' nudge' if nudge else ''}: "
                         f"{r[2]:.1f} [{r[3]:.1f}, {r[4]:.1f}] trials "
                         + "/".join(f"{t:.1f}" for t in r[6]) + "; pass^1..3 "
                         + "/".join(f"{tf.pass_k(c, k):.1f}" for k in (1, 2, 3)))
    tex = tf.picture([hdots(rows, "tasks solved (\\%)", 40, 80, legend=KEPT_LEGEND)])
    save(out, "reasoning_cells",
         "Task success in the framework $\\times$ thinking cells, retail, no padding. "
         "Filled points keep the model's thinking in the history, hollow points drop it; "
         "bars are 95\\% task-bootstrap intervals, small circles the three trials. "
         "LangGraph dropped and SDK kept are the thesis-plan cells.", tex)


def fig_effect(out: Path) -> None:
    lg_s, sdk_s = (diff(cell("single", 0, "keep", fw), cell("single", 0, "drop", fw))
                   for fw in FW)
    lg_m, sdk_m = (diff(cell("multi_homogeneous", 0, "keep", fw),
                        cell("multi_homogeneous", 0, "drop", fw)) for fw in FW)
    both = contrast([cell("multi_homogeneous", 0, "keep", fw) for fw in FW],
                    [cell("multi_homogeneous", 0, "drop", fw) for fw in FW], 0.5)
    between = contrast(
        [cell("multi_homogeneous", 0, "keep", "openai_sdk"), cell("multi_homogeneous")],
        [cell("multi_homogeneous", 0, "drop", "openai_sdk"),
         cell("multi_homogeneous", 0, "keep")])
    load = {(a, p): diff(cell(a, p, "keep"), cell(a, p)) for a, p in
            [("multi_fanout", 0), ("multi_fanout", 16000), ("single_compact", 16000),
             ("single", 16000)]}
    nudge = {a: diff(cell(a, nudge=True), cell(a)) for a in ("single", "multi_homogeneous")}
    for name, d in [("single langgraph", lg_s), ("single sdk", sdk_s),
                    ("multi_homogeneous langgraph", lg_m), ("multi_homogeneous sdk", sdk_m)]:
        STATS.append(f"kept - dropped, {name} pad0: {fmt_diff(*d)}")
    STATS.append(f"kept - dropped, multi_homogeneous, mean of the frameworks: {fmt_diff(*both)}")
    STATS.append(f"kept - dropped, multi_homogeneous, sdk minus langgraph: {fmt_diff(*between)}")
    for (a, p), d in load.items():
        STATS.append(f"kept - dropped, {a} langgraph pad{p}: {fmt_diff(*d)}")
    for a, d in nudge.items():
        STATS.append(f"nudge - no nudge, {a} langgraph pad0 dropped: {fmt_diff(*d)}")
    rows: list[Row] = [
        diff_row("Single, LangGraph", "single", lg_s),
        diff_row("Single, SDK", "single", sdk_s),
        diff_row("Supervisor, LangGraph", "multi_homogeneous", lg_m),
        diff_row("Supervisor, SDK", "multi_homogeneous", sdk_m),
        diff_row("Supervisor, both frameworks", "multi_homogeneous", both),
        None,
        diff_row("Fan-out, no padding", "multi_fanout", load[("multi_fanout", 0)]),
        diff_row("Fan-out, 16k", "multi_fanout", load[("multi_fanout", 16000)]),
        diff_row("Trimming, 16k", "single_compact", load[("single_compact", 16000)]),
        diff_row("Single, 16k", "single", load[("single", 16000)]),
        None,
        diff_row("Nudge: single", "single", nudge["single"]),
        diff_row("Nudge: supervisor", "multi_homogeneous", nudge["multi_homogeneous"]),
    ]
    tex = tf.picture([hdots(rows, "difference in tasks solved (points)", -22, 22, zero=True)])
    save(out, "reasoning_effect",
         "What keeping the thinking changes: thinking kept minus thinking dropped, in "
         "percentage points, paired by task, with 95\\% task-bootstrap intervals. Top: "
         "no padding, both frameworks. Middle: LangGraph under load. Bottom: the nudge "
         "(an empty closing message is asked for again) minus no nudge, LangGraph with "
         "thinking dropped.", tex)


def fig_gap(out: Path) -> None:
    rows: list[Row] = []
    for label, fw, mode, nudge in BLOCK1:
        d = diff(cell("multi_homogeneous", 0, mode, fw, nudge), cell("single", 0, mode, fw, nudge))
        STATS.append(f"supervisor - single, {fw} {mode}{' nudge' if nudge else ''}: {fmt_diff(*d)}")
        rows.append((label, "multi_homogeneous", d[0], d[1], d[2], mode == "keep", []))
    d = diff(cell("multi_fanout", 0, "keep"), cell("single", 0, "keep"))
    d0 = diff(cell("multi_fanout"), cell("single"))
    STATS.append(f"fan-out - single, langgraph drop: {fmt_diff(*d0)}")
    STATS.append(f"fan-out - single, langgraph keep: {fmt_diff(*d)}")
    rows += [None, ("Fan-out: LangGraph, dropped", "multi_fanout", d0[0], d0[1], d0[2], False, []),
             ("Fan-out: LangGraph, kept", "multi_fanout", d[0], d[1], d[2], True, [])]
    tex = tf.picture([hdots(rows, "multi-agent minus single agent (points)", -24, 6,
                            zero=True, legend=KEPT_LEGEND)])
    save(out, "reasoning_gap",
         "The supervisor arm minus the single agent of the same framework and thinking "
         "treatment, no padding, paired by task (95\\% task-bootstrap intervals), and the "
         "same for the fan-out arm under LangGraph.", tex)


def fig_empty(out: Path) -> None:
    cells_ = [(f"Supervisor: {label}", "multi_homogeneous",
               cell("multi_homogeneous", 0, mode, fw, nudge)) for label, fw, mode, nudge in BLOCK1]
    cells_ += [(f"Fan-out: {'16k' if p else 'no padding'}, {m}", "multi_fanout",
                cell("multi_fanout", p, mode))
               for p in (0, 16000) for m, mode in (("dropped", "drop"), ("kept", "keep"))]
    rep, per_ep = [], []
    for label, _, c in cells_:
        k, n = share(c, "empty_reports", "reports")
        rep.append(100 * k / n)
        per_ep.append(n / len(eps_of(c)))
        STATS.append(f"empty reports, {label}: {k}/{n} ({100 * k / n:.1f}%), "
                     f"{n / len(eps_of(c)):.1f} delegations per episode")
    for arch in ("single", "multi_homogeneous"):
        for label, fw, mode, nudge in BLOCK1:
            k, n = share(cell(arch, 0, mode, fw, nudge), "empty_replies", "replies")
            STATS.append(f"empty customer replies, {arch} {label}: {k}/{n} ({100 * k / n:.1f}%)")
    tex = hbar_panels([c[0] for c in cells_], [c[1] for c in cells_],
                      [("worker reports with no text (\\%)", rep, ".0f"),
                       ("delegations per episode", per_ep, ".1f")], width=3.4)
    save(out, "reasoning_empty",
         "Left: the share of worker reports that came back with no text. Right: "
         "delegations per episode. LangGraph cells unless named; ``dropped'' and "
         "``kept'' refer to the model's thinking in the history.", tex)


def fig_behaviour(out: Path) -> None:
    labels = [label for label, *_ in BLOCK1]
    cs = [cell("multi_homogeneous", 0, mode, fw, nudge) for _, fw, mode, nudge in BLOCK1]
    panels = [
        ("model calls per episode", [mean(c, lambda e: e["calls"]) for c in cs], ".1f"),
        ("tokens per episode (k)",
         [mean(c, lambda e: (e["prompt"] + e["completion"]) / 1000) for c in cs], ".0f"),
        ("failed escalations (\\%)",
         [100 * mean(c, lambda e: e["escalated"] and not e["solved"]) for c in cs], ".1f"),
    ]
    for lab, c in zip(labels, cs):
        STATS.append(
            f"supervisor behaviour, {lab}: calls/ep {mean(c, lambda e: e['calls']):.1f}; "
            f"delegations/ep {mean(c, lambda e: e['delegations']):.1f}; "
            f"prompt tokens/ep {mean(c, lambda e: e['prompt']):.0f}; "
            f"completion tokens/ep {mean(c, lambda e: e['completion']):.0f}; "
            f"$/ep {mean(c, lambda e: e['cost']):.4f}; wall/ep {mean(c, lambda e: e['wall']):.0f}s; "
            f"failed escalations {100 * mean(c, lambda e: e['escalated'] and not e['solved']):.1f}%; "
            f"episodes with a call at the output cap {sum(1 for e in eps_of(c) if e['runaway'])}; "
            f"agent_error {sum(e['error'] for e in eps_of(c))}")
    save(out, "reasoning_behaviour",
         "The supervisor arm without padding in the five cells: model calls and tokens "
         "per episode, and the share of episodes that were handed to a human and "
         "failed.", hbar_panels(labels, ["multi_homogeneous"] * len(cs), panels))


def fig_load(out: Path) -> None:
    rows: list[Row] = []
    for arch, pad in [("single", 0), ("multi_fanout", 0), ("single", 16000),
                      ("single_compact", 16000), ("multi_fanout", 16000)]:
        for mode, word in (("drop", "dropped"), ("keep", "kept")):
            c = cell(arch, pad, mode)
            r = rate_row(f"{ARMS[arch][0]}, {'16k' if pad else 'no padding'}: {word}",
                         arch, c, mode == "keep")
            rows.append(r)
            e = eps_of(c)
            fit = [x for x in e if not x["overflow"]]
            STATS.append(
                f"cell {arch} langgraph pad{pad} {mode}: {r[2]:.1f} [{r[3]:.1f}, {r[4]:.1f}] "
                f"trials {'/'.join(f'{t:.1f}' for t in r[6])}; overflow "
                f"{100 * tf.pct(e, lambda x: x['overflow']) / 100:.1f}%; success if fit "
                f"{tf.pct(fit, lambda x: x['solved']):.1f}% (n={len(fit)}); tokens/ep "
                f"{mean(c, lambda x: x['prompt'] + x['completion']):.0f}; $/ep "
                f"{mean(c, lambda x: x['cost']):.4f}; wall/ep {mean(c, lambda x: x['wall']):.0f}s; "
                f"pass^1..3 {'/'.join(f'{tf.pass_k(c, k):.1f}' for k in (1, 2, 3))}")
        if (arch, pad) == ("multi_fanout", 0):
            rows.append(None)
    k16 = {a: cell(a, 16000, "keep") for a in ("single", "single_compact", "multi_fanout")}
    for name, d in [
            ("trimming@16k - single@0, kept", diff(k16["single_compact"], cell("single", 0, "keep"))),
            ("trimming@16k - single@0, dropped", diff(cell("single_compact", 16000), cell("single"))),
            ("fan-out@16k - trimming@16k, kept", diff(k16["multi_fanout"], k16["single_compact"])),
            ("fan-out@16k - trimming@16k, dropped",
             diff(cell("multi_fanout", 16000), cell("single_compact", 16000))),
            ("fan-out@16k - single@16k, kept", diff(k16["multi_fanout"], k16["single"])),
            ("trimming@16k - single@16k, kept", diff(k16["single_compact"], k16["single"])),
            ("fan-out@16k - fan-out@0, kept", diff(k16["multi_fanout"], cell("multi_fanout", 0, "keep"))),
            ("single@16k - single@0, kept", diff(k16["single"], cell("single", 0, "keep")))]:
        STATS.append(f"{name}: {fmt_diff(*d)}")
    tex = tf.picture([hdots(rows, "tasks solved (\\%)", 10, 80, legend=KEPT_LEGEND)])
    save(out, "reasoning_load",
         "Thinking kept against thinking dropped under LangGraph, without padding and "
         "with 16\\,000 nominal tokens added to every read. Bars are 95\\% task-bootstrap "
         "intervals, small circles the three trials. An episode that overflowed the "
         "window counts as a failure.", tex)


def read_counts(c: Cell) -> collections.Counter:
    return collections.Counter(min(len(e["padded"]), 5) for e in eps_of(c))


def fig_overflow(out: Path) -> None:
    drop, keep = cell("single", 16000), cell("single", 16000, "keep")
    axes = []
    for i, (title, c) in enumerate((("thinking dropped", drop), ("thinking kept", keep))):
        e = eps_of(c)
        n = len(e)
        body = []
        for r in range(6):
            sub = [x for x in e if min(len(x["padded"]), 5) == r]
            ok = 100 * sum(x["solved"] for x in sub) / n
            over = 100 * sum(x["overflow"] for x in sub) / n
            fail = 100 * len(sub) / n - ok - over
            y = 0.0
            for h, style in ((ok, f"fill={col('single')}"), (fail, "fill=black!25"),
                             (over, "fill=lost")):
                if h > 0:
                    body.append(rect(r - 0.34, r + 0.34, y, y + h, f"{style}, draw=white, "
                                                                   "line width=0.4pt"))
                y += h
            STATS.append(f"single pad16000 {title}, {r}{'+' if r == 5 else ''} padded reads: "
                         f"{len(sub)} episodes ({100 * len(sub) / n:.1f}%), solved "
                         f"{sum(x['solved'] for x in sub)}, overflow {sum(x['overflow'] for x in sub)}")
        legend = ("\\addlegendimage{area legend, fill=armsingle}\\addlegendentry{solved}\n"
                  "\\addlegendimage{area legend, fill=black!25}\\addlegendentry{failed}\n"
                  "\\addlegendimage{area legend, fill=lost}\\addlegendentry{overflowed}"
                  if i == 0 else "")
        axes.append(f"""\\begin{{axis}}[{tf.panel(i)}, {tf.HALF}, xmin=-0.6, xmax=5.6, ymin=0, ymax=70,
  xtick={{0,...,5}}, xticklabels={{0,1,2,3,4,5+}}, title={{{title}}},
  xlabel={{padded reads in the episode}}, {'ylabel={episodes (\\%)}' if i == 0 else ''},
  {STYLE}, {TOP_LEGEND if i == 0 else ''}, title style={{yshift=-1ex}}]
{chr(10).join(body)}
{legend}
\\end{{axis}}""")
    save(out, "reasoning_overflow",
         "The single agent at 16\\,000 padding, by how many padded reads the episode made "
         "and how it ended, with thinking dropped (left) and kept (right). Four padded "
         "reads do not fit the window in either case.", tf.picture(axes))


def fig_frontier(out: Path) -> None:
    axes = []
    for i, pad in enumerate((0, 16000)):
        pairs = [(a, cell(a, pad), CELLS.get(("langgraph", a, pad, "keep", False)))
                 for a in ARMS if ("langgraph", a, pad, "drop", False) in CELLS]
        body, xs = [], []
        for a, d, k in pairs:
            pts = [(mean(c, lambda e: (e["prompt"] + e["completion"]) / 1000), rate(c)[0])
                   for c in (d, k) if c]
            xs += [p[0] for p in pts]
            if len(pts) == 2:
                body.append(f"\\draw[->, >=stealth, color={col(a)}, line width=0.8pt, "
                            f"shorten >=2.6pt, shorten <=2.6pt] (axis cs:{pts[0][0]:.4g},"
                            f"{pts[0][1]:.2f}) -- (axis cs:{pts[1][0]:.4g},{pts[1][1]:.2f});")
                body.append(f"\\addplot[only marks, mark={ARMS[a][2]}, mark size=2.4pt, "
                            f"color={col(a)}, forget plot] coordinates {{{coords(pts[1:])}}};")
            body.append(f"\\addplot[only marks, mark={ARMS[a][2]}, mark size=2.4pt, "
                        f"color={col(a)}, mark options={{fill=white}}, forget plot] "
                        f"coordinates {{{coords(pts[:1])}}};")
        if i == 0:
            body += [f"\\addlegendimage{{only marks, color={col(a)}, mark={ARMS[a][2]}, "
                     f"mark size=2.4pt}}\\addlegendentry{{{ARMS[a][0]}}}" for a in ARMS]
        span = max(xs) - min(xs)
        axes.append(f"""\\begin{{axis}}[{tf.panel(i)}, {tf.HALF}, ymin=15, ymax=75,
  xmin={max(0, min(xs) - 0.15 * span):.4g}, xmax={max(xs) + 0.15 * span:.4g},
  title={{{'16\\,000 padding' if pad else 'no padding'}}}, title style={{yshift=-1ex}},
  xlabel={{tokens per episode (thousands)}}, {'ylabel={tasks solved (\\%)}' if i == 0 else ''},
  {STYLE.replace('ymajorgrids', 'xmajorgrids, ymajorgrids')},
  {TOP_LEGEND if i == 0 else ''}]
{chr(10).join(body)}
\\end{{axis}}""")
    save(out, "reasoning_frontier",
         "Tokens per episode against task success, LangGraph, retail. Hollow marks are "
         "the thesis-plan cells (thinking dropped); an arrow leads to the same arm with "
         "thinking kept where that cell was run.", tf.picture(axes))


def fig_failures(out: Path) -> None:
    series = [(label.replace("LangGraph", "LG"), col("multi_homogeneous") if fw == "langgraph"
               else col("single"), "*" if mode == "keep" else "o",
               eps_of(cell("multi_homogeneous", 0, mode, fw)))
              for label, fw, mode, nudge in BLOCK1 if not nudge]
    keep, tf.FIGS = tf.FIGS, []
    tf.failure_dots(out, "reasoning_failures", series, "")
    tf.FIGS = keep
    tex = (out / "reasoning_failures.tex").read_text().split("\n", 2)[2]
    for label, _, _, eps in series:
        cnt = collections.Counter(e["cls"] for e in eps)
        STATS.append(f"failure classes, supervisor {label}: " + "; ".join(
            f"{c} {100 * k / len(eps):.1f}%" for c, k in cnt.most_common()))
    save(out, "reasoning_failures",
         "Why supervisor episodes failed in the four framework $\\times$ thinking cells, "
         "as a share of all episodes (no padding). Filled marks keep the thinking, "
         "hollow marks drop it; orange is LangGraph, blue the Agents SDK.", tex)


def more_stats() -> None:
    """Numbers with no figure of their own."""
    for a, b, name in [
            (cell("multi_homogeneous", 0, "keep", "openai_sdk"), cell("multi_homogeneous", 0, "keep"),
             "sdk - langgraph, supervisor, thinking kept"),
            (cell("multi_homogeneous", 0, "drop", "openai_sdk"), cell("multi_homogeneous"),
             "sdk - langgraph, supervisor, thinking dropped"),
            (cell("single", 0, "keep", "openai_sdk"), cell("single", 0, "keep"),
             "sdk - langgraph, single, thinking kept"),
            (cell("single", 0, "drop", "openai_sdk"), cell("single"),
             "sdk - langgraph, single, thinking dropped"),
            (cell("multi_homogeneous", nudge=True), cell("multi_homogeneous", 0, "keep"),
             "nudge - kept, supervisor langgraph"),
            (cell("single", nudge=True), cell("single", 0, "keep"),
             "nudge - kept, single langgraph")]:
        STATS.append(f"{name}: {fmt_diff(*diff(a, b))}")
    for mode in ("drop", "keep"):
        d = contrast([cell("multi_homogeneous", 0, mode, "openai_sdk"), cell("single", 0, mode)],
                     [cell("single", 0, mode, "openai_sdk"), cell("multi_homogeneous", 0, mode)])
        STATS.append(f"framework x arm with thinking {mode}: {fmt_diff(*d)}")
    # does a task that gains from the thinking in one framework gain in the other?
    g = []
    for fw in FW:
        k, d = (tf.task_means(cell("multi_homogeneous", 0, m, fw)) for m in ("keep", "drop"))
        g.append([k[t] - d[t] for t in sorted(k)])
    STATS.append(f"per-task gain from keeping the thinking, supervisor, langgraph against sdk: "
                 f"Pearson r = {statistics.correlation(*g):.2f} over {len(g[0])} tasks")
    # within the cells that drop the thinking: episodes by empty worker reports
    for fw in FW:
        c = cell("multi_homogeneous", 0, "drop", fw)
        single = tf.task_means(cell("single", 0, "drop", fw))
        for name, pred in [("no empty report", lambda e: e["empty_reports"] == 0),
                           ("one or more", lambda e: e["empty_reports"] > 0)]:
            sub = [e for e in eps_of(c) if pred(e)]
            STATS.append(
                f"supervisor {fw} thinking dropped, episodes with {name}: {len(sub)}, solved "
                f"{tf.pct(sub, lambda e: e['solved']):.1f}%; the single agent on the same "
                f"tasks {100 * statistics.fmean(single[e['task']] for e in sub):.1f}%")
    for key in sorted(CELLS, key=lambda k: (k[1], k[2], k[0], k[3], k[4])):
        e = eps_of(CELLS[key])
        STATS.append(
            f"runaway {key[0]} {key[1]} pad{key[2]} {key[3]}{' nudge' if key[4] else ''}: "
            f"{sum(1 for x in e if x['runaway'])} episodes with a call at the output cap, "
            f"{sum(x['error'] for x in e)} agent_error, solved among them "
            f"{sum(x['solved'] for x in e if x['runaway'])}")
    # how many reads the single agent makes: four padded reads overflow at 16000
    for key in sorted(k for k in CELLS if k[1] == "single"):
        e = eps_of(CELLS[key])
        STATS.append(
            f"reads {key[0]} single pad{key[2]} {key[3]}{' nudge' if key[4] else ''}: "
            f"{statistics.fmean(x['reads'] for x in e):.2f} reads of a padded tool per episode, "
            f"four or more in {tf.pct(e, lambda x: x['reads'] >= 4):.1f}% of episodes")
    # trial-to-trial spread, to read the differences against
    spans = [max(r) - min(r) for r in
             ([tf.trial_rate(e) for e in c.values()] for c in CELLS.values())]
    STATS.append(f"spread between the three trials of a cell (max - min): median "
                 f"{statistics.median(spans):.1f} pts, largest {max(spans):.1f}, over "
                 f"{len(spans)} cells")


# --- catalogue and previews ------------------------------------------------------

PREAMBLE = r"""\usepackage{times}
\usepackage[T1]{fontenc}
\usepackage{amsmath, xcolor}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{patterns}"""


def catalogue(out: Path) -> None:
    body = "\n".join(
        f"\\begin{{figure}}[H]\\centering\n\\input{{{name}.tex}}\n"
        f"\\caption{{\\texttt{{{name.replace('_', chr(92) + '_')}}}. {cap}}}\n\\end{{figure}}"
        for name, cap in FIGS)
    (out / "catalogue.tex").write_text(f"""% generated by scripts/tools/reasoning_figures.py
\\documentclass[10pt]{{article}}
\\usepackage[letterpaper, textwidth=5.5in, textheight=9in, centering]{{geometry}}
{PREAMBLE}
\\usepackage{{float}}
\\usepackage[font=small, labelfont=bf]{{caption}}
\\begin{{document}}
\\begin{{center}}{{\\Large Reasoning ablation: figure catalogue}}\\\\[2pt]
{{\\small generated {datetime.now():%d %B %Y, %H:%M} from {sum(len(c) for c in CELLS.values())} runs}}\\end{{center}}
{body}
\\end{{document}}
""")


def previews(out: Path, png: Path) -> None:
    png.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, _ in FIGS:
            src = Path(tmp) / f"{name}.tex"
            src.write_text(f"\\documentclass[border=6pt]{{standalone}}\n{PREAMBLE}\n"
                           f"\\begin{{document}}\n\\input{{{(out / name).resolve()}.tex}}\n"
                           f"\\end{{document}}\n")
            subprocess.run(["tectonic", "--outdir", tmp, str(src)], check=True,
                           capture_output=True)
            subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile",
                            str(src.with_suffix(".pdf")), str(png / name)], check=True)


def main() -> None:
    global RESULTS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("report/figures/reasoning"))
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--png", type=Path, help="also render each figure to a PNG here")
    ap.add_argument("--cache", type=Path, help="keep the derived episodes in this file")
    args = ap.parse_args()
    RESULTS = args.results
    load(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_cells, fig_effect, fig_gap, fig_empty, fig_behaviour, fig_load,
              fig_overflow, fig_frontier, fig_failures):
        f(args.out)
    more_stats()
    catalogue(args.out)
    (args.out / "stats.txt").write_text("\n".join(STATS) + "\n")
    if args.png:
        previews(args.out, args.png)
    print(f"{len(FIGS)} figures -> {args.out}/ (catalogue.tex, stats.txt)")


if __name__ == "__main__":
    main()
