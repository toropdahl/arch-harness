#!/usr/bin/env python3
"""pgfplots figures, tables and statistics for the thesis runs.

    python scripts/tools/thesis_figures.py    # -> report/figures/thesis

Reads the runs of shell_scripts/plans/thesis.txt; a run counts once it has every
task (115 retail, 50 airline). Statistics: per-task means over the trials with a
95% bootstrap interval over tasks, exact McNemar between trials, Wilcoxon
signed-rank between pooled cells, and a paired task bootstrap for differences in
differences. Writes one tikzpicture per figure, booktabs tables, catalogue.tex
(every figure with a draft caption) and stats.txt (the numbers the Results
chapter quotes).
"""
from __future__ import annotations

import argparse
import collections
import functools
import json
import math
import random
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify_failures import classify  # noqa: E402

RESULTS = Path("results")
TRIALS = (1, 2, 3)
LEVELS = (0, 8000, 16000)
LEVEL_TICKS = "0, 8\\,000, 16\\,000"
LEVEL_SHORT = {0: "0", 8000: "8k", 16000: "16k"}
N_TASKS = {"retail": 115, "airline": 50}
WINDOW, MAX_OUT = 131_072, 16_384
BUDGET = WINDOW - MAX_OUT      # vLLM refuses a prompt that leaves less room than the output cap
N_BOOT = 2000
LEADER_ROLES = ("agent", "supervisor", "triage", "action")   # see runner.py
PAD_TOOLS = {"get_user_details", "get_order_details", "get_product_details",
             "list_all_product_types",                      # retail (config.ContextLoad)
             "get_reservation_details", "list_all_airports"}  # airline

# label, colour, mark; ordered so that neighbouring
# colours stay easy to tell apart
ARMS = {
    "single":            ("Single", "2A78D6", "*"),
    "single_compact":    ("Trimming", "1BAF7A", "diamond*"),
    "multi_homogeneous": ("Supervisor", "EB6834", "square*"),
    "multi_handoff":     ("Handoff", "8C5CD6", "pentagon*"),
    "multi_fanout":      ("Fan-out", "EDA100", "triangle*"),
}
MULTI = ("multi_homogeneous", "multi_handoff", "multi_fanout")
FRAMEWORKS = {"langgraph": "LangGraph", "openai_sdk": "Agents SDK"}
# padding levels on a sequential blue ramp, light to dark
LEVEL_COLOUR = {0: "86B6EF", 8000: "2A78D6", 16000: "104281"}


def col(arch: str) -> str:
    return "arm" + arch.replace("_", "")


def lcol(level: int) -> str:
    return {0: "levelnone", 8000: "levelmid", 16000: "levelhigh"}[level]


def lname(level: int) -> str:
    return LEVEL_SHORT[level] if level else "no padding"


COLOURS = "\n".join(
    [f"\\providecolor{{{col(a)}}}{{HTML}}{{{c}}}" for a, (_, c, _) in ARMS.items()]
    + [f"\\providecolor{{{lcol(lv)}}}{{HTML}}{{{c}}}" for lv, c in LEVEL_COLOUR.items()]
    + ["\\providecolor{lost}{HTML}{EB6834}", "\\providecolor{gained}{HTML}{2A78D6}"])
STYLE = r"""tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\small}, axis x line*=bottom, axis y line*=left,
  ymajorgrids, grid style={black!10}, scale only axis,
  legend style={font=\footnotesize, draw=none, fill=none, at={(0.5,1.02)},
    anchor=south, legend columns=-1, cells={anchor=west},
    /tikz/every even column/.append style={column sep=0.8em}}"""
FULL, HALF = "width=11.4cm, height=4.6cm", "width=4.9cm, height=3.8cm"
MID_LEGEND = "legend style={at={(1.19,1.04)}, anchor=south}"   # centred over two HALF panels

CLASS_LABEL = {
    "crash (context_overflow)": "context overflow",
    "escalated, gold writes": "escalated instead of writing",
    "no write, gold writes": "never wrote",
    "right write, wrong args": "right write, wrong arguments",
    "missing write": "missed a write",
    "extra write": "extra write",
    "different writes": "different writes",
    "wrote, gold has none": "wrote when none was due",
    "writes right, answer missing/wrong": "writes right, answer wrong",
    "writes match (other)": "writes right (other)",
}
TERM_LABEL = {"user_stop": "customer ended", "terminal_tool": "transferred to a human",
              "context_overflow": "context overflow"}

ALLOW_PARTIAL = False
FIGS: list[tuple[str, str, str]] = []       # name, catalogue section, draft caption
STATS: list[str] = []


# --- loading -------------------------------------------------------------------

def run_name(trial: int, arch: str, level: int = 0, fw: str = "langgraph",
             domain: str = "retail") -> str:
    """As scripts/run.py names a run, with the plan's thesis_t<k>_ prefix."""
    dom = "" if domain == "retail" else f"{domain}_"
    return f"thesis_t{trial}_{dom}test_{fw}_{arch}{f'_pad{level}' if level else ''}"


def derive(e: dict) -> dict:
    """The fields the figures use, so the trajectories need not stay in memory."""
    traj = e.get("trajectory") or []
    calls = e.get("calls") or []
    lead = [c for c in calls if c.get("role") in LEADER_ROLES]
    tools = [s for s in traj if s.get("role") == "tool"]
    # the leading agents' calls as (prompt, completion, seconds, new prompt tokens
    # since the same role's previous call), as thesis_details.py counts them
    last: dict[str, int] = {}
    lat = []
    for c in calls:
        p = c.get("prompt_tokens") or 0
        new = p - last.get(c.get("role"), 0)
        last[c.get("role")] = p
        if c.get("role") in LEADER_ROLES and c.get("latency_s"):
            lat.append((p, c.get("completion_tokens") or 0, c["latency_s"], new if new > 0 else p))
    roles: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for c in calls:
        r = roles[c.get("role") or "?"]
        r[0] += c.get("prompt_tokens") or 0
        r[1] += c.get("completion_tokens") or 0
        r[2] = max(r[2], c.get("prompt_tokens") or 0)
    m = e["metrics"]
    solved = (e.get("reward") or 0) >= 1 - 1e-6
    return {
        "task": e["task_index"], "solved": solved, "term": e["terminated_by"],
        "overflow": e["terminated_by"] == "context_overflow",
        "prompt": m["prompt_tokens"], "completion": m["completion_tokens"],
        "cost": m["cost_usd"], "wall": m["wall_time_s"], "calls": m["n_llm_calls"],
        "peak": max((c["prompt_tokens"] for c in lead), default=0),
        "lead": [c["prompt_tokens"] for c in lead],
        "lat": lat,
        "reads": sum(1 for s in tools if s.get("name") in PAD_TOOLS),
        "padded": [int(s["pad_chars"]) for s in tools if s.get("pad_chars")],
        "tool_calls": len(tools),
        "cls": "solved" if solved else classify(e),
        "roles": {k: tuple(v) for k, v in roles.items()},
        "delegations": e.get("n_delegations") or 0,
        "ts": (min(c["ts"] for c in calls), max(c["ts"] for c in calls)) if calls else None,
    }


@functools.cache
def run(trial: int, arch: str, level: int = 0, fw: str = "langgraph",
        domain: str = "retail") -> tuple[dict, ...] | None:
    p = RESULTS / run_name(trial, arch, level, fw, domain) / "episodes.jsonl"
    if not p.is_file():
        return None
    eps = {}
    for line in p.open():
        if line.strip():
            e = json.loads(line)
            eps[e["task_index"]] = e        # a resumed run: the latest per task
    if len(eps) < N_TASKS[domain] and not ALLOW_PARTIAL:
        return None
    return tuple(derive(eps[t]) for t in sorted(eps))


def runs(arch: str, level: int = 0, fw: str = "langgraph",
         domain: str = "retail") -> dict[int, tuple[dict, ...]]:
    """The finished trials of one cell, {trial: episodes}."""
    return {t: r for t in TRIALS if (r := run(t, arch, level, fw, domain))}


def pooled(rs: dict[int, tuple[dict, ...]]) -> list[dict]:
    return [e for eps in rs.values() for e in eps]


def cells(levels=LEVELS, fw: str = "langgraph", domain: str = "retail", arms=ARMS):
    """(arch, level, runs) for every cell with a finished trial, in arm order."""
    return [(a, lv, rs) for a in arms for lv in levels if (rs := runs(a, lv, fw, domain))]


# --- statistics -----------------------------------------------------------------

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(eps: list[dict], pred) -> float:
    return 100 * sum(1 for e in eps if pred(e)) / len(eps) if eps else 0.0


def task_means(rs: dict[int, tuple[dict, ...]]) -> dict[int, float]:
    per: dict[int, list[bool]] = collections.defaultdict(list)
    for eps in rs.values():
        for e in eps:
            per[e["task"]].append(e["solved"])
    return {t: statistics.fmean(v) for t, v in per.items()}


def boot_ci(vals: list[float], seed: int = 0) -> tuple[float, float]:
    """Percentile 95% interval of the mean, resampling the values (tasks)."""
    rng, n = random.Random(seed), len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


@functools.cache
def cell_rate(arch: str, level: int = 0, fw: str = "langgraph",
              domain: str = "retail") -> tuple[float, float, float]:
    """Success (%) over the finished trials with the task-bootstrap interval."""
    m = list(task_means(runs(arch, level, fw, domain)).values())
    lo, hi = boot_ci(m)
    return 100 * statistics.fmean(m), 100 * lo, 100 * hi


def trial_rate(eps) -> float:
    return 100 * sum(e["solved"] for e in eps) / len(eps)


def wilcoxon(d: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p, zeros dropped, normal approximation
    with the tie correction (per-task means over three trials tie a lot)."""
    d = [x for x in d if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks, ties, i = [0.0] * n, 0.0, 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-9:
            j += 1
        for kk in range(i, j + 1):
            ranks[order[kk]] = (i + j) / 2 + 1
        ties += (j - i + 1) ** 3 - (j - i + 1)
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    return math.erfc(abs(w - n * (n + 1) / 4) / sd / math.sqrt(2)) if sd else 1.0


def pass_k(rs: dict[int, tuple[dict, ...]], k: int, at_least: bool = False) -> float:
    """tau-bench's estimator over n trials: pass^k averages C(c,k)/C(n,k) over
    tasks with c successes; pass@k averages 1 - C(n-c,k)/C(n,k)."""
    n = len(rs)
    c = collections.Counter()
    tasks = set.intersection(*({e["task"] for e in eps} for eps in rs.values()))
    for eps in rs.values():
        c.update(e["task"] for e in eps if e["solved"])
    f = ((lambda t: 1 - math.comb(n - c[t], k) / math.comb(n, k)) if at_least
         else (lambda t: math.comb(c[t], k) / math.comb(n, k)))
    return 100 * statistics.fmean(f(t) for t in tasks)


def mean_ci(vals: list[float]) -> tuple[float, float]:
    m = statistics.fmean(vals)
    h = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return m, h


def q(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


def flips(a: tuple[dict, ...], b: tuple[dict, ...]) -> tuple[int, int, float]:
    ra = {e["task"]: e["solved"] for e in a}
    rb = {e["task"]: e["solved"] for e in b}
    lost = sum(1 for t in ra if t in rb and ra[t] and not rb[t])
    gained = sum(1 for t in ra if t in rb and rb[t] and not ra[t])
    return lost, gained, mcnemar_exact(lost, gained)


def compare(name_a: str, ra, name_b: str, rb) -> list[str]:
    """Wilcoxon on two cells' per-task means over the same tasks, and an exact
    McNemar for each trial they share."""
    ma, mb = task_means(ra), task_means(rb)
    d = [ma[t] - mb[t] for t in ma if t in mb]
    lines = [f"wilcoxon {name_a} - {name_b}: {100 * statistics.fmean(d):+.1f} pts, "
             f"p={wilcoxon(d):.3g} (n={len(d)} tasks, trials {len(ra)} vs {len(rb)})"]
    for t in ra:
        if t in rb:
            lost, gained, p = flips(rb[t], ra[t])
            lines.append(f"  mcnemar t{t}: {name_a} wins {gained}, {name_b} wins {lost}, p={p:.3g}")
    return lines


def interaction(plus, minus) -> tuple[float, float, float]:
    """A contrast of cells on the same tasks, in points, with a bootstrap over
    tasks: the plus cells' per-task means summed, less the minus cells'."""
    ms = [task_means(r) for r in plus + minus]
    tasks = sorted(set.intersection(*(set(m) for m in ms)))
    v = [sum(m[t] for m in ms[:len(plus)]) - sum(m[t] for m in ms[len(plus):]) for t in tasks]
    lo, hi = boot_ci(v)
    return 100 * statistics.fmean(v), 100 * lo, 100 * hi


def fmt_p(p: float) -> str:
    return "$p<0.001$" if p < 0.001 else f"$p={p:.2f}$"


def missing_note(arms, levels=LEVELS) -> str:
    gone = [f"{ARMS[a][0]} at {LEVEL_SHORT[lv]}" for a in arms for lv in levels
            if len(runs(a, lv)) < len(TRIALS)]
    return (" Fewer than three finished trials so far: " + ", ".join(gone) + ".") if gone else ""


# --- tex helpers ---------------------------------------------------------------

def save(out: Path, name: str, section: str, caption: str, tex: str) -> None:
    (out / f"{name}.tex").write_text(
        f"% {name}: generated by scripts/tools/thesis_figures.py from results/thesis_*;\n"
        f"% rerun the script rather than editing this file.\n{COLOURS}\n{tex}")
    FIGS.append((name, section, caption))


def tl(labels) -> str:
    """Tick labels, each braced so a comma inside one does not split it."""
    return ",".join("{" + x + "}" for x in labels)


def coords(pts) -> str:
    return " ".join(f"({x:.4g},{y:.4g})" for x, y in pts)


def rect(x0, x1, y0, y1, style: str) -> str:
    return f"\\path[{style}] (axis cs:{x0:.4g},{y0:.4g}) rectangle (axis cs:{x1:.4g},{y1:.4g});"


def level_axis() -> str:
    return (f"xmin=-0.5, xmax=2.5, xtick={{0,1,2}}, xticklabels={{{LEVEL_TICKS}}}, "
            "xlabel={padding per read (nominal tokens)}")


def panel(i: int) -> str:
    """Side-by-side panels aligned on their axis boxes, room for the y labels."""
    return ("name=p0" if i == 0 else
            f"name=p{i}, at={{(p{i - 1}.south east)}}, anchor=south west, xshift=1.9cm")


def picture(axes: list[str]) -> str:
    return "\\begin{tikzpicture}\n" + "\n".join(axes) + "\n\\end{tikzpicture}\n"


def k(x: float) -> str:
    """A token count in thousands for a caption."""
    return f"{x / 1000:.0f}k" if x >= 10_000 else f"{x / 1000:.1f}k"


# --- figures: the context-load manipulation ------------------------------------

def fig_success_load(out: Path) -> None:
    arms = [a for a in ARMS if any(runs(a, lv) for lv in LEVELS)]
    if not arms:
        return
    plots, lows, highs = [], [], []
    for i, a in enumerate(arms):
        shift = (i - (len(arms) - 1) / 2) * 0.09
        main, dots = [], []
        for j, lv in enumerate(LEVELS):
            rs = runs(a, lv)
            if not rs:
                continue
            r, lo, hi = cell_rate(a, lv)
            lows.append(lo)
            highs.append(hi)
            main.append(f"({j + shift:.3f},{r:.2f}) += (0,{hi - r:.2f}) -= (0,{r - lo:.2f})")
            dots += [(j + shift, trial_rate(eps)) for eps in rs.values()]
        label, _, mark = ARMS[a]
        plots.append(
            f"\\addplot[color={col(a)}, mark={mark}, line width=1.1pt, mark size=2.2pt,\n"
            f"  error bars/.cd, y dir=both, y explicit, error bar style={{line width=0.6pt}}]\n"
            f"  coordinates {{{' '.join(main)}}};\n\\addlegendentry{{{label}}}\n"
            f"\\addplot[only marks, mark=o, mark size=1.3pt, color={col(a)}, forget plot]\n"
            f"  coordinates {{{coords(dots)}}};")
    ymin = max(0, 10 * math.floor((min(lows) - 4) / 10))
    ymax = min(100, 10 * math.ceil((max(highs) + 4) / 10))
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, {level_axis()}, ymin={ymin}, ymax={ymax},
  ylabel={{tasks solved (\\%)}}, {STYLE}]
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    s = {lv: cell_rate("single", lv) for lv in LEVELS if runs("single", lv)}
    lead = (f" The single agent solves {s[0][0]:.1f}\\% without padding and "
            f"{s[16000][0]:.1f}\\% at 16\\,000." if 0 in s and 16000 in s else "")
    save(out, "success_load", "Context load",
         "Task success against the padding added to every read, retail, LangGraph. "
         "Points pool the finished trials as per-task means; bars are 95\\% intervals "
         "from a bootstrap over tasks, hollow dots the single trials. An episode that "
         f"overflowed the window counts as a failure.{lead}{missing_note(arms)}", tex)


def outcome_shares(eps: list[dict]) -> tuple[float, float, float]:
    s = pct(eps, lambda e: e["solved"])
    o = pct(eps, lambda e: e["overflow"])
    return s, 100 - s - o, o


def fig_outcomes(out: Path, name: str, arms) -> None:
    cs = cells(arms=arms)
    if not cs:
        return
    arms = list(dict.fromkeys(a for a, _, _ in cs))
    m = len(arms)
    slot = 0.84 / m
    paths, ticks, labels = [], [], []
    for a, lv, rs in cs:
        j, i = LEVELS.index(lv), arms.index(a)
        x = j + (i - (m - 1) / 2) * slot
        x0, x1 = x - (0.30 if m == 1 else 0.42 * slot), x + (0.30 if m == 1 else 0.42 * slot)
        s, f, o = outcome_shares(pooled(rs))
        c = col(a)
        paths += [rect(x0, x1, 0, s, f"fill={c}, draw=white, line width=0.6pt"),
                  rect(x0, x1, s, s + f, f"fill={c}!28, draw=white, line width=0.6pt"),
                  rect(x0, x1, s + f, 100, f"pattern=north east lines, pattern color={c}, "
                       f"draw={c}, line width=0.4pt")]
        if m == 1:
            paths.append(f"\\node[font=\\scriptsize, text=white] at (axis cs:{x:.3f},"
                         f"{s / 2:.2f}) {{{s:.0f}\\%}};")
            if f >= 6:
                paths.append(f"\\node[font=\\scriptsize, text=black!80] at (axis cs:{x:.3f},"
                             f"{s + f / 2:.2f}) {{{f:.0f}\\%}};")
            if o >= 6:
                paths.append(f"\\node[font=\\scriptsize, fill=white, inner sep=1pt] at "
                             f"(axis cs:{x:.3f},{s + f + o / 2:.2f}) {{{o:.0f}\\%}};")
        ticks.append(x)
        labels.append(ARMS[a][0])
    if m == 1:
        legend_c, legend_light = col(arms[0]), col(arms[0]) + "!28"
        xaxis = level_axis()
    else:
        legend_c, legend_light = "black!60", "black!17"
        xaxis = (f"xmin=-0.5, xmax=2.5, xtick={{{','.join(f'{t:.3f}' for t in ticks)}}}, "
                 f"xticklabels={{{tl(labels)}}}, xticklabel style={{rotate=50, "
                 f"anchor=north east, font=\\scriptsize}}")
        paths += [f"\\node[font=\\footnotesize, above] at (axis cs:{j},100) "
                  f"{{{['no padding', '8\\,000', '16\\,000'][j]}}};" for j in range(3)]
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL if m > 1 else 'width=8cm, height=4.4cm'}, {xaxis}, ymin=0, ymax=100,
  ylabel={{episodes (\\%)}}, {STYLE}, legend style={{at={{(0.5,{1.02 if m == 1 else 1.12})}}}},
  clip=false]
\\addlegendimage{{area legend, fill={legend_c}, draw=white}}\\addlegendentry{{solved}}
\\addlegendimage{{area legend, fill={legend_light}, draw=white}}\\addlegendentry{{failed within the window}}
\\addlegendimage{{area legend, pattern=north east lines, pattern color={legend_c}, draw={legend_c}}}\\addlegendentry{{context overflow}}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    extra = ""
    if runs("single", 16000):
        eps = pooled(runs("single", 16000))
        fit = [e for e in eps if not e["overflow"]]
        extra = (f" At 16\\,000 the single agent overflows in "
                 f"{pct(eps, lambda e: e['overflow']):.0f}\\% of its episodes but solves "
                 f"{pct(fit, lambda e: e['solved']):.0f}\\% of the episodes that fit.")
    save(out, name, "Context load",
         "How every episode ended, pooled over the finished trials: solved, failed with "
         "the conversation still inside the serving window, or stopped because the next "
         "prompt would not fit ($131\\,072$ tokens less the $16\\,384$ reserved for the "
         f"answer).{extra}", tex)


def capacity(arch: str, lv: int, fw: str = "langgraph") -> tuple | None:
    """Of the padded episodes that fit, how many are solved, against the same
    task and trial without padding: (all %, fit %, unpadded %, pairs, lost,
    gained, exact McNemar p)."""
    r0, rl = runs(arch, 0, fw), runs(arch, lv, fw)
    tr = [t for t in rl if t in r0]
    if not tr:
        return None
    base = {(t, e["task"]): e["solved"] for t in tr for e in r0[t]}
    pairs = [(e["solved"], base[(t, e["task"])]) for t in tr for e in rl[t]
             if not e["overflow"]]
    lost = sum(1 for a, b in pairs if b and not a)
    gained = sum(1 for a, b in pairs if a and not b)
    return (100 * statistics.fmean(e["solved"] for t in tr for e in rl[t]),
            100 * statistics.fmean(a for a, _ in pairs),
            100 * statistics.fmean(b for _, b in pairs),
            len(pairs), lost, gained, mcnemar_exact(lost, gained))


def capacity_line(arch: str, fw: str, lv: int, c: tuple) -> str:
    a, f, b, n, lost, gained, p = c
    return (f"capacity {arch} {fw} {lv}: all {a:.1f}%, fit {f:.1f}% (n={n}), same "
            f"task-trial pairs at 0 {b:.1f}%; lost {lost} gained {gained} McNemar p={p:.3g}")


def fig_capacity(out: Path) -> None:
    """S2 in the single agent alone: of the padded episodes that fit, how many
    are solved, against the same task and trial without padding."""
    rows = []
    for lv in (8000, 16000):
        if c := capacity("single", lv):
            rows.append((lv, *c[:4], c[6]))
            STATS.append(capacity_line("single", "langgraph", lv, c))
    if not rows:
        return
    styles = [("all padded episodes", "fill=armsingle!30, draw=none"),
              ("padded episodes that fit", "fill=armsingle, draw=none"),
              ("same task and trial, unpadded", "fill=white, draw=armsingle, line width=0.8pt")]
    paths = []
    for j, (lv, *vals, n, p) in enumerate(rows):
        for i, v in enumerate(vals):
            x0 = j + (i - 1) * 0.26 - 0.11
            paths += [rect(x0, x0 + 0.22, 0, v, styles[i][1]),
                      f"\\node[font=\\scriptsize, above, text=black!80] at (axis cs:{x0 + 0.11:.3f},{v:.2f}) {{{v:.0f}}};"]
        paths.append(f"\\node[font=\\scriptsize, text=black!65] at (axis cs:{j + 0.13:.2f},95) "
                     f"{{{fmt_p(p)}, $n={n}$}};")
    legend = "\n".join(f"\\addlegendimage{{area legend, {s}}}\\addlegendentry{{{lab}}}"
                       for lab, s in styles)
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=7cm, height=4.2cm, scale only axis, xmin=-0.5, xmax={len(rows) - 0.5},
  ymin=0, ymax=100, xtick={{{','.join(str(j) for j in range(len(rows)))}}},
  xticklabels={{{tl(f'{lv // 1000}\\,000 padding' for lv, *_ in rows)}}}, ylabel={{tasks solved (\\%)}},
  {STYLE}, legend style={{legend columns=1, at={{(1.03,0.5)}}, anchor=west}}, clip=false]
{legend}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "capacity", "Context load",
         "Capacity, not degradation. Among the padded episodes that fit the window, the "
         "single agent solves as many as it does on the same tasks in the same trials "
         "without padding; its whole loss under load is the episodes that overflow. "
         "$p$ is the exact McNemar test on the matched task-trial pairs (pairs of one "
         "task in different trials are not independent, so read it as descriptive).", tex)


def ecdf(eps: list[dict]) -> list[tuple[float, float]]:
    """Peak-prompt ECDF in (k tokens, %); an overflowed episode never reaches a
    peak inside the budget, so the curve stops below 100 by the overflow share."""
    fit = sorted(e["peak"] for e in eps if not e["overflow"])
    n = len(eps)
    pts = [(0.0, 0.0)] + [(v / 1000, 100 * (i + 1) / n) for i, v in enumerate(fit)]
    return pts + [(BUDGET / 1000, 100 * len(fit) / n)]


def peak_axis(series: list[tuple[str, str, list[dict]]], name: str, caption: str,
              out: Path) -> None:
    plots, ends = [], []
    for label, colour, eps in series:
        pts = ecdf(eps)
        plots.append(f"\\addplot[const plot, color={colour}, line width=1.1pt]\n"
                     f"  coordinates {{{coords(pts)}}};\n\\addlegendentry{{{label}}}")
        o = pct(eps, lambda e: e["overflow"])
        if o >= 2:
            ends.append([pts[-1][1], f"{label} {o:.0f}\\%"])
    ends.sort(key=lambda n: -n[0])
    for i in range(1, len(ends)):              # keep neighbouring labels apart
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 7)
    notes = [f"\\node[font=\\scriptsize, anchor=west, text=black!75] at "
             f"(axis cs:{BUDGET / 1000 + 1:.1f},{y:.1f}) {{{t}}};" for y, t in ends]
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, xmin=0, xmax={WINDOW / 1000:.0f}, ymin=0, ymax=100,
  xtick={{0,20,40,60,80,100,120}}, xlabel={{largest prompt in the episode (thousand tokens)}},
  ylabel={{episodes at or below (\\%)}}, {STYLE}, clip=false]
{chr(10).join(plots)}
\\draw[densely dashed, black!55] (axis cs:{BUDGET / 1000:.3f},0) -- (axis cs:{BUDGET / 1000:.3f},100)
  node[pos=0.02, rotate=90, anchor=south west, font=\\scriptsize, text=black!75] {{input budget}};
{chr(10).join(notes)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, name, "Context load", caption, tex)


def fig_peak_context(out: Path) -> None:
    series = [(lname(lv), lcol(lv), pooled(rs)) for lv in LEVELS if (rs := runs("single", lv))]
    if not series:
        return
    med = {lv: statistics.median(e["peak"] for e in pooled(rs))
           for lv in LEVELS if (rs := runs("single", lv))}
    peak_axis(series, "peak_context",
              "Distribution of the single agent's largest prompt per episode at each "
              "padding level (retail, LangGraph, finished trials pooled). The dashed line "
              f"is the input budget, ${BUDGET // 1000}\\,{BUDGET % 1000:03d}$ tokens: the "
              "$131\\,072$-token window less "
              "the $16\\,384$ reserved for the answer. A curve that ends below 100\\% "
              "stops there because the rest of its episodes overflowed; the share is "
              "printed at its end. Medians: "
              + ", ".join(f"{lname(lv)} {k(v)}" for lv, v in med.items()) + ".", out)
    for lv in (8000, 16000):
        arms = [(ARMS[a][0], col(a), pooled(rs)) for a in ARMS if (rs := runs(a, lv))]
        if len(arms) >= 2:
            peak_axis(arms, f"peak_context_arms_{lv}",
                      f"Largest prompt of the leading agent (the single agent, the "
                      f"supervisor, or the larger of the two handoff agents) per episode at "
                      f"{LEVEL_SHORT[lv]} padding, by arm, with the share of overflowed "
                      "episodes at the end of a curve. Workers are not shown; their "
                      "prompts start empty for every delegation.", out)


def jitter(task: int, salt: int, width: float = 0.32) -> float:
    return (random.Random(task * 7919 + salt).random() - 0.5) * width


def fig_context_growth(out: Path) -> None:
    levels = [lv for lv in LEVELS if runs("single", lv)]
    if not levels:
        return
    plots = []
    for lv in levels:
        eps = pooled(runs("single", lv))
        n_reads = [(len(e["padded"]) if lv else e["reads"]) for e in eps]
        pts = [(n + jitter(e["task"], lv + i), e["peak"] / 1000)
               for i, (e, n) in enumerate(zip(eps, n_reads)) if not e["overflow"]]
        over = [(n + jitter(e["task"], lv + i), BUDGET / 1000 + 4 + jitter(e["task"], i, 4))
                for i, (e, n) in enumerate(zip(eps, n_reads)) if e["overflow"]]
        plots.append(f"\\addlegendimage{{only marks, mark=*, mark size=2pt, color={lcol(lv)}}}"
                     f"\\addlegendentry{{{lname(lv)}}}\n"
                     f"\\addplot[only marks, mark=*, mark size=1.1pt, color={lcol(lv)}, forget plot, "
                     f"mark options={{fill opacity=0.45, draw opacity=0}}]\n"
                     f"  coordinates {{{coords(pts)}}};")
        if over:
            plots.append(f"\\addplot[only marks, mark=x, mark size=1.6pt, color={lcol(lv)}, "
                         f"forget plot] coordinates {{{coords(over)}}};")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, xmin=-0.6, xmax=12.6, ymin=0, ymax=130,
  xtick={{0,...,12}}, xlabel={{reads of padded tools in the episode}},
  ylabel={{largest prompt (thousand tokens)}}, {STYLE}, clip=false]
{chr(10).join(plots)}
\\draw[densely dashed, black!55] (axis cs:-0.6,{BUDGET / 1000:.3f}) -- (axis cs:12.6,{BUDGET / 1000:.3f});
\\node[font=\\scriptsize, anchor=south west, text=black!75] at (axis cs:-0.5,{BUDGET / 1000:.1f}) {{input budget (crosses: overflowed)}};
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "context_growth", "Context load",
         "Why the single agent overflows: its largest prompt grows in steps of one "
         "padded read (dots: episodes that fit, jittered), so at 16\\,000 the fourth "
         "read already crosses the input budget, and at 8\\,000 the seventh or eighth. "
         "Crosses above "
         "the line are overflowed episodes, placed by the reads they had made.", tex)


def fig_context_trace(out: Path) -> None:
    """One task's prompt, call by call, at the three levels (trial 1)."""
    r = {lv: run(1, "single", lv) for lv in LEVELS}
    if not all(r.values()):
        return
    by = {lv: {e["task"]: e for e in eps} for lv, eps in r.items()}
    pick = next((t for t in sorted(by[0]) if by[16000][t]["overflow"]
                 and not by[8000][t]["overflow"] and by[0][t]["solved"]
                 and by[8000][t]["solved"]), None)
    if pick is None:
        return
    plots, notes = [], []
    for lv in LEVELS:
        e = by[lv][pick]
        pts = [(i + 1, p / 1000) for i, p in enumerate(e["lead"])]
        plots.append(f"\\addplot[color={lcol(lv)}, mark=*, mark size=1.5pt, line width=1.1pt] "
                     f"coordinates {{{coords(pts)}}};\n\\addlegendentry{{{lname(lv)}}}")
        end = "overflow" if e["overflow"] else ("solved" if e["solved"] else "failed")
        notes.append(f"\\node[font=\\scriptsize, anchor=west, text=black!75] at "
                     f"(axis cs:{pts[-1][0] + 0.3},{pts[-1][1]:.1f}) {{{end}}};")
    n = max(len(by[lv][pick]["lead"]) for lv in LEVELS)
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, xmin=0.5, xmax={n + 2.5}, ymin=0, ymax=130,
  xlabel={{model call}}, ylabel={{prompt (thousand tokens)}}, {STYLE}, clip=false,
  legend style={{at={{(0.02,0.84)}}, anchor=north west, legend columns=1}}]
{chr(10).join(plots)}
\\draw[densely dashed, black!55] (axis cs:0.5,{BUDGET / 1000:.3f}) -- (axis cs:{n + 2.5},{BUDGET / 1000:.3f})
  node[pos=1, above left, font=\\scriptsize, text=black!75] {{input budget}};
{chr(10).join(notes)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "context_trace", "Context load",
         f"One task (retail test task {pick}, trial 1) played by the single agent at the "
         "three padding levels: the prompt of every model call. Each padded read lifts "
         "the prompt by a fixed step that the conversation then carries to the end; at "
         "16\\,000 the next step would cross the input budget, and the episode ends there.",
         tex)


def read_demand() -> dict[int, float]:
    """Padded-tool reads the single agent makes per task without padding, averaged
    over trials: what each task asks for, measured where nothing can overflow."""
    per: dict[int, list[int]] = collections.defaultdict(list)
    for eps in runs("single", 0).values():
        for e in eps:
            per[e["task"]].append(e["reads"])
    return {t: statistics.fmean(v) for t, v in per.items()}


def fig_overflow_demand(out: Path) -> None:
    demand = read_demand()
    levels = [lv for lv in (8000, 16000) if runs("single", lv)]
    if not demand or not levels:
        return
    bins = list(range(0, 9))       # 8 = eight or more
    def b(t): return min(8, round(demand[t]))
    plots, counts = [], collections.Counter(b(t) for t in demand)
    for lv in levels:
        by = collections.defaultdict(list)
        for e in pooled(runs("single", lv)):
            if e["task"] in demand:
                by[b(e["task"])].append(e["overflow"])
        pts = [(x, 100 * statistics.fmean(by[x])) for x in bins if by[x]]
        plots.append(f"\\addplot[fill={lcol(lv)}, draw=none, area legend] coordinates {{{coords(pts)}}};\n"
                     f"\\addlegendentry{{{LEVEL_SHORT[lv]}}}")
    nodes = "\n".join(f"\\node[font=\\scriptsize, text=black!60, above] at (axis cs:{x},102) "
                      f"{{{counts[x]}}};" for x in bins if counts[x])
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, ybar, bar width=9pt, xmin=-0.6, xmax=8.6, ymin=0, ymax=100,
  xtick={{0,...,8}}, xticklabels={{0,1,2,3,4,5,6,7,8+}},
  xlabel={{reads the task needs (single agent, no padding, mean over trials)}},
  ylabel={{episodes that overflow (\\%)}}, {STYLE},
  legend style={{at={{(0.02,0.97)}}, anchor=north west, legend columns=1}}, clip=false]
{chr(10).join(plots)}
\\node[font=\\scriptsize, text=black!60, above, anchor=south east] at (axis cs:-0.6,102) {{tasks:}};
{nodes}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "overflow_demand", "Context load",
         "Which tasks overflow: the share of padded episodes that overflow, by how many "
         "reads of padded tools the task takes when nothing is padded (the single agent's "
         "mean over its trials, rounded). Numbers on top count the tasks in each bin. "
         "Overflow follows the task's read demand.", tex)


def fig_reads(out: Path) -> None:
    levels = [lv for lv in LEVELS if runs("single", lv)]
    if not levels:
        return
    plots = []
    for lv in levels:
        eps = pooled(runs("single", lv))
        c = collections.Counter(min(12, e["reads"]) for e in eps)
        pts = [(x, 100 * c[x] / len(eps)) for x in range(13)]
        plots.append(f"\\addplot[fill={lcol(lv)}, draw=none, area legend] coordinates {{{coords(pts)}}};\n"
                     f"\\addlegendentry{{{lname(lv)}}}")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, ybar, bar width=4.5pt, xmin=-0.6, xmax=12.6, ymin=0,
  xtick={{0,...,12}}, xticklabels={{0,1,2,3,4,5,6,7,8,9,10,11,12+}},
  xlabel={{reads of padded tools in the episode}}, ylabel={{episodes (\\%)}}, {STYLE}]
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "reads_per_episode", "Context load",
         "Reads of the four padded tools per single-agent episode, by padding level. "
         "Without padding and at 8\\,000 the distributions match; at 16\\,000 they are "
         "cut off at four, where the window runs out.", tex)


def pad_jumps(lv: int) -> list[int]:
    """Growth of the single agent's prompt from one call to the next, where it
    grew by more than 3k tokens: the calls right after a padded read."""
    out = []
    for eps in runs("single", lv).values():
        for e in eps:
            out += [b - a for a, b in zip(e["lead"], e["lead"][1:]) if b - a > 3000]
    return out


def fig_pad_tokens(out: Path) -> None:
    levels = [lv for lv in (8000, 16000) if runs("single", lv)]
    if not levels:
        return
    plots, notes = [], []
    for lv in levels:
        jumps = pad_jumps(lv)
        c = collections.Counter(j // 1000 for j in jumps)
        pts = [(x, 100 * c[x] / len(jumps)) for x in range(0, 36)]
        plots.append(f"\\addplot[ybar interval, fill={lcol(lv)}, draw=white, line width=0.3pt, "
                     f"area legend] coordinates {{{coords(pts + [(36, 0)])}}};\n"
                     f"\\addlegendentry{{padding {LEVEL_SHORT[lv]}}}")
        med = statistics.median(jumps)
        chars = statistics.median(ch for eps in runs("single", lv).values()
                                  for e in eps for ch in e["padded"])
        notes.append(f"\\draw[densely dashed, black!60] (axis cs:{lv / 1000},0) -- "
                     f"(axis cs:{lv / 1000},80) node[above, font=\\scriptsize, text=black!75] "
                     f"{{target {LEVEL_SHORT[lv]}}};")
        notes.append(f"\\node[font=\\scriptsize, text=black!75, anchor=west] at "
                     f"(axis cs:{med / 1000 + 1.6:.1f},{max(p for _, p in pts) - 4:.1f}) "
                     f"{{measured {med / 1000:.1f}k}};")
        STATS.append(f"pad {lv}: median prompt growth after a padded read {med:.0f} tokens "
                     f"({med / lv:.2f}x nominal); median padding {chars:.0f} chars, "
                     f"{chars / med:.2f} chars per Qwen token; n jumps {len(jumps)}")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{FULL}, xmin=0, xmax=36, ymin=0, ymax=95, xtick={{0,4,...,36}},
  xlabel={{growth of the prompt after one padded read (thousand Qwen tokens)}},
  ylabel={{padded reads (\\%)}}, {STYLE}, clip=false]
{chr(10).join(plots)}
{chr(10).join(notes)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "pad_tokens", "Context load",
         "What a padded read costs in the model's own tokens: the growth of the single "
         "agent's prompt from the call before a padded read to the call after it. The "
         "padding is sized at four characters per token; Qwen's tokenizer packs the "
         "product records at about 2.2 characters per token, so a read adds about 1.8 "
         "times its nominal size.", tex)


# --- figures: trials and consistency ---------------------------------------------

def passk_axes(series, name: str, caption: str, out: Path) -> None:
    """Two panels, pass^k and pass@k against k; series = (label, colour, mark, runs)."""
    axes = []
    for i, (title, at_least) in enumerate([("pass\\textsuperscript{$k$}: solved in all $k$", False),
                                           ("pass@$k$: solved in at least one", True)]):
        plots = []
        for label, colour, mark, rs in series:
            pts = [(kk, pass_k(rs, kk, at_least)) for kk in range(1, len(rs) + 1)]
            plots.append(f"\\addplot[color={colour}, mark={mark}, line width=1.1pt, "
                         f"mark size=2pt] coordinates {{{coords(pts)}}};"
                         + (f"\n\\addlegendentry{{{label}}}" if i == 0 else ""))
        axes.append(f"""\\begin{{axis}}[{HALF}, {panel(i)}, xmin=0.8, xmax=3.2, xtick={{1,2,3}},
  ymin=0, ymax=100, xlabel={{$k$ (trials)}}, ylabel={{tasks (\\%)}}, title={{{title}}},
  {STYLE}, legend style={{at={{(1.19,1.2)}}, anchor=south}}]
{chr(10).join(plots)}
\\end{{axis}}""")
    save(out, name, "Trials", caption, picture(axes))


def fig_passk(out: Path) -> None:
    series = [(lname(lv), lcol(lv), "*", rs)
              for lv in LEVELS if len(rs := runs("single", lv)) >= 2]
    if series:
        p = {lab: (pass_k(rs, 1), pass_k(rs, len(rs))) for lab, _, _, rs in series}
        passk_axes(series, "pass_k",
                   "Consistency of the single agent over trials (retail, LangGraph). "
                   "pass\\textsuperscript{$k$} is the chance that $k$ independent trials "
                   "of a task all succeed, the \\taubench\\ reliability measure; pass@$k$ "
                   "that at least one does. "
                   + "; ".join(f"{lab}: pass\\textsuperscript{{1}} {a:.1f}\\%, "
                               f"pass\\textsuperscript{{3}} {b:.1f}\\%" for lab, (a, b) in p.items())
                   + ".", out)
    arms = [(ARMS[a][0], col(a), ARMS[a][2], rs) for a in ARMS
            if len(rs := runs(a, 0)) >= 2]
    if len(arms) >= 2:
        passk_axes(arms, "pass_k_arms",
                   "pass\\textsuperscript{$k$} and pass@$k$ by arm without padding "
                   "(retail, LangGraph).", out)


def fig_solve_counts(out: Path) -> None:
    levels = [lv for lv in LEVELS if len(runs("single", lv)) == 3]
    if not levels:
        return
    plots = []
    for lv in levels:
        c = collections.Counter()
        for eps in runs("single", lv).values():
            c.update(e["task"] for e in eps if e["solved"])
        hist = collections.Counter(c[t] for t in range(N_TASKS["retail"]))
        plots.append(f"\\addplot[fill={lcol(lv)}, draw=none, area legend] coordinates "
                     f"{{{coords((x, hist[x]) for x in range(4))}}};\n"
                     f"\\addlegendentry{{{lname(lv)}}}")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{HALF}, ybar, bar width=7pt, xmin=-0.5, xmax=3.5, xtick={{0,1,2,3}},
  ymin=0, xlabel={{trials solved (of 3)}}, ylabel={{tasks}}, {STYLE},
  legend style={{legend columns=1, at={{(1.03,0.5)}}, anchor=west}}]
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "solve_counts", "Trials",
         "Tasks by how many of the three trials the single agent solved. Most tasks are "
         "solved every time or never; the tasks in between are where trials disagree.", tex)


def task_grid(out: Path, name: str, rows: list[tuple[str, tuple[dict, ...]]],
              caption: str, colour: str = "armsingle") -> None:
    n = N_TASKS["retail"]
    total = collections.Counter()
    for _, eps in rows:
        total.update(e["task"] for e in eps if e["solved"])
    order = sorted(range(n), key=lambda t: (-total[t], t))
    paths = []
    for r, (_, eps) in enumerate(rows):
        y = len(rows) - 1 - r
        state = {e["task"]: ("s" if e["solved"] else "o" if e["overflow"] else "f") for e in eps}
        seq = [state.get(t, "m") for t in order]
        start = 0
        for i in range(1, n + 1):
            if i == n or seq[i] != seq[start]:
                fill = {"s": colour, "f": "black!10", "o": "black!62", "m": "white"}[seq[start]]
                paths.append(rect(start, i, y + 0.06, y + 0.94, f"fill={fill}"))
                start = i
    yt = ",".join(str(len(rows) - 1 - r + 0.5) for r in range(len(rows)))
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=11.4cm, height={0.36 * len(rows) + 0.2:.2f}cm, scale only axis, xmin=0,
  xmax={n}, ymin=0, ymax={len(rows)}, axis line style={{draw=none}}, tick style={{draw=none}},
  ytick={{{yt}}}, yticklabels={{{tl(lab for lab, _ in rows)}}}, xtick=\\empty,
  y tick label style={{font=\\scriptsize}}, xlabel={{the {n} tasks, most often solved first}},
  label style={{font=\\footnotesize}},
  legend style={{font=\\footnotesize, draw=none, fill=none, at={{(0.5,1.02)}}, anchor=south,
    legend columns=-1, /tikz/every even column/.append style={{column sep=0.8em}}}}]
\\addlegendimage{{area legend, fill={colour}, draw=none}}\\addlegendentry{{solved}}
\\addlegendimage{{area legend, fill=black!10, draw=none}}\\addlegendentry{{failed}}
\\addlegendimage{{area legend, fill=black!62, draw=none}}\\addlegendentry{{context overflow}}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, name, "Trials", caption, tex)


def fig_task_grids(out: Path) -> None:
    rows = [(f"{LEVEL_SHORT[lv]} $\\cdot$ t{t}", eps) for lv in LEVELS
            for t, eps in runs("single", lv).items()]
    if rows:
        task_grid(out, "task_grid", rows,
                  "Every single-agent episode, one column per task and one row per padding "
                  "level and trial (retail, LangGraph). Columns are sorted by how often the "
                  "task was solved over all rows. At 16\\,000 overflow takes out the same "
                  "block of read-heavy tasks in every trial.")
    rows = [(f"{ARMS[a][0]} $\\cdot$ t{t}", eps) for a in ARMS
            for t, eps in runs(a, 0).items()]
    if len({lab.split(' ')[0] for lab, _ in rows}) >= 2:
        task_grid(out, "task_grid_arms", rows,
                  "Every episode without padding, one row per arm and trial (retail, "
                  "LangGraph), tasks sorted by how often they were solved. Rows of the "
                  "same arm show trial noise; differences between arms show which tasks "
                  "an architecture wins or loses.")


def fig_flips(out: Path) -> None:
    r0 = runs("single", 0)
    if len(r0) < 2:
        return
    rows = [(f"t{i} vs t{j}, no padding", flips(r0[i], r0[j]))
            for i in r0 for j in r0 if i < j]
    for lv in (8000, 16000):
        rl = runs("single", lv)
        rows += [(f"0 $\\rightarrow$ {LEVEL_SHORT[lv]}, t{t}", flips(r0[t], rl[t]))
                 for t in rl if t in r0]
    paths = []
    n = len(rows)
    for r, (label, (lost, gained, p)) in enumerate(rows):
        y = n - 1 - r
        paths += [rect(-lost, 0, y + 0.18, y + 0.82, "fill=lost, draw=none"),
                  rect(0, gained, y + 0.18, y + 0.82, "fill=gained, draw=none"),
                  f"\\node[font=\\scriptsize, anchor=east, text=black!75] at (axis cs:{-lost - 0.6},{y + 0.5}) {{{lost}}};",
                  f"\\node[font=\\scriptsize, anchor=west, text=black!75] at (axis cs:{gained + 0.6},{y + 0.5}) "
                  f"{{{gained}\\quad {fmt_p(p)}}};"]
        STATS.append(f"flips {label}: lost {lost} gained {gained} McNemar p={p:.3g}")
    xmax = max(max(lo, g) for _, (lo, g, _) in rows) + 14
    yt = ",".join(str(n - 1 - r + 0.5) for r in range(n))
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=8.4cm, height={0.42 * n:.2f}cm, scale only axis, xmin=-{xmax}, xmax={xmax},
  ymin=0, ymax={n}, ytick={{{yt}}}, yticklabels={{{tl(lab for lab, _ in rows)}}},
  axis y line*=left, y axis line style={{draw=none}}, ytick style={{draw=none}},
  axis x line*=bottom, xlabel={{tasks that changed outcome}},
  xticklabel={{\\pgfmathparse{{abs(\\tick)}}\\pgfmathprintnumber{{\\pgfmathresult}}}},
  tick label style={{font=\\footnotesize}}, label style={{font=\\footnotesize}},
  y tick label style={{font=\\scriptsize}}, xmajorgrids, grid style={{black!10}}, clip=false,
  legend style={{font=\\footnotesize, draw=none, fill=none, at={{(0.5,1.02)}}, anchor=south,
    legend columns=-1, /tikz/every even column/.append style={{column sep=0.8em}}}}]
\\addlegendimage{{area legend, fill=lost, draw=none}}\\addlegendentry{{solved only in the first}}
\\addlegendimage{{area legend, fill=gained, draw=none}}\\addlegendentry{{solved only in the second}}
{chr(10).join(paths)}
\\draw[black!50] (axis cs:0,0) -- (axis cs:0,{n});
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "flips", "Trials",
         "Paired task-level changes of the single agent. The top rows compare two trials "
         "at the same setting and so show run-to-run noise; the rows below compare no "
         "padding with padding in the same trial. $p$ is the exact McNemar test on the "
         "discordant tasks. At 8\\,000 the changes are the size of trial noise; at "
         "16\\,000 they run one way.", tex)


# --- figures: cost and time -----------------------------------------------------

def grouped_bars(out: Path, name: str, section: str, caption: str, panels,
                 extra: str = "") -> None:
    """Bars by padding level with one series per arm; panels = [(ylabel, fn)]
    where fn(episodes) -> (value, half-width of the 95% interval or None)."""
    cs = cells()
    if not cs:
        return
    arms = list(dict.fromkeys(a for a, _, _ in cs))
    axes = []
    for i, (ylabel, fn) in enumerate(panels):
        plots = []
        for a in arms:
            pts = []
            for lv in LEVELS:
                rs = runs(a, lv)
                if rs:
                    v, h = fn(pooled(rs))
                    pts.append(f"({LEVELS.index(lv)},{v:.4g})" + (f" +- (0,{h:.3g})" if h else ""))
            plots.append(f"\\addplot[fill={col(a)}, draw=none, area legend, error bars/.cd, "
                         f"y dir=both, y explicit, error bar style={{black!70}}] "
                         f"coordinates {{{' '.join(pts)}}};"
                         + (f"\n\\addlegendentry{{{ARMS[a][0]}}}" if i == 0 and len(arms) > 1 else ""))
        size = FULL if len(panels) == 1 else HALF
        leg = MID_LEGEND if len(panels) > 1 else "legend style={}"
        axes.append(f"""\\begin{{axis}}[{size}, {panel(i)}, ybar, bar width={max(3, 14 // len(arms))}pt,
  ymin=0, {level_axis()}, ylabel={{{ylabel}}}, {STYLE}, {leg}{extra}]
{chr(10).join(plots)}
\\end{{axis}}""")
    save(out, name, section, caption, picture(axes))


def fig_cost(out: Path) -> None:
    grouped_bars(out, "tokens_episode", "Cost and time",
                 "Tokens per episode (mean, 95\\% interval), finished trials pooled. "
                 "Prompt tokens are re-sent on every call, so they grow with both the "
                 "padding and the number of calls; at 16\\,000 overflowed episodes stop "
                 "early and the mean falls. Completion tokens include the model's thinking.",
                 [("prompt tokens (thousands)", lambda eps: mean_ci([e["prompt"] / 1000 for e in eps])),
                  ("completion tokens (thousands)", lambda eps: mean_ci([e["completion"] / 1000 for e in eps]))])

    def per_success(eps):
        s = sum(e["solved"] for e in eps)
        return (sum(e["cost"] for e in eps) / s if s else 0.0), None
    grouped_bars(out, "cost_episode", "Cost and time",
                 "Dollar cost per episode and per solved task at the placeholder price "
                 "(\\$0.15 per million input and \\$0.60 per million output tokens; no "
                 "cache discount, as vLLM reports none). Cost per solved task charges the "
                 "failed episodes to the successes.",
                 [("\\$ per episode", lambda eps: mean_ci([e["cost"] for e in eps])),
                  ("\\$ per solved task", per_success)],
                 extra=", scaled y ticks=false, yticklabel style={/pgf/number format/.cd, fixed, precision=3}")


def interval_fig(out: Path, name: str, caption: str, panels, section="Cost and time") -> None:
    """Median (marker), interquartile range (thick) and 10th-90th percentile
    (thin) per cell; panels = [(ylabel, fn(episode) -> value)]."""
    cs = cells()
    if not cs:
        return
    arms = list(dict.fromkeys(a for a, _, _ in cs))
    m = len(arms)
    axes = []
    for i, (ylabel, fn) in enumerate(panels):
        marks, paths, top = [], [], 0.0
        for a, lv, rs in cs:
            vals = [fn(e) for e in pooled(rs)]
            x = LEVELS.index(lv) + (arms.index(a) - (m - 1) / 2) * 0.18
            p10, p25, p50, p75, p90 = (q(vals, p) for p in (0.1, 0.25, 0.5, 0.75, 0.9))
            top = max(top, p90)
            paths += [f"\\draw[{col(a)}, line width=0.6pt] (axis cs:{x:.3f},{p10:.4g}) -- (axis cs:{x:.3f},{p90:.4g});",
                      f"\\draw[{col(a)}, line width=3pt] (axis cs:{x:.3f},{p25:.4g}) -- (axis cs:{x:.3f},{p75:.4g});"]
            marks.append((a, x, p50))
        plots = [f"\\addplot[only marks, mark={ARMS[a][2]}, mark size=2pt, color={col(a)}, "
                 f"mark options={{draw=white, line width=0.5pt}}] coordinates {{{coords((x, y) for b, x, y in marks if b == a)}}};"
                 + (f"\n\\addlegendentry{{{ARMS[a][0]}}}" if i == 0 and m > 1 else "")
                 for a in arms]
        size = FULL if len(panels) == 1 else HALF
        leg = MID_LEGEND if len(panels) > 1 else "legend style={}"
        axes.append(f"""\\begin{{axis}}[{size}, {panel(i)}, ymin=0, ymax={top * 1.08:.4g},
  {level_axis()}, ylabel={{{ylabel}}}, {STYLE}, {leg}]
{chr(10).join(paths)}
{chr(10).join(plots)}
\\end{{axis}}""")
    save(out, name, section, caption, picture(axes))


def fig_time(out: Path) -> None:
    interval_fig(out, "wall_time",
                 "Wall-clock time per episode: median (marker), interquartile range "
                 "(thick) and 10th to 90th percentile (thin), finished trials pooled. "
                 "Episodes run eight at a time against one vLLM server, so the times "
                 "include queueing behind the other seven.",
                 [("seconds per episode", lambda e: e["wall"])])
    interval_fig(out, "calls_episode",
                 "Model calls and tool calls per episode (median, interquartile range, "
                 "10th to 90th percentile). Overflowed episodes end early and pull the "
                 "16\\,000 distributions down.",
                 [("model calls", lambda e: e["calls"]),
                  ("tool calls", lambda e: e["tool_calls"])])


def fig_latency(out: Path) -> None:
    """Seconds per call against the prompt for the single agent, with the least-
    squares fit seconds ~ completion + prompt + new prompt tokens (the fit of
    thesis_details.py, section L) drawn at each bin's median call. Calls at the
    output cap are left out, as in the fit. stats.txt also gets the fit with the
    completion held at its overall median: what the prompt alone adds."""
    import numpy as np

    calls = [c for lv in LEVELS for eps in runs("single", lv).values()
             for e in eps for c in e["lat"] if c[1] < MAX_OUT - 1]
    if not calls:
        return
    x = np.column_stack([np.ones(len(calls)), [c[1] for c in calls], [c[0] for c in calls],
                         [c[3] for c in calls]])
    y = np.array([c[2] for c in calls])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r2 = 1 - ((y - x @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    fit = lambda comp, prompt, new: beta @ [1, comp, prompt, new]  # noqa: E731
    STATS.append(f"latency fit, single agent, {len(calls)} calls below the output cap: "
                 f"{beta[0]:.2f}s + {1000 * beta[1]:.2f}s per 1000 completion + "
                 f"{10_000 * beta[2]:.2f}s per 10k prompt + {10_000 * beta[3]:.2f}s per 10k "
                 f"new prompt tokens, R^2 {r2:.2f}")
    by = collections.defaultdict(list)
    for c in calls:
        by[min(11, c[0] // 10_000)].append(c)
    bins = [b for b in sorted(by) if len(by[b]) >= 20]
    comp_all = statistics.median(c[1] for c in calls)

    pts = []
    for b in bins:
        vals = [c[2] for c in by[b]]
        p25, p50, p75 = q(vals, 0.25), statistics.median(vals), q(vals, 0.75)
        pts.append(f"({b * 10 + 5},{p50:.4g}) += (0,{p75 - p50:.4g}) -= (0,{p50 - p25:.4g})")

    # the fit at each bin's median call: its median completion and new prompt
    # tokens, and the bin's middle prompt
    model = coords((b * 10 + 5, fit(statistics.median(c[1] for c in by[b]), (b * 10 + 5) * 1000,
                                    statistics.median(c[3] for c in by[b]))) for b in bins)

    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=6.4cm, height=4.2cm, xmin=0, xmax=120, ymin=0,
  xtick={{0,20,...,120}}, xlabel={{prompt (thousand tokens)}}, ylabel={{seconds per call}}, {STYLE},
  legend style={{legend columns=1, at={{(1.04,0.5)}}, anchor=west}}]
\\addplot[color=armsingle, mark=*, mark size=1.8pt, line width=1.1pt, error bars/.cd, y dir=both,
  y explicit, error bar style={{line width=0.6pt}}] coordinates {{{' '.join(pts)}}};
\\addlegendentry{{observed (median, quartiles)}}
\\addplot[black!70, densely dashed, line width=0.9pt] coordinates {{{model}}};
\\addlegendentry{{least-squares fit}}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    held = [fit(comp_all, (b * 10 + 5) * 1000, statistics.median(c[3] for c in by[b])) for b in bins]
    STATS.append(f"latency fit with the completion held at its median ({comp_all:.0f} tokens): "
                 f"{held[0]:.1f}s in the lowest prompt bin, {max(held):.1f}s in the highest; "
                 f"observed medians {statistics.median(c[2] for c in by[bins[0]]):.1f}s and "
                 f"{max(statistics.median(c[2] for c in by[b]) for b in bins):.1f}s")
    save(out, "latency_context", "Cost and time",
         "Per-call latency against the size of the prompt, every single-agent call at every "
         "padding level below the output cap (median and interquartile range per 10k-token "
         f"bin). Dashed: the least-squares fit on {len(calls):,} calls "
         f"({1000 * beta[1]:.1f}\\,s per 1000 completion tokens, {10_000 * beta[2]:.2f}\\,s per "
         f"10k prompt tokens, {10_000 * beta[3]:.2f}\\,s per 10k new prompt tokens; "
         f"$R^2={r2:.2f}$), evaluated at each bin's median call.", tex)


# --- figures: failures ----------------------------------------------------------

def failure_dots(out: Path, name: str, series, caption: str) -> None:
    classes = collections.Counter()
    for *_, eps in series:
        classes.update(e["cls"] for e in eps if e["cls"] != "solved")
    order = [c for c, _ in classes.most_common()]
    order.reverse()                     # pgfplots puts the first y at the bottom
    plots = []
    for i, (label, colour, mark, eps) in enumerate(series):
        dy = (i - (len(series) - 1) / 2) * 0.16
        cnt = collections.Counter(e["cls"] for e in eps)
        pts = [(100 * cnt[c] / len(eps), y + dy) for y, c in enumerate(order)]
        plots.append(f"\\addplot[only marks, mark={mark}, mark size=2pt, color={colour}] "
                     f"coordinates {{{coords(pts)}}};\n\\addlegendentry{{{label}}}")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=8.4cm, height={0.42 * len(order) + 0.3:.2f}cm, xmin=0,
  ymin=-0.6, ymax={len(order) - 0.4}, ytick={{0,...,{len(order) - 1}}},
  yticklabels={{{tl(CLASS_LABEL.get(c, c.replace('_', ' ')) for c in order)}}},
  xlabel={{episodes (\\%)}}, {STYLE.replace('ymajorgrids', 'xmajorgrids, ymajorgrids')},
  y tick label style={{font=\\scriptsize}}]
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, name, "Failures", caption, tex)


def fig_failures(out: Path) -> None:
    series = [(lname(lv), lcol(lv), "*", pooled(rs))
              for lv in LEVELS if (rs := runs("single", lv))]
    if series:
        failure_dots(out, "failure_classes", series,
                     "Why single-agent episodes failed, as a share of all episodes at each "
                     "padding level (finished trials pooled). Each failed episode gets one "
                     "class from comparing its database writes with the reference solution "
                     "(\\cref{sec:metrics}). Padding adds overflow and leaves the other "
                     "classes about where they were.")
    arms = [(ARMS[a][0], col(a), ARMS[a][2], pooled(rs)) for a in ARMS if (rs := runs(a, 0))]
    if len(arms) >= 2:
        failure_dots(out, "failure_classes_arms", arms,
                     "Failure classes by arm without padding (retail, LangGraph), as a "
                     "share of all episodes.")


def termination_bars(rows: list[tuple[str, list[dict]] | None]) -> str:
    """One stacked bar per row of how its episodes ended; None leaves a gap."""
    styles = {"user_stop": "fill=black!68", "terminal_tool": "fill=black!30",
              "context_overflow": "pattern=north east lines, pattern color=black!70",
              "other": "fill=black!8"}
    paths, ticks = [], []
    n = len(rows)
    for r, row in enumerate(rows):
        if row is None:
            continue
        label, eps = row
        y = n - 1 - r
        ticks.append((y + 0.5, label))
        c = collections.Counter(e["term"] if e["term"] in TERM_LABEL else "other" for e in eps)
        x = 0.0
        for key in styles:
            w = 100 * c[key] / len(eps)
            if w:
                paths.append(rect(x, x + w, y + 0.15, y + 0.85, styles[key] + ", draw=white"))
                if w >= 8:
                    ink = "white" if key == "user_stop" else "black"
                    bg = ", fill=white, inner sep=1pt" if key == "context_overflow" else ""
                    paths.append(f"\\node[font=\\scriptsize, text={ink}{bg}] at "
                                 f"(axis cs:{x + w / 2:.2f},{y + 0.5}) {{{w:.0f}}};")
            x += w
    ticks.reverse()
    legend = "\n".join(f"\\addlegendimage{{area legend, {styles[key]}, draw=black!40}}"
                       f"\\addlegendentry{{{TERM_LABEL.get(key, 'turn or time limit, error')}}}"
                       for key in styles)
    return f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=10cm, height={0.45 * n + 0.2:.2f}cm, scale only axis, xmin=0, xmax=100,
  ymin=0, ymax={n}, ytick={{{','.join(f'{y:g}' for y, _ in ticks)}}},
  yticklabels={{{tl(lab for _, lab in ticks)}}},
  axis y line*=left, y axis line style={{draw=none}}, ytick style={{draw=none}},
  axis x line*=bottom, xlabel={{episodes (\\%)}}, tick label style={{font=\\footnotesize}},
  label style={{font=\\footnotesize}}, y tick label style={{font=\\scriptsize}},
  legend style={{font=\\scriptsize, draw=none, fill=none, at={{(0.5,1.03)}}, anchor=south,
    legend columns=-1, /tikz/every even column/.append style={{column sep=0.6em}}}}]
{legend}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""


def fig_termination(out: Path) -> None:
    how = ("the simulated customer ended the conversation, the agent transferred to a "
           "human (a terminal tool in \\taubench), the next prompt would not fit the "
           "window, or a turn limit, time limit or error stopped it")
    # by arm and domain without padding, the comparison the results section draws
    by_domain = [[(f"{ARMS[a][0]}, {dom}", pooled(rs)) for a, _, rs in cells(levels=(0,), domain=dom)]
                 for dom in N_TASKS]
    if all(by_domain):
        save(out, "termination", "Failures",
             f"How episodes ended without padding, by arm and domain (LangGraph): {how}.",
             termination_bars(by_domain[0] + [None] + by_domain[1]))
    # every LangGraph retail cell: how padding changes the endings
    cs = cells()
    if not cs:
        return
    many = len({a for a, _, _ in cs}) > 1
    save(out, "termination_load", "Failures",
         f"How episodes ended in every retail LangGraph cell: {how}.",
         termination_bars([(f"{ARMS[a][0]}, {LEVEL_SHORT[lv]}" if many else lname(lv), pooled(rs))
                           for a, lv, rs in cs]))


# --- figures: architectures -----------------------------------------------------

def frontier(out: Path, name: str, xlabel: str, xfn, caption: str) -> None:
    """One panel per padding level: padding is a condition, not a design choice,
    so each level has its own frontier over the arms."""
    cs = cells()
    if not cs:
        return
    levels = list(dict.fromkeys(lv for _, lv, _ in sorted(cs, key=lambda c: c[1])))
    arms = list(dict.fromkeys(a for a, _, _ in cs))
    rates = {(a, lv): cell_rate(a, lv) for a, lv, _ in cs}
    ymin = max(0, 10 * math.floor((min(lo for _, lo, _ in rates.values()) - 3) / 10))
    ymax = min(100, 10 * math.ceil((max(hi for _, _, hi in rates.values()) + 3) / 10))
    axes = []
    for i, lv in enumerate(levels):
        pts = [(statistics.fmean(xfn(e) for e in pooled(rs)), *rates[(a, lv)], a)
               for a, at, rs in cs if at == lv]
        best, front = -1.0, []
        for x, r, *_ in sorted(pts):
            if r > best:
                front.append((x, r))
                best = r
        plots = [f"\\addplot[const plot, densely dashed, black!40, forget plot] "
                 f"coordinates {{{coords(front)}}};"]
        # an arm off the frontier (another arm at this level is cheaper and at
        # least as good) is drawn hollow
        plots += [f"\\addplot[only marks, color={col(a)}, mark={ARMS[a][2]}, mark size=2.4pt, "
                  + ("" if (x, r) in front else "mark options={fill=white}, ")
                  + f"forget plot, error bars/.cd, y dir=both, y explicit, error bar style="
                  f"{{line width=0.6pt}}] coordinates {{({x:.4g},{r:.2f}) += (0,{hi - r:.2f}) "
                  f"-= (0,{r - lo:.2f})}};" for x, r, lo, hi, a in pts]
        if i == len(levels) // 2:              # one legend, centred over the panels
            plots += [f"\\addlegendimage{{only marks, color={col(a)}, mark={ARMS[a][2]}, "
                      f"mark size=2.4pt}}\\addlegendentry{{{ARMS[a][0]}}}" for a in arms]
        xs = [p[0] for p in pts]
        span = max(xs) - min(xs) or max(xs)
        place = ("name=f0" if i == 0 else
                 f"name=f{i}, at={{(f{i - 1}.south east)}}, anchor=south west, xshift=0.55cm")
        axes.append(f"""\\begin{{axis}}[{place}, width=3.3cm, height=4.2cm,
  xmin={max(0, min(xs) - 0.18 * span):.4g}, xmax={max(xs) + 0.18 * span:.4g},
  ymin={ymin}, ymax={ymax}, title={{{f'{lv // 1000}\\,000 padding' if lv else 'no padding'}}},
  {'ylabel={tasks solved (\\%)}' if i == 0 else 'yticklabels={}'},
  {f'xlabel={{{xlabel}}}' if i == len(levels) // 2 else 'xlabel={}'},
  max space between ticks=40, scaled x ticks=false,
  {STYLE.replace('ymajorgrids', 'xmajorgrids, ymajorgrids')},
  legend style={{at={{(0.5,1.16)}}}}]
{chr(10).join(plots)}
\\end{{axis}}""")
    save(out, name, "Architectures", caption, picture(axes))


def fig_frontiers(out: Path) -> None:
    frontier(out, "frontier_tokens", "tokens per episode (thousands)",
             lambda e: (e["prompt"] + e["completion"]) / 1000,
             "The cost-quality plane at each padding level (retail, LangGraph): every arm "
             "by success and mean tokens per episode, with 95\\% task-bootstrap intervals. "
             "The dashed staircase joins the arms that no other arm at the same level "
             "beats on both axes, and the arms off it are hollow; padding is a condition, "
             "not a choice, so each level has "
             "its own frontier, and the x scales differ. At 16\\,000 the single and handoff "
             "agents use fewer tokens only because their overflowed episodes stop early. "
             "Tokens are the price-free unit of cost; at the placeholder price, dollars "
             "follow them closely because input dominates.")
    frontier(out, "frontier_time", "seconds per episode",
             lambda e: e["wall"],
             "Success against mean wall-clock time per episode at each padding level, the "
             "latency view of the frontier (retail, LangGraph); arms off the frontier are "
             "hollow. Episodes run eight at a time against one server, so the times include "
             "queueing.")


def did_cell(a: str, lv: int) -> tuple[float, float, float, int] | None:
    """Difference in differences of arm a against single from 0 to lv, in
    points, with a paired bootstrap over tasks (sec:metrics)."""
    tr = [t for t in TRIALS if all(run(t, x, y) for x in ("single", a) for y in (0, lv))]
    if not tr:
        return None
    per: dict[int, list[float]] = collections.defaultdict(list)
    for t in tr:
        r = {(x, y): {e["task"]: e["solved"] for e in run(t, x, y)}
             for x in ("single", a) for y in (0, lv)}
        for task in r[("single", 0)]:
            per[task].append((r[(a, lv)][task] - r[(a, 0)][task])
                             - (r[("single", lv)][task] - r[("single", 0)][task]))
    m = [statistics.fmean(v) for v in per.values()]
    lo, hi = boot_ci(m)
    return 100 * statistics.fmean(m), 100 * lo, 100 * hi, len(tr)


def fig_did(out: Path) -> None:
    """The registered difference in differences (S2, S5), from no padding to
    8 000, where the single agent barely overflows. The 16 000 values are
    computed for stats.txt but not drawn: there the single agent's loss is its
    overflow, so they measure capacity, not degradation."""
    rows = [(a, lv, *d) for a in ARMS if a != "single" for lv in (8000, 16000)
            if (d := did_cell(a, lv))]
    for a, lv, d, lo, hi, n in rows:
        STATS.append(f"DiD {a} vs single, 0->{lv}: {d:+.1f} pts [{lo:+.1f}, {hi:+.1f}] over {n} trial(s)")
    rows = [r for r in rows if r[1] == 8000]
    if not rows:
        return
    n = len(rows)
    xmin = 5 * math.floor((min(r[3] for r in rows) - 1) / 5)
    xmax = 5 * math.ceil((max(r[4] for r in rows) + 1) / 5)
    plots = [f"\\addplot[only marks, color={col(a)}, mark={ARMS[a][2]}, mark size=2.4pt, "
             f"error bars/.cd, x dir=both, x explicit, error bar style={{line width=0.7pt}}] "
             f"coordinates {{({d:.2f},{n - 1 - i}) += ({hi - d:.2f},0) -= ({d - lo:.2f},0)}};"
             for i, (a, _, d, lo, hi, _) in enumerate(rows)]
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=5.6cm, height={0.55 * n:.2f}cm, scale only axis, xmin={xmin}, xmax={xmax},
  ymin=-0.6, ymax={n - 0.4}, ytick={{0,...,{n - 1}}},
  yticklabels={{{tl(ARMS[r[0]][0] for r in reversed(rows))}}},
  xlabel={{difference in differences, 0 to 8\\,000 (points)}},
  {STYLE.replace('ymajorgrids', 'xmajorgrids')}, ytick style={{draw=none}}]
\\draw[black!55] (axis cs:0,-0.6) -- (axis cs:0,{n - 0.4});
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "did", "Architectures",
         "Difference in differences against the single agent from no padding to 8\\,000: "
         "how much less (or more) an arm loses than the single agent when padding is "
         "added, in percentage points, with 95\\% paired task-bootstrap intervals. "
         "Positive means the arm holds up better under load; the supervisor's value is S2 "
         "and the trimming agent's S5. At 16\\,000 the single agent's loss is its overflow, "
         "so the values there (in stats.txt) are a capacity effect and are not drawn.", tex)


WORKER_ARMS = ("multi_homogeneous", "multi_fanout")
ROLE_ORDER = ("supervisor", "lookup", "transaction")


def fig_roles(out: Path) -> None:
    """The worker arms' largest prompt per role and episode: a bar to the median,
    a ring at the 90th percentile and a tick at the maximum, with the input
    budget once it is in reach. Worker instances of one role are pooled."""
    for lv in LEVELS:
        rows = []
        for a in WORKER_ARMS:
            rs = runs(a, lv)
            if not rs:
                continue
            per: dict[str, list[int]] = collections.defaultdict(list)
            for e in pooled(rs):
                for role, (_, _, peak) in e["roles"].items():
                    per[role].append(peak / 1000)
            for role in sorted(per, key=lambda r: (ROLE_ORDER.index(r) if r in ROLE_ORDER else 9, r)):
                v = per[role]
                rows.append((f"{ARMS[a][0]}: {role}", statistics.median(v), q(v, 0.9), max(v), a))
        if not rows:
            continue
        rows.reverse()                  # pgfplots puts the first y at the bottom
        budget = BUDGET / 1000
        show_budget = max(r[3] for r in rows) > 0.5 * budget
        xmax = 10 * math.ceil((budget if show_budget else max(r[3] for r in rows)) * 1.06 / 10)
        plots = []
        for i, (_, med, p90, mx, a) in enumerate(rows):
            plots.append(rect(0, med, i - 0.3, i + 0.3, f"fill={col(a)}, draw=none"))
            plots.append(f"\\draw[black!45] (axis cs:{med:.2f},{i}) -- (axis cs:{mx:.2f},{i});")
            plots.append(f"\\addplot[only marks, mark=o, mark size=1.9pt, black!75, forget plot] "
                         f"coordinates {{({p90:.2f},{i})}};")
            plots.append(f"\\addplot[only marks, mark=|, mark size=3pt, black!75, thick, forget plot] "
                         f"coordinates {{({mx:.2f},{i})}};")
            # the three values in a column to the right of the plot
            plots.append(f"\\node[font=\\scriptsize, anchor=west, text=black!75] at "
                         f"(axis cs:{xmax},{i}) {{\\;{med:.0f} / {p90:.0f} / {mx:.0f}k}};")
        legend = ["\\addlegendimage{area legend, fill=black!35, draw=none}\\addlegendentry{median}",
                  "\\addlegendimage{only marks, mark=o, mark size=1.9pt, black!75}"
                  "\\addlegendentry{90th percentile}",
                  "\\addlegendimage{only marks, mark=|, mark size=3pt, black!75, thick}"
                  "\\addlegendentry{maximum}"]
        if show_budget:
            plots.append(f"\\draw[densely dashed, black!60] (axis cs:{budget:.2f},-0.6) -- "
                         f"(axis cs:{budget:.2f},{len(rows) - 0.4});")
            legend.append("\\addlegendimage{densely dashed, black!60}\\addlegendentry{input budget}")
        tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=8cm, height={0.42 * len(rows) + 0.3:.2f}cm, scale only axis, xmin=0,
  xmax={xmax}, ymin=-0.6, ymax={len(rows) - 0.4}, clip=false,
  ytick={{{','.join(str(i) for i in range(len(rows)))}}},
  yticklabels={{{tl(r[0] for r in rows)}}},
  xlabel={{largest prompt per episode (thousand tokens)}},
  {STYLE.replace('ymajorgrids', 'xmajorgrids')}, y tick label style={{font=\\scriptsize}},
  ytick style={{draw=none}}]
{chr(10).join(legend)}
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
        save(out, f"role_peak_{lv}", "Architectures",
             f"Each role's largest prompt per episode in the two worker arms at "
             f"{LEVEL_SHORT[lv] if lv else 'no'} padding (retail, LangGraph): median (bar), "
             "90th percentile (ring) and maximum (tick), also printed as median / p90 / max. "
             "Worker instances of one role are pooled"
             + (f"; the dashed line is the input budget ({BUDGET:,} tokens)." if show_budget else "."),
             tex)


def fig_framework_domain(out: Path) -> None:
    for name, kw, base_lab, alt_lab in [
            ("framework", {"fw": "openai_sdk"}, "LangGraph", "Agents SDK"),
            ("domain", {"domain": "airline"}, "retail", "airline")]:
        rows = [(a, cell_rate(a, 0), cell_rate(a, 0, **kw)) for a in ARMS
                if runs(a, 0) and runs(a, 0, **kw)]
        if not rows:
            continue
        paths = []
        for i, (a, r0, r1) in enumerate(rows):
            for j, (r, lo, hi) in enumerate((r0, r1)):
                x0 = i + (j - 0.5) * 0.36 - 0.16
                style = (f"fill={col(a)}" if j == 0 else
                         f"pattern=north east lines, pattern color={col(a)}, draw={col(a)}")
                paths += [rect(x0, x0 + 0.32, 0, r, style),
                          f"\\draw[black!70] (axis cs:{x0 + 0.16:.3f},{lo:.2f}) -- (axis cs:{x0 + 0.16:.3f},{hi:.2f});"]
        tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[{HALF}, xmin=-0.6, xmax={len(rows) - 0.4}, ymin=0, ymax=100,
  xtick={{{','.join(str(i) for i in range(len(rows)))}}}, xticklabels={{{tl(ARMS[a][0] for a, _, _ in rows)}}},
  ylabel={{tasks solved (\\%)}}, {STYLE}]
\\addlegendimage{{area legend, fill=black!60}}\\addlegendentry{{{base_lab}}}
\\addlegendimage{{area legend, pattern=north east lines, pattern color=black!60, draw=black!60}}\\addlegendentry{{{alt_lab}}}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
        save(out, name, "Architectures",
             ("Success by arm in the two frameworks, retail, no padding (95\\% task-bootstrap "
              "intervals): does the framework change the comparison (RQ2)?" if name == "framework" else
              "Success by arm in the two domains, LangGraph, no padding (95\\% task-bootstrap "
              "intervals): does the retail picture carry over to airline?"), tex)


def fig_handoff_load(out: Path) -> None:
    """The handoff arm, the only one the plan pads in both frameworks, against
    the padding, with the single agent for reference."""
    series = [(a, fw) for a, fw in (("single", "langgraph"), ("multi_handoff", "langgraph"),
                                    ("multi_handoff", "openai_sdk"))
              if sum(1 for lv in LEVELS if runs(a, lv, fw)) >= 2]
    if sum(a == "multi_handoff" for a, _ in series) < 2:
        return
    plots, lows, highs = [], [], []
    for i, (a, fw) in enumerate(series):
        shift = (i - (len(series) - 1) / 2) * 0.1
        pts = []
        for j, lv in enumerate(LEVELS):
            if runs(a, lv, fw):
                r, lo, hi = cell_rate(a, lv, fw)
                lows.append(lo)
                highs.append(hi)
                pts.append(f"({j + shift:.3f},{r:.2f}) += (0,{hi - r:.2f}) -= (0,{r - lo:.2f})")
        style = ", densely dashed, mark options={solid, fill=white}" if fw == "openai_sdk" else ""
        plots.append(f"\\addplot[color={col(a)}, mark={ARMS[a][2]}, line width=1.1pt, "
                     f"mark size=2.2pt{style},\n  error bars/.cd, y dir=both, y explicit, "
                     f"error bar style={{line width=0.6pt, solid}}]\n  coordinates "
                     f"{{{' '.join(pts)}}};\n\\addlegendentry{{{ARMS[a][0]}, {FRAMEWORKS[fw]}}}")
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=6.2cm, height=4.2cm, {level_axis()},
  ymin={max(0, 10 * math.floor((min(lows) - 4) / 10))}, ymax={min(100, 10 * math.ceil((max(highs) + 4) / 10))},
  ylabel={{tasks solved (\\%)}}, {STYLE}, legend style={{legend columns=1, at={{(1.03,0.5)}}, anchor=west}}]
{chr(10).join(plots)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    save(out, "handoff_load", "Architectures",
         "The handoff arm against the padding in both frameworks, with the single agent "
         "(retail; points pool the finished trials, bars are 95\\% task-bootstrap "
         "intervals). Under load the handoff arm follows the single agent in both "
         "frameworks: level to 8\\,000, then about half its episodes lost to overflow "
         "at 16\\,000.", tex)


RUN_RE = re.compile(r"thesis_t(\d)_(?:(airline)_)?test_(langgraph|openai_sdk)_(.+?)(?:_pad(\d+))?$")
PAUSE = 1800    # seconds without a model call that split a run: a window ended


def fig_timeline(out: Path) -> None:
    """One row per cell and a bar per trial; a run that a window's end paused is
    drawn in pieces, and the pause is not counted as serving time."""
    rows: dict[str, list] = {}
    n_runs = n_split = 0
    for d in sorted(RESULTS.glob("thesis_t*")):
        p, m = d / "episodes.jsonl", RUN_RE.match(d.name)
        if not p.is_file() or not m or m[4] not in ARMS:
            continue
        ts = sorted(c["ts"] for line in p.open() if line.strip()
                    for c in json.loads(line).get("calls") or [])
        if not ts:
            continue
        segs, start = [], ts[0]
        for a, b in zip(ts, ts[1:]):
            if b - a > PAUSE:
                segs.append((start, a))
                start = b
        segs.append((start, ts[-1]))
        n_runs, n_split = n_runs + 1, n_split + (len(segs) > 1)
        _, dom, fw, arch, lv = m.groups()
        where = ", ".join(x for x in ("SDK" if fw == "openai_sdk" else "", dom or "") if x)
        label = f"{ARMS[arch][0]}{f' ({where})' if where else ''}, {LEVEL_SHORT[int(lv or 0)]}"
        rows.setdefault(label, [arch, []])[1].extend(segs)
    if not rows:
        return
    order = sorted(rows.items(), key=lambda kv: min(s for s, _ in kv[1][1]))
    t0 = min(s for _, (_, segs) in order for s, _ in segs)
    end = max(e for _, (_, segs) in order for _, e in segs)
    n = len(order)
    paths = [rect((s - t0) / 3600, (e - t0) / 3600, n - 1 - i + 0.2, n - 1 - i + 0.8,
                  f"fill={col(arch)}, draw=none")
             for i, (_, (arch, segs)) in enumerate(order) for s, e in segs]
    hours = sum(e - s for _, (_, segs) in order for s, e in segs) / 3600
    yt = ",".join(str(n - 1 - i + 0.5) for i in range(n))
    legend = "\n".join(f"\\addlegendimage{{area legend, fill={col(a)}, draw=none}}"
                       f"\\addlegendentry{{{ARMS[a][0]}}}" for a in ARMS
                       if any(arch == a for _, (arch, _) in order))
    tex = f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=10cm, height={0.32 * n + 0.2:.2f}cm, scale only axis, xmin=0,
  xmax={(end - t0) / 3600 * 1.02:.3g}, ymin=0, ymax={n}, ytick={{{yt}}},
  yticklabels={{{tl(lab for lab, _ in order)}}}, y tick label style={{font=\\scriptsize}},
  xlabel={{hours since the first run started ({datetime.fromtimestamp(t0):%d %b %H:%M})}},
  {STYLE.replace('ymajorgrids', 'xmajorgrids')}]
{legend}
{chr(10).join(paths)}
\\end{{axis}}
\\end{{tikzpicture}}
"""
    STATS.append(f"timeline: {n_runs} runs in {n} cells, {hours:.1f} h of serving, "
                 f"{4 * hours:.0f} GPU-hours on 4 A100s; {n_split} run(s) paused between windows")
    paused = (f" The {'run' if n_split == 1 else f'{n_split} runs'} that a window's end "
              f"paused {'is' if n_split == 1 else 'are'} split at the pause." if n_split else "")
    save(out, "timeline", "Appendix",
         f"When each thesis run executed: one row per cell and a bar per trial, from its "
         f"first model call to its last ({n_runs} runs, {hours:.1f} hours of serving on "
         f"four A100s, about {4 * hours:.0f} GPU-hours). Gaps are the scheduler's daytime "
         f"pauses.{paused} Unfinished runs are included.", tex)


# --- tables ---------------------------------------------------------------------

def tables(out: Path) -> None:
    lines = []
    for fw in FRAMEWORKS:
        for dom in N_TASKS:
            for a, lv, rs in cells(fw=fw, domain=dom):
                eps = pooled(rs)
                r, lo, hi = cell_rate(a, lv, fw, dom)
                p3 = f"{pass_k(rs, 3):.1f}" if len(rs) == 3 else "--"
                lines.append(
                    f"{ARMS[a][0]} & {FRAMEWORKS[fw]} & {dom} & {LEVEL_SHORT[lv]} & {len(rs)} & "
                    f"{r:.1f} [{lo:.0f}, {hi:.0f}] & {p3} & {pct(eps, lambda e: e['overflow']):.0f} & "
                    f"{statistics.fmean(e['prompt'] + e['completion'] for e in eps) / 1000:.0f} & "
                    f"{statistics.fmean(e['cost'] for e in eps):.3f} & "
                    f"{statistics.fmean(e['wall'] for e in eps):.0f} \\\\")
    if lines:
        # a two-line header, so the headings do not set the column widths
        (out / "tab_cells.tex").write_text(
            "% generated by scripts/tools/thesis_figures.py\n"
            "\\begin{tabular}{@{}lllrr r r r r r r@{}}\n\\toprule\n"
            " & & & & & Success \\% & & Overfl. & Tok./ep. & & \\\\\n"
            "Arm & Framework & Domain & Pad & $n$ & [95\\% CI] & "
            "pass\\textsuperscript{3} & \\% & (k) & \\$/ep. & s/ep. \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
        FIGS.append(("tab_cells", "Tables",
                     "Every finished cell: trials ($n$), success pooled over them as per-task "
                     "means with a 95\\% task-bootstrap interval, pass\\textsuperscript{3} "
                     "(three trials only), share of overflowed episodes, and means per episode "
                     "of tokens, dollars at the placeholder price, and wall-clock seconds."))
    rows = []
    for lv in LEVELS:
        rs = runs("single", lv)
        if not rs:
            continue
        eps = pooled(rs)
        fit = [e for e in eps if not e["overflow"]]
        per = " / ".join(f"{trial_rate(x):.1f}" for x in rs.values())
        rows.append(f"{lname(lv)} & {per} & {cell_rate('single', lv)[0]:.1f} & "
                    f"{pct(eps, lambda e: e['overflow']):.1f} & "
                    f"{pct(fit, lambda e: e['solved']):.1f} & "
                    f"{statistics.median(e['peak'] for e in eps) / 1000:.1f} & "
                    f"{statistics.fmean(e['reads'] for e in eps):.1f} \\\\")
    if rows:
        (out / "tab_load.tex").write_text(
            "% generated by scripts/tools/thesis_figures.py\n"
            "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
            "Padding & By trial (\\%) & Pooled & Overflow & Solved if fit & "
            "Median peak (k) & Reads/ep. \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")
        FIGS.append(("tab_load", "Tables",
                     "The single agent under load (retail, LangGraph): success per trial "
                     "and pooled, the share of episodes that overflowed, success among the "
                     "episodes that did not, the median largest prompt in thousands of "
                     "tokens, and reads of padded tools per episode. This is the S1 "
                     "manipulation check."))


# --- stats and catalogue --------------------------------------------------------

def stats() -> None:
    head = []
    for fw in FRAMEWORKS:
        for dom in N_TASKS:
            for a, lv, rs in cells(fw=fw, domain=dom):
                eps = pooled(rs)
                fit = [e for e in eps if not e["overflow"]]
                r, lo, hi = cell_rate(a, lv, fw, dom)
                per = ", ".join(f"t{t} {trial_rate(x):.1f}" for t, x in rs.items())
                head.append(
                    f"{a} {fw} {dom} pad{lv}: {len(rs)} trial(s) [{per}] pooled {r:.1f} "
                    f"[{lo:.1f}, {hi:.1f}]; overflow {pct(eps, lambda e: e['overflow']):.1f}%; "
                    f"success if fit {pct(fit, lambda e: e['solved']):.1f}% (n={len(fit)}); "
                    f"median peak {statistics.median(e['peak'] for e in eps):.0f}; "
                    f"tokens/ep {statistics.fmean(e['prompt'] + e['completion'] for e in eps):.0f}; "
                    f"$/ep {statistics.fmean(e['cost'] for e in eps):.4f}; "
                    f"wall/ep {statistics.fmean(e['wall'] for e in eps):.0f}s"
                    + ("; pass^1..3 " + "/".join(f"{pass_k(rs, kk):.1f}" for kk in (1, 2, 3))
                       + f" pass@3 {pass_k(rs, 3, True):.1f}" if len(rs) == 3 else ""))
    # pooled comparisons on the same tasks (Wilcoxon on per-task means)
    for a, lv, rs in cells():
        for b, lv2 in ([("single", lv)] if a != "single" else []) + \
                      ([(a, 0)] if lv and runs(a, 0) else []):
            if rb := runs(b, lv2):
                head += compare(f"{a}@{lv}", rs, f"{b}@{lv2}", rb)
    # S4 and the handoff arm against the supervisor at every level; the amendment
    # reads every multi-agent arm against trimming at 16 000
    pairs = [(a, "multi_homogeneous", lv) for lv in LEVELS
             for a in ("multi_fanout", "multi_handoff")]
    pairs += [(a, "single_compact", 16000) for a in MULTI]
    for a, b, lv in pairs:
        if (ra := runs(a, lv)) and (rb := runs(b, lv)):
            head += compare(f"{a}@{lv}", ra, f"{b}@{lv}", rb)
    # framework (RQ2) and domain: the same arm in LangGraph, the single agent and
    # no padding in the same framework or domain, and for the framework the
    # interaction (the arm's gap to the single agent in the SDK less in LangGraph)
    for fw, dom, tag in (("openai_sdk", "retail", "sdk"), ("langgraph", "airline", "airline")):
        for a, lv, rs in cells(fw=fw, domain=dom):
            if dom == "retail" and (rb := runs(a, lv)):
                head += compare(f"{a}@{lv} {tag}", rs, f"{a}@{lv}", rb)
            if a != "single" and (rb := runs("single", lv, fw, dom)):
                head += compare(f"{a}@{lv} {tag}", rs, f"single@{lv} {tag}", rb)
            if lv and (rb := runs(a, 0, fw, dom)):
                head += compare(f"{a}@{lv} {tag}", rs, f"{a}@0 {tag}", rb)
            cs4 = [rs, runs("single", lv), runs("single", lv, fw), runs(a, lv)]
            if dom == "retail" and a != "single" and all(cs4):
                d, lo, hi = interaction(cs4[:2], cs4[2:])
                head.append(f"framework x arm {a}@{lv}: (sdk {a} - sdk single) - "
                            f"(langgraph {a} - langgraph single) = {d:+.1f} pts "
                            f"[{lo:+.1f}, {hi:+.1f}]")
    # the capacity check for every other arm that overflows
    for fw in FRAMEWORKS:
        for a, lv, rs in cells(levels=(8000, 16000), fw=fw):
            if (a, fw) != ("single", "langgraph") and any(e["overflow"] for e in pooled(rs)):
                if c := capacity(a, lv, fw):
                    head.append(capacity_line(a, fw, lv, c))
    STATS[:0] = head


def catalogue(out: Path) -> None:
    done, n_runs = [], 0
    for fw in FRAMEWORKS:
        for dom in N_TASKS:
            for a, lv, rs in cells(fw=fw, domain=dom):
                where = ", ".join(x for x in (FRAMEWORKS[fw] if fw != "langgraph" else "",
                                              dom if dom != "retail" else "") if x)
                done.append(f"{ARMS[a][0]}{f' ({where})' if where else ''} {LEVEL_SHORT[lv]}"
                            + ("" if len(rs) == len(TRIALS) else
                               " [" + ", ".join(f"t{t}" for t in rs) + "]"))
                n_runs += len(rs)
    body = []
    for section in dict.fromkeys(s for _, s, _ in FIGS):
        body.append(f"\\section{{{section}}}")
        for name, s, cap in FIGS:
            if s != section:
                continue
            inner = (f"\\input{{{name}.tex}}" if not name.startswith("tab_") else
                     f"{{\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\\input{{{name}.tex}}}}")
            env = "table" if name.startswith("tab_") else "figure"
            body.append(f"\\begin{{{env}}}[H]\\centering\n{inner}\n"
                        f"\\caption{{\\texttt{{{name.replace('_', chr(92) + '_')}}}. {cap}}}\n\\end{{{env}}}")
    (out / "catalogue.tex").write_text(f"""% generated by scripts/tools/thesis_figures.py
\\documentclass[10pt]{{article}}
\\usepackage[letterpaper, textwidth=5.5in, textheight=9in, centering]{{geometry}}  % the ICLR text block
\\usepackage{{times}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{amsmath, booktabs, float, xcolor}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usetikzlibrary{{patterns}}
\\usepackage[font=small, labelfont=bf]{{caption}}
\\newcommand{{\\taubench}}{{$\\tau$-bench}}
\\newcommand{{\\cref}}[1]{{the report's \\texttt{{#1}}}}
\\begin{{document}}
\\begin{{center}}{{\\Large Thesis figure catalogue}}\\\\[2pt]
{{\\small generated {datetime.now():%d %B %Y, %H:%M} from {n_runs} finished runs}}\\end{{center}}
\\sloppy\\noindent Each figure is a file in \\texttt{{report/figures/thesis/}}; \\verb|\\input| the
named file inside a figure environment. Captions are drafts with the current numbers;
rerun \\texttt{{scripts/tools/thesis\\_figures.py}} after each night and they update.
Cells (LangGraph and retail unless named; in brackets, the only trials finished):
{', '.join(done)}.
{chr(10).join(body)}
\\end{{document}}
""")


def main() -> None:
    global ALLOW_PARTIAL, RESULTS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("report/figures/thesis"))
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--partial", action="store_true",
                    help="also use runs still in progress (never for the report)")
    args = ap.parse_args()
    ALLOW_PARTIAL, RESULTS = args.partial, args.results
    args.out.mkdir(parents=True, exist_ok=True)
    fig_success_load(args.out)
    fig_outcomes(args.out, "outcome_single", ("single",))
    fig_outcomes(args.out, "outcome_split", ARMS)
    for f in (fig_capacity, fig_peak_context, fig_context_growth, fig_context_trace,
              fig_overflow_demand, fig_reads, fig_pad_tokens, fig_passk, fig_solve_counts,
              fig_task_grids, fig_flips, fig_cost, fig_time, fig_latency, fig_failures,
              fig_termination, fig_frontiers, fig_did, fig_roles, fig_framework_domain,
              fig_handoff_load, fig_timeline):
        f(args.out)
    tables(args.out)
    stats()
    catalogue(args.out)
    (args.out / "stats.txt").write_text("\n".join(STATS) + "\n")
    print(f"{len(FIGS)} figures and tables -> {args.out}/ (catalogue.tex, stats.txt)")


if __name__ == "__main__":
    main()
