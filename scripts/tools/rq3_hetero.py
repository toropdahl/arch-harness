#!/usr/bin/env python3
"""The heterogeneous cell: the supervisor arm with Qwen3.5-9B workers.

    python scripts/tools/rq3_hetero.py        # -> report/figures/thesis/rq3_hetero.txt

Compared with the same arm on 35B workers and with the single agent (LangGraph,
retail, no padding, reasoning kept, three trials): per-task means, task
bootstrap intervals, an exact sign test, exact McNemar on tasks solved in all
three trials, and calls and tokens by role. Standard library only.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import random
import statistics as st
from pathlib import Path

CELLS = {
    "hetero (35B supervisor, 9B workers)": "results/probe9b_*test_langgraph_multi_homogeneous_rkeep",
    "homo (all 35B)": "results/reason_t?_test_langgraph_multi_homogeneous_rkeep",
    "single (35B)": "results/reason_t?_test_langgraph_single_rkeep",
}
RATIO = 4  # completion price / prompt price in configs/thesis_retail.yaml
OUT: list[str] = []


def load(pattern: str) -> list[dict]:
    eps = []
    for d in sorted(glob.glob(pattern)):
        if "smoke" in d:
            continue
        eps += [json.loads(line) for line in open(d + "/episodes.jsonl")]
    return eps


def solved(eps: list[dict]) -> dict[int, list[int]]:
    d = collections.defaultdict(list)
    for e in eps:
        d[e["task_index"]].append(int(e["reward"] == 1))
    return d


def boot(vals: list[float], n: int = 10000) -> tuple[float, float]:
    rng = random.Random(0)
    ms = sorted(st.fmean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def exact_two_sided(a: int, b: int) -> float:
    m = a + b
    return min(1.0, 2 * sum(math.comb(m, k) for k in range(min(a, b) + 1)) / 2 ** m)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("report/figures/thesis/rq3_hetero.txt"))
    args = ap.parse_args()

    eps = {name: load(pat) for name, pat in CELLS.items()}
    sol = {name: solved(e) for name, e in eps.items()}
    means = {name: {t: st.fmean(v) for t, v in s.items()} for name, s in sol.items()}

    OUT.append("== success, per-task mean over three trials ==")
    for name, e in eps.items():
        by_run = collections.defaultdict(list)
        for x in e:
            by_run[x["run_name"]].append(x["reward"] == 1)
        v = list(means[name].values())
        lo, hi = boot(v)
        hist = [sum(sum(s) == k for s in sol[name].values()) for k in range(4)]
        OUT.append(f"{name}: {len(e)} episodes, {pct(st.fmean(v))}% [{pct(lo)}, {pct(hi)}]"
                   f" | per trial {sorted(pct(st.fmean(r)) for r in by_run.values())}"
                   f" | tasks solved 0/1/2/3 of 3: {hist}")

    het, hom, sin = CELLS.keys()
    OUT.append("\n== paired differences, hetero minus the other cell ==")
    for other in (hom, sin):
        d = [means[het][t] - means[other][t] for t in means[het]]
        lo, hi = boot(d)
        w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
        OUT.append(f"vs {other}: {pct(st.fmean(d))} [{pct(lo)}, {pct(hi)}]"
                   f" | tasks better {w}, worse {l}, sign test p = {exact_two_sided(w, l):.3f}")
        a3 = {t: (sum(sol[het][t]) == 3, sum(sol[other][t]) == 3) for t in sol[het]}
        only_h = sum(h and not o for h, o in a3.values())
        only_o = sum(o and not h for h, o in a3.values())
        dd = [float(h) - float(o) for h, o in a3.values()]
        lo, hi = boot(dd)
        OUT.append(f"   solved in all three: only hetero {only_h}, only other {only_o}, both "
                   f"{sum(h and o for h, o in a3.values())} | McNemar p = "
                   f"{exact_two_sided(only_h, only_o):.3f} | difference {pct(st.fmean(dd))} "
                   f"[{pct(lo)}, {pct(hi)}]")

    OUT.append("\n== calls and tokens per episode, by role ==")
    cost = {}
    for name, e in eps.items():
        n = len(e)
        c = collections.Counter()
        models = collections.Counter()
        for x in e:
            for call in x["calls"]:
                r = "supervisor" if call["role"] == "supervisor" else (
                    "single" if name == sin else "workers")
                c[r, "calls"] += 1
                c[r, "p"] += call["prompt_tokens"]
                c[r, "c"] += call["completion_tokens"]
                c[r, "lat"] += call["latency_s"]
                models[call["role"], call["model"]] += 1
        OUT.append(f"{name}: calls by (role, model) {dict(models)}")
        for r in sorted({k[0] for k in c}):
            eq = (c[r, "p"] + RATIO * c[r, "c"]) / n
            cost[name, r] = eq
            OUT.append(f"   {r}: {c[r, 'calls'] / n:.1f} calls, {c[r, 'p'] / n:.0f} prompt, "
                       f"{c[r, 'c'] / n:.0f} completion, {eq:.0f} prompt-token equivalents "
                       f"(prompt + {RATIO} x completion), {c[r, 'lat'] / c[r, 'calls']:.2f} s per call")

    OUT.append("\n== break-even worker price (share of the supervisor's price) ==")
    one = cost[sin, "single"]
    for name in (het, hom):
        sup, work = cost[name, "supervisor"], cost[name, "workers"]
        sa, ss = st.fmean(means[name].values()), st.fmean(means[sin].values())
        OUT.append(f"{name}: workers {pct(work / (sup + work))}% of the arm's cost at equal prices"
                   f" | arm with free workers = {pct(sup / one)}% of single"
                   f" | break-even {pct((one - sup) / work)}% per episode, "
                   f"{pct((one * sa / ss - sup) / work)}% per solved task")

    OUT.append("\n== worker reports ==")
    for name in (het, hom):
        c = collections.Counter()
        for x in eps[name]:
            reps = [m for m in x["trajectory"] if m["role"] == "delegation_end"]
            empty = [m for m in reps if not (m.get("report") or "").strip()]
            blocked = [m for m in reps if "BLOCKED" in (m.get("report") or "")]
            c["reports"] += len(reps)
            c["empty"] += len(empty)
            c["blocked"] += len(blocked)
            c["episodes with an empty report"] += bool(empty)
            c["of those failed"] += bool(empty) and x["reward"] != 1
        OUT.append(f"{name}: {dict(c)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(OUT) + "\n")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
