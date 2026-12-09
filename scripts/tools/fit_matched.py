#!/usr/bin/env python3
"""Single-agent success on padded episodes that fit the window, matched unpadded.

    python scripts/tools/fit_matched.py results

Compares the padded episodes that did not overflow with the same task and trial
without padding: the overflow-matched comparison in the thesis.
"""
import json, sys, math
from pathlib import Path
R = Path(sys.argv[1])
def load(name):
    last = {}
    for line in open(R / name / "episodes.jsonl"):
        e = json.loads(line); last[e["task_index"]] = e
    return last
def solved(e): return (e.get("reward") or 0) >= 1 - 1e-6
def mcnemar(b, c):
    n = b + c; k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n * 2
    return min(1.0, p)
for lab, pre, arm in [("Handoff LG", "test_langgraph_", "multi_handoff"),
                      ("Single LG", "test_langgraph_", "single"),
                      ("Handoff SDK", "test_openai_sdk_", "multi_handoff")]:
    for lv in (8000, 16000):
        fit = fs = bs = b = c = tot = 0
        for t in (1, 2, 3):
            pad = R / f"thesis_t{t}_{pre}{arm}_pad{lv}"
            if not pad.exists(): continue
            P = load(pad.name); B = load(f"thesis_t{t}_{pre}{arm}")
            for k, e in P.items():
                tot += 1
                if e["terminated_by"] == "context_overflow" or k not in B: continue
                fit += 1; x, y = solved(e), solved(B[k]); fs += x; bs += y
                b += x and not y; c += y and not x
        if tot: print(f"{lab:12s} pad{lv:5d}: fit {fit}/{tot}; padded-fit solved {100*fs/fit:.1f}%  same task-trial unpadded {100*bs/fit:.1f}%  "
                      f"(padded wins {b}, unpadded wins {c}, exact McNemar p={mcnemar(b,c):.2f})")
