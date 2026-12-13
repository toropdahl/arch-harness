#!/usr/bin/env python3
"""Paired test of tokens per episode, Handoff against the single agent.

    python scripts/tools/handoff_tokens_test.py results

Per-task means over three trials, a bootstrap interval over tasks and a
sign-flip permutation test.
"""
import json, random, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1])
def cell(prefix, suffix):
    per = {}
    for t in (1,2,3):
        p = R / f"thesis_t{t}_{prefix}{suffix}" / "episodes.jsonl"
        last = {}
        for line in open(p):
            e = json.loads(line); last[e["task_index"]] = e
        for k, e in last.items():
            m = e["metrics"]; per.setdefault(k, []).append(m["prompt_tokens"] + m["completion_tokens"])
    return {k: st.mean(v) for k, v in per.items() if len(v) == 3}
def test(a, b, label):
    ks = sorted(set(a) & set(b)); d = [a[k] - b[k] for k in ks]
    md = st.mean(d); base = st.mean(b[k] for k in ks)
    rnd = random.Random(0)
    boots = sorted(st.mean(rnd.choice(d) for _ in d) for _ in range(5000))
    lo, hi = boots[124], boots[4874]
    # sign-flip permutation test on mean difference
    obs = abs(md); n = 20000; c = 0
    for _ in range(n):
        if abs(sum(x if rnd.random() < .5 else -x for x in d) / len(d)) >= obs: c += 1
    wins = sum(x < 0 for x in d)
    print(f"{label:28s} n={len(ks)} handoff-single {md/1000:+.1f}k ({100*md/base:+.1f}%) "
          f"95%CI [{lo/1000:+.1f}k, {hi/1000:+.1f}k]  perm p={(c+1)/(n+1):.4f}  tasks where handoff cheaper {wins}/{len(ks)}")
for lab, pre, s_h, s_s in [
    ("retail LG pad0", "test_langgraph_", "multi_handoff", "single"),
    ("retail LG pad8000", "test_langgraph_", "multi_handoff_pad8000", "single_pad8000"),
    ("retail LG pad16000", "test_langgraph_", "multi_handoff_pad16000", "single_pad16000"),
    ("airline LG pad0", "airline_test_langgraph_", "multi_handoff", "single"),
    ("retail SDK pad0", "test_openai_sdk_", "multi_handoff", "single"),
]:
    test(cell(pre, s_h), cell(pre, s_s), lab)
