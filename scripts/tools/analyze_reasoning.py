#!/usr/bin/env python3
"""The reasoning ablation (notes/2026-11-17-reasoning-ablation.md): the
reason_* runs next to the thesis cells they are compared with.

    python scripts/tools/analyze_reasoning.py
    python scripts/tools/analyze_reasoning.py --prefix reason_smoke_

Reads results/<prefix>t<k>_test_<framework>_<arch>[_pad<N>][_rkeep|_rdrop]
[_nudge]/episodes.jsonl and, for the same arms and padding levels,
results/thesis_t<k>_... (reasoning "default": dropped under LangGraph, kept
under the SDK). A resumed run is read as its latest episode per task.

Per cell: success by trial and pooled over tasks, with a 95% interval from a
bootstrap over tasks; closing messages with no text (worker reports, replies
to the customer) and nudges; wrongful-looking escalations; delegations; and
`replay`, the share of an agent's consecutive calls whose prompt grew by at
least the previous completion -- high when the thinking is sent back, lower
when it is not, so it shows whether the switch took.

Then, per arm and padding level, kept minus dropped within each framework
(per-task means, paired by task), and the supervisor-minus-single gap in each
of the four framework x reasoning cells.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics as st
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
RUN_RE = re.compile(
    r"t(\d)_test_(langgraph|openai_sdk)_(.+?)(?:_pad(\d+))?"
    r"(?:_r(keep|drop))?(_nudge)?$")
# what "default" means in each framework
DEFAULT_REASONING = {"langgraph": "drop", "openai_sdk": "keep"}


def load(d: Path) -> list[dict]:
    eps = {}
    for line in (d / "episodes.jsonl").open():
        if line.strip():
            e = json.loads(line)
            eps[e["task_index"]] = e
    return list(eps.values())


def cells(prefix: str) -> dict[tuple, dict[int, list[dict]]]:
    """(framework, arch, pad, reasoning, nudge) -> trial -> episodes."""
    out: dict[tuple, dict[int, list[dict]]] = collections.defaultdict(dict)
    for d in sorted(RESULTS.glob(f"{prefix}t*")):
        m = RUN_RE.fullmatch(d.name[len(prefix):])
        if not m or not (d / "episodes.jsonl").is_file():
            continue
        trial, fw, arch, pad, mode, nudge = m.groups()
        key = (fw, arch, int(pad or 0), mode or DEFAULT_REASONING[fw],
               bool(nudge))
        out[key][int(trial)] = load(d)
    return out


def task_means(trials: dict[int, list[dict]]) -> dict[int, float]:
    by_task = collections.defaultdict(list)
    for eps in trials.values():
        for e in eps:
            by_task[e["task_index"]].append(e["reward"])
    return {t: st.fmean(v) for t, v in by_task.items()}


def boot(vals: list[float], reps: int = 4000) -> tuple[float, float]:
    rng = random.Random(0)
    n = len(vals)
    means = sorted(st.fmean(rng.choices(vals, k=n)) for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def replay_share(eps: list[dict]) -> float | None:
    """Share of consecutive same-role calls whose prompt grew by at least the
    previous call's completion."""
    hit = total = 0
    for e in eps:
        last: dict[str, dict] = {}
        for c in e.get("calls") or []:
            p = last.get(c["role"])
            if p is not None and c["prompt_tokens"] > p["prompt_tokens"]:
                total += 1
                hit += (c["prompt_tokens"] - p["prompt_tokens"]
                        >= p["completion_tokens"])
            last[c["role"]] = c
    return hit / total if total else None


def describe(key: tuple, trials: dict[int, list[dict]]) -> str:
    fw, arch, pad, mode, nudge = key
    eps = [e for t in sorted(trials) for e in trials[t]]
    n = len(eps)
    means = list(task_means(trials).values())
    lo, hi = boot(means) if len(means) > 1 else (float("nan"),) * 2
    per_trial = " ".join(f"{100 * st.fmean(e['reward'] for e in trials[t]):.1f}"
                         for t in sorted(trials))
    c = collections.Counter()
    for e in eps:
        tr = e["trajectory"]
        for s in tr:
            role = s.get("role")
            if role == "delegation_end":
                c["reports"] += 1
                c["empty_reports"] += not s["report"].strip()
            elif role == "assistant":
                c["replies"] += 1
                c["empty_replies"] += not str(s.get("content", "")).strip()
            elif role == "empty_nudge":
                c["nudges"] += 1
        esc = any(s.get("role") == "tool"
                  and s.get("name") == "transfer_to_human_agents" for s in tr)
        c["failed_escalations"] += esc and e["reward"] < 1
        c["errors"] += e["terminated_by"] == "agent_error"
        c["overflow"] += e["terminated_by"] == "context_overflow"
    share = replay_share(eps)
    label = (f"{fw:10s} {arch:18s} pad{pad:<6d} {mode:4s}"
             f"{' nudge' if nudge else '      '}")
    line = (f"{label} trials [{per_trial}] pooled {100 * st.fmean(means):.1f} "
            f"[{100 * lo:.1f}, {100 * hi:.1f}] n={n}")
    if c["reports"]:
        line += (f" | empty reports {c['empty_reports']}/{c['reports']} "
                 f"({100 * c['empty_reports'] / c['reports']:.0f}%)")
    line += (f" | empty replies {c['empty_replies']}/{c['replies']}"
             f" | nudges {c['nudges']}"
             f" | failed escalations {100 * c['failed_escalations'] / n:.1f}%"
             f" | deleg/ep {st.fmean(e['n_delegations'] for e in eps):.1f}"
             f" | overflow {c['overflow']} | agent_error {c['errors']}")
    if share is not None:
        line += f" | replay {100 * share:.0f}%"
    return line


def paired(a: dict[int, float], b: dict[int, float]) -> str:
    tasks = sorted(set(a) & set(b))
    if len(tasks) < 2:
        return "too few common tasks"
    diffs = [a[t] - b[t] for t in tasks]
    lo, hi = boot(diffs)
    return (f"{100 * st.fmean(diffs):+.1f} pts [{100 * lo:+.1f}, "
            f"{100 * hi:+.1f}] ({len(tasks)} tasks)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="reason_",
                    help="run-name prefix of the ablation runs")
    args = ap.parse_args()

    new = cells(args.prefix)
    if not new:
        raise SystemExit(f"no results/{args.prefix}t* runs with episodes")
    wanted = {(arch, pad) for _, arch, pad, _, _ in new}
    old = {k: v for k, v in cells("thesis_").items() if (k[1], k[2]) in wanted}
    every = {**old, **new}

    for key in sorted(every, key=lambda k: (k[1], k[2], k[0], k[3], k[4])):
        src = "new   " if key in new else "thesis"
        print(src, describe(key, every[key]))

    means = {k: task_means(v) for k, v in every.items()}
    print("\nkept minus dropped, per framework (no nudge):")
    for arch, pad in sorted(wanted):
        for fw in ("langgraph", "openai_sdk"):
            keep, drop = ((fw, arch, pad, m, False) for m in ("keep", "drop"))
            if keep in means and drop in means:
                print(f"  {fw:10s} {arch:18s} pad{pad:<6d} "
                      f"{paired(means[keep], means[drop])}")
    print("\nnudge minus no nudge (LangGraph, thinking dropped):")
    for arch, pad in sorted(wanted):
        on, off = (("langgraph", arch, pad, "drop", n) for n in (True, False))
        if on in means and off in means:
            print(f"  {arch:18s} pad{pad:<6d} {paired(means[on], means[off])}")
    print("\nsupervisor minus single, per cell (no nudge):")
    for pad in sorted({p for _, p in wanted}):
        for fw in ("langgraph", "openai_sdk"):
            for mode in ("drop", "keep"):
                multi = (fw, "multi_homogeneous", pad, mode, False)
                single = (fw, "single", pad, mode, False)
                if multi in means and single in means:
                    print(f"  {fw:10s} {mode:4s} pad{pad:<6d} "
                          f"{paired(means[multi], means[single])}")


if __name__ == "__main__":
    main()
