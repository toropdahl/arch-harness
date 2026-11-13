#!/usr/bin/env python3
"""Classify failed retail/airline episodes by comparing writes with gold, and
(for handoff runs) show what the action agent did with triage's note.

    python scripts/tools/classify_failures.py results/A results/B ...
    python scripts/tools/classify_failures.py --tasks 3,4,5 results/A results/B

Each results dir is read as its latest episode per task (resumed runs merge).
--tasks restricts every dir to those task indices (e.g. the HARD subset in
shell_scripts/run_handoff_night.sh); without it, the tasks common to all dirs
are used, so the columns are always on the same tasks.

Failure classes (a failed episode gets exactly one):
    crash                      error logged (agent_error, context_overflow)
    writes right, answer ...   the writes equal gold but r_outputs failed
    wrote, gold has none       gold has no write, the agent wrote
    escalated, gold writes     gold writes, the agent wrote nothing and
                               transferred to a human
    no write, gold writes      gold writes, the agent wrote nothing
    right write, wrong args    same write tools as gold, different arguments
    missing write              a subset of gold's write tools
    extra write                a superset of gold's write tools
    different writes           anything else

Handoff table (dirs with handoff entries): handoffs to the action agent and
how many of them it answered with a write before any reply to the customer
(triage had already settled the change and got the yes), action-agent writes
made without any action-agent lookup since the handoff, lookups per episode,
and each action write by whether triage's note contained gold's ids ("note
right") and whether the write equals gold ("write right").
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import statistics as st
from pathlib import Path

WRITES = {
    # retail
    "cancel_pending_order", "exchange_delivered_order_items",
    "modify_pending_order_address", "modify_pending_order_items",
    "modify_pending_order_payment", "modify_user_address",
    "return_delivered_order_items",
    # airline
    "book_reservation", "cancel_reservation", "update_reservation_baggages",
    "update_reservation_flights", "update_reservation_passengers",
    "send_certificate",
}


def kwargs_of(k) -> dict:
    if isinstance(k, dict):
        return k
    try:
        return ast.literal_eval(k)
    except Exception:  # noqa: BLE001
        return {}


def load(d: Path) -> dict[int, dict]:
    eps = {}
    for line in (d / "episodes.jsonl").open():
        e = json.loads(line)
        eps[e["task_index"]] = e
    return eps


def gold_writes(e) -> list[tuple[str, dict]]:
    return [(a["name"], a.get("kwargs") or {})
            for a in (e.get("reward_info") or {}).get("actions", [])
            if a["name"] in WRITES]


def ran(s) -> bool:
    return (s.get("role") == "tool" and s.get("name") in WRITES
            and "rror" not in str(s.get("observation", ""))[:20])


def classify(e) -> str:
    tr = e["trajectory"]
    gold = gold_writes(e)
    mine = [(s["name"], kwargs_of(s["kwargs"])) for s in tr if ran(s)]
    esc = any(s.get("role") == "tool"
              and s.get("name") == "transfer_to_human_agents" for s in tr)
    key = lambda n, k: (n, json.dumps(k, sort_keys=True))
    G = collections.Counter(key(*g) for g in gold)
    M = collections.Counter(key(*m) for m in mine)
    if e.get("error"):
        return f"crash ({e['terminated_by']})"
    if G == M and (e.get("reward_info") or {}).get("info", {}).get("r_outputs", 1) != 1:
        return "writes right, answer missing/wrong"
    if not gold and mine:
        return "wrote, gold has none"
    if gold and not mine:
        return "escalated, gold writes" if esc else "no write, gold writes"
    if G == M:
        return "writes match (other)"
    gn = collections.Counter(n for n, _ in gold)
    mn = collections.Counter(n for n, _ in mine)
    if gn == mn:
        return "right write, wrong args"
    if all(mn[n] <= gn[n] for n in mn):
        return "missing write"
    if all(gn[n] <= mn[n] for n in gn):
        return "extra write"
    return "different writes"


def ids(k: dict) -> set[str]:
    vals = sum([v if isinstance(v, list) else [v] for v in k.values()], [])
    return {str(v) for v in vals
            if len(str(v)) > 6 and any(c.isdigit() for c in str(v))}


def handoff_stats(eps: dict[int, dict], tasks: list[int]) -> dict | None:
    if not any(s.get("role") == "handoff"
               for t in tasks for s in eps[t]["trajectory"]):
        return None
    out = collections.Counter()
    reads = []
    for t in tasks:
        e = eps[t]
        gold = gold_writes(e)
        cur, note, seen, r = "triage", "", 0, 0
        fresh = False   # action has neither replied nor written since handoff
        for s in e["trajectory"]:
            role = s.get("role")
            if role == "handoff":
                cur, seen = s["to"], 0
                if s["to"] == "action":
                    note = s.get("note", "")
                    out["handoffs to action"] += 1
                    fresh = True
                continue
            if cur == "action" and role == "assistant":
                fresh = False
            if cur != "action" or role != "tool":
                continue
            if s.get("name", "").startswith("get_"):
                seen += 1
                r += 1
            elif ran(s):
                out["  ...action wrote before replying"] += fresh
                fresh = False
                out["action writes"] += 1
                out["  ...with no lookup before"] += seen == 0
                k = kwargs_of(s["kwargs"])
                same = [g for n, g in gold
                        if n == s["name"] and g.get("order_id") == k.get("order_id")]
                if not same:
                    out["  ...no gold write to compare"] += 1
                    continue
                g = same[0]
                note_ok = all(x in note for x in ids(g))
                right = json.dumps(g, sort_keys=True) == json.dumps(k, sort_keys=True)
                out[f"  note {'right' if note_ok else 'wrong'} -> "
                    f"write {'right' if right else 'wrong'}"] += 1
        reads.append(r)
    out["action lookups / episode"] = round(st.mean(reads), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--tasks", help="comma-separated task indices")
    args = ap.parse_args()

    runs = {d.name: load(d) for d in args.dirs}
    if args.tasks:
        tasks = [int(t) for t in args.tasks.split(",")]
        tasks = [t for t in tasks if all(t in e for e in runs.values())]
    else:
        tasks = sorted(set.intersection(*(set(e) for e in runs.values())))
    names = list(runs)
    print(f"{len(tasks)} tasks in every dir\n")
    w = max(len(n) for n in names)
    for n in names:
        solved = sum(runs[n][t]["reward"] == 1 for t in tasks)
        print(f"{n:{w}s}  solved {solved}/{len(tasks)} = {100 * solved / len(tasks):.1f}%")

    tab = {n: collections.Counter(classify(runs[n][t]) for t in tasks
                                  if runs[n][t]["reward"] != 1) for n in names}
    cats = sorted({c for t in tab.values() for c in t},
                  key=lambda c: -sum(t[c] for t in tab.values()))
    print("\n" + f"{'failure':36s}" + "".join(f"{i + 1:>6d}" for i in range(len(names)))
          + "   (columns = dirs in the order given)")
    for c in cats:
        print(f"{c:36s}" + "".join(f"{tab[n][c]:6d}" for n in names))

    for n in names:
        h = handoff_stats(runs[n], tasks)
        if h:
            print(f"\nhandoff: {n}")
            for k, v in h.items():
                print(f"  {k:36s} {v}")


if __name__ == "__main__":
    main()
