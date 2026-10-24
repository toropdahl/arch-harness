"""Assert the terminal-tool fix held in a real run.

Background: tau-bench's `transfer_to_human_agents` is terminal -- `env.step`
scores the episode and is done. `calculate_reward()` replays the gold actions
into `env.data` and never restores the agent's state, so a second scoring at
###STOP### compared gold against gold and `r_actions` was automatically true.
178 episodes across 20 runs were affected.

The adapter now stops the session the moment `resp.done` comes back. This
script checks that it actually did, in the episodes of a finished run:

  1  every episode whose trajectory holds an `env_terminal` entry is marked
     terminated_by="terminal_tool"
  2  its final reward equals the reward the env returned at that tool
     (i.e. the episode was scored once, not twice)
  3  nothing happens in the trajectory after the terminal tool
  4  exactly one `env_terminal` entry per episode

If no episode fired a terminal tool the run did not exercise the path and the
result is INCONCLUSIVE, not a pass.

Run:  python scripts/tools/check_terminal_fix.py results/fixcheck/episodes.jsonl
"""

import json
import sys
from pathlib import Path


def terminal_index(traj: list[dict]) -> list[int]:
    return [i for i, e in enumerate(traj) if e.get("role") == "env_terminal"]


def check(path: Path) -> int:
    episodes = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    fired, failures = [], []

    for ep in episodes:
        traj = ep.get("trajectory") or []
        idx = terminal_index(traj)
        where = f"task {ep['task_index']} trial {ep['trial']}"

        if not idx:
            # The inverse check: terminated_by says terminal_tool but no entry.
            if ep["terminated_by"] == "terminal_tool":
                failures.append(f"{where}: terminated_by=terminal_tool but no "
                                "env_terminal entry in trajectory")
            continue

        fired.append(ep)

        if len(idx) > 1:
            failures.append(f"{where}: {len(idx)} env_terminal entries, expected 1")

        i = idx[0]
        entry = traj[i]

        if ep["terminated_by"] != "terminal_tool":
            failures.append(f"{where}: fired {entry['name']} but terminated_by="
                            f"{ep['terminated_by']!r}")

        at_tool = entry.get("reward_at_terminal_tool")
        if ep["reward"] != at_tool:
            failures.append(f"{where}: reward {ep['reward']} != "
                            f"reward_at_terminal_tool {at_tool} -- scored twice")

        after = traj[i + 1:]
        if after:
            roles = ", ".join(sorted({e.get("role", "?") for e in after}))
            failures.append(f"{where}: {len(after)} trajectory entries after the "
                            f"terminal tool ({roles})")

    print(f"{path}")
    print(f"  episodes               {len(episodes)}")
    print(f"  fired a terminal tool  {len(fired)}")
    if fired:
        rewards = [ep["reward"] for ep in fired]
        print(f"  their rewards          {sorted(rewards)}")
        print(f"  mean                   {sum(rewards) / len(rewards):.3f}")
        print("  tasks                  "
              + ", ".join(str(ep["task_index"]) for ep in fired))
    print()

    if failures:
        print(f"FAIL ({len(failures)})")
        for f in failures:
            print("  -", f)
        return 1
    if not fired:
        print("INCONCLUSIVE: no episode fired a terminal tool, so this run did "
              "not exercise the path. Re-check on a run that contains an "
              "escalation (task 3 escalated previously).")
        return 2
    print(f"OK: {len(fired)} terminal-tool episode(s), each scored once and "
          "stopped there")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_terminal_fix.py results/<run>/episodes.jsonl")
    sys.exit(check(Path(sys.argv[1])))
