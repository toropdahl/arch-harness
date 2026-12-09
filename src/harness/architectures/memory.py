"""What a worker carries from one delegation into the next.

The thesis arms use MEMORY_NONE (stateless workers). MEMORY_DIGEST and
MEMORY_FULL, from the exploratory phase, trade some of the supervisor's lean
context, the reason for delegating, for continuity between delegations.
"""

from __future__ import annotations

import json


# Worker memory: does a worker remember its earlier delegations in the episode?
MEMORY_NONE = "none"      # a fresh one-message list every delegation (default)
MEMORY_FULL = "full"      # the worker's entire transcript, tool output included
MEMORY_DIGEST = "digest"  # only its own instructions and reports, no tool output
MEMORY_MODES = (MEMORY_NONE, MEMORY_FULL, MEMORY_DIGEST)

# Characters of history a worker may retain, oldest evicted first. A safety
# ceiling: without it, full memory once reached 4.59M prompt tokens in a single
# episode. The attempt ledger is compact and never evicted.
HISTORY_CHAR_BUDGET = 24_000

# Tool calls listed in the attempt ledger, most recent first.
LEDGER_MAX_ENTRIES = 25


class WorkerMemory:
    """Per-episode conversation history for each worker role.

    Framework-agnostic: it stores whatever list the caller hands it (LangChain
    messages or SDK input dicts) and only decides *what* is kept. Built fresh
    per episode, so memory never leaks between tasks.
    """

    def __init__(self, mode: str = MEMORY_NONE,
                 char_budget: int | None = HISTORY_CHAR_BUDGET):
        if mode not in MEMORY_MODES:
            raise ValueError(f"unknown memory mode: {mode!r}")
        self.mode = mode
        self.char_budget = char_budget
        self.evictions = 0
        self._by_role: dict[str, list] = {}

    @property
    def enabled(self) -> bool:
        return self.mode != MEMORY_NONE

    def history(self, role: str) -> list:
        """What to prepend to this delegation's instruction."""
        return list(self._by_role.get(role, [])) if self.enabled else []

    def preamble(self, role: str, session) -> str | None:
        """Extra context to prepend to this delegation, or None.

        Base memory adds nothing. LedgerMemory overrides it to tell the worker
        what has already been attempted.
        """
        return None

    def update(self, role: str, full: list, digest: list) -> None:
        """Record a finished delegation.

        full    the complete transcript the framework produced
        digest  just the instruction and the report, as two messages
        """
        if self.mode == MEMORY_FULL:
            self._by_role[role] = self._bounded(list(full))
        elif self.mode == MEMORY_DIGEST:
            self._by_role[role] = self._bounded(self.history(role) + list(digest))

    def _bounded(self, messages: list) -> list:
        """Drop the oldest messages until the retained history fits the budget.

        Measured in characters rather than tokens so it stays framework- and
        tokenizer-agnostic; it is a safety ceiling, not an accounting figure.
        """
        if self.char_budget is None:
            return messages
        kept: list = []
        total = 0
        for m in reversed(messages):
            size = len(str(getattr(m, "content", m) or ""))
            if kept and total + size > self.char_budget:
                self.evictions += 1
                break
            kept.append(m)
            total += size
        return list(reversed(kept))

    def sizes(self) -> dict[str, int]:
        """Messages retained per role -- useful for logging context growth."""
        return {r: len(v) for r, v in self._by_role.items()}


def attempt_ledger(trajectory: list[dict], role: str,
                   max_entries: int = LEDGER_MAX_ENTRIES) -> str | None:
    """What this worker has already tried in this episode and how each call
    turned out, with identical calls collapsed into a count.

    Built from the session trajectory: the tool calls between a delegation_start
    and its delegation_end belong to that delegation's worker.
    """
    attempts: dict[tuple[str, str], list] = {}
    order: list[tuple[str, str]] = []
    current: str | None = None
    for entry in trajectory:
        kind = entry.get("role")
        if kind == "delegation_start":
            current = entry.get("worker")
        elif kind == "delegation_end":
            current = None
        elif kind == "tool" and current == role:
            key = (entry.get("name", "?"),
                   json.dumps(entry.get("kwargs", {}), sort_keys=True))
            obs = str(entry.get("observation", ""))
            if key not in attempts:
                attempts[key] = [0, obs]
                order.append(key)
            attempts[key][0] += 1
            attempts[key][1] = obs
    if not attempts:
        return None

    lines = []
    for name, args in reversed(order[-max_entries:]):
        count, obs = attempts[(name, args)]
        failed = obs.startswith("Error")
        outcome = f"FAILED -- {obs}" if failed else "succeeded"
        times = f" (tried {count}x)" if count > 1 else ""
        lines.append(f"- {name}({args}){times} -> {outcome[:160]}")

    return ("# Already attempted in this conversation\n"
            + "\n".join(lines)
            + "\n\nA call listed as FAILED with those exact arguments will fail "
              "again. Do not repeat it. Either change the arguments because you "
              "now have better information, or report STATUS: BLOCKED naming "
              "what you need.")


class LedgerMemory(WorkerMemory):
    """Conversation memory plus the attempt ledger, which tells the worker
    what it has already tried and what failed."""

    def preamble(self, role: str, session) -> str | None:
        return attempt_ledger(getattr(session, "trajectory", []), role)
