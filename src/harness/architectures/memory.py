"""What a worker carries from one delegation into the next.

Orthogonal to the tool layout. Statelessness was never itself a failure mode in
the traces -- workers reported accurately and refused to invent values, while
the supervisor sent them bad instructions -- so memory is a frontier axis
rather than a fix, and the interesting question is what it costs.

It trades against the architecture's cost rationale: multi-agent is meant to
keep the supervisor's context lean by letting workers absorb verbose tool
output, and a worker that re-sends its own transcript gives part of that back.
MEMORY_DIGEST exists to separate continuity from transcript bulk.
"""

from __future__ import annotations

import json


# --- tool layouts -----------------------------------------------------------
# Where write authority sits. One axis, two settled points; the arms differ
# only by this value, so a result difference is attributable to it.
# --- worker memory ----------------------------------------------------------
# Orthogonal to the tool layout: does a worker remember its earlier delegations
# within one episode? Statelessness was never a failure mode in the traces --
# the workers behaved correctly and the supervisor sent them bad instructions --
# so this is a frontier axis rather than a fix. It trades the architecture's
# cost rationale: multi-agent is meant to keep the supervisor's context lean by
# letting workers absorb verbose tool output, and a worker that re-sends its own
# history every delegation gives part of that back.
MEMORY_NONE = "none"      # fresh one-message list every delegation (default)


MEMORY_FULL = "full"      # the worker's entire transcript, tool output included


MEMORY_DIGEST = "digest"  # only its own instructions and reports, no tool output


MEMORY_MODES = (MEMORY_NONE, MEMORY_FULL, MEMORY_DIGEST)

# Characters of retained history a worker may carry. MEMORY_FULL had no ceiling
# at all: one observed episode accumulated 4.59M prompt tokens. Oldest entries
# are evicted first; the attempt ledger is compact and never evicted.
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
    """What this worker has already tried in this episode, and how it went.

    Derived from the session trajectory rather than tracked separately: tool
    calls recorded between a delegation_start and its delegation_end belong to
    that delegation's worker, so the data already exists.

    This targets the dominant observed pathology, which no amount of
    conversational memory addressed: one episode made 1050 identical failing
    tool calls across 73 delegations -- roughly MAX_WORKER_STEPS per delegation,
    every time. Identical calls are collapsed with a count so a worker is told
    plainly that it has already tried this and what happened.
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
    """Conversation memory plus a ledger of attempted tool calls.

    The conversation half carries continuity; the ledger half carries what was
    tried and what failed. The measured runaway came from repeating failed
    calls, not from forgetting the conversation, so the ledger is the part
    expected to matter.
    """

    def preamble(self, role: str, session) -> str | None:
        return attempt_ledger(getattr(session, "trajectory", []), role)
