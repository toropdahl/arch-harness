"""Stateful-worker arms, OpenAI Agents SDK.

Workers that remember something between delegations. Everything else -- roles,
tool partition, role-specific policy, coordination protocol, delegation cap --
is shared with the stateless arms in openai_sdk_multi, so the only variable is
what a worker carries forward.

    multi_stateful_full     the worker's entire transcript, bounded
    multi_stateful_digest   its own instructions and reports, bounded
    multi_stateful_ledger   digest, plus a ledger of every tool call it has
                            already attempted and how each one turned out

Three findings shaped these, all from dev runs:

1.  MEMORY_FULL was *cheaper* than stateless ($0.0091 vs $0.0102/episode) with
    a much shorter tail. A worker that remembers tool output does not re-fetch
    it and writes better reports, so the supervisor delegates less.

2.  MEMORY_DIGEST was the runaway, not full: $0.0332/episode, worst case
    $0.3884. It remembers being *asked* but not what it *found*.

3.  Neither mattered next to the real cost driver. The worst episode made
    **1050 identical failing tool calls** across 73 delegations -- about
    MAX_WORKER_STEPS per delegation, every time -- while the supervisor varied
    its wording just enough (7 distinct instructions out of 73) to satisfy the
    protocol's "never send the same instruction twice" rule. No amount of
    conversational memory addresses that. Remembering *attempts* does, which is
    what the ledger arm tests.

Two safety properties, both learned the hard way:

* retained history is bounded (HISTORY_CHAR_BUDGET, oldest evicted first).
  MEMORY_FULL previously had no ceiling and one episode reached 4.59M prompt
  tokens.
* the ledger is injected as live context and never stored in history. It is
  regenerated from the session trajectory each delegation, so it cannot
  compound, and a stored copy would grow without bound.
"""

from __future__ import annotations

import asyncio

from . import register
from .openai_sdk_multi import _solve_async
from .memory import (
    HISTORY_CHAR_BUDGET,
    MEMORY_DIGEST,
    MEMORY_FULL,
    LedgerMemory,
    WorkerMemory,
)
from .roles import STRICT
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession


@register("openai_sdk", "multi_stateful_full")
def solve_stateful_full(session: TauSession, cfg: RunConfig,
                        meters: dict[str, ServingMeter]) -> None:
    """Workers keep their whole transcript, tool output included.

    The cheapest stateful arm measured so far, and cheaper than stateless. No
    attempt ledger: the raw tool output is already in context, so the ledger
    would duplicate it.
    """
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        WorkerMemory(MEMORY_FULL, char_budget=HISTORY_CHAR_BUDGET)))


@register("openai_sdk", "multi_stateful_digest")
def solve_stateful_digest(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """Workers keep only their own instructions and reports.

    Retained as the measured negative result: continuity of requests without
    continuity of findings made the worker re-fetch everything. Now bounded,
    so re-running it will not reproduce the earlier cost figures.
    """
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        WorkerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET)))


@register("openai_sdk", "multi_stateful_ledger")
def solve_stateful_ledger(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """Digest conversation plus a ledger of attempted tool calls.

    The evidence-driven design: the digest half carries continuity, and the
    ledger half tells the worker which exact calls it has already tried and
    which failed. Identical calls are collapsed with a count, so a worker that
    has failed the same call fourteen times is told so in one line.
    """
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        LedgerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET)))
