"""Stateful-worker arms, OpenAI Agents SDK (exploratory phase; not part of the
thesis runs). Mirror of langgraph_stateful: the same three memory modes, with
everything else shared with the stateless arms in openai_sdk_multi.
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
    """Workers keep their whole transcript, tool output included (no ledger:
    the tool output is already in their context)."""
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        WorkerMemory(MEMORY_FULL, char_budget=HISTORY_CHAR_BUDGET)))


@register("openai_sdk", "multi_stateful_digest")
def solve_stateful_digest(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """Workers keep only their own earlier instructions and reports."""
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        WorkerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET)))


@register("openai_sdk", "multi_stateful_ledger")
def solve_stateful_ledger(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """The digest plus the attempt ledger: the tool calls the worker has
    already tried and how each turned out."""
    asyncio.run(_solve_async(
        session, cfg, meters, STRICT,
        LedgerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET)))
