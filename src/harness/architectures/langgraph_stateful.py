"""Stateful-worker arms, LangGraph (exploratory phase; not part of the thesis runs).

Identical to the stateless arms in langgraph_multi except for what a worker
carries between delegations:

    multi_stateful_full     its entire transcript, bounded
    multi_stateful_digest   its own earlier instructions and reports, bounded
    multi_stateful_ledger   the digest plus a ledger of every tool call it has
                            already attempted and how each turned out

Retained history is capped (HISTORY_CHAR_BUDGET, oldest first). The ledger is
rebuilt from the session trajectory at each delegation and never stored, so it
cannot grow.
"""

from __future__ import annotations

from . import register
from .langgraph_multi import _solve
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


@register("langgraph", "multi_stateful_full")
def solve_stateful_full(session: TauSession, cfg: RunConfig,
                        meters: dict[str, ServingMeter]) -> None:
    """Workers keep their whole transcript, tool output included (no ledger:
    the tool output is already in their context)."""
    _solve(session, cfg, meters, STRICT,
           WorkerMemory(MEMORY_FULL, char_budget=HISTORY_CHAR_BUDGET))


@register("langgraph", "multi_stateful_digest")
def solve_stateful_digest(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """Workers keep only their own earlier instructions and reports."""
    _solve(session, cfg, meters, STRICT,
           WorkerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET))


@register("langgraph", "multi_stateful_ledger")
def solve_stateful_ledger(session: TauSession, cfg: RunConfig,
                          meters: dict[str, ServingMeter]) -> None:
    """The digest plus the attempt ledger: the tool calls the worker has
    already tried and how each turned out."""
    _solve(session, cfg, meters, STRICT,
           LedgerMemory(MEMORY_DIGEST, char_budget=HISTORY_CHAR_BUDGET))
