"""Budgets and caps. Every number here is a stated experiment parameter.

Three separate ceilings, which is one more than is obvious:

    MAX_WORKER_STEPS   tool calls inside ONE delegation
    MAX_DELEGATIONS    delegations in ONE episode
    agent_call_budget  model calls one agent may make in one customer turn

The middle one was missing, and its absence was not bounded by the other two:
a delegation costs the supervisor a single model call while spending up to
MAX_WORKER_STEPS inside a worker, so a 70-call supervisor budget permitted
~1120 LLM calls per customer turn. Observed worst case before the cap: 73
delegations, 1204 LLM calls, 4.59M prompt tokens, $0.39, 23 minutes -- for an
episode that failed. No successful episode in any arm has ever used more than
17 delegations (95th percentile of successes: 14).
"""

from __future__ import annotations

# Tool-call budget for one delegation. Set from the observed distribution: the
# median SUCCESSFUL delegation uses 1 tool call and the 90th percentile uses
# 10, while 23.4% of all delegations ran to the old ceiling of 15 -- those are
# thrashing, not working. 10 covers 93.6% of successful delegations and cuts
# the per-episode ceiling from 320 worker calls to 220.
#
# A task needing more reads than this is not blocked: the supervisor can split
# it across delegations, which the coordination protocol already asks for.
MAX_WORKER_STEPS = 10

# Delegations per episode. Set from the observed distribution: the most any
# successful episode has used is 17, so 20 never blocks a path that works,
# while cutting the pathological tail by ~4x.
MAX_DELEGATIONS = 20


# Fan-out lookup (multi_fanout). The base multi arm moves the read load off the
# leader but not off the lookup worker: one delegation reads a user and all
# their orders, so at 8000 padding tokens the lookup worker peaked at a median
# 61k prompt tokens against the single agent's 66k (qwen l2, 2026-10-28). The
# load was relocated, not spread. Fan-out sends one entity per worker:
#
#   FANOUT_MAX_TASKS        sub-tasks in one call_lookup_agents call
#   FANOUT_WORKER_STEPS     tool calls one sub-task may make, counted per
#                           call (ToolCallBudget), so parallel calls in one
#                           turn cannot exceed it. 2 covers the longest
#                           single-entity lookup (find_user_id +
#                           get_user_details, or list_all_product_types +
#                           get_product_details). Lowered from 4 after the
#                           smoke run: a padded read costs ~14k real tokens at
#                           pad 8000 (not 8k), so 4 reads reached 61k, and at
#                           pad 16000 would approach the 131k window.
#   FANOUT_DELEGATION_FACTOR  each sub-task is logged as a delegation, and one
#                           fat lookup becomes several thin ones, so the
#                           per-episode cap is scaled. The spend ceiling in
#                           worker steps stays below the base arm's:
#                           40 x 2 = 80 < 20 x 10 = 200.
FANOUT_MAX_TASKS = 6
FANOUT_WORKER_STEPS = 2
FANOUT_DELEGATION_FACTOR = 2


def agent_call_budget(max_turns: int) -> int:
    """Model calls one agent may make within a single customer turn."""
    return 2 * max_turns + 10


def langgraph_recursion_limit(max_turns: int) -> int:
    """agent_call_budget in LangGraph graph steps: each model call may be
    followed by a tool node, plus one final step."""
    return 2 * agent_call_budget(max_turns) + 1


def sdk_max_turns(max_turns: int) -> int:
    """agent_call_budget in SDK turns: one turn is one AI invocation."""
    return agent_call_budget(max_turns)


def worker_step_limit_langgraph() -> int:
    """MAX_WORKER_STEPS in LangGraph graph steps."""
    return 2 * MAX_WORKER_STEPS + 1


def fanout_step_limit_langgraph() -> int:
    """FANOUT_WORKER_STEPS in LangGraph graph steps."""
    return 2 * FANOUT_WORKER_STEPS + 1


def worker_max_turns_sdk() -> int:
    """MAX_WORKER_STEPS in SDK turns (one turn is one AI invocation)."""
    return MAX_WORKER_STEPS + 1
