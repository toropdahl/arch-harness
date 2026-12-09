"""Budgets and caps, each a stated experiment parameter.

    MAX_WORKER_STEPS   tool calls inside one delegation
    MAX_DELEGATIONS    delegations in one episode
    agent_call_budget  model calls one agent may make in one customer turn

The delegation cap is needed because the other two do not bound it: a delegation
costs the supervisor one model call but up to MAX_WORKER_STEPS inside a worker.
"""

from __future__ import annotations

# Tool calls per delegation. Most successful delegations need one and 94% need
# at most 10; delegations that ran to a higher cap were looping, not working. A
# task that needs more reads can be split across delegations.
MAX_WORKER_STEPS = 10

# Delegations per episode. No successful episode used more than 17, so 20 never
# blocks a working path but stops runaways.
MAX_DELEGATIONS = 20


# Fan-out (multi_fanout) gives every looked-up entity its own worker, because a
# single lookup worker otherwise carries almost the single agent's padded load.
#   FANOUT_MAX_TASKS          sub-tasks in one call_lookup_agents call
#   FANOUT_WORKER_STEPS       tool calls per sub-task: enough for the longest
#                             one-entity lookup (find_user_id + get_user_details,
#                             or list_all_product_types + get_product_details)
#   FANOUT_DELEGATION_FACTOR  every sub-task counts as a delegation, so the
#                             per-episode cap is scaled by this factor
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


def worker_max_turns_sdk() -> int:
    """MAX_WORKER_STEPS in SDK turns (one turn is one AI invocation)."""
    return MAX_WORKER_STEPS + 1
