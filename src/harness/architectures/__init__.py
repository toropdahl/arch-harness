"""Architecture registry.

An architecture is a callable that plays one full episode against a
TauSession and returns nothing (the session records everything). It gets
its LLM access exclusively through metered clients so all token/latency
measurement stays at the serving layer.

Registry key: (framework, architecture) -> solve function.
"""

from __future__ import annotations

from typing import Callable

from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession

SolveFn = Callable[[TauSession, RunConfig, dict[str, ServingMeter]], None]


# --- step budgets, stated in model calls -----------------------------------
# The two frameworks count budgets in different units, so expressing the limit
# directly in either one silently gives the arms unequal rope: LangGraph's
# recursion_limit counts graph steps (a tool call is two: the model decides,
# the tool node runs) while the SDK's max_turns counts AI invocations. With
# both set to 70, the SDK agent got twice the model calls, and it recorded
# zero budget deaths where LangGraph recorded one per arm.
#
# The budget is therefore defined once, in model calls, and converted here.
# Both frameworks import these, so the two cannot drift apart.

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

_REGISTRY: dict[tuple[str, str], SolveFn] = {}


def register(framework: str, architecture: str):
    def deco(fn: SolveFn) -> SolveFn:
        _REGISTRY[(framework, architecture)] = fn
        return fn
    return deco


def get_solver(framework: str, architecture: str) -> SolveFn:
    # import implementations lazily so a missing optional dep only breaks
    # the runs that need it
    if framework == "langgraph":
        from . import langgraph_single, langgraph_multi  # noqa: F401
    elif framework == "openai_sdk":
        from . import openai_sdk_single, openai_sdk_multi  # noqa: F401
    try:
        return _REGISTRY[(framework, architecture)]
    except KeyError:
        raise ValueError(
            f"no solver registered for framework={framework!r}, "
            f"architecture={architecture!r}; available: {sorted(_REGISTRY)}"
        )
