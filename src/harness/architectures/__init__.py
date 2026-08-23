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
