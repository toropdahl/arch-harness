"""Multi-agent homogeneous, LangGraph.

Supervisor + two stateless tool-partitioned workers (see multi_common).

Shape of an episode:

    outer loop (same as single-agent):
        supervisor runs until it produces plain text        <- _supervisor_loop
            its "tools" are the two delegation tools;
            each delegation tool call runs a full worker episode
                worker runs its own tool loop               <- _run_worker
                and returns a text report to the supervisor
        supervisor's plain text -> session.respond() -> user reply
        repeat until user stops or turn cap

All roles use the same model in the homogeneous variant, but each role has
its own ServingMeter, so cost per role is logged separately.
"""

from __future__ import annotations

from . import register
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .multi_common import (
    DELEGATION_TOOLS,
    LOOKUP,
    MAX_WORKER_STEPS,
    SUPERVISOR,
    SUPERVISOR_PROMPT,
    TRANSACTION,
    WORKER_FOR_DELEGATION_TOOL,
    WORKER_PROMPT,
    partition_tools,
)


def _make_llm(cfg: RunConfig, role: str, meters: dict[str, ServingMeter]):
    """One ChatOpenAI per role, each with its own metered HTTP client.

    - model spec: cfg.models[role] if defined, else the 'agent' spec
      (homogeneous: one spec shared by all roles; heterogeneous: add
      per-role specs in the YAML, no code change here)
    - meter: registered into the shared `meters` dict under the role name,
      so the runner logs supervisor/worker costs separately
    """
    from .langgraph_single import make_metered_llm

    spec = cfg.models.get(role, cfg.models["agent"])
    if role not in meters:
        meters[role] = ServingMeter(role=role, model=spec.name)
    return make_metered_llm(spec, meters[role])


def _run_worker(role: str, instruction: str, session: TauSession,
                tools_info: list[dict], llm) -> str:
    """One stateless worker delegation: system prompt + instruction,
    tool loop over the worker's tool subset (through session.call_tool),
    at most MAX_WORKER_STEPS tool calls, returns the worker's text report."""
    raise NotImplementedError  # TODO(step 2): implement worker logic


def _supervisor_loop(messages, llm, session: TauSession, cfg: RunConfig,
                     worker_llms, worker_tools) -> str:
    """Run the supervisor until it produces plain text (its reply to the
    customer). Delegation tool calls are executed by _run_worker and their
    reports appended as tool results."""
    raise NotImplementedError  # TODO(step 3): implement supervisor logic


@register("langgraph", "multi_homogeneous")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    raise NotImplementedError  # TODO(step 4): wire it all together
