"""Multi-agent homogeneous, OpenAI Agents SDK.

Mirror of langgraph_multi: supervisor + two stateless tool-partitioned
workers, same prompts and partition from multi_common. The supervisor's
delegation tools are FunctionTools whose handlers run a full worker
episode via a nested Runner.run.
"""

from __future__ import annotations

from . import register
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession


@register("openai_sdk", "multi_homogeneous")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    raise NotImplementedError  # TODO: implement after langgraph_multi is settled
