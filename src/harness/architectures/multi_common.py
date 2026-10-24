"""Public surface for the multi-agent architectures.

Everything both frameworks need, in one import, so the LangGraph and OpenAI SDK
solvers provably share their roles, tool partition, policy slices, prompts and
memory semantics. A difference in results therefore cannot come from any of
those.

The implementation lives in four focused modules:

    roles.py    which agents exist, which tools each may call, tool layouts
    policy.py   slicing the tau-bench domain policy per role
    memory.py   what a worker carries from one delegation to the next
    prompts.py  the text every agent sees, including the shared protocol

Budgets and caps are in limits.py, re-exported through this module's package.

The experiment axes, each a single switch:

    layout   STRICT / ORCHESTRATOR_WRITES / TRANSACTION_READS /
             TRANSACTION_VERIFY
             -- what read access does the write-capable agent have?
    memory   MEMORY_NONE / MEMORY_DIGEST / MEMORY_FULL
             -- what does a worker remember between delegations?

`scripts/tools/check_partition.py` verifies the partition against the live
retail and airline environments; `scripts/tools/show_agents.py` prints what
every agent sees under any (layout, memory) pair, offline.
"""

from __future__ import annotations

from .limits import MAX_DELEGATIONS, MAX_WORKER_STEPS
from .memory import (
    MEMORY_DIGEST,
    MEMORY_FULL,
    MEMORY_MODES,
    MEMORY_NONE,
    WorkerMemory,
)
from .policy import policy_for_role, split_policy
from .prompts import (
    COORDINATION_PROTOCOL,
    COORDINATION_PROTOCOL_TEMPLATE,
    SUPERVISOR_PROMPT,
    SUPERVISOR_PROMPT_ORCHESTRATOR_WRITES,
    WORKER_PROMPT,
    WORKER_ROLE_FRAME,
    coordination_protocol,
    supervisor_prompt,
    worker_prompt,
)
from .roles import (
    DELEGATION_TOOLS,
    LOOKUP,
    ORCHESTRATOR,
    ORCHESTRATOR_TOOLS,
    ORCHESTRATOR_WRITES,
    READ_PREFIXES,
    SHARED,
    SHARED_TOOLS,
    STRICT,
    SUPERVISOR,
    TRANSACTION,
    TRANSACTION_READS,
    TRANSACTION_VERIFY,
    VERIFY_TOOLS,
    WORKER_FOR_DELEGATION_TOOL,
    WORKERS_FOR_LAYOUT,
    WRITE_PREFIXES,
    delegation_tools_for_layout,
    partition_tools,
    tools_for_role,
)

__all__ = [
    # roles, partition, layouts
    "READ_PREFIXES", "WRITE_PREFIXES", "SHARED_TOOLS", "ORCHESTRATOR_TOOLS",
    "SUPERVISOR", "LOOKUP", "TRANSACTION", "SHARED", "ORCHESTRATOR",
    "STRICT", "ORCHESTRATOR_WRITES", "TRANSACTION_READS",
    "TRANSACTION_VERIFY", "VERIFY_TOOLS",
    "WORKERS_FOR_LAYOUT", "DELEGATION_TOOLS", "WORKER_FOR_DELEGATION_TOOL",
    "partition_tools", "tools_for_role", "delegation_tools_for_layout",
    # policy
    "split_policy", "policy_for_role",
    # memory
    "MEMORY_NONE", "MEMORY_DIGEST", "MEMORY_FULL", "MEMORY_MODES",
    "WorkerMemory",
    # prompts
    "WORKER_ROLE_FRAME", "WORKER_PROMPT", "SUPERVISOR_PROMPT",
    "SUPERVISOR_PROMPT_ORCHESTRATOR_WRITES", "COORDINATION_PROTOCOL",
    "COORDINATION_PROTOCOL_TEMPLATE", "coordination_protocol",
    "worker_prompt", "supervisor_prompt",
    # limits
    "MAX_WORKER_STEPS", "MAX_DELEGATIONS",
]
