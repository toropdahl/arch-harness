"""Everything the multi-agent solvers of both frameworks share, in one import.

Roles and the tool partition (roles.py), policy slices (policy.py), worker
memory (memory.py) and prompts (prompts.py) all come through here, so the
LangGraph and Agents SDK solvers cannot differ in any of them.
scripts/tools/check_partition.py checks the partition against the live
environments; scripts/tools/show_agents.py prints what every agent sees.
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
