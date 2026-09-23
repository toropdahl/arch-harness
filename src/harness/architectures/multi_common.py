"""Shared building blocks for the multi-agent architectures.

Framework-agnostic on purpose: both the LangGraph and the OpenAI SDK
implementations use exactly this partition and these prompts, so any
result difference between them cannot come from prompt or role-design
differences.

Pattern: SUPERVISOR + TOOL-PARTITIONED WORKERS
  - supervisor: talks to the customer, holds the conversation, delegates.
    Has NO data tools, only the delegation tools (one per worker) plus
    escalation and think.
  - lookup worker: read-only tools (find_/get_/list_/search_/calculate).
  - transaction worker: state-changing tools (cancel_/modify_/exchange_/
    return_/book_/update_/send_).
  - workers are stateless per delegation: they receive one self-contained
    instruction, run their own tool loop, and return a text report.

`scripts/tools/check_partition.py` verifies the partition against the live
retail and airline environments.
"""

from __future__ import annotations

READ_PREFIXES = ("find_", "get_", "list_", "search_", "calculate")
WRITE_PREFIXES = ("cancel_", "exchange_", "modify_", "return_", "book_",
                  "update_", "send_")
SHARED_TOOLS = {"think"}                      # no-op scratchpad: every role
ORCHESTRATOR_TOOLS = {"transfer_to_human_agents"}  # escalation: supervisor only

# roles
SUPERVISOR = "supervisor"
LOOKUP = "lookup"
TRANSACTION = "transaction"

# extra partition groups (not roles: these are merged into role tool lists)
SHARED = "shared"
ORCHESTRATOR = "orchestrator"


def partition_tools(tools_info: list[dict]) -> dict[str, list[dict]]:
    """Split the domain's tool schemas into four groups.

        lookup        read-only data access   -> lookup worker
        transaction   state-changing          -> transaction worker
        shared        no-op (think)           -> every role
        orchestrator  escalation              -> supervisor

    The lookup/transaction split is strict: the transaction worker gets no
    read tools, so it must be told everything it needs by the supervisor.
    That is deliberate — it is what makes the architecture's coordination
    cost visible in the token counts. (Worth revisiting after first results.)

    Both prefix lists are explicit and anything unrecognized raises, so a
    future tau-bench version with new tool names fails loudly here rather
    than silently handing a tool to the wrong specialist.
    """
    groups: dict[str, list[dict]] = {
        LOOKUP: [], TRANSACTION: [], SHARED: [], ORCHESTRATOR: []
    }
    unassigned = []
    for info in tools_info:
        name = info["function"]["name"]
        if name in SHARED_TOOLS:
            groups[SHARED].append(info)
        elif name in ORCHESTRATOR_TOOLS:
            groups[ORCHESTRATOR].append(info)
        elif name.startswith(READ_PREFIXES):
            groups[LOOKUP].append(info)
        elif name.startswith(WRITE_PREFIXES):
            groups[TRANSACTION].append(info)
        else:
            unassigned.append(name)
    if unassigned:
        raise ValueError(f"tools not covered by partition rules: {unassigned}")
    return groups


def tools_for_role(groups: dict[str, list[dict]], role: str) -> list[dict]:
    """The domain tools one role may call.

    The supervisor holds no data tools; it can only escalate and think.
    Each worker holds its own half of the data tools, plus the shared ones.
    """
    if role == SUPERVISOR:
        return groups[ORCHESTRATOR] + groups[SHARED]
    if role in (LOOKUP, TRANSACTION):
        return groups[role] + groups[SHARED]
    raise ValueError(f"unknown role: {role!r}")


SUPERVISOR_PROMPT = """You are a customer service supervisor. You talk to \
the customer and you coordinate two specialist agents. You have no direct \
access to the customer database: every lookup and every change goes through \
your specialists. Your own tools are only for escalating to a human agent \
and for thinking out loud.

Your specialists:
- lookup agent: can read data (users, orders, products). Cannot change anything.
- transaction agent: can change data (cancel, modify, exchange, return). \
Cannot look anything up, so give it every ID and detail it needs.

How to work:
- Follow the domain policy below exactly.
- Delegate with clear, self-contained instructions. Specialists have no \
memory of previous delegations and cannot see your conversation with the \
customer, so include all relevant details each time.
- Verify facts via the lookup agent before making changes.
- When you need information from the customer, or when the work is done, \
reply to the customer in plain text.

# Domain policy

{wiki}"""

WORKER_PROMPT = """You are a specialist agent working for a customer \
service supervisor. Execute the supervisor's instruction using your tools, \
then report back concisely. Report facts exactly as returned by the tools. \
If you cannot complete the instruction with your tools, or you are missing \
required information, say precisely what is missing instead of guessing.

# Domain policy

{wiki}"""

DELEGATION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "call_lookup_agent",
            "description": (
                "Delegate a read-only task (find users, look up orders, "
                "products, prices) to the lookup specialist. It has no "
                "memory: include all context in the instruction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Self-contained instruction for the lookup agent.",
                    }
                },
                "required": ["instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_transaction_agent",
            "description": (
                "Delegate a state-changing task (cancel, modify, exchange, "
                "return) to the transaction specialist. It cannot look "
                "anything up: provide every ID, item, and payment detail."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Self-contained instruction for the transaction agent.",
                    }
                },
                "required": ["instruction"],
            },
        },
    },
]

WORKER_FOR_DELEGATION_TOOL = {
    "call_lookup_agent": LOOKUP,
    "call_transaction_agent": TRANSACTION,
}

MAX_WORKER_STEPS = 10  # tool-call budget per single delegation
