"""Shared building blocks for the multi-agent architectures.

Framework-agnostic on purpose: both the LangGraph and the OpenAI SDK
implementations use exactly this partition and these prompts, so any
result difference between them cannot come from prompt or role-design
differences.

Pattern: SUPERVISOR + TOOL-PARTITIONED WORKERS
  - supervisor: talks to the customer, holds the conversation, delegates.
    Has NO domain tools, only delegation tools (one per worker).
  - lookup worker: read-only tools (find_/get_/list_/calculate).
  - transaction worker: state-changing tools (cancel_/modify_/exchange_/
    return_/...). 
  - workers are stateless per delegation: they receive one self-contained
    instruction, run their own tool loop, and return a text report.
"""

from __future__ import annotations

READ_PREFIXES = ("find_", "get_", "list_", "search_", "calculate", "think")

# roles
SUPERVISOR = "supervisor"
LOOKUP = "lookup"
TRANSACTION = "transaction"


def partition_tools(tools_info: list[dict]) -> dict[str, list[dict]]:
    """Split the domain's tool schemas between the two workers.

    Read-only tools -> lookup worker; everything else (state-changing)
    -> transaction worker. The transaction worker also gets read tools?
    No: strict partition. It must ask the supervisor for any data it is
    missing, which is part of what makes the architecture's coordination
    cost visible. (Design choice worth revisiting after first results.)
    """
    parts: dict[str, list[dict]] = {LOOKUP: [], TRANSACTION: []}
    for info in tools_info:
        name = info["function"]["name"]
        if name.startswith(READ_PREFIXES):
            parts[LOOKUP].append(info)
        else:
            parts[TRANSACTION].append(info)
    return parts


SUPERVISOR_PROMPT = """You are a customer service supervisor. You talk to \
the customer and you coordinate two specialist agents. You have no direct \
access to the database; all lookups and changes go through your specialists.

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
