"""Roles, the tool partition and the tool layouts, shared by both frameworks.

Defines which agents exist (supervisor and workers, or triage and action for
the handoff arm) and which tools each may call. A layout decides whether the
write-capable worker can read; under STRICT, the thesis setting, the transaction
worker has no read tools and acts on the supervisor's instruction.
"""

from __future__ import annotations


# Tools are partitioned by name prefix; partition_tools raises on any tool that
# matches neither list, so a new tau-bench tool cannot land in the wrong group.
READ_PREFIXES = ("find_", "get_", "list_", "search_", "calculate")
WRITE_PREFIXES = ("cancel_", "exchange_", "modify_", "return_", "book_",
                  "update_", "send_")

# Tools every role gets; both are pure functions without database access.
#   think      a no-op scratchpad
#   calculate  arithmetic, shared so that the agent writing the customer's reply
#              can compute totals without a delegation
SHARED_TOOLS = {"think", "calculate"}
ORCHESTRATOR_TOOLS = {"transfer_to_human_agents"}  # escalation: supervisor only

# Roles
SUPERVISOR = "supervisor"
LOOKUP = "lookup"
TRANSACTION = "transaction"

# Partition groups that are merged into the roles' tool lists (not roles)
SHARED = "shared"
ORCHESTRATOR = "orchestrator"


def partition_tools(tools_info: list[dict]) -> dict[str, list[dict]]:
    """Split the domain's tool schemas into four groups.

        lookup        read-only data access   -> lookup worker
        transaction   state-changing          -> transaction worker
        shared        think, calculate        -> every role
        orchestrator  escalation              -> supervisor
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


def tools_for_role(groups: dict[str, list[dict]], role: str,
                   layout: str = "strict") -> list[dict]:
    """The domain tools one role may call, under the given tool layout.

    strict               supervisor holds no data tools; each worker holds its
                         own half. Every fact and every mutation crosses the
                         prose boundary between them, and the transaction
                         worker cannot verify anything before it writes.
    orchestrator_writes  supervisor holds the write tools, so it commits exact
                         ids straight from its own context; the lookup worker
                         still absorbs the verbose read traffic.
    transaction_reads    as strict, but the transaction worker also holds ALL
                         read tools, so it can satisfy the policy's
                         read-before-write requirement itself.
    transaction_verify   as transaction_reads, but only the reads that verify
                         preconditions on the entities it mutates. Discovery
                         (find_user_id_by_*) and catalog browsing
                         (list_all_product_types) stay with lookup.
    """
    shared = groups[SHARED]
    if role == SUPERVISOR:
        base = groups[ORCHESTRATOR] + shared
        if layout == ORCHESTRATOR_WRITES:
            return groups[TRANSACTION] + base
        return base
    if role == LOOKUP:
        return groups[LOOKUP] + shared
    if role == TRANSACTION:
        if layout == ORCHESTRATOR_WRITES:
            raise ValueError(
                "no transaction worker exists under orchestrator_writes")
        if layout == TRANSACTION_READS:
            # the domain policy requires checking an order's status before
            # modifying it; under STRICT this role cannot comply, so it writes
            # on unverified data. Here it can verify first.
            return groups[TRANSACTION] + groups[LOOKUP] + shared
        if layout == TRANSACTION_VERIFY:
            # only the reads that check preconditions on what it mutates;
            # discovery and catalog browsing stay with the lookup worker
            verify = [t for t in groups[LOOKUP]
                      if t["function"]["name"] in VERIFY_TOOLS]
            return groups[TRANSACTION] + verify + shared
        return groups[TRANSACTION] + shared
    raise ValueError(f"unknown role: {role!r}")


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


# Tool layouts: does the write-capable agent have read access?
STRICT = "strict"                            # no: the transaction worker cannot read
ORCHESTRATOR_WRITES = "orchestrator_writes"  # indirectly: the supervisor writes
TRANSACTION_READS = "transaction_reads"      # yes: every read tool
TRANSACTION_VERIFY = "transaction_verify"    # only the reads in VERIFY_TOOLS

# The reads that check the state of what a write-capable agent is about to
# change. Airline has no get-flight tool, so its flight searches are how a flight
# is checked before booking. Discovery and browsing (find_user_id_*, list_all_*)
# stay with the lookup worker or the triage agent.
VERIFY_TOOLS = {"get_order_details", "get_user_details", "get_product_details",
                "get_reservation_details", "search_direct_flight",
                "search_onestop_flight"}


WORKERS_FOR_LAYOUT = {
    STRICT: (LOOKUP, TRANSACTION),
    ORCHESTRATOR_WRITES: (LOOKUP,),
    TRANSACTION_READS: (LOOKUP, TRANSACTION),
    TRANSACTION_VERIFY: (LOOKUP, TRANSACTION),
}


# multi_handoff roles. No supervisor: both agents talk to the customer, one at
# a time, and pass the conversation between them. The split is by phase of the
# request rather than by read/write:
#   triage  authenticates, finds out what the customer wants, and does the
#           discovery reads (find a user, browse orders and the catalog)
#   action  makes the change, after checking the state of exactly the entities
#           it touches (VERIFY_TOOLS), as transaction_verify does
TRIAGE = "triage"
ACTION = "action"

# named transfer_to_<agent>, the Agents SDK's default handoff tool name
HANDOFF_TOOL_FOR = {TRIAGE: "transfer_to_action_agent",
                    ACTION: "transfer_to_triage_agent"}


def tools_for_handoff_role(groups: dict[str, list[dict]],
                           role: str) -> list[dict]:
    """The domain tools one multi_handoff agent may call. Both may escalate,
    since both talk to the customer."""
    base = groups[ORCHESTRATOR] + groups[SHARED]
    if role == TRIAGE:
        return groups[LOOKUP] + base
    if role == ACTION:
        verify = [t for t in groups[LOOKUP]
                  if t["function"]["name"] in VERIFY_TOOLS]
        return groups[TRANSACTION] + verify + base
    raise ValueError(f"unknown handoff role: {role!r}")


# DELEGATION_TOOLS' descriptions in airline's terms; same names and schemas
_AIRLINE_DELEGATION_DESCRIPTIONS = {
    "call_lookup_agent": (
        "Delegate a read-only task (look up users, reservations, flights, "
        "airports) to the lookup specialist. It has no memory: include all "
        "context in the instruction."),
    "call_transaction_agent": (
        "Delegate a state-changing task (book, cancel, change flights, "
        "baggage or passengers, send a certificate) to the transaction "
        "specialist. It cannot look anything up: provide every ID, flight, "
        "passenger and payment detail."),
}


def delegation_tools_for_layout(layout: str,
                                domain: str = "retail") -> list[dict]:
    """Only advertise a delegation tool for a worker that actually exists."""
    workers = WORKERS_FOR_LAYOUT[layout]
    tools = [t for t in DELEGATION_TOOLS
             if WORKER_FOR_DELEGATION_TOOL[t["function"]["name"]] in workers]
    if domain == "retail":
        return tools
    out = []
    for t in tools:
        fn = dict(t["function"])
        fn["description"] = _AIRLINE_DELEGATION_DESCRIPTIONS[fn["name"]]
        out.append({**t, "function": fn})
    return out
