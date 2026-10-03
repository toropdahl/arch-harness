"""Shared building blocks for the multi-agent architectures.

Framework-agnostic on purpose: both the LangGraph and the OpenAI SDK
implementations use exactly this partition and these prompts, so any
result difference between them cannot come from prompt or role-design
differences.

Pattern: SUPERVISOR + TOOL-PARTITIONED WORKERS. Workers are stateless per
delegation: they receive one self-contained instruction, run their own tool
loop, and return a text report.

Two tool layouts differ only in where write authority sits, so a result
difference between them is attributable to that one choice:

  strict (STRICT)
    supervisor has no data tools at all; a lookup worker holds the read tools
    and a transaction worker holds the write tools. Every fact and every
    mutation crosses the prose boundary between agents.

  orchestrator writes (ORCHESTRATOR_WRITES)
    supervisor holds the write tools and commits ids straight from its own
    context; only the lookup worker remains, absorbing the verbose read
    traffic. There is no transaction worker.

Three things here are deliberately shared by both frameworks and both
layouts, so neither can explain a difference in results: the tool partition,
the role-specific policy slices, and COORDINATION_PROTOCOL -- the contract
both sides of every hand-off are shown.

Helper scripts:
    scripts/tools/check_partition.py  partition is complete and disjoint
    scripts/tools/dump_wiki.py        write each domain policy out to read
    scripts/tools/show_agents.py      what every agent sees, offline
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
    transaction_reads    as strict, but the transaction worker also holds the
                         read tools, so it can satisfy the policy's
                         read-before-write requirement itself.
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
        return groups[TRANSACTION] + shared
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

{protocol}

# Domain policy

{wiki}"""

WORKER_PROMPT = """{role_frame}
Execute the supervisor's instruction using your tools, then report back. \
Quote facts exactly as the tools returned them -- including every id \
verbatim -- rather than paraphrasing them.

{protocol}

# Domain policy

{wiki}"""

# Under orchestrator_writes the supervisor DOES hold the write tools, so the
# strict prompt's "no direct access to the database" would be a lie. Same
# structure, different truth, so the arms stay comparable.
SUPERVISOR_PROMPT_ORCHESTRATOR_WRITES = """You are a customer service agent. \
You talk to the customer and you make all changes to the database yourself. \
You have one specialist working for you.

Your specialist:
- lookup agent: reads data (users, orders, products, prices). It cannot change \
anything. Use it for every lookup, and it will quote ids back to you verbatim.

Your own tools change data (cancel, modify, exchange, return), escalate to a \
human agent, and let you think out loud.

How to work:
- Follow the domain policy below exactly.
- Delegate lookups with clear, self-contained instructions. The lookup agent \
has no memory of previous delegations and cannot see your conversation with \
the customer, so include all relevant details each time.
- Never invent an id. Every id you pass to a tool must have come from the \
lookup agent or from the customer. If you do not have one, ask for it.
- Make the change yourself once you hold the exact ids. Several actions can \
only be performed once per order, so get them right the first time.
- When you need information from the customer, or when the work is done, \
reply to the customer in plain text.

{protocol}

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

# Tool-call budget for one delegation. The most read-heavy task in the retail
# test split needs 12 ground-truth reads, so 10 made 4/115 tasks unsolvable in
# a single delegation regardless of agent behaviour. 15 covers the worst case
# with modest room for exploration.
MAX_WORKER_STEPS = 15


# --- tool layouts -----------------------------------------------------------
# Where write authority sits. One axis, two settled points; the arms differ
# only by this value, so a result difference is attributable to it.
# The axis is: does the write-capable agent have read access?
STRICT = "strict"                        # no  -- transaction worker cannot read
ORCHESTRATOR_WRITES = "orchestrator_writes"   # indirectly -- supervisor writes,
#                                               and gets data via lookup prose
TRANSACTION_READS = "transaction_reads"  # yes -- transaction worker reads too

WORKERS_FOR_LAYOUT = {
    STRICT: (LOOKUP, TRANSACTION),
    ORCHESTRATOR_WRITES: (LOOKUP,),
    TRANSACTION_READS: (LOOKUP, TRANSACTION),
}


def delegation_tools_for_layout(layout: str) -> list[dict]:
    """Only advertise a delegation tool for a worker that actually exists."""
    workers = WORKERS_FOR_LAYOUT[layout]
    return [t for t in DELEGATION_TOOLS
            if WORKER_FOR_DELEGATION_TOOL[t["function"]["name"]] in workers]


# --- role-specific domain policy -------------------------------------------
# The tau-bench wiki is written in second person to the ONE agent talking to
# the customer. Handing it verbatim to a worker is what produced the observed
# deadlock: the transaction worker read "you have to authenticate the user
# identity" and demanded an email address from the supervisor, using tools it
# does not have (find_user_id_* are lookup tools). It then repeated that
# refusal until the supervisor exhausted its own step budget.
#
# The policy text itself is benchmark content and is NOT rewritten here --
# altering domain facts would invalidate the comparison. Instead:
#   * workers never receive the conversational preamble (where both
#     authentication rules live, and nowhere else)
#   * the lookup worker gets only the domain-fact section
#   * a role frame tells the worker how to read the second-person language
#     that remains in the action sections ("the user must confirm ...")

def split_policy(wiki: str) -> tuple[str, dict[str, str]]:
    """Split a wiki into (conversational preamble, {heading: section text}).

    Sections are level-2 headings; deeper headings stay inside their parent.
    Everything before the first level-2 heading is the preamble.
    """
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in wiki.splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            current = stripped[3:].strip()
            sections[current] = []
        elif current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    return ("\n".join(preamble).strip(),
            {k: "\n".join(v).strip() for k, v in sections.items()})


def _domain_facts_key(sections: dict[str, str]) -> str | None:
    """The section carrying neutral domain facts ("Domain basic" in retail,
    "Domain Basic" in airline). Falls back to the first section."""
    for key in sections:
        if "domain basic" in key.lower():
            return key
    return next(iter(sections), None)


def policy_for_role(role: str, wiki: str) -> str:
    """The slice of the domain policy a role should actually be given.

    supervisor   the full policy, unchanged -- it genuinely IS the agent the
                 preamble addresses: it authenticates, holds the conversation,
                 obtains confirmation and decides on escalation.
    lookup       domain facts only. It reads data; none of the action policy
                 or conversational policy applies to it.
    transaction  domain facts + the action sections, WITHOUT the preamble, so
                 it keeps the rules that constrain a write (legal statuses,
                 required fields, once-only actions) and loses the
                 instruction to authenticate a customer it cannot talk to.
    """
    if role == SUPERVISOR:
        return wiki
    _, sections = split_policy(wiki)
    facts_key = _domain_facts_key(sections)
    if role == LOOKUP:
        return (f"## {facts_key}\n\n{sections[facts_key]}"
                if facts_key else wiki)
    if role == TRANSACTION:
        return "\n\n".join(f"## {k}\n\n{v}" for k, v in sections.items())
    raise ValueError(f"unknown role: {role!r}")


WORKER_ROLE_FRAME = """You are a specialist agent executing one instruction \
for a customer service supervisor. You are NOT talking to a customer and you \
never will be.

Read the domain policy below with that in mind:
- The supervisor has already authenticated the customer. Never ask for an \
email address, a name, a zip code, or any identity detail.
- The supervisor has already obtained the customer's explicit confirmation. \
Where the policy says the user must confirm something, treat that as done.
- Where the policy says the user must provide a value, that value must reach \
you in the instruction. If it is missing, do NOT guess or invent one: stop and \
report exactly which field you are missing.
- If a tool returns an error, do not repeat the identical call. Report the \
error text verbatim and say what you need in order to retry.
"""

# --- the coordination contract ---------------------------------------------
# Both sides of every hand-off are shown THIS SAME text. That is what makes it
# a protocol rather than two independently written prompts: the supervisor and
# the specialists agree in advance on what a delegation must contain and what a
# report must look like.
#
# Every rule here is role-general -- about how the parts of the system address
# each other -- not about any particular task or product. It was written
# against failures observed on the dev split: identifiers paraphrased into
# descriptions and then invented, identical instructions resent dozens of
# times, identical failing tool calls repeated until a budget ran out, and
# specialists asking a customer they cannot reach for authentication.

COORDINATION_PROTOCOL = """# Coordination protocol

This system is a supervisor plus one or more specialist agents. Both sides
follow these rules exactly; they are not suggestions.

## Identifiers
- Every id in this domain is opaque: user ids, order ids, item ids, product
  ids, payment method ids. They cannot be guessed, derived from a name, or
  recognised from a description.
- Quote every id exactly as a tool returned it. Never replace an id with a
  description ("the smart thermostat"), and never send a description where an
  id is required.
- Never invent an id or a value. If you do not have one, obtain it. If you
  cannot obtain it, say so explicitly.

## Delegating (what the supervisor sends)
- One self-contained instruction per delegation. A specialist has no memory of
  earlier delegations and cannot see your conversation with the customer.
- An instruction that asks for a change must already contain every id and
  value the action requires, quoted verbatim. If one is missing, look it up
  before delegating the change.
- Never send the same instruction twice. If a specialist reports a problem,
  change what you send: supply the missing value, look it up, or ask the
  customer. Repeating an instruction cannot change the outcome.
- A report of STATUS: BLOCKED obliges you to act on it. Resolve every field
  listed under MISSING -- obtain it from a lookup, or from the customer --
  before you delegate that action again. You may not delegate the same action
  while any MISSING field is still unresolved.

## Irreversible actions
- Several actions can be performed only once per order and cannot be undone.
  A wrong one is permanent: it locks the order and the request can no longer
  be completed.
- Before any such action, confirm by lookup that the order is in the status
  the policy requires, and that every id you are about to use came from tool
  output rather than from a description.
- Never perform a write in order to discover whether it will work. If you are
  not certain of the status and the ids, look them up first.

## Reporting (what a specialist sends back)
Reply with exactly these three lines, in this order, and nothing else:

STATUS: DONE or BLOCKED or ERROR
FACTS: every value relevant to the instruction, ids verbatim; or NONE
MISSING: the exact fields you need in order to proceed; or NONE

Rules for the three lines:
- STATUS: BLOCKED requires MISSING to name at least one concrete field, such
  as "status of order #W0000000" or "payment method id". BLOCKED together with
  MISSING: NONE is not a valid report -- if nothing is missing you are either
  DONE or in ERROR.
- MISSING may only name data obtainable from the tools. Never ask for a
  customer's identity -- no name, email or zip code. The customer has already
  been authenticated and you will never be given those details.
- No greetings, no summaries, no questions addressed to a customer.

## Errors
- If a tool returns an error, do not repeat the identical call. Either change
  the arguments because you now have better information, or stop and report
  STATUS: BLOCKED with the error text in FACTS.
- A no-op scratchpad tool never changes anything. Calling it repeatedly makes
  no progress.
"""


def worker_prompt(role: str, wiki: str) -> str:
    """Assemble a specialist's full system prompt."""
    return WORKER_PROMPT.format(
        role_frame=WORKER_ROLE_FRAME,
        protocol=COORDINATION_PROTOCOL,
        wiki=policy_for_role(role, wiki),
    )


def supervisor_prompt(layout: str, wiki: str) -> str:
    """Assemble the supervisor's full system prompt for a tool layout."""
    template = (SUPERVISOR_PROMPT_ORCHESTRATOR_WRITES
                if layout == ORCHESTRATOR_WRITES else SUPERVISOR_PROMPT)
    return template.format(
        protocol=COORDINATION_PROTOCOL,
        wiki=policy_for_role(SUPERVISOR, wiki),
    )
