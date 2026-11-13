"""The text every agent actually sees.

Three things are assembled here and nowhere else: the role frame telling a
worker it is not talking to a customer, the coordination protocol shown to BOTH
sides of every hand-off, and the role-specific policy slice.

Assembly goes through worker_prompt() / supervisor_prompt() only. Formatting a
template directly is what previously broke a solver when a placeholder was
added, and centralising it is what lets a test assert the two frameworks show
byte-identical prompts.

The protocol's statement about what workers remember is generated from the
memory mode: a contract that described the system falsely would have the
supervisor coordinating against a wrong model of it.
"""

from __future__ import annotations

from .memory import MEMORY_DIGEST, MEMORY_FULL, MEMORY_NONE
from .policy import policy_for_role
from .limits import FANOUT_MAX_TASKS
from .roles import (ACTION, HANDOFF_TOOL_FOR, TRIAGE, ORCHESTRATOR_WRITES,
                    SUPERVISOR)


SUPERVISOR_PROMPT = """You are a customer service supervisor. You talk to \
the customer and you coordinate two specialist agents. You have no direct \
access to the customer database: every lookup and every change goes through \
your specialists. Your own tools are only for escalating to a human agent \
and for thinking out loud.

Your specialists:
{specialists}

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


_MEMORY_RULE = {
    MEMORY_NONE: (
        "A specialist has no memory of\n  earlier delegations and cannot see "
        "your conversation with the customer."),
    MEMORY_FULL: (
        "A specialist remembers its own\n  earlier delegations in this "
        "conversation, including the tool output it\n  saw, but it cannot see "
        "your conversation with the customer."),
    MEMORY_DIGEST: (
        "A specialist remembers the\n  instructions you sent it earlier and "
        "the reports it sent back, but not\n  the tool output behind them, and "
        "it cannot see your conversation with\n  the customer."),
}


_MEMORY_FRAME = {
    MEMORY_NONE: "",
    MEMORY_FULL: (
        "- You remember your own earlier work in this conversation, including "
        "the\n  tool output you saw. You may rely on facts you already "
        "retrieved, but\n  still quote every id exactly as the tool returned "
        "it.\n"),
    MEMORY_DIGEST: (
        "- You remember the instructions you were sent earlier and the reports "
        "you\n  sent back, but not the raw tool output behind them. If you "
        "need an exact\n  value again, look it up again rather than recalling "
        "it.\n"),
}


COORDINATION_PROTOCOL_TEMPLATE = """# Coordination protocol

This system is a supervisor plus one or more specialist agents. Both sides
follow these rules exactly; they are not suggestions.

## Identifiers
{ids_opaque}
- Quote every id exactly as a tool returned it. Never replace an id with a
  description ({id_example}), and never send a description where an
  id is required.
- Never invent an id or a value. If you do not have one, obtain it. If you
  cannot obtain it, say so explicitly.

## Delegating (what the supervisor sends)
- One self-contained instruction per delegation. {memory_rule}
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
{irreversible}

## Reporting (what a specialist sends back)
Reply with exactly these three lines, in this order, and nothing else:

STATUS: DONE or BLOCKED or ERROR
FACTS: every value relevant to the instruction, ids verbatim; or NONE
MISSING: the exact fields you need in order to proceed; or NONE

Rules for the three lines:
- STATUS: BLOCKED requires MISSING to name at least one concrete field, such
  as {blocked_example} or "payment method id". BLOCKED together with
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


# The domain's own nouns in the supervisor prompt and the protocol. The
# retail entries are the text these templates held before airline existed,
# verbatim, so retail prompts are unchanged byte for byte.
_DOMAIN_TEXT = {
    "retail": {
        "specialists": (
            "- lookup agent: can read data (users, orders, products). Cannot "
            "change anything.\n"
            "- transaction agent: can change data (cancel, modify, exchange, "
            "return). Cannot look anything up, so give it every ID and detail "
            "it needs."),
        "ids_opaque": (
            "- Every id in this domain is opaque: user ids, order ids, item "
            "ids, product\n  ids, payment method ids. They cannot be guessed, "
            "derived from a name, or\n  recognised from a description."),
        "id_example": '"the smart thermostat"',
        "irreversible": (
            "- Several actions can be performed only once per order and cannot "
            "be undone.\n  A wrong one is permanent: it locks the order and the "
            "request can no longer\n  be completed.\n"
            "- Before any such action, confirm by lookup that the order is in "
            "the status\n  the policy requires, and that every id you are about "
            "to use came from tool\n  output rather than from a description.\n"
            "- Never perform a write in order to discover whether it will work. "
            "If you are\n  not certain of the status and the ids, look them up "
            "first."),
        "blocked_example": '"status of order #W0000000"',
    },
    "airline": {
        "specialists": (
            "- lookup agent: can read data (users, reservations, flights, "
            "airports). Cannot change anything.\n"
            "- transaction agent: can change data (book, cancel, change "
            "flights, baggage and passengers, send certificates). Cannot look "
            "anything up, so give it every ID and detail it needs."),
        "ids_opaque": (
            "- Every id in this domain is opaque: user ids, reservation ids, "
            "flight numbers,\n  payment method ids. They cannot be guessed, "
            "derived from a name, or\n  recognised from a description."),
        "id_example": '"the morning flight to Boston"',
        "irreversible": (
            "- Bookings, cancellations and changes to a reservation cannot be "
            "undone.\n  A wrong one is permanent and the request can no longer "
            "be completed.\n"
            "- Before any such action, confirm by lookup that the reservation "
            "and the\n  flights are in the state the policy requires, and that "
            "every id you are about\n  to use came from tool output rather "
            "than from a description.\n"
            "- Never perform a write in order to discover whether it will work. "
            "If you are\n  not certain of the state and the ids, look them up "
            "first."),
        "blocked_example": '"status of reservation ABC123"',
    },
}


def coordination_protocol(memory: str = MEMORY_NONE,
                          domain: str = "retail") -> str:
    """The shared contract, told truthfully about what workers remember.

    Both sides of every hand-off see this same text; if it claimed workers were
    stateless while they were not, the supervisor would be coordinating against
    a false model of the system.
    """
    text = _DOMAIN_TEXT[domain]
    return COORDINATION_PROTOCOL_TEMPLATE.format(
        memory_rule=_MEMORY_RULE[memory], ids_opaque=text["ids_opaque"],
        id_example=text["id_example"], irreversible=text["irreversible"],
        blocked_example=text["blocked_example"])


# the stateless contract, kept as a module-level constant for callers that
# never vary memory
COORDINATION_PROTOCOL = coordination_protocol(MEMORY_NONE)


def worker_prompt(role: str, wiki: str, memory: str = MEMORY_NONE,
                  domain: str = "retail") -> str:
    """Assemble a specialist's full system prompt."""
    return WORKER_PROMPT.format(
        role_frame=WORKER_ROLE_FRAME + _MEMORY_FRAME[memory],
        protocol=coordination_protocol(memory, domain),
        wiki=policy_for_role(role, wiki),
    )


# multi_fanout only. Inserted ahead of the protocol by supervisor_prompt, so
# every other arm's prompt is unchanged byte for byte.
FANOUT_RULE = f"""# Parallel lookups

Your lookup tool is call_lookup_agents. It takes a list of tasks and gives
each task to its own lookup specialist, so no specialist has to hold
everything at once.
- One entity per task: one user, one order, or one product. To check three
  orders, send three tasks in one call -- never one task naming all three.
- An item (one variant of a product) is not an entity and cannot be looked
  up on its own: its options, price and availability come only from its
  product. To find a variant, send one task for the product.
- Put what you are looking for in the task, not just the id: the customer's
  criteria (e.g. "product <product id>: list the variants matching <the
  options the customer asked for>, with item id, options, price and
  availability") or the facts you need from an order.
- Each task must be self-contained: specialists cannot see each other's tasks.
- You get one report per task, numbered in the order you sent them.
- At most {FANOUT_MAX_TASKS} tasks per call. A specialist may make only a few
  tool calls, so a task that needs more is reported back unfinished: split it.
"""


# multi_handoff. Both agents talk to the customer, so both get the full policy:
# the preamble really does address each of them while it holds the
# conversation. Only the authentication step is assigned to triage.
# The opening section adapts the Agents SDK's RECOMMENDED_PROMPT_PREFIX
# (agents.extensions.handoff_prompt), which the SDK asks every agent that uses
# handoffs to carry, with the SDK's name taken out.
HANDOFF_PROMPT = """# System context
You are part of a multi-agent system. An agent has instructions and tools and \
can hand off the conversation to another agent when appropriate. Handoffs are \
made by calling a handoff function named transfer_to_<agent_name>. Transfers \
between agents are handled in the background; do not mention or draw \
attention to them in your conversation with the customer.

You are the {role} agent in a customer service team of two agents who take \
turns talking to the same customer. Only one of you talks to the customer at \
a time. The customer sees one conversation and does not know there are two \
agents.

The team:
{team}

{duties}

Handing off:
- Call {handoff_tool} to pass the conversation to the {other} agent. Your \
turn ends there, and the {other} agent writes the next reply to the customer.
- The {other} agent sees the conversation with the customer and your handoff \
note, but none of your tool calls or tool output. Put everything it needs in \
the note: the user id, {note_ids} \
involved, quoted exactly as the tools returned them, and what the customer \
asked for.
- Earlier replies in the conversation may have been written by the other \
agent, from its own lookups. You do not have its tool output, only its note.
- The conversation can be handed off only once per customer message. If it \
was handed to you, you must reply to the customer before it can be handed on \
again. If an action fails, tell the customer what went wrong rather than \
handing back.

Identifiers:
- Every id is opaque and cannot be guessed or derived from a description. \
Quote ids exactly as a tool or a handoff note gave them. Never invent an id \
or a value: if you do not have one, look it up or ask the customer.

Follow the domain policy below exactly. When you need information from the \
customer, or when the work is done, reply to the customer in plain text.

# Domain policy

{wiki}"""

_HANDOFF_TEAM = {
    "retail": (
        "- triage agent: authenticates the customer, finds out what they want, "
        "and looks up the user, orders and products involved. Cannot change "
        "anything.\n"
        "- action agent: makes changes (cancel, modify, exchange, return, "
        "address and payment updates). Can check a user, an order or a product "
        "before changing it, but cannot search for a user or browse the "
        "product catalog."),
    # the action agent's reads are the user, the reservation and the flight
    # searches (roles.VERIFY_TOOLS): what it needs to check availability and
    # price before booking or changing flights
    "airline": (
        "- triage agent: authenticates the customer, finds out what they want, "
        "and looks up the user, reservations and flights involved. Cannot "
        "change anything.\n"
        "- action agent: makes changes (book, cancel, change flights or cabin, "
        "baggage, passengers, send certificates). Can check a user, a "
        "reservation and flight availability before making a change, but "
        "cannot list airports."),
}

_HANDOFF_NOTE_IDS = {
    "retail": "every order, item, product and payment method id",
    "airline": "every reservation id, flight number and payment method id",
}

_HANDOFF_DUTIES = {
    TRIAGE: """Your part: authenticate the customer, find out what they \
want, and look up what the request involves. If the request needs a change \
to an order or the account, hand off to the action agent once you hold the \
ids. If the customer only needs information, answer them yourself.""",
    ACTION: """Your part: the triage agent has already authenticated the \
customer, and the user id is in its handoff note, so never authenticate \
again. Check the current state of every user, order or product you are about \
to change, as the policy requires, get the customer's explicit confirmation, \
then make the change. If the customer raises a new request that needs a \
search you cannot do (finding a user, browsing products), hand off to the \
triage agent.""",
}

_HANDOFF_DUTIES_AIRLINE = {
    TRIAGE: """Your part: authenticate the customer, find out what they \
want, and look up what the request involves. If the request needs a booking \
or a change to a reservation, hand off to the action agent once you hold the \
ids. If the customer only needs information, answer them yourself.""",
    ACTION: """Your part: the triage agent has already authenticated the \
customer, and the user id is in its handoff note, so never authenticate \
again. Check the current state of every reservation you are about to change, \
and the availability and price of every flight you are about to book, as the \
policy requires, get the customer's explicit confirmation, then make the \
change. If the customer raises a new request that needs a lookup you cannot \
do, hand off to the triage agent.""",
}


# ONE_HANDOFF_PER_TURN: at most one handoff between two customer messages.
# Without it, two memoryless agents can bounce a failing request forever: in
# the first dev runs the action agent's write failed, it handed back, triage
# saw the same conversation and handed straight back, and the write was
# retried until the cap of 20 (2/20 SDK episodes; LangGraph twice in one).

# The handoff tool and the note, shared so both frameworks show the model the
# same tool description and the same note framing.
HANDOFF_NOTE_DESCRIPTION = ("Everything the next agent needs: the user id, "
                            "every relevant id verbatim, and what the "
                            "customer asked for.")

HANDOFF_NOTE_FRAME = ("[Handoff note from the {source} agent. The customer "
                      "cannot see this.]\n{note}")


def handoff_tool_description(target: str) -> str:
    return (f"Pass the conversation with the customer to the {target} agent. "
            f"It sees the conversation and your note, but none of your tool "
            f"output.")


# A handoff the harness refuses, as the tool result the sender reads: the
# per-episode cap, or ONE_HANDOFF_PER_TURN. Shared so both frameworks show the
# model the same text. LangGraph returns it from the handoff tool itself; the
# SDK hides the handoff tool while a rule applies (is_enabled) and returns it
# for a call to the hidden tool (openai_sdk_handoff._tool_not_found). Until
# 7 Nov 2026 such a call raised in the SDK and the episode crashed.
HANDOFF_REFUSED_CAP = (
    "Error: this conversation has used its budget of {max_delegations} "
    "handoffs. No further handoff is possible. Help the customer yourself, "
    "or escalate to a human agent.")

HANDOFF_REFUSED_TURN = (
    "Error: the conversation was handed to you after the customer's last "
    "message, so it cannot be handed on until the customer has replied. "
    "Reply to the customer yourself: explain any problem, or ask for what "
    "you need.")

# how the second refusal is logged (TauSession.log_delegation_refused), so
# the two reasons can be told apart in a trajectory; the cap keeps the
# logger's default note
HANDOFF_REFUSED_TURN_NOTE = ("one handoff per customer message: handed off "
                             "since the customer last spoke")


def handoff_prompt(role: str, wiki: str, domain: str = "retail") -> str:
    """Assemble a multi_handoff agent's full system prompt."""
    other = ACTION if role == TRIAGE else TRIAGE
    duties = (_HANDOFF_DUTIES if domain == "retail"
              else _HANDOFF_DUTIES_AIRLINE)[role]
    return HANDOFF_PROMPT.format(role=role, duties=duties,
                                 team=_HANDOFF_TEAM[domain],
                                 note_ids=_HANDOFF_NOTE_IDS[domain],
                                 handoff_tool=HANDOFF_TOOL_FOR[role],
                                 other=other, wiki=wiki)


def supervisor_prompt(layout: str, wiki: str,
                      memory: str = MEMORY_NONE, fanout: bool = False,
                      domain: str = "retail") -> str:
    """Assemble the supervisor's full system prompt for a tool layout.

    Airline has the strict layout only, without fan-out: the orchestrator_writes
    prompt and the fan-out rule are written in retail's terms (orders,
    products, variants). AIRLINE_ARCHITECTURES in scripts/run.py stops other
    arms before they start.
    """
    if domain != "retail" and (fanout or layout == ORCHESTRATOR_WRITES):
        raise ValueError(f"{domain}: only the strict supervisor layout, "
                         f"without fan-out, has prompts for this domain")
    template = (SUPERVISOR_PROMPT_ORCHESTRATOR_WRITES
                if layout == ORCHESTRATOR_WRITES else SUPERVISOR_PROMPT)
    protocol = coordination_protocol(memory, domain)
    fields = {"specialists": _DOMAIN_TEXT[domain]["specialists"]
              } if template is SUPERVISOR_PROMPT else {}
    return template.format(
        protocol=(FANOUT_RULE + "\n" + protocol) if fanout else protocol,
        wiki=policy_for_role(SUPERVISOR, wiki), **fields,
    )
