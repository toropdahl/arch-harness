"""Multi-agent by handoff ("swarm"), LangGraph.

    multi_handoff   two peer agents take turns owning the customer conversation

Every other multi arm is a supervisor calling workers as tools and relaying
their reports. Here nothing is relayed: control moves. The triage agent
authenticates the customer and does the discovery reads; when a change is
needed it calls transfer_to_action_agent with a note, and the action agent
talks to the customer from then on, verifying and making the change. Either agent can
hand back. Roles and tools are in roles.py (TRIAGE, ACTION).

The context rule is what makes this a test of load spreading. An agent that
receives the conversation gets:

    the customer-visible transcript (customer messages and the team's replies)
    + the sender's handoff note

and never another agent's tool calls or tool output -- not even its own from
an earlier turn holding the conversation. The padded reads therefore stay in
the context of the agent that made them and are dropped at the handoff. This
is the OpenAI Agents SDK's handoff with its remove_all_tools input filter;
without the filter a handoff agent inherits the whole history and carries
exactly the single agent's load. The one addition is the note: the SDK's
filter also drops the handoff call itself, so its arguments would never reach
the next agent. Recipe and deviations: notes/2026-11-04-handoff-arm.md.

Within one turn holding the conversation an agent keeps its own tool history,
exactly as the single agent does.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from . import langgraph_recursion_limit, register
from .langgraph_multi import _make_llm
from .langgraph_single import _make_tools, final_text
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .prompts import (HANDOFF_NOTE_DESCRIPTION, HANDOFF_NOTE_FRAME,
                      HANDOFF_REFUSED_CAP, HANDOFF_REFUSED_TURN,
                      HANDOFF_REFUSED_TURN_NOTE, handoff_prompt,
                      handoff_tool_description)
from .roles import (ACTION, HANDOFF_TOOL_FOR, TRIAGE, partition_tools,
                    tools_for_handoff_role)


class Handoff:
    """A handoff requested during the current agent run, if any, and whether
    one has already happened since the customer last spoke."""

    def __init__(self):
        self.pending: tuple[str, str, str] | None = None   # (from, to, note)
        self.used_this_turn = False


def _make_handoff_tool(role: str, session: TauSession,
                       handoff: Handoff) -> StructuredTool:
    """transfer_to_<other>_agent: end this agent's run, pass the conversation.

    return_direct makes create_agent exit right after the call, so the sender
    writes nothing more. The handoff is applied by the outer loop in _solve.
    """
    target = ACTION if role == TRIAGE else TRIAGE

    def _call(**kwargs) -> str:
        if session.delegations_exhausted:
            session.log_delegation_refused(target)
            return HANDOFF_REFUSED_CAP.format(
                max_delegations=session.max_delegations)
        if handoff.used_this_turn:
            # see ONE_HANDOFF_PER_TURN in prompts.py
            session.log_delegation_refused(target, HANDOFF_REFUSED_TURN_NOTE)
            return HANDOFF_REFUSED_TURN
        handoff.pending = (role, target, str(kwargs.get("note", "")))
        return f"Handed off to the {target} agent."

    return StructuredTool(
        name=HANDOFF_TOOL_FOR[role],
        description=handoff_tool_description(target),
        args_schema={
            "type": "object",
            "properties": {"note": {
                "type": "string",
                "description": HANDOFF_NOTE_DESCRIPTION,
            }},
            "required": ["note"],
        },
        func=_call,
        return_direct=True,
    )


def _stop_after_handoff(tools: list[StructuredTool],
                        handoff: Handoff) -> list[StructuredTool]:
    """Refuse domain calls once a handoff is pending.

    return_direct only ends the run when every call in the turn was a handoff;
    a handoff issued in parallel with other calls lets the model continue, and
    nothing it does after handing over may reach the database.
    """
    out = []
    for t in tools:
        def _call(_t=t, **kwargs) -> str:
            if handoff.pending is not None:
                return ("Error: you have already handed the conversation off. "
                        "Do not call more tools; end your turn.")
            return _t.func(**kwargs)

        out.append(StructuredTool(name=t.name, description=t.description,
                                  args_schema=t.args_schema, func=_call))
    return out


def _make_agent(role: str, session: TauSession, cfg: RunConfig,
                groups: dict[str, list[dict]], handoff: Handoff,
                meters: dict[str, ServingMeter]):
    tools = _stop_after_handoff(
        _make_tools(session, tools_for_handoff_role(groups, role)), handoff)
    # the per-turn budget (the single agent's) is set per invoke in _solve,
    # because one customer turn can take the same agent several invokes
    return create_agent(
        model=_make_llm(cfg, role, meters),
        tools=[_make_handoff_tool(role, session, handoff)] + tools,
        system_prompt=handoff_prompt(role, session.wiki, session.domain),
    )


def _steps_used(messages: list, start: int) -> int:
    """Graph steps an agent has spent on messages[start:]: one per model
    call, plus one tool step after each call that made tool calls (a turn's
    parallel calls run in one step). This is how langgraph_recursion_limit
    counts, so the remainder is what the same agent may still spend."""
    return sum(2 if m.tool_calls else 1
               for m in messages[start:] if isinstance(m, AIMessage))


@register("langgraph", "multi_handoff")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    groups = partition_tools(session.tools_info)
    handoff = Handoff()
    agents = {role: _make_agent(role, session, cfg, groups, handoff, meters)
              for role in (TRIAGE, ACTION)}

    # transcript: what the customer has seen, shared by both agents.
    # messages: the active agent's own context for its current turn.
    transcript: list = [HumanMessage(content=session.initial_observation)]
    messages: list = list(transcript)
    active = TRIAGE
    # The per-turn budget is one agent's for one customer turn, however many
    # invokes the turn takes: a refused handoff ends the invoke
    # (return_direct) and the same agent is invoked again on the same
    # messages, so what it has spent since the turn began comes off the
    # limit. Until 7 Nov 2026 every re-invoke started with a full budget, and
    # an agent that called its handoff tool again after each refusal was
    # bounded by the episode clock alone.
    limit = langgraph_recursion_limit(cfg.max_turns)
    turn_start = len(messages)   # where the active agent's current turn began
    # As in the other solvers, a GraphRecursionError is not caught: the agent
    # holding the conversation failing is the architecture failing.
    while not session.done:
        state = agents[active].invoke(
            {"messages": messages},
            config={"recursion_limit":
                    max(0, limit - _steps_used(messages, turn_start))})
        messages = state["messages"]
        if handoff.pending is not None:
            source, active, note = handoff.pending
            handoff.pending = None
            handoff.used_this_turn = True
            session.log_handoff(source, active, note)
            messages = transcript + [HumanMessage(
                content=HANDOFF_NOTE_FRAME.format(source=source, note=note))]
            turn_start = len(messages)   # the receiving agent's own budget
            continue
        if isinstance(messages[-1], ToolMessage) and not session.time_exhausted:
            # a refused handoff also ends the run, being return_direct; let
            # the same agent read the refusal and go on, within its budget
            continue
        reply = final_text(messages)
        user_reply, done = session.respond(reply)
        handoff.used_this_turn = False
        transcript.append(AIMessage(content=reply))
        if not done:
            transcript.append(HumanMessage(content=user_reply))
            messages.append(HumanMessage(content=user_reply))
            turn_start = len(messages)
