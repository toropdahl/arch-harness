"""Multi-agent by handoff ("swarm"), OpenAI Agents SDK: mirror of langgraph_handoff.

Uses the SDK's own handoff primitive. The receiving agent takes over inside the
same Runner.run, and result.last_agent holds the conversation for the next
customer turn. The input filter gives the next agent the customer-visible
transcript plus the note and no tool items, like the SDK's remove_all_tools but
keeping the note.

Two framework differences. Where LangGraph answers a refused handoff with a
message, the SDK hides the handoff tool (is_enabled) and answers a call to the
hidden tool with the same refusal (_tool_not_found). And max_turns bounds one
Runner.run, which may span both agents; the budget per customer turn is the
same.
"""

from __future__ import annotations

import asyncio

from agents import Agent, Runner, handoff
from pydantic import BaseModel, Field

from . import register, sdk_max_turns
from .openai_sdk_multi import _make_model, _settings
from .openai_sdk_single import _make_tools, sdk_run_config
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .prompts import (HANDOFF_NOTE_DESCRIPTION, HANDOFF_NOTE_FRAME,
                      HANDOFF_REFUSED_CAP, HANDOFF_REFUSED_TURN,
                      HANDOFF_REFUSED_TURN_NOTE, handoff_prompt,
                      handoff_tool_description)
from .roles import (ACTION, HANDOFF_TOOL_FOR, TRIAGE, partition_tools,
                    tools_for_handoff_role)


class HandoffNote(BaseModel):
    """The handoff tool's argument: the note the receiving agent is given."""
    note: str = Field(description=HANDOFF_NOTE_DESCRIPTION)


def _make_handoff(source: str, target_agent: Agent, target: str,
                  session: TauSession, transcript: list[dict], turn: dict):
    """transfer_to_<target>_agent, with the shared context rule as its filter.

    The SDK calls on_handoff before the input filter, so the note is stored by
    the first and read by the second.
    """
    note: list[str] = []

    def _on_handoff(ctx, data: HandoffNote) -> None:
        note[:] = [data.note]
        turn["handed_off"] = True
        turn["active"] = target
        session.log_handoff(source, target, data.note)

    def _filter(data):
        # the context rule: the customer-visible transcript plus the note,
        # and none of the run's tool items
        frame = HANDOFF_NOTE_FRAME.format(source=source,
                                          note=note[0] if note else "")
        return data.clone(
            input_history=tuple(transcript + [{"role": "user",
                                               "content": frame}]),
            pre_handoff_items=(), new_items=(), input_items=None)

    return handoff(
        target_agent,
        tool_name_override=HANDOFF_TOOL_FOR[source],
        tool_description_override=handoff_tool_description(target),
        input_type=HandoffNote,
        on_handoff=_on_handoff,
        input_filter=_filter,
        # ONE_HANDOFF_PER_TURN (prompts.py): no handoff again before the
        # customer has replied. Hidden, not refused: a call to the hidden
        # tool is answered by _tool_not_found in _solve_async
        is_enabled=lambda ctx, agent: not (session.delegations_exhausted
                                           or turn["handed_off"]),
    )


@register("openai_sdk", "multi_handoff")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    asyncio.run(_solve_async(session, cfg, meters))


async def _solve_async(session: TauSession, cfg: RunConfig,
                       meters: dict[str, ServingMeter]) -> None:
    """The handoff loop, as in langgraph_handoff; after each run,
    result.last_agent is the agent holding the conversation."""
    groups = partition_tools(session.tools_info)
    agents = {
        role: Agent(
            name=f"{role}_agent",
            instructions=handoff_prompt(role, session.wiki, session.domain),
            tools=_make_tools(session, tools_for_handoff_role(groups, role)),
            model=_make_model(cfg, role, meters),
            model_settings=_settings(cfg, role),
        )
        for role in (TRIAGE, ACTION)
    }
    # transcript: what the customer has seen, shared by both agents. The
    # filters read it at handoff time, so it is mutated in place, never rebound.
    transcript: list[dict] = [
        {"role": "user", "content": session.initial_observation}]
    # handed_off: since the customer last spoke. active: the agent holding
    # the conversation, kept here because the formatter below is given the
    # tool name but not the agent.
    turn = {"handed_off": False, "active": TRIAGE}
    for source, target in ((TRIAGE, ACTION), (ACTION, TRIAGE)):
        agents[source].handoffs = [_make_handoff(source, agents[target], target,
                                                 session, transcript, turn)]

    # every tool an agent can be offered, in the order LangGraph's ToolNode
    # lists them when the model calls a tool the agent does not have
    tool_names = {role: [HANDOFF_TOOL_FOR[role]]
                        + [t.name for t in agents[role].tools]
                  for role in (TRIAGE, ACTION)}

    def _tool_not_found(args):
        """The tool result for a call to a tool the agent was not offered.

        Its own handoff tool, hidden by is_enabled, gets the refusal that
        LangGraph's handoff tool returns, logged the same way. Any other name
        gets the message LangGraph's ToolNode returns. Either way the run
        goes on; the SDK's default is to raise and lose the episode.
        """
        if args.kind != "tool_not_found":
            return None
        active = turn["active"]
        if args.tool_name == HANDOFF_TOOL_FOR[active]:
            target = ACTION if active == TRIAGE else TRIAGE
            if session.delegations_exhausted:
                session.log_delegation_refused(target)
                return HANDOFF_REFUSED_CAP.format(
                    max_delegations=session.max_delegations)
            if turn["handed_off"]:
                session.log_delegation_refused(target,
                                               HANDOFF_REFUSED_TURN_NOTE)
                return HANDOFF_REFUSED_TURN
        return (f"Error: {args.tool_name} is not a valid tool, try one of "
                f"[{', '.join(tool_names[active])}].")

    run_config = sdk_run_config(cfg,
                                tool_not_found_behavior="return_error_to_model",
                                tool_error_formatter=_tool_not_found)

    agent = agents[TRIAGE]
    conversation: list = list(transcript)
    # As in the other solvers, MaxTurnsExceeded is not caught: the agent
    # holding the conversation failing is the architecture failing.
    while not session.done:
        result = await Runner.run(
            agent,
            input=conversation,
            max_turns=sdk_max_turns(cfg.max_turns),
            run_config=run_config,
        )
        agent = result.last_agent
        reply = str(result.final_output)
        user_reply, done = session.respond(reply)
        turn["handed_off"] = False
        transcript.append({"role": "assistant", "content": reply})
        if not done:
            user = {"role": "user", "content": user_reply}
            transcript.append(user)
            # "normalized": after a handoff, continue from the filtered input
            # the new agent actually saw, not the full pre-handoff history
            conversation = result.to_input_list(mode="normalized") + [user]
