"""Single-agent baseline, LangGraph / LangChain 1.x.

Design: langchain's create_agent builds a LangGraph agent that runs until
it produces a message with no tool calls; that final message is the
agent's reply to the user. The outer loop feeds it through
session.respond(), appends the simulated user's answer, and re-invokes the
agent on the growing message history.

Every tau-bench tool is exposed as a shim that routes through
session.call_tool, preserving the env.step invariant. Each shim carries
the exact tau-bench JSON schema (args_schema), so the model sees the same
tool signatures in both frameworks.
"""

from __future__ import annotations

import json

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from . import langgraph_recursion_limit, register
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession

SYSTEM_PROMPT = (
    "You are a customer service agent. Follow the domain policy below "
    "exactly. Use the provided tools to look up and modify data. Only state "
    "facts you have verified with tools. When you have nothing further to "
    "do, reply to the user in plain text.\n\n# Domain policy\n\n{wiki}")

# Where a served model's thinking arrives on a chat-completions message: vLLM
# v0.28 uses `reasoning`, older servers and DeepSeek `reasoning_content`.
REASONING_FIELDS = ("reasoning", "reasoning_content")
_REASONING_KEY = "harness_reasoning"


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that sends the model's thinking back with later requests.

    ChatOpenAI reads only the reply from a response, so an agent built on it
    never sees its own earlier thinking. The Agents SDK does send it back:
    each assistant message in a later request carries the `reasoning` field
    the server returned with it. This subclass does the same, so the two
    frameworks can show the model the same history (RunConfig.reasoning).

    The thinking is kept on the AIMessage (additional_kwargs) and put back on
    that message's dict, under the field name it arrived in. What the model
    then sees of it is the chat template's decision, as it is for the SDK.
    """

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        raw = (response if isinstance(response, dict)
               else response.model_dump(
                   exclude={"choices": {"__all__": {"message": {"parsed"}}}},
                   warnings=False))
        for gen, choice in zip(result.generations, raw.get("choices") or []):
            message = choice.get("message") or {}
            for name in REASONING_FIELDS:
                if message.get(name):
                    gen.message.additional_kwargs[_REASONING_KEY] = {
                        "field": name, "text": message[name]}
                    break
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        dicts = payload.get("messages")
        # one dict per message, in order; anything else is not the
        # chat-completions payload and is left alone
        if dicts is not None and len(dicts) == len(messages):
            for message, as_dict in zip(messages, dicts):
                kept = (isinstance(message, AIMessage)
                        and message.additional_kwargs.get(_REASONING_KEY))
                if kept:
                    as_dict[kept["field"]] = kept["text"]
        return payload


def make_metered_llm(spec, meter: ServingMeter,
                     reasoning: str = "default") -> ChatOpenAI:
    """ChatOpenAI on the spec's endpoint with metered HTTP clients.
    temperature/max_tokens are only sent when set: some models (e.g. newer
    OpenAI families) reject non-default temperatures.

    reasoning "keep" returns a ReasoningChatOpenAI; "default" and "drop" are
    the plain class, which drops the model's thinking by itself."""
    kwargs: dict = dict(
        model=spec.name,
        base_url=spec.base_url,
        api_key=spec.api_key,
        http_client=meter.make_sync_client(),
        http_async_client=meter.make_async_client(),
        max_retries=spec.max_retries,
    )
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    if spec.max_tokens is not None:
        kwargs["max_tokens"] = spec.max_tokens
    if spec.request_timeout is not None:
        kwargs["timeout"] = spec.request_timeout
    cls = ReasoningChatOpenAI if reasoning == "keep" else ChatOpenAI
    return cls(**kwargs)


def _make_tools(session: TauSession,
                tools_info: list[dict] | None = None) -> list[StructuredTool]:
    """Shims for the given tool schemas (default: all of the domain's).
    Multi-agent solvers pass a subset so each worker only sees its own."""
    tools = []
    for info in (session.tools_info if tools_info is None else tools_info):
        fn = info["function"]
        name = fn["name"]

        def _call(_name=name, **kwargs) -> str:
            return session.call_tool(_name, kwargs)

        tools.append(
            StructuredTool(
                name=name,
                description=fn.get("description", ""),
                args_schema=fn.get("parameters", {}),  # raw JSON schema
                func=_call,
            )
        )
    return tools


def final_text(messages: list) -> str:
    """An agent's closing message, as a plain string.

    A create_agent graph can only exit by emitting a message with no tool
    calls, so the last message is always that closing message. Some models
    return its content as structured blocks instead of a string; callers
    always want a string (a reply to the user, or a tool result).
    """
    content = messages[-1].content
    return content if isinstance(content, str) else json.dumps(content)


# RunConfig.nudge_empty. With thinking on and dropped from the history, the
# model sometimes thinks and then writes nothing: 16-32% of lookup reports and
# about 3% of customer replies in the LangGraph thesis cells were the empty
# string, against none in any SDK cell. Running the same request again would
# give the same answer at temperature 0, so the agent is told what happened.
EMPTY_NUDGE = ("[Your last message was empty, so nothing was sent. Write "
               "your reply now.]")
MAX_EMPTY_NUDGES = 2


def invoke_for_text(agent, messages: list, session: TauSession,
                    who: str, nudge_empty: bool = False,
                    config: dict | None = None) -> tuple[list, str]:
    """Run an agent to its closing message; return (messages, its text).

    With nudge_empty, a closing message with no text is replaced by
    EMPTY_NUDGE and the agent runs again, at most MAX_EMPTY_NUDGES times;
    each nudge is logged in the trajectory under `who`. An episode that has
    ended (a terminal tool, the time limit) is never nudged.
    """
    for attempt in range(MAX_EMPTY_NUDGES + 1):
        state = agent.invoke({"messages": messages}, config=config)
        messages = state["messages"]
        text = final_text(messages)
        if (text.strip() or not nudge_empty or session.done
                or session.time_exhausted or attempt == MAX_EMPTY_NUDGES):
            break
        session.log_empty_nudge(who)
        messages = messages[:-1] + [HumanMessage(content=EMPTY_NUDGE)]
    return messages, text


@register("langgraph", "single")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    _solve(session, cfg, meters)


# single_compact: the attribution control of the context-load experiment
# (notes/2026-10-25-context-load-plan.md, H3). If multi-agent beats single
# under load because the supervisor's context stays small, a single agent that
# keeps its OWN context small should recover the same benefit -- in which case
# the benefit is context management, not multiple agents.
#
# Mechanism: LangChain's ClearToolUsesEdit replaces the content of older tool
# results with a placeholder once the prompt passes COMPACT_TRIGGER_TOKENS,
# keeping the COMPACT_KEEP most recent intact. It edits the request sent to
# the model, costs no extra LLM call, and the agent may simply re-call a tool
# whose output was cleared.
#
# The trigger sits above the largest leader context ever observed at L0
# (10.4k tokens, gpt-4o-mini single; 8.6k qwen supervisor), so at L0 this arm
# is behaviourally identical to `single` and only engages under load. Set by
# rule from the L0 distribution, not tuned on success.
COMPACT_TRIGGER_TOKENS = 12_000
COMPACT_KEEP = 3


@register("langgraph", "single_compact")
def solve_compact(session: TauSession, cfg: RunConfig,
                  meters: dict[str, ServingMeter]) -> None:
    from langchain.agents.middleware import (ClearToolUsesEdit,
                                             ContextEditingMiddleware)
    _solve(session, cfg, meters, middleware=[ContextEditingMiddleware(
        edits=[ClearToolUsesEdit(trigger=COMPACT_TRIGGER_TOKENS,
                                 keep=COMPACT_KEEP,
                                 placeholder="[tool output cleared to save "
                                             "context -- call the tool again "
                                             "if you need it]")])])


def _solve(session: TauSession, cfg: RunConfig,
           meters: dict[str, ServingMeter], middleware=()) -> None:
    llm = make_metered_llm(cfg.models["agent"], meters["agent"],
                           cfg.reasoning)
    agent = create_agent(
        model=llm,
        tools=_make_tools(session),
        system_prompt=SYSTEM_PROMPT.format(wiki=session.wiki),
        middleware=list(middleware),
    )

    messages: list = [HumanMessage(content=session.initial_observation)]
    while not session.done:
        messages, reply = invoke_for_text(
            agent, messages, session, "agent", cfg.nudge_empty,
            config={"recursion_limit":
                    langgraph_recursion_limit(cfg.max_turns)},
        )
        user_reply, done = session.respond(reply)
        if not done:
            messages.append(HumanMessage(content=user_reply))
