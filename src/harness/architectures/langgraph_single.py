"""Single-agent baseline, LangGraph: the single and single_compact (Trimming) arms.

create_agent runs until it produces a message without tool calls; that message
is the reply to the customer, sent through session.respond(). Every tau-bench
tool is a shim over session.call_tool with the benchmark's exact JSON schema, so
both frameworks show the model the same tool signatures.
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
    """ChatOpenAI that sends the model's thinking back with later requests
    (RunConfig.reasoning = "keep"), as the Agents SDK does by default.

    The thinking is stored on the AIMessage and put back on that message's
    request dict under the field name it arrived in; what the model then sees of
    it is up to the chat template, as with the SDK.
    """

    def _create_chat_result(self, response, generation_info=None):
        # keep the thinking that ChatOpenAI would otherwise discard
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
        # put each assistant message's thinking back on its request dict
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


# RunConfig.nudge_empty. With its thinking dropped from the history, the model
# sometimes thinks and then writes nothing. At temperature 0 a plain retry would
# repeat that, so the agent is told what happened.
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


# single_compact (Trimming): the single agent with context management, the
# fair single-agent baseline under context load. Once the prompt passes
# COMPACT_TRIGGER_TOKENS, LangChain's ClearToolUsesEdit replaces the content of
# older tool results with a placeholder, keeping the COMPACT_KEEP most recent.
# It edits the request, costs no extra model call, and the agent can call a
# cleared tool again. The trigger lies above the largest leader context seen
# without padding, so without padding this arm behaves exactly like single.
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
    """The customer loop shared by single and single_compact."""
    llm = make_metered_llm(cfg.models["agent"], meters["agent"],
                           cfg.reasoning)
    agent = create_agent(
        model=llm,
        tools=_make_tools(session),
        system_prompt=SYSTEM_PROMPT.format(wiki=session.wiki),
        middleware=list(middleware),
    )

    messages: list = [HumanMessage(content=session.initial_observation)]
    # one customer turn per iteration: the agent works until it replies, the
    # reply goes to the simulated user, and the user's answer is appended
    while not session.done:
        messages, reply = invoke_for_text(
            agent, messages, session, "agent", cfg.nudge_empty,
            config={"recursion_limit":
                    langgraph_recursion_limit(cfg.max_turns)},
        )
        user_reply, done = session.respond(reply)
        if not done:
            messages.append(HumanMessage(content=user_reply))
