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
from langchain_core.messages import HumanMessage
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

def make_metered_llm(spec, meter: ServingMeter) -> ChatOpenAI:
    """ChatOpenAI on the spec's endpoint with metered HTTP clients.
    temperature/max_tokens are only sent when set: some models (e.g. newer
    OpenAI families) reject non-default temperatures."""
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
    return ChatOpenAI(**kwargs)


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


@register("langgraph", "single")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    llm = make_metered_llm(cfg.models["agent"], meters["agent"])
    agent = create_agent(
        model=llm,
        tools=_make_tools(session),
        system_prompt=SYSTEM_PROMPT.format(wiki=session.wiki),
    )

    messages: list = [HumanMessage(content=session.initial_observation)]
    while not session.done:
        state = agent.invoke(
            {"messages": messages},
            config={"recursion_limit":
                    langgraph_recursion_limit(cfg.max_turns)},
        )
        messages = state["messages"]
        user_reply, done = session.respond(final_text(messages))
        if not done:
            messages.append(HumanMessage(content=user_reply))
