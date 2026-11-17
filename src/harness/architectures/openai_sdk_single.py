"""Single-agent baseline, OpenAI Agents SDK.

Mirror of langgraph_single: the SDK's Runner executes tool calls until the
agent produces a final text output, which the outer loop relays to the
simulated user through session.respond().

The SDK is pointed at the same OpenAI-compatible endpoint (vLLM or OpenAI)
via a custom AsyncOpenAI client carrying the metered httpx client, so
measurement is identical to the LangGraph runs.
"""

from __future__ import annotations

import asyncio
import json

from agents import Agent, FunctionTool, ModelSettings, RunConfig as SDKRunConfig, Runner
from agents.run_config import CallModelData, ModelInputData
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from . import register, sdk_max_turns
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession

SYSTEM_PROMPT = (
    "You are a customer service agent. Follow the domain policy below "
    "exactly. Use the provided tools to look up and modify data. Only state "
    "facts you have verified with tools. When you have nothing further to "
    "do, reply to the user in plain text.\n\n# Domain policy\n\n{wiki}"
)


def make_metered_client(spec, meter: ServingMeter) -> AsyncOpenAI:
    """AsyncOpenAI on the spec's endpoint with a metered HTTP client.

    request_timeout is passed explicitly, as make_metered_llm does for
    LangGraph. Without it the openai client inherits the metered httpx
    client's 120 s timeout, and until 7 Nov 2026 every SDK arm did: a call
    over 120 s was dropped and retried unseen (the meter records only the
    answered attempt), while LangGraph waited up to request_timeout. That cut
    off SDK runaway generations (2 of 639 SDK episodes, each waiting 2-13 min
    on retries) and would also cut off legitimate long prefills at padding.
    """
    kwargs: dict = dict(base_url=spec.base_url, api_key=spec.api_key,
                        http_client=meter.make_async_client(),
                        max_retries=spec.max_retries)
    if spec.request_timeout is not None:
        kwargs["timeout"] = spec.request_timeout
    return AsyncOpenAI(**kwargs)


def model_settings(spec) -> ModelSettings:
    """The spec's sampling settings for an SDK agent, sent only when set, as
    make_metered_llm does for LangGraph. Until 13 Nov 2026 only temperature
    was passed, so a max_tokens in the config would have capped the LangGraph
    arms and not the SDK ones."""
    kwargs: dict = {}
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    if spec.max_tokens is not None:
        kwargs["max_tokens"] = spec.max_tokens
    return ModelSettings(**kwargs)


def _without_reasoning(data: CallModelData) -> ModelInputData:
    """The model input with every reasoning item taken out."""
    def is_reasoning(item) -> bool:
        kind = (item.get("type") if isinstance(item, dict)
                else getattr(item, "type", None))
        return kind == "reasoning"

    return ModelInputData(
        input=[i for i in data.model_data.input if not is_reasoning(i)],
        instructions=data.model_data.instructions)


def sdk_run_config(cfg: RunConfig, **kwargs) -> SDKRunConfig:
    """The SDK run settings every solver shares, with RunConfig.reasoning
    applied.

    The SDK keeps the model's thinking as a reasoning item and, when the
    server returned it in a `reasoning` field (vLLM), sends it back on the
    assistant message of every later request. That is "default" and "keep".
    "drop" removes the reasoning items from the input of every model call, so
    the model sees only replies and tool calls, as it does under ChatOpenAI.
    """
    if cfg.reasoning == "drop":
        kwargs["call_model_input_filter"] = _without_reasoning
    return SDKRunConfig(tracing_disabled=True, **kwargs)


def _make_tools(session: TauSession,
                tools_info: list[dict] | None = None) -> list[FunctionTool]:
    """Shims for the given tool schemas (default: all of the domain's).
    Multi-agent solvers pass a subset so each worker only sees its own."""
    tools = []
    for info in (session.tools_info if tools_info is None else tools_info):
        fn = info["function"]
        name = fn["name"]

        async def _invoke(ctx, args_json: str, _name=name) -> str:
            kwargs = json.loads(args_json) if args_json else {}
            return session.call_tool(_name, kwargs)

        tools.append(
            FunctionTool(
                name=name,
                description=fn.get("description", ""),
                params_json_schema=fn.get("parameters", {}),
                on_invoke_tool=_invoke,
                # tau-bench schemas are plain JSON schema, not strict-mode
                strict_json_schema=False,
            )
        )
    return tools


@register("openai_sdk", "single")
def solve(session: TauSession, cfg: RunConfig,
          meters: dict[str, ServingMeter]) -> None:
    asyncio.run(_solve_async(session, cfg, meters))


async def _solve_async(session: TauSession, cfg: RunConfig,
                       meters: dict[str, ServingMeter]) -> None:
    spec = cfg.models["agent"]
    client = make_metered_client(spec, meters["agent"])
    model = OpenAIChatCompletionsModel(model=spec.name, openai_client=client)
    agent = Agent(
        name="service_agent",
        instructions=SYSTEM_PROMPT.format(wiki=session.wiki),
        tools=_make_tools(session),
        model=model,
        model_settings=model_settings(spec),
    )
    run_config = sdk_run_config(cfg)

    conversation: list[dict] = [
        {"role": "user", "content": session.initial_observation}
    ]
    while not session.done:
        result = await Runner.run(
            agent,
            input=conversation,
            max_turns=sdk_max_turns(cfg.max_turns),
            run_config=run_config,
        )
        reply = str(result.final_output)
        user_reply, done = session.respond(reply)
        if not done:
            conversation = result.to_input_list()
            conversation.append({"role": "user", "content": user_reply})
