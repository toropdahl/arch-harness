"""Multi-agent homogeneous, OpenAI Agents SDK.

Mirror of langgraph_multi: supervisor + two stateless tool-partitioned
workers, using the same prompts, the same tool partition and the same
delegation-tool schemas from multi_common, so a difference in results
between the frameworks cannot come from role design or wording.

Shape of an episode (identical to the LangGraph version):

    outer loop:
        Runner.run(supervisor) until it produces a final text output
            the supervisor's tools are the two delegation tools (plus
            escalate/think); each delegation tool handler runs a nested
            Runner.run on a worker and returns its report as the tool result
        supervisor's text -> session.respond() -> user reply
        repeat until the user stops or the turn cap is hit

Agent.as_tool() would be the idiomatic SDK way to express delegation, but
it generates its own tool name/description/parameter. We build the
delegation tools from multi_common.DELEGATION_TOOLS instead so both
frameworks show the model byte-identical tool definitions.
"""

from __future__ import annotations

import asyncio
import json

from agents import (
    Agent,
    FunctionTool,
    ModelSettings,
    RunConfig as SDKRunConfig,
    Runner,
)
from agents.exceptions import MaxTurnsExceeded
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai import AsyncOpenAI

from . import register, sdk_max_turns, worker_max_turns_sdk
from .openai_sdk_single import _make_tools
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .multi_common import (
    MAX_WORKER_STEPS,
    MEMORY_NONE,
    ORCHESTRATOR_WRITES,
    STRICT,
    TRANSACTION_READS,
    TRANSACTION_VERIFY,
    WorkerMemory,
    SUPERVISOR,
    WORKER_FOR_DELEGATION_TOOL,
    WORKERS_FOR_LAYOUT,
    delegation_tools_for_layout,
    partition_tools,
    supervisor_prompt,
    tools_for_role,
    worker_prompt,
)

# converted from MAX_WORKER_STEPS in limits.py; equals langgraph_multi's
# WORKER_STEP_LIMIT in model calls, so neither arm gets more rope
WORKER_MAX_TURNS = worker_max_turns_sdk()


def _make_model(cfg: RunConfig, role: str,
                meters: dict[str, ServingMeter]) -> OpenAIChatCompletionsModel:
    """One model client per role, each with its own metered httpx client.

    Homogeneous runs define only models.agent and every role falls back to
    it; heterogeneous runs add per-role specs in the YAML with no code
    change here. The meter is registered under the role name so the runner
    logs supervisor/lookup/transaction token counts separately.
    """
    spec = cfg.models.get(role, cfg.models["agent"])
    if role not in meters:
        meters[role] = ServingMeter(role=role, model=spec.name)
    client = AsyncOpenAI(
        base_url=spec.base_url,
        api_key=spec.api_key,
        http_client=meters[role].make_async_client(),
        max_retries=spec.max_retries,
    )
    return OpenAIChatCompletionsModel(model=spec.name, openai_client=client)


def _settings(cfg: RunConfig, role: str) -> ModelSettings:
    spec = cfg.models.get(role, cfg.models["agent"])
    return (ModelSettings(temperature=spec.temperature)
            if spec.temperature is not None else ModelSettings())


def _make_worker_agent(role: str, session: TauSession,
                       groups: dict[str, list[dict]], cfg: RunConfig,
                       meters: dict[str, ServingMeter],
                       layout: str = STRICT,
                       memory: str = MEMORY_NONE) -> Agent:
    """Build one worker: its slice of the domain tools + the worker prompt.

    Built once per episode and reused across delegations. Statelessness
    comes from starting each delegation with a fresh input list (see
    _run_worker), not from rebuilding the agent.
    """
    return Agent(
        name=f"{role}_agent",
        instructions=worker_prompt(role, session.wiki, memory),
        tools=_make_tools(session, tools_for_role(groups, role, layout)),
        model=_make_model(cfg, role, meters),
        model_settings=_settings(cfg, role),
    )


async def _run_worker(role: str, instruction: str, agent: Agent,
                      run_config: SDKRunConfig, session: TauSession,
                      memory: WorkerMemory) -> str:
    """One stateless delegation: one instruction in, one text report out.

    Failures are returned as text rather than raised, matching
    langgraph_multi: a worker that loops or errors must not kill the
    episode, so the supervisor reads the problem as a tool result and can
    react, and the episode still reaches a real tau-bench reward instead of
    being logged as agent_error with reward 0.
    """
    if session.delegations_exhausted:
        # the cap is a cost ceiling, not a failure: report it so the supervisor
        # wraps up with the customer instead of the episode dying outright
        session.log_delegation_refused(role)
        return (f"Error: this conversation has used its budget of "
                f"{session.max_delegations} delegations. No further delegation "
                f"is possible. Answer the customer with what you already know, "
                f"or escalate to a human agent.")

    session.log_delegation_start(role, instruction)
    turn = {"role": "user", "content": instruction}
    # preamble is live context only: regenerated from the session trajectory
    # each delegation and deliberately never stored in history
    preamble = memory.preamble(role, session)
    prior = memory.history(role)
    if preamble:
        session.log_memory_injection(role, preamble)
        prior = prior + [{"role": "user", "content": preamble}]
    try:
        result = await Runner.run(
            agent,
            input=prior + [turn],
            max_turns=WORKER_MAX_TURNS,
            run_config=run_config,
        )
        report = str(result.final_output)
        memory.update(role, full=result.to_input_list(),
                      digest=[turn, {"role": "assistant", "content": report}])
    except MaxTurnsExceeded:
        report = (f"Error: the {role} agent hit its {MAX_WORKER_STEPS}-step "
                  f"budget without finishing. Send a smaller instruction.")
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        report = f"Error: the {role} agent failed: {exc!r}"
    session.log_delegation_end(role, report)
    return report


def _make_delegation_tools(worker_agents: dict[str, Agent],
                           run_config: SDKRunConfig,
                           session: TauSession,
                           memory: WorkerMemory,
                           layout: str = STRICT) -> list[FunctionTool]:
    """The supervisor's only route to the database: one tool per worker.

    Same shim pattern as the domain tools in openai_sdk_single, one level
    up. A domain shim calls session.call_tool; a delegation shim runs a
    whole worker episode. To the supervisor both are just "call a tool, get
    a string back".
    """
    tools = []
    for info in delegation_tools_for_layout(layout):
        fn = info["function"]
        name = fn["name"]
        role = WORKER_FOR_DELEGATION_TOOL[name]

        async def _invoke(ctx, args_json: str, _role=role) -> str:
            kwargs = json.loads(args_json) if args_json else {}
            return await _run_worker(_role, kwargs.get("instruction", ""),
                                     worker_agents[_role], run_config,
                                     session, memory)

        tools.append(
            FunctionTool(
                name=name,
                description=fn.get("description", ""),
                params_json_schema=fn.get("parameters", {}),
                on_invoke_tool=_invoke,
                strict_json_schema=False,
            )
        )
    return tools


def _make_supervisor_agent(session: TauSession, cfg: RunConfig,
                           groups: dict[str, list[dict]],
                           worker_agents: dict[str, Agent],
                           run_config: SDKRunConfig,
                           meters: dict[str, ServingMeter],
                           memory: WorkerMemory,
                           layout: str = STRICT) -> Agent:
    """Build the supervisor: delegation tools + escalate/think, no data tools.

    tools_for_role(SUPERVISOR) is deliberately tiny (transfer_to_human_agents
    and think), so every lookup and every mutation has to travel through a
    delegation tool.
    """
    tools = (_make_delegation_tools(worker_agents, run_config, session, memory,
                                    layout)
             + _make_tools(session, tools_for_role(groups, SUPERVISOR, layout)))
    return Agent(
        name="supervisor_agent",
        instructions=supervisor_prompt(layout, session.wiki, memory.mode),
        tools=tools,
        model=_make_model(cfg, SUPERVISOR, meters),
        model_settings=_settings(cfg, SUPERVISOR),
    )


@register("openai_sdk", "multi_homogeneous")
def solve_strict(session: TauSession, cfg: RunConfig,
                 meters: dict[str, ServingMeter]) -> None:
    """Arm A: supervisor holds no data tools at all."""
    asyncio.run(_solve_async(session, cfg, meters, STRICT))


@register("openai_sdk", "multi_orchestrator_writes")
def solve_orchestrator_writes(session: TauSession, cfg: RunConfig,
                              meters: dict[str, ServingMeter]) -> None:
    """Arm C: supervisor holds the write tools."""
    asyncio.run(_solve_async(session, cfg, meters, ORCHESTRATOR_WRITES))


@register("openai_sdk", "multi_transaction_reads")
def solve_transaction_reads(session: TauSession, cfg: RunConfig,
                            meters: dict[str, ServingMeter]) -> None:
    """Arm D: transaction worker holds read tools as well as write tools."""
    asyncio.run(_solve_async(session, cfg, meters, TRANSACTION_READS))


@register("openai_sdk", "multi_transaction_verify")
def solve_transaction_verify(session: TauSession, cfg: RunConfig,
                             meters: dict[str, ServingMeter]) -> None:
    """Arm: transaction worker holds only precondition-verifying reads."""
    asyncio.run(_solve_async(session, cfg, meters, TRANSACTION_VERIFY))


async def _solve_async(session: TauSession, cfg: RunConfig,
                       meters: dict[str, ServingMeter], layout: str,
                       memory: WorkerMemory | None = None) -> None:
    """Shared by every openai_sdk multi-agent arm.

    `memory` is supplied by the stateful arms (see openai_sdk_stateful.py);
    stateless arms get a WorkerMemory that returns nothing.
    """
    run_config = SDKRunConfig(tracing_disabled=True)
    groups = partition_tools(session.tools_info)
    # built per episode, so memory never leaks between tasks
    memory = memory if memory is not None else WorkerMemory(MEMORY_NONE)
    worker_agents = {
        role: _make_worker_agent(role, session, groups, cfg, meters, layout,
                                 memory.mode)
        for role in WORKERS_FOR_LAYOUT[layout]
    }
    supervisor = _make_supervisor_agent(
        session, cfg, groups, worker_agents, run_config, meters, memory, layout
    )

    # Identical to openai_sdk_single._solve_async from here down: only the
    # agent differs. A MaxTurnsExceeded from the supervisor is deliberately
    # NOT caught -- a worker failing is recoverable inside the architecture,
    # but the supervisor failing IS the architecture failing, and the runner
    # should record that honestly as agent_error.
    conversation: list[dict] = [
        {"role": "user", "content": session.initial_observation}
    ]
    while not session.done:
        result = await Runner.run(
            supervisor,
            input=conversation,
            max_turns=sdk_max_turns(cfg.max_turns),
            run_config=run_config,
        )
        user_reply, done = session.respond(str(result.final_output))
        if not done:
            conversation = result.to_input_list()
            conversation.append({"role": "user", "content": user_reply})
