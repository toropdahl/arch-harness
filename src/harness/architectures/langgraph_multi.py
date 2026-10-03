"""Multi-agent, LangGraph. Two arms from one code path.

    multi_homogeneous           strict layout: supervisor holds no data tools
    multi_orchestrator_writes   supervisor holds the write tools

Both call _solve() with a different layout; everything else is identical, so
a difference in results is attributable to the layout. Roles, prompts and the
tool partition all come from multi_common and are shared with the OpenAI SDK
implementation.

Shape of an episode:

    outer loop (identical to single-agent):
        supervisor.invoke() runs until it produces plain text
            the supervisor's tools are the two delegation tools (plus
            escalate/think); each delegation tool call runs a full worker
            episode via _run_worker and returns its report as a tool result
        supervisor's plain text -> session.respond() -> user reply
        repeat until the user stops or the turn cap is hit

There is deliberately no hand-written supervisor loop: create_agent's own
loop ("keep going until a message has no tool calls") is exactly that loop,
and reusing it keeps this architecture comparable to the single-agent
baseline, which is built from the same primitive.

All roles use the same model in the homogeneous variant, but each role has
its own ServingMeter, so cost per role is logged separately.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError

from . import langgraph_recursion_limit, register
from .langgraph_single import _make_tools, final_text, make_metered_llm
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .multi_common import (
    MAX_WORKER_STEPS,
    ORCHESTRATOR_WRITES,
    STRICT,
    TRANSACTION_READS,
    SUPERVISOR,
    WORKER_FOR_DELEGATION_TOOL,
    WORKERS_FOR_LAYOUT,
    delegation_tools_for_layout,
    partition_tools,
    supervisor_prompt,
    tools_for_role,
    worker_prompt,
)

# MAX_WORKER_STEPS is a tool-call budget; LangGraph counts graph *steps*.
# One tool call is two steps (the model decides, the tool node runs) and the
# closing message is one more.
WORKER_STEP_LIMIT = 2 * MAX_WORKER_STEPS + 1


def _make_llm(cfg: RunConfig, role: str, meters: dict[str, ServingMeter]):
    """One ChatOpenAI per role, each with its own metered HTTP client.

    Homogeneous runs define only models.agent and every role falls back to
    it; heterogeneous runs add per-role specs in the YAML with no code
    change here. The meter is registered under the role name so the runner
    logs supervisor/lookup/transaction token counts separately.
    """
    spec = cfg.models.get(role, cfg.models["agent"])
    if role not in meters:
        meters[role] = ServingMeter(role=role, model=spec.name)
    return make_metered_llm(spec, meters[role])


def _make_worker_agent(role: str, session: TauSession,
                       groups: dict[str, list[dict]], llm,
                       layout: str = STRICT):
    """Build one worker: its slice of the domain tools + the worker prompt.

    Built once per episode and reused across delegations. That is safe
    because a worker's statelessness comes from starting each delegation
    with a fresh message list (see _run_worker), not from rebuilding the
    agent object. The step budget belongs to the agent, not to any single
    delegation, so it is baked in here.
    """
    agent = create_agent(
        model=llm,
        tools=_make_tools(session, tools_for_role(groups, role, layout)),
        # role-specific policy + a frame telling the worker how to read the
        # second-person language the policy still contains
        system_prompt=worker_prompt(role, session.wiki),
    )
    return agent.with_config(recursion_limit=WORKER_STEP_LIMIT)


def _run_worker(role: str, instruction: str, agent,
                session: TauSession) -> str:
    """One stateless delegation: one instruction in, one text report out.

    Statelessness lives in the message list below: every delegation starts
    from a single instruction, with no memory of earlier ones.

    Failures are returned as text rather than raised. A worker that loops or
    errors must not kill the episode: the supervisor reads the problem as a
    tool result and can react, so the episode still reaches a real tau-bench
    reward instead of being logged as agent_error with reward 0.
    """
    session.log_delegation_start(role, instruction)
    try:
        state = agent.invoke({"messages": [HumanMessage(content=instruction)]})
        report = final_text(state["messages"])
    except GraphRecursionError:
        report = (f"Error: the {role} agent hit its {MAX_WORKER_STEPS}-step "
                  f"budget without finishing. Send a smaller instruction.")
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        report = f"Error: the {role} agent failed: {exc!r}"
    session.log_delegation_end(role, report)
    return report


def _make_delegation_tools(worker_agents: dict, session: TauSession,
                           layout: str = STRICT) -> list[StructuredTool]:
    """The supervisor's only route to the database: one tool per worker.

    Same shim pattern as the domain tools in langgraph_single, one level up.
    A domain tool shim calls session.call_tool; a delegation shim runs a
    whole worker episode. To the supervisor both are just "call a tool,
    get a string back", which is what keeps its own loop trivial.
    """
    tools = []
    for info in delegation_tools_for_layout(layout):
        fn = info["function"]
        name = fn["name"]
        role = WORKER_FOR_DELEGATION_TOOL[name]

        def _call(_role=role, **kwargs) -> str:
            return _run_worker(_role, kwargs.get("instruction", ""),
                               worker_agents[_role], session)

        tools.append(
            StructuredTool(
                name=name,
                description=fn.get("description", ""),
                args_schema=fn.get("parameters", {}),  # raw JSON schema
                func=_call,
            )
        )
    return tools


def _make_supervisor_agent(session: TauSession, cfg: RunConfig,
                           groups: dict[str, list[dict]],
                           worker_agents: dict, llm,
                           layout: str = STRICT):
    """Build the supervisor: delegation tools + escalate/think, no data tools.

    tools_for_role(SUPERVISOR) is deliberately tiny (transfer_to_human_agents
    and think). Every lookup and every mutation has to travel through a
    delegation tool, which is what makes the architecture's coordination
    cost show up in the token counts.
    """
    tools = (_make_delegation_tools(worker_agents, session, layout)
             + _make_tools(session, tools_for_role(groups, SUPERVISOR, layout)))
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=supervisor_prompt(layout, session.wiki),
    )
    # Same budget the single-agent baseline uses, for comparability.
    return agent.with_config(
        recursion_limit=langgraph_recursion_limit(cfg.max_turns))


@register("langgraph", "multi_homogeneous")
def solve_strict(session: TauSession, cfg: RunConfig,
                 meters: dict[str, ServingMeter]) -> None:
    """Arm A: supervisor holds no data tools at all."""
    _solve(session, cfg, meters, STRICT)


@register("langgraph", "multi_orchestrator_writes")
def solve_orchestrator_writes(session: TauSession, cfg: RunConfig,
                              meters: dict[str, ServingMeter]) -> None:
    """Arm C: supervisor holds the write tools and commits ids from its own
    context; the lookup worker still absorbs the verbose read traffic."""
    _solve(session, cfg, meters, ORCHESTRATOR_WRITES)


@register("langgraph", "multi_transaction_reads")
def solve_transaction_reads(session: TauSession, cfg: RunConfig,
                            meters: dict[str, ServingMeter]) -> None:
    """Arm D: as strict, but the transaction worker also holds the read tools,
    so it can satisfy the policy's read-before-write requirement itself."""
    _solve(session, cfg, meters, TRANSACTION_READS)


def _solve(session: TauSession, cfg: RunConfig,
           meters: dict[str, ServingMeter], layout: str) -> None:
    groups = partition_tools(session.tools_info)
    worker_agents = {
        role: _make_worker_agent(role, session, groups,
                                 _make_llm(cfg, role, meters), layout)
        for role in WORKERS_FOR_LAYOUT[layout]
    }
    supervisor = _make_supervisor_agent(
        session, cfg, groups, worker_agents,
        _make_llm(cfg, SUPERVISOR, meters), layout
    )

    # Identical to langgraph_single.solve from here down: only the agent
    # differs. A GraphRecursionError from the supervisor is deliberately NOT
    # caught -- a worker failing is a recoverable event inside the
    # architecture, but the supervisor failing IS the architecture failing,
    # and the runner should record that honestly as agent_error.
    messages: list = [HumanMessage(content=session.initial_observation)]
    while not session.done:
        state = supervisor.invoke({"messages": messages})
        messages = state["messages"]
        user_reply, done = session.respond(final_text(messages))
        if not done:
            messages.append(HumanMessage(content=user_reply))
