"""Multi-agent, LangGraph. Two arms from one code path.

    multi_homogeneous           strict layout: supervisor holds no data tools
    multi_orchestrator_writes   supervisor holds the write tools
    multi_fanout                strict, but each lookup goes to its own fresh
                                worker, one entity per worker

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

import threading

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError

from . import (FANOUT_DELEGATION_FACTOR, FANOUT_MAX_TASKS,
               FANOUT_WORKER_STEPS, langgraph_recursion_limit, register,
               worker_step_limit_langgraph)
from .langgraph_single import (_make_tools, invoke_for_text,
                               make_metered_llm)
from ..config import RunConfig
from ..metrics import ServingMeter
from ..tau_adapter import TauSession
from .multi_common import (
    LOOKUP,
    MAX_WORKER_STEPS,
    MEMORY_NONE,
    SHARED_TOOLS,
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

# converted from MAX_WORKER_STEPS in limits.py, so the two frameworks cannot
# drift apart on what "one delegation's budget" means
WORKER_STEP_LIMIT = worker_step_limit_langgraph()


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
    return make_metered_llm(spec, meters[role], cfg.reasoning)


class ToolCallBudget:
    """Domain tool calls left in the current fan-out task.

    The step limit counts model turns, not tool calls, and one turn can issue
    several calls in parallel: in the first smoke run a single task made 5
    get_order_details calls in one turn and the worker reached 91k tokens.
    This counts the calls themselves. think/calculate are free -- they read
    nothing and are never padded.

    Locked because LangGraph's tool node runs one turn's parallel calls in
    threads.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.left = limit
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.left = self.limit

    def take(self) -> bool:
        """Spend one call; False once the budget is used up."""
        with self._lock:
            if self.left <= 0:
                return False
            self.left -= 1
            return True


def _budgeted(tools: list[StructuredTool],
              budget: ToolCallBudget) -> list[StructuredTool]:
    """Wrap domain tools so calls past the budget are refused, not run.

    A refused call never reaches env.step, so it adds no padded observation
    and no action to the trajectory; the worker gets an error string telling
    it to report what it has.
    """
    out = []
    for t in tools:
        if t.name in SHARED_TOOLS:
            out.append(t)
            continue

        def _call(_t=t, **kwargs) -> str:
            if not budget.take():
                return (f"Error: this task's budget of {budget.limit} tool "
                        f"calls is used up and the call was not run. Do not "
                        f"call more tools. Report what you found, and list "
                        f"what is still needed under MISSING.")
            return _t.func(**kwargs)

        out.append(StructuredTool(name=t.name, description=t.description,
                                  args_schema=t.args_schema, func=_call))
    return out


def _make_worker_agent(role: str, session: TauSession,
                       groups: dict[str, list[dict]], llm,
                       layout: str = STRICT, memory: str = MEMORY_NONE,
                       step_limit: int = WORKER_STEP_LIMIT,
                       budget: ToolCallBudget | None = None):
    """Build one worker: its slice of the domain tools + the worker prompt.

    Built once per episode and reused across delegations. That is safe
    because a worker's statelessness comes from starting each delegation
    with a fresh message list (see _run_worker), not from rebuilding the
    agent object. The step budget belongs to the agent, not to any single
    delegation, so it is baked in here.
    """
    tools = _make_tools(session, tools_for_role(groups, role, layout))
    if budget is not None:
        tools = _budgeted(tools, budget)
    agent = create_agent(
        model=llm,
        tools=tools,
        # role-specific policy + a frame telling the worker how to read the
        # second-person language the policy still contains
        system_prompt=worker_prompt(role, session.wiki, memory,
                                    session.domain),
    )
    return agent.with_config(recursion_limit=step_limit)


def _run_worker(role: str, instruction: str, agent,
                session: TauSession, memory: WorkerMemory,
                steps: int = MAX_WORKER_STEPS,
                nudge_empty: bool = False) -> str:
    """One delegation: one instruction in, one text report out.

    Whether the worker is stateless lives entirely in the message list below.
    With MEMORY_NONE it starts from a single instruction every time; otherwise
    its retained history is prepended.

    Failures are returned as text rather than raised. A worker that loops or
    errors must not kill the episode: the supervisor reads the problem as a
    tool result and can react, so the episode still reaches a real tau-bench
    reward instead of being logged as agent_error with reward 0.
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
    turn = HumanMessage(content=instruction)
    # preamble is live context only: it is regenerated from the session
    # trajectory each delegation and deliberately never stored in history
    preamble = memory.preamble(role, session)
    prior = memory.history(role)
    if preamble:
        session.log_memory_injection(role, preamble)
        prior = prior + [HumanMessage(content=preamble)]
    try:
        full, report = invoke_for_text(agent, prior + [turn], session, role,
                                       nudge_empty)
        memory.update(role, full=full,
                      digest=[turn, AIMessage(content=report)])
    except GraphRecursionError:
        report = (f"Error: the {role} agent hit its {steps}-step "
                  f"budget without finishing. Send a smaller instruction.")
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        report = f"Error: the {role} agent failed: {exc!r}"
    session.log_delegation_end(role, report)
    return report


def _make_delegation_tools(worker_agents: dict, session: TauSession,
                           memory: WorkerMemory, layout: str = STRICT,
                           nudge_empty: bool = False) -> list[StructuredTool]:
    """The supervisor's only route to the database: one tool per worker.

    Same shim pattern as the domain tools in langgraph_single, one level up.
    A domain tool shim calls session.call_tool; a delegation shim runs a
    whole worker episode. To the supervisor both are just "call a tool,
    get a string back", which is what keeps its own loop trivial.
    """
    tools = []
    for info in delegation_tools_for_layout(layout, session.domain):
        fn = info["function"]
        name = fn["name"]
        role = WORKER_FOR_DELEGATION_TOOL[name]

        def _call(_role=role, **kwargs) -> str:
            return _run_worker(_role, kwargs.get("instruction", ""),
                               worker_agents[_role], session, memory,
                               nudge_empty=nudge_empty)

        tools.append(
            StructuredTool(
                name=name,
                description=fn.get("description", ""),
                args_schema=fn.get("parameters", {}),  # raw JSON schema
                func=_call,
            )
        )
    return tools


FANOUT_LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "call_lookup_agents",
        "description": (
            "Delegate read-only lookups (users, orders, products, prices). "
            "Each task goes to its own lookup specialist with no memory and no "
            "view of the other tasks: one entity per task, all context "
            "included. Returns one numbered report per task."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": FANOUT_MAX_TASKS,
                    "description": "Self-contained instructions, one entity each.",
                }
            },
            "required": ["tasks"],
        },
    },
}


def _make_fanout_lookup_tool(lookup_agent, session: TauSession,
                             memory: WorkerMemory, budget: ToolCallBudget,
                             nudge_empty: bool = False) -> StructuredTool:
    """call_lookup_agents: run each task in its own stateless lookup worker.

    Tasks run one after another, not in threads: TauSession is not
    thread-safe, and sequential runs keep each delegation's start/end entries
    adjacent in the trajectory, which the communication metrics rely on. Each
    task is a full delegation (logged, counted against the cap) with a fresh
    message list and a fresh tool-call budget, so no worker context ever
    holds more than FANOUT_WORKER_STEPS reads.
    """

    def _one(task: str) -> str:
        budget.reset()
        return _run_worker(LOOKUP, task, lookup_agent, session, memory,
                           nudge_empty=nudge_empty)

    def _call(**kwargs) -> str:
        tasks = [str(t) for t in (kwargs.get("tasks") or []) if str(t).strip()]
        if not tasks:
            return "Error: call_lookup_agents needs at least one task."
        run, extra = tasks[:FANOUT_MAX_TASKS], tasks[FANOUT_MAX_TASKS:]
        reports = [f"[{i}] " + _one(task) for i, task in enumerate(run, 1)]
        if extra:
            reports.append(f"Not run: {len(extra)} task(s) beyond the limit of "
                           f"{FANOUT_MAX_TASKS} per call. Send them in another "
                           f"call.")
        return "\n\n".join(reports)

    fn = FANOUT_LOOKUP_TOOL["function"]
    return StructuredTool(name=fn["name"], description=fn["description"],
                          args_schema=fn["parameters"], func=_call)


def _make_supervisor_agent(session: TauSession, cfg: RunConfig,
                           groups: dict[str, list[dict]],
                           worker_agents: dict, llm,
                           memory: WorkerMemory, layout: str = STRICT,
                           budget: ToolCallBudget | None = None):
    """Build the supervisor: delegation tools + escalate/think, no data tools.

    tools_for_role(SUPERVISOR) is deliberately tiny (transfer_to_human_agents
    and think). Every lookup and every mutation has to travel through a
    delegation tool, which is what makes the architecture's coordination
    cost show up in the token counts.
    """
    delegation = _make_delegation_tools(worker_agents, session, memory, layout,
                                        cfg.nudge_empty)
    fanout = budget is not None
    if fanout:
        delegation = [t for t in delegation if t.name != "call_lookup_agent"]
        delegation.insert(0, _make_fanout_lookup_tool(
            worker_agents[LOOKUP], session, memory, budget, cfg.nudge_empty))
    tools = delegation + _make_tools(session,
                                     tools_for_role(groups, SUPERVISOR, layout))
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=supervisor_prompt(layout, session.wiki, memory.mode,
                                        fanout=fanout, domain=session.domain),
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


@register("langgraph", "multi_transaction_verify")
def solve_transaction_verify(session: TauSession, cfg: RunConfig,
                             meters: dict[str, ServingMeter]) -> None:
    """Arm: transaction worker holds only the reads that verify its own
    preconditions -- get_* on the entities it mutates, plus calculate."""
    _solve(session, cfg, meters, TRANSACTION_VERIFY)


@register("langgraph", "multi_fanout")
def solve_fanout(session: TauSession, cfg: RunConfig,
                 meters: dict[str, ServingMeter]) -> None:
    """Strict layout, but lookups fan out: one entity per fresh worker.

    Tests the load-spreading hypothesis directly. Under multi_homogeneous one
    lookup delegation reads a user and all their orders, so the lookup worker
    carries nearly the single agent's load. Here no context -- leader or
    worker -- holds more than one entity's reads. Everything else (roles,
    policy slices, protocol, transaction worker) is identical to
    multi_homogeneous, so a difference between the two is the fan-out.
    """
    # see FANOUT_DELEGATION_FACTOR in limits.py
    session.max_delegations = cfg.max_delegations * FANOUT_DELEGATION_FACTOR
    _solve(session, cfg, meters, STRICT, fanout=True)


def _solve(session: TauSession, cfg: RunConfig,
           meters: dict[str, ServingMeter], layout: str,
           memory: WorkerMemory | None = None, fanout: bool = False) -> None:
    """Shared by every langgraph multi-agent arm.

    `memory` is supplied by the stateful arms (see langgraph_stateful.py);
    stateless arms get a WorkerMemory that returns nothing.
    """
    groups = partition_tools(session.tools_info)
    # built per episode, so memory never leaks between tasks
    memory = memory if memory is not None else WorkerMemory(MEMORY_NONE)
    # the fan-out cap is the tool-call budget. The model-turn limit stays at
    # the base arm's: a worker needs spare turns after its last real call --
    # for think, or to be refused one call past the budget -- and a turn
    # limit sized to the budget (2*2+1 steps) aborted those tasks with no
    # report at all (first full-run episode, test task 2).
    budget = ToolCallBudget(FANOUT_WORKER_STEPS) if fanout else None
    worker_agents = {
        role: _make_worker_agent(
            role, session, groups, _make_llm(cfg, role, meters), layout,
            memory.mode, WORKER_STEP_LIMIT,
            budget if role == LOOKUP else None)
        for role in WORKERS_FOR_LAYOUT[layout]
    }
    supervisor = _make_supervisor_agent(
        session, cfg, groups, worker_agents,
        _make_llm(cfg, SUPERVISOR, meters), memory, layout, budget
    )

    # Identical to langgraph_single.solve from here down: only the agent
    # differs. A GraphRecursionError from the supervisor is deliberately NOT
    # caught -- a worker failing is a recoverable event inside the
    # architecture, but the supervisor failing IS the architecture failing,
    # and the runner should record that honestly as agent_error.
    messages: list = [HumanMessage(content=session.initial_observation)]
    while not session.done:
        messages, reply = invoke_for_text(supervisor, messages, session,
                                          SUPERVISOR, cfg.nudge_empty)
        user_reply, done = session.respond(reply)
        if not done:
            messages.append(HumanMessage(content=user_reply))
