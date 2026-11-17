"""Adapter between framework agents and the tau-bench environment loop.

Critical invariant: tau-bench computes reward from the state of the
environment database, and that database is only mutated through
``env.step``. Framework agents must therefore never invoke tau-bench tool
functions directly; every tool call and every user-facing reply goes
through this session.

An episode looks like:

    session = TauSession.start(cfg, task_index)
    obs = session.initial_observation          # first user message
    ... agent calls session.call_tool(...) any number of times ...
    obs, done = session.respond("...")         # reply to the simulated user
    ... repeat until done or session.turns_exhausted ...
    result = session.finish()
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from tau_bench.envs import get_env
from tau_bench.types import Action, RESPOND_ACTION_NAME

from .config import ContextLoad, RunConfig
from .load import pad_observation, pad_records


@dataclass
class EpisodeResult:
    task_index: int
    reward: float             # 1.0 = success, 0.0 = failure (tau-bench)
    n_agent_turns: int        # respond-actions taken
    n_tool_calls: int
    terminated_by: str        # "user_stop" | "turn_limit" | "terminal_tool"
                              # | "time_limit" | "rate_limited" | "agent_error"
                              # | "context_overflow"
    n_delegations: int = 0    # supervisor -> worker hand-offs (multi-agent only)
    n_delegations_refused: int = 0   # blocked by the per-episode cap
    reward_info: dict | None = None   # tau-bench's own breakdown of WHY reward
    user_cost: float | None = None    # what the user simulator cost (not agent budget)
    trajectory: list[dict[str, Any]] = field(default_factory=list)


class TauSession:
    def __init__(self, env, task_index: int, max_turns: int,
                 max_delegations: int = 20,
                 max_episode_seconds: float = 420.0,
                 context_load: ContextLoad | None = None,
                 domain: str = "retail"):
        self.env = env
        self.task_index = task_index
        # "retail" | "airline": multi-agent prompts and delegation tools use
        # the domain's own nouns (orders vs reservations)
        self.domain = domain
        self.context_load = context_load or ContextLoad()
        self.max_turns = max_turns
        self.max_delegations = max_delegations
        self.max_episode_seconds = max_episode_seconds
        self._started = time.monotonic()
        self.n_turns = 0
        # env.step is the one serialization point this harness must protect.
        # LangGraph's tool node runs a turn's parallel tool calls in THREADS,
        # so without this lock several threads can be inside env.step at once,
        # and `self.n_tool_calls += 1` (a load-add-store, not an atomic op) can
        # lose updates while interleaved env.step calls mutate the tau-bench
        # database -- which is what the reward is computed from.
        #
        # RLock, not Lock: a terminal tool inside call_tool reaches
        # _capture_info, and keeping the whole family reentrant means a future
        # caller cannot deadlock itself by nesting two guarded methods.
        self._lock = threading.RLock()
        self.n_tool_calls = 0
        self.n_delegations = 0
        self.n_delegations_refused = 0
        self._failed_calls: dict[tuple[str, str], int] = {}
        self.reward = 0.0
        self.reward_info: dict | None = None
        self.user_cost: float | None = None
        self.done = False
        self.terminated_by = "turn_limit"
        self.trajectory: list[dict[str, Any]] = []
        reset = env.reset(task_index=task_index)
        self.initial_observation: str = reset.observation
        self.trajectory.append({"role": "user", "content": reset.observation})
        # snapshot of the records padding is drawn from (retail catalog,
        # airline flights), taken from the freshly reset database so it is
        # identical for every arm and every trial
        self._catalog = (pad_records(env.data, self.context_load.pad_source)
                         if self.context_load.enabled else [])

    @classmethod
    def start(cls, cfg: RunConfig, task_index: int) -> "TauSession":
        env = get_env(
            env_name=cfg.env,
            user_strategy=cfg.user_strategy,
            user_model=cfg.user_model,
            user_provider=cfg.user_provider,
            task_split=cfg.task_split,
            task_index=task_index,
        )
        return cls(env, task_index, cfg.max_turns, cfg.max_delegations,
                   cfg.max_episode_seconds, cfg.context_load, cfg.env)

    # -- the only two ways an agent may act ---------------------------------

    @property
    def tools_info(self) -> list[dict]:
        """OpenAI function-calling schemas for the domain's tools."""
        return self.env.tools_info

    @property
    def wiki(self) -> str:
        """Domain policy document; goes in the agent's system prompt."""
        return self.env.wiki

    def call_tool(self, name: str, kwargs: dict[str, Any]) -> str:
        with self._lock:
            return self._call_tool(name, kwargs)

    def _call_tool(self, name: str, kwargs: dict[str, Any]) -> str:
        if self.done:
            return "Error: episode already finished."
        if self.time_exhausted:
            # no env.step: the episode is over, it just has not unwound yet
            return ("Error: this conversation has exceeded its time budget. "
                    "Make no further tool calls. Reply to the customer now.")
        self.n_tool_calls += 1
        resp = self.env.step(Action(name=name, kwargs=kwargs))
        # 23% of delegations exhausted their step budget repeating one failing
        # call. The protocol forbids it and is ignored, so say it louder in the
        # one place the model cannot skip: the tool result itself.
        observation = resp.observation
        if str(observation).startswith("Error"):
            key = (name, json.dumps(kwargs, sort_keys=True, default=str))
            self._failed_calls[key] = self._failed_calls.get(key, 0) + 1
            n = self._failed_calls[key]
            if n > 1:
                observation = (
                    f"{observation}\n\n[You have now made this exact call "
                    f"{n} times and it has failed every time. It will not "
                    f"succeed. Stop calling it. Report STATUS: BLOCKED and "
                    f"name in MISSING what you need in order to proceed.]")
        # context-load experiment: pad what the AGENT sees, after env.step has
        # already run -- the database, and so the reward, never see it
        observation, pad = pad_observation(observation, name, kwargs,
                                           self.task_index, self.context_load,
                                           self._catalog)
        entry = {"role": "tool", "name": name, "kwargs": kwargs,
                 "observation": observation}
        if pad is not None:
            entry.update(pad)
        self.trajectory.append(entry)
        if resp.done:
            # tau-bench treats some tools (transfer_to_human_agents) as
            # terminal: env.step scores the episode right there and the episode
            # is over. The session MUST stop here.
            #
            # Letting it continue -- which this adapter used to do, to avoid a
            # "behaviour change" -- silently corrupted the reward. Env's
            # calculate_reward() reloads the database and replays the gold
            # actions to build the reference hash, and never restores the
            # agent's state:
            #
            #     data_hash = self.get_data_hash()      # agent state
            #     self.data = self.data_load_func()     # reset
            #     for action in self.task.actions: self.step(action)
            #     gt_data_hash = self.get_data_hash()   # env.data is now GOLD
            #
            # So after the terminal tool the live database held the gold state.
            # Scoring again at ###STOP### then compared gold against gold and
            # r_actions was automatically true. 178 episodes across 20 runs
            # were affected and 158 of them scored 1.0, biasing results toward
            # whichever arm escalated most -- the multi-agent arms.
            self.done = True
            self.reward = resp.reward
            self.terminated_by = "terminal_tool"
            self._capture_info(resp)
            self.trajectory.append(
                {"role": "env_terminal", "name": name,
                 "reward_at_terminal_tool": resp.reward,
                 "note": "terminal tool fired; episode ended here"}
            )
        return observation

    # -- observation only: delegations are not env actions -------------------

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self._started

    @property
    def time_exhausted(self) -> bool:
        """True once the episode has run past its wall-clock ceiling.

        Needed because the delegation cap bounds worker spend only: the
        supervisor's outer loop can run max_turns customer turns, each allowing
        agent_call_budget model calls over an accumulating message list. A
        stuck episode otherwise blocks the whole run when concurrency is 1.
        """
        return self.elapsed_s > self.max_episode_seconds

    @property
    def delegations_exhausted(self) -> bool:
        """True once the per-episode delegation cap is reached.

        The cap exists because a delegation is one model call to the supervisor
        but up to MAX_WORKER_STEPS calls inside a worker, so the supervisor's
        own budget does not bound the real cost. Solvers check this and report
        back instead of running the worker, which keeps the episode alive long
        enough to reach a genuine tau-bench reward.
        """
        return (self.n_delegations >= self.max_delegations
                or self.time_exhausted)

    def log_delegation_start(self, role: str, instruction: str) -> None:
        with self._lock:
            return self._log_delegation_start(role, instruction)

    def _log_delegation_start(self, role: str, instruction: str) -> None:
        """Record a supervisor -> worker hand-off. Appended before the worker
        runs, so the worker's tool calls appear nested between this entry and
        the matching end entry."""
        self.n_delegations += 1
        self.trajectory.append(
            {"role": "delegation_start", "worker": role,
             "instruction": instruction}
        )

    def log_memory_injection(self, role: str, text: str) -> None:
        with self._lock:
            return self._log_memory_injection(role, text)

    def _log_memory_injection(self, role: str, text: str) -> None:
        """Record extra context handed to a worker (e.g. the attempt ledger).

        The injected text is deliberately not stored in the worker's history --
        it is regenerated each delegation so it cannot compound -- which also
        means it would otherwise leave no trace at all. Logging it here is what
        makes the mechanism observable after the fact.
        """
        self.trajectory.append(
            {"role": "memory_injection", "worker": role,
             "chars": len(text), "text": text}
        )

    def log_delegation_refused(self, role: str, note: str | None = None) -> None:
        with self._lock:
            return self._log_delegation_refused(role, note)

    def _log_delegation_refused(self, role: str,
                                note: str | None = None) -> None:
        """Record a delegation (or a multi_handoff handoff) that was refused
        rather than run: by the per-episode cap, unless the solver gives
        another reason (prompts.HANDOFF_REFUSED_TURN_NOTE)."""
        self.trajectory.append(
            {"role": "delegation_refused", "worker": role,
             "note": note or f"delegation cap of {self.max_delegations} reached"}
        )
        self.n_delegations_refused += 1

    def log_handoff(self, source: str, target: str, note: str) -> None:
        with self._lock:
            return self._log_handoff(source, target, note)

    def _log_handoff(self, source: str, target: str, note: str) -> None:
        """Record control of the conversation passing between agents
        (multi_handoff). Counted as a delegation so the same per-episode cap
        stops two agents from passing the customer back and forth forever."""
        self.n_delegations += 1
        self.trajectory.append(
            {"role": "handoff", "from": source, "to": target, "note": note}
        )

    def log_empty_nudge(self, who: str) -> None:
        """Record that an agent's closing message had no text and it was told
        so and run again (RunConfig.nudge_empty)."""
        with self._lock:
            self.trajectory.append({"role": "empty_nudge", "agent": who})

    def log_delegation_end(self, role: str, report: str) -> None:
        with self._lock:
            return self._log_delegation_end(role, report)

    def _log_delegation_end(self, role: str, report: str) -> None:
        """Record the text report the worker handed back to the supervisor."""
        self.trajectory.append(
            {"role": "delegation_end", "worker": role, "report": report}
        )

    def respond(self, content: str) -> tuple[str, bool]:
        with self._lock:
            return self._respond_guarded(content)

    def _respond_guarded(self, content: str) -> tuple[str, bool]:
        """Send a message to the simulated user. Returns (user_reply, done)."""
        if self.time_exhausted and not self.done:
            self.done = True
            self.terminated_by = "time_limit"
            self.trajectory.append({"role": "assistant", "content": content})
            return "", True
        return self._respond(content)

    def _respond(self, content: str) -> tuple[str, bool]:
        """Send a message to the simulated user. Returns (user_reply, done)."""
        if self.done:
            return "", True
        self.n_turns += 1
        resp = self.env.step(
            Action(name=RESPOND_ACTION_NAME, kwargs={"content": content})
        )
        self.trajectory.append({"role": "assistant", "content": content})
        self.trajectory.append({"role": "user", "content": resp.observation})
        if resp.done:
            self.done = True
            self.reward = resp.reward
            self.terminated_by = "user_stop"
            self._capture_info(resp)
        elif self.n_turns >= self.max_turns:
            self.done = True
            self.terminated_by = "turn_limit"
        return resp.observation, self.done

    def _capture_info(self, resp) -> None:
        """Pull tau-bench's own reward breakdown off the final EnvResponse.
        reward_info says WHICH gate failed: r_actions (database hash) or
        r_outputs (a required string missing from the agent's replies)."""
        info = getattr(resp, "info", None)
        if info is None:
            return
        self.user_cost = getattr(info, "user_cost", None)
        ri = getattr(info, "reward_info", None)
        if ri is not None:
            self.reward_info = ri.model_dump(mode="json")

    @property
    def turns_exhausted(self) -> bool:
        return self.n_turns >= self.max_turns

    RATE_LIMIT_MARKERS = ("ratelimit", "rate limit", "rate_limit",
                          "error code: 429", "429 -")
    # The prompt outgrew the serving context window (vLLM --max-model-len,
    # OpenAI context_length_exceeded). Expected only under the context-load
    # experiment, where it is a consequence of the manipulation interacting
    # with a serving limit -- not an architecture failure and not a normal
    # agent bug -- so it is labelled and reported separately.
    CONTEXT_OVERFLOW_MARKERS = ("maximum context length", "context_length_exceeded",
                                "maximum model length", "max_model_len",
                                "context window")

    def finish(self, error: str | None = None) -> EpisodeResult:
        if error is not None:
            low = error.lower()
            # An episode killed by a provider rate limit says nothing about the
            # architecture. Recording it as agent_error would score it 0 and
            # penalise exactly the arms that make the most calls.
            if any(m in low for m in self.RATE_LIMIT_MARKERS):
                self.terminated_by = "rate_limited"
            elif any(m in low for m in self.CONTEXT_OVERFLOW_MARKERS):
                self.terminated_by = "context_overflow"
            else:
                self.terminated_by = "agent_error"
            self.trajectory.append({"role": "system", "error": error})
        return EpisodeResult(
            task_index=self.task_index,
            reward=self.reward,
            n_agent_turns=self.n_turns,
            n_tool_calls=self.n_tool_calls,
            terminated_by=self.terminated_by,
            n_delegations=self.n_delegations,
            n_delegations_refused=self.n_delegations_refused,
            reward_info=self.reward_info,
            user_cost=self.user_cost,
            trajectory=self.trajectory,
        )
