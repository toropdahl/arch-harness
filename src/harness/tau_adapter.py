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

from dataclasses import dataclass, field
from typing import Any

from tau_bench.envs import get_env
from tau_bench.types import Action, RESPOND_ACTION_NAME

from .config import RunConfig


@dataclass
class EpisodeResult:
    task_index: int
    reward: float             # 1.0 = success, 0.0 = failure (tau-bench)
    n_agent_turns: int        # respond-actions taken
    n_tool_calls: int
    terminated_by: str        # "user_stop" | "turn_limit" | "agent_error"
    n_delegations: int = 0    # supervisor -> worker hand-offs (multi-agent only)
    reward_info: dict | None = None   # tau-bench's own breakdown of WHY reward
    user_cost: float | None = None    # what the user simulator cost (not agent budget)
    trajectory: list[dict[str, Any]] = field(default_factory=list)


class TauSession:
    def __init__(self, env, task_index: int, max_turns: int):
        self.env = env
        self.task_index = task_index
        self.max_turns = max_turns
        self.n_turns = 0
        self.n_tool_calls = 0
        self.n_delegations = 0
        self.reward = 0.0
        self.reward_info: dict | None = None
        self.user_cost: float | None = None
        self.done = False
        self.terminated_by = "turn_limit"
        self.trajectory: list[dict[str, Any]] = []
        reset = env.reset(task_index=task_index)
        self.initial_observation: str = reset.observation
        self.trajectory.append({"role": "user", "content": reset.observation})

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
        return cls(env, task_index, cfg.max_turns)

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
        if self.done:
            return "Error: episode already finished."
        self.n_tool_calls += 1
        resp = self.env.step(Action(name=name, kwargs=kwargs))
        self.trajectory.append(
            {"role": "tool", "name": name, "kwargs": kwargs,
             "observation": resp.observation}
        )
        if resp.done:
            # tau-bench treats some tools (transfer_to_human_agents) as
            # terminal and scores the episode right there. The agent loop
            # deliberately keeps running -- stopping it would be a behaviour
            # change -- but record that it happened.
            self.trajectory.append(
                {"role": "env_terminal", "name": name,
                 "reward_at_terminal_tool": resp.reward,
                 "note": "terminal tool fired; session continued"}
            )
        return resp.observation

    # -- observation only: delegations are not env actions -------------------

    def log_delegation_start(self, role: str, instruction: str) -> None:
        """Record a supervisor -> worker hand-off. Appended before the worker
        runs, so the worker's tool calls appear nested between this entry and
        the matching end entry."""
        self.n_delegations += 1
        self.trajectory.append(
            {"role": "delegation_start", "worker": role,
             "instruction": instruction}
        )

    def log_delegation_end(self, role: str, report: str) -> None:
        """Record the text report the worker handed back to the supervisor."""
        self.trajectory.append(
            {"role": "delegation_end", "worker": role, "report": report}
        )

    def respond(self, content: str) -> tuple[str, bool]:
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

    def finish(self, error: str | None = None) -> EpisodeResult:
        if error is not None:
            self.terminated_by = "agent_error"
            self.trajectory.append({"role": "system", "error": error})
        return EpisodeResult(
            task_index=self.task_index,
            reward=self.reward,
            n_agent_turns=self.n_turns,
            n_tool_calls=self.n_tool_calls,
            terminated_by=self.terminated_by,
            n_delegations=self.n_delegations,
            reward_info=self.reward_info,
            user_cost=self.user_cost,
            trajectory=self.trajectory,
        )
