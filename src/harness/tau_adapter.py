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
    trajectory: list[dict[str, Any]] = field(default_factory=list)


class TauSession:
    def __init__(self, env, task_index: int, max_turns: int):
        self.env = env
        self.task_index = task_index
        self.max_turns = max_turns
        self.n_turns = 0
        self.n_tool_calls = 0
        self.reward = 0.0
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
        return resp.observation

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
        elif self.n_turns >= self.max_turns:
            self.done = True
            self.terminated_by = "turn_limit"
        return resp.observation, self.done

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
            trajectory=self.trajectory,
        )
