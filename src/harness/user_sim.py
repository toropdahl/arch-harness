"""Runs tau-bench's user simulator with the run's own endpoint, sampling and
timeout, which tau-bench offers no setting for.

configure_user_simulator() replaces LLMUserSimulationEnv's model call, once per
process, with the same litellm call plus user_base_url, user_temperature,
user_extra_body and user_request_timeout. It also sums the simulator's cost over
all calls (tau-bench keeps only the last call's) and sends earlier messages back
as plain content. Only the "llm" strategy is patched.
"""

from __future__ import annotations

import os

from litellm import completion
from tau_bench.envs.user import LLMUserSimulationEnv

from .config import RunConfig


def user_completion_kwargs(cfg: RunConfig) -> dict:
    """Extra litellm arguments for every simulator request."""
    kwargs: dict = {}
    if cfg.user_base_url:
        kwargs["api_base"] = cfg.user_base_url
        kwargs["api_key"] = os.environ.get(cfg.user_api_key_env) or "EMPTY"
    if cfg.user_request_timeout is not None:
        kwargs["timeout"] = cfg.user_request_timeout
    if cfg.user_temperature is not None:
        kwargs["temperature"] = cfg.user_temperature
    if cfg.user_extra_body:
        kwargs["extra_body"] = cfg.user_extra_body
    return kwargs


def configure_user_simulator(cfg: RunConfig) -> None:
    """Point every LLMUserSimulationEnv in this process at cfg's simulator.
    Call before any env is built: tau-bench's simulator makes its first
    request inside its constructor."""
    if cfg.user_strategy != "llm":
        if (cfg.user_base_url or cfg.user_temperature is not None
                or cfg.user_extra_body):
            raise ValueError(f"user simulator settings are only applied to the "
                             f"'llm' strategy, not {cfg.user_strategy!r}")
        return
    kwargs = user_completion_kwargs(cfg)

    def generate_next_message(self, messages):
        # tau-bench's own call, plus the run's endpoint and sampling settings
        res = completion(model=self.model, custom_llm_provider=self.provider,
                         messages=messages, **kwargs)
        content = res.choices[0].message.content or ""
        # only the text goes back into the history, not the full message object
        self.messages.append({"role": "assistant", "content": content})
        # summed over calls (tau-bench overwrites it with the latest call's cost)
        self.total_cost += res._hidden_params.get("response_cost") or 0.0
        return content

    LLMUserSimulationEnv.generate_next_message = generate_next_message
