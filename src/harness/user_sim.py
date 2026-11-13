"""The tau-bench user simulator: where it runs, how it samples, what it costs.

tau-bench's LLMUserSimulationEnv makes one call per simulated customer message,

    litellm.completion(model=..., custom_llm_provider=..., messages=...)

and takes no other settings, so neither the endpoint nor the sampling can be
set through tau-bench. configure_user_simulator() replaces that method once
per process with the same call plus the run's settings:

  endpoint  user_base_url, passed as api_base. A local simulator (the same
            vLLM server as the agent) then needs no exported OPENAI_* variable,
            which the agents' own OpenAI clients could otherwise pick up.
  sampling  user_temperature and user_extra_body, e.g. Qwen's
            chat_template_kwargs to switch thinking off.
  timeout   user_request_timeout.
  cost      ADDED per call. tau-bench assigns the cost of the latest call
            (`self.total_cost = ...`), so every run before this logged only
            the last simulator call of each episode, about a tenth of the
            real spend.

The simulator's history gets {"role": "assistant", "content": ...} instead of
the full message dump. A reasoning model's message carries reasoning_content
and null tool fields that would otherwise be sent back on the next request;
for gpt-4o the content is the same, so the simulated customer sees the same
conversation as before.

Only the "llm" strategy is patched: it is the one every config uses, and the
react/verify/reflection strategies build their requests differently.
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
        res = completion(model=self.model, custom_llm_provider=self.provider,
                         messages=messages, **kwargs)
        content = res.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": content})
        self.total_cost += res._hidden_params.get("response_cost") or 0.0
        return content

    LLMUserSimulationEnv.generate_next_message = generate_next_message
