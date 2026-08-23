"""Run configuration.

One YAML file fully specifies an experiment run: architecture, framework,
environment, task subset, trials, seed, and model endpoints. This is what
makes runs reproducible and comparable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelSpec:
    """One model endpoint. Works for both vLLM (local) and OpenAI (API):
    both expose the same /v1/chat/completions interface, so only base_url
    and api_key differ."""

    name: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None  # None = don't send; some models only accept their default
    max_tokens: int | None = None



    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "EMPTY")  # vLLM accepts any key


@dataclass
class RunConfig:
    run_name: str
    framework: str            # "langgraph" | "openai_sdk"
    architecture: str         # "single" | "multi_homogeneous" | "multi_heterogeneous"
    env: str = "retail"       # "retail" | "airline"
    task_split: str = "test"
    task_indices: list[int] = field(default_factory=lambda: [0])
    num_trials: int = 1
    seed: int = 42
    max_turns: int = 30       # hard cap on agent turns per episode

    # role -> ModelSpec. "agent" is required. Multi-agent heterogeneous runs
    # add e.g. "planner" and "worker". "user" is the tau-bench user simulator.
    models: dict[str, ModelSpec] = field(default_factory=dict)

    # user simulator settings (tau-bench uses litellm strings internally)
    user_model: str = "gpt-4o"
    user_provider: str = "openai"
    user_strategy: str = "llm"

    # model name -> {"input": USD per 1M tokens, "output": USD per 1M tokens}
    # Cost is computed in analysis from logged token counts, so the price
    # assumption can be swept without re-running experiments.
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    results_dir: str = "results"


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text())
    models = {
        role: ModelSpec(**spec) for role, spec in (raw.pop("models", {}) or {}).items()
    }
    cfg = RunConfig(**raw, models=models)
    if "agent" not in cfg.models:
        raise ValueError("config must define models.agent")
    if cfg.framework not in ("langgraph", "openai_sdk"):
        raise ValueError(f"unknown framework: {cfg.framework}")
    return cfg
