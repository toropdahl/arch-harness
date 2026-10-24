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
    # Retries on transient API errors. The default of 2 was exhausted by TPM
    # rate limits under concurrency even though the required backoff was ~50ms,
    # killing 56/180 episodes in one sweep -- and unevenly, since the arms that
    # make more calls hit the limit more often. That makes a rate limit a
    # confound correlated with the variable under test, not just noise.
    max_retries: int = 8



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
    # Delegations per episode (multi-agent arms). A delegation costs the
    # supervisor one model call but spends up to MAX_WORKER_STEPS inside a
    # worker, so without this cap the real ceiling was ~1120 LLM calls.
    max_delegations: int = 20
    # Episodes to run at once. Episodes are fully independent -- each gets its
    # own tau-bench env with freshly loaded data, verified by mutating one and
    # confirming another is unaffected -- so this is safe. Latency figures are
    # NOT comparable across different concurrency levels; hold it constant
    # across arms if latency is reported.
    concurrency: int = 1
    # Wall-clock ceiling per episode, for genuine runaways only.
    #
    # MUST be calibrated to the serving latency, not copied between setups. The
    # old default of 420s came from OpenAI timings (no successful episode above
    # 339s). On a local 397B model at concurrency 8 the mean episode is ~325s,
    # so that same 420s truncated 87 of 345 episodes -- 25% -- and every one
    # scored 0, dragging an apparent 0.80 success rate down to 0.60. Worse, 19
    # tasks timed out on all three trials, so the loss was systematic rather
    # than random.
    #
    # The delegation cap is the real bound on spend; this is only a backstop
    # against an episode that will never finish, so err generous. The runner
    # warns loudly if more than 5% of episodes are truncated.
    max_episode_seconds: int = 1800

    # role -> ModelSpec. "agent" is required. Multi-agent heterogeneous runs
    # add e.g. "planner" and "worker". "user" is the tau-bench user simulator.
    models: dict[str, ModelSpec] = field(default_factory=dict)

    # user simulator settings (tau-bench uses litellm strings internally)
    user_model: str = "gpt-4o"
    user_provider: str = "openai"
    user_strategy: str = "llm"
    # Where the user simulator's requests go. tau-bench calls
    # litellm.completion(custom_llm_provider="openai"), which reads
    # OPENAI_API_BASE from the environment, so the runner exports it when this
    # is set. Keeping it in the config rather than relying on an exported
    # variable preserves the "one YAML fully specifies a run" property: the
    # snapshot records which simulator produced a result.
    #
    # The agent is unaffected either way -- it uses the explicit base_url in
    # its ModelSpec.
    user_base_url: str | None = None
    user_api_key_env: str = "OPENAI_API_KEY"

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
