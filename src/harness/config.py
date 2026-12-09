"""Run configuration: one YAML file fully specifies a run (environment, task
subset, trials, seed, model endpoints and caps). See configs/thesis_retail.yaml.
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
    # Retries on transient API errors. Too few let rate limits kill episodes
    # under concurrency, and unevenly: arms that make more calls hit the limit
    # more often, which would confound the comparison.
    max_retries: int = 8
    # Seconds before one request is abandoned and retried (None = the client's
    # default, 600 s in the openai SDK). Must exceed the slowest legitimate
    # call: a long prompt on a local model can take minutes to prefill.
    request_timeout: float | None = None


    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "EMPTY")  # vLLM accepts any key


@dataclass
class ContextLoad:
    """Task-irrelevant content added to what agents see from tools (the
    context-load manipulation). Applied in TauSession.call_tool after env.step,
    so the database and the reward are untouched; pad_tokens=0 changes nothing.
    """

    pad_tokens: int = 0            # target extra tokens per padded observation
    # "catalog": full retail product records under a related_products key;
    # "flights": full airline flight records under a related_flights key.
    # Both carry real ids, so part of the load is interference, not only length.
    pad_source: str = "catalog"
    # read tools that return a JSON object; find_user_id_* returns a bare id,
    # write tools are left alone so the write path is never touched
    pad_tools: tuple[str, ...] = ("get_user_details", "get_order_details",
                                  "get_product_details", "list_all_product_types")

    def __post_init__(self) -> None:
        self.pad_tools = tuple(self.pad_tools)   # YAML gives a list
        if self.pad_tokens < 0:
            raise ValueError("context_load.pad_tokens must be >= 0")
        if self.pad_source not in ("catalog", "flights"):
            raise ValueError(f"unknown context_load.pad_source: "
                             f"{self.pad_source!r} (catalog | flights)")

    @property
    def enabled(self) -> bool:
        return self.pad_tokens > 0


# Per-domain defaults for what a config leaves out of context_load. Airline's
# JSON-object reads are the user, a reservation and the airport list; the two
# flight searches return JSON lists and so are never padded (as in retail,
# only objects are).
CONTEXT_LOAD_DEFAULTS = {
    "retail": {},
    "airline": {"pad_source": "flights",
                "pad_tools": ("get_user_details", "get_reservation_details",
                              "list_all_airports")},
}


REASONING_MODES = ("default", "keep", "drop")


@dataclass
class RunConfig:
    run_name: str
    framework: str            # "langgraph" | "openai_sdk"
    architecture: str         # one of scripts/run.py's ARCHITECTURES
    env: str = "retail"       # "retail" | "airline"
    task_split: str = "test"
    task_indices: list[int] = field(default_factory=lambda: [0])
    num_trials: int = 1
    seed: int = 42
    max_turns: int = 30       # hard cap on agent turns per episode
    # Delegations per episode in the multi-agent arms (see architectures/limits.py).
    max_delegations: int = 20
    # Episodes run at once. Episodes are independent (each gets its own freshly
    # loaded environment), so this only changes throughput; latency is
    # comparable only between runs at the same concurrency.
    concurrency: int = 1
    # Wall-clock backstop per episode, for runaways only; the delegation cap is
    # what bounds spend. Calibrate it to the serving latency: a ceiling copied
    # from faster API timings once cut off a quarter of the episodes on a slower
    # local model. The runner warns when more than 5% are truncated.
    max_episode_seconds: int = 1800

    # role -> ModelSpec. "agent" is required; any other role (e.g. "lookup",
    # "transaction") without its own entry uses the agent's model.
    models: dict[str, ModelSpec] = field(default_factory=dict)

    # user simulator settings (tau-bench uses litellm strings internally)
    user_model: str = "gpt-4o"
    user_provider: str = "openai"
    user_strategy: str = "llm"
    # Where the simulator's requests go (user_sim.py passes it as api_base).
    # Kept in the config so the run snapshot records which simulator produced
    # a result.
    user_base_url: str | None = None
    user_api_key_env: str = "OPENAI_API_KEY"
    # As ModelSpec.request_timeout, for the simulator (None = litellm's default).
    user_request_timeout: float | None = None
    # Sent with every simulator request when set (user_sim.py), e.g. a
    # temperature and, for Qwen, {chat_template_kwargs: {enable_thinking: false}}.
    user_temperature: float | None = None
    user_extra_body: dict | None = None

    # model name -> {"input": USD per 1M tokens, "output": USD per 1M tokens}
    # Cost is computed in analysis from logged token counts, so the price
    # assumption can be swept without re-running experiments.
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    # Context-load padding, off by default; scripts/run.py adds the level to the
    # run name so different levels never share a results folder.
    context_load: ContextLoad = field(default_factory=ContextLoad)

    # Whether the model's thinking (vLLM's `reasoning` field) is sent back on an
    # agent's later requests. By default the frameworks differ: the Agents SDK
    # sends it back, LangChain's ChatOpenAI drops it.
    #   default  each framework's own behaviour (the thesis run plan)
    #   keep     sent back in both frameworks
    #   drop     sent back in neither
    reasoning: str = "default"
    # LangGraph single and supervisor arms only: when the model thinks and then
    # writes nothing, tell it so and let it run again instead of passing on an
    # empty reply or report (langgraph_single.invoke_for_text).
    nudge_empty: bool = False

    results_dir: str = "results"


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text())
    models = {
        role: ModelSpec(**spec) for role, spec in (raw.pop("models", {}) or {}).items()
    }
    env = raw.get("env", "retail")
    if env not in CONTEXT_LOAD_DEFAULTS:
        raise ValueError(f"unknown env: {env!r} (retail | airline)")
    load = ContextLoad(**{**CONTEXT_LOAD_DEFAULTS[env],
                          **(raw.pop("context_load", None) or {})})
    cfg = RunConfig(**raw, models=models, context_load=load)
    if "agent" not in cfg.models:
        raise ValueError("config must define models.agent")
    if cfg.framework not in ("langgraph", "openai_sdk"):
        raise ValueError(f"unknown framework: {cfg.framework}")
    if cfg.reasoning not in REASONING_MODES:
        raise ValueError(f"unknown reasoning: {cfg.reasoning!r} "
                         f"({' | '.join(REASONING_MODES)})")
    return cfg
