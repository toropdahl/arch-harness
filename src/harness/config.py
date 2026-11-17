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
    # Seconds before one request is abandoned and retried. None keeps the
    # client default -- 600s read timeout in the openai SDK, which with
    # max_retries=8 lets one stalled connection hold an episode for 90 min.
    # Observed: a gpt-4o-mini run hung 30+ min with 3 episodes blocked on
    # silent connections. Must exceed the slowest legitimate call: OpenAI
    # calls take seconds, but a 60k-token prefill on the local 397B model can
    # take minutes, so set it per endpoint.
    request_timeout: float | None = None


    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "EMPTY")  # vLLM accepts any key


@dataclass
class ContextLoad:
    """Extra, task-irrelevant content added to what agents see from tools.

    The manipulation of the context-load experiment
    (notes/2026-10-25-context-load-plan.md). Applied in TauSession.call_tool to
    the observation string AFTER env.step, so the tau-bench database and its
    reward are untouched by construction. pad_tokens=0 is a byte-for-byte
    no-op, which is what lets runs made before this existed serve as level L0.
    """

    pad_tokens: int = 0            # target extra tokens per padded observation
    # "catalog": full product records from the retail catalog, under a
    # related_products key. Realistic, but carries real-looking ids, so part
    # of the load is interference rather than pure length.
    # "flights": the airline equivalent, full flight records (schedule and
    # per-date status and prices) under a related_flights key.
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
    # Same as ModelSpec.request_timeout, for the user simulator (litellm,
    # whose default is far longer than the openai SDK's). None = default.
    user_request_timeout: float | None = None
    # Sent with every user-simulator request when set (user_sim.py). For a
    # local Qwen simulator, temperature 0 and
    #   user_extra_body: {chat_template_kwargs: {enable_thinking: false}}
    # keep it fast and repeatable; gpt-4o runs leave both unset, which is what
    # every earlier result used.
    user_temperature: float | None = None
    user_extra_body: dict | None = None

    # model name -> {"input": USD per 1M tokens, "output": USD per 1M tokens}
    # Cost is computed in analysis from logged token counts, so the price
    # assumption can be swept without re-running experiments.
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)

    # context-load experiment; the default is off. Put the level in run_name
    # (e.g. test_single_L2) so results from different levels never share a dir.
    context_load: ContextLoad = field(default_factory=ContextLoad)

    # What happens to the model's thinking between the steps of one agent
    # (notes/2026-11-17-reasoning-ablation.md). vLLM returns it apart from the
    # reply, in a `reasoning` field, and the two frameworks treat it
    # differently on their own: the Agents SDK sends it back on the assistant
    # message of every later request, LangChain's ChatOpenAI never reads it.
    #   default  each framework's own behaviour (every run before 17 Nov 2026)
    #   keep     sent back in both frameworks
    #   drop     sent back in neither
    reasoning: str = "default"
    # LangGraph single and supervisor arms only. A closing message with no
    # text (the model thought and then wrote nothing) is otherwise passed on
    # as it is: an empty reply to the customer, or an empty worker report.
    # With this on, the agent is told once or twice that its message was
    # empty and runs again (architectures/langgraph_single.invoke_for_text).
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
