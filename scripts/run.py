#!/usr/bin/env python3
"""Run one arm of one experiment.

    python scripts/run.py configs/retail_dev.yaml \
        --framework langgraph --architecture multi_homogeneous --trials 3

The config carries the environment, task set and model endpoints; the arm is
chosen on the command line, so one config covers every arm. run_name defaults
to <task_split>_<framework>_<architecture> unless given (airline:
airline_<task_split>_..., so it never shares a results dir with retail).
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.architectures import get_solver
from harness.config import REASONING_MODES, load_config
from harness.runner import run

ARCHITECTURES = (
    "single",
    "single_compact",
    "multi_homogeneous",
    "multi_fanout",
    "multi_handoff",
    "multi_orchestrator_writes",
    "multi_transaction_reads",
    "multi_transaction_verify",
    "multi_stateful_digest",
    "multi_stateful_full",
    "multi_stateful_ledger",
)

# Arms with airline prompts. The supervisor layouts other than strict, and
# fan-out, are written in retail's terms (orders, products, variants); see
# prompts.supervisor_prompt.
AIRLINE_ARCHITECTURES = ("single", "single_compact", "multi_homogeneous",
                         "multi_handoff")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--framework", choices=("langgraph", "openai_sdk"))
    ap.add_argument("--architecture", choices=ARCHITECTURES)
    ap.add_argument("--trials", type=int, help="override num_trials")
    ap.add_argument("--tasks", type=int,
                    help="use only the first N task indices (quick checks)")
    ap.add_argument("--run-name", help="override results/<run_name>/")
    ap.add_argument("--name-prefix", default="",
                    help="prepended to the default run_name, so a pilot never "
                         "appends into an existing results dir")
    ap.add_argument("--resume", action="store_true",
                    help="run only tasks with no episode yet in "
                         "results/<run_name>/episodes.jsonl (1-trial runs). The "
                         "resumed episodes get a new run_id; analyze_load.py "
                         "merges them, keeping the latest episode per task")
    ap.add_argument("--pad-tokens", type=int,
                    help="override context_load.pad_tokens (context-load "
                         "experiment); the level is appended to run_name")
    ap.add_argument("--concurrency", type=int,
                    help="episodes to run at once (default 1). Episodes are "
                         "independent; latency is not comparable across "
                         "different values.")
    ap.add_argument("--task-ids",
                    help="comma-separated task indices to run instead of the "
                         "config's (e.g. a subset of hard tasks)")
    ap.add_argument("--reasoning", choices=REASONING_MODES,
                    help="override reasoning: whether the model's thinking is "
                         "sent back with later requests. keep/drop is "
                         "appended to run_name (_rkeep, _rdrop)")
    ap.add_argument("--nudge-empty", action="store_true",
                    help="tell an agent whose closing message is empty to "
                         "write it again (LangGraph single and supervisor "
                         "arms); _nudge is appended to run_name")
    return ap


def preflight_models(cfg) -> None:
    """Check each endpoint actually serves the model the config names.

    A wrong model name returns an instant 404 that every episode converts into
    agent_error with zero LLM calls -- which looks like a code fault, not a
    typo. Cheap to check once; expensive to discover three episodes in.

    Advisory only when the endpoint cannot be listed: some gateways do not
    expose /v1/models, and that is not a reason to refuse to run.
    """
    import httpx

    for role, spec in cfg.models.items():
        url = spec.base_url.rstrip("/") + "/models"
        try:
            r = httpx.get(url, timeout=10.0,
                          headers={"Authorization": f"Bearer {spec.api_key}"})
            r.raise_for_status()
            served = [m.get("id") for m in (r.json().get("data") or [])]
        except Exception as exc:
            print(f"  note: could not list models at {url} ({type(exc).__name__});"
                  f" skipping preflight for role '{role}'")
            continue
        if spec.name in served:
            continue
        shown = ", ".join(served[:8]) or "(none)"
        sys.exit(
            f"\nrole '{role}': endpoint {spec.base_url} does not serve "
            f"'{spec.name}'.\n"
            f"  it serves: {shown}{' ...' if len(served) > 8 else ''}\n"
            f"  fix models.{role}.name (and the matching pricing key) in the "
            f"config, or start the server with\n"
            f"  --served-model-name {spec.name}")


def apply_overrides(cfg, args):
    """CLI beats config. Returns the config, mutated."""
    if args.framework:
        cfg.framework = args.framework
    if args.architecture:
        cfg.architecture = args.architecture
    if args.trials is not None:
        cfg.num_trials = args.trials
    if args.task_ids:
        cfg.task_indices = [int(t) for t in args.task_ids.split(",")]
    if args.tasks is not None:
        cfg.task_indices = cfg.task_indices[:args.tasks]
    if args.concurrency is not None:
        cfg.concurrency = args.concurrency
    if args.pad_tokens is not None:
        cfg.context_load = dataclasses.replace(cfg.context_load,
                                               pad_tokens=args.pad_tokens)
    if args.reasoning:
        cfg.reasoning = args.reasoning
    if args.nudge_empty:
        cfg.nudge_empty = True
    if cfg.nudge_empty and (cfg.framework != "langgraph"
                            or cfg.architecture == "multi_handoff"):
        sys.exit("nudge_empty is implemented for the LangGraph single and "
                 "supervisor arms only")
    if cfg.env == "airline" and cfg.architecture not in AIRLINE_ARCHITECTURES:
        sys.exit(f"{cfg.architecture} has no airline prompts; airline runs "
                 f"{', '.join(AIRLINE_ARCHITECTURES)}")
    # a load level must never share a results dir with another level: the
    # episodes.jsonl is append-only and analysis groups by directory
    level = (f"_pad{cfg.context_load.pad_tokens}"
             if cfg.context_load.enabled else "")
    domain = "" if cfg.env == "retail" else f"{cfg.env}_"
    # likewise a reasoning or nudge variant never shares a dir with the
    # default arm
    variant = ("" if cfg.reasoning == "default" else f"_r{cfg.reasoning}") \
        + ("_nudge" if cfg.nudge_empty else "")
    cfg.run_name = (args.run_name or
                    f"{args.name_prefix}{domain}{cfg.task_split}_{cfg.framework}_"
                    f"{cfg.architecture}{level}{variant}")
    if args.resume:
        if cfg.num_trials != 1:
            sys.exit("--resume supports 1-trial runs only")
        ep_path = Path(cfg.results_dir) / cfg.run_name / "episodes.jsonl"
        done = ({json.loads(l)["task_index"] for l in ep_path.read_text().splitlines()
                 if l.strip()} if ep_path.is_file() else set())
        cfg.task_indices = [t for t in cfg.task_indices if t not in done]
        print(f"[{cfg.run_name}] resume: {len(done)} done, "
              f"{len(cfg.task_indices)} to run")
        if not cfg.task_indices:
            sys.exit(0)
    # fail before spending anything if a model has no price
    unpriced = [s.name for s in cfg.models.values() if s.name not in cfg.pricing]
    if unpriced:
        sys.exit(f"no pricing entry for {unpriced}; cost would be logged as 0. "
                 f"Add it to '{args.config}' under pricing:")
    get_solver(cfg.framework, cfg.architecture)   # fail fast on a bad pairing
    return cfg


if __name__ == "__main__":
    args = build_parser().parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    preflight_models(cfg)
    print(f"[{cfg.run_name}] {cfg.framework}/{cfg.architecture} "
          f"{len(cfg.task_indices)} tasks x {cfg.num_trials} trials "
          f"= {len(cfg.task_indices) * cfg.num_trials} episodes "
          f"(concurrency {cfg.concurrency}, "
          f"max {cfg.max_delegations} delegations/episode)")
    run(cfg)
