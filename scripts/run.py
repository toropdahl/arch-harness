#!/usr/bin/env python3
"""Run one arm of one experiment.

    python scripts/run.py configs/retail_dev.yaml \
        --framework langgraph --architecture multi_homogeneous --trials 3

The config carries the environment, task set and model endpoints; the arm is
chosen on the command line, so one config covers every arm. run_name defaults
to <task_split>_<framework>_<architecture> unless given.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.architectures import get_solver
from harness.config import load_config
from harness.runner import run

ARCHITECTURES = (
    "single",
    "multi_homogeneous",
    "multi_orchestrator_writes",
    "multi_transaction_reads",
    "multi_transaction_verify",
    "multi_stateful_digest",
    "multi_stateful_full",
    "multi_stateful_ledger",
)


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
    ap.add_argument("--concurrency", type=int,
                    help="episodes to run at once (default 1). Episodes are "
                         "independent; latency is not comparable across "
                         "different values.")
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
    if args.tasks is not None:
        cfg.task_indices = cfg.task_indices[:args.tasks]
    if args.concurrency is not None:
        cfg.concurrency = args.concurrency
    cfg.run_name = (args.run_name or
                    f"{cfg.task_split}_{cfg.framework}_{cfg.architecture}")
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
