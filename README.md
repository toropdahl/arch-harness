# arch-harness

Experimental harness for the INF-3981 master's thesis: single-agent versus
multi-agent LLM architectures on multi-step tool-use tasks (tau-bench),
implemented in LangGraph and the OpenAI Agents SDK, evaluated as a
cost-quality frontier.

## Design decisions

**All agent actions go through `env.step`.** tau-bench scores an episode by
comparing database state against ground truth. The `TauSession` adapter is
the only path to the environment: framework tools are shims over
`session.call_tool`, and user replies go through `session.respond`. This
guarantees both frameworks interact with the benchmark identically.

**Measurement at the serving layer.** Token counts and latency are captured
by httpx event hooks on the HTTP client passed into each framework
(`metrics.ServingMeter`). Numbers come from the vLLM/OpenAI response
itself, not from LangGraph's or the SDK's self-reporting, so measurement is
identical across frameworks. Requires non-streaming responses.

**Cost is computed in analysis, not at runtime.** Episodes log raw token
counts per call, per role, per model. Cost = tokens x pricing table, so the
price-ratio assumption for the heterogeneous comparison can be swept
without re-running experiments.

**One YAML = one run.** Architecture, framework, model endpoints, task
subset, trials, seed. vLLM and OpenAI both speak `/v1/chat/completions`, so
switching between local and API models is a `base_url` change.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
export OPENAI_API_KEY=...   # for the tau-bench user simulator
```

Serving a local model on the GPU machine:

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct --port 8000
```

## Running

One config carries the environment and task set; the arm is chosen on the
command line, and `run.py` refuses to start if a model has no pricing entry.

```bash
python scripts/run.py configs/retail_dev.yaml \
    --framework langgraph --architecture multi_homogeneous --trials 3

python scripts/sweep.py configs/retail_dev.yaml --trials 3 --parallel
python scripts/sweep.py configs/retail_test.yaml --trials 3 --dry-run
```

Output per run in `results/<run_name>/`: `config.yaml` (snapshot),
`episodes.jsonl` (reward, termination reason, per-call tokens and latency,
full trajectory), `summary.json` (success rate, mean cost, latency).
Episodes that failed because vLLM or the user simulator did (connection,
timeout, server error) go to `episodes_infra.jsonl` instead, are never
scored, and are rerun by `--resume`.

## Thesis runs

Every thesis cell is listed, in run order, in `shell_scripts/plans/thesis.txt`
and uses `configs/thesis_retail.yaml` or `configs/thesis_airline.yaml` and
the `vllm-35b-thesis` container (`shell_scripts/make_thesis_container.sh`).
`shell_scripts/run_schedule.sh` runs the plan over a list of time windows from
one command (the plan file's header has it); `shell_scripts/run_night.sh` runs
one window.

`scripts/tools/thesis_figures.py` turns the finished thesis runs into the
report's figures and tables (`report/figures/thesis/`), with `stats.txt` (the
numbers the text quotes) and `catalogue.tex` (every figure with a draft caption;
compile it with `tectonic`). It skips runs still in progress, so rerun it after
each night. It reads `results/` on the machine it runs on; to work on the laptop,
pull the runs from the GPU box first (run this on the laptop; the quotes stop zsh
from expanding the `*` locally):

```bash
rsync -a 'top010@vs-c1.cs.uit.no:~/master-thesis/results/thesis_*' results/
```

## Layout

```
src/harness/
  config.py         run configuration (YAML)
  tau_adapter.py    TauSession: the env.step boundary, trajectory + delegation log
  metrics.py        serving-layer token/latency capture
  runner.py         trials loop, JSONL logging, summaries
  architectures/    one solver per (framework, architecture)
    multi_common.py       thin facade: the public surface both frameworks import
    roles.py              roles, tool partition, tool layouts
    policy.py             per-role slicing of the domain policy
    memory.py             memory modes, WorkerMemory, the attempt ledger
    prompts.py            role frame, COORDINATION_PROTOCOL, prompt assembly
    limits.py             worker steps, delegations, per-agent call budget
    langgraph_single.py   langgraph / single
    langgraph_multi.py    langgraph / stateless multi-agent arms
    langgraph_stateful.py langgraph / stateful-worker arms
    openai_sdk_single.py  openai_sdk / single
    openai_sdk_multi.py   openai_sdk / stateless multi-agent arms
    openai_sdk_stateful.py openai_sdk / stateful-worker arms
scripts/tools/
  check_partition.py   partition is complete, disjoint, correctly placed
  dump_wiki.py         write each domain policy out for reading
  show_agents.py       what every agent sees (tools, policy, prompt), offline
  render_transcript.py one episode as readable Markdown (--dry-run = free)
  thesis_figures.py    report figures, tables and stats from results/thesis_*
```

## Architectures

`single` is the baseline. The two multi-agent arms are a supervisor plus
stateless tool-partitioned workers, and differ only in where write authority
sits:

| architecture | supervisor holds | workers | write-capable agent can read? |
|---|---|---|---|
| `multi_homogeneous` | no data tools | lookup (read) + transaction (write) | no |
| `multi_orchestrator_writes` | the write tools | lookup (read) only | via lookup prose |
| `multi_transaction_reads` | no data tools | lookup (read) + transaction (read+write) | yes |

Worker memory is an orthogonal axis. Both stateful arms use the strict layout,
so the only difference from `multi_homogeneous` is what a worker carries into
its next delegation:

| architecture | worker memory |
|---|---|
| `multi_stateful_full` | its entire transcript, tool output included |
| `multi_stateful_digest` | its own earlier instructions and reports |
| `multi_stateful_ledger` | digest, plus a ledger of every tool call already attempted and how each turned out |

The stateful arms live in their own modules (`langgraph_stateful.py`,
`openai_sdk_stateful.py`) and share everything else with the stateless arms, so
worker memory is the only variable. Retained history is bounded; the ledger is
live context regenerated from the session trajectory each delegation and never
stored.

The tau-bench wiki is written in second person to a single customer-facing
agent, so handing it verbatim to a worker makes the worker believe it is
talking to a customer -- it then demands authentication using tools it does
not have, and deadlocks. `policy_for_role` gives each role the slice that
applies to it, and `COORDINATION_PROTOCOL` (shown to both sides of every
hand-off) specifies the delegation and reporting contract.

Coordination prompts are developed on the retail **dev** split (20 tasks, no
overlap with test) via the `configs/dev_*.yaml` runs, and frozen before test
evaluation.

## Status / next steps

- [x] tau-bench adapter with turn caps and error isolation
- [x] serving-layer metering
- [x] single-agent baseline in both frameworks
- [x] offline end-to-end test: scripted mock model replays ground-truth
      actions through the full loop in both frameworks, reward 1.0
      (`python tests/test_e2e_mock.py`, no API keys needed)
- [x] multi-agent homogeneous architecture (both frameworks)
- [x] multi-agent orchestrator-writes architecture (both frameworks)
- [x] multi-agent transaction-reads architecture (both frameworks)
- [x] num_trials with task-clustered bootstrap intervals + frontier plot
- [x] step budgets normalised across frameworks (model calls, not graph steps)
- [x] stateful workers: digest and full memory (both frameworks)
- [x] per-delegation logging, tau-bench reward-gate capture, user-simulator cost
- [x] role-specific domain policy + shared coordination protocol
- [ ] smoke test with real models: vLLM on the UiT GPU machines
- [ ] multi-agent heterogeneous (planner strong model, workers cheap model)
- [ ] typed delegation parameters instead of a freeform instruction string
- [ ] analysis notebook: cost-quality frontier, price-ratio sensitivity,
      failure-type breakdown

## Known caveats

- The user simulator is an LLM (default `gpt-4o` via litellm) and needs an
  API key even for fully local agent models. Its cost is logged separately
  by tau-bench (`info.user_cost`) and is not part of the agent's budget.
- Streaming responses bypass the metering hooks; keep `stream=False`.
- The LangGraph tool shims pass explicit OpenAI schemas via
  `bind_tools(session.tools_info)`; verify tool-call routing in the smoke
  test.
- `episodes.jsonl` is opened in append mode, so re-running the same
  `run_name` accumulates episodes from several code versions in one file.
  Use a fresh `run_name` per experiment.
- A model named in `models.*` with no entry in `pricing` is reported at cost
  0 and flagged only in each episode's `unpriced_models`, not in the summary.
- tau-bench replaces its action-reward info with output-reward info when a
  task has required output strings, so `r_actions` is unavailable for those
  37/115 retail test tasks.
- The two frameworks express step budgets in different units: LangGraph
  counts graph steps, the OpenAI SDK counts AI invocations. The worker budget
  is translated so both allow the same number of LLM calls; the supervisor
  budget is not, so the SDK supervisor gets roughly twice the LangGraph one.
  Neither arm comes close to its cap in practice.
