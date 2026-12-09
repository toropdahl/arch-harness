# arch-harness

The experimental harness behind the master's thesis **A Controlled Comparison
of Single-Agent and Multi-Agent LLM Architectures for Multi-Step Tool Use**
(Tor Opdahl, INF-3981, UiT The Arctic University of Norway, 2026).

It runs single-agent and multi-agent systems on the retail and airline domains
of [τ-bench](https://github.com/sierra-research/tau-bench), builds every
architecture in two frameworks, **LangGraph** and the **OpenAI Agents SDK**, and
measures task success, tokens and time the same way for every system. All agent
roles, and the simulated user, are served by one locally hosted model,
Qwen3.5-35B-A3B on vLLM. Every episode of the thesis runs is published in
[`data/`](data/).

## Quick start with your own OpenAI key

No GPU needed: three retail tasks on gpt-4o, with the single agent and the
handoff arm, cost roughly $1 to $3.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
export OPENAI_API_KEY=sk-...
./quickstart.sh                    # or e.g. ./quickstart.sh multi_homogeneous
```

The settings are in [`configs/quickstart_openai.yaml`](configs/quickstart_openai.yaml)
(change `models.agent.name` and its `pricing` entry to try another model). The
results go to `results/quickstart_test_langgraph_<arm>/`, and an episode can be
read as a transcript with
`python scripts/tools/render_transcript.py results/<run>/episodes.jsonl --dry-run`.
These runs use gpt-4o for the agents and the simulated customer, so their numbers
are not comparable with the thesis's.

## Architectures

| name in the code | name in the thesis | what it is |
|---|---|---|
| `single` | Single | one agent with every tool |
| `single_compact` | Trimming | the single agent, clearing old tool output once the context passes 12k tokens |
| `multi_homogeneous` | Supervisor | a supervisor that talks to the customer and delegates to a lookup worker and a transaction worker |
| `multi_fanout` | Fan-out | the supervisor, splitting each lookup into one-entity tasks, each given to its own lookup worker |
| `multi_handoff` | Handoff | a triage agent and an action agent that hand the conversation to each other |

The other arms in `scripts/run.py` (tool layouts and stateful workers) belong to
the exploratory phase before the thesis runs and are not reported in the thesis.

## How a run works

- **All agent actions go through `env.step`.** The `TauSession` adapter
  (`src/harness/tau_adapter.py`) is the only path to the benchmark environment:
  framework tools are thin shims over `session.call_tool`, so both frameworks
  meet the benchmark identically.
- **Cost is measured at the serving layer.** Token counts and latency come from
  the model server's own responses, captured by HTTP hooks
  (`src/harness/metrics.py`), not from the frameworks' self-reporting.
- **One YAML file is one run.** It fixes the environment, the task split, the
  model endpoints, the caps and the trials; the arm, the framework, the padding
  level and the reasoning mode are set on the command line.
- **Prompts are shared.** One prompt builder (`architectures/prompts.py`) serves
  both frameworks, including the coordination protocol of the multi-agent arms.

## Setup

Python 3.11 or newer (the thesis runs used 3.12):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

The model is served by vLLM in a Docker container on a GPU machine. The exact
container used for every thesis run (vLLM v0.28.0, four A100-40GB GPUs, tensor
parallel 4) is created by:

```bash
bash shell_scripts/make_thesis_container.sh
```

## Running

A single cell, here the handoff arm on the retail test split with 8 000 tokens
of padding per tool read:

```bash
python scripts/run.py configs/thesis_retail.yaml \
    --framework langgraph --architecture multi_handoff --pad-tokens 8000
```

Several arms at once:

```bash
python scripts/sweep.py configs/thesis_retail.yaml \
    --arms single multi_homogeneous multi_handoff --frameworks langgraph openai_sdk
```

Useful options: `--trials`, `--pad-tokens`, `--reasoning default|keep|drop`
(whether the model's reasoning is replayed between calls), `--resume` (skip
finished episodes), `--task-ids`, `--dry-run`.

Each run writes `results/<run_name>/`: `config.yaml` (the resolved configuration,
with the harness commit that ran it), `episodes.jsonl` (reward, termination
reason, per-call tokens and latency, full trajectory) and `summary.json`.
Episodes that failed because the model server or the simulator did are kept
apart in `episodes_infra.jsonl`, never scored, and rerun by `--resume`.

## Reproducing the thesis

| runs | plan | harness commit |
|---|---|---|
| the thesis run plan (69 runs, `thesis_t*`) | `shell_scripts/plans/thesis.txt` | `36d9caf` (first night), `82a479a` (the rest) |
| the reasoning ablation (`reason_t*`) | `shell_scripts/plans/reasoning.txt` | `55c36d4` |
| the heterogeneous cell, 9B workers (`probe9b_*`) | `configs/probe_hetero_9b.yaml`, see below | `55c36d4` |

`55c36d4` adds the reasoning switch (`--reasoning`) and the empty-message nudge
(`--nudge-empty`) to the harness of the plan; with both at their defaults it
behaves as in the plan. The harness in this repository behaves exactly as at
`55c36d4`. The later changes add the analysis scripts, the quick start, the
published runs and this README; remove the configurations and scripts of the
exploratory phase; pin τ-bench to commit `59a200c` (the one every run used);
shorten comments and docstrings; and let three shell scripts print their usage
text whatever its length.

Each run records the harness commit that ran it in its `config.yaml`. Before
publication, this history was rewritten to remove private working notes and logs
and to edit one commit message. No code changed, but every commit has a new
hash; the hashes recorded in the run logs, and cited in the thesis, map to this
repository as follows:

| recorded | here |
|---|---|
| `c064278` | `36d9caf` |
| `8c5eace` | `82a479a` |
| `c22c4ae` | `55c36d4` |

A plan runs unattended, night by night, and resumes where it stopped:

```bash
bash shell_scripts/run_night.sh shell_scripts/plans/thesis.txt --until=09:00
```

The weights are Qwen3.5-35B-A3B at Hugging Face revision
`59d61f3ce65a6d9863b86d2e96597125219dc754`. The heterogeneous cell adds
Qwen3.5-9B workers (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`),
served from the same vLLM image on one GPU, on port 8001:

```bash
vllm serve /models/qwen3.5-9b --served-model-name qwen3.5-9b \
    --gpu-memory-utilization 0.85 --language-model-only --max-model-len 65536 \
    --reasoning-parser qwen3 --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder --enable-prefix-caching
```

and each of its three trials ran as:

```bash
python scripts/sweep.py configs/probe_hetero_9b.yaml --arms multi_homogeneous \
    --pad-tokens 0 --reasoning keep --trials 1 --name-prefix probe9b_
```

(trials 2 and 3 with the prefixes `probe9b_t2_` and `probe9b_t3_`).

## The thesis runs

[`data/`](data/) holds every run behind the thesis, one folder per run: the 69
runs of the plan (`thesis_t*`), the 30 of the reasoning ablation (`reason_t*`)
and the three trials of the heterogeneous cell (`probe9b_*`), 11 145 episodes in
all. Each folder holds the run's `config.yaml` (with the harness commit that ran
it), its `summary.json`, and `episodes/`, with one JSON file per episode,
numbered in the order the episodes were logged:

```
data/thesis_t3_test_langgraph_multi_handoff/episodes/0036_task_040.json
```

An episode records its `reward` and how it ended (`terminated_by`), tau-bench's
own breakdown of the reward (`reward_info`), its tokens, cost and wall time
(`metrics`), every model call (`calls`), and the full `trajectory`: every
message, every tool call with its arguments and result, and every delegation or
handoff. A run's name gives its cell:

```
thesis_t<trial>_[airline_]test_<framework>_<arm>[_pad<tokens>]
reason_t<trial>_test_<framework>_<arm>[_pad<tokens>]_r<keep|drop>[_nudge]
probe9b_[t2_|t3_]test_langgraph_multi_homogeneous_rkeep
```

where `single_compact` is Trimming, no `_pad` means no padding, and the thesis
plan ran each framework's default reasoning mode. The simulated customers are a
language model playing tau-bench's task instructions, so their names and email
addresses are invented; error tracebacks show the file paths of the GPU machine.

## Analysis

Every number in the thesis is computed from the logged episodes by a script in
`scripts/tools/`:

| script | what it produces |
|---|---|
| `thesis_figures.py` | the result figures and tables, and the statistics the text quotes |
| `classify_failures.py` | the failure classes (writes compared with the reference solution) |
| `analyze_reasoning.py`, `reasoning_figures.py` | the reasoning ablation |
| `rq3_hetero.py`, `rq3_breakeven.py` | the heterogeneous cell and the break-even prices |
| `handoff_tokens_test.py`, `fit_matched.py` | Handoff's token test and the overflow-matched comparison |
| `thesis_details.py` | further per-cell details (call counts, prompt sizes, times) |
| `check_partition.py` | checks that the tool partition is complete and correctly placed |
| `render_transcript.py` | one episode as a readable transcript |
| `unpack_runs.py` | rebuilds `results/<run>/episodes.jsonl` from `data/` |

The scripts read `results/<run>/episodes.jsonl`, the format the harness writes.
To run them on the published runs, rebuild those files first; they come out
byte for byte as the runs logged them:

```bash
python scripts/tools/unpack_runs.py
python scripts/tools/thesis_figures.py --out figures
```

## Tests

An offline test suite (`tests/`) exercises every arm in both frameworks against
a scripted mock model, with no API keys and no GPU. Each script runs on its own:

```bash
python tests/test_e2e_mock.py
python tests/test_e2e_multi_mock.py
```

## Layout

```
src/harness/
  config.py          run configuration (YAML)
  tau_adapter.py     TauSession: the env.step boundary, trajectory and delegation log
  metrics.py         serving-layer token and latency capture
  runner.py          trials loop, JSONL logging, summaries
  load.py            context-load padding of tool results
  user_sim.py        the simulated user on the local model
  architectures/     one solver per framework and architecture, plus the shared
                     roles, tool partition, policy slicing, prompts and limits
scripts/             run.py (one cell), sweep.py (many cells), tools/ (analysis)
configs/             thesis_retail.yaml and thesis_airline.yaml (the thesis runs),
                     probe_hetero_9b.yaml (the heterogeneous cell),
                     quickstart_openai.yaml (the quick start)
shell_scripts/       the vLLM container, the run plans and the night scheduler
data/                every episode of the thesis runs, one file each
tests/               the offline test suite
quickstart.sh        the quick start with your own OpenAI key
```

## License

No license is granted for the code: all rights reserved. It is published so that
the results of the thesis can be inspected. The episodes in `data/` contain
records from [τ-bench](https://github.com/sierra-research/tau-bench)'s databases
and task instructions, © 2024 Sierra, used under the MIT License
(`data/TAU_BENCH_LICENSE`).
