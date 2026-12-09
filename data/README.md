# The thesis runs

Every run behind the thesis, one folder per run and one JSON file per episode,
numbered in the order the episodes were logged.

| runs | folders | what |
|---|---|---|
| `thesis_t*` | 69 | the thesis run plan: 60 retail and 9 airline runs |
| `reason_t*` | 30 | the reasoning ablation |
| `probe9b_*` | 3 | the heterogeneous cell (Qwen3.5-9B workers) |

The repository README ("The thesis runs") explains what an episode records and
how a run's name maps to its cell. The analysis scripts read
`results/<run>/episodes.jsonl`; `python scripts/tools/unpack_runs.py` rebuilds
those files from this folder, byte for byte as the runs logged them.

The episodes contain records from tau-bench's retail and airline databases and
its task instructions, © 2024 Sierra, used under the MIT License in
[`TAU_BENCH_LICENSE`](TAU_BENCH_LICENSE).
