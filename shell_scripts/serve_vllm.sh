#!/usr/bin/env bash
# vLLM serving command of the exploratory phase (qwen3.5-397b, int4, 8 GPUs).
#
# The thesis runs used shell_scripts/make_thesis_container.sh instead. The serving
# flags are part of the experimental setup: the context length, quantization and
# tensor parallelism change wall time, and without --enable-auto-tool-choice and a
# matching tool-call parser the model never calls a tool.
set -euo pipefail

exec vllm serve /models/qwen3.5-397b-int4 \
  --served-model-name qwen3.5-397b \
  --tensor-parallel-size 8 \
  --quantization moe_wna16 \
  --language-model-only \
  --max-model-len 131072 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
