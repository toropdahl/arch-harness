#!/usr/bin/env bash
# The serving configuration used for every GPU arm in this thesis.
#
# Recorded verbatim from the live process on vs-c1 (8 x 40GB) on 2026-10-25.
# It is part of the experimental setup, not a convenience: --max-model-len,
# the quantization and the tensor-parallel size all affect throughput and
# therefore the wall-time column in the results tables, so arms served with
# different flags are not comparable to each other.
#
# --enable-auto-tool-choice plus a tool-call parser matching the model family
# are load-bearing. Without them the agent emits plain prose, never calls a
# tool, and every episode scores 0 -- which reads as a code fault rather than
# a serving misconfiguration.
#
# On vs-c1 this is normally started via Docker rather than by running this
# script; the flags are what matter and they are identical either way.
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
