#!/usr/bin/env bash
# Create the vLLM container every thesis run uses (once; it is not started).
#
#   bash shell_scripts/make_thesis_container.sh            # GPUs 2,3,4,5
#   GPUS=1,2,3,4 bash shell_scripts/make_thesis_container.sh
#
# The same serving setup as vllm-35b-4gpu-b, which served the exploratory
# 4-GPU runs: image vllm/vllm-openai:v0.28.0, qwen3.5-35b-a3b with tensor
# parallel 4, --max-model-len 131072, --gpu-memory-utilization 0.75, prefix
# caching, the qwen3 reasoning parser and the qwen3_coder tool parser, the
# thesis docker network and port 8000 on localhost. Only the GPU list differs:
# GPU 6, one of vllm-35b-4gpu-b's, was shared with another user's process on
# 13 Nov 2026, so the thesis container uses four GPUs that were free.
#
# --security-opt systempaths=unconfined: the box's Docker (29.7, runc 1.4.3)
# on its 5.4 kernel cannot start a newly created container, failing with
# "can't mask dir /proc/acpi ... invalid argument". Containers created before
# the upgrade store no masked /proc paths and start fine; this option creates
# the thesis container the same way. It changes nothing vLLM sees.
#
# Fixing one container for all cells keeps wall time comparable between them.
# The GPUs are A100-SXM4-40GB on one NVSwitch, so which four does not change
# speed, only that they are not shared. run_night.sh waits until all four
# have the memory vLLM needs before it starts the container.
set -euo pipefail

NAME="${NAME:-vllm-35b-thesis}"
GPUS="${GPUS:-2,3,4,5}"

if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "container $NAME already exists:"
  docker inspect -f '  GPUs {{range .HostConfig.DeviceRequests}}{{.DeviceIDs}}{{end}}  image {{.Config.Image}}' "$NAME"
  echo "remove it first (docker rm $NAME) to recreate it"
  exit 0
fi

docker create --name "$NAME" \
  --gpus "\"device=$GPUS\"" \
  --network thesis \
  --shm-size 64g \
  -p 127.0.0.1:8000:8000 \
  -v /mnt/nas1/top010/models:/models \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  --security-opt systempaths=unconfined \
  vllm/vllm-openai:v0.28.0 \
  /models/qwen3.5-35b-a3b \
  --served-model-name qwen3.5-35b-a3b \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.75 \
  --language-model-only \
  --max-model-len 131072 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching

echo "created $NAME on GPUs $GPUS (not started; run_night.sh starts and stops it)"
