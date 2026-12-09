#!/usr/bin/env bash
# Create the vLLM container every thesis run used (once; it is not started).
#
#   bash shell_scripts/make_thesis_container.sh            # GPUs 2,3,4,5
#   GPUS=1,2,3,4 bash shell_scripts/make_thesis_container.sh
#
# vllm/vllm-openai:v0.28.0 serving qwen3.5-35b-a3b with tensor parallel 4,
# --max-model-len 131072, 75% of GPU memory, prefix caching, the qwen3 reasoning
# parser and the qwen3_coder tool parser, on port 8000 of localhost. One fixed
# container for every cell keeps wall time comparable between them.
#
# --security-opt systempaths=unconfined works around a runc 1.4 bug on the host's
# 5.4 kernel that stops newly created containers from starting; it changes
# nothing vLLM sees.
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
