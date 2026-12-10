#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    echo "Run this script on the Linux ROCm host. Connect from macOS over SSH." >&2
    exit 1
fi

model_dir="${1:-$HOME/models/gpt-oss-120b}"
if (( $# > 1 )) || [[ ! -f "$model_dir/config.json" || ! -f "$model_dir/model.safetensors.index.json" ]]; then
    echo "Usage: $0 [directory containing the GPT-OSS-120B MXFP4 checkpoint]" >&2
    exit 1
fi
model_dir="$(cd -- "$model_dir" && pwd -P)"

network=physllm-gptoss-trial
engine=physllm-gptoss120b
webui=physllm-gptoss-webui
vllm_image=vllm/vllm-openai-rocm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7
webui_image=ghcr.io/open-webui/open-webui@sha256:e395a16445712837b23b3ac3a23b9c02040a06b0db9fb6a5b95e68893ee5ee6c

docker info >/dev/null
if ! docker network inspect "$network" >/dev/null 2>&1; then
    docker network create "$network" >/dev/null
fi

if docker container inspect "$engine" >/dev/null 2>&1; then
    docker start "$engine" >/dev/null
else
    docker run -d --name "$engine" --network "$network" \
        --device=/dev/kfd --device=/dev/dri --group-add=video --shm-size=8g \
        -p 127.0.0.1:3800:8000 \
        --mount "type=bind,src=$model_dir,dst=/model,readonly" \
        -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER=1 \
        "$vllm_image" /model --served-model-name openai/gpt-oss-120b \
        --max-model-len 8192 --gpu-memory-utilization 0.85 >/dev/null
fi

if docker container inspect "$webui" >/dev/null 2>&1; then
    docker start "$webui" >/dev/null
else
    docker run -d --name "$webui" --network "$network" \
        -p 127.0.0.1:3780:8080 -v physllm-gptoss-webui-data:/app/backend/data \
        -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False -e OFFLINE_MODE=true \
        -e "OPENAI_API_BASE_URL=http://$engine:8000/v1" -e OPENAI_API_KEY=local \
        "$webui_image" >/dev/null
fi

echo "GPT-OSS-120B containers launched. Follow model startup with docker logs -f $engine."
echo "Open WebUI is published at http://127.0.0.1:3780 on the server."
