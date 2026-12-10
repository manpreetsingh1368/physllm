#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    echo "Run this script on the Linux ROCm host. Connect from macOS over SSH." >&2
    exit 1
fi

# Read credentials from the directory where the launcher is run.
if [[ -f .env ]]; then
    set -a
    source ./.env
    set +a
fi

max_model_len="${PHYSLLM_MAX_MODEL_LEN:-131072}"
if [[ ! "$max_model_len" =~ ^[1-9][0-9]{0,5}$ ]] || (( max_model_len > 131072 )); then
    echo "PHYSLLM_MAX_MODEL_LEN must be an integer between 1 and 131072." >&2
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
documents=physllm-gptoss-docling
artifacts=/opt/app-root/src/.cache/docling/models
docling_image=quay.io/docling-project/docling-serve-cpu@sha256:a933b32a8a7560547e0f31c06083009fcb99839f793c0b7c96e25cdad38e5b27
# Keep the embedded text layer when present. OCR handles image-only regions.
document_params='{"do_ocr":true,"do_code_enrichment":true,"do_table_structure":true,"do_picture_description":true,"picture_description_area_threshold":0.005,"image_export_mode":"placeholder"}'
document_params="${PHYSLLM_DOCLING_PARAMS:-$document_params}"
vllm_image=vllm/vllm-openai-rocm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7
webui_image=ghcr.io/open-webui/open-webui@sha256:e395a16445712837b23b3ac3a23b9c02040a06b0db9fb6a5b95e68893ee5ee6c

ocr_args=()
if [[ -n "${PHYSLLM_OCR_DATA_DIR:-}" ]]; then
    if [[ ! -f "$PHYSLLM_OCR_DATA_DIR/osd.traineddata" ]]; then
        echo "PHYSLLM_OCR_DATA_DIR must contain Tesseract language packs and osd.traineddata." >&2
        exit 1
    fi
    ocr_dir="$(cd -- "$PHYSLLM_OCR_DATA_DIR" && pwd -P)"
    ocr_args+=(--mount "type=bind,src=$ocr_dir,dst=/ocr-languages,readonly"
               -e TESSDATA_PREFIX=/ocr-languages)
fi

web_search_args=()
if [[ -n "${BRAVE_API_KEY:-}" ]]; then
    export BRAVE_SEARCH_API_KEY="$BRAVE_API_KEY"
    web_search_args=(-e BRAVE_SEARCH_API_KEY -e ENABLE_WEB_SEARCH=true
                     -e WEB_SEARCH_ENGINE=brave -e WEB_SEARCH_CONCURRENT_REQUESTS=1)
fi

docker info >/dev/null
if ! docker network inspect "$network" >/dev/null 2>&1; then
    docker network create "$network" >/dev/null
fi

# An existing Open WebUI container keeps the environment set at creation.
if docker container inspect "$webui" >/dev/null 2>&1 &&
    ! docker container inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$webui" |
        grep -Fx 'CONTENT_EXTRACTION_ENGINE=docling' >/dev/null; then
    echo "Recreate $webui to enable Docling. Its named data volume keeps your chats." >&2
    echo "Run: docker stop $webui && docker rm $webui" >&2
    exit 1
fi

if docker container inspect "$documents" >/dev/null 2>&1; then
    docker start "$documents" >/dev/null
else
    docker run -d --name "$documents" --network "$network" \
        -v "physllm-gptoss-docling-models:$artifacts" \
        -e DOCLING_NUM_THREADS=4 ${ocr_args[@]+"${ocr_args[@]}"} "$docling_image" >/dev/null
fi

# The image bundles layout and OCR weights. Populate the two enrichment
# checkpoints in its artifacts directory before accepting uploads.
docker exec -i "$documents" python - "$artifacts" "$document_params" <<'PYTHON'
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

artifacts = Path(sys.argv[1])
options = json.loads(sys.argv[2])
models = {
    "do_picture_description": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "do_code_enrichment": "ibm-granite/granite-docling-258M",
}
for option, repo in models.items():
    if options.get(option) is not True:
        continue
    directory = artifacts / repo.replace("/", "--")
    marker = directory / ".physllm-ready"
    if marker.is_file() and (directory / "config.json").is_file() and (directory / "model.safetensors").is_file():
        continue
    snapshot_download(
        repo_id=repo,
        local_dir=directory,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    marker.touch()
PYTHON

if docker container inspect "$engine" >/dev/null 2>&1; then
    docker start "$engine" >/dev/null
else
    docker run -d --name "$engine" --network "$network" \
        --device=/dev/kfd --device=/dev/dri --group-add=video --shm-size=8g \
        -p 127.0.0.1:3800:8000 \
        --mount "type=bind,src=$model_dir,dst=/model,readonly" \
        -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER=1 \
        "$vllm_image" /model --served-model-name openai/gpt-oss-120b \
        --max-model-len "$max_model_len" --gpu-memory-utilization 0.85 \
        --enable-auto-tool-choice --tool-call-parser openai >/dev/null
fi

if docker container inspect "$webui" >/dev/null 2>&1; then
    docker start "$webui" >/dev/null
else
    docker run -d --name "$webui" --network "$network" \
        -p 127.0.0.1:3780:8080 -v physllm-gptoss-webui-data:/app/backend/data \
        -e WEBUI_AUTH=False -e ENABLE_OLLAMA_API=False -e OFFLINE_MODE=true \
        -e "OPENAI_API_BASE_URL=http://$engine:8000/v1" -e OPENAI_API_KEY=local \
        -e CONTENT_EXTRACTION_ENGINE=docling -e "DOCLING_SERVER_URL=http://$documents:5001" \
        -e DOCLING_API_TIMEOUT=600 -e "DOCLING_PARAMS=$document_params" \
        ${web_search_args[@]+"${web_search_args[@]}"} \
        "$webui_image" >/dev/null
fi

echo "GPT-OSS-120B containers launched. Follow model startup with docker logs -f $engine."
echo "PDF extraction uses $documents. Follow extraction with docker logs -f $documents."
echo "Open WebUI is published at http://127.0.0.1:3780 on the server."
