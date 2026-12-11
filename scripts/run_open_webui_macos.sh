#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != Darwin ]]; then
    echo "This launcher requires macOS." >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Start Docker Desktop, then rerun this launcher." >&2
    exit 1
fi

if [[ -f .env ]]; then
    set -a
    source ./.env
    set +a
fi

container=physllm-macos-open-webui
image=ghcr.io/open-webui/open-webui@sha256:e395a16445712837b23b3ac3a23b9c02040a06b0db9fb6a5b95e68893ee5ee6c
mkdir -p .physllm
key_file=.physllm/open-webui-api-key
if [[ ! -s "$key_file" ]]; then
    (umask 077; openssl rand -hex 32 > "$key_file")
fi
export PHYSLLM_OPENAI_API_KEY
PHYSLLM_OPENAI_API_KEY="$(cat "$key_file")"
export OPENAI_API_KEY="$PHYSLLM_OPENAI_API_KEY"
export PHYSLLM_CHAT_BIND=0.0.0.0
export PHYSLLM_CHAT_PORT=3782
export PHYSLLM_CHAT_CONTEXT="${PHYSLLM_CHAT_CONTEXT:-4096}"

webui_started=false
backend_pid=
cleanup() {
    if [[ -n "$backend_pid" ]]; then
        kill "$backend_pid" 2>/dev/null || true
    fi
    if [[ "$webui_started" == true ]]; then
        docker stop "$container" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cargo build --release --locked -p llm-core --features web-chat --bin physllm-chat
target/release/physllm-chat &
backend_pid=$!
for ((attempt=0; attempt<120; attempt++)); do
    if printf 'Authorization: Bearer %s\n' "$PHYSLLM_OPENAI_API_KEY" |
        curl -fsS --max-time 2 -H @- http://127.0.0.1:3782/v1/models >/dev/null 2>&1; then
        break
    fi
    kill -0 "$backend_pid" 2>/dev/null || { wait "$backend_pid"; exit 1; }
    sleep 1
done
if (( attempt == 120 )); then
    echo "The Metal inference API did not finish starting." >&2
    exit 1
fi

if docker container inspect "$container" >/dev/null 2>&1; then
    if [[ "$(docker container inspect --format '{{.State.Running}}' "$container")" != true ]]; then
        docker start "$container" >/dev/null
        webui_started=true
    fi
else
    search_args=()
    if [[ -n "${BRAVE_API_KEY:-}" ]]; then
        export BRAVE_SEARCH_API_KEY="$BRAVE_API_KEY"
        search_args=(-e BRAVE_SEARCH_API_KEY -e ENABLE_WEB_SEARCH=true
                     -e WEB_SEARCH_ENGINE=brave -e WEB_SEARCH_CONCURRENT_REQUESTS=1)
    fi
    docker run -d --name "$container" -p 127.0.0.1:3000:8080 \
        -v physllm-macos-open-webui-data:/app/backend/data \
        -e ENABLE_OLLAMA_API=false -e WEBUI_AUTH=false -e OFFLINE_MODE=true \
        -e 'DEFAULT_MODEL_PARAMS={"function_calling":"legacy"}' \
        -e OPENAI_API_BASE_URL=http://host.docker.internal:3782/v1 -e OPENAI_API_KEY \
        ${search_args[@]+"${search_args[@]}"} "$image" >/dev/null
    webui_started=true
fi

echo "Open WebUI is starting at http://127.0.0.1:3000. Leave this terminal open."
wait "$backend_pid"
