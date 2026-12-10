#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ -f .env ]]; then
    set -a
    source ./.env
    set +a
fi

features=web-chat
if [[ "$(uname -s)" == Linux ]]; then
    features=rocm,web-chat
fi

exec cargo run --release --locked -p llm-core --features "$features" --bin physllm-chat "$@"
