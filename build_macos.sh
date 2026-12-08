#!/bin/bash
set -euo pipefail

if [[ "$(uname -s)" != Darwin ]]; then
    echo "The PhysLLM Metal build requires macOS." >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
echo "Building PhysLLM with Metal for macOS ($(uname -m))"
cargo build --release --locked -p llm-core --features metal --example gpu_inference
