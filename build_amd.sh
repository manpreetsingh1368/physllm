#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    echo "The PhysLLM ROCm build requires Linux with a supported AMD GPU. On macOS use ./build_macos.sh." >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_PLATFORM=amd
echo "Building PhysLLM with the ROCm SDK at $ROCM_PATH"
cargo build --release --locked -p llm-core --features rocm --example gpu_inference
