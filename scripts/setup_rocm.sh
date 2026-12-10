#!/usr/bin/env bash
# Verify the installed SDK and run the backend smoke tests.
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
    echo "The PhysLLM ROCm build requires Linux with a supported AMD GPU. On macOS use ./build_macos.sh." >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_PLATFORM=amd
if [[ ! -x "$ROCM_PATH/bin/hipcc" ]]; then
    echo "HIP compiler missing at $ROCM_PATH/bin/hipcc. Install the SDK or set ROCM_PATH." >&2
    echo "https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html" >&2
    exit 1
fi

"$ROCM_PATH/bin/hipcc" --version
if [[ -x "$ROCM_PATH/bin/amd-smi" ]]; then
    "$ROCM_PATH/bin/amd-smi" version
fi
if [[ -z "${ROCM_LIB_DIR:-}" && ! -f "$ROCM_PATH/lib/libamdhip64.so" ]]; then
    export ROCM_LIB_DIR="$ROCM_PATH/lib64"
fi
export LD_LIBRARY_PATH="${ROCM_LIB_DIR:-$ROCM_PATH/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for example in test_gpu test_matmul test_attention; do
    cargo run --release --locked -p rocm-backend --features rocm --example "$example"
done
