# PhysLLM

GPU-accelerated LLM inference engine built from scratch in Rust with custom HIP kernels. Runs on AMD (ROCm) and NVIDIA (CUDA) GPUs. Currently serving **GPT-OSS-20B** at 45+ tokens/sec on AMD Instinct MI300X.

---

## What Is This

A custom LLM runtime with 20 hand-written GPU kernels, Mixture-of-Experts (MoE) support, and an OpenAI-compatible API. Built for AMD MI300X. GPU support depends on your backend and hardware.

**Tested on:** AMD Instinct MI300X (196GB VRAM) — Ubuntu 24.04 — ROCm 10

---

## macOS Metal inference

Dense text generation through `llm_core::InferenceEngine` supports Metal on Apple
silicon and on Intel Macs with Metal-compatible discrete graphics. Install Rust
and the Xcode Command Line Tools, then build from the repository:

```sh
./build_macos.sh
./target/release/examples/gpu_inference
```

The script runs `cargo build --release --locked -p llm-core --features metal --example gpu_inference`.
It builds the inference library and device demo without a HIP SDK. Run the
hardware smoke test to exercise token generation on the selected GPU:

```sh
cargo test -p llm-core --features metal --test metal_inference -- --ignored --nocapture
```

`GpuDevice::open_best()` prefers a discrete GPU, such as the Radeon Pro 5300M,
over an integrated GPU. Set `PHYSLLM_DEVICE` to a zero-based device index in that
order to select a GPU explicitly. `PHYSLLM_DEVICE=cpu` selects the CPU device
for callers that use the CPU fallback operations.

Metal accelerates token embeddings, the dense transformer, and output projection.
Model weights are uploaded when they fit the GPU's memory budget. On discrete
GPUs such as the Radeon Pro 5300M, the prompt demo verifies that every weight
tensor is backed by a private Metal buffer in dedicated VRAM before generating.
On Apple silicon, the demo verifies that every tensor is uploaded to a Metal
buffer in unified memory. Host copies of weights remain available, and the KV
cache and token sampling still use host memory. The macOS backend does not cover
GPT-OSS/MoE, training, or the API server's generation stub.

### Run SmolLM2-135M

Download the base model's `config.json`, `tokenizer.json`, and `model.safetensors`
from [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/main)
into `models/SmolLM2-135M`. Then run a greedy text completion:

```sh
./build_macos.sh
./target/release/examples/gpu_inference models/SmolLM2-135M "The capital of France is" 12
```

The final argument is the maximum number of new tokens. The demo prints the
selected Metal GPU and the prompt with its continuation.

### Run Qwen2.5-Coder-0.5B-Instruct

Put `config.json`, `tokenizer.json`, and `model.safetensors` from the
[Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/main)
in `models/Qwen2.5-Coder-0.5B-Instruct`. The Metal demo formats the single-turn
chat prompt and checks all weight and bias buffers before generating.

```sh
./build_macos.sh
./target/release/examples/gpu_inference \
  models/Qwen2.5-Coder-0.5B-Instruct \
  "Write a Python function square(n) that returns n squared. Reply with only code." 40
```

### Local web chat

Start PhysLLM Chat from the repository root. To configure API keys, copy
`.env.example` to `.env` if needed, uncomment the keys you use, and set their values.
The launcher loads `.env` and Git ignores it.

```sh
./scripts/run_chat.sh
```

Open [127.0.0.1:3780](http://127.0.0.1:3780) in your browser. The server loads
Qwen2.5-Coder-0.5B-Instruct once and streams replies from Metal. You can return
to a saved conversation and continue it, or start a new one with its own history.
Chats are saved to `.physllm/chats.json` on this Mac. The full transcript stays
on disk, while the model sees the most recent turns that fit its 2,048-token
context. To change the port, set `PHYSLLM_CHAT_PORT`. Set
`PHYSLLM_CHAT_CONTEXT=4096` before launch for more room for source files.

- **Coding.** Attach up to six UTF-8 source or log files totaling 16,000 bytes per message. Use the review, debug, or test prompts as a starting point. Code blocks in replies can be copied or downloaded. Attachments are saved with the conversation.
- **Web research.** Select **Web search**, enter up to three queries on separate lines, and send your question. PhysLLM searches in parallel, deduplicates results, and gives the model up to four excerpts. The reply displays the numbered source links. Set `BRAVE_API_KEY` before launching for general web results. Without a key, general queries use DuckDuckGo Instant Answers, which has limited coverage. Scientific queries can use the repository’s specialized providers. Only the entered search queries are sent to providers.

These controls are part of PhysLLM Chat. The GPT-OSS-120B Docker setup below
uses a separate Open WebUI instance.

### Open WebUI on macOS

With Docker Desktop running and the Qwen2 Instruct checkpoint installed from the
macOS steps above, run this from the repository root:

```bash
./scripts/run_open_webui_macos.sh
```

Open [localhost:3000](http://127.0.0.1:3000). Keep the launcher terminal open
while you chat. Press **Ctrl+C** to stop the inference process and the Open WebUI
container started by the launcher. The Docker volume
`physllm-macos-open-webui-data` keeps your Open WebUI chats.

Open WebUI runs in Docker and connects to the Rust inference process running
directly on macOS. The model uses Metal and defaults to the local
Qwen2.5-Coder-0.5B-Instruct checkpoint. Set `PHYSLLM_CHAT_MODEL` to choose another
Qwen2 Instruct checkpoint or `PHYSLLM_CHAT_CONTEXT` to change the 4,096-token
context. The local endpoint supports text chat and streaming replies.

Open WebUI binds to localhost on port 3000. Docker reaches the host inference
API at port 3782 using a bearer token stored in `.physllm/open-webui-api-key`.
If `BRAVE_API_KEY` is set in `.env` when the container is created, the launcher
configures Brave as Open WebUI's search provider.

## Quick Start (Docker — Fastest)

Serve GPT-OSS-20B in one command:

```bash
# Download model weights (~13GB)
pip install huggingface-hub
hf download openai/gpt-oss-20b --local-dir ~/models/gpt-oss-20b

# Start serving
docker run -d \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v ~/models:/models \
  -p 8000:8000 \
  --name physllm \
  rocm/vllm:latest \
  vllm serve /models/gpt-oss-20b --host 0.0.0.0

# Wait ~2 minutes for model to load, then:
curl -s -X POST http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/models/gpt-oss-20b",
    "messages": [{"role": "user", "content": "Explain quantum physics"}],
    "max_tokens": 500
  }'
```

That's it. You have a 20B parameter AI running on your GPU.

---

## Build From Source

### AMD GPU on Linux

Install AMD ROCm 10.2.0 with the HIP compiler and hipBLAS development libraries. Check your GPU and Linux distribution against the [AMD compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html). Install stable Rust, a C/C++ toolchain, pkg-config, and libclang for Rust bindings.

```bash
git clone https://github.com/manpreetsingh1368/physllm.git
cd physllm

export ROCM_PATH=/opt/rocm
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Optional. Compile for one GPU to shorten the build (gfx942 is MI300X).
# export PHYSLLM_GPU_ARCHS=gfx942

./build_amd.sh
./scripts/setup_rocm.sh
cargo run --release --locked -p llm-core --features rocm --example gpu_inference
```

The setup script checks GPU discovery, FP16 matrix multiplication, and causal grouped-query attention with KV cache updates. It uses the installed SDK without editing your Cargo configuration. For a custom SDK prefix, set `ROCM_PATH`. If the ROCm shared libraries live outside that prefix's `lib` or `lib64`, set `ROCM_LIB_DIR` and put it on `LD_LIBRARY_PATH`.

By default, the build targets `gfx90a,gfx942,gfx950,gfx1100,gfx1200,gfx1201`. Use a comma-separated `PHYSLLM_GPU_ARCHS` list to select other targets supported by your SDK. On the AMD host, `"$ROCM_PATH/bin/rocminfo"` lists the GPU target.

To run local dense inference, pass a checkpoint directory and a prompt to the same example.

```bash
cargo run --release --locked -p llm-core --features rocm --example gpu_inference -- \
  models/Qwen2.5-Coder-0.5B-Instruct "Write a Python function that adds two numbers." 24
```

### Compile and run the native Rust source with Docker

On the Linux AMD GPU server, build the image from the repository root. Docker
uses AMD's ROCm 10.2 development image and compiles the Rust chat app, inference
CLI, and HIP kernels. `gfx942` is the target for MI300X.

```bash
docker build -f Dockerfile.rocm --build-arg PHYSLLM_GPU_ARCHS=gfx942 -t physllm-rocm:local .
```

First check GPU access with the compiled CLI:

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --entrypoint /usr/local/bin/gpu_inference physllm-rocm:local
```

To run native browser chat, place a Qwen2 Instruct checkpoint in your server
model directory. For example, with the Hugging Face CLI installed:

```bash
hf download Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --local-dir "$HOME/models/Qwen2.5-Coder-0.5B-Instruct"

docker run --rm --name physllm-native-chat \
  --device=/dev/kfd --device=/dev/dri \
  -p 127.0.0.1:3781:3780 \
  -v "$HOME/models:/models:ro" -v physllm-native-chat-data:/data \
  physllm-rocm:local
```

To use Brave Search, load your configured `.env` with
`set -a; source ./.env; set +a` and add `--env BRAVE_API_KEY` before the image
name. The Docker build excludes your local credentials.

To reach native chat from your Mac, forward its server port and open [http://127.0.0.1:3781](http://127.0.0.1:3781):

```bash
ssh -N -L 127.0.0.1:3781:127.0.0.1:3781 user@rocm-host
```

This image runs the native Qwen2 chat and inference CLI. The separate
[GPT-OSS-120B deployment](#gpt-oss-120b-browser-chat-on-amd) runs through vLLM.

### Other builds

```bash
./build_macos.sh    # Metal on macOS
./build_nvidia.sh   # NVIDIA GPUs with CUDA and HIP for NVIDIA
./build_cpu.sh      # CPU-only build
```

---

## Load and Serve Models

### GPT-OSS-120B browser chat on AMD

Serve OpenAI GPT-OSS-120B from a local MXFP4 checkpoint with vLLM and connect through Open WebUI. This setup was tested on a single AMD Instinct MI300X with ROCm 10.2.0 on the host. It uses pinned Docker images and defaults to the checkpoint's 131,072-token
context. Set `PHYSLLM_MAX_MODEL_LEN` in the server's `.env` for a smaller limit.
Recreate only the model container to apply a different limit.

On the Linux ROCm server, install Docker and download the Hugging Face model files if they are missing. The root safetensors shards, index, and tokenizer are sufficient for vLLM.

```bash
hf download openai/gpt-oss-120b --local-dir "$HOME/models/gpt-oss-120b" \
  --exclude 'original/*' 'metal/*'
./scripts/serve_gpt_oss_120b.sh "$HOME/models/gpt-oss-120b"
docker logs -f physllm-gptoss120b
```

The first launch compiles GPU kernels and can take several minutes. Check readiness on the server with `curl -fsS http://127.0.0.1:3800/health`. Rerunning the script starts the existing containers with their saved configuration.

On your Mac, forward the loopback-only web UI port over SSH. Replace `user@rocm-host` with your server login.

```bash
ssh -N -L 127.0.0.1:3780:127.0.0.1:3780 user@rocm-host
```

Open [http://127.0.0.1:3780](http://127.0.0.1:3780) and select `openai/gpt-oss-120b`. The trial UI uses SSH for access and has web login disabled. Both server ports bind to loopback.

To pause the trial and free GPU memory, run
`docker stop physllm-gptoss-webui physllm-gptoss120b physllm-gptoss-docling` on
the server. The Open WebUI data volume keeps chat history between launches.

#### Brave Search credentials

For Docker, put `BRAVE_API_KEY` in a private `.env` file in the directory on the
Linux host where you run the launcher. A launcher streamed over SSH starts in
the remote user's home directory by default. The launcher uses the key to
configure Brave when creating the Open WebUI container. If Open WebUI already
has saved search settings, update the provider under **Admin Settings → Web
Search**.

#### PDF uploads and OCR

The launcher runs Docling on the host CPU. It extracts native text and code,
reads text in scanned regions, and adds generated descriptions for detected
pictures before Open WebUI indexes the document. GPT-OSS-120B receives the
extracted text. The first launch downloads the code and picture models into a named Docker volume. Upload the PDF again after enabling Docling so that Open WebUI
reprocesses it. Review OCR output before using copied code from a scan, especially
indentation and punctuation. Picture descriptions are approximate.

For scans in a specific language, install the matching [Tesseract language
packs](https://github.com/tesseract-ocr/tessdata_fast) with `osd.traineddata` in
a directory on the server. This example configures French and English:

```bash
export PHYSLLM_OCR_DATA_DIR="$HOME/tessdata"
export PHYSLLM_DOCLING_PARAMS='{"do_ocr":true,"ocr_preset":"tesseract","ocr_lang":["fra","eng"],"do_code_enrichment":true,"do_table_structure":true,"do_picture_description":true,"picture_description_area_threshold":0.005,"image_export_mode":"placeholder"}'
./scripts/serve_gpt_oss_120b.sh
```

If the containers already exist, recreate the web UI and Docling containers to
apply new environment settings. Saved Open WebUI settings take precedence over
environment defaults. In **Settings → Documents**, select Docling and use
`http://physllm-gptoss-docling:5001` if the existing web UI has a saved extraction
configuration. OCR coverage depends on installed language packs and scan quality.

#### Create a downloadable PDF in Open WebUI

Install the bundled **PDF Export** Workspace Tool from the server checkout
after Open WebUI starts:

```bash
python3 scripts/open_webui/install_pdf_export.py
```

This command uses the private loopback UI at port 3780. For an instance with
login enabled, set `OPEN_WEBUI_TOKEN` to a session or API token with permission
to create Workspace Tools before running it.

The launcher enables vLLM's OpenAI tool-call parser. If upgrading a running
container started without that flag, recreate the `physllm-gptoss120b`
container so Docker applies the new command.

The installer attaches **PDF Export** to the GPT-OSS-120B model so it is
available by default in new chats. Refresh an existing chat to reload the
model settings. Ask
“Use PDF Export to create a blank one-page PDF named blank.pdf.” The download
belongs to the signed-in user. The exporter supports blank pages and
plain text in the Windows-1252 character set and keeps spaces in code samples.
For incoming PDFs, use the Docling upload flow above.

### GPT-OSS-20B (Recommended)

20.9B parameter MoE model from OpenAI. Apache 2.0 license. Fits in 16GB VRAM.

```bash
# Download (~13GB)
hf download openai/gpt-oss-20b --local-dir ~/models/gpt-oss-20b

# Serve with Docker (ROCm)
docker run -d \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v ~/models:/models \
  -p 8000:8000 \
  --name physllm \
  rocm/vllm:latest \
  vllm serve /models/gpt-oss-20b --host 0.0.0.0

# Check server status
docker logs physllm 2>&1 | tail -5
```

### GPT-OSS-120B 

117B parameter model. Needs ~80GB VRAM. Fits on MI300X (196GB).

```bash
# Download (~80GB)
hf download openai/gpt-oss-120b --local-dir ~/models/gpt-oss-120b

# Serve
docker run -d \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  -v ~/models:/models \
  -p 8000:8000 \
  --name physllm-120b \
  rocm/vllm:latest \
  vllm serve /models/gpt-oss-120b --host 0.0.0.0
```

### Mistral 7B (For Development)

```bash
# Download (~14GB)
hf download mistralai/Mistral-7B-v0.1 \
  --include "*.safetensors" "config.json" "tokenizer.json" \
  --local-dir ~/models/mistral-7b
```

---

## Ask Questions

### curl (Direct API)

```bash
# Simple question
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/gpt-oss-20b","messages":[{"role":"user","content":"Explain black holes"}],"max_tokens":500}' | python3 -m json.tool

# Complex reasoning task
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/gpt-oss-20b","messages":[{"role":"user","content":"Derive the Schwarzschild radius from general relativity. Show all steps."}],"max_tokens":2000}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'])"

# Code generation
curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/gpt-oss-20b","messages":[{"role":"user","content":"Write a Python N-body gravitational simulation with visualization"}],"max_tokens":3000}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'])"
```

### Python Client

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="/models/gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are a physics expert."},
        {"role": "user", "content": "Explain quantum entanglement"}
    ],
    max_tokens=1000
)
print(response.choices[0].message.content)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="/models/gpt-oss-20b",
    messages=[{"role": "user", "content": "Write a poem about spacetime"}],
    max_tokens=500,
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### JavaScript / Node.js

```javascript
const response = await fetch('http://localhost:8000/v1/chat/completions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    model: '/models/gpt-oss-20b',
    messages: [{ role: 'user', content: 'Explain dark matter' }],
    max_tokens: 500
  })
});
const data = await response.json();
console.log(data.choices[0].message.content);
```

### Web Search + LLM

```bash
python3 scripts/search_and_ask.py "latest discoveries about black holes"
```

### Chat UI (Open WebUI)

```bash
docker run -d --name open-webui \
  -p 3000:8080 \
  -e OPENAI_API_BASE_URL=http://172.17.0.1:8000/v1 \
  -e OPENAI_API_KEY=not-needed \
  ghcr.io/open-webui/open-webui:main
```

Open in browser: `http://YOUR_SERVER_IP:3000`

### Remote Access from Laptop

```bash
# SSH tunnel from your laptop
ssh -L 8000:localhost:8000 root@YOUR_SERVER_IP

# Now use http://localhost:8000 on your laptop
```

---

## Project Structure

```
physllm/
├── kernels/                      # 20 HIP GPU kernels (AMD + NVIDIA)
│   ├── flash_attention_v2.hip    # Flash Attention v2
│   ├── rms_norm_gpu.hip          # RMS normalization
│   ├── rope_gpu.hip              # Rotary position embeddings
│   ├── silu.hip                  # SiLU activation + multiply
│   ├── residual_add.hip          # Residual connections
│   ├── embedding.hip             # Token embedding lookup
│   ├── lm_head.hip               # Vocabulary projection
│   ├── softmax_sample.hip        # Softmax + sampling
│   ├── kv_cache_update.hip       # KV cache management
│   ├── adam_optimizer.hip         # AdamW training optimizer
│   ├── moe_router.hip            # MoE expert routing
│   ├── moe_expert_forward.hip    # MoE expert SwiGLU
│   ├── moe_combine.hip           # MoE weighted combine
│   ├── mxfp4_dequant.hip         # MXFP4 4-bit dequantization
│   └── ...                       # + 6 more kernels
├── crates/
│   ├── rocm-backend/             # GPU acceleration layer
│   ├── llm-core/                 # LLM implementation
│   ├── trainer/                  # Training pipeline
│   ├── sim-agent/                # Physics simulations
│   ├── domain-physics/           # Physics constants
│   └── api-server/               # REST API
├── scripts/
│   ├── search_and_ask.py         # Web search + LLM
│   ├── download_model.sh         # Model downloader
│   └── compile_kernels.sh        # Manual kernel compilation
├── build_amd.sh                  # Build for AMD
├── build_nvidia.sh               # Build for NVIDIA
├── BUGS_AND_FIXES.md             # Known issues + solutions
└── README.md
```

---

## 100% GPU Inference Pipeline

```
Token Input
    ↓
[GPU] Embedding Lookup         ← embedding.hip
    ↓
╔══ Transformer Layer (×32) ═══════════════════════╗
║ [GPU] RMS Norm               ← rms_norm_gpu.hip  ║
║ [GPU] Q/K/V Projection       ← hipBLAS matmul    ║
║ [GPU] RoPE                   ← rope_gpu.hip      ║
║ [GPU] KV Cache Update        ← kv_cache_update   ║
║ [GPU] Flash Attention v2     ← flash_attn_v2     ║
║ [GPU] Output Projection      ← hipBLAS matmul    ║
║ [GPU] Residual Add           ← residual_add.hip  ║
║ [GPU] RMS Norm               ← rms_norm_gpu.hip  ║
║ [GPU] MoE Router             ← moe_router.hip    ║
║ [GPU] Expert Forward (×k)    ← moe_expert.hip    ║
║ [GPU] Expert Combine         ← moe_combine.hip   ║
║ [GPU] Residual Add           ← residual_add.hip  ║
╚═══════════════════════════════════════════════════╝
    ↓
[GPU] Final RMS Norm           ← rms_norm_gpu.hip
    ↓
[GPU] LM Head                  ← lm_head.hip
    ↓
[GPU] Softmax + Sample         ← softmax_sample.hip
    ↓
Token Output
```

---

## Model Configurations

| Config | Params | Type | Layers | Hidden | VRAM |
|--------|--------|------|--------|--------|------|
| `physllm_7b()` | 6.0B | Dense | 32 | 4096 | 12 GB |
| `physllm_13b()` | 13B | Dense | 40 | 5120 | 26 GB |
| `physllm_20b()` | 20.7B | Dense | 52 | 6144 | 41 GB |
| `gpt_oss_20b()` | 20.9B | MoE | 24 | 2880 | 14 GB |
| GPT-OSS-120B | 117B | MoE | 64 | 4096 | ~80 GB |

---

## Performance

Benchmarked on AMD Instinct MI300X (196GB VRAM):

| Metric | GPT-OSS-20B |
|--------|-------------|
| Model load time | 5 seconds |
| VRAM usage | 14.3 GB |
| Generation speed | 45.9 tok/sec |
| Max concurrent requests | 48 |
| Free VRAM for KV cache | 155 GB |
| Context length | 131,072 tokens |

---

## Troubleshooting

### Missing ROCm compiler or libraries

Set `ROCM_PATH` to the SDK prefix that contains `bin/hipcc` and `include/hip`. The build requires the development symlinks `libamdhip64.so` and `libhipblas.so`. Export the library directory in `LD_LIBRARY_PATH` if the built executable cannot find them.

### Kernel compilation fails

Set `PHYSLLM_GPU_ARCHS` to the target shown by `rocminfo` and rerun `./scripts/compile_kernels.sh`. Cargo reports the failed compiler command.

### Docker: "libcuda.so not found"
Use the ROCm Docker image:
```bash
docker pull rocm/vllm:latest
```

See [BUGS_AND_FIXES.md](BUGS_AND_FIXES.md) for the complete list of 10 known issues and their fixes.

---

## Roadmap

- [x] Custom ROCm GPU backend
- [x] 20 HIP GPU kernels
- [x] MoE architecture support
- [x] GPT-OSS-20B inference
- [x] CUDA + ROCm dual support
- [x] OpenAI-compatible API
- [x] GPT-OSS-120B support
- [x] Native Rust MoE weight loader
- [ ] INT8/INT4 quantization kernels
- [x] Multi-GPU tensor parallelism
- [ ] Continuous batching
- [ ] LoRA fine-tuning

---

## License

MIT

---

Built with Rust + HIP + ROCm on AMD Instinct MI300X.
