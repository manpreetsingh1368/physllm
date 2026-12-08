use anyhow::{bail, ensure, Context};
use llm_core::{local_model::LocalCheckpoint, ModelConfig};
use rocm_backend::GpuDevice;
use std::{sync::Arc, time::Instant};

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => show_devices(),
        [directory, prompt] => return complete(directory, prompt, 24),
        [directory, prompt, count] => {
            return complete(
                directory,
                prompt,
                count.parse().context("invalid max new tokens")?,
            );
        }
        _ => bail!("usage: gpu_inference [MODEL_DIR PROMPT [MAX_NEW_TOKENS]]"),
    }
    Ok(())
}

fn show_devices() {
    println!("\n╔══════════════════════════════════════════════════════════╗");
    println!("║          PhysLLM — GPU Inference Demo                    ║");
    println!("╚══════════════════════════════════════════════════════════╝\n");

    let dev = Arc::new(GpuDevice::open_best().expect("GPU init"));
    if dev.props.vram_total_mb > 0 {
        println!(
            "GPU: {} ({} GB VRAM)\n",
            dev.props.name,
            dev.props.vram_total_mb / 1024
        );
    } else {
        println!(
            "Device: {} ({})\n",
            dev.props.name,
            if dev.is_metal() { "Metal" } else { "CPU" }
        );
    }

    // Show available configs
    let cfg_7b = ModelConfig::physllm_7b();
    let cfg_20b = ModelConfig::physllm_20b();

    println!("Available model configs:");
    println!(
        "  PhysLLM 7B:    {} layers, {}D hidden, {} heads, ~6B params",
        cfg_7b.num_layers, cfg_7b.hidden_dim, cfg_7b.num_heads
    );
    println!(
        "  PhysLLM 20B:   {} layers, {}D hidden, {} heads, ~20B params",
        cfg_20b.num_layers, cfg_20b.hidden_dim, cfg_20b.num_heads
    );
    if dev.is_metal() {
        println!("\nMetal is available for dense models. Run the hardware smoke test with:");
        println!("  cargo test -p llm-core --features metal --test metal_inference -- --ignored --nocapture");
    } else {
        let cfg_oss = ModelConfig::gpt_oss_20b();
        println!(
            "  GPT-OSS 20B:   {} layers, {}D hidden, {} experts, MoE",
            cfg_oss.num_layers, cfg_oss.hidden_dim, cfg_oss.num_experts
        );
    }
}

fn complete(model_dir: &str, prompt: &str, max_new_tokens: usize) -> anyhow::Result<()> {
    let checkpoint = LocalCheckpoint::open(model_dir)?;
    ensure!(!prompt.trim().is_empty(), "prompt must contain text");
    ensure!(max_new_tokens > 0, "max new tokens must be positive");
    let tokens = checkpoint.encode_chat([("user", prompt)])?;
    ensure!(!tokens.is_empty(), "prompt must contain at least one token");
    let context = tokens
        .len()
        .checked_add(max_new_tokens)
        .context("prompt and completion length overflow")?
        - 1;

    let setup = Instant::now();
    let mut engine = checkpoint.load(context)?;
    eprintln!(
        "Model loaded and prepared in {:.2}s",
        setup.elapsed().as_secs_f32()
    );
    let started = Instant::now();
    let output = engine.generate(&tokens, max_new_tokens, 0.0, checkpoint.eos())?;
    let completion = checkpoint.decode(&output)?;
    if checkpoint.is_qwen() {
        println!("{completion}");
    } else {
        println!("{prompt}{completion}");
    }
    eprintln!(
        "Generated {} tokens in {:.2}s including prefill",
        output.len(),
        started.elapsed().as_secs_f32()
    );
    Ok(())
}
