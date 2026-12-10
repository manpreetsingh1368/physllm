//! Load and prompt a local Hugging Face checkpoint through the Metal engine.
use crate::{loader::load_weights, InferenceEngine, ModelConfig};
use anyhow::{anyhow, bail, ensure, Context};
use rocm_backend::GpuDevice;
use serde::Deserialize;
use std::{fs::File, path::Path, sync::Arc};
use tokenizers::Tokenizer;

pub struct LocalCheckpoint {
    directory: String,
    source: HuggingFaceConfig,
    tokenizer: Tokenizer,
    qwen: bool,
}

#[derive(Deserialize)]
struct HuggingFaceConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    #[serde(default)]
    rope_interleaved: bool,
    tie_word_embeddings: bool,
    bos_token_id: u32,
    eos_token_id: u32,
}

impl LocalCheckpoint {
    pub fn open(model_dir: &str) -> anyhow::Result<Self> {
        let directory = Path::new(model_dir);
        let source: HuggingFaceConfig =
            serde_json::from_reader(File::open(directory.join("config.json"))?)?;
        let qwen = match source.model_type.as_str() {
            "llama" => false,
            "qwen2" => true,
            other => bail!("unsupported checkpoint architecture: {other}"),
        };
        ensure!(
            source.num_attention_heads > 0
                && source.num_key_value_heads > 0
                && source.hidden_size % source.num_attention_heads == 0
                && source.num_attention_heads % source.num_key_value_heads == 0,
            "invalid attention dimensions"
        );
        ensure!(
            directory.join("model.safetensors").is_file(),
            "model.safetensors is missing"
        );
        let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|error| anyhow!(error.to_string()))?;

        Ok(Self {
            directory: model_dir.into(),
            source,
            tokenizer,
            qwen,
        })
    }

    pub fn is_qwen(&self) -> bool {
        self.qwen
    }
    pub fn context_limit(&self) -> usize {
        self.source.max_position_embeddings
    }
    pub fn eos(&self) -> u32 {
        self.source.eos_token_id
    }

    pub fn encode_chat<'a>(
        &self,
        messages: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> anyhow::Result<Vec<u32>> {
        let mut input = String::new();
        if self.qwen {
            input.push_str("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n");
        }
        for (role, text) in messages {
            if self.qwen {
                input.push_str("<|im_start|>");
                input.push_str(role);
                input.push('\n');
                input.push_str(text);
                input.push_str("<|im_end|>\n");
            } else {
                input.push_str(text);
            }
        }
        if self.qwen {
            input.push_str("<|im_start|>assistant\n");
        }
        let encoding = self
            .tokenizer
            .encode(input.as_str(), !self.qwen)
            .map_err(|error| anyhow!(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, tokens: &[u32]) -> anyhow::Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|error| anyhow!(error.to_string()))
    }

    pub fn load(&self, context: usize) -> anyhow::Result<InferenceEngine> {
        ensure!(
            context > 0 && context <= self.context_limit(),
            "requested context exceeds the model limit"
        );
        let source = &self.source;
        let qwen = self.qwen;
        let device = Arc::new(GpuDevice::open_best()?);
        ensure!(
            device.is_metal() || device.is_rocm(),
            "no supported GPU available; build with ./build_macos.sh or ./build_amd.sh"
        );
        let backend = if device.is_metal() { "Metal" } else { "ROCm" };
        eprintln!("Device: {} ({backend})", device.props.name);
        let config = ModelConfig {
            vocab_size: source.vocab_size,
            domain_vocab_offset: source.vocab_size,
            domain_vocab_size: 0,
            hidden_dim: source.hidden_size,
            intermediate_dim: source.intermediate_size,
            num_layers: source.num_hidden_layers,
            num_heads: source.num_attention_heads,
            num_kv_heads: source.num_key_value_heads,
            qkv_bias: qwen,
            head_dim: source.hidden_size / source.num_attention_heads,
            max_seq_len: context,
            rms_norm_eps: source.rms_norm_eps,
            rope_theta: source.rope_theta,
            rope_interleaved: source.rope_interleaved,
            tie_word_embeddings: source.tie_word_embeddings,
            bos_token_id: source.bos_token_id,
            eos_token_id: source.eos_token_id,
            ..ModelConfig::physllm_7b()
        };

        let weights = load_weights(&config, &self.directory, &device)?;
        let engine = InferenceEngine::new(device, config, weights)?;
        if !engine.device.is_metal() {
            return Ok(engine);
        }
        let storage = engine
            .initial_metal_weight_storage()
            .context("Metal weight upload unavailable")?;
        if storage.unified_memory {
            ensure!(
                storage.uploaded_tensors == storage.tensors,
                "uploaded only {}/{} weight tensors to Metal shared memory",
                storage.uploaded_tensors,
                storage.tensors
            );
            eprintln!(
                "Metal shared memory: {}/{} weight tensors",
                storage.uploaded_tensors, storage.tensors
            );
        } else {
            ensure!(
                storage.private_tensors == storage.tensors,
                "uploaded only {}/{} weight tensors to dedicated VRAM",
                storage.private_tensors,
                storage.tensors
            );
            eprintln!(
                "Metal VRAM: {}/{} weight tensors, {:.1} MiB in private buffers",
                storage.private_tensors,
                storage.tensors,
                storage.private_bytes as f64 / 1_048_576.0
            );
        }

        Ok(engine)
    }
}
