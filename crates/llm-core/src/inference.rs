//! Dense transformer inference using the selected GPU backend.
use crate::{config::ModelConfig, model::{ModelWeights, LayerWeights}, Result, LlmError};
use rocm_backend::{
    GpuDevice, DeviceTensor,
    matmul_f16, matmul_f16_batch, rms_norm_gpu, rope_gpu, silu_multiply_gpu,
    residual_add_gpu, flash_attention_v2, kv_cache_update_gpu,
    embedding_gpu, lm_head_gpu, softmax_sample_gpu,
};
use half::f16;
use std::sync::Arc;

/// KV cache for a single transformer layer (stored on GPU).
pub struct LayerKVCache {
    pub k: DeviceTensor<f16>,   // [num_kv_heads, max_seq_len, head_dim]
    pub v: DeviceTensor<f16>,   // [num_kv_heads, max_seq_len, head_dim]
    pub current_len: usize,
}

/// Dense transformer inference with HIP or Metal acceleration.
pub struct InferenceEngine {
    pub device: Arc<GpuDevice>,
    pub config: ModelConfig,
    pub weights: ModelWeights,
    pub kv_caches: Vec<LayerKVCache>,
    initial_metal_weight_storage: Option<rocm_backend::device::MetalWeightStorage>,
}

impl InferenceEngine {
    /// Create a new inference engine with pre-allocated KV caches on GPU.
    pub fn new(
        device: Arc<GpuDevice>,
        config: ModelConfig,
        mut weights: ModelWeights,
    ) -> Result<Self> {
        let max_seq = config.max_seq_len;
        let num_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;

        let kv_caches = (0..config.num_layers)
            .map(|_| {
                Ok(LayerKVCache {
                    k: DeviceTensor::alloc(&[num_kv_heads, max_seq, head_dim])
                        .map_err(|e| LlmError::Backend(e))?,
                    v: DeviceTensor::alloc(&[num_kv_heads, max_seq, head_dim])
                        .map_err(|e| LlmError::Backend(e))?,
                    current_len: 0,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let initial_metal_weight_storage = if device.is_metal() {
            let mut resident_weights = vec![
                &mut weights.embed_tokens, &mut weights.final_norm, &mut weights.lm_head,
            ];
            for layer in &mut weights.layers {
                resident_weights.extend([
                    &mut layer.wq, &mut layer.wk, &mut layer.wv, &mut layer.wo,
                    &mut layer.attn_norm, &mut layer.w_gate, &mut layer.w_up,
                    &mut layer.w_down, &mut layer.ffn_norm,
                ]);
                if let Some(bias) = &mut layer.attention_bias {
                    resident_weights.extend([&mut bias.query, &mut bias.key, &mut bias.value]);
                }
            }
            device.prepare_inference_weights(&mut resident_weights)?
        } else {
            None
        };

        Ok(Self { device, config, weights, kv_caches, initial_metal_weight_storage })
    }

    /// Storage modes of the model weights at engine initialization.
    pub fn initial_metal_weight_storage(&self) -> Option<rocm_backend::device::MetalWeightStorage> {
        self.initial_metal_weight_storage
    }

    fn forward_tokens(&mut self, tokens: &[u32]) -> Result<DeviceTensor<f16>> {
        let cfg = &self.config;
        let rows = tokens.len();
        let hd = cfg.hidden_dim;
        let mut hidden = if self.device.is_metal() || self.device.is_rocm() {
            let position = self.kv_caches.first().map_or(0, |cache| cache.current_len);
            if position + rows > cfg.max_seq_len {
                return Err(LlmError::ContextOverflow { tokens: position + rows, max: cfg.max_seq_len });
            }
            let token_ids = tokens.iter().map(|&token| {
                if token as usize >= cfg.vocab_size {
                    return Err(LlmError::Load(format!("token {token} is outside the vocabulary")));
                }
                i32::try_from(token)
                    .map_err(|_| LlmError::Load("token ID exceeds the GPU embedding index range".into()))
            }).collect::<Result<Vec<_>>>()?;
            let ids = DeviceTensor::from_slice(&token_ids, &[rows])?;
            let mut embedding = DeviceTensor::alloc(&[rows, hd])?;
            embedding_gpu(&self.device, &self.weights.embed_tokens, &ids, &mut embedding, hd)?;
            embedding
        } else {
            let start = tokens[0] as usize * hd;
            let embedding = self.weights.embed_tokens.copy_range_to_host(start..start + hd)?;
            DeviceTensor::from_slice(&embedding, &[1, hd])?
        };

        for layer_idx in 0..cfg.num_layers {
            hidden = self.forward_layer_gpu(hidden, layer_idx)?;
        }
        Ok(hidden)
    }

    fn advance_metal_cache(&mut self, rows: usize) {
        for cache in &mut self.kv_caches {
            cache.current_len += rows;
        }
    }

    /// Generate the next token from a single input token.
    pub fn generate_token(&mut self, token: u32, temperature: f32) -> Result<u32> {
        let hidden = self.forward_tokens(&[token])?;
        let cfg = &self.config;
        let hd = cfg.hidden_dim;

        // ── 3. Final RMS norm (GPU) ──────────────────────────────────────────
        let mut normed = DeviceTensor::alloc(&[1, hd])
            .map_err(|e| LlmError::Backend(e))?;
        rms_norm_gpu(
            &self.device, &hidden, &self.weights.final_norm,
            &mut normed, cfg.rms_norm_eps,
        ).map_err(|e| LlmError::Backend(e))?;

        // ── 4. LM head → logits (GPU) ───────────────────────────────────────
        let mut logits = DeviceTensor::<f32>::alloc(&[cfg.vocab_size])
            .map_err(|e| LlmError::Backend(e))?;
        lm_head_gpu(
            &self.device, &normed, &self.weights.lm_head,
            &mut logits, hd, cfg.vocab_size,
        ).map_err(|e| LlmError::Backend(e))?;

        if self.device.is_metal() {
            let logits = logits.copy_to_host()?;
            if logits.iter().any(|value| !value.is_finite()) {
                return Err(LlmError::Load("Metal inference produced non-finite logits".into()));
            }
            let token = sample_token_cpu(&logits, temperature);
            self.advance_metal_cache(1);
            return Ok(token);
        }

        // ── 5. Softmax + sample (GPU) ────────────────────────────────────────
        let mut token_out = DeviceTensor::<i32>::alloc(&[1])
            .map_err(|e| LlmError::Backend(e))?;
        let seed: u64 = rand::random();
        softmax_sample_gpu(
            &self.device, &mut logits, &mut token_out,
            cfg.vocab_size, temperature, seed,
        ).map_err(|e| LlmError::Backend(e))?;

        let token_host = token_out.copy_to_host()
            .map_err(|e| LlmError::Backend(e))?;
        Ok(token_host[0] as u32)
    }

    /// Forward pass through a single transformer layer.
    fn forward_layer_gpu(
        &mut self,
        hidden: DeviceTensor<f16>,
        layer_idx: usize,
    ) -> Result<DeviceTensor<f16>> {
        let cfg = self.config.clone();
        let rows = hidden.rows();
        let hd = cfg.hidden_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_dim;
        let layer = &self.weights.layers[layer_idx];

        // ── Attention sub-layer ──────────────────────────────────────────────

        // 1. RMS Norm (GPU)
        let mut normed = DeviceTensor::alloc(&[rows, hd])
            .map_err(|e| LlmError::Backend(e))?;
        rms_norm_gpu(
            &self.device, &hidden, &layer.attn_norm,
            &mut normed, cfg.rms_norm_eps,
        ).map_err(|e| LlmError::Backend(e))?;

        // 2. Q/K/V projections (GPU matmul)
        let mut q = DeviceTensor::alloc(&[rows, cfg.num_heads * cfg.head_dim])
            .map_err(|e| LlmError::Backend(e))?;
        let mut k = DeviceTensor::alloc(&[rows, kv_dim])
            .map_err(|e| LlmError::Backend(e))?;
        let mut v = DeviceTensor::alloc(&[rows, kv_dim])
            .map_err(|e| LlmError::Backend(e))?;

        matmul_f16_batch(&self.device, &normed, &mut [
            (&layer.wq, layer.attention_bias.as_ref().map(|bias| &bias.query), &mut q),
            (&layer.wk, layer.attention_bias.as_ref().map(|bias| &bias.key), &mut k),
            (&layer.wv, layer.attention_bias.as_ref().map(|bias| &bias.value), &mut v),
        ])?;

        // The attention and cache kernels use head-major Q/K/V.
        if rows > 1 {
            q = transpose_attention_axes(&q, rows, cfg.num_heads, cfg.head_dim)?;
            k = transpose_attention_axes(&k, rows, cfg.num_kv_heads, cfg.head_dim)?;
            v = transpose_attention_axes(&v, rows, cfg.num_kv_heads, cfg.head_dim)?;
        }

        // 3. RoPE (GPU)
        let pos = self.kv_caches[layer_idx].current_len;
        rope_gpu(
            &self.device, &mut q,
            cfg.num_heads, rows, cfg.head_dim, pos, cfg.rope_theta,
        ).map_err(|e| LlmError::Backend(e))?;
        rope_gpu(
            &self.device, &mut k,
            cfg.num_kv_heads, rows, cfg.head_dim, pos, cfg.rope_theta,
        ).map_err(|e| LlmError::Backend(e))?;

        // 4. Update KV cache (GPU)
        kv_cache_update_gpu(
            &self.device, &mut self.kv_caches[layer_idx].k,
            &k, pos, cfg.num_kv_heads, cfg.head_dim,
        ).map_err(|e| LlmError::Backend(e))?;
        kv_cache_update_gpu(
            &self.device, &mut self.kv_caches[layer_idx].v,
            &v, pos, cfg.num_kv_heads, cfg.head_dim,
        ).map_err(|e| LlmError::Backend(e))?;
        let total_seq = pos + rows;
        if !self.device.is_metal() {
            self.kv_caches[layer_idx].current_len = total_seq;
        }

        // 5. Grouped-query attention (GPU)
        let mut attn_out = DeviceTensor::alloc(&[rows, cfg.num_heads * cfg.head_dim])
            .map_err(|e| LlmError::Backend(e))?;
        flash_attention_v2(
            &self.device,
            &q, &self.kv_caches[layer_idx].k, &self.kv_caches[layer_idx].v,
            &mut attn_out,
            cfg.num_heads, cfg.num_kv_heads,
            rows, total_seq, cfg.head_dim,
        ).map_err(|e| LlmError::Backend(e))?;

        if rows > 1 {
            attn_out = transpose_attention_axes(&attn_out, cfg.num_heads, rows, cfg.head_dim)?;
        }
        // 6. Output projection.
        let mut o = DeviceTensor::alloc(&[rows, hd])
            .map_err(|e| LlmError::Backend(e))?;
        matmul_f16(&self.device, &attn_out, &layer.wo, &mut o)
            .map_err(|e| LlmError::Backend(e))?;

        // 7. Residual add (GPU) — hidden = hidden + o
        let mut residual1 = hidden;
        residual_add_gpu(&self.device, &mut residual1, &o)
            .map_err(|e| LlmError::Backend(e))?;

        // ── MLP sub-layer ────────────────────────────────────────────────────

        // 8. RMS Norm (GPU)
        let mut normed2 = DeviceTensor::alloc(&[rows, hd])
            .map_err(|e| LlmError::Backend(e))?;
        rms_norm_gpu(
            &self.device, &residual1, &layer.ffn_norm,
            &mut normed2, cfg.rms_norm_eps,
        ).map_err(|e| LlmError::Backend(e))?;

        // 9. Gate and Up projections (GPU matmul)
        let mut gate_out = DeviceTensor::alloc(&[rows, inter])
            .map_err(|e| LlmError::Backend(e))?;
        let mut up_out = DeviceTensor::alloc(&[rows, inter])
            .map_err(|e| LlmError::Backend(e))?;
        matmul_f16_batch(&self.device, &normed2, &mut [
            (&layer.w_gate, None, &mut gate_out),
            (&layer.w_up, None, &mut up_out),
        ])?;

        // 10. SiLU(gate) * up (GPU, fused!)
        let mut mlp_inter = DeviceTensor::alloc(&[rows, inter])
            .map_err(|e| LlmError::Backend(e))?;
        silu_multiply_gpu(&self.device, &gate_out, &up_out, &mut mlp_inter)
            .map_err(|e| LlmError::Backend(e))?;

        // 11. Down projection (GPU matmul)
        let mut mlp_out = DeviceTensor::alloc(&[rows, hd])
            .map_err(|e| LlmError::Backend(e))?;
        matmul_f16(&self.device, &mlp_inter, &layer.w_down, &mut mlp_out)
            .map_err(|e| LlmError::Backend(e))?;

        // 12. Residual add (GPU) — output = residual1 + mlp_out
        residual_add_gpu(&self.device, &mut residual1, &mlp_out)
            .map_err(|e| LlmError::Backend(e))?;

        Ok(residual1)
    }

    /// Reset all KV caches (call between conversations).
    pub fn reset_cache(&mut self) {
        for cache in &mut self.kv_caches {
            cache.current_len = 0;
        }
    }

    /// Generate multiple tokens.
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        eos_token: u32,
    ) -> Result<Vec<u32>> {
        self.generate_with(prompt_tokens, max_new_tokens, temperature, eos_token, |_| {})
    }

    /// Observe the accumulated token IDs as generation progresses.
    pub fn generate_with(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        eos_token: u32,
        mut on_tokens: impl FnMut(&[u32]),
    ) -> Result<Vec<u32>> {
        self.reset_cache();

        let mut output_tokens = Vec::with_capacity(max_new_tokens);

        if max_new_tokens == 0 {
            return Ok(output_tokens);
        }

        let mut next = if let Some((&last, prefix)) = prompt_tokens.split_last() {
            if self.device.is_metal() {
                for tokens in prefix.chunks(32) {
                    self.forward_tokens(tokens)?;
                    self.advance_metal_cache(tokens.len());
                }
            } else if self.device.is_rocm() {
                for tokens in prefix.chunks(32) {
                    self.forward_tokens(tokens)?;
                }
            } else {
                for &token in prefix {
                    self.generate_token(token, 0.0)?;
                }
            }
            self.generate_token(last, temperature)?
        } else {
            self.generate_token(self.config.bos_token_id, temperature)?
        };

        for i in 0..max_new_tokens {
            if next == eos_token {
                break;
            }
            output_tokens.push(next);
            on_tokens(&output_tokens);
            if i + 1 < max_new_tokens {
                next = self.generate_token(next, temperature)?;
            }
        }

        Ok(output_tokens)
    }
}

fn transpose_attention_axes(
    tensor: &DeviceTensor<f16>, outer: usize, inner: usize, width: usize,
) -> Result<DeviceTensor<f16>> {
    let input = tensor.copy_to_host()?;
    let mut output = vec![f16::ZERO; input.len()];
    for i in 0..outer {
        for j in 0..inner {
            let source = (i * inner + j) * width;
            let destination = (j * outer + i) * width;
            output[destination..destination + width].copy_from_slice(&input[source..source + width]);
        }
    }
    Ok(DeviceTensor::from_slice(&output, &[inner, outer * width])?)
}

/// Transpose a weight matrix: [out_dim, in_dim] → [in_dim, out_dim]
/// Required because PyTorch/safetensors stores as [out, in] but matmul needs [in, out].
pub fn transpose_weight(weight: &[f16], rows: usize, cols: usize) -> Vec<f16> {
    let mut transposed = vec![f16::ZERO; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            transposed[c * rows + r] = weight[r * cols + c];
        }
    }
    transposed
}

/// Convert BF16 raw bytes to F16 values.
pub fn bf16_to_f16_vec(bf16_data: &[u8]) -> Vec<f16> {
    bf16_data.chunks_exact(2)
        .map(|bytes| half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
        .map(f16::from_f32)
        .collect()
}

/// CPU-based token sampling (fallback when GPU sampling kernel isn't available).
pub fn sample_token_cpu(logits: &[f32], temperature: f32) -> u32 {
    if temperature == 0.0 {
        // Greedy
        return logits.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
    }

    // Temperature scaling + softmax
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let scaled: Vec<f32> = logits.iter()
        .map(|&x| ((x - max_logit) / temperature).exp())
        .collect();
    let sum: f32 = scaled.iter().sum();

    // Sample from distribution
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen::<f32>() * sum;
    let mut cumsum = 0.0;
    for (idx, &p) in scaled.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return idx as u32;
        }
    }
    (logits.len() - 1) as u32
}
