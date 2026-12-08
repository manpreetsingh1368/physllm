#![cfg(all(target_os = "macos", feature = "metal"))]

use half::f16;
use llm_core::{model::ModelWeights, InferenceEngine, ModelConfig};
use rocm_backend::{DeviceTensor, GpuDevice};
use std::sync::Arc;

#[test]
#[ignore = "requires access to a macOS Metal device"]
fn dense_generation_on_metal() {
    let device = Arc::new(GpuDevice::open_best().expect("open preferred Metal device"));
    assert!(device.is_metal());
    eprintln!("Testing dense inference on {}", device.props.name);

    let mut config = ModelConfig::physllm_7b();
    config.vocab_size = 3;
    config.hidden_dim = 4;
    config.intermediate_dim = 8;
    config.num_layers = 1;
    config.num_heads = 2;
    config.num_kv_heads = 1;
    config.head_dim = 2;
    config.max_seq_len = 3;

    let mut weights = ModelWeights::random_init(&config, &device).unwrap();
    let tensor = |values: &[f32], shape: &[usize]| {
        let values: Vec<_> = values.iter().copied().map(f16::from_f32).collect();
        DeviceTensor::from_slice(&values, shape).unwrap()
    };
    let zeros = |shape: &[usize]| DeviceTensor::alloc(shape).unwrap();
    weights.embed_tokens = tensor(&[0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0.], &[3, 4]);
    weights.final_norm = tensor(&[1.; 4], &[4]);
    weights.lm_head = tensor(&[0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0.], &[3, 4]);

    let layer = &mut weights.layers[0];
    layer.attn_norm = tensor(&[1.; 4], &[4]);
    layer.wq = zeros(&[4, 4]);
    layer.wk = zeros(&[4, 2]);
    layer.wv = tensor(&[0., 0., 1., 0., 0., 0., 0., 0.], &[4, 2]);
    layer.wo = tensor(
        &[
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 2., 0., 0., 0., 0., 0.,
        ],
        &[4, 4],
    );
    layer.w_down = zeros(&[8, 4]);

    let mut engine = InferenceEngine::new(device, config, weights).unwrap();
    let storage = engine.initial_metal_weight_storage().unwrap();
    assert_eq!(storage.tensors, 12);
    assert_eq!(storage.uploaded_tensors, storage.tensors);
    if !storage.unified_memory {
        assert_eq!(storage.private_tensors, storage.tensors);
        assert!(storage.private_bytes > 0);
    }

    // The first token projects to token 2 through the second query head.
    assert_eq!(engine.generate_token(0, 0.).unwrap(), 2);
    // The second token still attends to the first entry in the cache.
    assert_eq!(engine.generate_token(1, 0.).unwrap(), 2);
    let sequential = engine.generate_token(1, 0.).unwrap();
    assert!(engine.generate_token(1, 0.).is_err());
    assert_eq!(
        engine.generate(&[0, 1, 1], 1, 0., u32::MAX).unwrap(),
        [sequential]
    );
    engine.reset_cache();
    assert_eq!(engine.generate_token(1, 0.).unwrap(), 1);
    assert_eq!(engine.generate(&[0, 1], 1, 0., u32::MAX).unwrap(), [2]);
    // Updating a weight after upload must invalidate its Metal buffer.
    engine
        .weights
        .lm_head
        .copy_from_host(&[
            f16::ONE,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
            f16::ZERO,
        ])
        .unwrap();
    engine.reset_cache();
    assert_eq!(engine.generate_token(1, 0.).unwrap(), 0);
}

#[test]
#[ignore = "requires access to a macOS Metal device"]
fn qkv_projection_applies_bias_for_single_and_batched_tokens() {
    let device = GpuDevice::open_best().unwrap();
    assert!(device.is_metal());
    let matrix =
        DeviceTensor::from_slice(&[f16::ONE, f16::ZERO, f16::ZERO, f16::ONE], &[2, 2]).unwrap();
    let bias = DeviceTensor::from_slice(&[f16::from_f32(2.0), f16::from_f32(-1.0)], &[2]).unwrap();
    for rows in [1, 2] {
        let input = DeviceTensor::from_slice(&vec![f16::ONE; rows * 2], &[rows, 2]).unwrap();
        let mut output = DeviceTensor::alloc(&[rows, 2]).unwrap();
        rocm_backend::matmul_f16_batch(&device, &input, &mut [(&matrix, Some(&bias), &mut output)])
            .unwrap();
        assert_eq!(
            output.copy_to_host().unwrap(),
            [f16::from_f32(3.0), f16::ZERO].repeat(rows)
        );
    }
}
