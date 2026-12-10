use half::f16;
use rocm_backend::{flash_attention_v2, kv_cache_update_gpu, DeviceTensor, GpuDevice};

fn tensor(values: &[f32], shape: &[usize]) -> DeviceTensor<f16> {
    let values: Vec<_> = values.iter().copied().map(f16::from_f32).collect();
    DeviceTensor::from_slice(&values, shape).unwrap()
}

fn main() -> rocm_backend::Result<()> {
    let device = GpuDevice::open_best()?;
    // The two KV heads have different values and a capacity larger than the active sequence.
    let mut keys = tensor(&[0.0; 12], &[2, 3, 2]);
    let mut values = tensor(&[100.0; 12], &[2, 3, 2]);
    let new_keys = tensor(&[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0], &[2, 2, 2]);
    let new_values = tensor(&[2.0, 4.0, 6.0, 8.0, 12.0, 14.0, 16.0, 18.0], &[2, 2, 2]);
    kv_cache_update_gpu(&device, &mut keys, &new_keys, 0, 2, 2)?;
    kv_cache_update_gpu(&device, &mut values, &new_values, 0, 2, 2)?;
    assert!(kv_cache_update_gpu(&device, &mut values, &new_values, 2, 2, 2).is_err());

    let check = |seq_q: usize, queries: &[f32], expected: &[f32]| -> rocm_backend::Result<()> {
        let q = tensor(queries, &[4, seq_q, 2]);
        let mut out = DeviceTensor::alloc(&[4, seq_q, 2])?;
        flash_attention_v2(&device, &q, &keys, &values, &mut out, 4, 2, seq_q, 2, 2)?;
        for (actual, expected) in out.copy_to_host()?.iter().zip(expected) {
            assert!(
                (actual.to_f32() - expected).abs() < 0.02,
                "attention produced {actual}, expected {expected}"
            );
        }
        Ok(())
    };
    // Prefill is causal. Zero queries assign equal weight to the visible keys.
    check(
        2,
        &[0.0; 16],
        &[
            2., 4., 4., 6., 2., 4., 4., 6., 12., 14., 14., 16., 12., 14., 14., 16.,
        ],
    )?;
    let weight = 2.0_f32.sqrt().exp();
    let mix = |base| base + 4.0 * weight / (1.0 + weight);
    check(
        1,
        &[1., 0., 1., 0., 1., 0., 1., 0.],
        &[
            mix(2.),
            mix(4.),
            mix(2.),
            mix(4.),
            mix(12.),
            mix(14.),
            mix(12.),
            mix(14.),
        ],
    )?;
    println!("HIP KV cache and causal grouped-query attention passed");
    Ok(())
}
