use crate::ops::F16Projection;
use crate::{device::MetalWeightStorage, tensor::Element, BackendError, DeviceTensor, Result};
use bytemuck::cast_slice;
use half::f16;
use metal_backend::{
    Buffer, ComputePipelineState, Device, MTLStorageMode, MetalBackend, MetalError,
};

#[derive(Debug)]
pub(crate) struct MetalKernels {
    backend: MetalBackend,
    matmul: ComputePipelineState,
    matvec: ComputePipelineState,
    normalize: ComputePipelineState,
    rotate: ComputePipelineState,
    attention: ComputePipelineState,
    swiglu: ComputePipelineState,
    residual: ComputePipelineState,
    project_logits: ComputePipelineState,
    embedding: ComputePipelineState,
}

impl MetalKernels {
    pub(crate) fn new(device: Device) -> Result<Self> {
        let backend = MetalBackend::with_device(device);
        let library = backend
            .compile_library(include_str!("metal_kernels.metal"))
            .map_err(metal_error)?;
        Ok(Self {
            matmul: backend.pipeline(&library, "matmul").map_err(metal_error)?,
            matvec: backend
                .pipeline(&library, "matvec_tiled")
                .map_err(metal_error)?,
            normalize: backend
                .pipeline(&library, "normalize")
                .map_err(metal_error)?,
            rotate: backend.pipeline(&library, "rotate").map_err(metal_error)?,
            attention: backend
                .pipeline(&library, "attention")
                .map_err(metal_error)?,
            swiglu: backend.pipeline(&library, "swiglu").map_err(metal_error)?,
            residual: backend
                .pipeline(&library, "residual")
                .map_err(metal_error)?,
            project_logits: backend
                .pipeline(&library, "project_logits")
                .map_err(metal_error)?,
            embedding: backend
                .pipeline(&library, "lookup_embedding")
                .map_err(metal_error)?,
            backend,
        })
    }

    pub(crate) fn keep_weights(
        &self,
        weights: &mut [&mut DeviceTensor<f16>],
    ) -> Result<MetalWeightStorage> {
        let mut storage = MetalWeightStorage {
            tensors: weights.len(),
            unified_memory: self.backend.is_unified,
            ..Default::default()
        };
        let bytes: usize = weights
            .iter()
            .map(|weight| weight.numel() * size_of::<f16>())
            .sum();
        if bytes as u64 <= self.backend.device.recommended_max_working_set_size() / 2 {
            for weight in weights.iter_mut() {
                match weight.upload_metal_weight(&self.backend) {
                    Ok(()) => {}
                    Err(MetalError::BufferAllocationFailed) => break,
                    Err(error) => return Err(metal_error(error)),
                }
            }
        }

        let registry_id = self.backend.device.registry_id();
        for weight in weights.iter() {
            if let Some(buffer) = weight.metal_weight(registry_id) {
                storage.uploaded_tensors += 1;
                if buffer.storage_mode() == MTLStorageMode::Private {
                    storage.private_tensors += 1;
                    storage.private_bytes += buffer.length();
                }
            }
        }
        Ok(storage)
    }

    pub(crate) fn embedding(
        &self,
        table: &DeviceTensor<f16>,
        ids: &DeviceTensor<i32>,
        output: &mut DeviceTensor<f16>,
        width: usize,
    ) -> Result<()> {
        require(
            width > 0
                && table.shape().len() == 2
                && table.cols() == width
                && output.numel() == ids.numel() * width,
            "Metal embedding shape",
        )?;
        require(
            ids.host_slice()
                .iter()
                .all(|&id| id >= 0 && (id as usize) < table.rows()),
            "Metal embedding token ID",
        )?;

        let Some(buffer) = table.metal_weight(self.backend.device.registry_id()) else {
            // Avoid staging the entire table just to read a few rows.
            for (row, &id) in output
                .host_slice_mut()
                .chunks_exact_mut(width)
                .zip(ids.host_slice())
            {
                let start = id as usize * width;
                row.copy_from_slice(&table.host_slice()[start..start + width]);
            }
            return Ok(());
        };
        let threads = output.numel();
        self.run(
            &self.embedding,
            &[
                Input::Resident(buffer),
                Input::Bytes(bytes(ids)),
                Input::Bytes(cast_slice(&[width as u32])),
            ],
            output.host_slice_mut(),
            threads,
        )
    }

    fn weight<'a>(&self, tensor: &'a DeviceTensor<f16>) -> Input<'a> {
        match tensor.metal_weight(self.backend.device.registry_id()) {
            Some(buffer) => Input::Resident(buffer),
            None => Input::Bytes(bytes(tensor)),
        }
    }

    fn run<T: Element>(
        &self,
        pipeline: &ComputePipelineState,
        inputs: &[Input<'_>],
        output: &mut [T],
        threads: usize,
    ) -> Result<()> {
        self.run_grouped(
            pipeline,
            inputs,
            output,
            threads,
            pipeline.thread_execution_width(),
        )
    }

    fn run_grouped<T: Element>(
        &self,
        pipeline: &ComputePipelineState,
        inputs: &[Input<'_>],
        output: &mut [T],
        threads: usize,
        group_size: u64,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }
        require(
            threads <= u32::MAX as usize && output.len() <= u32::MAX as usize,
            "Metal grid size",
        )?;
        let mut buffers = inputs
            .iter()
            .map(|input| self.input_buffer(input))
            .collect::<Result<Vec<_>>>()?;
        let result = self
            .backend
            .alloc_buffer::<T>(output.len())
            .map_err(metal_error)?;
        buffers.push(result);
        let bindings: Vec<_> = buffers.iter().collect();
        self.backend
            .dispatch_1d_batch_with_group_size(
                pipeline,
                [(bindings.as_slice(), threads)],
                group_size,
            )
            .map_err(metal_error)?;
        read_output(buffers.last().unwrap(), output);
        Ok(())
    }

    fn input_buffer(&self, input: &Input<'_>) -> Result<Buffer> {
        match input {
            Input::Bytes(data) => self
                .backend
                .alloc_buffer_with_data(data)
                .map_err(metal_error),
            Input::Resident(buffer) => Ok(buffer.to_owned()),
        }
    }

    pub(crate) fn matmul(
        &self,
        a: &DeviceTensor<f16>,
        b: &DeviceTensor<f16>,
        out: &mut DeviceTensor<f16>,
    ) -> Result<()> {
        self.matmul_batch(a, &mut [(b, None, out)])
    }

    pub(crate) fn matmul_batch(
        &self,
        input: &DeviceTensor<f16>,
        projections: &mut [F16Projection<'_>],
    ) -> Result<()> {
        let activation = self
            .backend
            .alloc_buffer_with_data(bytes(input))
            .map_err(metal_error)?;
        let mut buffers = Vec::with_capacity(projections.len());
        for (weight, bias, output) in projections.iter() {
            let (k, n) = (weight.rows(), weight.cols());
            require(
                k != 0
                    && weight.numel() == k * n
                    && input.numel() % k == 0
                    && output.numel() == input.numel() / k * n
                    && output.numel() <= u32::MAX as usize,
                "Metal matmul",
            )?;
            let bias_buffer = if let Some(bias) = bias {
                require(bias.shape() == [n], "Metal projection bias")?;
                Some(self.input_buffer(&self.weight(bias))?)
            } else {
                None
            };
            let weight = self.input_buffer(&self.weight(weight))?;
            let dims = self
                .backend
                .alloc_buffer_with_data(&[
                    k as u32,
                    n as u32,
                    u32::from(bias_buffer.is_some()),
                    (input.numel() / k) as u32,
                ])
                .map_err(metal_error)?;
            let output = self
                .backend
                .alloc_buffer::<f16>(output.numel())
                .map_err(metal_error)?;
            buffers.push((weight, dims, output, bias_buffer));
        }

        let bindings: Vec<_> = buffers
            .iter()
            .map(|(weight, dims, output, bias)| {
                [
                    &activation,
                    weight,
                    dims,
                    output,
                    bias.as_ref().unwrap_or(&activation),
                ]
            })
            .collect();
        let single_row = projections
            .iter()
            .all(|(weight, _, _)| input.numel() == weight.rows());
        let pipeline = if single_row {
            &self.matvec
        } else {
            &self.matmul
        };
        let commands = bindings
            .iter()
            .zip(projections.iter())
            .map(|(buffers, (weight, _, _))| {
                let columns = weight.cols();
                let groups = if single_row {
                    columns.div_ceil(32)
                } else {
                    let rows = input.numel() / weight.rows();
                    if columns == 0 {
                        0
                    } else {
                        rows.div_ceil(16) * columns.div_ceil(16)
                    }
                };
                (buffers.as_slice(), groups * 256)
            });
        self.backend
            .dispatch_1d_batch_with_group_size(pipeline, commands, 256)
            .map_err(metal_error)?;
        for ((_, _, buffer, _), (_, _, output)) in buffers.iter().zip(projections) {
            read_output(buffer, output.host_slice_mut());
        }
        Ok(())
    }

    pub(crate) fn normalize(
        &self,
        x: &DeviceTensor<f16>,
        weight: &DeviceTensor<f16>,
        out: &mut DeviceTensor<f16>,
        eps: f32,
    ) -> Result<()> {
        let width = weight.numel();
        require(
            width != 0 && x.cols() == width && x.numel() == out.numel(),
            "Metal RMS norm",
        )?;
        let dims = [width as u32];
        self.run(
            &self.normalize,
            &[
                Input::Bytes(bytes(x)),
                self.weight(weight),
                Input::Bytes(cast_slice(&dims)),
                Input::Bytes(cast_slice(&[eps])),
            ],
            out.host_slice_mut(),
            x.numel() / width,
        )
    }

    pub(crate) fn rotate(
        &self,
        x: &mut DeviceTensor<f16>,
        heads: usize,
        seq_len: usize,
        width: usize,
        offset: usize,
        theta: f32,
    ) -> Result<()> {
        require(
            width > 0 && width % 2 == 0 && seq_len > 0 && x.numel() == heads * seq_len * width,
            "Metal RoPE",
        )?;
        let dims = [width as u32, seq_len as u32, offset as u32];
        let mut result = vec![f16::ZERO; x.numel()];
        self.run(
            &self.rotate,
            &[
                Input::Bytes(bytes(x)),
                Input::Bytes(cast_slice(&dims)),
                Input::Bytes(cast_slice(&[theta])),
            ],
            &mut result,
            x.numel() / 2,
        )?;
        x.copy_from_host(&result)
    }

    pub(crate) fn attention(
        &self,
        q: &DeviceTensor<f16>,
        k: &DeviceTensor<f16>,
        v: &DeviceTensor<f16>,
        out: &mut DeviceTensor<f16>,
        heads: usize,
        kv_heads: usize,
        query_len: usize,
        key_len: usize,
        width: usize,
    ) -> Result<()> {
        let stride = k.rows();
        require(
            kv_heads > 0
                && heads % kv_heads == 0
                && width > 0
                && query_len > 0
                && query_len <= key_len
                && key_len <= stride
                && k.shape() == [kv_heads, stride, width]
                && v.shape() == k.shape()
                && q.numel() == heads * query_len * width
                && out.numel() == q.numel(),
            "Metal grouped-query attention",
        )?;
        let pack = |cache: &DeviceTensor<f16>| -> Vec<f16> {
            cache
                .host_slice()
                .chunks_exact(stride * width)
                .flat_map(|head| head[..key_len * width].iter().copied())
                .collect()
        };
        let keys = pack(k);
        let values = pack(v);
        let dims = [
            width as u32,
            query_len as u32,
            key_len as u32,
            key_len as u32,
            (heads / kv_heads) as u32,
        ];
        self.run(
            &self.attention,
            &[
                Input::Bytes(bytes(q)),
                Input::Bytes(cast_slice(&keys)),
                Input::Bytes(cast_slice(&values)),
                Input::Bytes(cast_slice(&dims)),
            ],
            out.host_slice_mut(),
            q.numel(),
        )
    }

    pub(crate) fn swiglu(
        &self,
        gate: &DeviceTensor<f16>,
        up: &DeviceTensor<f16>,
        out: &mut DeviceTensor<f16>,
    ) -> Result<()> {
        require(
            gate.numel() == up.numel() && up.numel() == out.numel(),
            "Metal SwiGLU",
        )?;
        self.run(
            &self.swiglu,
            &[Input::Bytes(bytes(gate)), Input::Bytes(bytes(up))],
            out.host_slice_mut(),
            gate.numel(),
        )
    }

    pub(crate) fn residual(&self, x: &mut DeviceTensor<f16>, y: &DeviceTensor<f16>) -> Result<()> {
        require(x.numel() == y.numel(), "Metal residual addition")?;
        let mut result = vec![f16::ZERO; x.numel()];
        self.run(
            &self.residual,
            &[Input::Bytes(bytes(x)), Input::Bytes(bytes(y))],
            &mut result,
            x.numel(),
        )?;
        x.copy_from_host(&result)
    }

    pub(crate) fn project_logits(
        &self,
        hidden: &DeviceTensor<f16>,
        weight: &DeviceTensor<f16>,
        out: &mut DeviceTensor<f32>,
        width: usize,
        vocab: usize,
    ) -> Result<()> {
        require(
            hidden.numel() == width && weight.shape() == [vocab, width] && out.numel() == vocab,
            "Metal LM head",
        )?;
        self.run_grouped(
            &self.project_logits,
            &[
                Input::Bytes(bytes(hidden)),
                self.weight(weight),
                Input::Bytes(cast_slice(&[width as u32, vocab as u32])),
            ],
            out.host_slice_mut(),
            vocab.div_ceil(8) * 256,
            256,
        )
    }
}

fn read_output<T: Element>(buffer: &Buffer, output: &mut [T]) {
    if !output.is_empty() {
        // Dispatch has completed, and the shared buffer holds output.len() POD values.
        unsafe {
            std::ptr::copy_nonoverlapping(
                buffer.contents().cast::<T>(),
                output.as_mut_ptr(),
                output.len(),
            );
        }
    }
}

enum Input<'a> {
    Bytes(&'a [u8]),
    Resident(Buffer),
}

pub(crate) fn update_cache(
    cache: &mut DeviceTensor<f16>,
    next: &DeviceTensor<f16>,
    pos: usize,
    heads: usize,
    width: usize,
) -> Result<()> {
    let stride = cache.rows();
    let row_width = heads * width;
    require(
        row_width > 0 && next.numel() % row_width == 0,
        "Metal KV update shape",
    )?;
    let rows = next.numel() / row_width;
    require(
        cache.shape() == [heads, stride, width] && pos <= stride && rows <= stride - pos,
        "Metal KV cache update",
    )?;
    let storage = cache.host_slice_mut();
    let head_values = rows * width;
    for head in 0..heads {
        let offset = (head * stride + pos) * width;
        storage[offset..offset + head_values]
            .copy_from_slice(&next.host_slice()[head * head_values..(head + 1) * head_values]);
    }
    Ok(())
}

fn bytes<T: Element>(tensor: &DeviceTensor<T>) -> &[u8] {
    cast_slice(tensor.host_slice())
}

fn require(condition: bool, op: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(BackendError::ShapeMismatch(op.into()))
    }
}

fn metal_error(error: MetalError) -> BackendError {
    BackendError::KernelLaunch(error.to_string())
}
