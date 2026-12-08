#![cfg(target_os = "macos")]

use metal::{foreign_types::ForeignType, *};
pub use metal::{Buffer, ComputePipelineState, Device, Library, MTLStorageMode};
use objc::{msg_send, sel, sel_impl};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum MetalError {
    #[error("No Metal device available")]
    NoDevice,
    #[error("Failed to compile Metal Shading Language source: {0}")]
    CompileError(String),
    #[error("Function '{0}' not found in Metal library")]
    FunctionNotFound(String),
    #[error("Failed to create compute pipeline state: {0}")]
    PipelineCreationError(String),
    #[error("Buffer allocation failed")]
    BufferAllocationFailed,
    #[error("Metal command buffer ended with status {0:?}")]
    CommandFailed(MTLCommandBufferStatus),
}

#[derive(Debug)]
pub struct MetalBackend {
    pub device: Device,
    pub command_queue: CommandQueue,
    pub is_unified: bool,
}

impl MetalBackend {
    pub fn new() -> Result<Self, MetalError> {
        let device = Self::devices()
            .into_iter()
            .next()
            .ok_or(MetalError::NoDevice)?;
        Ok(Self::with_device(device))
    }

    pub fn devices() -> Vec<Device> {
        let mut devices = Device::all();
        devices.sort_by_key(|device| device.is_low_power());
        devices
    }

    pub fn with_device(device: Device) -> Self {
        let command_queue = device.new_command_queue();
        let is_unified = device.has_unified_memory();

        log::info!("Initialized Metal Device: {}", device.name());
        log::info!("Unified Memory Architecture: {}", is_unified);

        Self {
            device,
            command_queue,
            is_unified,
        }
    }

    pub fn alloc_buffer<T>(&self, count: usize) -> Result<Buffer, MetalError> {
        let size = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(MetalError::BufferAllocationFailed)? as u64;
        self.allocate(size, MTLResourceOptions::StorageModeShared)
    }

    #[allow(unexpected_cfgs)] // objc 0.2 checks its legacy cargo-clippy feature inside msg_send.
    fn allocate(&self, size: u64, options: MTLResourceOptions) -> Result<Buffer, MetalError> {
        if size > self.device.max_buffer_length() {
            return Err(MetalError::BufferAllocationFailed);
        }

        // Metal may return nil if the allocation cannot be satisfied.
        let raw: *mut MTLBuffer =
            unsafe { msg_send![&*self.device, newBufferWithLength: size.max(1) options: options] };
        if raw.is_null() {
            return Err(MetalError::BufferAllocationFailed);
        }
        Ok(unsafe { Buffer::from_ptr(raw) })
    }

    pub fn alloc_buffer_with_data<T>(&self, data: &[T]) -> Result<Buffer, MetalError> {
        let buffer = self.alloc_buffer::<T>(data.len())?;
        // Newly allocated shared storage is CPU-accessible before dispatch.
        if std::mem::size_of_val(data) != 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.contents().cast(), data.len())
            };
        }
        Ok(buffer)
    }

    pub fn upload_weights(&self, data: &[u8]) -> Result<Buffer, MetalError> {
        if self.is_unified || data.is_empty() {
            return self.alloc_buffer_with_data(data);
        }

        // Round the blit size up to four bytes for discrete GPUs.
        let size = data.len().next_multiple_of(4);
        let shared = self.alloc_buffer::<u8>(size)?;
        unsafe {
            let pointer = shared.contents().cast::<u8>();
            std::ptr::copy_nonoverlapping(data.as_ptr(), pointer, data.len());
            std::ptr::write_bytes(pointer.add(data.len()), 0, size - data.len());
        }
        let private = self.allocate(size as u64, MTLResourceOptions::StorageModePrivate)?;
        objc::rc::autoreleasepool(|| {
            let command = self.command_queue.new_command_buffer();
            let blit = command.new_blit_command_encoder();
            blit.copy_from_buffer(&shared, 0, &private, 0, size as u64);
            blit.end_encoding();
            Self::complete(command)
        })?;
        Ok(private)
    }

    fn complete(command: &CommandBufferRef) -> Result<(), MetalError> {
        command.commit();
        command.wait_until_completed();
        match command.status() {
            MTLCommandBufferStatus::Completed => Ok(()),
            status => Err(MetalError::CommandFailed(status)),
        }
    }

    pub fn compile_pipeline(
        &self,
        msl_source: &str,
        kernel_name: &str,
    ) -> Result<ComputePipelineState, MetalError> {
        let library = self.compile_library(msl_source)?;
        self.pipeline(&library, kernel_name)
    }

    pub fn compile_library(&self, msl_source: &str) -> Result<Library, MetalError> {
        self.device
            .new_library_with_source(msl_source, &CompileOptions::new())
            .map_err(MetalError::CompileError)
    }

    pub fn pipeline(
        &self,
        library: &Library,
        kernel_name: &str,
    ) -> Result<ComputePipelineState, MetalError> {
        let function = library
            .get_function(kernel_name, None)
            .map_err(|_| MetalError::FunctionNotFound(kernel_name.to_string()))?;

        self.device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalError::PipelineCreationError(e.to_string()))
    }

    pub fn dispatch_1d(
        &self,
        pipeline: &ComputePipelineState,
        buffers: &[&Buffer],
        total_threads: usize,
    ) -> Result<(), MetalError> {
        if total_threads == 0 {
            return Ok(());
        }
        self.dispatch_1d_batch(pipeline, [(buffers, total_threads)])
    }

    pub fn dispatch_1d_batch<'a>(
        &self,
        pipeline: &ComputePipelineState,
        commands: impl IntoIterator<Item = (&'a [&'a Buffer], usize)>,
    ) -> Result<(), MetalError> {
        self.dispatch_1d_batch_with_group_size(
            pipeline,
            commands,
            pipeline.thread_execution_width(),
        )
    }

    pub fn dispatch_1d_batch_with_group_size<'a>(
        &self,
        pipeline: &ComputePipelineState,
        commands: impl IntoIterator<Item = (&'a [&'a Buffer], usize)>,
        group_size: u64,
    ) -> Result<(), MetalError> {
        objc::rc::autoreleasepool(|| {
            let command_buffer = self.command_queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            for (buffers, threads) in commands {
                if threads == 0 {
                    continue;
                }
                for (idx, buffer) in buffers.iter().enumerate() {
                    encoder.set_buffer(idx as u64, Some(*buffer), 0);
                }
                encoder.dispatch_threads(
                    MTLSize::new(threads as u64, 1, 1),
                    MTLSize::new(group_size.min(threads as u64), 1, 1),
                );
            }
            encoder.end_encoding();
            Self::complete(command_buffer)
        })
    }
}

pub const PHYSICS_KERNELS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    c[id] = a[id] + b[id];
}

kernel void rms_norm(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    uint row_idx = id * dim;
    float sum_sq = 0.0f;
    for (uint i = 0; i < dim; i++) {
        float val = input[row_idx + i];
        sum_sq += val * val;
    }
    float rms = rsqrt(sum_sq / float(dim) + eps);
    for (uint i = 0; i < dim; i++) {
        output[row_idx + i] = input[row_idx + i] * rms * weight[i];
    }
}

kernel void silu_activation(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float x = input[id];
    output[id] = x / (1.0f + exp(-x));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_init() {
        if let Ok(backend) = MetalBackend::new() {
            assert!(!backend.device.name().is_empty());
        }
    }
}
