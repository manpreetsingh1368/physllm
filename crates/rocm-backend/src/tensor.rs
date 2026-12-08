//! DeviceTensor — typed GPU buffer with shape tracking.

use crate::{BackendError, Result};
use half::f16;
use std::marker::PhantomData;

/// Supported element types for GPU tensors.
pub trait Element: Copy + bytemuck::Pod + Send + Sync + 'static {
    fn dtype_name() -> &'static str;
    fn bytes() -> usize { std::mem::size_of::<Self>() }
}

impl Element for f16  { fn dtype_name() -> &'static str { "f16" } }
impl Element for f32  { fn dtype_name() -> &'static str { "f32" } }
impl Element for f64  { fn dtype_name() -> &'static str { "f64" } }
impl Element for u8   { fn dtype_name() -> &'static str { "u8"  } }
impl Element for i32  { fn dtype_name() -> &'static str { "i32" } }
impl Element for u32  { fn dtype_name() -> &'static str { "u32" } }

/// A tensor living on the GPU (HIP device memory).
pub struct DeviceTensor<T: Element> {
    ptr:     *mut T,
    shape:   Vec<usize>,
    strides: Vec<usize>,
    numel:   usize,
    _marker: PhantomData<T>,
    #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
    metal_weight: parking_lot::Mutex<MetalWeight>,
}

#[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
#[derive(Default)]
enum MetalWeight {
    #[default]
    Uncached,
    Uploaded(u64, metal_backend::Buffer),
    RawPointerExposed,
}

unsafe impl<T: Element> Send for DeviceTensor<T> {}
unsafe impl<T: Element> Sync for DeviceTensor<T> {}

impl<T: Element> DeviceTensor<T> {
    /// Allocate uninitialised GPU memory with the given shape.
    pub fn alloc(shape: &[usize]) -> Result<Self> {
        let numel      = shape.iter().product::<usize>();
        let byte_count = numel * T::bytes();

        if numel == 0 {
            return Ok(Self { ptr: std::ptr::null_mut(), shape: shape.to_vec(), strides: vec![], numel: 0, _marker: PhantomData,
                #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
                metal_weight: Default::default(),
            });
        }

        let ptr = Self::hip_malloc(byte_count)?;
        let strides = Self::compute_strides(shape);
        Ok(Self { ptr, shape: shape.to_vec(), strides, numel, _marker: PhantomData,
            #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
            metal_weight: Default::default(),
        })
    }

    /// Allocate and copy data from a host slice.
    pub fn from_slice(data: &[T], shape: &[usize]) -> Result<Self> {
        let mut t = Self::alloc(shape)?;
        t.copy_from_host(data)?;
        Ok(t)
    }

    /// Copy from host (CPU) memory to device.
    pub fn copy_from_host(&mut self, data: &[T]) -> Result<()> {
        assert_eq!(data.len(), self.numel, "host slice length != tensor numel");
        #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
        self.invalidate_metal_weight();
        #[cfg(feature = "rocm")]
        unsafe {
            use crate::hip_ffi::*;
            let byte_count = self.numel * T::bytes();
            let err = hipMemcpy(
                self.ptr as *mut _,
                data.as_ptr() as *const _,
                byte_count,
                hipMemcpyKind_hipMemcpyHostToDevice,
            );
            if err != 0 {
                return Err(BackendError::Hip { code: err as i32, msg: "hipMemcpy H2D".into() });
            }
        }
        #[cfg(not(feature = "rocm"))]
        if self.numel != 0 {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, self.numel) };
        }
        Ok(())
    }

    /// Copy from device to host (CPU) slice.
    pub fn copy_to_host(&self) -> Result<Vec<T>> {
        self.copy_range_to_host(0..self.numel)
    }

    /// Copy a contiguous range without transferring the rest of the tensor.
    pub fn copy_range_to_host(&self, range: std::ops::Range<usize>) -> Result<Vec<T>> {
        if range.start > range.end || range.end > self.numel {
            return Err(BackendError::ShapeMismatch("tensor read range is out of bounds".into()));
        }
        #[cfg(not(feature = "rocm"))]
        return Ok(self.host_slice()[range].to_vec());

        #[cfg(feature = "rocm")]
        {
            use crate::hip_ffi::*;
            let mut out = vec![T::zeroed(); range.len()];
            if !out.is_empty() {
                let err = unsafe {
                    hipMemcpy(
                        out.as_mut_ptr().cast(), self.ptr.add(range.start).cast(),
                        range.len() * T::bytes(), hipMemcpyKind_hipMemcpyDeviceToHost,
                    )
                };
                if err != 0 {
                    return Err(BackendError::Hip { code: err as i32, msg: "hipMemcpy D2H range".into() });
                }
            }
            Ok(out)
        }
    }

    #[cfg(not(feature = "rocm"))]
    pub(crate) fn host_slice(&self) -> &[T] {
        if self.numel == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.numel) }
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
    pub(crate) fn host_slice_mut(&mut self) -> &mut [T] {
        self.invalidate_metal_weight();
        if self.numel == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.numel) }
    }

    pub fn shape(&self)   -> &[usize] { &self.shape   }
    pub fn strides(&self) -> &[usize] { &self.strides }
    pub fn numel(&self)   -> usize    { self.numel    }
    pub fn raw_ptr(&self) -> *mut T {
        #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
        {
            *self.metal_weight.lock() = MetalWeight::RawPointerExposed;
        }
        self.ptr
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
    fn invalidate_metal_weight(&mut self) {
        let cached = self.metal_weight.get_mut();
        if matches!(cached, MetalWeight::Uploaded(..)) {
            *cached = MetalWeight::Uncached;
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
    pub(crate) fn upload_metal_weight(&mut self, backend: &metal_backend::MetalBackend)
        -> std::result::Result<(), metal_backend::MetalError>
    {
        if !matches!(self.metal_weight.get_mut(), MetalWeight::RawPointerExposed) {
            let buffer = backend.upload_weights(bytemuck::cast_slice(self.host_slice()))?;
            *self.metal_weight.get_mut() = MetalWeight::Uploaded(backend.device.registry_id(), buffer);
        }
        Ok(())
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(any(feature = "rocm", feature = "cuda"))))]
    pub(crate) fn metal_weight(&self, registry_id: u64) -> Option<metal_backend::Buffer> {
        match &*self.metal_weight.lock() {
            MetalWeight::Uploaded(device, buffer) if *device == registry_id => Some(buffer.to_owned()),
            _ => None,
        }
    }

    pub fn rows(&self)    -> usize    { if self.shape.len() >= 2 { self.shape[self.shape.len()-2] } else { 1 } }
    pub fn cols(&self)    -> usize    { *self.shape.last().unwrap_or(&0) }

    fn hip_malloc(bytes: usize) -> Result<*mut T> {
        #[cfg(feature = "rocm")]
        unsafe {
            use crate::hip_ffi::*;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let err = hipMalloc(&mut ptr, bytes);
            if err != 0 {
                return Err(BackendError::Hip { code: err as i32, msg: format!("hipMalloc({bytes} bytes)") });
            }
            return Ok(ptr as *mut T);
        }
        #[cfg(not(feature = "rocm"))]
        {
            // CPU fallback — use aligned vec
            let mut v: Vec<T> = vec![T::zeroed(); bytes / T::bytes()];
            let ptr = v.as_mut_ptr();
            std::mem::forget(v);
            Ok(ptr)
        }
    }

    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }
}

impl<T: Element> Drop for DeviceTensor<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() { return; }
        #[cfg(feature = "rocm")]
        unsafe {
            use crate::hip_ffi::*;
            hipFree(self.ptr as *mut _);
        }
        #[cfg(not(feature = "rocm"))]
        unsafe {
            // reconstruct Vec and drop it
            let _ = Vec::from_raw_parts(self.ptr, self.numel, self.numel);
        }
    }
}

// Helper: zeroed value for any Pod type
trait Zeroed: Sized { fn zeroed() -> Self; }
impl<T: bytemuck::Zeroable> Zeroed for T { fn zeroed() -> Self { unsafe { std::mem::zeroed() } } }
