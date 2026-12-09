//! `wgpu` compute context, adapter selection (Metal / DX12 / Vulkan), FP16 detection,
//! and GPU texture/buffer helpers.

use serde::{Deserialize, Serialize};
use upscaler_core::{Result, UpscalerError};
use wgpu::util::DeviceExt;

/// Information about the active GPU compute adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub supports_f16: bool,
}

/// Manages the `wgpu` Device, Queue, adapter metadata, and resource creation.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: GpuAdapterInfo,
    pub max_texture_dim: u32,
}

impl GpuContext {
    /// Initialize a headless `wgpu` compute context.
    /// Prefers primary native backends (Metal on macOS, DX12/Vulkan on Windows/Linux)
    /// and enables `SHADER_F16` whenever supported by the hardware.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let primary = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let adapter = match primary
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => {
                let fallback = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::all(),
                    ..Default::default()
                });
                fallback
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                    })
                    .await
                    .ok_or_else(|| {
                        UpscalerError::Gpu("No compatible wgpu compute adapter found".into())
                    })?
            }
        };

        let raw_info = adapter.get_info();
        let supports_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);

        let mut required_features = wgpu::Features::empty();
        if supports_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }

        // Request adapter limits (clamped sensibly) so 8K/12K textures & buffers succeed.
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default();
        limits.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d;
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_compute_workgroup_storage_size =
            adapter_limits.max_compute_workgroup_storage_size;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("upscaler-gpu-device"),
                    required_features,
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| UpscalerError::Gpu(format!("Failed to request wgpu device: {e}")))?;

        let backend_str = match raw_info.backend {
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => "DX12",
            wgpu::Backend::Gl => "OpenGL",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Empty => "Empty",
        }
        .to_string();

        let adapter_info = GpuAdapterInfo {
            name: raw_info.name,
            backend: backend_str,
            supports_f16,
        };

        tracing::info!(
            adapter = %adapter_info.name,
            backend = %adapter_info.backend,
            f16 = adapter_info.supports_f16,
            max_tex = adapter_limits.max_texture_dimension_2d,
            "Initialized wgpu compute context"
        );

        Ok(Self {
            device,
            queue,
            adapter_info,
            max_texture_dim: adapter_limits.max_texture_dimension_2d,
        })
    }

    pub fn validate_dimensions(&self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(UpscalerError::InvalidConfig(
                "Image dimensions must be non-zero".into(),
            ));
        }
        if width > self.max_texture_dim || height > self.max_texture_dim {
            return Err(UpscalerError::Gpu(format!(
                "Image dimensions {width}x{height} exceed GPU max texture dimension {}",
                self.max_texture_dim
            )));
        }
        Ok(())
    }

    /// Upload tightly-packed RGBA8 pixel data to a GPU `Rgba8Unorm` texture.
    pub fn upload_rgba8(&self, width: u32, height: u32, data: &[u8]) -> Result<GpuTexture> {
        self.validate_dimensions(width, height)?;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("src-rgba8"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(GpuTexture {
            _texture: texture,
            view,
            width,
            height,
        })
    }

    /// Create an intermediate FP16 (`Rgba16Float`) storage+sampled texture.
    pub fn create_f16_texture(&self, width: u32, height: u32, label: &str) -> Result<GpuTexture> {
        self.validate_dimensions(width, height)?;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(GpuTexture {
            _texture: texture,
            view,
            width,
            height,
        })
    }

    pub fn create_uniform_buffer<T: bytemuck::Pod>(&self, data: &T, label: &str) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    pub fn create_zeroed_storage_buffer(&self, byte_size: u64, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_size.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn create_readback_buffer(&self, byte_size: u64, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Synchronously read back bytes from a staging `MAP_READ` buffer after submission.
    pub fn read_buffer_sync(&self, buffer: &wgpu::Buffer, expected_len: usize) -> Result<Vec<u8>> {
        let slice = buffer.slice(0..expected_len as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| UpscalerError::Gpu(format!("GPU readback channel error: {e}")))?
            .map_err(|e| UpscalerError::Gpu(format!("GPU buffer map failed: {e}")))?;

        let mapped = slice.get_mapped_range();
        let out = mapped.to_vec();
        drop(mapped);
        buffer.unmap();
        Ok(out)
    }
}

/// Owned 2D GPU texture with cached default view and dimensions.
pub struct GpuTexture {
    _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

#[inline]
pub fn div_ceil(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}
