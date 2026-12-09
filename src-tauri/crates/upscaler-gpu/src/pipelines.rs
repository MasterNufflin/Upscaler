//! Pre-compiled `wgpu` compute pipelines and bind group layouts for all Level 1 stages.

use crate::shaders;

pub struct ComputePipelines {
    // Shared bind group layouts
    pub layout_1in_1out: wgpu::BindGroupLayout,
    pub layout_2in_1out: wgpu::BindGroupLayout,
    pub layout_pack: wgpu::BindGroupLayout,
    pub layout_clahe_hist: wgpu::BindGroupLayout,
    pub layout_clahe_cdf: wgpu::BindGroupLayout,
    pub layout_clahe_apply: wgpu::BindGroupLayout,

    // Utility pipelines
    pub alpha_unbleed: wgpu::ComputePipeline,
    pub alpha_restore: wgpu::ComputePipeline,
    pub pack_rgba8: wgpu::ComputePipeline,

    // Stage 1: Pre-Denoise
    pub bilateral: wgpu::ComputePipeline,
    pub nlm: wgpu::ComputePipeline,

    // Stage 2: Algorithmic Upscale
    pub nearest: wgpu::ComputePipeline,
    pub bicubic: wgpu::ComputePipeline,
    pub lanczos4: wgpu::ComputePipeline,
    pub super_xbr_pass1: wgpu::ComputePipeline,
    pub super_xbr_pass2: wgpu::ComputePipeline,
    pub fsr1_easu: wgpu::ComputePipeline,

    // Stage 3: CIE LAB CLAHE
    pub clahe_hist: wgpu::ComputePipeline,
    pub clahe_cdf: wgpu::ComputePipeline,
    pub clahe_apply: wgpu::ComputePipeline,

    // Stage 4: Sharpening
    pub cas: wgpu::ComputePipeline,
    pub usm_blur_h: wgpu::ComputePipeline,
    pub usm_blur_v: wgpu::ComputePipeline,
    pub usm_combine: wgpu::ComputePipeline,
}

impl ComputePipelines {
    /// Probe whether the current `wgpu`/`naga` WGSL compiler accepts `enable f16;` on this device.
    /// Even when WGSL `f16` syntax falls back to `f32`, all intermediate GPU textures still use
    /// hardware `Rgba16Float` (FP16) storage for 2x memory bandwidth on Apple Silicon & modern GPUs.
    fn probe_wgsl_f16(device: &wgpu::Device) -> bool {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _probe = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgsl-f16-probe"),
            source: wgpu::ShaderSource::Wgsl(
                "enable f16; @compute @workgroup_size(1) fn main() { let x: f16 = f16(1.0); _ = x; }"
                    .into(),
            ),
        });
        let err = pollster::block_on(device.pop_error_scope());
        err.is_none()
    }

    pub fn new(device: &wgpu::Device, adapter_supports_f16: bool) -> Self {
        let use_f16 = adapter_supports_f16 && Self::probe_wgsl_f16(device);
        if adapter_supports_f16 && !use_f16 {
            tracing::info!(
                "Adapter supports SHADER_F16; WGSL f16 extension unavailable in naga, using f32 shader math with Rgba16Float FP16 textures"
            );
        }
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let storage_tex_out = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };

        let storage_buf = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let uniform_buf = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let layout_1in_1out = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl-1in-1out"),
            entries: &[tex_entry(0), storage_tex_out(1), uniform_buf(2)],
        });

        let layout_2in_1out = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl-2in-1out"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                storage_tex_out(2),
                uniform_buf(3),
            ],
        });

        let layout_pack = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl-pack-rgba8"),
            entries: &[tex_entry(0), storage_buf(1, false), uniform_buf(2)],
        });

        let layout_clahe_hist = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl-clahe-hist"),
            entries: &[tex_entry(0), storage_buf(1, false), uniform_buf(2)],
        });

        let layout_clahe_cdf = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl-clahe-cdf"),
            entries: &[
                storage_buf(0, true),
                storage_buf(1, false),
                uniform_buf(2),
            ],
        });

        let layout_clahe_apply =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bgl-clahe-apply"),
                entries: &[
                    tex_entry(0),
                    storage_buf(1, true),
                    storage_tex_out(2),
                    uniform_buf(3),
                ],
            });

        let build_pipeline =
            |label: &str, source: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[bgl],
                    push_constant_ranges: &[],
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

        let bilateral_src = shaders::with_fp_header(shaders::BILATERAL_WGSL, use_f16);
        let nlm_src = shaders::with_fp_header(shaders::NLM_WGSL, use_f16);
        let bicubic_src = shaders::with_fp_header(shaders::BICUBIC_WGSL, use_f16);
        let lanczos4_src = shaders::with_fp_header(shaders::LANCZOS4_WGSL, use_f16);
        let cas_src = shaders::with_fp_header(shaders::CAS_WGSL, use_f16);
        let usm_blur_src = shaders::with_fp_header(shaders::USM_BLUR_WGSL, use_f16);

        let alpha_unbleed = build_pipeline(
            "alpha-unbleed",
            shaders::ALPHA_UNBLEED_WGSL,
            "main",
            &layout_1in_1out,
        );
        let alpha_restore = build_pipeline(
            "alpha-restore",
            shaders::ALPHA_RESTORE_WGSL,
            "main",
            &layout_2in_1out,
        );
        let pack_rgba8 = build_pipeline(
            "pack-rgba8",
            shaders::PACK_RGBA8_WGSL,
            "main",
            &layout_pack,
        );

        let bilateral = build_pipeline("bilateral", &bilateral_src, "main", &layout_1in_1out);
        let nlm = build_pipeline("nlm", &nlm_src, "main", &layout_1in_1out);

        let nearest = build_pipeline("nearest", shaders::NEAREST_WGSL, "main", &layout_1in_1out);
        let bicubic = build_pipeline("bicubic", &bicubic_src, "main", &layout_1in_1out);
        let lanczos4 = build_pipeline("lanczos4", &lanczos4_src, "main", &layout_1in_1out);

        // Super-xBR has two entry points in one shader module
        let xbr_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("super-xbr"),
            source: wgpu::ShaderSource::Wgsl(shaders::SUPER_XBR_WGSL.into()),
        });
        let xbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("super-xbr"),
            bind_group_layouts: &[&layout_1in_1out],
            push_constant_ranges: &[],
        });
        let super_xbr_pass1 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("super-xbr-pass1"),
            layout: Some(&xbr_pl),
            module: &xbr_module,
            entry_point: Some("pass1"),
            compilation_options: Default::default(),
            cache: None,
        });
        let super_xbr_pass2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("super-xbr-pass2"),
            layout: Some(&xbr_pl),
            module: &xbr_module,
            entry_point: Some("pass2"),
            compilation_options: Default::default(),
            cache: None,
        });

        let fsr1_easu = build_pipeline(
            "fsr1-easu",
            shaders::FSR1_EASU_WGSL,
            "main",
            &layout_1in_1out,
        );

        let clahe_hist = build_pipeline(
            "clahe-hist",
            shaders::CLAHE_HIST_WGSL,
            "main",
            &layout_clahe_hist,
        );
        let clahe_cdf = build_pipeline(
            "clahe-cdf",
            shaders::CLAHE_CDF_WGSL,
            "main",
            &layout_clahe_cdf,
        );
        let clahe_apply = build_pipeline(
            "clahe-apply",
            shaders::CLAHE_APPLY_WGSL,
            "main",
            &layout_clahe_apply,
        );

        let cas = build_pipeline("cas", &cas_src, "main", &layout_1in_1out);

        // USM blur has blur_h and blur_v in one shader module
        let usm_blur_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("usm-blur"),
            source: wgpu::ShaderSource::Wgsl(usm_blur_src.into()),
        });
        let usm_blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("usm-blur"),
            bind_group_layouts: &[&layout_1in_1out],
            push_constant_ranges: &[],
        });
        let usm_blur_h = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("usm-blur-h"),
            layout: Some(&usm_blur_pl),
            module: &usm_blur_module,
            entry_point: Some("blur_h"),
            compilation_options: Default::default(),
            cache: None,
        });
        let usm_blur_v = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("usm-blur-v"),
            layout: Some(&usm_blur_pl),
            module: &usm_blur_module,
            entry_point: Some("blur_v"),
            compilation_options: Default::default(),
            cache: None,
        });

        let usm_combine = build_pipeline(
            "usm-combine",
            shaders::USM_COMBINE_WGSL,
            "main",
            &layout_2in_1out,
        );

        Self {
            layout_1in_1out,
            layout_2in_1out,
            layout_pack,
            layout_clahe_hist,
            layout_clahe_cdf,
            layout_clahe_apply,
            alpha_unbleed,
            alpha_restore,
            pack_rgba8,
            bilateral,
            nlm,
            nearest,
            bicubic,
            lanczos4,
            super_xbr_pass1,
            super_xbr_pass2,
            fsr1_easu,
            clahe_hist,
            clahe_cdf,
            clahe_apply,
            cas,
            usm_blur_h,
            usm_blur_v,
            usm_combine,
        }
    }
}
