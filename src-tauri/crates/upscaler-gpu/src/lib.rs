//! Level 1 algorithmic GPU upscaling & image processing engine (`wgpu`).
//!
//! Executes the full 4-stage real-time mathematical GPU pipeline on Metal (macOS),
//! DX12/Vulkan (Windows/Linux), preferring `SHADER_F16` when supported with clean `f32` fallback:
//! 1. Pre-Denoise (source resolution): Bilateral Filter, GPU Patch-based Fast Non-Local Means
//! 2. Algorithmic Upscale: Nearest, Bicubic (Mitchell-Netravali / Catmull-Rom), Lanczos4 +
//!    anti-ringing, Iterative Lanczos (<= 1.45x steps + light Bilateral), Super-xBR, AMD FSR 1.0 (EASU)
//! 3. Micro-Contrast (target resolution): CIE LAB CLAHE (strictly on L* channel)
//! 4. Sharpening (target resolution): AMD CAS, Unsharp Mask (amount / radius / threshold)

mod context;
mod pipelines;
mod shaders;
mod uniform;

pub use context::GpuAdapterInfo;

use context::{div_ceil, GpuContext, GpuTexture};
use parking_lot::Mutex;
use pipelines::ComputePipelines;
use uniform::{
    BilateralUniform, CasUniform, ClaheUniform, DimUniform, Fsr1Uniform, NlmUniform, PackUniform,
    ResampleUniform, SuperXbrUniform, UsmUniform,
};
use upscaler_core::{
    ClaheConfig, DenoiseMode, ImageFrame, MathAlgorithm, MathConfig, PipelineConfig,
    PostProcessEngine, PreDenoiseConfig, PreDenoiseEngine, ProgressCallback, Result, SharpenConfig,
    SharpenMode, UpscaleEngine,
};

/// Alpha edge-color dilation iterations (6 passes reach beyond Lanczos4 radius=4 & NLM patch radius=2).
const ALPHA_UNBLEED_PASSES: usize = 6;

/// Real-time Level 1 algorithmic GPU compute engine powered by `wgpu`.
pub struct GpuMathEngine {
    ctx: GpuContext,
    pipes: ComputePipelines,
    /// Serializes GPU command submission & readback to keep peak unified-memory usage predictable.
    exec_lock: Mutex<()>,
}

impl GpuMathEngine {
    /// Initialize the `wgpu` compute device, detect `SHADER_F16` support, and compile all WGSL shaders.
    pub fn new() -> Result<Self> {
        let ctx = GpuContext::new()?;
        let pipes = ComputePipelines::new(&ctx.device, ctx.adapter_info.supports_f16);
        Ok(Self {
            ctx,
            pipes,
            exec_lock: Mutex::new(()),
        })
    }

    /// Return metadata about the active GPU adapter (`name`, `backend`, `supports_f16`).
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.ctx.adapter_info
    }

    /// Alias-free GPU Lanczos4 downscaler/resampler used by Level 2 AI engines for supersampling
    /// 4x model outputs down to 2x, 3x, or arbitrary `target_w x target_h`.
    pub fn downscale_lanczos4(
        &self,
        frame: &ImageFrame,
        target_w: u32,
        target_h: u32,
    ) -> Result<ImageFrame> {
        self.ctx.validate_dimensions(target_w, target_h)?;
        if frame.width == target_w && frame.height == target_h {
            return Ok(frame.clone());
        }

        let _guard = self.exec_lock.lock();
        let src_tex = self.ctx.upload_rgba8(frame.width, frame.height, &frame.data)?;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("downscale-lanczos4"),
            });

        let mut cur = if frame.has_alpha {
            self.encode_alpha_unbleed(&mut encoder, &src_tex)?
        } else {
            src_tex
        };

        cur = self.encode_lanczos4(&mut encoder, &cur, target_w, target_h, true)?;
        let out_bytes = self.finish_and_readback(encoder, &cur, !frame.has_alpha)?;
        Self::wrap_output_frame(frame, target_w, target_h, out_bytes)
    }

    // -------------------------------------------------------------------------
    // Internal GPU pass encoders (all append into a single CommandEncoder)
    // -------------------------------------------------------------------------

    fn dispatch_1in_1out<U: bytemuck::Pod>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        src: &GpuTexture,
        dst: &GpuTexture,
        uniform_data: &U,
        wg_size: u32,
        label: &str,
    ) {
        let ubuf = self.ctx.create_uniform_buffer(uniform_data, label);
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.pipes.layout_1in_1out,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dst.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(div_ceil(dst.width, wg_size), div_ceil(dst.height, wg_size), 1);
    }

    /// Dilate opaque/semi-transparent RGB colors into fully transparent (`a == 0`) regions
    /// and then restore the untouched original alpha channel so filters never create black halos.
    fn encode_alpha_unbleed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        orig: &GpuTexture,
    ) -> Result<GpuTexture> {
        let dims = DimUniform {
            src_width: orig.width,
            src_height: orig.height,
            dst_width: orig.width,
            dst_height: orig.height,
        };

        let mut ping = self
            .ctx
            .create_f16_texture(orig.width, orig.height, "alpha-unbleed-a")?;
        let mut pong = self
            .ctx
            .create_f16_texture(orig.width, orig.height, "alpha-unbleed-b")?;

        // First dilation step reads from original upload texture
        self.dispatch_1in_1out(
            encoder,
            &self.pipes.alpha_unbleed,
            orig,
            &ping,
            &dims,
            16,
            "alpha-unbleed-0",
        );

        for i in 1..ALPHA_UNBLEED_PASSES {
            self.dispatch_1in_1out(
                encoder,
                &self.pipes.alpha_unbleed,
                &ping,
                &pong,
                &dims,
                16,
                if i % 2 == 1 {
                    "alpha-unbleed-odd"
                } else {
                    "alpha-unbleed-even"
                },
            );
            std::mem::swap(&mut ping, &mut pong);
        }

        // Recombine dilated RGB with original alpha channel
        let restored = self
            .ctx
            .create_f16_texture(orig.width, orig.height, "alpha-restored")?;
        let ubuf = self.ctx.create_uniform_buffer(&dims, "alpha-restore-u");
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("alpha-restore-bg"),
            layout: &self.pipes.layout_2in_1out,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ping.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&orig.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&restored.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("alpha-restore"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.alpha_restore);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(div_ceil(orig.width, 16), div_ceil(orig.height, 16), 1);
        }

        Ok(restored)
    }

    fn encode_bilateral(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        spatial_sigma: f32,
        range_sigma: f32,
        strength: f32,
    ) -> Result<GpuTexture> {
        let strength = strength.clamp(0.0, 1.0);
        let sigma_s = (spatial_sigma.max(0.5)) * (0.65 + 0.7 * strength);
        let sigma_r = (range_sigma.max(0.01)) * (0.5 + 1.0 * strength);
        let radius = (sigma_s * 2.0).ceil().clamp(1.0, 6.0) as i32;

        let dst = self
            .ctx
            .create_f16_texture(src.width, src.height, "bilateral-out")?;
        let u = BilateralUniform {
            width: src.width,
            height: src.height,
            radius,
            preserve_alpha: 1,
            spatial_sigma: sigma_s,
            range_sigma: sigma_r,
            strength,
            _pad: 0.0,
        };
        self.dispatch_1in_1out(encoder, &self.pipes.bilateral, src, &dst, &u, 16, "bilateral");
        Ok(dst)
    }

    fn encode_nlm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        range_sigma: f32,
        strength: f32,
    ) -> Result<GpuTexture> {
        let strength = strength.clamp(0.0, 1.0);
        let h_param = (range_sigma.max(0.015)) * (0.45 + 1.15 * strength);

        let dst = self
            .ctx
            .create_f16_texture(src.width, src.height, "nlm-out")?;
        let u = NlmUniform {
            width: src.width,
            height: src.height,
            preserve_alpha: 1,
            _pad0: 0,
            h_param,
            strength,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        // NLM uses 8x8 workgroup with shared 28x28 tile memory
        self.dispatch_1in_1out(encoder, &self.pipes.nlm, src, &dst, &u, 8, "nlm");
        Ok(dst)
    }

    fn encode_pre_denoise(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: GpuTexture,
        config: &PreDenoiseConfig,
    ) -> Result<GpuTexture> {
        if config.mode == DenoiseMode::Off || config.strength <= 0.001 {
            return Ok(src);
        }
        match config.mode {
            DenoiseMode::Off => Ok(src),
            DenoiseMode::Bilateral => self.encode_bilateral(
                encoder,
                &src,
                config.spatial_sigma,
                config.range_sigma,
                config.strength,
            ),
            DenoiseMode::NonLocalMeans => {
                self.encode_nlm(encoder, &src, config.range_sigma, config.strength)
            }
        }
    }

    fn encode_nearest(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<GpuTexture> {
        let dst = self.ctx.create_f16_texture(dst_w, dst_h, "nearest-out")?;
        let u = DimUniform {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: dst_h,
        };
        self.dispatch_1in_1out(encoder, &self.pipes.nearest, src, &dst, &u, 16, "nearest");
        Ok(dst)
    }

    fn encode_bicubic(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        dst_w: u32,
        dst_h: u32,
        anti_ringing: bool,
    ) -> Result<GpuTexture> {
        // Mitchell-Netravali (B=1/3, C=1/3) when anti_ringing=false (smooth/portrait),
        // Catmull-Rom (B=0, C=0.5) when anti_ringing=true (crisp with local clamp).
        let (b, c) = if anti_ringing {
            (0.0, 0.5)
        } else {
            (1.0 / 3.0, 1.0 / 3.0)
        };
        let ar = u32::from(anti_ringing);

        let mid = self
            .ctx
            .create_f16_texture(dst_w, src.height, "bicubic-h")?;
        let uh = ResampleUniform {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: src.height,
            axis: 0,
            anti_ringing: ar,
            param0: b,
            param1: c,
        };
        self.dispatch_1in_1out(encoder, &self.pipes.bicubic, src, &mid, &uh, 16, "bicubic-h");

        let dst = self.ctx.create_f16_texture(dst_w, dst_h, "bicubic-v")?;
        let uv = ResampleUniform {
            src_width: dst_w,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: dst_h,
            axis: 1,
            anti_ringing: ar,
            param0: b,
            param1: c,
        };
        self.dispatch_1in_1out(encoder, &self.pipes.bicubic, &mid, &dst, &uv, 16, "bicubic-v");
        Ok(dst)
    }

    fn encode_lanczos4(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        dst_w: u32,
        dst_h: u32,
        anti_ringing: bool,
    ) -> Result<GpuTexture> {
        let ar = u32::from(anti_ringing);

        let mid = self
            .ctx
            .create_f16_texture(dst_w, src.height, "lanczos4-h")?;
        let uh = ResampleUniform {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: src.height,
            axis: 0,
            anti_ringing: ar,
            param0: 0.0,
            param1: 0.0,
        };
        self.dispatch_1in_1out(
            encoder,
            &self.pipes.lanczos4,
            src,
            &mid,
            &uh,
            16,
            "lanczos4-h",
        );

        let dst = self.ctx.create_f16_texture(dst_w, dst_h, "lanczos4-v")?;
        let uv = ResampleUniform {
            src_width: dst_w,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: dst_h,
            axis: 1,
            anti_ringing: ar,
            param0: 0.0,
            param1: 0.0,
        };
        self.dispatch_1in_1out(
            encoder,
            &self.pipes.lanczos4,
            &mid,
            &dst,
            &uv,
            16,
            "lanczos4-v",
        );
        Ok(dst)
    }

    /// Iterative Lanczos: cascade of <= 1.45x steps with light intermediate Bilateral smoothing.
    fn encode_iterative_lanczos(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut cur: GpuTexture,
        dst_w: u32,
        dst_h: u32,
        anti_ringing: bool,
    ) -> Result<GpuTexture> {
        const MAX_STEP: f32 = 1.45;

        // If purely downscaling (or equal), single alias-free Lanczos4 pass suffices.
        if cur.width >= dst_w && cur.height >= dst_h {
            return self.encode_lanczos4(encoder, &cur, dst_w, dst_h, anti_ringing);
        }

        let mut steps = 0usize;
        while (cur.width < dst_w || cur.height < dst_h) && steps < 16 {
            steps += 1;
            let next_w = if cur.width < dst_w {
                let ratio = dst_w as f32 / cur.width as f32;
                if ratio <= MAX_STEP {
                    dst_w
                } else {
                    ((cur.width as f32 * MAX_STEP).round() as u32)
                        .max(cur.width + 1)
                        .min(dst_w)
                }
            } else {
                dst_w
            };
            let next_h = if cur.height < dst_h {
                let ratio = dst_h as f32 / cur.height as f32;
                if ratio <= MAX_STEP {
                    dst_h
                } else {
                    ((cur.height as f32 * MAX_STEP).round() as u32)
                        .max(cur.height + 1)
                        .min(dst_h)
                }
            } else {
                dst_h
            };

            cur = self.encode_lanczos4(encoder, &cur, next_w, next_h, anti_ringing)?;

            // Light intermediate edge-preserving Bilateral smoothing between cascade steps
            if cur.width < dst_w || cur.height < dst_h {
                cur = self.encode_bilateral(encoder, &cur, 1.0, 0.08, 0.25)?;
            }
        }

        if cur.width != dst_w || cur.height != dst_h {
            cur = self.encode_lanczos4(encoder, &cur, dst_w, dst_h, anti_ringing)?;
        }
        Ok(cur)
    }

    fn encode_super_xbr_2x(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
    ) -> Result<GpuTexture> {
        let dst_w = src.width.saturating_mul(2);
        let dst_h = src.height.saturating_mul(2);
        let u = SuperXbrUniform {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: dst_h,
            edge_strength: 1.0,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let p1 = self
            .ctx
            .create_f16_texture(dst_w, dst_h, "super-xbr-p1")?;
        self.dispatch_1in_1out(
            encoder,
            &self.pipes.super_xbr_pass1,
            src,
            &p1,
            &u,
            16,
            "super-xbr-p1",
        );

        let p2 = self
            .ctx
            .create_f16_texture(dst_w, dst_h, "super-xbr-p2")?;
        self.dispatch_1in_1out(
            encoder,
            &self.pipes.super_xbr_pass2,
            &p1,
            &p2,
            &u,
            16,
            "super-xbr-p2",
        );
        Ok(p2)
    }

    fn encode_super_xbr(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut cur: GpuTexture,
        dst_w: u32,
        dst_h: u32,
        anti_ringing: bool,
    ) -> Result<GpuTexture> {
        let mut passes = 0usize;
        while (cur.width < dst_w || cur.height < dst_h) && passes < 4 {
            let next_w = cur.width.saturating_mul(2);
            let next_h = cur.height.saturating_mul(2);
            if next_w > self.ctx.max_texture_dim || next_h > self.ctx.max_texture_dim {
                break;
            }
            cur = self.encode_super_xbr_2x(encoder, &cur)?;
            passes += 1;
        }
        if cur.width != dst_w || cur.height != dst_h {
            cur = self.encode_lanczos4(encoder, &cur, dst_w, dst_h, anti_ringing)?;
        }
        Ok(cur)
    }

    fn encode_fsr1_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuTexture,
        dst_w: u32,
        dst_h: u32,
        sharpness: f32,
    ) -> Result<GpuTexture> {
        let dst = self.ctx.create_f16_texture(dst_w, dst_h, "fsr1-easu")?;
        let u = Fsr1Uniform {
            src_width: src.width,
            src_height: src.height,
            dst_width: dst_w,
            dst_height: dst_h,
            sharpness: sharpness.clamp(0.0, 1.0),
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        self.dispatch_1in_1out(encoder, &self.pipes.fsr1_easu, src, &dst, &u, 16, "fsr1-easu");
        Ok(dst)
    }

    fn encode_fsr1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        mut cur: GpuTexture,
        dst_w: u32,
        dst_h: u32,
        sharpness: f32,
    ) -> Result<GpuTexture> {
        // EASU is an edge-adaptive upscaler; if downscaling on either axis, use alias-free Lanczos4.
        if dst_w < cur.width || dst_h < cur.height {
            return self.encode_lanczos4(encoder, &cur, dst_w, dst_h, true);
        }

        // For > 2.5x upscaling (e.g. 3x or 4x), run a clean 2x EASU stage first so the 12-tap
        // elliptical kernel tracks curved edges accurately at high scale factors.
        let mut steps = 0usize;
        while ((dst_w as f32 / cur.width as f32) > 2.5 || (dst_h as f32 / cur.height as f32) > 2.5)
            && steps < 3
        {
            let mid_w = (cur.width * 2).min(dst_w);
            let mid_h = (cur.height * 2).min(dst_h);
            cur = self.encode_fsr1_step(encoder, &cur, mid_w, mid_h, sharpness)?;
            steps += 1;
        }

        if cur.width != dst_w || cur.height != dst_h {
            cur = self.encode_fsr1_step(encoder, &cur, dst_w, dst_h, sharpness)?;
        }
        Ok(cur)
    }

    fn encode_upscale(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: GpuTexture,
        dst_w: u32,
        dst_h: u32,
        math: &MathConfig,
    ) -> Result<GpuTexture> {
        if src.width == dst_w && src.height == dst_h {
            return Ok(src);
        }
        match math.algorithm {
            MathAlgorithm::Nearest => self.encode_nearest(encoder, &src, dst_w, dst_h),
            MathAlgorithm::Bicubic => {
                self.encode_bicubic(encoder, &src, dst_w, dst_h, math.anti_ringing)
            }
            MathAlgorithm::Lanczos4 => {
                self.encode_lanczos4(encoder, &src, dst_w, dst_h, math.anti_ringing)
            }
            MathAlgorithm::IterativeLanczos => {
                self.encode_iterative_lanczos(encoder, src, dst_w, dst_h, math.anti_ringing)
            }
            MathAlgorithm::SuperXbr => {
                self.encode_super_xbr(encoder, src, dst_w, dst_h, math.anti_ringing)
            }
            MathAlgorithm::Fsr1 => {
                self.encode_fsr1(encoder, src, dst_w, dst_h, math.fsr_sharpness)
            }
        }
    }

    /// Stage 3: 3-pass GPU CIE LAB CLAHE strictly on the `L*` channel with bilinear tile interpolation.
    fn encode_clahe(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: GpuTexture,
        config: &ClaheConfig,
    ) -> Result<GpuTexture> {
        if !config.enabled || config.strength <= 0.001 {
            return Ok(src);
        }

        let tiles_x = config.grid_size.clamp(2, 16).min(src.width.max(1));
        let tiles_y = config.grid_size.clamp(2, 16).min(src.height.max(1));
        let num_tiles = (tiles_x as u64) * (tiles_y as u64);
        let hist_bytes = num_tiles * 256 * 4;
        let cdf_bytes = num_tiles * 256 * 4;

        let hist_buf = self
            .ctx
            .create_zeroed_storage_buffer(hist_bytes, "clahe-hist-buf");
        let cdf_buf = self
            .ctx
            .create_zeroed_storage_buffer(cdf_bytes, "clahe-cdf-buf");

        let u = ClaheUniform {
            width: src.width,
            height: src.height,
            tiles_x,
            tiles_y,
            clip_limit: config.clip_limit.max(0.5),
            strength: config.strength.clamp(0.0, 1.0),
            _pad0: 0.0,
            _pad1: 0.0,
        };
        let ubuf = self.ctx.create_uniform_buffer(&u, "clahe-u");

        // Pass 1: Tile L* histograms
        let bg_hist = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clahe-hist-bg"),
            layout: &self.pipes.layout_clahe_hist,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clahe-hist"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.clahe_hist);
            pass.set_bind_group(0, &bg_hist, &[]);
            pass.dispatch_workgroups(div_ceil(src.width, 16), div_ceil(src.height, 16), 1);
        }

        // Pass 2: Clip redistribution + normalized CDF
        let bg_cdf = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clahe-cdf-bg"),
            layout: &self.pipes.layout_clahe_cdf,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cdf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clahe-cdf"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.clahe_cdf);
            pass.set_bind_group(0, &bg_cdf, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        // Pass 3: Bilinear tile interpolation on L*, preserve a*, b*, alpha
        let dst = self
            .ctx
            .create_f16_texture(src.width, src.height, "clahe-out")?;
        let bg_apply = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clahe-apply-bg"),
            layout: &self.pipes.layout_clahe_apply,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cdf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dst.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clahe-apply"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.clahe_apply);
            pass.set_bind_group(0, &bg_apply, &[]);
            pass.dispatch_workgroups(div_ceil(src.width, 16), div_ceil(src.height, 16), 1);
        }

        Ok(dst)
    }

    /// Stage 4: AMD CAS or Unsharp Mask sharpening.
    fn encode_sharpen(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: GpuTexture,
        config: &SharpenConfig,
    ) -> Result<GpuTexture> {
        if config.mode == SharpenMode::Off || config.amount <= 0.001 {
            return Ok(src);
        }

        match config.mode {
            SharpenMode::Off => Ok(src),
            SharpenMode::Cas => {
                let dst = self
                    .ctx
                    .create_f16_texture(src.width, src.height, "cas-out")?;
                let u = CasUniform {
                    width: src.width,
                    height: src.height,
                    amount: config.amount.clamp(0.0, 1.0),
                    _pad: 0.0,
                };
                self.dispatch_1in_1out(encoder, &self.pipes.cas, &src, &dst, &u, 16, "cas");
                Ok(dst)
            }
            SharpenMode::UnsharpMask => {
                let sigma = config.radius.clamp(0.25, 4.0);
                let radius_px = (sigma * 3.0).ceil().clamp(1.0, 12.0) as i32;
                let u = UsmUniform {
                    width: src.width,
                    height: src.height,
                    radius_px,
                    _pad0: 0,
                    sigma,
                    amount: config.amount.clamp(0.0, 3.0),
                    threshold: config.threshold.clamp(0.0, 1.0),
                    _pad1: 0.0,
                };

                let blur_h = self
                    .ctx
                    .create_f16_texture(src.width, src.height, "usm-blur-h")?;
                self.dispatch_1in_1out(
                    encoder,
                    &self.pipes.usm_blur_h,
                    &src,
                    &blur_h,
                    &u,
                    16,
                    "usm-blur-h",
                );

                let blur_v = self
                    .ctx
                    .create_f16_texture(src.width, src.height, "usm-blur-v")?;
                self.dispatch_1in_1out(
                    encoder,
                    &self.pipes.usm_blur_v,
                    &blur_h,
                    &blur_v,
                    &u,
                    16,
                    "usm-blur-v",
                );

                let dst = self
                    .ctx
                    .create_f16_texture(src.width, src.height, "usm-out")?;
                let ubuf = self.ctx.create_uniform_buffer(&u, "usm-combine-u");
                let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("usm-combine-bg"),
                    layout: &self.pipes.layout_2in_1out,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&src.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&blur_v.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&dst.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: ubuf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("usm-combine"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.pipes.usm_combine);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(
                        div_ceil(src.width, 16),
                        div_ceil(src.height, 16),
                        1,
                    );
                }
                Ok(dst)
            }
        }
    }

    /// Pack the final texture into tightly-packed RGBA8 bytes, submit the command encoder,
    /// and synchronously read back the result.
    fn finish_and_readback(
        &self,
        mut encoder: wgpu::CommandEncoder,
        final_tex: &GpuTexture,
        force_opaque_alpha: bool,
    ) -> Result<Vec<u8>> {
        let byte_len = (final_tex.width as usize) * (final_tex.height as usize) * 4;
        let storage_buf = self
            .ctx
            .create_zeroed_storage_buffer(byte_len as u64, "pack-rgba8-out");
        let staging_buf = self
            .ctx
            .create_readback_buffer(byte_len as u64, "pack-rgba8-readback");

        let u = PackUniform {
            width: final_tex.width,
            height: final_tex.height,
            force_opaque_alpha: u32::from(force_opaque_alpha),
            _pad: 0,
        };
        let ubuf = self.ctx.create_uniform_buffer(&u, "pack-rgba8-u");
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack-rgba8-bg"),
            layout: &self.pipes.layout_pack,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&final_tex.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pack-rgba8"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipes.pack_rgba8);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                div_ceil(final_tex.width, 16),
                div_ceil(final_tex.height, 16),
                1,
            );
        }

        encoder.copy_buffer_to_buffer(&storage_buf, 0, &staging_buf, 0, byte_len as u64);
        self.ctx.queue.submit(Some(encoder.finish()));

        self.ctx.read_buffer_sync(&staging_buf, byte_len)
    }

    fn wrap_output_frame(
        src: &ImageFrame,
        width: u32,
        height: u32,
        data: Vec<u8>,
    ) -> Result<ImageFrame> {
        let mut out = ImageFrame::new_rgba8(width, height, data)?;
        out.icc_profile = src.icc_profile.clone();
        out.color_space = src.color_space;
        out.exif_orientation = src.exif_orientation;
        Ok(out)
    }
}

impl UpscaleEngine for GpuMathEngine {
    fn name(&self) -> &str {
        "wgpu-math-engine"
    }

    fn process(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        let (target_w, target_h) = config.scale.target_dimensions(frame.width, frame.height);
        self.ctx.validate_dimensions(target_w, target_h)?;

        if let Some(cb) = progress_cb {
            cb(0.05, "Uploading frame to GPU");
        }

        let _guard = self.exec_lock.lock();
        let src_tex = self.ctx.upload_rgba8(frame.width, frame.height, &frame.data)?;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-math-pipeline"),
            });

        // Alpha-safe unbleed whenever frame has transparency and any spatial filter will run
        let needs_unbleed = frame.has_alpha
            && (config.pre_denoise.mode != DenoiseMode::Off
                || config.math.algorithm != MathAlgorithm::Nearest
                || config.sharpen.mode != SharpenMode::Off);

        let mut cur = if needs_unbleed {
            self.encode_alpha_unbleed(&mut encoder, &src_tex)?
        } else {
            src_tex
        };

        // Stage 1: Pre-Denoise (source resolution)
        if let Some(cb) = progress_cb {
            cb(0.20, "Stage 1: Pre-denoise");
        }
        cur = self.encode_pre_denoise(&mut encoder, cur, &config.pre_denoise)?;

        // Stage 2: Algorithmic Upscale
        if let Some(cb) = progress_cb {
            cb(0.45, "Stage 2: Algorithmic upscale");
        }
        cur = self.encode_upscale(&mut encoder, cur, target_w, target_h, &config.math)?;

        // Stage 3: CIE LAB CLAHE (target resolution)
        if let Some(cb) = progress_cb {
            cb(0.70, "Stage 3: CIE LAB CLAHE");
        }
        cur = self.encode_clahe(&mut encoder, cur, &config.clahe)?;

        // Stage 4: Sharpening (target resolution)
        if let Some(cb) = progress_cb {
            cb(0.85, "Stage 4: Sharpening");
        }
        cur = self.encode_sharpen(&mut encoder, cur, &config.sharpen)?;

        let out_bytes = self.finish_and_readback(encoder, &cur, !frame.has_alpha)?;

        if let Some(cb) = progress_cb {
            cb(1.0, "Complete");
        }

        Self::wrap_output_frame(frame, target_w, target_h, out_bytes)
    }
}

impl PreDenoiseEngine for GpuMathEngine {
    fn apply_pre_denoise(
        &self,
        frame: &ImageFrame,
        config: &PreDenoiseConfig,
    ) -> Result<ImageFrame> {
        if config.mode == DenoiseMode::Off || config.strength <= 0.001 {
            return Ok(frame.clone());
        }

        let _guard = self.exec_lock.lock();
        let src_tex = self.ctx.upload_rgba8(frame.width, frame.height, &frame.data)?;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-pre-denoise"),
            });

        let cur = if frame.has_alpha {
            self.encode_alpha_unbleed(&mut encoder, &src_tex)?
        } else {
            src_tex
        };
        let cur = self.encode_pre_denoise(&mut encoder, cur, config)?;
        let out_bytes = self.finish_and_readback(encoder, &cur, !frame.has_alpha)?;
        Self::wrap_output_frame(frame, frame.width, frame.height, out_bytes)
    }
}

impl PostProcessEngine for GpuMathEngine {
    fn apply_post_process(
        &self,
        frame: &ImageFrame,
        clahe: &ClaheConfig,
        sharpen: &SharpenConfig,
    ) -> Result<ImageFrame> {
        let do_clahe = clahe.enabled && clahe.strength > 0.001;
        let do_sharpen = sharpen.mode != SharpenMode::Off && sharpen.amount > 0.001;
        if !do_clahe && !do_sharpen {
            return Ok(frame.clone());
        }

        // Guard against Metal/DX12 max_texture_dimension_2d (16384px) and multi-GB VRAM spikes
        // on huge 4x AI outputs (e.g. 16000x12000) by running GPU post-process in 2048px tiles.
        let max_single_dim = self.ctx.max_texture_dim.min(8192);
        if frame.width > max_single_dim || frame.height > max_single_dim {
            let tile_size = 2048u32.min(self.ctx.max_texture_dim);
            let overlap = 32u32;
            let grid = upscaler_core::tiling::TileGrid::new(
                frame.width,
                frame.height,
                tile_size,
                overlap,
                1,
            )?;
            let mut acc = upscaler_core::tiling::TileAccumulator::new(
                frame.width,
                frame.height,
                frame.icc_profile.clone(),
                frame.color_space,
            )?;
            for tile in grid.tiles() {
                let patch = upscaler_core::tiling::extract_tile_padded(frame, tile)?;
                let processed = self.apply_post_process_single(&patch, clahe, sharpen)?;
                acc.add_tile(tile, &processed)?;
            }
            return acc.finalize();
        }

        self.apply_post_process_single(frame, clahe, sharpen)
    }
}

impl GpuMathEngine {
    fn apply_post_process_single(
        &self,
        frame: &ImageFrame,
        clahe: &ClaheConfig,
        sharpen: &SharpenConfig,
    ) -> Result<ImageFrame> {
        let do_sharpen = sharpen.mode != SharpenMode::Off && sharpen.amount > 0.001;
        let _guard = self.exec_lock.lock();
        let src_tex = self.ctx.upload_rgba8(frame.width, frame.height, &frame.data)?;
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-post-process"),
            });

        let mut cur = if frame.has_alpha && do_sharpen {
            self.encode_alpha_unbleed(&mut encoder, &src_tex)?
        } else {
            src_tex
        };

        cur = self.encode_clahe(&mut encoder, cur, clahe)?;
        cur = self.encode_sharpen(&mut encoder, cur, sharpen)?;

        let out_bytes = self.finish_and_readback(encoder, &cur, !frame.has_alpha)?;
        Self::wrap_output_frame(frame, frame.width, frame.height, out_bytes)
    }
}
