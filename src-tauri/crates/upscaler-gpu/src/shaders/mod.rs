//! WGSL compute shader sources with optional `SHADER_F16` (`enable f16;`) specialization.

pub const ALPHA_UNBLEED_WGSL: &str = include_str!("alpha_unbleed.wgsl");
pub const ALPHA_RESTORE_WGSL: &str = include_str!("alpha_restore.wgsl");
pub const PACK_RGBA8_WGSL: &str = include_str!("pack_rgba8.wgsl");
pub const BILATERAL_WGSL: &str = include_str!("bilateral.wgsl");
pub const NLM_WGSL: &str = include_str!("nlm.wgsl");
pub const NEAREST_WGSL: &str = include_str!("nearest.wgsl");
pub const BICUBIC_WGSL: &str = include_str!("bicubic.wgsl");
pub const LANCZOS4_WGSL: &str = include_str!("lanczos4.wgsl");
pub const SUPER_XBR_WGSL: &str = include_str!("super_xbr.wgsl");
pub const FSR1_EASU_WGSL: &str = include_str!("fsr1_easu.wgsl");
pub const CLAHE_HIST_WGSL: &str = include_str!("clahe_hist.wgsl");
pub const CLAHE_CDF_WGSL: &str = include_str!("clahe_cdf.wgsl");
pub const CLAHE_APPLY_WGSL: &str = include_str!("clahe_apply.wgsl");
pub const CAS_WGSL: &str = include_str!("cas.wgsl");
pub const USM_BLUR_WGSL: &str = include_str!("usm_blur.wgsl");
pub const USM_COMBINE_WGSL: &str = include_str!("usm_combine.wgsl");

const FP16_HEADER: &str = r#"enable f16;
alias fp = f16;
alias fp2 = vec2<f16>;
alias fp3 = vec3<f16>;
alias fp4 = vec4<f16>;
"#;

const FP32_HEADER: &str = r#"alias fp = f32;
alias fp2 = vec2<f32>;
alias fp3 = vec3<f32>;
alias fp4 = vec4<f32>;
"#;

/// Prepend the appropriate FP16 or FP32 type-alias header to a WGSL shader source.
pub fn with_fp_header(source: &str, use_f16: bool) -> String {
    let header = if use_f16 { FP16_HEADER } else { FP32_HEADER };
    let mut out = String::with_capacity(header.len() + source.len());
    out.push_str(header);
    out.push_str(source);
    out
}
