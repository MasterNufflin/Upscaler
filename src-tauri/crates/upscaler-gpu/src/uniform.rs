//! GPU uniform buffer structs matching WGSL layouts (strictly 16-byte aligned).

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DimUniform {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BilateralUniform {
    pub width: u32,
    pub height: u32,
    pub radius: i32,
    pub preserve_alpha: u32,
    pub spatial_sigma: f32,
    pub range_sigma: f32,
    pub strength: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NlmUniform {
    pub width: u32,
    pub height: u32,
    pub preserve_alpha: u32,
    pub _pad0: u32,
    pub h_param: f32,
    pub strength: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ResampleUniform {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    /// 0 = horizontal pass, 1 = vertical pass
    pub axis: u32,
    /// 1 = enable anti-ringing local clamp, 0 = disabled
    pub anti_ringing: u32,
    /// Extra parameter (e.g. Mitchell-Netravali B or FSR sharpness)
    pub param0: f32,
    /// Extra parameter (e.g. Mitchell-Netravali C)
    pub param1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SuperXbrUniform {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub edge_strength: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Fsr1Uniform {
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub sharpness: f32,
    pub _pad0: f32,
    pub _pad1: f32,
    pub _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ClaheUniform {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub clip_limit: f32,
    pub strength: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CasUniform {
    pub width: u32,
    pub height: u32,
    pub amount: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct UsmUniform {
    pub width: u32,
    pub height: u32,
    pub radius_px: i32,
    pub _pad0: u32,
    pub sigma: f32,
    pub amount: f32,
    pub threshold: f32,
    pub _pad1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PackUniform {
    pub width: u32,
    pub height: u32,
    pub force_opaque_alpha: u32,
    pub _pad: u32,
}
