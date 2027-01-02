//! Portable `wgpu` WGSL GPU compute pipeline for AtlasLC (`WSA1`) 2D attribute atlases.
//!
//! Supports three composable GPU stages (`naga::Capabilities::empty()`):
//! 1. **`atlas_unpredict.wgsl`** — GPU 2D inverse spatial prediction (`RAW`, `LEFT_DELTA`,
//!    `MED_2D`, `PAETH_2D`) from post-entropy [`DecodedRawAtlasPlanes`] directly into
//!    reconstructed plane storage buffers (zero CPU 2D unpredict).
//! 2. **`atlas_unpack.wgsl`** — coalesced 4-splat/thread bit-packing from quantized 2D planes
//!    into 16-byte-per-splat `array<vec4<u32>>` (`STORAGE | COPY_SRC | VERTEX`), bit-identical
//!    to [`DecodedAtlasPlanes::pack_gpu_splats`].
//! 3. **`atlas_dequant.wgsl`** — render-ready dequantization from `array<vec4<u32>>` into
//!    64-byte-per-splat `array<RenderGaussian>` (`STORAGE | COPY_SRC | VERTEX`).

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::atlas::{
    AtlasHeader, DecodedAtlasPlanes, DecodedRawAtlasPlanes, GpuPackedSplat, GPU_PLANE_OPACITY,
    GPU_PLANE_POS_X_HI, GPU_PLANE_POS_X_LO, GPU_PLANE_POS_Y_HI, GPU_PLANE_POS_Y_LO,
    GPU_PLANE_POS_Z_HI, GPU_PLANE_POS_Z_LO, GPU_PLANE_ROT_0, GPU_PLANE_ROT_1, GPU_PLANE_ROT_2,
    GPU_PLANE_ROT_3, GPU_PLANE_SCALE_X, GPU_PLANE_SCALE_Y, GPU_PLANE_SCALE_Z, GPU_PLANE_SH_DC_B,
    GPU_PLANE_SH_DC_G, GPU_PLANE_SH_DC_R,
};
use sub_windsplat_core::MAX_RECORDS;

use crate::{
    checked_buf_bytes, clamp_capacity, clamped_buf_bytes, create_storage_buf,
    next_clamped_capacity, WgpuError,
};

/// WGSL compute shader source for unpacking `WSA1` quantized attribute planes into `array<vec4<u32>>`.
pub const ATLAS_UNPACK_WGSL: &str = include_str!("shaders/atlas_unpack.wgsl");
/// WGSL compute shader source for GPU 2D inverse spatial prediction of raw `WSA1` planes.
pub const ATLAS_UNPREDICT_WGSL: &str = include_str!("shaders/atlas_unpredict.wgsl");
/// WGSL compute shader source for dequantizing packed `vec4<u32>` splats into [`RenderGaussian`].
pub const ATLAS_DEQUANT_WGSL: &str = include_str!("shaders/atlas_dequant.wgsl");

const ATLAS_WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const INITIAL_ATLAS_CAP: usize = 256;

/// Render-ready 64-byte (`16`-byte aligned) 3D Gaussian record produced by `atlas_dequant.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RenderGaussian {
    /// `(x_m, y_m, z_m, sigmoid(opacity))` in right-handed metric object space.
    pub pos_alpha: [f32; 4],
    /// `(exp(sx), exp(sy), exp(sz), logit_opacity)` (positive metric scales + raw logit).
    pub scale_logit_op: [f32; 4],
    /// Normalized right-handed unit quaternion `(w, x, y, z)` (`w >= 0`, `det(R) = +1`).
    pub rot_quat: [f32; 4],
    /// `(sh_dc_r, sh_dc_g, sh_dc_b, 0.0)` degree-0 spherical harmonics RGB.
    pub sh_dc_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct AtlasUnpackParams {
    splat_count: u32,
    plane_stride_words: u32,
    flags: u32,
    pos_bits: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct AtlasUnpredictParams {
    atlas_width: u32,
    atlas_height: u32,
    plane_stride_words: u32,
    flags: u32,
    pred_lo: u32,
    pred_hi: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct AtlasDequantParams {
    splat_count: u32,
    dispatch_row_stride: u32,
    dst_offset: u32,
    _pad1: u32,
    pos_min_m: [f32; 4],
    pos_step_m: [f32; 4],
    attr_min: [f32; 4],
    attr_step: [f32; 4],
}

const _: () = {
    assert!(size_of::<AtlasUnpackParams>() == 32);
    assert!(size_of::<AtlasUnpredictParams>() == 32);
    assert!(size_of::<AtlasDequantParams>() == 80);
    assert!(size_of::<GpuPackedSplat>() == 16);
    assert!(size_of::<RenderGaussian>() == 64);
};

/// Compute a 2D compute dispatch grid covering `item_count` invocations within WebGPU's
/// `65535` per-dimension limit.
#[inline]
fn compute_dispatch_grid(item_count: u32) -> (u32, u32, u32) {
    let total_wg = item_count.div_ceil(ATLAS_WG_SIZE).max(1);
    let wg_x = total_wg.min(MAX_WG_PER_DIM);
    let wg_y = total_wg.div_ceil(wg_x);
    let row_stride = wg_x.saturating_mul(ATLAS_WG_SIZE);
    (wg_x, wg_y, row_stride)
}

#[inline]
fn pack_predictor_words(predictors: &[u32; 17]) -> Result<(u32, u32), WgpuError> {
    let mut lo = 0u32;
    for (i, &p) in predictors.iter().take(16).enumerate() {
        if p > 3 {
            return Err(WgpuError::InvalidInput("invalid atlas predictor id"));
        }
        lo |= (p & 3) << (i * 2);
    }
    if predictors[16] > 3 {
        return Err(WgpuError::InvalidInput("invalid atlas predictor id"));
    }
    Ok((lo, predictors[16] & 3))
}

#[inline]
fn build_dequant_params(
    header: &AtlasHeader,
    row_stride: u32,
    dst_offset: u32,
) -> AtlasDequantParams {
    let step = |lo: f32, hi: f32, qmax: f32| -> f32 {
        if hi > lo {
            (hi - lo) / qmax
        } else {
            0.0
        }
    };
    AtlasDequantParams {
        splat_count: header.splat_count,
        dispatch_row_stride: row_stride,
        dst_offset,
        _pad1: 0,
        pos_min_m: [
            header.pos_min_m[0],
            header.pos_min_m[1],
            header.pos_min_m[2],
            0.0,
        ],
        pos_step_m: [
            step(header.pos_min_m[0], header.pos_max_m[0], 65_535.0),
            step(header.pos_min_m[1], header.pos_max_m[1], 65_535.0),
            step(header.pos_min_m[2], header.pos_max_m[2], 65_535.0),
            0.0,
        ],
        attr_min: [header.scale_log_min, header.sh_min, header.opacity_min, 0.0],
        attr_step: [
            step(header.scale_log_min, header.scale_log_max, 255.0),
            step(header.sh_min, header.sh_max, 255.0),
            step(header.opacity_min, header.opacity_max, 255.0),
            0.0,
        ],
    }
}

#[inline]
fn expected_gpu_plane_words(header: &AtlasHeader) -> Result<(usize, u32), WgpuError> {
    if header.splat_count > MAX_RECORDS {
        return Err(WgpuError::InvalidInput(
            "atlas splat_count exceeds MAX_RECORDS",
        ));
    }
    if !(12..=16).contains(&header.pos_bits) {
        return Err(WgpuError::InvalidInput("atlas pos_bits must be in 12..=16"));
    }
    let plane_count: usize = if header.compact_rot() { 16 } else { 17 };
    let stride = header.splat_count.div_ceil(4);
    let total_words = plane_count
        .checked_mul(stride as usize)
        .ok_or(WgpuError::InvalidInput("atlas plane word count overflow"))?;
    Ok((total_words, stride))
}

#[inline]
fn expected_raw_gpu_plane_words(header: &AtlasHeader) -> Result<(usize, u32, usize), WgpuError> {
    if header.splat_count > MAX_RECORDS {
        return Err(WgpuError::InvalidInput(
            "atlas splat_count exceeds MAX_RECORDS",
        ));
    }
    if !(12..=16).contains(&header.pos_bits) {
        return Err(WgpuError::InvalidInput("atlas pos_bits must be in 12..=16"));
    }
    let pixels_u64 = u64::from(header.atlas_width)
        .checked_mul(u64::from(header.atlas_height))
        .ok_or(WgpuError::InvalidInput("atlas dimensions overflow"))?;
    if pixels_u64 < u64::from(header.splat_count) {
        return Err(WgpuError::InvalidInput(
            "atlas_width * atlas_height smaller than splat_count",
        ));
    }
    let pixels = usize::try_from(pixels_u64)
        .map_err(|_| WgpuError::InvalidInput("atlas pixel count exceeds addressable memory"))?;
    let stride_u64 = pixels_u64.div_ceil(4);
    let stride = u32::try_from(stride_u64)
        .map_err(|_| WgpuError::InvalidInput("atlas raw plane stride exceeds u32"))?;
    let plane_count: usize = if header.compact_rot() { 16 } else { 17 };
    let total_words = plane_count
        .checked_mul(stride as usize)
        .ok_or(WgpuError::InvalidInput(
            "atlas raw plane word count overflow",
        ))?;
    Ok((total_words, stride, pixels))
}

fn validate_decoded_planes(planes: &DecodedAtlasPlanes) -> Result<(), WgpuError> {
    let _ = expected_gpu_plane_words(&planes.header)?;
    let n = planes.header.splat_count as usize;
    let required: [&[u8]; 16] = [
        &planes.pos_x_hi,
        &planes.pos_x_lo,
        &planes.pos_y_hi,
        &planes.pos_y_lo,
        &planes.pos_z_hi,
        &planes.pos_z_lo,
        &planes.scale_x,
        &planes.scale_y,
        &planes.scale_z,
        &planes.rot_0,
        &planes.rot_1,
        &planes.rot_2,
        &planes.opacity,
        &planes.sh_dc_r,
        &planes.sh_dc_g,
        &planes.sh_dc_b,
    ];
    if required.iter().any(|p| p.len() < n) {
        return Err(WgpuError::InvalidInput(
            "decoded atlas plane shorter than header.splat_count",
        ));
    }
    if !planes.header.compact_rot() {
        let Some(ref rot3) = planes.rot_3 else {
            return Err(WgpuError::InvalidInput(
                "missing rot_3 plane for full-precision rotation atlas",
            ));
        };
        if rot3.len() < n {
            return Err(WgpuError::InvalidInput(
                "decoded rot_3 plane shorter than header.splat_count",
            ));
        }
    }
    Ok(())
}

fn validate_raw_planes(raw: &DecodedRawAtlasPlanes) -> Result<usize, WgpuError> {
    let (_, _, pixels) = expected_raw_gpu_plane_words(&raw.header)?;
    let required: [&[u8]; 16] = [
        &raw.pos_x_hi,
        &raw.pos_x_lo,
        &raw.pos_y_hi,
        &raw.pos_y_lo,
        &raw.pos_z_hi,
        &raw.pos_z_lo,
        &raw.scale_x,
        &raw.scale_y,
        &raw.scale_z,
        &raw.rot_0,
        &raw.rot_1,
        &raw.rot_2,
        &raw.opacity,
        &raw.sh_dc_r,
        &raw.sh_dc_g,
        &raw.sh_dc_b,
    ];
    if required.iter().any(|p| p.len() < pixels) {
        return Err(WgpuError::InvalidInput(
            "raw atlas plane shorter than atlas_width * atlas_height",
        ));
    }
    if !raw.header.compact_rot() {
        let Some(ref rot3) = raw.rot_3 else {
            return Err(WgpuError::InvalidInput(
                "missing rot_3 plane for full-precision rotation atlas",
            ));
        };
        if rot3.len() < pixels {
            return Err(WgpuError::InvalidInput(
                "raw rot_3 plane shorter than atlas_width * atlas_height",
            ));
        }
    }
    Ok(pixels)
}

#[inline]
fn pack_plane_slice_le(src: &[u8], len: usize, dst: &mut [u32]) {
    let src = &src[..len];
    let chunks = src.chunks_exact(4);
    let rem = chunks.remainder();
    for (slot, c) in dst.iter_mut().zip(chunks) {
        *slot = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        dst[len / 4] = u32::from_le_bytes(tail);
    }
}

/// Pack decoded byte planes directly into a reusable `Vec<u32>` scratch buffer without
/// per-call heap reallocation when capacity suffices.
fn pack_planes_into_words(planes: &DecodedAtlasPlanes, out: &mut Vec<u32>) {
    let n = planes.header.splat_count as usize;
    let stride = planes.gpu_plane_stride_words() as usize;
    let total_words = planes.gpu_plane_count() * stride;
    out.resize(total_words, 0);

    let mut pack_one = |plane_idx: usize, src: &[u8]| {
        let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
        pack_plane_slice_le(src, n, dst);
    };

    pack_one(GPU_PLANE_POS_X_HI, &planes.pos_x_hi);
    pack_one(GPU_PLANE_POS_X_LO, &planes.pos_x_lo);
    pack_one(GPU_PLANE_POS_Y_HI, &planes.pos_y_hi);
    pack_one(GPU_PLANE_POS_Y_LO, &planes.pos_y_lo);
    pack_one(GPU_PLANE_POS_Z_HI, &planes.pos_z_hi);
    pack_one(GPU_PLANE_POS_Z_LO, &planes.pos_z_lo);
    pack_one(GPU_PLANE_SCALE_X, &planes.scale_x);
    pack_one(GPU_PLANE_SCALE_Y, &planes.scale_y);
    pack_one(GPU_PLANE_SCALE_Z, &planes.scale_z);
    pack_one(GPU_PLANE_ROT_0, &planes.rot_0);
    pack_one(GPU_PLANE_ROT_1, &planes.rot_1);
    pack_one(GPU_PLANE_ROT_2, &planes.rot_2);
    pack_one(GPU_PLANE_OPACITY, &planes.opacity);
    pack_one(GPU_PLANE_SH_DC_R, &planes.sh_dc_r);
    pack_one(GPU_PLANE_SH_DC_G, &planes.sh_dc_g);
    pack_one(GPU_PLANE_SH_DC_B, &planes.sh_dc_b);
    if let Some(ref rot3) = planes.rot_3 {
        pack_one(GPU_PLANE_ROT_3, rot3);
    }
}

/// Pack raw post-entropy `W x H` byte planes directly into a reusable `Vec<u32>` scratch buffer.
fn pack_raw_planes_into_words(raw: &DecodedRawAtlasPlanes, pixels: usize, out: &mut Vec<u32>) {
    let stride = raw.gpu_plane_stride_words() as usize;
    let total_words = raw.gpu_plane_count() * stride;
    out.resize(total_words, 0);

    let mut pack_one = |plane_idx: usize, src: &[u8]| {
        let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
        pack_plane_slice_le(src, pixels, dst);
    };

    pack_one(GPU_PLANE_POS_X_HI, &raw.pos_x_hi);
    pack_one(GPU_PLANE_POS_X_LO, &raw.pos_x_lo);
    pack_one(GPU_PLANE_POS_Y_HI, &raw.pos_y_hi);
    pack_one(GPU_PLANE_POS_Y_LO, &raw.pos_y_lo);
    pack_one(GPU_PLANE_POS_Z_HI, &raw.pos_z_hi);
    pack_one(GPU_PLANE_POS_Z_LO, &raw.pos_z_lo);
    pack_one(GPU_PLANE_SCALE_X, &raw.scale_x);
    pack_one(GPU_PLANE_SCALE_Y, &raw.scale_y);
    pack_one(GPU_PLANE_SCALE_Z, &raw.scale_z);
    pack_one(GPU_PLANE_ROT_0, &raw.rot_0);
    pack_one(GPU_PLANE_ROT_1, &raw.rot_1);
    pack_one(GPU_PLANE_ROT_2, &raw.rot_2);
    pack_one(GPU_PLANE_OPACITY, &raw.opacity);
    pack_one(GPU_PLANE_SH_DC_R, &raw.sh_dc_r);
    pack_one(GPU_PLANE_SH_DC_G, &raw.sh_dc_g);
    pack_one(GPU_PLANE_SH_DC_B, &raw.sh_dc_b);
    if let Some(ref rot3) = raw.rot_3 {
        pack_one(GPU_PLANE_ROT_3, rot3);
    }
}

fn create_three_buf_bgl(
    device: &wgpu::Device,
    label: &str,
    uniform_size: usize,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(uniform_size as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

fn build_three_buf_bg(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    in_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: in_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

fn compile_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    wgsl: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Reusable `wgpu` GPU compute reconstructor for AtlasLC (`WSA1`) 2D attribute atlases.
///
/// Pre-compiles `atlas_unpredict.wgsl`, `atlas_unpack.wgsl`, and `atlas_dequant.wgsl` once
/// in [`Self::new`] and reuses GPU storage buffers, bind groups, and host packing scratch
/// across calls with zero reallocations or bind-group rebuilds while `splat_count <= capacity`
/// and `plane_words <= plane_capacity`.
pub struct AtlasReconstructor {
    device: wgpu::Device,

    unpredict_bgl: wgpu::BindGroupLayout,
    unpredict_pipeline: wgpu::ComputePipeline,
    unpredict_params_buf: wgpu::Buffer,
    raw_planes_buf: wgpu::Buffer,
    unpredict_bg: wgpu::BindGroup,

    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    planes_buf: wgpu::Buffer,
    planes_cap_words: usize,
    output_buf: wgpu::Buffer,
    output_cap_splats: usize,
    bg: wgpu::BindGroup,

    dequant_bgl: wgpu::BindGroupLayout,
    dequant_pipeline: wgpu::ComputePipeline,
    dequant_params_buf: wgpu::Buffer,
    render_buf: wgpu::Buffer,
    dequant_bg: wgpu::BindGroup,

    buffer_generation: u64,
    plane_scratch: Vec<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_cap_bytes: u64,
    last_count: u32,
    render_count: u32,
}

impl AtlasReconstructor {
    /// Pre-compile all AtlasLC WGSL pipelines and allocate initial reusable GPU buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_ATLAS_CAP)
    }

    /// Pre-compile all AtlasLC WGSL pipelines with buffers pre-sized for `initial_splats`.
    pub fn with_capacity(device: &wgpu::Device, initial_splats: usize) -> Self {
        let output_cap_splats = clamp_capacity(initial_splats, INITIAL_ATLAS_CAP);
        let planes_cap_words = 17usize
            .saturating_mul(output_cap_splats.div_ceil(4))
            .max(16);

        let unpredict_bgl = create_three_buf_bgl(
            device,
            "subwsp-atlas-unpredict-bgl",
            size_of::<AtlasUnpredictParams>(),
        );
        let unpredict_pipeline = compile_compute_pipeline(
            device,
            "subwsp-atlas-unpredict",
            &unpredict_bgl,
            ATLAS_UNPREDICT_WGSL,
            "atlas_unpredict",
        );

        let bgl = create_three_buf_bgl(
            device,
            "subwsp-atlas-unpack-bgl",
            size_of::<AtlasUnpackParams>(),
        );
        let pipeline = compile_compute_pipeline(
            device,
            "subwsp-atlas-unpack",
            &bgl,
            ATLAS_UNPACK_WGSL,
            "atlas_unpack",
        );

        let dequant_bgl = create_three_buf_bgl(
            device,
            "subwsp-atlas-dequant-bgl",
            size_of::<AtlasDequantParams>(),
        );
        let dequant_pipeline = compile_compute_pipeline(
            device,
            "subwsp-atlas-dequant",
            &dequant_bgl,
            ATLAS_DEQUANT_WGSL,
            "atlas_dequant",
        );

        let unpredict_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-unpredict-params"),
            size: size_of::<AtlasUnpredictParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-unpack-params"),
            size: size_of::<AtlasUnpackParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dequant_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-dequant-params"),
            size: size_of::<AtlasDequantParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let raw_planes_buf = create_storage_buf(
            device,
            "subwsp-atlas-raw-planes",
            clamped_buf_bytes(planes_cap_words, size_of::<u32>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let planes_buf = create_storage_buf(
            device,
            "subwsp-atlas-planes",
            clamped_buf_bytes(planes_cap_words, size_of::<u32>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let output_buf = create_storage_buf(
            device,
            "subwsp-atlas-output",
            clamped_buf_bytes(output_cap_splats, size_of::<GpuPackedSplat>()),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
        );
        let render_buf = create_storage_buf(
            device,
            "subwsp-atlas-render",
            clamped_buf_bytes(output_cap_splats, size_of::<RenderGaussian>()),
            wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::VERTEX,
        );

        let unpredict_bg = build_three_buf_bg(
            device,
            "subwsp-atlas-unpredict-bg",
            &unpredict_bgl,
            &unpredict_params_buf,
            &raw_planes_buf,
            &planes_buf,
        );
        let bg = build_three_buf_bg(
            device,
            "subwsp-atlas-unpack-bg",
            &bgl,
            &params_buf,
            &planes_buf,
            &output_buf,
        );
        let dequant_bg = build_three_buf_bg(
            device,
            "subwsp-atlas-dequant-bg",
            &dequant_bgl,
            &dequant_params_buf,
            &output_buf,
            &render_buf,
        );

        Self {
            device: device.clone(),
            unpredict_bgl,
            unpredict_pipeline,
            unpredict_params_buf,
            raw_planes_buf,
            unpredict_bg,
            bgl,
            pipeline,
            params_buf,
            planes_buf,
            planes_cap_words,
            output_buf,
            output_cap_splats,
            bg,
            dequant_bgl,
            dequant_pipeline,
            dequant_params_buf,
            render_buf,
            dequant_bg,
            buffer_generation: 0,
            plane_scratch: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            readback_buf: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_cap_bytes: 0,
            last_count: 0,
            render_count: 0,
        }
    }

    /// Pre-allocate GPU storage buffers for `total_splats` Gaussians (e.g. a progressive
    /// `WSAP` stream's `total_splat_count`) so subsequent layer appends via
    /// [`Self::unpack_and_dequantize_layer_into`] perform zero reallocations and zero
    /// bind-group rebuilds.
    pub fn reserve_render_capacity(
        &mut self,
        device: &wgpu::Device,
        total_splats: usize,
    ) -> Result<(), WgpuError> {
        self.validate_device(device)?;
        if total_splats > MAX_RECORDS as usize {
            return Err(WgpuError::InvalidInput(
                "reserve_render_capacity exceeds MAX_RECORDS",
            ));
        }
        // Account for atlas W x H padding (up to 16-aligned square dimensions) so plane
        // buffers are sized cleanly up front as well.
        let padded_pixels = total_splats.saturating_add(4096);
        let plane_words = 17usize.saturating_mul(padded_pixels.div_ceil(4));
        self.ensure_capacity(device, total_splats, plane_words)?;
        Ok(())
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this AtlasReconstructor",
            ));
        }
        Ok(())
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        splat_count: usize,
        plane_words: usize,
    ) -> Result<(), WgpuError> {
        let mut output_rebuilt = false;
        let mut planes_rebuilt = false;

        if splat_count > self.output_cap_splats {
            let new_cap = next_clamped_capacity(splat_count);
            let out_bytes = checked_buf_bytes(new_cap, size_of::<GpuPackedSplat>())?;
            let render_bytes = checked_buf_bytes(new_cap, size_of::<RenderGaussian>())?;
            self.output_buf = create_storage_buf(
                device,
                "subwsp-atlas-output",
                out_bytes,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
            );
            self.render_buf = create_storage_buf(
                device,
                "subwsp-atlas-render",
                render_bytes,
                wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::VERTEX,
            );
            self.output_cap_splats = new_cap;
            // Clear stale counts whenever backing buffers are replaced so callers never
            // read zeroed replacement storage; progressive layer appends explicitly
            // preserve `[0..dst_offset]` via GPU copy before updating `render_count`.
            self.last_count = 0;
            self.render_count = 0;
            output_rebuilt = true;
        }

        // Size both plane buffers alongside `output_cap_splats` for 17 planes so switching
        // between compact-rot (16) and full-rot (17) at `<= capacity` never forces a rebuild.
        let required_plane_words =
            plane_words.max(17usize.saturating_mul(self.output_cap_splats.div_ceil(4)));
        if plane_words > self.planes_cap_words {
            let new_cap = required_plane_words
                .checked_next_power_of_two()
                .unwrap_or(required_plane_words);
            let bytes = checked_buf_bytes(new_cap, size_of::<u32>())?;
            self.raw_planes_buf = create_storage_buf(
                device,
                "subwsp-atlas-raw-planes",
                bytes,
                wgpu::BufferUsages::COPY_DST,
            );
            self.planes_buf = create_storage_buf(
                device,
                "subwsp-atlas-planes",
                bytes,
                wgpu::BufferUsages::COPY_DST,
            );
            self.planes_cap_words = new_cap;
            planes_rebuilt = true;
        }

        if planes_rebuilt {
            self.unpredict_bg = build_three_buf_bg(
                device,
                "subwsp-atlas-unpredict-bg",
                &self.unpredict_bgl,
                &self.unpredict_params_buf,
                &self.raw_planes_buf,
                &self.planes_buf,
            );
        }
        if planes_rebuilt || output_rebuilt {
            self.bg = build_three_buf_bg(
                device,
                "subwsp-atlas-unpack-bg",
                &self.bgl,
                &self.params_buf,
                &self.planes_buf,
                &self.output_buf,
            );
        }
        if output_rebuilt {
            self.dequant_bg = build_three_buf_bg(
                device,
                "subwsp-atlas-dequant-bg",
                &self.dequant_bgl,
                &self.dequant_params_buf,
                &self.output_buf,
                &self.render_buf,
            );
        }
        if planes_rebuilt || output_rebuilt {
            self.buffer_generation += 1;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_readback_bytes(&mut self, device: &wgpu::Device, needed_bytes: u64) {
        if self.readback_buf.is_none() || needed_bytes > self.readback_cap_bytes {
            let new_cap = needed_bytes
                .max(4096)
                .checked_next_power_of_two()
                .unwrap_or(needed_bytes);
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-atlas-readback"),
                size: new_cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.readback_cap_bytes = new_cap;
        }
    }

    fn submit_unpredicted_words(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        plane_words: &[u32],
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        self.validate_device(device)?;
        let (expected_words, stride) = expected_gpu_plane_words(header)?;
        if plane_words.len() < expected_words {
            return Err(WgpuError::InvalidInput(
                "plane_words slice shorter than required GPU atlas plane buffer",
            ));
        }

        let count = header.splat_count;
        if count == 0 {
            self.last_count = 0;
            return Ok(None);
        }

        self.ensure_capacity(device, count as usize, expected_words)?;
        self.last_count = count;

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, size_of::<GpuPackedSplat>())?;
            self.ensure_readback_bytes(device, byte_len);
        }

        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(stride);
        let params = AtlasUnpackParams {
            splat_count: count,
            plane_stride_words: stride,
            flags: u32::from(header.flags),
            pos_bits: u32::from(header.pos_bits),
            dispatch_row_stride: row_stride,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(
            &self.planes_buf,
            0,
            bytemuck::cast_slice(&plane_words[..expected_words]),
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-unpack-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-unpack-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, size_of::<GpuPackedSplat>())?;
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "atlas readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.output_buf, 0, rb, 0, byte_len);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok(Some(sub))
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_raw_pipeline(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        predictors: &[u32; 17],
        raw_plane_words: &[u32],
        run_dequant: bool,
        #[cfg(not(target_arch = "wasm32"))] readback_render: bool,
        #[cfg(not(target_arch = "wasm32"))] readback_packed: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        self.validate_device(device)?;
        let (expected_words, raw_stride, _) = expected_raw_gpu_plane_words(header)?;
        if raw_plane_words.len() < expected_words {
            return Err(WgpuError::InvalidInput(
                "raw_plane_words slice shorter than required WxH GPU atlas buffer",
            ));
        }
        let (pred_lo, pred_hi) = pack_predictor_words(predictors)?;

        let count = header.splat_count;
        if count == 0 {
            self.last_count = 0;
            if run_dequant {
                self.render_count = 0;
            }
            return Ok(None);
        }

        self.ensure_capacity(device, count as usize, expected_words)?;
        self.last_count = count;

        #[cfg(not(target_arch = "wasm32"))]
        if readback_render {
            let byte_len = checked_buf_bytes(count as usize, size_of::<RenderGaussian>())?;
            self.ensure_readback_bytes(device, byte_len);
        } else if readback_packed {
            let byte_len = checked_buf_bytes(count as usize, size_of::<GpuPackedSplat>())?;
            self.ensure_readback_bytes(device, byte_len);
        }

        let unpredict_params = AtlasUnpredictParams {
            atlas_width: header.atlas_width,
            atlas_height: header.atlas_height,
            plane_stride_words: raw_stride,
            flags: u32::from(header.flags),
            pred_lo,
            pred_hi,
            _pad0: 0,
            _pad1: 0,
        };
        let unpack_words = count.div_ceil(4);
        let (unpack_wg_x, unpack_wg_y, unpack_row_stride) = compute_dispatch_grid(unpack_words);
        let unpack_params = AtlasUnpackParams {
            splat_count: count,
            plane_stride_words: raw_stride,
            flags: u32::from(header.flags),
            pos_bits: u32::from(header.pos_bits),
            dispatch_row_stride: unpack_row_stride,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        queue.write_buffer(
            &self.unpredict_params_buf,
            0,
            bytemuck::bytes_of(&unpredict_params),
        );
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&unpack_params));
        queue.write_buffer(
            &self.raw_planes_buf,
            0,
            bytemuck::cast_slice(&raw_plane_words[..expected_words]),
        );

        let dequant_grid = if run_dequant {
            let (dq_x, dq_y, dq_row) = compute_dispatch_grid(count);
            let dq_params = build_dequant_params(header, dq_row, 0);
            queue.write_buffer(&self.dequant_params_buf, 0, bytemuck::bytes_of(&dq_params));
            self.render_count = count;
            Some((dq_x, dq_y))
        } else {
            None
        };

        let job_count: u32 = if header.compact_rot() { 13 } else { 14 };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-raw-pipeline-encoder"),
        });

        // Pass 1: GPU 2D inverse prediction (`raw_planes_buf` -> `planes_buf`).
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-unpredict-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.unpredict_pipeline);
            pass.set_bind_group(0, &self.unpredict_bg, &[]);
            pass.dispatch_workgroups(job_count, 1, 1);
        }

        // Pass 2: Coalesced 4-splat/thread unpack (`planes_buf` -> `output_buf`).
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-unpack-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(unpack_wg_x, unpack_wg_y, 1);
        }

        // Pass 3 (optional): Render-ready dequantization (`output_buf` -> `render_buf`).
        if let Some((dq_x, dq_y)) = dequant_grid {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-dequant-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dequant_pipeline);
            pass.set_bind_group(0, &self.dequant_bg, &[]);
            pass.dispatch_workgroups(dq_x, dq_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if readback_render {
            let byte_len = checked_buf_bytes(count as usize, size_of::<RenderGaussian>())?;
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "atlas readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.render_buf, 0, rb, 0, byte_len);
        } else if readback_packed {
            let byte_len = checked_buf_bytes(count as usize, size_of::<GpuPackedSplat>())?;
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "atlas readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.output_buf, 0, rb, 0, byte_len);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok(Some(sub))
    }

    fn submit_decoded_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        validate_decoded_planes(planes)?;
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_planes_into_words(planes, &mut scratch);
        let res = self.submit_unpredicted_words(
            device,
            queue,
            &planes.header,
            &scratch,
            #[cfg(not(target_arch = "wasm32"))]
            copy_to_readback,
        );
        self.plane_scratch = scratch;
        res
    }

    fn submit_dequant_only(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        self.validate_device(device)?;
        if header.splat_count > self.last_count {
            return Err(WgpuError::InvalidInput(
                "dequantize_on_gpu splat_count exceeds last unpacked splat count",
            ));
        }
        let count = header.splat_count;
        if count == 0 {
            return Ok(None);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, size_of::<RenderGaussian>())?;
            self.ensure_readback_bytes(device, byte_len);
        }

        let (dq_x, dq_y, dq_row) = compute_dispatch_grid(count);
        let dq_params = build_dequant_params(header, dq_row, 0);
        queue.write_buffer(&self.dequant_params_buf, 0, bytemuck::bytes_of(&dq_params));
        self.render_count = count;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-dequant-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-dequant-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dequant_pipeline);
            pass.set_bind_group(0, &self.dequant_bg, &[]);
            pass.dispatch_workgroups(dq_x, dq_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, size_of::<RenderGaussian>())?;
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "atlas readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.render_buf, 0, rb, 0, byte_len);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok(Some(sub))
    }

    /// Unpack CPU-unpredicted `WSA1` quantized attribute planes on the GPU into the zero-copy
    /// GPU-resident storage buffer (`array<vec4<u32>>`, 16 bytes per splat).
    pub fn unpack(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_decoded_planes(
            device,
            queue,
            planes,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.output_buf)
    }

    /// Unpack pre-packed contiguous GPU plane words (produced by
    /// [`DecodedAtlasPlanes::to_gpu_plane_words`]) into the GPU-resident output buffer.
    pub fn unpack_raw_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        plane_words: &[u32],
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_unpredicted_words(
            device,
            queue,
            header,
            plane_words,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.output_buf)
    }

    /// Execute GPU 2D inverse prediction (`atlas_unpredict.wgsl`) followed by coalesced
    /// packing (`atlas_unpack.wgsl`) in a single command submission (zero CPU 2D unpredict).
    pub fn unpack_raw_planes_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &DecodedRawAtlasPlanes,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let pixels = validate_raw_planes(raw)?;
        let predictors = raw.gpu_plane_predictors();
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_raw_planes_into_words(raw, pixels, &mut scratch);
        let res = self.submit_raw_pipeline(
            device,
            queue,
            &raw.header,
            &predictors,
            &scratch,
            false,
            #[cfg(not(target_arch = "wasm32"))]
            false,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        );
        self.plane_scratch = scratch;
        let _ = res?;
        Ok(&self.output_buf)
    }

    /// Execute GPU 2D inverse prediction + coalesced unpack from pre-packed raw `W x H`
    /// plane words (e.g., from `sub-windsplat-wasm`'s `AtlasDecoder::decode_raw_gpu_plane_words`).
    pub fn unpack_raw_plane_words_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        predictors: &[u32; 17],
        raw_plane_words: &[u32],
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_raw_pipeline(
            device,
            queue,
            header,
            predictors,
            raw_plane_words,
            false,
            #[cfg(not(target_arch = "wasm32"))]
            false,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.output_buf)
    }

    /// Dequantize the packed `array<vec4<u32>>` splats currently in [`Self::output_buffer`]
    /// into [`Self::render_buffer`] (`array<RenderGaussian>`, 64 bytes per splat).
    pub fn dequantize_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_dequant_only(
            device,
            queue,
            header,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.render_buf)
    }

    /// Execute the full GPU decode pipeline (`atlas_unpredict.wgsl` -> `atlas_unpack.wgsl` ->
    /// `atlas_dequant.wgsl`) in one submission and return the render-ready
    /// `array<RenderGaussian>` storage buffer.
    pub fn unpack_and_dequantize_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &DecodedRawAtlasPlanes,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let pixels = validate_raw_planes(raw)?;
        let predictors = raw.gpu_plane_predictors();
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_raw_planes_into_words(raw, pixels, &mut scratch);
        let res = self.submit_raw_pipeline(
            device,
            queue,
            &raw.header,
            &predictors,
            &scratch,
            true,
            #[cfg(not(target_arch = "wasm32"))]
            false,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        );
        self.plane_scratch = scratch;
        let _ = res?;
        Ok(&self.render_buf)
    }

    /// Progressive multi-layer append: executes `atlas_unpredict.wgsl` -> `atlas_unpack.wgsl`
    /// -> `atlas_dequant.wgsl` for one `WSAP` layer in a single command submission and writes
    /// its [`RenderGaussian`] records directly into `render_buffer[dst_offset..dst_offset + n]`
    /// without clearing earlier layers.
    ///
    /// Call [`Self::reserve_render_capacity`] with `ProgressiveAtlasHeader::total_splat_count`
    /// beforehand to guarantee zero buffer reallocations and zero copies across all layers.
    /// If `render_buffer` must grow while `dst_offset > 0`, previously written layers in
    /// `[0..dst_offset]` are preserved on the GPU via `copy_buffer_to_buffer`.
    pub fn unpack_and_dequantize_layer_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &DecodedRawAtlasPlanes,
        dst_offset: u32,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        self.validate_device(device)?;
        let pixels = validate_raw_planes(raw)?;
        let (expected_words, raw_stride, _) = expected_raw_gpu_plane_words(&raw.header)?;
        let count = raw.header.splat_count;
        let total_needed = dst_offset
            .checked_add(count)
            .ok_or(WgpuError::InvalidInput("dst_offset + splat_count overflow"))?;
        if total_needed > MAX_RECORDS {
            return Err(WgpuError::InvalidInput(
                "progressive layer total exceeds MAX_RECORDS",
            ));
        }

        let predictors = raw.gpu_plane_predictors();
        let (pred_lo, pred_hi) = pack_predictor_words(&predictors)?;

        if count == 0 {
            self.last_count = 0;
            return Ok(&self.render_buf);
        }

        // If `render_buf` must grow while earlier layers exist, preserve `[0..dst_offset]` on GPU.
        let prev_render_count = self.render_count;
        let preserved_old_render =
            if (total_needed as usize) > self.output_cap_splats && dst_offset > 0 {
                if dst_offset > prev_render_count {
                    return Err(WgpuError::InvalidInput(
                        "dst_offset exceeds previously written render count",
                    ));
                }
                Some(self.render_buf.clone())
            } else {
                None
            };
        self.ensure_capacity(device, total_needed as usize, expected_words)?;
        self.last_count = count;

        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_raw_planes_into_words(raw, pixels, &mut scratch);

        let unpredict_params = AtlasUnpredictParams {
            atlas_width: raw.header.atlas_width,
            atlas_height: raw.header.atlas_height,
            plane_stride_words: raw_stride,
            flags: u32::from(raw.header.flags),
            pred_lo,
            pred_hi,
            _pad0: 0,
            _pad1: 0,
        };
        let unpack_words = count.div_ceil(4);
        let (unpack_wg_x, unpack_wg_y, unpack_row_stride) = compute_dispatch_grid(unpack_words);
        let unpack_params = AtlasUnpackParams {
            splat_count: count,
            plane_stride_words: raw_stride,
            flags: u32::from(raw.header.flags),
            pos_bits: u32::from(raw.header.pos_bits),
            dispatch_row_stride: unpack_row_stride,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (dq_x, dq_y, dq_row) = compute_dispatch_grid(count);
        let dq_params = build_dequant_params(&raw.header, dq_row, dst_offset);

        queue.write_buffer(
            &self.unpredict_params_buf,
            0,
            bytemuck::bytes_of(&unpredict_params),
        );
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&unpack_params));
        queue.write_buffer(&self.dequant_params_buf, 0, bytemuck::bytes_of(&dq_params));
        queue.write_buffer(
            &self.raw_planes_buf,
            0,
            bytemuck::cast_slice(&scratch[..expected_words]),
        );
        self.plane_scratch = scratch;

        let job_count: u32 = if raw.header.compact_rot() { 13 } else { 14 };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-layer-append-encoder"),
        });

        if let Some(old_buf) = preserved_old_render {
            let preserve_bytes =
                checked_buf_bytes(dst_offset as usize, size_of::<RenderGaussian>())?;
            encoder.copy_buffer_to_buffer(&old_buf, 0, &self.render_buf, 0, preserve_bytes);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-layer-unpredict"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.unpredict_pipeline);
            pass.set_bind_group(0, &self.unpredict_bg, &[]);
            pass.dispatch_workgroups(job_count, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-layer-unpack"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(unpack_wg_x, unpack_wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-layer-dequant"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dequant_pipeline);
            pass.set_bind_group(0, &self.dequant_bg, &[]);
            pass.dispatch_workgroups(dq_x, dq_y, 1);
        }

        let _ = queue.submit(std::iter::once(encoder.finish()));
        self.render_count = if dst_offset == 0 {
            count
        } else {
            prev_render_count.max(total_needed)
        };
        Ok(&self.render_buf)
    }

    /// Synchronously read back `count` [`RenderGaussian`] records from [`Self::render_buffer`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_render_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        count: u32,
    ) -> Result<Vec<RenderGaussian>, WgpuError> {
        self.validate_device(device)?;
        if count > self.render_count || count as usize > self.output_cap_splats {
            return Err(WgpuError::InvalidInput(
                "readback count exceeds populated render_buffer count",
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count as usize, size_of::<RenderGaussian>())?;
        self.ensure_readback_bytes(device, byte_len);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-render-readback"),
        });
        let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
            "atlas readback staging buffer missing",
        ))?;
        encoder.copy_buffer_to_buffer(&self.render_buf, 0, rb, 0, byte_len);
        let sub = queue.submit(std::iter::once(encoder.finish()));
        self.readback_mapped_bytes(byte_len, Some(sub), |bytes| {
            let recs: &[RenderGaussian] = bytemuck::cast_slice(bytes);
            recs[..count as usize].to_vec()
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_mapped_bytes<T>(
        &mut self,
        byte_len: u64,
        sub: Option<wgpu::SubmissionIndex>,
        map_bytes: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, WgpuError> {
        let readback = self.readback_buf.take().ok_or(WgpuError::ReadbackFailed(
            "atlas readback staging buffer missing",
        ))?;

        let slice = readback.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        if let Some(sub) = &sub {
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(sub.clone()));
        } else {
            self.device.poll(wgpu::Maintain::Wait);
        }
        let map_res = match rx.try_recv() {
            Ok(res) => Ok(res),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|_| WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
        };

        match map_res {
            Ok(Ok(())) => {
                struct UnmapGuard<'a> {
                    buf: &'a wgpu::Buffer,
                }
                impl Drop for UnmapGuard<'_> {
                    fn drop(&mut self) {
                        self.buf.unmap();
                    }
                }

                let out = {
                    let _unmap_guard = UnmapGuard { buf: &readback };
                    let data = slice.get_mapped_range();
                    let out = map_bytes(&data);
                    drop(data);
                    out
                };
                self.readback_buf = Some(readback);
                Ok(out)
            }
            Ok(Err(_)) => {
                drop(readback);
                self.readback_cap_bytes = 0;
                Err(WgpuError::ReadbackFailed("buffer map_async failed"))
            }
            Err(e) => {
                drop(readback);
                self.readback_cap_bytes = 0;
                Err(e)
            }
        }
    }

    /// Unpack decoded `WSA1` planes on the GPU and synchronously read back the
    /// `splat_count * 4` packed `u32` words (`array<vec4<u32>>`) into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_to_u32_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<Vec<u32>, WgpuError> {
        let sub = self.submit_decoded_planes(device, queue, planes, true)?;
        let count = planes.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, size_of::<GpuPackedSplat>())?;
        self.readback_mapped_bytes(byte_len, sub, |bytes| {
            let words: &[u32] = bytemuck::cast_slice(bytes);
            words[..count * 4].to_vec()
        })
    }

    /// Unpack decoded `WSA1` planes on the GPU and synchronously read back
    /// `splat_count` [`GpuPackedSplat`] records directly from mapped staging memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<Vec<GpuPackedSplat>, WgpuError> {
        let sub = self.submit_decoded_planes(device, queue, planes, true)?;
        let count = planes.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, size_of::<GpuPackedSplat>())?;
        self.readback_mapped_bytes(byte_len, sub, |bytes| {
            let words: &[u32] = bytemuck::cast_slice(bytes);
            let mut out = Vec::with_capacity(count);
            for c in words[..count * 4].chunks_exact(4) {
                out.push(GpuPackedSplat {
                    words: [c[0], c[1], c[2], c[3]],
                });
            }
            out
        })
    }

    /// Execute GPU 2D unpredict + unpack on raw post-entropy planes and read back the
    /// `4 * splat_count` packed `u32` words into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_raw_to_u32_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &DecodedRawAtlasPlanes,
    ) -> Result<Vec<u32>, WgpuError> {
        let pixels = validate_raw_planes(raw)?;
        let predictors = raw.gpu_plane_predictors();
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_raw_planes_into_words(raw, pixels, &mut scratch);
        let sub = self.submit_raw_pipeline(
            device,
            queue,
            &raw.header,
            &predictors,
            &scratch,
            false,
            false,
            true,
        );
        self.plane_scratch = scratch;
        let sub = sub?;
        let count = raw.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, size_of::<GpuPackedSplat>())?;
        self.readback_mapped_bytes(byte_len, sub, |bytes| {
            let words: &[u32] = bytemuck::cast_slice(bytes);
            words[..count * 4].to_vec()
        })
    }

    /// Dequantize the packed splats currently in [`Self::output_buffer`] on the GPU and
    /// read back `header.splat_count` [`RenderGaussian`] records into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn dequantize_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
    ) -> Result<Vec<RenderGaussian>, WgpuError> {
        let sub = self.submit_dequant_only(device, queue, header, true)?;
        let count = header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, size_of::<RenderGaussian>())?;
        self.readback_mapped_bytes(byte_len, sub, |bytes| {
            let recs: &[RenderGaussian] = bytemuck::cast_slice(bytes);
            recs[..count].to_vec()
        })
    }

    /// Execute the full GPU decode pipeline (`atlas_unpredict` -> `atlas_unpack` ->
    /// `atlas_dequant`) on raw post-entropy planes and read back `splat_count`
    /// [`RenderGaussian`] records into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_and_dequantize_raw_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &DecodedRawAtlasPlanes,
    ) -> Result<Vec<RenderGaussian>, WgpuError> {
        let pixels = validate_raw_planes(raw)?;
        let predictors = raw.gpu_plane_predictors();
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_raw_planes_into_words(raw, pixels, &mut scratch);
        let sub = self.submit_raw_pipeline(
            device,
            queue,
            &raw.header,
            &predictors,
            &scratch,
            true,
            true,
            false,
        );
        self.plane_scratch = scratch;
        let sub = sub?;
        let count = raw.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, size_of::<RenderGaussian>())?;
        self.readback_mapped_bytes(byte_len, sub, |bytes| {
            let recs: &[RenderGaussian] = bytemuck::cast_slice(bytes);
            recs[..count].to_vec()
        })
    }

    /// GPU-resident packed output buffer (`array<vec4<u32>>`, 16 bytes per splat).
    #[inline]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buf
    }

    /// GPU-resident render-ready dequantized output buffer (`array<RenderGaussian>`, 64 bytes/splat).
    #[inline]
    pub fn render_buffer(&self) -> &wgpu::Buffer {
        &self.render_buf
    }

    /// Number of valid packed splat records written by the most recent unpack call.
    #[inline]
    pub fn last_count(&self) -> u32 {
        self.last_count
    }

    /// Number of valid [`RenderGaussian`] records currently populated in [`Self::render_buffer`].
    #[inline]
    pub fn render_count(&self) -> u32 {
        self.render_count
    }

    /// Current allocated output splat capacity before GPU buffer growth is required.
    #[inline]
    pub fn capacity_splats(&self) -> usize {
        self.output_cap_splats
    }

    /// Monotonic counter incremented only when GPU storage buffers grow and bind groups
    /// are rebuilt (`0` after construction; stays constant across repeated calls at `<= capacity`).
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_windsplat_core::atlas::FLAG_COMPACT_ROT_8BIT;

    fn dummy_header(splat_count: u32, pos_bits: u8, compact_rot: bool) -> AtlasHeader {
        AtlasHeader {
            version: 1,
            flags: if compact_rot {
                FLAG_COMPACT_ROT_8BIT
            } else {
                0
            },
            pos_bits,
            splat_count,
            atlas_width: 16,
            atlas_height: 16,
            pos_min_m: [-1.0; 3],
            pos_max_m: [1.0; 3],
            scale_log_min: -6.0,
            scale_log_max: 0.0,
            sh_min: -1.0,
            sh_max: 1.0,
            opacity_min: -4.0,
            opacity_max: 4.0,
            header_crc32: 0,
        }
    }

    #[test]
    fn dispatch_grid_covers_small_and_large_counts_within_webgpu_limits() {
        for count in [
            1u32, 2, 3, 4, 5, 255, 256, 257, 100_000, 16_776_960, 67_107_840, 67_107_841,
            80_000_000,
        ] {
            let word_count = count.div_ceil(4);
            let (wg_x, wg_y, row_stride) = compute_dispatch_grid(word_count);
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_x));
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_y));
            assert_eq!(row_stride, wg_x * ATLAS_WG_SIZE);
            assert!(
                u64::from(wg_x) * u64::from(wg_y) * u64::from(ATLAS_WG_SIZE)
                    >= u64::from(word_count)
            );
            assert!(
                u64::from(wg_x) * u64::from(wg_y) * u64::from(ATLAS_WG_SIZE) * 4
                    >= u64::from(count)
            );
        }
    }

    #[test]
    fn expected_plane_words_validates_pos_bits_and_max_records() {
        let (words_full, stride) = expected_gpu_plane_words(&dummy_header(13, 16, false)).unwrap();
        assert_eq!(stride, 4);
        assert_eq!(words_full, 17 * 4);

        let (words_compact, stride_c) =
            expected_gpu_plane_words(&dummy_header(13, 12, true)).unwrap();
        assert_eq!(stride_c, 4);
        assert_eq!(words_compact, 16 * 4);

        assert!(expected_gpu_plane_words(&dummy_header(10, 11, false)).is_err());
        assert!(expected_gpu_plane_words(&dummy_header(10, 17, false)).is_err());
        assert!(expected_gpu_plane_words(&dummy_header(MAX_RECORDS + 1, 16, false)).is_err());
    }

    #[test]
    fn pack_predictor_words_roundtrips_and_rejects_invalid_ids() {
        let mut preds = [0u32; 17];
        for (i, p) in preds.iter_mut().enumerate() {
            *p = (i as u32) % 4;
        }
        let (lo, hi) = pack_predictor_words(&preds).unwrap();
        for (i, &p) in preds.iter().take(16).enumerate() {
            assert_eq!((lo >> (i * 2)) & 3, p);
        }
        assert_eq!(hi & 3, preds[16]);

        preds[5] = 4;
        assert!(pack_predictor_words(&preds).is_err());
    }
}
