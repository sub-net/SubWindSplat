//! Stage 3: Collision-free 2D attribute atlas packing, quantization, adaptive 2D spatial
//! prediction, Zstd/rANS plane compression (parallelized across planes under `rayon`), and
//! bit-exact GPU `vec4<u32>` splat packing.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[cfg(all(feature = "rayon", feature = "ruzstd"))]
use crate::codec::RuzstdDecoder;
#[cfg(all(feature = "rayon", feature = "zstd"))]
use crate::codec::ZstdCodec;
use crate::codec::{FrameDecoder, FrameEncoder};
use crate::error::{check, Error, Result};
use crate::rans;

use super::math::{fast_inv_sqrt_f32, fast_sqrt_f32, ln_f32};
use super::simd;
use super::wire::{
    parse_atlas_container, AtlasHeader, AtlasPredictor, PlaneCodec, PlaneId, PlaneTableEntry,
    ATLAS_HEADER_SIZE, ATLAS_VERSION, FLAG_COMPACT_ROT_8BIT, FLAG_HAS_SH1, FLAG_RANS_PLANES,
    FLAG_ZSTD_PLANES, MAX_ATLAS_DIM, MAX_ATLAS_PIXELS, PLANE_ENTRY_SIZE,
};
use super::{AtlasInfo, AtlasOptions, DecodedAtlas, Gaussian3D};
use crate::wire::MAX_RECORDS;

/// Minimum pixel count before fanning plane codecs across `rayon` threads.
#[cfg(feature = "rayon")]
const PARALLEL_PLANE_MIN_PIXELS: usize = 2048;

#[cfg(all(feature = "rayon", feature = "zstd"))]
std::thread_local! {
    static TLS_ZSTD_CODEC: core::cell::RefCell<Option<ZstdCodec>> = const { core::cell::RefCell::new(None) };
}

#[cfg(all(feature = "rayon", feature = "ruzstd"))]
std::thread_local! {
    static TLS_RUZSTD_DECODER: core::cell::RefCell<Option<RuzstdDecoder>> = const { core::cell::RefCell::new(None) };
}

#[cfg(all(feature = "rayon", feature = "zstd"))]
fn with_tls_zstd<T>(f: impl FnOnce(&mut ZstdCodec) -> Result<T>) -> Result<T> {
    TLS_ZSTD_CODEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(ZstdCodec::new()?);
        }
        f(slot.as_mut().expect("just initialized"))
    })
}

#[cfg(all(feature = "rayon", feature = "ruzstd"))]
fn with_tls_ruzstd<T>(f: impl FnOnce(&mut RuzstdDecoder) -> Result<T>) -> Result<T> {
    TLS_RUZSTD_DECODER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(RuzstdDecoder::new());
        }
        f(slot.as_mut().expect("just initialized"))
    })
}

/// GPU plane index constants for [`DecodedAtlasPlanes::to_gpu_plane_words`] and `atlas_unpack.wgsl`.
pub const GPU_PLANE_POS_X_HI: usize = 0;
pub const GPU_PLANE_POS_X_LO: usize = 1;
pub const GPU_PLANE_POS_Y_HI: usize = 2;
pub const GPU_PLANE_POS_Y_LO: usize = 3;
pub const GPU_PLANE_POS_Z_HI: usize = 4;
pub const GPU_PLANE_POS_Z_LO: usize = 5;
pub const GPU_PLANE_SCALE_X: usize = 6;
pub const GPU_PLANE_SCALE_Y: usize = 7;
pub const GPU_PLANE_SCALE_Z: usize = 8;
pub const GPU_PLANE_ROT_0: usize = 9;
pub const GPU_PLANE_ROT_1: usize = 10;
pub const GPU_PLANE_ROT_2: usize = 11;
pub const GPU_PLANE_OPACITY: usize = 12;
pub const GPU_PLANE_SH_DC_R: usize = 13;
pub const GPU_PLANE_SH_DC_G: usize = 14;
pub const GPU_PLANE_SH_DC_B: usize = 15;
/// Present only when `!header.compact_rot()`.
pub const GPU_PLANE_ROT_3: usize = 16;

/// Compact 16-byte (`4 x u32` / WGSL `vec4<u32>`) GPU-resident splat layout produced
/// identically by CPU [`DecodedAtlasPlanes::pack_gpu_splats`] and `atlas_unpack.wgsl`.
///
/// Word bit layout (little-endian):
/// - `words[0]`: `pos_x_u16 | (pos_y_u16 << 16)` (16-bit normalized in `[pos_min_m, pos_max_m]`)
/// - `words[1]`: `pos_z_u16 | (scale_x_u8 << 16) | (scale_y_u8 << 24)`
/// - `words[2]`: `scale_z_u8 | (rot_packed_24 << 8)`
///   where `rot_packed_24 = largest_idx_2b | (c0_7b << 2) | (c1_7b << 9) | (c2_7b << 16)`
/// - `words[3]`: `sh_dc_r_u8 | (sh_dc_g_u8 << 8) | (sh_dc_b_u8 << 16) | (opacity_u8 << 24)`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPackedSplat {
    pub words: [u32; 4],
}

impl GpuPackedSplat {
    /// Dequantize this packed GPU splat back into a right-handed metric [`Gaussian3D`]
    /// using the bounding intervals stored in `header`.
    pub fn unpack(&self, header: &AtlasHeader) -> Gaussian3D {
        let w0 = self.words[0];
        let w1 = self.words[1];
        let w2 = self.words[2];
        let w3 = self.words[3];

        let px = (w0 & 0xffff) as u16;
        let py = ((w0 >> 16) & 0xffff) as u16;
        let pz = (w1 & 0xffff) as u16;
        let sx = ((w1 >> 16) & 0xff) as u8;
        let sy = ((w1 >> 24) & 0xff) as u8;
        let sz = (w2 & 0xff) as u8;

        let rot24 = w2 >> 8;
        let largest_idx = (rot24 & 3) as usize;
        let c0_7 = ((rot24 >> 2) & 0x7f) as u8;
        let c1_7 = ((rot24 >> 9) & 0x7f) as u8;
        let c2_7 = ((rot24 >> 16) & 0x7f) as u8;

        let dc_r = (w3 & 0xff) as u8;
        let dc_g = ((w3 >> 8) & 0xff) as u8;
        let dc_b = ((w3 >> 16) & 0xff) as u8;
        let op = ((w3 >> 24) & 0xff) as u8;

        let pos = [
            dequantize_u16(px, header.pos_min_m[0], header.pos_max_m[0], 65535),
            dequantize_u16(py, header.pos_min_m[1], header.pos_max_m[1], 65535),
            dequantize_u16(pz, header.pos_min_m[2], header.pos_max_m[2], 65535),
        ];
        let scale = [
            dequantize_u8(sx, header.scale_log_min, header.scale_log_max),
            dequantize_u8(sy, header.scale_log_min, header.scale_log_max),
            dequantize_u8(sz, header.scale_log_min, header.scale_log_max),
        ];
        let rot = unpack_quat_7bit(largest_idx, c0_7, c1_7, c2_7);
        let sh_dc = [
            dequantize_u8(dc_r, header.sh_min, header.sh_max),
            dequantize_u8(dc_g, header.sh_min, header.sh_max),
            dequantize_u8(dc_b, header.sh_min, header.sh_max),
        ];
        let opacity = dequantize_u8(op, header.opacity_min, header.opacity_max);

        Gaussian3D {
            pos,
            scale,
            rot,
            opacity,
            sh_dc,
            sh_rest: None,
        }
    }
}

/// Decoded (decompressed + 2D-unpredicted) quantized 2D attribute planes from a `WSA1` container.
///
/// Every present plane has length `header.atlas_width * header.atlas_height` bytes in row-major
/// order (`slot = row * width + col`, valid splats in `0..header.splat_count`).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAtlasPlanes {
    pub header: AtlasHeader,
    pub pos_x_hi: Vec<u8>,
    pub pos_x_lo: Vec<u8>,
    pub pos_y_hi: Vec<u8>,
    pub pos_y_lo: Vec<u8>,
    pub pos_z_hi: Vec<u8>,
    pub pos_z_lo: Vec<u8>,
    pub scale_x: Vec<u8>,
    pub scale_y: Vec<u8>,
    pub scale_z: Vec<u8>,
    pub rot_0: Vec<u8>,
    pub rot_1: Vec<u8>,
    pub rot_2: Vec<u8>,
    /// Present (`Some`) iff `!header.compact_rot()`.
    pub rot_3: Option<Vec<u8>>,
    pub opacity: Vec<u8>,
    pub sh_dc_r: Vec<u8>,
    pub sh_dc_g: Vec<u8>,
    pub sh_dc_b: Vec<u8>,
    /// Present (`Some`, 9 planes) iff `header.has_sh1()`.
    pub sh1: Option<[Vec<u8>; 9]>,
}

impl DecodedAtlasPlanes {
    /// Number of planes packed into the flat GPU input buffer (`16` compact rot, `17` full rot).
    #[inline]
    pub const fn gpu_plane_count(&self) -> usize {
        if self.header.compact_rot() {
            16
        } else {
            17
        }
    }

    /// Stride in `u32` words per plane in [`Self::to_gpu_plane_words`] (`ceil(splat_count / 4)`).
    #[inline]
    pub const fn gpu_plane_stride_words(&self) -> u32 {
        self.header.splat_count.div_ceil(4)
    }

    /// Pack the decoded quantized attribute planes into a single contiguous little-endian
    /// `Vec<u32>` storage buffer matching `atlas_unpack.wgsl` (`GPU_PLANE_*` ordering).
    pub fn to_gpu_plane_words(&self) -> Vec<u32> {
        let n = self.header.splat_count as usize;
        let stride = self.gpu_plane_stride_words() as usize;
        let plane_count = self.gpu_plane_count();
        let mut out = vec![0u32; plane_count * stride];

        let mut pack_one = |plane_idx: usize, src: &[u8]| {
            let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
            let src_n = &src[..n];
            let chunks = src_n.chunks_exact(4);
            let rem = chunks.remainder();
            for (slot, chunk) in dst.iter_mut().zip(chunks) {
                *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            if !rem.is_empty() {
                let mut bytes = [0u8; 4];
                bytes[..rem.len()].copy_from_slice(rem);
                dst[n / 4] = u32::from_le_bytes(bytes);
            }
        };

        pack_one(GPU_PLANE_POS_X_HI, &self.pos_x_hi);
        pack_one(GPU_PLANE_POS_X_LO, &self.pos_x_lo);
        pack_one(GPU_PLANE_POS_Y_HI, &self.pos_y_hi);
        pack_one(GPU_PLANE_POS_Y_LO, &self.pos_y_lo);
        pack_one(GPU_PLANE_POS_Z_HI, &self.pos_z_hi);
        pack_one(GPU_PLANE_POS_Z_LO, &self.pos_z_lo);
        pack_one(GPU_PLANE_SCALE_X, &self.scale_x);
        pack_one(GPU_PLANE_SCALE_Y, &self.scale_y);
        pack_one(GPU_PLANE_SCALE_Z, &self.scale_z);
        pack_one(GPU_PLANE_ROT_0, &self.rot_0);
        pack_one(GPU_PLANE_ROT_1, &self.rot_1);
        pack_one(GPU_PLANE_ROT_2, &self.rot_2);
        pack_one(GPU_PLANE_OPACITY, &self.opacity);
        pack_one(GPU_PLANE_SH_DC_R, &self.sh_dc_r);
        pack_one(GPU_PLANE_SH_DC_G, &self.sh_dc_g);
        pack_one(GPU_PLANE_SH_DC_B, &self.sh_dc_b);
        if let Some(ref rot3) = self.rot_3 {
            pack_one(GPU_PLANE_ROT_3, rot3);
        }
        out
    }

    /// Pack decoded quantized planes into `splat_count` [`GpuPackedSplat`] records
    /// using the exact integer bit-packing performed by `atlas_unpack.wgsl`.
    pub fn pack_gpu_splats(&self) -> Vec<GpuPackedSplat> {
        let n = self.header.splat_count as usize;
        let pos_bits = u32::from(self.header.pos_bits);
        let qmax = (1u32 << pos_bits) - 1;
        let half = qmax >> 1;
        let px_hi = &self.pos_x_hi[..n];
        let px_lo = &self.pos_x_lo[..n];
        let py_hi = &self.pos_y_hi[..n];
        let py_lo = &self.pos_y_lo[..n];
        let pz_hi = &self.pos_z_hi[..n];
        let pz_lo = &self.pos_z_lo[..n];
        let sx = &self.scale_x[..n];
        let sy = &self.scale_y[..n];
        let sz = &self.scale_z[..n];
        let r0 = &self.rot_0[..n];
        let r1 = &self.rot_1[..n];
        let r2 = &self.rot_2[..n];
        let op = &self.opacity[..n];
        let dc_r = &self.sh_dc_r[..n];
        let dc_g = &self.sh_dc_g[..n];
        let dc_b = &self.sh_dc_b[..n];

        let mut out = Vec::with_capacity(n);
        if self.header.compact_rot() {
            if pos_bits == 16 {
                for i in 0..n {
                    let px16 = (u32::from(px_hi[i]) << 8) | u32::from(px_lo[i]);
                    let py16 = (u32::from(py_hi[i]) << 8) | u32::from(py_lo[i]);
                    let pz16 = (u32::from(pz_hi[i]) << 8) | u32::from(pz_lo[i]);
                    let b0 = u32::from(r0[i]);
                    let b1 = u32::from(r1[i]);
                    let b2 = u32::from(r2[i]);
                    let rot24 = (b0 & 1)
                        | ((b1 & 1) << 1)
                        | ((b0 >> 1) << 2)
                        | ((b1 >> 1) << 9)
                        | ((b2 & 0x7f) << 16);
                    out.push(GpuPackedSplat {
                        words: [
                            px16 | (py16 << 16),
                            pz16 | (u32::from(sx[i]) << 16) | (u32::from(sy[i]) << 24),
                            u32::from(sz[i]) | (rot24 << 8),
                            u32::from(dc_r[i])
                                | (u32::from(dc_g[i]) << 8)
                                | (u32::from(dc_b[i]) << 16)
                                | (u32::from(op[i]) << 24),
                        ],
                    });
                }
            } else {
                for i in 0..n {
                    let px16 =
                        (((u32::from(px_hi[i]) << 8) | u32::from(px_lo[i])) * 65535 + half) / qmax;
                    let py16 =
                        (((u32::from(py_hi[i]) << 8) | u32::from(py_lo[i])) * 65535 + half) / qmax;
                    let pz16 =
                        (((u32::from(pz_hi[i]) << 8) | u32::from(pz_lo[i])) * 65535 + half) / qmax;
                    let b0 = u32::from(r0[i]);
                    let b1 = u32::from(r1[i]);
                    let b2 = u32::from(r2[i]);
                    let rot24 = (b0 & 1)
                        | ((b1 & 1) << 1)
                        | ((b0 >> 1) << 2)
                        | ((b1 >> 1) << 9)
                        | ((b2 & 0x7f) << 16);
                    out.push(GpuPackedSplat {
                        words: [
                            px16 | (py16 << 16),
                            pz16 | (u32::from(sx[i]) << 16) | (u32::from(sy[i]) << 24),
                            u32::from(sz[i]) | (rot24 << 8),
                            u32::from(dc_r[i])
                                | (u32::from(dc_g[i]) << 8)
                                | (u32::from(dc_b[i]) << 16)
                                | (u32::from(op[i]) << 24),
                        ],
                    });
                }
            }
        } else {
            let r3 = self.rot_3.as_deref().map(|p| &p[..n]);
            for i in 0..n {
                let px_raw = (u32::from(px_hi[i]) << 8) | u32::from(px_lo[i]);
                let py_raw = (u32::from(py_hi[i]) << 8) | u32::from(py_lo[i]);
                let pz_raw = (u32::from(pz_hi[i]) << 8) | u32::from(pz_lo[i]);
                let (px16, py16, pz16) = if pos_bits == 16 {
                    (px_raw, py_raw, pz_raw)
                } else {
                    (
                        (px_raw * 65535 + half) / qmax,
                        (py_raw * 65535 + half) / qmax,
                        (pz_raw * 65535 + half) / qmax,
                    )
                };
                let b0 = u32::from(r0[i]);
                let b1 = u32::from(r1[i]);
                let b2 = u32::from(r2[i]);
                let b3 = u32::from(r3.map_or(0, |p| p[i]));
                let k = b3 & 3;
                let u0 = (b0 << 2) | ((b3 >> 2) & 3);
                let u1 = (b1 << 2) | ((b3 >> 4) & 3);
                let u2 = (b2 << 2) | ((b3 >> 6) & 3);
                let c0 = (u0 * 127 + 511) / 1023;
                let c1 = (u1 * 127 + 511) / 1023;
                let c2 = (u2 * 127 + 511) / 1023;
                let rot24 = k | (c0 << 2) | (c1 << 9) | (c2 << 16);
                out.push(GpuPackedSplat {
                    words: [
                        px16 | (py16 << 16),
                        pz16 | (u32::from(sx[i]) << 16) | (u32::from(sy[i]) << 24),
                        u32::from(sz[i]) | (rot24 << 8),
                        u32::from(dc_r[i])
                            | (u32::from(dc_g[i]) << 8)
                            | (u32::from(dc_b[i]) << 16)
                            | (u32::from(op[i]) << 24),
                    ],
                });
            }
        }
        out
    }

    /// Flat `4 * splat_count` `u32` words matching [`Self::pack_gpu_splats`] directly (zero
    /// intermediate `Vec<GpuPackedSplat>`).
    pub fn pack_gpu_splats_flat(&self) -> Vec<u32> {
        let packed = self.pack_gpu_splats();
        let mut flat = Vec::with_capacity(packed.len() * 4);
        for s in packed {
            flat.extend_from_slice(&s.words);
        }
        flat
    }

    /// Dequantize positions directly into a flat `3 * splat_count` `Vec<f32>` (`[x, y, z, ...]`)
    /// without allocating an intermediate `Vec<Gaussian3D>`.
    pub fn unpack_positions_f32(&self) -> Vec<f32> {
        let n = self.header.splat_count as usize;
        let h = &self.header;
        let inv_q = 1.0 / (((1u32 << h.pos_bits) - 1) as f32);
        let sx = (h.pos_max_m[0] - h.pos_min_m[0]) * inv_q;
        let sy = (h.pos_max_m[1] - h.pos_min_m[1]) * inv_q;
        let sz = (h.pos_max_m[2] - h.pos_min_m[2]) * inv_q;
        let ox = h.pos_min_m[0];
        let oy = h.pos_min_m[1];
        let oz = h.pos_min_m[2];

        let px_hi = &self.pos_x_hi[..n];
        let px_lo = &self.pos_x_lo[..n];
        let py_hi = &self.pos_y_hi[..n];
        let py_lo = &self.pos_y_lo[..n];
        let pz_hi = &self.pos_z_hi[..n];
        let pz_lo = &self.pos_z_lo[..n];

        let mut out = Vec::with_capacity(n * 3);
        for i in 0..n {
            let qx = f32::from((u16::from(px_hi[i]) << 8) | u16::from(px_lo[i]));
            let qy = f32::from((u16::from(py_hi[i]) << 8) | u16::from(py_lo[i]));
            let qz = f32::from((u16::from(pz_hi[i]) << 8) | u16::from(pz_lo[i]));
            out.push(ox + qx * sx);
            out.push(oy + qy * sy);
            out.push(oz + qz * sz);
        }
        out
    }

    /// Dequantize SH0 attributes directly into a flat `14 * splat_count` `Vec<f32>`:
    /// `[px, py, pz, sx, sy, sz, rw, rx, ry, rz, opacity, dc_r, dc_g, dc_b]` per splat,
    /// avoiding an intermediate `Vec<Gaussian3D>` allocation.
    pub fn unpack_attributes_f32(&self) -> Vec<f32> {
        let n = self.header.splat_count as usize;
        let h = &self.header;
        let inv_q = 1.0 / (((1u32 << h.pos_bits) - 1) as f32);
        let pos_step = [
            (h.pos_max_m[0] - h.pos_min_m[0]) * inv_q,
            (h.pos_max_m[1] - h.pos_min_m[1]) * inv_q,
            (h.pos_max_m[2] - h.pos_min_m[2]) * inv_q,
        ];
        let scale_step = (h.scale_log_max - h.scale_log_min) * (1.0 / 255.0);
        let sh_step = (h.sh_max - h.sh_min) * (1.0 / 255.0);
        let op_step = (h.opacity_max - h.opacity_min) * (1.0 / 255.0);

        let px_hi = &self.pos_x_hi[..n];
        let px_lo = &self.pos_x_lo[..n];
        let py_hi = &self.pos_y_hi[..n];
        let py_lo = &self.pos_y_lo[..n];
        let pz_hi = &self.pos_z_hi[..n];
        let pz_lo = &self.pos_z_lo[..n];
        let sx = &self.scale_x[..n];
        let sy = &self.scale_y[..n];
        let sz = &self.scale_z[..n];
        let r0 = &self.rot_0[..n];
        let r1 = &self.rot_1[..n];
        let r2 = &self.rot_2[..n];
        let r3 = self.rot_3.as_deref().map(|p| &p[..n]);
        let op = &self.opacity[..n];
        let dc_r = &self.sh_dc_r[..n];
        let dc_g = &self.sh_dc_g[..n];
        let dc_b = &self.sh_dc_b[..n];
        let compact_rot = h.compact_rot();

        let mut out = Vec::with_capacity(n * 14);
        for i in 0..n {
            let qx = f32::from((u16::from(px_hi[i]) << 8) | u16::from(px_lo[i]));
            let qy = f32::from((u16::from(py_hi[i]) << 8) | u16::from(py_lo[i]));
            let qz = f32::from((u16::from(pz_hi[i]) << 8) | u16::from(pz_lo[i]));
            let rot = if compact_rot {
                let b0 = r0[i];
                let b1 = r1[i];
                let k = usize::from((b0 & 1) | ((b1 & 1) << 1));
                unpack_quat_7bit(k, b0 >> 1, b1 >> 1, r2[i] & 0x7f)
            } else {
                let b3 = r3.map_or(0, |p| p[i]);
                let k = usize::from(b3 & 3);
                let u0 = (u16::from(r0[i]) << 2) | u16::from((b3 >> 2) & 3);
                let u1 = (u16::from(r1[i]) << 2) | u16::from((b3 >> 4) & 3);
                let u2 = (u16::from(r2[i]) << 2) | u16::from((b3 >> 6) & 3);
                unpack_quat_10bit(k, u0, u1, u2)
            };
            out.extend_from_slice(&[
                h.pos_min_m[0] + qx * pos_step[0],
                h.pos_min_m[1] + qy * pos_step[1],
                h.pos_min_m[2] + qz * pos_step[2],
                h.scale_log_min + f32::from(sx[i]) * scale_step,
                h.scale_log_min + f32::from(sy[i]) * scale_step,
                h.scale_log_min + f32::from(sz[i]) * scale_step,
                rot[0],
                rot[1],
                rot[2],
                rot[3],
                h.opacity_min + f32::from(op[i]) * op_step,
                h.sh_min + f32::from(dc_r[i]) * sh_step,
                h.sh_min + f32::from(dc_g[i]) * sh_step,
                h.sh_min + f32::from(dc_b[i]) * sh_step,
            ]);
        }
        out
    }

    /// Full-precision CPU dequantization of all decoded planes into [`Gaussian3D`] records
    /// (preserving 10-bit quaternion precision and optional degree-1 spherical harmonics).
    pub fn unpack_to_gaussians(&self) -> Vec<Gaussian3D> {
        let n = self.header.splat_count as usize;
        let h = &self.header;
        let inv_q = 1.0 / (((1u32 << h.pos_bits) - 1) as f32);
        let pos_step = [
            (h.pos_max_m[0] - h.pos_min_m[0]) * inv_q,
            (h.pos_max_m[1] - h.pos_min_m[1]) * inv_q,
            (h.pos_max_m[2] - h.pos_min_m[2]) * inv_q,
        ];
        let scale_step = (h.scale_log_max - h.scale_log_min) * (1.0 / 255.0);
        let sh_step = (h.sh_max - h.sh_min) * (1.0 / 255.0);
        let op_step = (h.opacity_max - h.opacity_min) * (1.0 / 255.0);

        let px_hi = &self.pos_x_hi[..n];
        let px_lo = &self.pos_x_lo[..n];
        let py_hi = &self.pos_y_hi[..n];
        let py_lo = &self.pos_y_lo[..n];
        let pz_hi = &self.pos_z_hi[..n];
        let pz_lo = &self.pos_z_lo[..n];
        let sx = &self.scale_x[..n];
        let sy = &self.scale_y[..n];
        let sz = &self.scale_z[..n];
        let r0 = &self.rot_0[..n];
        let r1 = &self.rot_1[..n];
        let r2 = &self.rot_2[..n];
        let r3 = self.rot_3.as_deref().map(|p| &p[..n]);
        let op = &self.opacity[..n];
        let dc_r = &self.sh_dc_r[..n];
        let dc_g = &self.sh_dc_g[..n];
        let dc_b = &self.sh_dc_b[..n];
        let compact_rot = h.compact_rot();
        let sh1_ref = self.sh1.as_ref();

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let qx = f32::from((u16::from(px_hi[i]) << 8) | u16::from(px_lo[i]));
            let qy = f32::from((u16::from(py_hi[i]) << 8) | u16::from(py_lo[i]));
            let qz = f32::from((u16::from(pz_hi[i]) << 8) | u16::from(pz_lo[i]));

            let pos = [
                h.pos_min_m[0] + qx * pos_step[0],
                h.pos_min_m[1] + qy * pos_step[1],
                h.pos_min_m[2] + qz * pos_step[2],
            ];
            let scale = [
                h.scale_log_min + f32::from(sx[i]) * scale_step,
                h.scale_log_min + f32::from(sy[i]) * scale_step,
                h.scale_log_min + f32::from(sz[i]) * scale_step,
            ];

            let b0 = r0[i];
            let b1 = r1[i];
            let b2 = r2[i];
            let rot = if compact_rot {
                let k = usize::from((b0 & 1) | ((b1 & 1) << 1));
                unpack_quat_7bit(k, b0 >> 1, b1 >> 1, b2 & 0x7f)
            } else {
                let b3 = r3.map_or(0, |p| p[i]);
                let k = usize::from(b3 & 3);
                let u0 = (u16::from(b0) << 2) | u16::from((b3 >> 2) & 3);
                let u1 = (u16::from(b1) << 2) | u16::from((b3 >> 4) & 3);
                let u2 = (u16::from(b2) << 2) | u16::from((b3 >> 6) & 3);
                unpack_quat_10bit(k, u0, u1, u2)
            };

            let opacity = h.opacity_min + f32::from(op[i]) * op_step;
            let sh_dc = [
                h.sh_min + f32::from(dc_r[i]) * sh_step,
                h.sh_min + f32::from(dc_g[i]) * sh_step,
                h.sh_min + f32::from(dc_b[i]) * sh_step,
            ];
            let sh_rest = sh1_ref.map(|planes| {
                let mut rest = [[0.0f32; 3]; 3];
                for c in 0..3 {
                    for ch in 0..3 {
                        rest[c][ch] = h.sh_min + f32::from(planes[c * 3 + ch][i]) * sh_step;
                    }
                }
                rest
            });

            out.push(Gaussian3D {
                pos,
                scale,
                rot,
                opacity,
                sh_dc,
                sh_rest,
            });
        }
        out
    }
}

#[inline(always)]
fn quantize_u16_scaled(val: f32, lo: f32, scale_qmax: f32, qmax: u32) -> u16 {
    if !val.is_finite() || scale_qmax == 0.0 {
        return 0;
    }
    let t = (val - lo) * scale_qmax;
    if t <= 0.0 {
        0
    } else {
        ((t + 0.5) as u32).min(qmax) as u16
    }
}

#[inline(always)]
fn dequantize_u16(q: u16, lo: f32, hi: f32, qmax: u32) -> f32 {
    if hi <= lo || qmax == 0 {
        return lo;
    }
    lo + (f32::from(q) / (qmax as f32)) * (hi - lo)
}

#[inline(always)]
fn quantize_u8_scaled(val: f32, lo: f32, scale_255: f32) -> u8 {
    if !val.is_finite() || scale_255 == 0.0 {
        return 0;
    }
    let t = (val - lo) * scale_255;
    if t <= 0.0 {
        0
    } else {
        ((t + 0.5) as u32).min(255) as u8
    }
}

#[inline(always)]
fn dequantize_u8(q: u8, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return lo;
    }
    lo + (f32::from(q) * (1.0 / 255.0)) * (hi - lo)
}

/// Normalize a quaternion `(w, x, y, z)` and canonicalize `w >= 0.0`.
#[inline(always)]
pub(crate) fn canonicalize_quat(q: [f32; 4]) -> [f32; 4] {
    let c = [
        if q[0].is_finite() { q[0] } else { 0.0 },
        if q[1].is_finite() { q[1] } else { 0.0 },
        if q[2].is_finite() { q[2] } else { 0.0 },
        if q[3].is_finite() { q[3] } else { 0.0 },
    ];
    let n2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
    if n2 < 1e-24 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = fast_inv_sqrt_f32(n2);
    let sign = if c[0] < 0.0 { -inv } else { inv };
    [c[0] * sign, c[1] * sign, c[2] * sign, c[3] * sign]
}

#[inline(always)]
fn smallest_three_components(q: [f32; 4]) -> (usize, [f32; 3]) {
    let mut qn = canonicalize_quat(q);
    let mut k = 0usize;
    let mut best = qn[0].abs();
    for (i, &v) in qn.iter().enumerate().skip(1) {
        let a = v.abs();
        if a > best {
            best = a;
            k = i;
        }
    }
    if qn[k] < 0.0 {
        for v in &mut qn {
            *v = -*v;
        }
    }
    let comps = match k {
        0 => [qn[1], qn[2], qn[3]],
        1 => [qn[0], qn[2], qn[3]],
        2 => [qn[0], qn[1], qn[3]],
        _ => [qn[0], qn[1], qn[2]],
    };
    (k, comps)
}

#[inline(always)]
fn pack_quat_10bit(q: [f32; 4]) -> (u8, u8, u8, u8) {
    const SCALE_10: f32 = 0.5 * SQRT_2 * 1023.0;
    const BIAS_10: f32 = 511.5;
    let (k, c) = smallest_three_components(q);
    let u0 = ((c[0] * SCALE_10 + BIAS_10).clamp(0.0, 1023.0) + 0.5) as u16;
    let u1 = ((c[1] * SCALE_10 + BIAS_10).clamp(0.0, 1023.0) + 0.5) as u16;
    let u2 = ((c[2] * SCALE_10 + BIAS_10).clamp(0.0, 1023.0) + 0.5) as u16;
    let u0 = u0.min(1023);
    let u1 = u1.min(1023);
    let u2 = u2.min(1023);
    let r0 = (u0 >> 2) as u8;
    let r1 = (u1 >> 2) as u8;
    let r2 = (u2 >> 2) as u8;
    let r3 =
        (k as u8) | (((u0 & 3) as u8) << 2) | (((u1 & 3) as u8) << 4) | (((u2 & 3) as u8) << 6);
    (r0, r1, r2, r3)
}

#[inline(always)]
fn unpack_quat_10bit(k: usize, u0: u16, u1: u16, u2: u16) -> [f32; 4] {
    const STEP_10: f32 = (2.0 / 1023.0) * FRAC_1_SQRT_2;
    let c = [
        f32::from(u0) * STEP_10 - FRAC_1_SQRT_2,
        f32::from(u1) * STEP_10 - FRAC_1_SQRT_2,
        f32::from(u2) * STEP_10 - FRAC_1_SQRT_2,
    ];
    reassemble_quat(k, c)
}

#[inline(always)]
fn pack_quat_7bit(q: [f32; 4]) -> (u8, u8, u8) {
    const SCALE_7: f32 = 0.5 * SQRT_2 * 127.0;
    const BIAS_7: f32 = 63.5;
    let (k, c) = smallest_three_components(q);
    let u0 = (((c[0] * SCALE_7 + BIAS_7).clamp(0.0, 127.0) + 0.5) as u8).min(127);
    let u1 = (((c[1] * SCALE_7 + BIAS_7).clamp(0.0, 127.0) + 0.5) as u8).min(127);
    let u2 = (((c[2] * SCALE_7 + BIAS_7).clamp(0.0, 127.0) + 0.5) as u8).min(127);
    let r0 = (u0 << 1) | ((k as u8) & 1);
    let r1 = (u1 << 1) | (((k as u8) >> 1) & 1);
    let r2 = u2;
    (r0, r1, r2)
}

#[inline(always)]
fn unpack_quat_7bit(k: usize, u0: u8, u1: u8, u2: u8) -> [f32; 4] {
    const STEP_7: f32 = (2.0 / 127.0) * FRAC_1_SQRT_2;
    let c = [
        f32::from(u0) * STEP_7 - FRAC_1_SQRT_2,
        f32::from(u1) * STEP_7 - FRAC_1_SQRT_2,
        f32::from(u2) * STEP_7 - FRAC_1_SQRT_2,
    ];
    reassemble_quat(k, c)
}

#[inline(always)]
fn reassemble_quat(k: usize, c: [f32; 3]) -> [f32; 4] {
    let largest = fast_sqrt_f32((1.0 - (c[0] * c[0] + c[1] * c[1] + c[2] * c[2])).max(0.0));
    let q = match k {
        0 => [largest, c[0], c[1], c[2]],
        1 => [c[0], largest, c[1], c[2]],
        2 => [c[0], c[1], largest, c[2]],
        _ => [c[0], c[1], c[2], largest],
    };
    canonicalize_quat(q)
}

// --- Optimized branchless slice-based 2D spatial predictors (8-bit and 16-bit) ---

#[inline(always)]
fn med_pred(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    // Equivalent to: if c >= hi { lo } else if c <= lo { hi } else { a + b - c }
    (a + b - c).clamp(lo, hi)
}

#[inline(always)]
fn paeth_pred(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Fast order-0 Shannon entropy proxy (in nats) over a 256-bin histogram.
fn histogram_entropy_cost(hist: &[u32; 256], total: u32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let ln_total = ln_f32(total as f32);
    let mut bits = 0.0f32;
    for &c in hist {
        if c != 0 {
            let cf = c as f32;
            bits += cf * (ln_total - ln_f32(cf));
        }
    }
    bits
}

/// Select the lowest-entropy predictor (`Raw`, `LeftDelta`, `Med2d`) for an 8-bit 2D plane
/// in a single strided sample pass (with a small 1.5% preference for `Raw` so decode skips
/// sequential 2D unprediction when spatial correlation is negligible).
fn choose_predictor_u8(src: &[u8], w: usize, h: usize) -> AtlasPredictor {
    if w == 0 || h == 0 {
        return AtlasPredictor::Raw;
    }
    let row_step = if h >= 32 { 4 } else { 1 };
    let mut h_raw = [0u32; 256];
    let mut h_left = [0u32; 256];
    let mut h_med = [0u32; 256];
    let mut total = 0u32;

    let start_r = usize::from(h > 1);
    let mut r = start_r;
    while r < h {
        let cur = &src[r * w..(r + 1) * w];
        let prev = if r > 0 { &src[(r - 1) * w..r * w] } else { cur };
        for c in 1..w {
            let v = cur[c];
            let a = cur[c - 1];
            let b = prev[c];
            let d = prev[c - 1];
            h_raw[v as usize] += 1;
            h_left[v.wrapping_sub(a) as usize] += 1;
            let mp = med_pred(i32::from(a), i32::from(b), i32::from(d)) as u8;
            h_med[v.wrapping_sub(mp) as usize] += 1;
            total += 1;
        }
        r += row_step;
    }

    if total == 0 {
        return AtlasPredictor::Raw;
    }
    let c_raw = histogram_entropy_cost(&h_raw, total) * 0.985;
    let c_left = histogram_entropy_cost(&h_left, total);
    let c_med = histogram_entropy_cost(&h_med, total);

    if c_raw <= c_left && c_raw <= c_med {
        AtlasPredictor::Raw
    } else if c_left <= c_med {
        AtlasPredictor::LeftDelta
    } else {
        AtlasPredictor::Med2d
    }
}

/// Select the lowest-entropy predictor (`Raw`, `LeftDelta`, `Med2d`) for a 16-bit `(Hi, Lo)`
/// position plane pair in a single strided sample pass.
fn choose_predictor_u16_pair(vals: &[u16], w: usize, h: usize) -> AtlasPredictor {
    if w == 0 || h == 0 {
        return AtlasPredictor::Raw;
    }
    let row_step = if h >= 32 { 4 } else { 1 };
    let mut raw_hi = [0u32; 256];
    let mut raw_lo = [0u32; 256];
    let mut left_hi = [0u32; 256];
    let mut left_lo = [0u32; 256];
    let mut med_hi = [0u32; 256];
    let mut med_lo = [0u32; 256];
    let mut total = 0u32;

    let start_r = usize::from(h > 1);
    let mut r = start_r;
    while r < h {
        let cur = &vals[r * w..(r + 1) * w];
        let prev = if r > 0 {
            &vals[(r - 1) * w..r * w]
        } else {
            cur
        };
        for c in 1..w {
            let v = cur[c];
            let a = cur[c - 1];
            let b = prev[c];
            let d = prev[c - 1];

            raw_hi[(v >> 8) as usize] += 1;
            raw_lo[(v & 0xff) as usize] += 1;

            let zl = zigzag_encode_i16(v.wrapping_sub(a) as i16);
            left_hi[(zl >> 8) as usize] += 1;
            left_lo[(zl & 0xff) as usize] += 1;

            let mp = med_pred(i32::from(a), i32::from(b), i32::from(d)) as u16;
            let zm = zigzag_encode_i16(v.wrapping_sub(mp) as i16);
            med_hi[(zm >> 8) as usize] += 1;
            med_lo[(zm & 0xff) as usize] += 1;

            total += 1;
        }
        r += row_step;
    }

    if total == 0 {
        return AtlasPredictor::Raw;
    }
    let c_raw =
        (histogram_entropy_cost(&raw_hi, total) + histogram_entropy_cost(&raw_lo, total)) * 0.985;
    let c_left = histogram_entropy_cost(&left_hi, total) + histogram_entropy_cost(&left_lo, total);
    let c_med = histogram_entropy_cost(&med_hi, total) + histogram_entropy_cost(&med_lo, total);

    if c_raw <= c_left && c_raw <= c_med {
        AtlasPredictor::Raw
    } else if c_left <= c_med {
        AtlasPredictor::LeftDelta
    } else {
        AtlasPredictor::Med2d
    }
}

fn predict_plane_u8(src: &[u8], w: usize, h: usize, pred: AtlasPredictor) -> Vec<u8> {
    if pred == AtlasPredictor::Raw || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut out = vec![0u8; w * h];

    // Row 0: col 0 is raw, cols 1..w subtract left neighbor.
    {
        let cur = &src[..w];
        let dst = &mut out[..w];
        dst[0] = cur[0];
        simd::predict_left_delta_row(cur, dst);
    }

    match pred {
        AtlasPredictor::Raw => unreachable!(),
        AtlasPredictor::LeftDelta => {
            for r in 1..h {
                let prev = &src[(r - 1) * w..r * w];
                let cur = &src[r * w..(r + 1) * w];
                let dst = &mut out[r * w..(r + 1) * w];
                dst[0] = cur[0].wrapping_sub(prev[0]);
                simd::predict_left_delta_row(cur, dst);
            }
        }
        AtlasPredictor::Med2d => {
            for r in 1..h {
                let prev = &src[(r - 1) * w..r * w];
                let cur = &src[r * w..(r + 1) * w];
                let dst = &mut out[r * w..(r + 1) * w];
                dst[0] = cur[0].wrapping_sub(prev[0]);
                simd::predict_med2d_row(cur, prev, dst);
            }
        }
        AtlasPredictor::Paeth2d => {
            for r in 1..h {
                let prev = &src[(r - 1) * w..r * w];
                let cur = &src[r * w..(r + 1) * w];
                let dst = &mut out[r * w..(r + 1) * w];
                dst[0] = cur[0].wrapping_sub(prev[0]);
                simd::predict_paeth2d_row(cur, prev, dst);
            }
        }
    }
    out
}

fn unpredict_plane_u8(res: Vec<u8>, w: usize, h: usize, pred: AtlasPredictor) -> Vec<u8> {
    if pred == AtlasPredictor::Raw || w == 0 || h == 0 {
        return res;
    }
    let mut out = res;

    // Row 0 in-place SIMD prefix sum.
    simd::unpredict_left_delta_row(&mut out[..w]);

    match pred {
        AtlasPredictor::Raw => unreachable!(),
        AtlasPredictor::LeftDelta => {
            for r in 1..h {
                let (head, tail) = out.split_at_mut(r * w);
                let prev = &head[(r - 1) * w..r * w];
                let cur = &mut tail[..w];
                cur[0] = cur[0].wrapping_add(prev[0]);
                simd::unpredict_left_delta_row(cur);
            }
        }
        AtlasPredictor::Med2d => {
            for r in 1..h {
                let (head, tail) = out.split_at_mut(r * w);
                let prev = &head[(r - 1) * w..r * w];
                let cur = &mut tail[..w];
                let mut up_left = i32::from(prev[0]);
                let mut left = cur[0].wrapping_add(prev[0]);
                cur[0] = left;
                for (dst, &up_b) in cur[1..].iter_mut().zip(&prev[1..]) {
                    let up = i32::from(up_b);
                    let p = med_pred(i32::from(left), up, up_left) as u8;
                    left = dst.wrapping_add(p);
                    *dst = left;
                    up_left = up;
                }
            }
        }
        AtlasPredictor::Paeth2d => {
            for r in 1..h {
                let (head, tail) = out.split_at_mut(r * w);
                let prev = &head[(r - 1) * w..r * w];
                let cur = &mut tail[..w];
                let mut up_left = i32::from(prev[0]);
                let mut left = cur[0].wrapping_add(prev[0]);
                cur[0] = left;
                for (dst, &up_b) in cur[1..].iter_mut().zip(&prev[1..]) {
                    let up = i32::from(up_b);
                    let p = paeth_pred(i32::from(left), up, up_left) as u8;
                    left = dst.wrapping_add(p);
                    *dst = left;
                    up_left = up;
                }
            }
        }
    }
    out
}

#[inline(always)]
fn zigzag_encode_i16(d: i16) -> u16 {
    ((d << 1) ^ (d >> 15)) as u16
}

#[inline(always)]
fn zigzag_decode_u16(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}

fn predict_plane_u16_split(
    vals: &[u16],
    w: usize,
    h: usize,
    pred: AtlasPredictor,
) -> (Vec<u8>, Vec<u8>) {
    let n = w * h;
    let mut hi = vec![0u8; n];
    let mut lo = vec![0u8; n];
    if n == 0 {
        return (hi, lo);
    }
    if pred == AtlasPredictor::Raw {
        for ((&v, dhi), dlo) in vals.iter().zip(&mut hi).zip(&mut lo) {
            *dhi = (v >> 8) as u8;
            *dlo = v as u8;
        }
        return (hi, lo);
    }

    // Row 0
    {
        let cur = &vals[..w];
        let mut left = cur[0];
        let z0 = zigzag_encode_i16(left as i16);
        hi[0] = (z0 >> 8) as u8;
        lo[0] = z0 as u8;
        for ((&v, dhi), dlo) in cur[1..].iter().zip(&mut hi[1..w]).zip(&mut lo[1..w]) {
            let z = zigzag_encode_i16(v.wrapping_sub(left) as i16);
            *dhi = (z >> 8) as u8;
            *dlo = z as u8;
            left = v;
        }
    }

    match pred {
        AtlasPredictor::Raw => unreachable!(),
        AtlasPredictor::LeftDelta => {
            for r in 1..h {
                let row = r * w;
                let prev = &vals[row - w..row];
                let cur = &vals[row..row + w];
                let dhi = &mut hi[row..row + w];
                let dlo = &mut lo[row..row + w];
                let mut left = cur[0];
                let z0 = zigzag_encode_i16(left.wrapping_sub(prev[0]) as i16);
                dhi[0] = (z0 >> 8) as u8;
                dlo[0] = z0 as u8;
                for ((&v, ohi), olo) in cur[1..].iter().zip(&mut dhi[1..]).zip(&mut dlo[1..]) {
                    let z = zigzag_encode_i16(v.wrapping_sub(left) as i16);
                    *ohi = (z >> 8) as u8;
                    *olo = z as u8;
                    left = v;
                }
            }
        }
        AtlasPredictor::Med2d => {
            for r in 1..h {
                let row = r * w;
                let prev = &vals[row - w..row];
                let cur = &vals[row..row + w];
                let dhi = &mut hi[row..row + w];
                let dlo = &mut lo[row..row + w];
                let mut left = i32::from(cur[0]);
                let mut up_left = i32::from(prev[0]);
                let z0 = zigzag_encode_i16(cur[0].wrapping_sub(prev[0]) as i16);
                dhi[0] = (z0 >> 8) as u8;
                dlo[0] = z0 as u8;
                for (((&v, &up_u), ohi), olo) in cur[1..]
                    .iter()
                    .zip(&prev[1..])
                    .zip(&mut dhi[1..])
                    .zip(&mut dlo[1..])
                {
                    let up = i32::from(up_u);
                    let p = med_pred(left, up, up_left) as u16;
                    let z = zigzag_encode_i16(v.wrapping_sub(p) as i16);
                    *ohi = (z >> 8) as u8;
                    *olo = z as u8;
                    left = i32::from(v);
                    up_left = up;
                }
            }
        }
        AtlasPredictor::Paeth2d => {
            for r in 1..h {
                let row = r * w;
                let prev = &vals[row - w..row];
                let cur = &vals[row..row + w];
                let dhi = &mut hi[row..row + w];
                let dlo = &mut lo[row..row + w];
                let mut left = i32::from(cur[0]);
                let mut up_left = i32::from(prev[0]);
                let z0 = zigzag_encode_i16(cur[0].wrapping_sub(prev[0]) as i16);
                dhi[0] = (z0 >> 8) as u8;
                dlo[0] = z0 as u8;
                for (((&v, &up_u), ohi), olo) in cur[1..]
                    .iter()
                    .zip(&prev[1..])
                    .zip(&mut dhi[1..])
                    .zip(&mut dlo[1..])
                {
                    let up = i32::from(up_u);
                    let p = paeth_pred(left, up, up_left).clamp(0, 65535) as u16;
                    let z = zigzag_encode_i16(v.wrapping_sub(p) as i16);
                    *ohi = (z >> 8) as u8;
                    *olo = z as u8;
                    left = i32::from(v);
                    up_left = up;
                }
            }
        }
    }
    (hi, lo)
}

fn unpredict_plane_u16_split(
    mut hi: Vec<u8>,
    mut lo: Vec<u8>,
    w: usize,
    h: usize,
    pred: AtlasPredictor,
    qmax: u16,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = w * h;
    if n == 0 {
        return Ok((hi, lo));
    }
    if pred == AtlasPredictor::Raw {
        if qmax < 65535 {
            let mut max_v = 0u16;
            for (&hb, &lb) in hi.iter().zip(&lo) {
                let v = (u16::from(hb) << 8) | u16::from(lb);
                max_v = max_v.max(v);
            }
            check(max_v <= qmax, "WSA1 quantized position exceeds pos_bits")?;
        }
        return Ok((hi, lo));
    }

    let mut max_v = 0u16;

    if pred == AtlasPredictor::LeftDelta {
        // LeftDelta only depends on `col 0` of the previous row — zero row-buffer allocations.
        let mut prev_col0 = zigzag_decode_u16((u16::from(hi[0]) << 8) | u16::from(lo[0]));
        let mut left = prev_col0;
        hi[0] = (left >> 8) as u8;
        lo[0] = left as u8;
        max_v = max_v.max(left);
        for (hb, lb) in hi[1..w].iter_mut().zip(&mut lo[1..w]) {
            let z = (u16::from(*hb) << 8) | u16::from(*lb);
            left = left.wrapping_add(zigzag_decode_u16(z));
            *hb = (left >> 8) as u8;
            *lb = left as u8;
            max_v = max_v.max(left);
        }

        for r in 1..h {
            let row = r * w;
            let rhi = &mut hi[row..row + w];
            let rlo = &mut lo[row..row + w];
            let z0 = (u16::from(rhi[0]) << 8) | u16::from(rlo[0]);
            let mut left = prev_col0.wrapping_add(zigzag_decode_u16(z0));
            prev_col0 = left;
            rhi[0] = (left >> 8) as u8;
            rlo[0] = left as u8;
            max_v = max_v.max(left);
            for (hb, lb) in rhi[1..].iter_mut().zip(&mut rlo[1..]) {
                let z = (u16::from(*hb) << 8) | u16::from(*lb);
                left = left.wrapping_add(zigzag_decode_u16(z));
                *hb = (left >> 8) as u8;
                *lb = left as u8;
                max_v = max_v.max(left);
            }
        }
        check(max_v <= qmax, "WSA1 quantized position exceeds pos_bits")?;
        return Ok((hi, lo));
    }

    // Med2d / Paeth2d update a single `row_buf` in-place (read `up = *slot`, write `*slot = left`).
    let mut row_buf = vec![0u16; w];

    // Row 0
    {
        let mut left = zigzag_decode_u16((u16::from(hi[0]) << 8) | u16::from(lo[0]));
        row_buf[0] = left;
        hi[0] = (left >> 8) as u8;
        lo[0] = left as u8;
        max_v = max_v.max(left);
        for ((slot, hb), lb) in row_buf[1..]
            .iter_mut()
            .zip(&mut hi[1..w])
            .zip(&mut lo[1..w])
        {
            let z = (u16::from(*hb) << 8) | u16::from(*lb);
            left = left.wrapping_add(zigzag_decode_u16(z));
            *slot = left;
            *hb = (left >> 8) as u8;
            *lb = left as u8;
            max_v = max_v.max(left);
        }
    }

    match pred {
        AtlasPredictor::Raw | AtlasPredictor::LeftDelta => unreachable!(),
        AtlasPredictor::Med2d => {
            for r in 1..h {
                let row = r * w;
                let rhi = &mut hi[row..row + w];
                let rlo = &mut lo[row..row + w];
                let mut up_left = i32::from(row_buf[0]);
                let z0 = (u16::from(rhi[0]) << 8) | u16::from(rlo[0]);
                let mut left = row_buf[0].wrapping_add(zigzag_decode_u16(z0));
                row_buf[0] = left;
                rhi[0] = (left >> 8) as u8;
                rlo[0] = left as u8;
                max_v = max_v.max(left);
                for ((slot, hb), lb) in row_buf[1..]
                    .iter_mut()
                    .zip(&mut rhi[1..])
                    .zip(&mut rlo[1..])
                {
                    let up = i32::from(*slot);
                    let p = med_pred(i32::from(left), up, up_left) as u16;
                    let z = (u16::from(*hb) << 8) | u16::from(*lb);
                    left = p.wrapping_add(zigzag_decode_u16(z));
                    *slot = left;
                    *hb = (left >> 8) as u8;
                    *lb = left as u8;
                    max_v = max_v.max(left);
                    up_left = up;
                }
            }
        }
        AtlasPredictor::Paeth2d => {
            for r in 1..h {
                let row = r * w;
                let rhi = &mut hi[row..row + w];
                let rlo = &mut lo[row..row + w];
                let mut up_left = i32::from(row_buf[0]);
                let z0 = (u16::from(rhi[0]) << 8) | u16::from(rlo[0]);
                let mut left = row_buf[0].wrapping_add(zigzag_decode_u16(z0));
                row_buf[0] = left;
                rhi[0] = (left >> 8) as u8;
                rlo[0] = left as u8;
                max_v = max_v.max(left);
                for ((slot, hb), lb) in row_buf[1..]
                    .iter_mut()
                    .zip(&mut rhi[1..])
                    .zip(&mut rlo[1..])
                {
                    let up = i32::from(*slot);
                    let p = paeth_pred(i32::from(left), up, up_left).clamp(0, 65535) as u16;
                    let z = (u16::from(*hb) << 8) | u16::from(*lb);
                    left = p.wrapping_add(zigzag_decode_u16(z));
                    *slot = left;
                    *hb = (left >> 8) as u8;
                    *lb = left as u8;
                    max_v = max_v.max(left);
                    up_left = up;
                }
            }
        }
    }
    check(max_v <= qmax, "WSA1 quantized position exceeds pos_bits")?;
    Ok((hi, lo))
}

// --- Pure safe #![no_std] 4-state 12-bit rANS single-plane codec ---

const RANS_BITS: u32 = 12;
const RANS_TOTAL: u32 = 1 << RANS_BITS;
const RANS_LOWER: u32 = 65536;

static RANS_RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[derive(Clone, Copy)]
struct RansEncSym {
    width: u32,
    base: u32,
    recip: u64,
}

#[inline(always)]
fn rans_enc_step(x: &mut u32, sym: RansEncSym, out: &mut Vec<u8>) {
    if (*x >> (32 - RANS_BITS)) >= sym.width {
        out.extend_from_slice(&(*x as u16).to_le_bytes());
        *x >>= 16;
    }
    let q = ((u64::from(*x) * sym.recip) >> 44) as u32;
    *x = *x + q * (RANS_TOTAL - sym.width) + sym.base;
}

/// Encode a single byte plane using zero-`unsafe` 4-state 12-bit rANS with sparse table header.
pub(crate) fn rans_encode_plane(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    if n == 0 {
        return vec![0, 0];
    }

    // 4-way unrolled histogram breaks store-to-load forwarding stalls on repeated residuals.
    let mut freq = [0u32; 256];
    let mut f1 = [0u32; 256];
    let mut f2 = [0u32; 256];
    let mut f3 = [0u32; 256];
    let mut chunks = src.chunks_exact(4);
    for c in chunks.by_ref() {
        freq[usize::from(c[0])] += 1;
        f1[usize::from(c[1])] += 1;
        f2[usize::from(c[2])] += 1;
        f3[usize::from(c[3])] += 1;
    }
    for &b in chunks.remainder() {
        freq[usize::from(b)] += 1;
    }
    for i in 0..256 {
        freq[i] += f1[i] + f2[i] + f3[i];
    }

    let mut active_count = 0usize;
    let mut first_sym = 0u8;
    for (sym, &c) in freq.iter().enumerate() {
        if c != 0 {
            if active_count == 0 {
                first_sym = sym as u8;
            }
            active_count += 1;
        }
    }
    if active_count <= 1 {
        return vec![0u8, first_sym];
    }

    rans::context::refine(&mut freq);

    // Pre-fetch compact 4 KiB L1-resident `(width, base, recip)` table once per plane so the
    // hot encode loop never touches the 32 KiB `RANS_RECIP_U64` table or bounds-checks `width`.
    let mut enc_tab = [RansEncSym {
        width: 0,
        base: 0,
        recip: 0,
    }; 256];
    let mut sum = 0u32;
    let mut active_syms = Vec::with_capacity(active_count);
    for (sym, &w) in freq.iter().enumerate() {
        if w != 0 {
            enc_tab[sym] = RansEncSym {
                width: w,
                base: sum,
                recip: RANS_RECIP_U64[w as usize],
            };
            sum += w;
            active_syms.push((sym as u8, w as u16));
        }
    }

    let mut out = Vec::with_capacity(2 + active_syms.len() * 3 + n + 16);
    out.push(1u8);
    out.push((active_syms.len() - 1) as u8);
    for (sym, w) in active_syms {
        out.push(sym);
        out.extend_from_slice(&w.to_le_bytes());
    }

    let mut state = [RANS_LOWER; 4];
    let full = n & !3;
    for i in (full..n).rev() {
        let sym = enc_tab[usize::from(src[i])];
        rans_enc_step(&mut state[i & 3], sym, &mut out);
    }
    let [mut s0, mut s1, mut s2, mut s3] = state;
    for c in src[..full].chunks_exact(4).rev() {
        rans_enc_step(&mut s3, enc_tab[usize::from(c[3])], &mut out);
        rans_enc_step(&mut s2, enc_tab[usize::from(c[2])], &mut out);
        rans_enc_step(&mut s1, enc_tab[usize::from(c[1])], &mut out);
        rans_enc_step(&mut s0, enc_tab[usize::from(c[0])], &mut out);
    }
    for s in [s0, s1, s2, s3] {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cold]
#[inline(never)]
fn rans_step_and_refill_tail(s: &mut u32, lut: &[u32; 4096], rem: &mut &[u8]) -> Result<u8> {
    let r = *s & (RANS_TOTAL - 1);
    let e = lut[r as usize];
    let sym = e as u8;
    *s = ((e >> 20) + 1) * (*s >> RANS_BITS) + r - ((e >> 8) & (RANS_TOTAL - 1));
    if *s < RANS_LOWER {
        let Some(pair) = rem.last_chunk::<2>() else {
            return Err(Error::Invalid("Truncated rANS bitstream"));
        };
        let w = u32::from(u16::from_le_bytes(*pair));
        *rem = &rem[..rem.len() - 2];
        *s = (*s << 16) | w;
    }
    Ok(sym)
}

/// Decode a single byte plane encoded by [`rans_encode_plane`], strictly rejecting corrupt streams.
pub(crate) fn rans_decode_plane(data: &[u8], dst: &mut [u8]) -> Result<()> {
    check(!data.is_empty(), "Empty rANS plane")?;
    let mode = data[0];
    if mode == 0 {
        check(data.len() == 2, "Invalid constant rANS plane")?;
        dst.fill(data[1]);
        return Ok(());
    }
    check(mode == 1, "Unknown rANS plane mode")?;
    check(data.len() >= 2 + 16, "Truncated rANS plane header")?;

    let m = usize::from(data[1]) + 1;
    let header_end = 2 + m * 3;
    check(
        data.len() >= header_end + 16,
        "Truncated rANS frequency table",
    )?;
    let stream_end = data.len() - 16;
    let stream_bytes = stream_end - header_end;
    check(stream_bytes.is_multiple_of(2), "Odd rANS renorm byte count")?;

    let mut lut = [0u32; RANS_TOTAL as usize];
    let mut sum = 0u32;
    let mut prev_sym: Option<u8> = None;
    for k in 0..m {
        let off = 2 + k * 3;
        let sym = data[off];
        if let Some(prev) = prev_sym {
            check(sym > prev, "Unsorted rANS symbol table")?;
        }
        prev_sym = Some(sym);
        let width = u32::from(u16::from_le_bytes([data[off + 1], data[off + 2]]));
        check(
            width > 0 && sum + width <= RANS_TOTAL,
            "Invalid rANS frequency",
        )?;
        let entry = ((width - 1) << 20) | (sum << 8) | u32::from(sym);
        lut[sum as usize..(sum + width) as usize].fill(entry);
        sum += width;
    }
    check(sum == RANS_TOTAL, "Incomplete rANS frequency table")?;

    let mut state = [0u32; 4];
    for (j, s) in state.iter_mut().enumerate() {
        let o = stream_end + j * 4;
        *s = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        check(*s >= RANS_LOWER, "Invalid initial rANS state")?;
    }

    let [mut s0, mut s1, mut s2, mut s3] = state;
    let mut rem = &data[header_end..stream_end];
    let mut chunks = dst.chunks_exact_mut(4);

    // Pure-safe decoupled 4-lane loop with single `u64` branchless backward refill:
    // eliminates 4 serializing refill branches, 4 inner error checks, and 12 slice bounds checks
    // per 4 decoded bytes while preserving `#[deny(unsafe_code)]` and exact bit-for-bit parity.
    while let Some(tail8) = rem.last_chunk::<8>() {
        let Some(out4) = chunks.next() else {
            break;
        };
        let r0 = s0 & (RANS_TOTAL - 1);
        let r1 = s1 & (RANS_TOTAL - 1);
        let r2 = s2 & (RANS_TOTAL - 1);
        let r3 = s3 & (RANS_TOTAL - 1);
        let e0 = lut[r0 as usize];
        let e1 = lut[r1 as usize];
        let e2 = lut[r2 as usize];
        let e3 = lut[r3 as usize];
        out4[0] = e0 as u8;
        out4[1] = e1 as u8;
        out4[2] = e2 as u8;
        out4[3] = e3 as u8;
        s0 = ((e0 >> 20) + 1) * (s0 >> RANS_BITS) + r0 - ((e0 >> 8) & (RANS_TOTAL - 1));
        s1 = ((e1 >> 20) + 1) * (s1 >> RANS_BITS) + r1 - ((e1 >> 8) & (RANS_TOTAL - 1));
        s2 = ((e2 >> 20) + 1) * (s2 >> RANS_BITS) + r2 - ((e2 >> 8) & (RANS_TOTAL - 1));
        s3 = ((e3 >> 20) + 1) * (s3 >> RANS_BITS) + r3 - ((e3 >> 8) & (RANS_TOTAL - 1));

        let word = u64::from_le_bytes(*tail8);
        let f0 = s0 < RANS_LOWER;
        let f1 = s1 < RANS_LOWER;
        let f2 = s2 < RANS_LOWER;
        let f3 = s3 < RANS_LOWER;
        let c1 = u32::from(f0);
        let c2 = c1 + u32::from(f1);
        let c3 = c2 + u32::from(f2);
        let w0 = (word >> 48) as u32;
        let w1 = ((word >> (48 - 16 * c1)) as u32) & 0xFFFF;
        let w2 = ((word >> (48 - 16 * c2)) as u32) & 0xFFFF;
        let w3 = ((word >> (48 - 16 * c3)) as u32) & 0xFFFF;
        s0 = if f0 { (s0 << 16) | w0 } else { s0 };
        s1 = if f1 { (s1 << 16) | w1 } else { s1 };
        s2 = if f2 { (s2 << 16) | w2 } else { s2 };
        s3 = if f3 { (s3 << 16) | w3 } else { s3 };
        let consumed = (2 * (c3 + u32::from(f3))) as usize;
        rem = &rem[..rem.len() - consumed];
    }

    state = [s0, s1, s2, s3];
    for out4 in chunks.by_ref() {
        out4[0] = rans_step_and_refill_tail(&mut state[0], &lut, &mut rem)?;
        out4[1] = rans_step_and_refill_tail(&mut state[1], &lut, &mut rem)?;
        out4[2] = rans_step_and_refill_tail(&mut state[2], &lut, &mut rem)?;
        out4[3] = rans_step_and_refill_tail(&mut state[3], &lut, &mut rem)?;
    }
    for (lane, slot) in chunks.into_remainder().iter_mut().enumerate() {
        *slot = rans_step_and_refill_tail(&mut state[lane], &lut, &mut rem)?;
    }

    for s in state {
        check(s == RANS_LOWER, "Invalid final rANS state")?;
    }
    check(rem.is_empty(), "Trailing rANS bitstream bytes")?;
    Ok(())
}

// --- Stage 3 container encoder & decoder ---

struct QuantizedBounds {
    pos_min: [f32; 3],
    pos_max: [f32; 3],
    scale_min: f32,
    scale_max: f32,
    sh_min: f32,
    sh_max: f32,
    op_min: f32,
    op_max: f32,
}

fn compute_attribute_bounds_indexed(
    splats: &[Gaussian3D],
    order: Option<&[usize]>,
    include_sh1: bool,
) -> QuantizedBounds {
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];
    let mut scale_min = f32::INFINITY;
    let mut scale_max = f32::NEG_INFINITY;
    let mut sh_min = f32::INFINITY;
    let mut sh_max = f32::NEG_INFINITY;
    let mut op_min = f32::INFINITY;
    let mut op_max = f32::NEG_INFINITY;

    let mut update = |s: &Gaussian3D| {
        for a in 0..3 {
            let p = if s.pos[a].is_finite() { s.pos[a] } else { 0.0 };
            if p < pos_min[a] {
                pos_min[a] = p;
            }
            if p > pos_max[a] {
                pos_max[a] = p;
            }
            let sc = if s.scale[a].is_finite() {
                s.scale[a]
            } else {
                0.0
            };
            if sc < scale_min {
                scale_min = sc;
            }
            if sc > scale_max {
                scale_max = sc;
            }
            let dc = if s.sh_dc[a].is_finite() {
                s.sh_dc[a]
            } else {
                0.0
            };
            if dc < sh_min {
                sh_min = dc;
            }
            if dc > sh_max {
                sh_max = dc;
            }
        }
        if include_sh1 {
            if let Some(rest) = s.sh_rest {
                for coeff in rest {
                    for ch in coeff {
                        let v = if ch.is_finite() { ch } else { 0.0 };
                        if v < sh_min {
                            sh_min = v;
                        }
                        if v > sh_max {
                            sh_max = v;
                        }
                    }
                }
            } else {
                if 0.0 < sh_min {
                    sh_min = 0.0;
                }
                if 0.0 > sh_max {
                    sh_max = 0.0;
                }
            }
        }
        let op = if s.opacity.is_finite() {
            s.opacity
        } else {
            0.0
        };
        if op < op_min {
            op_min = op;
        }
        if op > op_max {
            op_max = op;
        }
    };

    if let Some(indices) = order {
        for &idx in indices {
            update(&splats[idx]);
        }
    } else {
        for s in splats {
            update(s);
        }
    }

    QuantizedBounds {
        pos_min,
        pos_max,
        scale_min,
        scale_max,
        sh_min,
        sh_max,
        op_min,
        op_max,
    }
}

/// Logical pre-prediction plane job (allows deterministic parallel predict+compress).
enum PlaneJob {
    PosPair {
        hi_id: PlaneId,
        lo_id: PlaneId,
        vals: Vec<u16>,
    },
    Byte {
        id: PlaneId,
        data: Vec<u8>,
    },
}

struct PreparedAtlas {
    bounds: QuantizedBounds,
    jobs: Vec<PlaneJob>,
    w: usize,
    h: usize,
    #[cfg(feature = "rayon")]
    pixels: usize,
}

fn materialize_quantized_jobs(
    splats: &[Gaussian3D],
    order: Option<&[usize]>,
    width: u32,
    height: u32,
    opts: &AtlasOptions,
) -> Result<PreparedAtlas> {
    let n = order.map_or(splats.len(), <[usize]>::len);
    check(n > 0, "Cannot pack empty atlas")?;
    check(
        n <= MAX_RECORDS as usize,
        "Atlas splat count exceeds MAX_RECORDS",
    )?;
    check(
        (12..=16).contains(&opts.pos_bits),
        "Invalid pos_bits (expected 12..=16)",
    )?;
    check(
        width > 0 && height > 0 && width <= MAX_ATLAS_DIM && height <= MAX_ATLAS_DIM,
        "Invalid WSA1 atlas dimensions",
    )?;
    let pixels_u64 = u64::from(width) * u64::from(height);
    check(
        pixels_u64 >= n as u64 && pixels_u64 <= MAX_ATLAS_PIXELS,
        "Invalid WSA1 atlas pixel capacity",
    )?;
    if let Some(indices) = order {
        for &idx in indices {
            check(idx < splats.len(), "Atlas order index out of bounds")?;
        }
    }
    let w = width as usize;
    let h = height as usize;
    let pixels = pixels_u64 as usize;

    let bounds = compute_attribute_bounds_indexed(splats, order, opts.include_sh1);
    let qmax = (1u32 << opts.pos_bits) - 1;
    let qmax_f = qmax as f32;
    let pos_scale = [
        if bounds.pos_max[0] > bounds.pos_min[0] {
            qmax_f / (bounds.pos_max[0] - bounds.pos_min[0])
        } else {
            0.0
        },
        if bounds.pos_max[1] > bounds.pos_min[1] {
            qmax_f / (bounds.pos_max[1] - bounds.pos_min[1])
        } else {
            0.0
        },
        if bounds.pos_max[2] > bounds.pos_min[2] {
            qmax_f / (bounds.pos_max[2] - bounds.pos_min[2])
        } else {
            0.0
        },
    ];
    let scale_scale = if bounds.scale_max > bounds.scale_min {
        255.0 / (bounds.scale_max - bounds.scale_min)
    } else {
        0.0
    };
    let sh_scale = if bounds.sh_max > bounds.sh_min {
        255.0 / (bounds.sh_max - bounds.sh_min)
    } else {
        0.0
    };
    let op_scale = if bounds.op_max > bounds.op_min {
        255.0 / (bounds.op_max - bounds.op_min)
    } else {
        0.0
    };

    let mut px = vec![0u16; pixels];
    let mut py = vec![0u16; pixels];
    let mut pz = vec![0u16; pixels];
    let mut sx = vec![0u8; pixels];
    let mut sy = vec![0u8; pixels];
    let mut sz = vec![0u8; pixels];
    let mut r0 = vec![0u8; pixels];
    let mut r1 = vec![0u8; pixels];
    let mut r2 = vec![0u8; pixels];
    let mut r3 = if opts.compact_rot {
        Vec::new()
    } else {
        vec![0u8; pixels]
    };
    let mut op = vec![0u8; pixels];
    let mut dc_r = vec![0u8; pixels];
    let mut dc_g = vec![0u8; pixels];
    let mut dc_b = vec![0u8; pixels];
    let mut sh1_planes: Option<[Vec<u8>; 9]> = if opts.include_sh1 {
        Some(core::array::from_fn(|_| vec![0u8; pixels]))
    } else {
        None
    };

    // Quantize valid splats [0..n] directly (zero intermediate Vec<Gaussian3D> gather).
    for i in 0..n {
        let s = match order {
            Some(indices) => &splats[indices[i]],
            None => &splats[i],
        };
        px[i] = quantize_u16_scaled(s.pos[0], bounds.pos_min[0], pos_scale[0], qmax);
        py[i] = quantize_u16_scaled(s.pos[1], bounds.pos_min[1], pos_scale[1], qmax);
        pz[i] = quantize_u16_scaled(s.pos[2], bounds.pos_min[2], pos_scale[2], qmax);

        sx[i] = quantize_u8_scaled(s.scale[0], bounds.scale_min, scale_scale);
        sy[i] = quantize_u8_scaled(s.scale[1], bounds.scale_min, scale_scale);
        sz[i] = quantize_u8_scaled(s.scale[2], bounds.scale_min, scale_scale);

        if opts.compact_rot {
            let (b0, b1, b2) = pack_quat_7bit(s.rot);
            r0[i] = b0;
            r1[i] = b1;
            r2[i] = b2;
        } else {
            let (b0, b1, b2, b3) = pack_quat_10bit(s.rot);
            r0[i] = b0;
            r1[i] = b1;
            r2[i] = b2;
            r3[i] = b3;
        }

        op[i] = quantize_u8_scaled(s.opacity, bounds.op_min, op_scale);
        dc_r[i] = quantize_u8_scaled(s.sh_dc[0], bounds.sh_min, sh_scale);
        dc_g[i] = quantize_u8_scaled(s.sh_dc[1], bounds.sh_min, sh_scale);
        dc_b[i] = quantize_u8_scaled(s.sh_dc[2], bounds.sh_min, sh_scale);

        if let Some(ref mut sh1) = sh1_planes {
            let rest = s.sh_rest.unwrap_or([[0.0; 3]; 3]);
            for c in 0..3 {
                for ch in 0..3 {
                    sh1[c * 3 + ch][i] = quantize_u8_scaled(rest[c][ch], bounds.sh_min, sh_scale);
                }
            }
        }
    }

    // Replicate last valid splat into trailing padded cells [n..pixels].
    if n < pixels {
        let last = n - 1;
        macro_rules! pad_tail {
            ($buf:expr) => {{
                let v = $buf[last];
                $buf[n..].fill(v);
            }};
        }
        pad_tail!(px);
        pad_tail!(py);
        pad_tail!(pz);
        pad_tail!(sx);
        pad_tail!(sy);
        pad_tail!(sz);
        pad_tail!(r0);
        pad_tail!(r1);
        pad_tail!(r2);
        if !opts.compact_rot {
            pad_tail!(r3);
        }
        pad_tail!(op);
        pad_tail!(dc_r);
        pad_tail!(dc_g);
        pad_tail!(dc_b);
        if let Some(ref mut sh1) = sh1_planes {
            for plane in sh1.iter_mut() {
                pad_tail!(plane);
            }
        }
    }

    let mut jobs = Vec::with_capacity(23);
    jobs.push(PlaneJob::PosPair {
        hi_id: PlaneId::PosXHi,
        lo_id: PlaneId::PosXLo,
        vals: px,
    });
    jobs.push(PlaneJob::PosPair {
        hi_id: PlaneId::PosYHi,
        lo_id: PlaneId::PosYLo,
        vals: py,
    });
    jobs.push(PlaneJob::PosPair {
        hi_id: PlaneId::PosZHi,
        lo_id: PlaneId::PosZLo,
        vals: pz,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ScaleX,
        data: sx,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ScaleY,
        data: sy,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ScaleZ,
        data: sz,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::Rot0,
        data: r0,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::Rot1,
        data: r1,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::Rot2,
        data: r2,
    });
    if !opts.compact_rot {
        jobs.push(PlaneJob::Byte {
            id: PlaneId::Rot3,
            data: r3,
        });
    }
    jobs.push(PlaneJob::Byte {
        id: PlaneId::Opacity,
        data: op,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ShDcR,
        data: dc_r,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ShDcG,
        data: dc_g,
    });
    jobs.push(PlaneJob::Byte {
        id: PlaneId::ShDcB,
        data: dc_b,
    });
    if let Some(sh1) = sh1_planes {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        for (id, data) in sh1_ids.into_iter().zip(sh1) {
            jobs.push(PlaneJob::Byte { id, data });
        }
    }

    Ok(PreparedAtlas {
        bounds,
        jobs,
        w,
        h,
        #[cfg(feature = "rayon")]
        pixels,
    })
}

fn predict_job(
    job: PlaneJob,
    w: usize,
    h: usize,
    forced_pred: Option<AtlasPredictor>,
) -> Vec<(PlaneId, AtlasPredictor, Vec<u8>)> {
    match job {
        PlaneJob::PosPair { hi_id, lo_id, vals } => {
            let pred = forced_pred.unwrap_or_else(|| choose_predictor_u16_pair(&vals, w, h));
            let (hi, lo) = predict_plane_u16_split(&vals, w, h, pred);
            vec![(hi_id, pred, hi), (lo_id, pred, lo)]
        }
        PlaneJob::Byte { id, data } => {
            let pred = forced_pred.unwrap_or_else(|| {
                if id == PlaneId::Rot3 {
                    AtlasPredictor::Raw
                } else {
                    choose_predictor_u8(&data, w, h)
                }
            });
            let out = if pred == AtlasPredictor::Raw {
                data
            } else {
                predict_plane_u8(&data, w, h, pred)
            };
            vec![(id, pred, out)]
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_wsa1_container(
    bounds: QuantizedBounds,
    width: u32,
    height: u32,
    splat_count: usize,
    opts: &AtlasOptions,
    input_splat_count: u32,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
    encoded_planes: Vec<(PlaneTableEntry, Vec<u8>)>,
) -> Result<(Vec<u8>, AtlasInfo)> {
    let mut table = Vec::with_capacity(encoded_planes.len());
    let mut total_uncompressed = 0usize;
    let mut total_compressed = 0usize;
    for (entry, _) in &encoded_planes {
        total_uncompressed += entry.uncompressed_len as usize;
        total_compressed += entry.compressed_len as usize;
        table.push(*entry);
    }

    let mut flags = 0u8;
    if opts.include_sh1 {
        flags |= FLAG_HAS_SH1;
    }
    if opts.compact_rot {
        flags |= FLAG_COMPACT_ROT_8BIT;
    }
    match opts.plane_codec {
        PlaneCodec::Raw => {}
        PlaneCodec::Zstd => flags |= FLAG_ZSTD_PLANES,
        PlaneCodec::Rans => flags |= FLAG_RANS_PLANES,
    }

    let mut header = AtlasHeader {
        version: ATLAS_VERSION,
        flags,
        pos_bits: opts.pos_bits,
        splat_count: splat_count as u32,
        atlas_width: width,
        atlas_height: height,
        pos_min_m: bounds.pos_min,
        pos_max_m: bounds.pos_max,
        scale_log_min: bounds.scale_min,
        scale_log_max: bounds.scale_max,
        sh_min: bounds.sh_min,
        sh_max: bounds.sh_max,
        opacity_min: bounds.op_min,
        opacity_max: bounds.op_max,
        header_crc32: 0,
    };
    header.validate()?;
    let header_bytes = header.to_le_bytes();

    let total_size = ATLAS_HEADER_SIZE + table.len() * PLANE_ENTRY_SIZE + total_compressed;
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&header_bytes);
    for entry in &table {
        entry.write_le(&mut out);
    }
    for (_, payload) in encoded_planes {
        out.extend_from_slice(&payload);
    }

    let info = AtlasInfo {
        header,
        input_splat_count,
        kept_splat_count: splat_count as u32,
        occupied_cells,
        boundary_cells_total,
        boundary_cells_retained,
        total_uncompressed_plane_bytes: total_uncompressed,
        total_compressed_plane_bytes: total_compressed,
        encoded_bytes: out.len(),
        planes: table,
    };
    Ok((out, info))
}

/// Pack ordered or indexed Gaussians into a `WSA1` byte stream using a caller-supplied [`FrameEncoder`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_ordered_atlas<E: FrameEncoder>(
    splats: &[Gaussian3D],
    order: Option<&[usize]>,
    width: u32,
    height: u32,
    opts: &AtlasOptions,
    input_splat_count: u32,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
    mut zstd_encoder: Option<&mut E>,
) -> Result<(Vec<u8>, AtlasInfo)> {
    if opts.plane_codec == PlaneCodec::Zstd {
        check(
            (1..=19).contains(&opts.zstd_level),
            "Invalid zstd_level (expected 1..=19)",
        )?;
        check(
            zstd_encoder.is_some(),
            "Zstd plane codec requires a FrameEncoder",
        )?;
    }

    let kept_len = order.map_or(splats.len(), <[usize]>::len);
    let prepared = materialize_quantized_jobs(splats, order, width, height, opts)?;
    let w = prepared.w;
    let h = prepared.h;
    let forced_pred = opts.predictor;
    let codec = opts.plane_codec;

    // Parallelize rANS/Raw planes when `rayon` is enabled.
    #[cfg(feature = "rayon")]
    if codec != PlaneCodec::Zstd && prepared.pixels >= PARALLEL_PLANE_MIN_PIXELS {
        type EncodedPlaneGroup = Vec<(PlaneTableEntry, Vec<u8>)>;
        let grouped: Vec<Result<EncodedPlaneGroup>> = prepared
            .jobs
            .into_par_iter()
            .map(|job| {
                let planes = predict_job(job, w, h, forced_pred);
                let mut res = Vec::with_capacity(planes.len());
                for (plane_id, predictor, raw) in planes {
                    let raw_len = raw.len();
                    let payload = match codec {
                        PlaneCodec::Raw => raw,
                        PlaneCodec::Rans => rans_encode_plane(&raw),
                        PlaneCodec::Zstd => unreachable!(),
                    };
                    let entry = PlaneTableEntry {
                        plane_id,
                        predictor,
                        uncompressed_len: u32::try_from(raw_len)
                            .map_err(|_| Error::Invalid("WSA1 plane length overflow"))?,
                        compressed_len: u32::try_from(payload.len())
                            .map_err(|_| Error::Invalid("WSA1 compressed plane overflow"))?,
                    };
                    res.push((entry, payload));
                }
                Ok(res)
            })
            .collect();
        let mut encoded_planes = Vec::with_capacity(26);
        for chunk in grouped {
            encoded_planes.extend(chunk?);
        }
        return finalize_wsa1_container(
            prepared.bounds,
            width,
            height,
            kept_len,
            opts,
            input_splat_count,
            occupied_cells,
            boundary_cells_total,
            boundary_cells_retained,
            encoded_planes,
        );
    }

    let mut encoded_planes = Vec::with_capacity(26);
    for job in prepared.jobs {
        for (plane_id, predictor, raw) in predict_job(job, w, h, forced_pred) {
            let raw_len = raw.len();
            let payload = match codec {
                PlaneCodec::Raw => raw,
                PlaneCodec::Zstd => {
                    let enc = zstd_encoder
                        .as_deref_mut()
                        .ok_or(Error::Invalid("Zstd plane codec requires a FrameEncoder"))?;
                    enc.compress(&raw, opts.zstd_level)?
                }
                PlaneCodec::Rans => rans_encode_plane(&raw),
            };
            let entry = PlaneTableEntry {
                plane_id,
                predictor,
                uncompressed_len: u32::try_from(raw_len)
                    .map_err(|_| Error::Invalid("WSA1 plane length overflow"))?,
                compressed_len: u32::try_from(payload.len())
                    .map_err(|_| Error::Invalid("WSA1 compressed plane overflow"))?,
            };
            encoded_planes.push((entry, payload));
        }
    }

    finalize_wsa1_container(
        prepared.bounds,
        width,
        height,
        kept_len,
        opts,
        input_splat_count,
        occupied_cells,
        boundary_cells_total,
        boundary_cells_retained,
        encoded_planes,
    )
}

/// Parallel native-Zstd / rANS / Raw Stage 3 encoder using a single fused `rayon` pass with
/// thread-local reusable `ZstdCodec` contexts (zero per-call CCtx/DCtx allocation overhead).
#[cfg(all(feature = "rayon", feature = "zstd"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_ordered_atlas_parallel_zstd(
    splats: &[Gaussian3D],
    order: Option<&[usize]>,
    width: u32,
    height: u32,
    opts: &AtlasOptions,
    input_splat_count: u32,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
) -> Result<(Vec<u8>, AtlasInfo)> {
    if opts.plane_codec != PlaneCodec::Zstd {
        let mut none = super::NoZstdCodec;
        return pack_ordered_atlas(
            splats,
            order,
            width,
            height,
            opts,
            input_splat_count,
            occupied_cells,
            boundary_cells_total,
            boundary_cells_retained,
            Some(&mut none),
        );
    }
    check(
        (1..=19).contains(&opts.zstd_level),
        "Invalid zstd_level (expected 1..=19)",
    )?;
    let kept_len = order.map_or(splats.len(), <[usize]>::len);
    let prepared = materialize_quantized_jobs(splats, order, width, height, opts)?;
    if prepared.pixels < PARALLEL_PLANE_MIN_PIXELS {
        // Sequential leaf compression: TLS RefCell is borrowed ONLY inside the leaf `compress`
        // call, never across any Rayon call.
        let w = prepared.w;
        let h = prepared.h;
        let forced_pred = opts.predictor;
        let level = opts.zstd_level;
        let mut encoded_planes = Vec::with_capacity(26);
        for job in prepared.jobs {
            for (plane_id, predictor, raw) in predict_job(job, w, h, forced_pred) {
                let raw_len = raw.len();
                let payload = with_tls_zstd(|codec| codec.compress(&raw, level))?;
                let entry = PlaneTableEntry {
                    plane_id,
                    predictor,
                    uncompressed_len: u32::try_from(raw_len)
                        .map_err(|_| Error::Invalid("WSA1 plane length overflow"))?,
                    compressed_len: u32::try_from(payload.len())
                        .map_err(|_| Error::Invalid("WSA1 compressed plane overflow"))?,
                };
                encoded_planes.push((entry, payload));
            }
        }
        return finalize_wsa1_container(
            prepared.bounds,
            width,
            height,
            kept_len,
            opts,
            input_splat_count,
            occupied_cells,
            boundary_cells_total,
            boundary_cells_retained,
            encoded_planes,
        );
    }

    let w = prepared.w;
    let h = prepared.h;
    let forced_pred = opts.predictor;
    let level = opts.zstd_level;

    type EncodedPlaneGroup = Vec<(PlaneTableEntry, Vec<u8>)>;
    let grouped: Vec<Result<EncodedPlaneGroup>> = prepared
        .jobs
        .into_par_iter()
        .map(|job| {
            let planes = predict_job(job, w, h, forced_pred);
            with_tls_zstd(|codec| {
                let mut res = Vec::with_capacity(planes.len());
                for (plane_id, predictor, raw) in planes {
                    let raw_len = raw.len();
                    let payload = codec.compress(&raw, level)?;
                    let entry = PlaneTableEntry {
                        plane_id,
                        predictor,
                        uncompressed_len: u32::try_from(raw_len)
                            .map_err(|_| Error::Invalid("WSA1 plane length overflow"))?,
                        compressed_len: u32::try_from(payload.len())
                            .map_err(|_| Error::Invalid("WSA1 compressed plane overflow"))?,
                    };
                    res.push((entry, payload));
                }
                Ok(res)
            })
        })
        .collect();

    let mut encoded_planes = Vec::with_capacity(26);
    for chunk in grouped {
        encoded_planes.extend(chunk?);
    }

    finalize_wsa1_container(
        prepared.bounds,
        width,
        height,
        kept_len,
        opts,
        input_splat_count,
        occupied_cells,
        boundary_cells_total,
        boundary_cells_retained,
        encoded_planes,
    )
}

fn assemble_decoded_planes(
    header: AtlasHeader,
    mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
) -> Result<DecodedAtlasPlanes> {
    let w = header.atlas_width as usize;
    let h = header.atlas_height as usize;
    let qmax = ((1u32 << header.pos_bits) - 1) as u16;

    let take = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                id: PlaneId|
     -> Result<(AtlasPredictor, Vec<u8>)> {
        slots[id as usize]
            .take()
            .ok_or(Error::Invalid("Missing required WSA1 plane"))
    };

    let (px_pred, px_hi_raw) = take(&mut raw_slots, PlaneId::PosXHi)?;
    let (_, px_lo_raw) = take(&mut raw_slots, PlaneId::PosXLo)?;
    let (py_pred, py_hi_raw) = take(&mut raw_slots, PlaneId::PosYHi)?;
    let (_, py_lo_raw) = take(&mut raw_slots, PlaneId::PosYLo)?;
    let (pz_pred, pz_hi_raw) = take(&mut raw_slots, PlaneId::PosZHi)?;
    let (_, pz_lo_raw) = take(&mut raw_slots, PlaneId::PosZLo)?;

    let (pos_x_hi, pos_x_lo) =
        unpredict_plane_u16_split(px_hi_raw, px_lo_raw, w, h, px_pred, qmax)?;
    let (pos_y_hi, pos_y_lo) =
        unpredict_plane_u16_split(py_hi_raw, py_lo_raw, w, h, py_pred, qmax)?;
    let (pos_z_hi, pos_z_lo) =
        unpredict_plane_u16_split(pz_hi_raw, pz_lo_raw, w, h, pz_pred, qmax)?;

    let take_u8 = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                   id: PlaneId|
     -> Result<Vec<u8>> {
        let (pred, buf) = take(slots, id)?;
        Ok(unpredict_plane_u8(buf, w, h, pred))
    };

    let scale_x = take_u8(&mut raw_slots, PlaneId::ScaleX)?;
    let scale_y = take_u8(&mut raw_slots, PlaneId::ScaleY)?;
    let scale_z = take_u8(&mut raw_slots, PlaneId::ScaleZ)?;
    let rot_0 = take_u8(&mut raw_slots, PlaneId::Rot0)?;
    let rot_1 = take_u8(&mut raw_slots, PlaneId::Rot1)?;
    let rot_2 = take_u8(&mut raw_slots, PlaneId::Rot2)?;
    let rot_3 = if header.compact_rot() {
        None
    } else {
        Some(take_u8(&mut raw_slots, PlaneId::Rot3)?)
    };
    let opacity = take_u8(&mut raw_slots, PlaneId::Opacity)?;
    let sh_dc_r = take_u8(&mut raw_slots, PlaneId::ShDcR)?;
    let sh_dc_g = take_u8(&mut raw_slots, PlaneId::ShDcG)?;
    let sh_dc_b = take_u8(&mut raw_slots, PlaneId::ShDcB)?;

    let sh1 = if header.has_sh1() {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        let mut planes: [Vec<u8>; 9] = core::array::from_fn(|_| Vec::new());
        for (dst, pid) in planes.iter_mut().zip(sh1_ids) {
            *dst = take_u8(&mut raw_slots, pid)?;
        }
        Some(planes)
    } else {
        None
    };

    Ok(DecodedAtlasPlanes {
        header,
        pos_x_hi,
        pos_x_lo,
        pos_y_hi,
        pos_y_lo,
        pos_z_hi,
        pos_z_lo,
        scale_x,
        scale_y,
        scale_z,
        rot_0,
        rot_1,
        rot_2,
        rot_3,
        opacity,
        sh_dc_r,
        sh_dc_g,
        sh_dc_b,
        sh1,
    })
}

/// Parallel version of [`assemble_decoded_planes`] that runs independent 2D inverse predictors
/// across `rayon` threads.
#[cfg(feature = "rayon")]
fn assemble_decoded_planes_parallel(
    header: AtlasHeader,
    mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
) -> Result<DecodedAtlasPlanes> {
    let w = header.atlas_width as usize;
    let h = header.atlas_height as usize;
    let qmax = ((1u32 << header.pos_bits) - 1) as u16;

    let take = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                id: PlaneId|
     -> Result<(AtlasPredictor, Vec<u8>)> {
        slots[id as usize]
            .take()
            .ok_or(Error::Invalid("Missing required WSA1 plane"))
    };

    let (px_pred, px_hi_raw) = take(&mut raw_slots, PlaneId::PosXHi)?;
    let (_, px_lo_raw) = take(&mut raw_slots, PlaneId::PosXLo)?;
    let (py_pred, py_hi_raw) = take(&mut raw_slots, PlaneId::PosYHi)?;
    let (_, py_lo_raw) = take(&mut raw_slots, PlaneId::PosYLo)?;
    let (pz_pred, pz_hi_raw) = take(&mut raw_slots, PlaneId::PosZHi)?;
    let (_, pz_lo_raw) = take(&mut raw_slots, PlaneId::PosZLo)?;

    // Unpredict all 3 16-bit position pairs and all remaining 8-bit planes concurrently.
    let mut byte_jobs: Vec<(PlaneId, AtlasPredictor, Vec<u8>)> = Vec::with_capacity(20);
    for (idx, slot) in raw_slots.iter_mut().enumerate() {
        if let Some((pred, buf)) = slot.take() {
            byte_jobs.push((PlaneId::from_u8(idx as u8)?, pred, buf));
        }
    }

    let pos_jobs = [
        (px_pred, px_hi_raw, px_lo_raw),
        (py_pred, py_hi_raw, py_lo_raw),
        (pz_pred, pz_hi_raw, pz_lo_raw),
    ];

    let (pos_res, byte_res) = rayon::join(
        || -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
            pos_jobs
                .into_par_iter()
                .map(|(pred, hi, lo)| unpredict_plane_u16_split(hi, lo, w, h, pred, qmax))
                .collect()
        },
        || -> Vec<(PlaneId, Vec<u8>)> {
            byte_jobs
                .into_par_iter()
                .map(|(id, pred, buf)| (id, unpredict_plane_u8(buf, w, h, pred)))
                .collect()
        },
    );

    let mut pos_iter = pos_res?.into_iter();
    let (pos_x_hi, pos_x_lo) = pos_iter.next().ok_or(Error::Invalid("Missing PosX"))?;
    let (pos_y_hi, pos_y_lo) = pos_iter.next().ok_or(Error::Invalid("Missing PosY"))?;
    let (pos_z_hi, pos_z_lo) = pos_iter.next().ok_or(Error::Invalid("Missing PosZ"))?;

    let mut out_slots: [Option<Vec<u8>>; PlaneId::COUNT] = core::array::from_fn(|_| None);
    for (id, buf) in byte_res {
        out_slots[id as usize] = Some(buf);
    }

    let take_done =
        |slots: &mut [Option<Vec<u8>>; PlaneId::COUNT], id: PlaneId| -> Result<Vec<u8>> {
            slots[id as usize]
                .take()
                .ok_or(Error::Invalid("Missing required WSA1 plane"))
        };

    let scale_x = take_done(&mut out_slots, PlaneId::ScaleX)?;
    let scale_y = take_done(&mut out_slots, PlaneId::ScaleY)?;
    let scale_z = take_done(&mut out_slots, PlaneId::ScaleZ)?;
    let rot_0 = take_done(&mut out_slots, PlaneId::Rot0)?;
    let rot_1 = take_done(&mut out_slots, PlaneId::Rot1)?;
    let rot_2 = take_done(&mut out_slots, PlaneId::Rot2)?;
    let rot_3 = if header.compact_rot() {
        None
    } else {
        Some(take_done(&mut out_slots, PlaneId::Rot3)?)
    };
    let opacity = take_done(&mut out_slots, PlaneId::Opacity)?;
    let sh_dc_r = take_done(&mut out_slots, PlaneId::ShDcR)?;
    let sh_dc_g = take_done(&mut out_slots, PlaneId::ShDcG)?;
    let sh_dc_b = take_done(&mut out_slots, PlaneId::ShDcB)?;

    let sh1 = if header.has_sh1() {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        let mut planes: [Vec<u8>; 9] = core::array::from_fn(|_| Vec::new());
        for (dst, pid) in planes.iter_mut().zip(sh1_ids) {
            *dst = take_done(&mut out_slots, pid)?;
        }
        Some(planes)
    } else {
        None
    };

    Ok(DecodedAtlasPlanes {
        header,
        pos_x_hi,
        pos_x_lo,
        pos_y_hi,
        pos_y_lo,
        pos_z_hi,
        pos_z_lo,
        scale_x,
        scale_y,
        scale_z,
        rot_0,
        rot_1,
        rot_2,
        rot_3,
        opacity,
        sh_dc_r,
        sh_dc_g,
        sh_dc_b,
        sh1,
    })
}

/// Post-entropy (decompressed, pre-2D-inverse-prediction) residual planes from a `WSA1` container.
///
/// Designed for GPU-side 2D inverse prediction (`atlas_unpredict.wgsl`) followed directly by
/// `atlas_unpack.wgsl` and `atlas_dequant.wgsl`, or CPU fallback via [`Self::unpredict_cpu`].
/// Every present plane has exact length `header.atlas_width * header.atlas_height` bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedRawAtlasPlanes {
    pub header: AtlasHeader,
    /// Per-plane 2D spatial predictor indexed by `GPU_PLANE_*` (`0..17`; slot 16 is `Raw` when
    /// `header.compact_rot()`). Paired position planes (`0/1`, `2/3`, `4/5`) always share an
    /// identical predictor and store 16-bit zigzagged residuals when `predictor != Raw`.
    pub gpu_predictors: [AtlasPredictor; 17],
    /// Per-plane predictors for optional SH1 planes (`Sh1_0..=Sh1_8`).
    pub sh1_predictors: Option<[AtlasPredictor; 9]>,
    pub pos_x_hi: Vec<u8>,
    pub pos_x_lo: Vec<u8>,
    pub pos_y_hi: Vec<u8>,
    pub pos_y_lo: Vec<u8>,
    pub pos_z_hi: Vec<u8>,
    pub pos_z_lo: Vec<u8>,
    pub scale_x: Vec<u8>,
    pub scale_y: Vec<u8>,
    pub scale_z: Vec<u8>,
    pub rot_0: Vec<u8>,
    pub rot_1: Vec<u8>,
    pub rot_2: Vec<u8>,
    /// Present (`Some`) iff `!header.compact_rot()`.
    pub rot_3: Option<Vec<u8>>,
    pub opacity: Vec<u8>,
    pub sh_dc_r: Vec<u8>,
    pub sh_dc_g: Vec<u8>,
    pub sh_dc_b: Vec<u8>,
    /// Present (`Some`, 9 planes) iff `header.has_sh1()`.
    pub sh1: Option<[Vec<u8>; 9]>,
}

impl DecodedRawAtlasPlanes {
    /// Number of GPU planes packed by [`Self::to_gpu_raw_plane_words`] (`16` compact rot, `17` full).
    #[inline]
    pub const fn gpu_plane_count(&self) -> usize {
        if self.header.compact_rot() {
            16
        } else {
            17
        }
    }

    /// Stride in `u32` words per full `W x H` plane in [`Self::to_gpu_raw_plane_words`]
    /// (`ceil((atlas_width * atlas_height) / 4)`). Full `W x H` pixels are packed because 2D
    /// inverse predictors operate on the complete 2D grid.
    #[inline]
    pub const fn gpu_plane_stride_words(&self) -> u32 {
        (self.header.atlas_width * self.header.atlas_height).div_ceil(4)
    }

    /// Numeric predictor IDs (`0=RAW, 1=LEFT_DELTA, 2=MED_2D, 3=PAETH_2D`) indexed by `GPU_PLANE_*`.
    #[inline]
    pub fn gpu_plane_predictors(&self) -> [u32; 17] {
        self.gpu_predictors.map(|p| p as u32)
    }

    /// Pack all 16 or 17 full `W x H` raw post-entropy residual planes into a contiguous
    /// little-endian `Vec<u32>` storage buffer in `GPU_PLANE_*` order for `atlas_unpredict.wgsl`.
    pub fn to_gpu_raw_plane_words(&self) -> Vec<u32> {
        let pixels = self.header.atlas_pixels();
        let stride = self.gpu_plane_stride_words() as usize;
        let plane_count = self.gpu_plane_count();
        let mut out = vec![0u32; plane_count * stride];

        let mut pack_one = |plane_idx: usize, src: &[u8]| {
            let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
            let src_n = &src[..pixels];
            let chunks = src_n.chunks_exact(4);
            let rem = chunks.remainder();
            for (slot, chunk) in dst.iter_mut().zip(chunks) {
                *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            if !rem.is_empty() {
                let mut bytes = [0u8; 4];
                bytes[..rem.len()].copy_from_slice(rem);
                dst[pixels / 4] = u32::from_le_bytes(bytes);
            }
        };

        pack_one(GPU_PLANE_POS_X_HI, &self.pos_x_hi);
        pack_one(GPU_PLANE_POS_X_LO, &self.pos_x_lo);
        pack_one(GPU_PLANE_POS_Y_HI, &self.pos_y_hi);
        pack_one(GPU_PLANE_POS_Y_LO, &self.pos_y_lo);
        pack_one(GPU_PLANE_POS_Z_HI, &self.pos_z_hi);
        pack_one(GPU_PLANE_POS_Z_LO, &self.pos_z_lo);
        pack_one(GPU_PLANE_SCALE_X, &self.scale_x);
        pack_one(GPU_PLANE_SCALE_Y, &self.scale_y);
        pack_one(GPU_PLANE_SCALE_Z, &self.scale_z);
        pack_one(GPU_PLANE_ROT_0, &self.rot_0);
        pack_one(GPU_PLANE_ROT_1, &self.rot_1);
        pack_one(GPU_PLANE_ROT_2, &self.rot_2);
        pack_one(GPU_PLANE_OPACITY, &self.opacity);
        pack_one(GPU_PLANE_SH_DC_R, &self.sh_dc_r);
        pack_one(GPU_PLANE_SH_DC_G, &self.sh_dc_g);
        pack_one(GPU_PLANE_SH_DC_B, &self.sh_dc_b);
        if let Some(ref rot3) = self.rot_3 {
            pack_one(GPU_PLANE_ROT_3, rot3);
        }
        out
    }

    /// Run 2D inverse prediction on CPU (bit-exact with [`decode_atlas_planes_with`]).
    pub fn unpredict_cpu(&self) -> Result<DecodedAtlasPlanes> {
        self.clone().into_unpredicted_cpu()
    }

    /// Consume `self` and run 2D inverse prediction in-place on CPU (parallelized under `rayon`).
    pub fn into_unpredicted_cpu(self) -> Result<DecodedAtlasPlanes> {
        let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
            core::array::from_fn(|_| None);
        raw_slots[PlaneId::PosXHi as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_X_HI], self.pos_x_hi));
        raw_slots[PlaneId::PosXLo as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_X_LO], self.pos_x_lo));
        raw_slots[PlaneId::PosYHi as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_Y_HI], self.pos_y_hi));
        raw_slots[PlaneId::PosYLo as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_Y_LO], self.pos_y_lo));
        raw_slots[PlaneId::PosZHi as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_Z_HI], self.pos_z_hi));
        raw_slots[PlaneId::PosZLo as usize] =
            Some((self.gpu_predictors[GPU_PLANE_POS_Z_LO], self.pos_z_lo));
        raw_slots[PlaneId::ScaleX as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SCALE_X], self.scale_x));
        raw_slots[PlaneId::ScaleY as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SCALE_Y], self.scale_y));
        raw_slots[PlaneId::ScaleZ as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SCALE_Z], self.scale_z));
        raw_slots[PlaneId::Rot0 as usize] =
            Some((self.gpu_predictors[GPU_PLANE_ROT_0], self.rot_0));
        raw_slots[PlaneId::Rot1 as usize] =
            Some((self.gpu_predictors[GPU_PLANE_ROT_1], self.rot_1));
        raw_slots[PlaneId::Rot2 as usize] =
            Some((self.gpu_predictors[GPU_PLANE_ROT_2], self.rot_2));
        if let Some(rot3) = self.rot_3 {
            raw_slots[PlaneId::Rot3 as usize] = Some((self.gpu_predictors[GPU_PLANE_ROT_3], rot3));
        }
        raw_slots[PlaneId::Opacity as usize] =
            Some((self.gpu_predictors[GPU_PLANE_OPACITY], self.opacity));
        raw_slots[PlaneId::ShDcR as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SH_DC_R], self.sh_dc_r));
        raw_slots[PlaneId::ShDcG as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SH_DC_G], self.sh_dc_g));
        raw_slots[PlaneId::ShDcB as usize] =
            Some((self.gpu_predictors[GPU_PLANE_SH_DC_B], self.sh_dc_b));
        if let (Some(sh1), Some(preds)) = (self.sh1, self.sh1_predictors) {
            let ids = [
                PlaneId::Sh1_0,
                PlaneId::Sh1_1,
                PlaneId::Sh1_2,
                PlaneId::Sh1_3,
                PlaneId::Sh1_4,
                PlaneId::Sh1_5,
                PlaneId::Sh1_6,
                PlaneId::Sh1_7,
                PlaneId::Sh1_8,
            ];
            for ((pid, pred), buf) in ids.into_iter().zip(preds).zip(sh1) {
                raw_slots[pid as usize] = Some((pred, buf));
            }
        }

        #[cfg(feature = "rayon")]
        if self.header.atlas_pixels() >= PARALLEL_PLANE_MIN_PIXELS {
            return assemble_decoded_planes_parallel(self.header, raw_slots);
        }
        assemble_decoded_planes(self.header, raw_slots)
    }
}

fn assemble_raw_planes(
    header: AtlasHeader,
    mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
) -> Result<DecodedRawAtlasPlanes> {
    let take = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                id: PlaneId|
     -> Result<(AtlasPredictor, Vec<u8>)> {
        slots[id as usize]
            .take()
            .ok_or(Error::Invalid("Missing required WSA1 plane"))
    };

    let mut gpu_predictors = [AtlasPredictor::Raw; 17];
    let (p, pos_x_hi) = take(&mut raw_slots, PlaneId::PosXHi)?;
    gpu_predictors[GPU_PLANE_POS_X_HI] = p;
    let (p, pos_x_lo) = take(&mut raw_slots, PlaneId::PosXLo)?;
    gpu_predictors[GPU_PLANE_POS_X_LO] = p;
    let (p, pos_y_hi) = take(&mut raw_slots, PlaneId::PosYHi)?;
    gpu_predictors[GPU_PLANE_POS_Y_HI] = p;
    let (p, pos_y_lo) = take(&mut raw_slots, PlaneId::PosYLo)?;
    gpu_predictors[GPU_PLANE_POS_Y_LO] = p;
    let (p, pos_z_hi) = take(&mut raw_slots, PlaneId::PosZHi)?;
    gpu_predictors[GPU_PLANE_POS_Z_HI] = p;
    let (p, pos_z_lo) = take(&mut raw_slots, PlaneId::PosZLo)?;
    gpu_predictors[GPU_PLANE_POS_Z_LO] = p;
    let (p, scale_x) = take(&mut raw_slots, PlaneId::ScaleX)?;
    gpu_predictors[GPU_PLANE_SCALE_X] = p;
    let (p, scale_y) = take(&mut raw_slots, PlaneId::ScaleY)?;
    gpu_predictors[GPU_PLANE_SCALE_Y] = p;
    let (p, scale_z) = take(&mut raw_slots, PlaneId::ScaleZ)?;
    gpu_predictors[GPU_PLANE_SCALE_Z] = p;
    let (p, rot_0) = take(&mut raw_slots, PlaneId::Rot0)?;
    gpu_predictors[GPU_PLANE_ROT_0] = p;
    let (p, rot_1) = take(&mut raw_slots, PlaneId::Rot1)?;
    gpu_predictors[GPU_PLANE_ROT_1] = p;
    let (p, rot_2) = take(&mut raw_slots, PlaneId::Rot2)?;
    gpu_predictors[GPU_PLANE_ROT_2] = p;
    let rot_3 = if header.compact_rot() {
        None
    } else {
        let (p, buf) = take(&mut raw_slots, PlaneId::Rot3)?;
        gpu_predictors[GPU_PLANE_ROT_3] = p;
        Some(buf)
    };
    let (p, opacity) = take(&mut raw_slots, PlaneId::Opacity)?;
    gpu_predictors[GPU_PLANE_OPACITY] = p;
    let (p, sh_dc_r) = take(&mut raw_slots, PlaneId::ShDcR)?;
    gpu_predictors[GPU_PLANE_SH_DC_R] = p;
    let (p, sh_dc_g) = take(&mut raw_slots, PlaneId::ShDcG)?;
    gpu_predictors[GPU_PLANE_SH_DC_G] = p;
    let (p, sh_dc_b) = take(&mut raw_slots, PlaneId::ShDcB)?;
    gpu_predictors[GPU_PLANE_SH_DC_B] = p;

    let (sh1, sh1_predictors) = if header.has_sh1() {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        let mut planes: [Vec<u8>; 9] = core::array::from_fn(|_| Vec::new());
        let mut preds = [AtlasPredictor::Raw; 9];
        for ((dst, pred_slot), pid) in planes.iter_mut().zip(preds.iter_mut()).zip(sh1_ids) {
            let (p, buf) = take(&mut raw_slots, pid)?;
            *pred_slot = p;
            *dst = buf;
        }
        (Some(planes), Some(preds))
    } else {
        (None, None)
    };

    Ok(DecodedRawAtlasPlanes {
        header,
        gpu_predictors,
        sh1_predictors,
        pos_x_hi,
        pos_x_lo,
        pos_y_hi,
        pos_y_lo,
        pos_z_hi,
        pos_z_lo,
        scale_x,
        scale_y,
        scale_z,
        rot_0,
        rot_1,
        rot_2,
        rot_3,
        opacity,
        sh_dc_r,
        sh_dc_g,
        sh_dc_b,
        sh1,
    })
}

/// Decode a `WSA1` container through entropy decompression ONLY (skipping CPU 2D inverse
/// prediction) so `sub-windsplat-wgpu` can execute `atlas_unpredict.wgsl` on the GPU.
pub fn decode_atlas_raw_planes_with<D: FrameDecoder>(
    data: &[u8],
    decoder: &mut D,
) -> Result<DecodedRawAtlasPlanes> {
    let parsed = parse_atlas_container(data)?;
    let header = parsed.header;
    let pixels = header.atlas_pixels();
    let codec = header.plane_codec();

    #[cfg(feature = "rayon")]
    if codec != PlaneCodec::Zstd && pixels >= PARALLEL_PLANE_MIN_PIXELS {
        let decoded: Result<Vec<(PlaneId, AtlasPredictor, Vec<u8>)>> = parsed
            .entries
            .into_par_iter()
            .map(|(entry, payload)| {
                let mut buf = vec![0u8; pixels];
                match codec {
                    PlaneCodec::Raw => buf.copy_from_slice(payload),
                    PlaneCodec::Rans => rans_decode_plane(payload, &mut buf)?,
                    PlaneCodec::Zstd => unreachable!(),
                }
                Ok((entry.plane_id, entry.predictor, buf))
            })
            .collect();
        let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
            core::array::from_fn(|_| None);
        for (id, pred, buf) in decoded? {
            raw_slots[id as usize] = Some((pred, buf));
        }
        return assemble_raw_planes(header, raw_slots);
    }

    let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
        core::array::from_fn(|_| None);

    for (entry, payload) in parsed.entries {
        let mut buf = vec![0u8; pixels];
        match codec {
            PlaneCodec::Raw => buf.copy_from_slice(payload),
            PlaneCodec::Zstd => decoder.decompress_exact(payload, &mut buf)?,
            PlaneCodec::Rans => rans_decode_plane(payload, &mut buf)?,
        }
        raw_slots[entry.plane_id as usize] = Some((entry.predictor, buf));
    }

    assemble_raw_planes(header, raw_slots)
}

/// Parallel `libzstd` entropy-only plane decoder under `rayon` with thread-local `ZstdCodec`.
#[cfg(all(feature = "rayon", feature = "zstd"))]
pub(crate) fn decode_atlas_raw_planes_parallel_zstd(data: &[u8]) -> Result<DecodedRawAtlasPlanes> {
    let parsed = parse_atlas_container(data)?;
    let header = parsed.header;
    let pixels = header.atlas_pixels();
    let codec = header.plane_codec();

    // Non-Zstd planes (Raw/rANS) never touch TLS ZstdCodec (prevents RefCell reentrancy).
    if codec != PlaneCodec::Zstd {
        let mut none = super::NoZstdCodec;
        return decode_atlas_raw_planes_with(data, &mut none);
    }

    if pixels < PARALLEL_PLANE_MIN_PIXELS {
        let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
            core::array::from_fn(|_| None);
        for (entry, payload) in parsed.entries {
            let mut buf = vec![0u8; pixels];
            with_tls_zstd(|dec| dec.decompress_exact(payload, &mut buf))?;
            raw_slots[entry.plane_id as usize] = Some((entry.predictor, buf));
        }
        return assemble_raw_planes(header, raw_slots);
    }

    let decoded: Result<Vec<(PlaneId, AtlasPredictor, Vec<u8>)>> = parsed
        .entries
        .into_par_iter()
        .map(|(entry, payload)| {
            let mut buf = vec![0u8; pixels];
            with_tls_zstd(|dec| dec.decompress_exact(payload, &mut buf))?;
            Ok((entry.plane_id, entry.predictor, buf))
        })
        .collect();

    let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
        core::array::from_fn(|_| None);
    for (id, pred, buf) in decoded? {
        raw_slots[id as usize] = Some((pred, buf));
    }
    assemble_raw_planes(header, raw_slots)
}

/// Parallel pure-Rust `ruzstd` entropy-only plane decoder under `rayon` with thread-local decoder.
#[cfg(all(feature = "rayon", feature = "ruzstd"))]
pub(crate) fn decode_atlas_raw_planes_parallel_ruzstd(
    data: &[u8],
) -> Result<DecodedRawAtlasPlanes> {
    let parsed = parse_atlas_container(data)?;
    let header = parsed.header;
    let pixels = header.atlas_pixels();
    let codec = header.plane_codec();

    // Non-Zstd planes (Raw/rANS) never touch TLS RuzstdDecoder (prevents RefCell reentrancy).
    if codec != PlaneCodec::Zstd {
        let mut none = super::NoZstdCodec;
        return decode_atlas_raw_planes_with(data, &mut none);
    }

    if pixels < PARALLEL_PLANE_MIN_PIXELS {
        let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
            core::array::from_fn(|_| None);
        for (entry, payload) in parsed.entries {
            let mut buf = vec![0u8; pixels];
            with_tls_ruzstd(|dec| dec.decompress_exact(payload, &mut buf))?;
            raw_slots[entry.plane_id as usize] = Some((entry.predictor, buf));
        }
        return assemble_raw_planes(header, raw_slots);
    }

    let decoded: Result<Vec<(PlaneId, AtlasPredictor, Vec<u8>)>> = parsed
        .entries
        .into_par_iter()
        .map(|(entry, payload)| {
            let mut buf = vec![0u8; pixels];
            with_tls_ruzstd(|dec| dec.decompress_exact(payload, &mut buf))?;
            Ok((entry.plane_id, entry.predictor, buf))
        })
        .collect();

    let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
        core::array::from_fn(|_| None);
    for (id, pred, buf) in decoded? {
        raw_slots[id as usize] = Some((pred, buf));
    }
    assemble_raw_planes(header, raw_slots)
}

/// Decode a `WSA1` byte stream into decompressed, 2D-unpredicted quantized attribute planes.
pub fn decode_atlas_planes_with<D: FrameDecoder>(
    data: &[u8],
    decoder: &mut D,
) -> Result<DecodedAtlasPlanes> {
    decode_atlas_raw_planes_with(data, decoder)?.into_unpredicted_cpu()
}

/// Parallel `libzstd` plane decoder under `rayon` with thread-local reusable `ZstdCodec`.
#[cfg(all(feature = "rayon", feature = "zstd"))]
pub(crate) fn decode_atlas_planes_parallel_zstd(data: &[u8]) -> Result<DecodedAtlasPlanes> {
    decode_atlas_raw_planes_parallel_zstd(data)?.into_unpredicted_cpu()
}

/// Parallel pure-Rust `ruzstd` plane decoder under `rayon` with thread-local reusable `RuzstdDecoder`.
#[cfg(all(feature = "rayon", feature = "ruzstd"))]
pub(crate) fn decode_atlas_planes_parallel_ruzstd(data: &[u8]) -> Result<DecodedAtlasPlanes> {
    decode_atlas_raw_planes_parallel_ruzstd(data)?.into_unpredicted_cpu()
}

/// Decode a `WSA1` container into [`DecodedAtlas`] using a caller-supplied [`FrameDecoder`].
pub fn decode_atlas_with<D: FrameDecoder>(data: &[u8], decoder: &mut D) -> Result<DecodedAtlas> {
    let planes = decode_atlas_planes_with(data, decoder)?;
    let splats = planes.unpack_to_gaussians();
    Ok(DecodedAtlas {
        header: planes.header,
        splats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rans_plane_branchless_decode_edge_lengths_and_corrupt_streams() {
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) & 0xFF) as u8
        };

        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1025] {
            let mut src = Vec::with_capacity(len);
            for i in 0..len {
                // Skewed residual-like distribution with occasional wide values
                let b = if (i % 7) == 0 {
                    next_u8()
                } else {
                    next_u8() & 7
                };
                src.push(b);
            }
            let enc = rans_encode_plane(&src);
            let mut dec = vec![0xAAu8; len];
            rans_decode_plane(&enc, &mut dec).unwrap();
            assert_eq!(dec, src, "rans plane roundtrip mismatch at len={len}");
        }

        // Constant plane
        let c_src = vec![42u8; 37];
        let c_enc = rans_encode_plane(&c_src);
        let mut c_dec = vec![0u8; 37];
        rans_decode_plane(&c_enc, &mut c_dec).unwrap();
        assert_eq!(c_dec, c_src);

        // Adversarial: truncated renorm stream, trailing renorm bytes, and corrupt final state
        let mut big = Vec::with_capacity(513);
        for _ in 0..513 {
            big.push(next_u8());
        }
        let enc = rans_encode_plane(&big);
        let m = usize::from(enc[1]) + 1;
        let header_end = 2 + m * 3;
        let stream_end = enc.len() - 16;
        assert!(stream_end > header_end + 16);

        // Drop 2 bytes from the renorm stream -> must error cleanly without panic
        let mut trunc = Vec::with_capacity(enc.len() - 2);
        trunc.extend_from_slice(&enc[..stream_end - 2]);
        trunc.extend_from_slice(&enc[stream_end..]);
        let mut out = vec![0u8; big.len()];
        assert!(rans_decode_plane(&trunc, &mut out).is_err());

        // Insert 2 extra zero bytes into the renorm stream -> trailing bytes error
        let mut extra = Vec::with_capacity(enc.len() + 2);
        extra.extend_from_slice(&enc[..header_end]);
        extra.extend_from_slice(&[0u8, 0u8]);
        extra.extend_from_slice(&enc[header_end..]);
        assert!(rans_decode_plane(&extra, &mut out).is_err());
    }

    #[test]
    fn predictors_u8_and_u16_split_edge_shapes_and_qmax() {
        let mut seed = 0x1234_ABCD_9876_5432u64;
        let mut next_u16 = || -> u16 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 32) & 0x0FFF) as u16
        };

        for &(w, h) in &[(1usize, 1usize), (1, 5), (5, 1), (13, 7)] {
            let n = w * h;
            let vals: Vec<u16> = (0..n).map(|_| next_u16()).collect();
            let bytes: Vec<u8> = vals.iter().map(|&v| (v & 0xFF) as u8).collect();
            let qmax = 4095u16;

            for pred in [
                AtlasPredictor::Raw,
                AtlasPredictor::LeftDelta,
                AtlasPredictor::Med2d,
                AtlasPredictor::Paeth2d,
            ] {
                let p8 = predict_plane_u8(&bytes, w, h, pred);
                let u8_out = unpredict_plane_u8(p8, w, h, pred);
                assert_eq!(u8_out, bytes, "u8 mismatch for {pred:?} {w}x{h}");

                let (hi, lo) = predict_plane_u16_split(&vals, w, h, pred);
                let (uhi, ulo) =
                    unpredict_plane_u16_split(hi.clone(), lo.clone(), w, h, pred, qmax).unwrap();
                let restored: Vec<u16> = uhi
                    .iter()
                    .zip(&ulo)
                    .map(|(&hb, &lb)| (u16::from(hb) << 8) | u16::from(lb))
                    .collect();
                assert_eq!(restored, vals, "u16 mismatch for {pred:?} {w}x{h}");

                // Out-of-range qmax check when any value exceeds qmax
                if let Some(&mx) = vals.iter().max() {
                    if mx > 0 {
                        assert!(
                            unpredict_plane_u16_split(hi, lo, w, h, pred, mx - 1).is_err(),
                            "expected qmax rejection for {pred:?} {w}x{h}"
                        );
                    }
                }
            }
        }
    }
}
