//! Training-free, source-free AtlasLC (`WSA1`) object-centric 3D Gaussian Splatting (3DGS)
//! compression, 2D attribute atlas packing, and GPU/WASM unpack module.
//!
//! Strictly `#![no_std]` + `alloc` with zero `unsafe` code. Additive alongside lossless
//! `WSP2`–`WSP6` animated splat streams.
//!
//! Pipeline stages (based on AtlasLC, `arxiv:2607.26525`):
//! 1. [`prune`] — Coarse-cell local-competition pruning preserving 3D exterior silhouettes.
//! 2. [`sort`] — Deterministic spherical sort-based conditional 2D rank ordering (`O(N)` radix
//!    latitudinal partitioning + meridian-aligned azimuth band sorts).
//! 3. [`pack`] — Collision-free 2D attribute atlas packing, quantization, adaptive 2D spatial
//!    prediction, Zstd/rANS plane compression, and bit-exact 16-byte (`vec4<u32>`) GPU unpacking.
//! 4. [`wire`] — `WSA1` 72-byte little-endian container framing with CRC32C and strict validation.

mod math;
mod merge;
pub mod pack;
pub mod progressive;
pub mod prune;
pub mod simd;
pub mod sort;
pub mod wire;

use alloc::vec::Vec;
use core::f32::consts::TAU;

#[cfg(all(feature = "ruzstd", not(feature = "rayon")))]
use crate::codec::RuzstdDecoder;
#[cfg(all(feature = "zstd", not(feature = "rayon")))]
use crate::codec::ZstdCodec;
use crate::codec::{FrameDecoder, FrameEncoder};
use crate::error::{check, Error, Result};
use crate::wire::MAX_RECORDS;

pub use merge::merge_stage2;
pub use pack::{
    decode_atlas_planes_with, decode_atlas_raw_planes_with, decode_atlas_with, DecodedAtlasPlanes,
    DecodedRawAtlasPlanes, GpuPackedSplat, GPU_PLANE_OPACITY, GPU_PLANE_POS_X_HI,
    GPU_PLANE_POS_X_LO, GPU_PLANE_POS_Y_HI, GPU_PLANE_POS_Y_LO, GPU_PLANE_POS_Z_HI,
    GPU_PLANE_POS_Z_LO, GPU_PLANE_ROT_0, GPU_PLANE_ROT_1, GPU_PLANE_ROT_2, GPU_PLANE_ROT_3,
    GPU_PLANE_SCALE_X, GPU_PLANE_SCALE_Y, GPU_PLANE_SCALE_Z, GPU_PLANE_SH_DC_B, GPU_PLANE_SH_DC_G,
    GPU_PLANE_SH_DC_R,
};
#[cfg(feature = "zstd")]
pub use progressive::encode_progressive_atlas;
pub use progressive::{
    encode_progressive_atlas_no_zstd, encode_progressive_atlas_with, extract_progressive_layer,
    read_progressive_header, ProgressiveAtlasHeader, ProgressiveAtlasInfo,
    ProgressiveAtlasOptions, ProgressiveLayerEntry, ProgressiveStreamDecoder,
    MAX_PROGRESSIVE_BYTES, MAX_PROGRESSIVE_LAYERS, PROGRESSIVE_HEADER_SIZE,
    PROGRESSIVE_LAYER_ENTRY_SIZE, PROGRESSIVE_MAGIC, PROGRESSIVE_VERSION,
};
pub use prune::{
    evaluate_boundary_retention, evaluate_cloud_retention, prune_global_top_k_opacity,
    prune_local_competition, PruneResult,
};
pub use simd::active_simd_backend;
pub use sort::{choose_atlas_dimensions, spherical_sort_2d, spherical_sort_2d_indexed, AtlasLayout};
pub use wire::{
    crc32c, read_atlas_header, AtlasHeader, AtlasPredictor, PlaneCodec, PlaneId, PlaneTableEntry,
    ATLAS_HEADER_SIZE, ATLAS_MAGIC, ATLAS_VERSION, FLAG_COMPACT_ROT_8BIT, FLAG_HAS_SH1,
    FLAG_RANS_PLANES, FLAG_ZSTD_PLANES, MAX_ATLAS_DIM, MAX_ATLAS_PIXELS, PLANE_ENTRY_SIZE,
};

/// Raw byte size per Gaussian in a standard degree-3 SH 3DGS PLY file (`59 x f32`).
pub const RAW_3DGS_PLY_BYTES_PER_SPLAT: usize = 236;
/// Raw byte size per Gaussian for SH0-only float attributes (`14 x f32`).
pub const RAW_SH0_BYTES_PER_SPLAT: usize = 56;
/// Raw byte size per Gaussian for SH0 + SH1 float attributes (`23 x f32`).
pub const RAW_SH1_BYTES_PER_SPLAT: usize = 92;

/// Standard 3D Gaussian Splatting (3DGS) record in right-handed metric object space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian3D {
    /// Gaussian mean `(x, y, z)` in metres.
    pub pos: [f32; 3],
    /// Log-scale `(ln(sx), ln(sy), ln(sz))` (metres in log space).
    pub scale: [f32; 3],
    /// Orientation quaternion `(w, x, y, z)` (normalized; canonicalized to `w >= 0` on decode).
    pub rot: [f32; 4],
    /// Logit opacity (`alpha = sigmoid(opacity)` in `(0, 1)`).
    pub opacity: f32,
    /// Degree-0 spherical harmonics base RGB.
    pub sh_dc: [f32; 3],
    /// Optional degree-1 spherical harmonics (`3` basis coefficients × RGB).
    pub sh_rest: Option<[[f32; 3]; 3]>,
}

impl Default for Gaussian3D {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            scale: [-4.0; 3],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: 0.0,
            sh_dc: [0.0; 3],
            sh_rest: None,
        }
    }
}

/// Configuration for Stage 1 pruning, Stage 2 spherical sorting, and Stage 3 atlas packing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasOptions {
    /// Coarse voxel grid resolution `G` per axis for Stage 1 pruning (`4..=64`, default `32`).
    pub grid_resolution: u32,
    /// Target retention ratio in `(0.0, 1.0]` when `target_splats` is `None` (default `0.5`).
    pub retention_ratio: f32,
    /// Explicit target splat budget `N_target` (overrides `retention_ratio` if `Some`).
    pub target_splats: Option<u32>,
    /// Silhouette importance boost weight for exterior cells with `< 6` occupied 6-neighbors.
    pub silhouette_weight: f32,
    /// Minimum splats retained per occupied exterior cell when budget allows (default `1`).
    pub min_per_boundary_cell: u32,
    /// Position quantization bit depth (`12..=16`, default `16`).
    pub pos_bits: u8,
    /// Use compact 24-bit smallest-three quaternion planes instead of 32-bit (default `false`).
    pub compact_rot: bool,
    /// Emit degree-1 spherical harmonics planes (`FLAG_HAS_SH1`, default `false`).
    pub include_sh1: bool,
    /// Explicit 2D spatial predictor for all planes, or `None` for automatic entropy-guided
    /// per-plane selection (`RAW` / `LEFT_DELTA` / `MED_2D`).
    pub predictor: Option<AtlasPredictor>,
    /// Plane entropy codec (`Zstd`, `Rans`, or `Raw`; default `Zstd`).
    pub plane_codec: PlaneCodec,
    /// Zstandard compression level (`1..=19`, default `6`) when `plane_codec == PlaneCodec::Zstd`.
    pub zstd_level: i32,
}

impl Default for AtlasOptions {
    fn default() -> Self {
        Self {
            grid_resolution: 32,
            retention_ratio: 0.5,
            target_splats: None,
            silhouette_weight: 2.0,
            min_per_boundary_cell: 1,
            pos_bits: 16,
            compact_rot: false,
            include_sh1: false,
            predictor: None,
            plane_codec: PlaneCodec::Zstd,
            zstd_level: 6,
        }
    }
}

impl AtlasOptions {
    /// Preset that disables Stage 1 pruning (`retention_ratio = 1.0`, keeping all input splats).
    pub fn no_pruning() -> Self {
        Self {
            retention_ratio: 1.0,
            ..Self::default()
        }
    }
}

/// Summary statistics and plane table metadata for an encoded or inspected `WSA1` atlas.
#[derive(Clone, Debug, PartialEq)]
pub struct AtlasInfo {
    pub header: AtlasHeader,
    pub input_splat_count: u32,
    pub kept_splat_count: u32,
    pub occupied_cells: u32,
    pub boundary_cells_total: u32,
    pub boundary_cells_retained: u32,
    pub total_uncompressed_plane_bytes: usize,
    pub total_compressed_plane_bytes: usize,
    pub encoded_bytes: usize,
    pub planes: Vec<PlaneTableEntry>,
}

/// Decoded `WSA1` object-centric 3DGS atlas.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAtlas {
    pub header: AtlasHeader,
    pub splats: Vec<Gaussian3D>,
}

impl DecodedAtlas {
    /// Number of decoded Gaussians.
    #[inline]
    pub fn splat_count(&self) -> usize {
        self.splats.len()
    }

    /// Flatten SH0 attributes into `14 * splat_count` `f32` values per splat:
    /// `[px, py, pz, sx, sy, sz, rw, rx, ry, rz, opacity, dc_r, dc_g, dc_b]`.
    pub fn to_flat_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.splats.len() * 14);
        for s in &self.splats {
            out.extend_from_slice(&s.pos);
            out.extend_from_slice(&s.scale);
            out.extend_from_slice(&s.rot);
            out.push(s.opacity);
            out.extend_from_slice(&s.sh_dc);
        }
        out
    }
}

/// Dummy `FrameEncoder` / `FrameDecoder` for `#![no_std]` callers encoding/decoding `RANS_PLANES`
/// or `Raw` `WSA1` containers without any Zstd backend.
pub struct NoZstdCodec;

impl FrameEncoder for NoZstdCodec {
    fn price(&mut self, _src: &[u8], _level: i32) -> Result<usize> {
        Err(Error::Invalid("Zstd encoder unavailable"))
    }
    fn compress(&mut self, _src: &[u8], _level: i32) -> Result<Vec<u8>> {
        Err(Error::Invalid("Zstd encoder unavailable"))
    }
    fn max_level(&self) -> i32 {
        0
    }
}

impl FrameDecoder for NoZstdCodec {
    fn decompress_exact(&mut self, _src: &[u8], _dst: &mut [u8]) -> Result<()> {
        Err(Error::Invalid("Zstd decoder unavailable"))
    }
    fn frame_content_size(&self, _src: &[u8]) -> Result<u64> {
        Err(Error::Invalid("Zstd decoder unavailable"))
    }
}

/// Parse and validate a `WSA1` container header and plane table without decompressing payloads.
pub fn inspect_atlas(data: &[u8]) -> Result<AtlasInfo> {
    let parsed = wire::parse_atlas_container(data)?;
    let mut total_uncompressed = 0usize;
    let mut total_compressed = 0usize;
    let mut planes = Vec::with_capacity(parsed.entries.len());
    for (entry, _) in parsed.entries {
        total_uncompressed += entry.uncompressed_len as usize;
        total_compressed += entry.compressed_len as usize;
        planes.push(entry);
    }
    Ok(AtlasInfo {
        header: parsed.header,
        input_splat_count: parsed.header.splat_count,
        kept_splat_count: parsed.header.splat_count,
        occupied_cells: 0,
        boundary_cells_total: 0,
        boundary_cells_retained: 0,
        total_uncompressed_plane_bytes: total_uncompressed,
        total_compressed_plane_bytes: total_compressed,
        encoded_bytes: data.len(),
        planes,
    })
}

/// Stage 3 standalone entry point using a caller-supplied [`FrameEncoder`] (useful for granular
/// stage benchmarking after [`prune_local_competition`] and [`spherical_sort_2d`]).
pub fn pack_ordered_atlas_with<E: FrameEncoder>(
    ordered: &[Gaussian3D],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
    encoder: &mut E,
) -> Result<(Vec<u8>, AtlasInfo)> {
    pack::pack_ordered_atlas(
        ordered,
        None,
        width,
        height,
        opts,
        ordered.len() as u32,
        0,
        0,
        0,
        Some(encoder),
    )
}

/// Stage 3 standalone entry point for `PlaneCodec::Rans` / `PlaneCodec::Raw` (zero Zstd dep).
pub fn pack_ordered_atlas_no_zstd(
    ordered: &[Gaussian3D],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
) -> Result<(Vec<u8>, AtlasInfo)> {
    let mut codec = NoZstdCodec;
    pack_ordered_atlas_with(ordered, width, height, opts, &mut codec)
}

/// Stage 3 standalone entry point using native `libzstd` (parallelized across planes under `rayon`).
#[cfg(feature = "zstd")]
pub fn pack_ordered_atlas(
    ordered: &[Gaussian3D],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
) -> Result<(Vec<u8>, AtlasInfo)> {
    #[cfg(feature = "rayon")]
    {
        pack::pack_ordered_atlas_parallel_zstd(
            ordered,
            None,
            width,
            height,
            opts,
            ordered.len() as u32,
            0,
            0,
            0,
        )
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = ZstdCodec::new()?;
        pack_ordered_atlas_with(ordered, width, height, opts, &mut codec)
    }
}

/// Stage 3 zero-copy indexed entry point using a caller-supplied [`FrameEncoder`], reading
/// `splats[order[slot]]` directly without copying `Vec<Gaussian3D>`.
pub fn pack_indexed_atlas_with<E: FrameEncoder>(
    splats: &[Gaussian3D],
    order: &[usize],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
    encoder: &mut E,
) -> Result<(Vec<u8>, AtlasInfo)> {
    pack::pack_ordered_atlas(
        splats,
        Some(order),
        width,
        height,
        opts,
        splats.len() as u32,
        0,
        0,
        0,
        Some(encoder),
    )
}

/// Stage 3 zero-copy indexed entry point for `PlaneCodec::Rans` / `PlaneCodec::Raw`.
pub fn pack_indexed_atlas_no_zstd(
    splats: &[Gaussian3D],
    order: &[usize],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
) -> Result<(Vec<u8>, AtlasInfo)> {
    let mut codec = NoZstdCodec;
    pack_indexed_atlas_with(splats, order, width, height, opts, &mut codec)
}

/// Stage 3 zero-copy indexed entry point using native `libzstd` (parallelized under `rayon`).
#[cfg(feature = "zstd")]
pub fn pack_indexed_atlas(
    splats: &[Gaussian3D],
    order: &[usize],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
) -> Result<(Vec<u8>, AtlasInfo)> {
    #[cfg(feature = "rayon")]
    {
        pack::pack_ordered_atlas_parallel_zstd(
            splats,
            Some(order),
            width,
            height,
            opts,
            splats.len() as u32,
            0,
            0,
            0,
        )
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = ZstdCodec::new()?;
        pack_indexed_atlas_with(splats, order, width, height, opts, &mut codec)
    }
}

/// Execute Stages 1 + 2 + 3 of the AtlasLC pipeline using a caller-supplied [`FrameEncoder`].
/// Zero-copy across stages (never gathers intermediate `Vec<Gaussian3D>`).
pub fn encode_atlas_with<E: FrameEncoder>(
    splats: &[Gaussian3D],
    opts: &AtlasOptions,
    encoder: &mut E,
) -> Result<(Vec<u8>, AtlasInfo)> {
    check(!splats.is_empty(), "Input splat cloud is empty")?;
    check(
        splats.len() <= MAX_RECORDS as usize,
        "Input splat count exceeds MAX_RECORDS",
    )?;
    check(
        opts.retention_ratio.is_finite() && opts.retention_ratio > 0.0 && opts.retention_ratio <= 1.0,
        "Invalid retention_ratio (expected in (0.0, 1.0])",
    )?;

    // Stage 1: coarse-cell local-competition pruning.
    let pruned = prune::prune_local_competition(splats, opts);

    // Stage 2: zero-copy indexed deterministic spherical conditional 2D rank ordering.
    let layout = sort::spherical_sort_2d_indexed(splats, &pruned.kept_indices);

    // Stage 3: zero-copy indexed collision-free 2D attribute atlas packing + compression.
    pack::pack_ordered_atlas(
        splats,
        Some(&layout.order),
        layout.width,
        layout.height,
        opts,
        splats.len() as u32,
        pruned.occupied_cells,
        pruned.boundary_cells_total,
        pruned.boundary_cells_retained,
        Some(encoder),
    )
}

/// Pure `#![no_std]` encoder for `PlaneCodec::Rans` or `PlaneCodec::Raw` (zero Zstd dependency).
pub fn encode_atlas_no_zstd(
    splats: &[Gaussian3D],
    opts: &AtlasOptions,
) -> Result<(Vec<u8>, AtlasInfo)> {
    let mut codec = NoZstdCodec;
    encode_atlas_with(splats, opts, &mut codec)
}

/// Pure `#![no_std]` decoder for `PlaneCodec::Rans` or `PlaneCodec::Raw` containers.
pub fn decode_atlas_no_zstd(data: &[u8]) -> Result<DecodedAtlas> {
    let mut codec = NoZstdCodec;
    decode_atlas_with(data, &mut codec)
}

/// Pure `#![no_std]` plane decoder for `PlaneCodec::Rans` or `PlaneCodec::Raw` containers.
pub fn decode_atlas_planes_no_zstd(data: &[u8]) -> Result<DecodedAtlasPlanes> {
    let mut codec = NoZstdCodec;
    decode_atlas_planes_with(data, &mut codec)
}

/// Pure `#![no_std]` entropy-only raw plane decoder for `PlaneCodec::Rans` or `PlaneCodec::Raw`.
pub fn decode_atlas_raw_planes_no_zstd(data: &[u8]) -> Result<DecodedRawAtlasPlanes> {
    let mut codec = NoZstdCodec;
    decode_atlas_raw_planes_with(data, &mut codec)
}

/// Encode `splats` into a `WSA1` container using the native `libzstd` backend (or rANS/Raw when
/// configured in `opts.plane_codec`). Zero-copy across Stages 1–3 and parallelized across
/// independent planes under `rayon`.
#[cfg(feature = "zstd")]
pub fn encode_atlas(splats: &[Gaussian3D], opts: &AtlasOptions) -> Result<(Vec<u8>, AtlasInfo)> {
    #[cfg(feature = "rayon")]
    {
        check(!splats.is_empty(), "Input splat cloud is empty")?;
        check(
            splats.len() <= MAX_RECORDS as usize,
            "Input splat count exceeds MAX_RECORDS",
        )?;
        check(
            opts.retention_ratio.is_finite()
                && opts.retention_ratio > 0.0
                && opts.retention_ratio <= 1.0,
            "Invalid retention_ratio (expected in (0.0, 1.0])",
        )?;
        let pruned = prune::prune_local_competition(splats, opts);
        let layout = sort::spherical_sort_2d_indexed(splats, &pruned.kept_indices);
        pack::pack_ordered_atlas_parallel_zstd(
            splats,
            Some(&layout.order),
            layout.width,
            layout.height,
            opts,
            splats.len() as u32,
            pruned.occupied_cells,
            pruned.boundary_cells_total,
            pruned.boundary_cells_retained,
        )
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = ZstdCodec::new()?;
        encode_atlas_with(splats, opts, &mut codec)
    }
}

/// Decode a `WSA1` container into [`DecodedAtlas`] using the native `libzstd` backend (and
/// built-in safe rANS for `RANS_PLANES`). Parallelized across independent planes under `rayon`.
#[cfg(feature = "zstd")]
pub fn decode_atlas(data: &[u8]) -> Result<DecodedAtlas> {
    let planes = decode_atlas_planes(data)?;
    let splats = planes.unpack_to_gaussians();
    Ok(DecodedAtlas {
        header: planes.header,
        splats,
    })
}

/// Decode a `WSA1` container into [`DecodedAtlasPlanes`] using the native `libzstd` backend.
#[cfg(feature = "zstd")]
pub fn decode_atlas_planes(data: &[u8]) -> Result<DecodedAtlasPlanes> {
    #[cfg(feature = "rayon")]
    {
        pack::decode_atlas_planes_parallel_zstd(data)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = ZstdCodec::new()?;
        decode_atlas_planes_with(data, &mut codec)
    }
}

/// Decode a `WSA1` container through entropy decompression ONLY (skipping CPU 2D inverse
/// prediction) using the native `libzstd` backend, ready for GPU `atlas_unpredict.wgsl`.
#[cfg(feature = "zstd")]
pub fn decode_atlas_raw_planes(data: &[u8]) -> Result<DecodedRawAtlasPlanes> {
    #[cfg(feature = "rayon")]
    {
        pack::decode_atlas_raw_planes_parallel_zstd(data)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = ZstdCodec::new()?;
        decode_atlas_raw_planes_with(data, &mut codec)
    }
}

/// Decode a `WSA1` container into [`DecodedAtlas`] using the pure-Rust `#![no_std]` `ruzstd`
/// backend (and built-in safe rANS for `RANS_PLANES`). Parallelized under `rayon`.
#[cfg(feature = "ruzstd")]
pub fn decode_atlas_ruzstd(data: &[u8]) -> Result<DecodedAtlas> {
    let planes = decode_atlas_planes_ruzstd(data)?;
    let splats = planes.unpack_to_gaussians();
    Ok(DecodedAtlas {
        header: planes.header,
        splats,
    })
}

/// Decode a `WSA1` container into [`DecodedAtlasPlanes`] using the pure-Rust `#![no_std]` `ruzstd`
/// backend (for `sub-windsplat-wasm` and `sub-windsplat-wgpu` consumers).
#[cfg(feature = "ruzstd")]
pub fn decode_atlas_planes_ruzstd(data: &[u8]) -> Result<DecodedAtlasPlanes> {
    #[cfg(feature = "rayon")]
    {
        pack::decode_atlas_planes_parallel_ruzstd(data)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = RuzstdDecoder::new();
        decode_atlas_planes_with(data, &mut codec)
    }
}

/// Decode a `WSA1` container through entropy decompression ONLY using pure-Rust `ruzstd`
/// (and built-in safe rANS), ready for WebGPU `atlas_unpredict.wgsl` without CPU unpredict.
#[cfg(feature = "ruzstd")]
pub fn decode_atlas_raw_planes_ruzstd(data: &[u8]) -> Result<DecodedRawAtlasPlanes> {
    #[cfg(feature = "rayon")]
    {
        pack::decode_atlas_raw_planes_parallel_ruzstd(data)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let mut codec = RuzstdDecoder::new();
        decode_atlas_raw_planes_with(data, &mut codec)
    }
}

// --- Orientation & quaternion verification utilities ---

/// Convert a unit quaternion `(w, x, y, z)` to its `3 x 3` row-major rotation matrix `R`.
pub fn quaternion_to_rotation_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [w, x, y, z] = pack::canonicalize_quat(q);
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Determinant `det(R)` of a `3 x 3` matrix (must be `+1.0` for proper right-handed rotations).
pub fn rotation_matrix_det(m: &[[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Absolute dot product `|dot(a, b)|` between two normalized quaternions (`1.0` = identical).
pub fn quaternion_dot_abs(a: [f32; 4], b: [f32; 4]) -> f32 {
    let qa = pack::canonicalize_quat(a);
    let qb = pack::canonicalize_quat(b);
    (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]).abs()
}

// --- Deterministic synthetic 3DGS object generator (porous canopy shell + trunk) ---

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// Generate a deterministic synthetic object-centric 3DGS asset (porous asymmetric outer canopy
/// shell, dense opaque interior core, and cylindrical trunk) for testing and benchmarking.
///
/// The asset intentionally combines high-opacity redundant interior splats (~45%) with lower-
/// opacity porous exterior shell splats (~55%) so silhouette-preserving pruning can be directly
/// measured against naive global top-k opacity pruning.
pub fn generate_synthetic_canopy_asset(
    count: usize,
    seed: u64,
    include_sh1: bool,
) -> Vec<Gaussian3D> {
    let mut rng = seed ^ 0xA71A_51C0_0000_0001;
    let mut out = Vec::with_capacity(count);

    let trunk_count = count * 15 / 100;
    let core_count = count * 30 / 100;
    let shell_count = count - trunk_count - core_count;

    // 1. Cylindrical trunk along Z in [-1.8, 0.2] m (high opacity, smooth bark shading).
    for i in 0..trunk_count {
        let u = (i as f32 + rand_f32(&mut rng)) / (trunk_count.max(1) as f32);
        let z = -1.8 + 2.0 * u;
        let angle = rand_f32(&mut rng) * TAU;
        let (sa, ca) = math::sin_cos_f32(angle);
        let r_base = 0.22 - 0.06 * u;
        let r = r_base * (0.75 + 0.25 * rand_f32(&mut rng));
        let pos = [r * ca, r * sa, z];
        let scale = [
            math::ln_f32(0.025 + 0.01 * rand_f32(&mut rng)),
            math::ln_f32(0.025 + 0.01 * rand_f32(&mut rng)),
            math::ln_f32(0.060 + 0.02 * rand_f32(&mut rng)),
        ];
        let (s_half, c_half) = math::sin_cos_f32(0.5 * angle);
        let rot = pack::canonicalize_quat([c_half, 0.0, 0.0, s_half]);
        let opacity = 2.4 + 1.4 * rand_f32(&mut rng);
        let shade = 0.12 * ca + 0.08 * u;
        let sh_dc = [0.35 + shade, 0.22 + shade * 0.7, 0.14 + shade * 0.4];
        let sh_rest = include_sh1.then_some([
            [0.08 * ca, 0.05 * ca, 0.03 * ca],
            [0.06 * sa, 0.04 * sa, 0.02 * sa],
            [0.04 * u, 0.03 * u, 0.02 * u],
        ]);
        out.push(Gaussian3D {
            pos,
            scale,
            rot,
            opacity,
            sh_dc,
            sh_rest,
        });
    }

    // 2. Dense opaque interior canopy volume centered at (0.05, -0.04, 1.15) m (redundant core).
    let center = [0.05f32, -0.04, 1.15];
    for _ in 0..core_count {
        let u = rand_f32(&mut rng);
        let cos_t = 1.0 - 2.0 * rand_f32(&mut rng);
        let sin_t = math::sqrt_f32((1.0 - cos_t * cos_t).max(0.0));
        let phi = rand_f32(&mut rng) * TAU;
        let (sp, cp) = math::sin_cos_f32(phi);
        let r = 0.10 + 0.75 * math::exp_f32(math::ln_f32(u.max(1e-6)) / 3.0);
        let pos = [
            center[0] + r * sin_t * cp,
            center[1] + r * sin_t * sp,
            center[2] + r * cos_t * 0.88,
        ];
        let base_s = math::ln_f32(0.030 + 0.015 * rand_f32(&mut rng));
        let scale = [base_s, base_s * 0.96, base_s * 1.04];
        let (sh, ch) = math::sin_cos_f32(0.5 * phi);
        let rot = pack::canonicalize_quat([ch, 0.15 * sin_t * cp, 0.15 * sin_t * sp, sh]);
        let opacity = 1.8 + 1.8 * rand_f32(&mut rng);
        let sh_dc = [
            0.14 + 0.10 * cos_t,
            0.34 + 0.14 * cos_t,
            0.12 + 0.06 * cp,
        ];
        let sh_rest = include_sh1.then_some([
            [0.05 * cp, 0.09 * cp, 0.03 * cp],
            [0.04 * sp, 0.08 * sp, 0.03 * sp],
            [0.06 * cos_t, 0.10 * cos_t, 0.04 * cos_t],
        ]);
        out.push(Gaussian3D {
            pos,
            scale,
            rot,
            opacity,
            sh_dc,
            sh_rest,
        });
    }

    // 3. Hollow porous asymmetric outer canopy shell (r in [0.95, 1.75] m, semi-translucent fine
    //    foliage silhouette splats that global top-k opacity pruning would erode).
    for _ in 0..shell_count {
        let cos_t = 1.0 - 2.0 * rand_f32(&mut rng);
        let sin_t = math::sqrt_f32((1.0 - cos_t * cos_t).max(0.0));
        let phi = rand_f32(&mut rng) * TAU;
        let (sp, cp) = math::sin_cos_f32(phi);
        let (s3, c3) = math::sin_cos_f32(3.0 * phi);
        let (s2, _) = math::sin_cos_f32(2.0 * cos_t);
        let lobe = 1.25 + 0.24 * c3 * sin_t + 0.16 * s2 + 0.10 * s3 * cos_t;
        let shell_r = (lobe + 0.16 * (rand_f32(&mut rng) - 0.5)).clamp(0.92, 1.78);
        let pos = [
            center[0] + shell_r * 1.10 * sin_t * cp,
            center[1] + shell_r * 0.94 * sin_t * sp,
            center[2] + shell_r * 0.86 * cos_t,
        ];
        let base_s = math::ln_f32(0.015 + 0.010 * rand_f32(&mut rng));
        let scale = [base_s, base_s + 0.12, base_s - 0.18];
        let (sh, ch) = math::sin_cos_f32(0.5 * phi);
        let rot = pack::canonicalize_quat([
            ch * 0.92,
            0.25 * sin_t * cp,
            0.25 * sin_t * sp,
            sh * 0.92,
        ]);
        let opacity = -0.8 + 1.8 * rand_f32(&mut rng);
        let sun = 0.5 + 0.5 * cos_t;
        let sh_dc = [
            0.18 + 0.22 * sun + 0.05 * cp,
            0.42 + 0.28 * sun + 0.06 * sp,
            0.14 + 0.12 * sun,
        ];
        let sh_rest = include_sh1.then_some([
            [0.07 * cp, 0.12 * cp, 0.04 * cp],
            [0.06 * sp, 0.11 * sp, 0.04 * sp],
            [0.09 * sun, 0.15 * sun, 0.05 * sun],
        ]);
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
