//! Portable `wgpu` WGSL GPU compute reconstructor for WindSplat (`WSP6`) frames.
//!
//! Takes the CPU-prepared [`ComputeSite`] and [`ComputePatch`] slices produced by
//! [`sub_windsplat_core::ComputeInput::prepare`] and executes the full reconstruction
//! pipeline on the GPU using baseline portable WGSL (zero subgroup requirements, zero
//! decoupled-lookback spin-waits — runs identically across Vulkan, Metal, DX12, and WebGPU):
//!
//! 1. **Stage 1 (`site_scan.wgsl` + `array_scan.wgsl`)** — hierarchical reduce-scan-add
//!    segmented prefix scans for `slope` (`dx`, `dy`) and `depth` (`z`) over base sites
//!    (`0..split`) and then ink sites (`split..count`). Temporal `reference != 0` resets
//!    slope runs only, preserving exact depth continuity.
//! 2. **Stage 2 (`radix.wgsl` + `array_scan.wgsl`)** — 19-bit stable LSD radix sort
//!    (`7 + 7 + 5` bits, 128 bins) over compact 8-byte `(key, idx)` pairs using
//!    deterministic 4 KiB shared-memory bitmasks, leaving 24-byte `ComputeSite` stationary.
//! 3. **Stage 3 (`pack.wgsl`)** — deterministic last-wins `ComputePatch` replacement replay
//!    via `atomicMax` and direct packing into a 16-byte-per-splat `array<vec4<u32>>`
//!    GPU-resident storage buffer (`STORAGE | COPY_SRC | VERTEX`).
//!
//! Use [`WgpuReconstructor`] for simple single-slot frame reconstruction or
//! [`WgpuRingReconstructor`] for multi-slot double/triple-buffered CPU↔GPU pipelining
//! where frame `N + 1` uploads and executes in an independent slot while frame `N` is
//! still in flight or being rendered.

use std::fmt;
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::{ComputeFrame, ComputePatch, ComputeSite, MAX_RECORDS};

mod atlas;
mod atlas_encode;
mod atlas_sort;

pub use atlas::{
    AtlasReconstructor, RenderGaussian, ATLAS_DEQUANT_WGSL, ATLAS_UNPACK_WGSL, ATLAS_UNPREDICT_WGSL,
};
pub use atlas_encode::{
    AtlasGpuEncoder, GpuEncodeMetricsOutput, GpuInputGaussian, GpuSplatMetrics,
    ATLAS_GPU_ENCODE_WGSL,
};
pub use atlas_sort::{
    AtlasDepthSorter, SortCameraParams, ATLAS_DEPTH_KEYS_WGSL, ATLAS_RADIX_SORT_WGSL,
};

/// Stage 1 WGSL source: segmented inclusive scan over `ComputeSite` slopes and depths.
pub const SITE_SCAN_WGSL: &str = include_str!("shaders/site_scan.wgsl");
/// Hierarchical array prefix scan WGSL source (monoid & u32 exclusive/inclusive).
pub const ARRAY_SCAN_WGSL: &str = include_str!("shaders/array_scan.wgsl");
/// Stage 2 WGSL source: 19-bit stable LSD radix sort (`7 + 7 + 5` bits).
pub const RADIX_WGSL: &str = include_str!("shaders/radix.wgsl");
/// Stage 3 WGSL source: deterministic last-wins `ComputePatch` replay and `Point` pack.
pub const PACK_WGSL: &str = include_str!("shaders/pack.wgsl");

/// All WGSL shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("site_scan.wgsl", SITE_SCAN_WGSL),
    ("array_scan.wgsl", ARRAY_SCAN_WGSL),
    ("radix.wgsl", RADIX_WGSL),
    ("pack.wgsl", PACK_WGSL),
    ("atlas_unpredict.wgsl", ATLAS_UNPREDICT_WGSL),
    ("atlas_unpack.wgsl", ATLAS_UNPACK_WGSL),
    ("atlas_dequant.wgsl", ATLAS_DEQUANT_WGSL),
    ("atlas_depth_keys.wgsl", ATLAS_DEPTH_KEYS_WGSL),
    ("atlas_radix_sort.wgsl", ATLAS_RADIX_SORT_WGSL),
    ("atlas_gpu_encode.wgsl", ATLAS_GPU_ENCODE_WGSL),
];

/// Default number of ring slots used by [`WgpuRingReconstructor::new`] (double-buffered).
pub const DEFAULT_RING_SLOTS: usize = 2;

const WG_SIZE: u32 = 256;
const MAX_PARAM_SLOTS: usize = 64;
const INITIAL_SITE_CAP: usize = 256;
const INITIAL_PATCH_CAP: usize = 64;
const INITIAL_ANCHOR_CAP: usize = 256;

const _: () = {
    assert!(size_of::<ComputeSite>() == 24);
    assert!(align_of::<ComputeSite>() == 4);
    assert!(size_of::<ComputePatch>() == 8);
    assert!(align_of::<ComputePatch>() == 4);
    assert!(MAX_RECORDS <= 0x7fff_ffff);
};

/// Error returned by [`WgpuReconstructor`] and [`WgpuRingReconstructor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    /// Caller-supplied frame slices or metadata failed validation.
    InvalidInput(&'static str),
    /// GPU staging buffer readback failed.
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid GPU compute input: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for WgpuError {}

/// Borrowed frame payload produced by [`sub_windsplat_core::ComputeInput::prepare`].
#[derive(Clone, Copy, Debug)]
pub struct ComputeFrameRef<'a> {
    /// Prepared 24-byte GPU site descriptors (`sites.len() >= frame.count`).
    pub sites: &'a [ComputeSite],
    /// Tie-break painter-order replacement patches (`patches.len() >= frame.patches`).
    pub patches: &'a [ComputePatch],
    /// Frame metadata returned by `ComputeInput::prepare`.
    pub frame: ComputeFrame,
    /// Must match the `device_depth` flag passed to `ComputeInput::prepare`.
    pub device_depth: bool,
}

/// Opaque token identifying a latched keyframe anchor in a [`WgpuRingReconstructor`].
///
/// Returned by [`SlotOutput::anchor_token`]. Pass it to
/// [`WgpuRingReconstructor::submit_delta_against`] (or its `_trusted` / `_for_readback`
/// variants) to bind a delta frame explicitly to a specific keyframe anchor across GOP
/// transitions and reject stale or mismatched anchors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorToken {
    ring_id: u64,
    anchor_slot: usize,
    generation: u64,
    anchor_count: u32,
}

impl AnchorToken {
    /// Zero-based keyframe anchor ring slot index.
    #[inline]
    pub fn anchor_slot(&self) -> usize {
        self.anchor_slot
    }

    /// Valid site count of the latched keyframe associated with this token.
    #[inline]
    pub fn anchor_count(&self) -> u32 {
        self.anchor_count
    }
}

/// Handle describing a frame submitted into one slot of [`WgpuRingReconstructor`].
///
/// Does not borrow the reconstructor, so callers can submit frame `N + 1` into the
/// next ring slot while keeping frame `N`'s handle around for rendering or readback.
/// Carries the owning ring identity, slot generation, readback flag, and anchor token
/// so stale, already-consumed, non-readback, or foreign-ring handles are rejected cleanly.
#[derive(Debug)]
pub struct SlotOutput {
    ring_id: u64,
    slot: usize,
    generation: u64,
    count: u32,
    anchor_slot: usize,
    anchor_generation: u64,
    anchor_count: u32,
    #[cfg(not(target_arch = "wasm32"))]
    readback_enabled: bool,
    submission: Option<wgpu::SubmissionIndex>,
}

impl SlotOutput {
    /// Zero-based ring slot index that holds this frame's GPU buffers.
    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Number of valid packed 16-byte splat records written to the slot's output buffer.
    #[inline]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Zero-based keyframe anchor ring slot associated with this frame.
    #[inline]
    pub fn anchor_slot(&self) -> usize {
        self.anchor_slot
    }

    /// Token identifying the keyframe anchor latched or referenced by this frame, or
    /// `None` if this was a `device_depth = false` delta submitted before any keyframe.
    #[inline]
    pub fn anchor_token(&self) -> Option<AnchorToken> {
        if self.anchor_generation == 0 {
            None
        } else {
            Some(AnchorToken {
                ring_id: self.ring_id,
                anchor_slot: self.anchor_slot,
                generation: self.anchor_generation,
                anchor_count: self.anchor_count,
            })
        }
    }

    /// Queue submission index for this frame, or `None` when `count == 0`.
    #[inline]
    pub fn submission(&self) -> Option<&wgpu::SubmissionIndex> {
        self.submission.as_ref()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanParams {
    offset: u32,
    len: u32,
    mode: u32,
    anchor_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArrayScanParams {
    len: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RadixParams {
    n: u32,
    shift: u32,
    mask: u32,
    num_tiles: u32,
    device_depth: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackParams {
    n: u32,
    patch_count: u32,
    _pad0: u32,
    _pad1: u32,
}

struct Pipelines {
    site_scan_bgl: wgpu::BindGroupLayout,
    site_scan_local: wgpu::ComputePipeline,
    site_scan_apply: wgpu::ComputePipeline,

    array_scan_bgl: wgpu::BindGroupLayout,
    array_scan_local: wgpu::ComputePipeline,
    array_scan_add: wgpu::ComputePipeline,

    radix_bgl: wgpu::BindGroupLayout,
    init_keys: wgpu::ComputePipeline,
    radix_histogram: wgpu::ComputePipeline,
    radix_scatter: wgpu::ComputePipeline,

    pack_bgl: wgpu::BindGroupLayout,
    patch_mark: wgpu::ComputePipeline,
    patch_apply: wgpu::ComputePipeline,
    pack_points: wgpu::ComputePipeline,
}

struct AnchorSlot {
    cap: usize,
    buffer: wgpu::Buffer,
    generation: u64,
    count: u32,
}

struct RingSlot {
    site_cap: usize,
    patch_cap: usize,
    last_count: u32,
    generation: u64,
    #[cfg(not(target_arch = "wasm32"))]
    readback_ready: bool,

    param_buf: wgpu::Buffer,
    sites: wgpu::Buffer,
    patches: wgpu::Buffer,
    surfaces: wgpu::Buffer,
    scan_vals: wgpu::Buffer,
    block_sums: wgpu::Buffer,
    patch_win: wgpu::Buffer,
    output: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    readback: Option<wgpu::Buffer>,

    /// One pre-built Stage 1 bind group per keyframe anchor buffer in the anchor ring.
    /// Avoids any per-frame bind group allocation across keyframe transitions.
    bg_site_scan: Vec<wgpu::BindGroup>,
    bg_array_block_sums: wgpu::BindGroup,
    bg_array_tile_hists: wgpu::BindGroup,
    bg_array_lvl1: wgpu::BindGroup,
    bg_array_lvl2: wgpu::BindGroup,
    bg_radix_a_to_b: wgpu::BindGroup,
    bg_radix_b_to_a: wgpu::BindGroup,
    bg_pack: wgpu::BindGroup,
}

struct ParamWriter<'a> {
    staging: &'a mut Vec<u8>,
    stride: u32,
}

impl ParamWriter<'_> {
    #[inline]
    fn push<T: Pod>(&mut self, value: &T) -> u32 {
        let offset = self.staging.len() as u32;
        let bytes = bytemuck::bytes_of(value);
        debug_assert!(bytes.len() <= self.stride as usize);
        self.staging.extend_from_slice(bytes);
        self.staging
            .resize(offset as usize + self.stride as usize, 0);
        debug_assert!(
            self.staging.len() <= MAX_PARAM_SLOTS * self.stride as usize,
            "exceeded MAX_PARAM_SLOTS uniform ring capacity"
        );
        offset
    }
}

type BufferSize = NonZeroU64;

fn uniform_entry(binding: u32, size: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: BufferSize::new(size as u64),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn param_binding(buffer: &wgpu::Buffer, size: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset: 0,
        size: BufferSize::new(size as u64),
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_storage_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
        mapped_at_creation: false,
    })
}

#[cfg(target_has_atomic = "64")]
fn next_ring_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_RING_ID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(target_has_atomic = "64"))]
fn next_ring_id() -> u64 {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_RING_ID: AtomicUsize = AtomicUsize::new(1);
    NEXT_RING_ID.fetch_add(1, Ordering::Relaxed) as u64
}

#[inline]
fn clamp_capacity(requested: usize, min_cap: usize) -> usize {
    let max_cap = MAX_RECORDS as usize;
    requested.clamp(min_cap.min(max_cap), max_cap)
}

#[inline]
fn next_clamped_capacity(needed: usize) -> usize {
    let max_cap = MAX_RECORDS as usize;
    let bounded = needed.clamp(1, max_cap);
    bounded
        .checked_next_power_of_two()
        .map_or(max_cap, |p| p.min(max_cap))
}

#[inline]
fn checked_buf_bytes(count: usize, elem_size: usize) -> Result<u64, WgpuError> {
    let bytes = u64::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(elem_size as u64))
        .ok_or(WgpuError::InvalidInput("GPU buffer byte size overflow"))?;
    Ok(bytes.max(16))
}

#[inline]
fn clamped_buf_bytes(count: usize, elem_size: usize) -> u64 {
    (count as u64).saturating_mul(elem_size as u64).max(16)
}

fn create_anchor_slot(device: &wgpu::Device, cap: usize) -> AnchorSlot {
    let cap = clamp_capacity(cap, 1);
    let buffer = create_storage_buf(
        device,
        "subwsp-anchor-surfaces",
        clamped_buf_bytes(cap, 4),
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    AnchorSlot {
        cap,
        buffer,
        generation: 0,
        count: 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn create_site_scan_bg(
    device: &wgpu::Device,
    pipelines: &Pipelines,
    param_buf: &wgpu::Buffer,
    sites: &wgpu::Buffer,
    anchor_surfaces: &wgpu::Buffer,
    surfaces: &wgpu::Buffer,
    scan_vals: &wgpu::Buffer,
    block_sums: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("subwsp-bg-site-scan"),
        layout: &pipelines.site_scan_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: param_binding(param_buf, size_of::<ScanParams>()),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sites.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: anchor_surfaces.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: surfaces.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: scan_vals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: block_sums.as_entire_binding(),
            },
        ],
    })
}

fn sites_as_bytes(sites: &[ComputeSite]) -> &[u8] {
    // SAFETY: `ComputeSite` is `#[repr(C)]` with 6 `u32` fields (size 24, align 4, no padding).
    unsafe { std::slice::from_raw_parts(sites.as_ptr().cast::<u8>(), std::mem::size_of_val(sites)) }
}

fn patches_as_bytes(patches: &[ComputePatch]) -> &[u8] {
    // SAFETY: `ComputePatch` is `#[repr(C)]` with 2 `u32` fields (size 8, align 4, no padding).
    unsafe {
        std::slice::from_raw_parts(
            patches.as_ptr().cast::<u8>(),
            std::mem::size_of_val(patches),
        )
    }
}

/// O(1) metadata & slice length checks required by both validated and trusted paths.
#[inline]
fn validate_metadata(input: &ComputeFrameRef<'_>, anchor_count: u32) -> Result<(), WgpuError> {
    let count = input.frame.count;
    let split = input.frame.split;
    let patch_count = input.frame.patches;

    if count > MAX_RECORDS {
        return Err(WgpuError::InvalidInput("frame count exceeds MAX_RECORDS"));
    }
    if patch_count > MAX_RECORDS {
        return Err(WgpuError::InvalidInput("patch count exceeds MAX_RECORDS"));
    }
    if split > count {
        return Err(WgpuError::InvalidInput("frame split exceeds count"));
    }
    if input.sites.len() < count as usize {
        return Err(WgpuError::InvalidInput(
            "sites slice shorter than frame.count",
        ));
    }
    if input.patches.len() < patch_count as usize {
        return Err(WgpuError::InvalidInput(
            "patches slice shorter than frame.patches",
        ));
    }
    if !input.frame.key && input.device_depth && anchor_count == 0 {
        return Err(WgpuError::InvalidInput(
            "delta frame with device_depth requires a prior keyframe reconstruction",
        ));
    }
    Ok(())
}

/// Branchless 4x-unrolled base-site scan without reference checks (`device_depth == false`).
#[inline]
fn scan_base_no_ref(sites: &[ComputeSite]) -> (u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 |= c[0].link;
        l1 |= c[1].link;
        l2 |= c[2].link;
        l3 |= c[3].link;
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_or = (l0 | l1) | (l2 | l3);
    for s in rem {
        shape_or |= s.shape;
        link_or |= s.link;
    }
    (shape_or, link_or)
}

/// Branchless 4x-unrolled base-site scan for keyframes (`device_depth == true`, `ref == 0`).
#[inline]
fn scan_base_key_ref(sites: &[ComputeSite]) -> (u32, u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let (mut r0, mut r1, mut r2, mut r3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 |= c[0].link;
        l1 |= c[1].link;
        l2 |= c[2].link;
        l3 |= c[3].link;
        r0 |= c[0].reference;
        r1 |= c[1].reference;
        r2 |= c[2].reference;
        r3 |= c[3].reference;
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_or = (l0 | l1) | (l2 | l3);
    let mut ref_or = (r0 | r1) | (r2 | r3);
    for s in rem {
        shape_or |= s.shape;
        link_or |= s.link;
        ref_or |= s.reference;
    }
    (shape_or, link_or, ref_or)
}

/// Branchless 4x-unrolled base-site scan for delta frames (`device_depth == true`, `ref <= anchor_count`).
#[inline]
fn scan_base_delta_ref(sites: &[ComputeSite]) -> (u32, u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let (mut r0, mut r1, mut r2, mut r3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 |= c[0].link;
        l1 |= c[1].link;
        l2 |= c[2].link;
        l3 |= c[3].link;
        r0 = r0.max(c[0].reference);
        r1 = r1.max(c[1].reference);
        r2 = r2.max(c[2].reference);
        r3 = r3.max(c[3].reference);
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_or = (l0 | l1) | (l2 | l3);
    let mut ref_max = r0.max(r1).max(r2.max(r3));
    for s in rem {
        shape_or |= s.shape;
        link_or |= s.link;
        ref_max = ref_max.max(s.reference);
    }
    (shape_or, link_or, ref_max)
}

/// Branchless 4x-unrolled ink-site scan without reference checks (`device_depth == false`).
#[inline]
fn scan_ink_no_ref(sites: &[ComputeSite]) -> (u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 = l0.max(c[0].link & 0x00ff_ffff);
        l1 = l1.max(c[1].link & 0x00ff_ffff);
        l2 = l2.max(c[2].link & 0x00ff_ffff);
        l3 = l3.max(c[3].link & 0x00ff_ffff);
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_max = l0.max(l1).max(l2.max(l3));
    for s in rem {
        shape_or |= s.shape;
        link_max = link_max.max(s.link & 0x00ff_ffff);
    }
    (shape_or, link_max)
}

/// Branchless 4x-unrolled ink-site scan for keyframes (`device_depth == true`, `ref == 0`).
#[inline]
fn scan_ink_key_ref(sites: &[ComputeSite]) -> (u32, u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let (mut r0, mut r1, mut r2, mut r3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 = l0.max(c[0].link & 0x00ff_ffff);
        l1 = l1.max(c[1].link & 0x00ff_ffff);
        l2 = l2.max(c[2].link & 0x00ff_ffff);
        l3 = l3.max(c[3].link & 0x00ff_ffff);
        r0 |= c[0].reference;
        r1 |= c[1].reference;
        r2 |= c[2].reference;
        r3 |= c[3].reference;
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_max = l0.max(l1).max(l2.max(l3));
    let mut ref_or = (r0 | r1) | (r2 | r3);
    for s in rem {
        shape_or |= s.shape;
        link_max = link_max.max(s.link & 0x00ff_ffff);
        ref_or |= s.reference;
    }
    (shape_or, link_max, ref_or)
}

/// Branchless 4x-unrolled ink-site scan for delta frames (`device_depth == true`, `ref <= anchor_count`).
#[inline]
fn scan_ink_delta_ref(sites: &[ComputeSite]) -> (u32, u32, u32) {
    let (mut s0, mut s1, mut s2, mut s3) = (0u32, 0u32, 0u32, 0u32);
    let (mut l0, mut l1, mut l2, mut l3) = (0u32, 0u32, 0u32, 0u32);
    let (mut r0, mut r1, mut r2, mut r3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = sites.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        s0 |= c[0].shape;
        s1 |= c[1].shape;
        s2 |= c[2].shape;
        s3 |= c[3].shape;
        l0 = l0.max(c[0].link & 0x00ff_ffff);
        l1 = l1.max(c[1].link & 0x00ff_ffff);
        l2 = l2.max(c[2].link & 0x00ff_ffff);
        l3 = l3.max(c[3].link & 0x00ff_ffff);
        r0 = r0.max(c[0].reference);
        r1 = r1.max(c[1].reference);
        r2 = r2.max(c[2].reference);
        r3 = r3.max(c[3].reference);
    }
    let mut shape_or = (s0 | s1) | (s2 | s3);
    let mut link_max = l0.max(l1).max(l2.max(l3));
    let mut ref_max = r0.max(r1).max(r2.max(r3));
    for s in rem {
        shape_or |= s.shape;
        link_max = link_max.max(s.link & 0x00ff_ffff);
        ref_max = ref_max.max(s.reference);
    }
    (shape_or, link_max, ref_max)
}

/// Branchless 4x-unrolled patch bounds check (`p.to < count && p.from < count`).
#[inline]
fn patches_out_of_bounds(patches: &[ComputePatch], count: u32) -> bool {
    if patches.is_empty() {
        return false;
    }
    let (mut m0, mut m1, mut m2, mut m3) = (0u32, 0u32, 0u32, 0u32);
    let chunks = patches.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        m0 = m0.max(c[0].to.max(c[0].from));
        m1 = m1.max(c[1].to.max(c[1].from));
        m2 = m2.max(c[2].to.max(c[2].from));
        m3 = m3.max(c[3].to.max(c[3].from));
    }
    let mut max_idx = m0.max(m1).max(m2.max(m3));
    for p in rem {
        max_idx = max_idx.max(p.to.max(p.from));
    }
    max_idx >= count
}

/// Validate frame counts, slice lengths, depth groups, patch indices, link indices,
/// and anchor references before uploading to GPU buffers.
///
/// Uses branchless bitwise-OR and unsigned-max accumulators across separate base/ink
/// slices so valid frames incur zero per-site branch mispredictions.
fn validate_frame_input(input: &ComputeFrameRef<'_>, anchor_count: u32) -> Result<(), WgpuError> {
    validate_metadata(input, anchor_count)?;

    let count = input.frame.count as usize;
    let split = input.frame.split as usize;
    let patch_count = input.frame.patches as usize;

    let base_sites = &input.sites[..split];
    let ink_sites = &input.sites[split..count];

    let shape_or: u32;
    let base_link_or: u32;
    let ink_link_max: u32;

    if !input.device_depth {
        let (bs, bl) = scan_base_no_ref(base_sites);
        let (is, il) = if ink_sites.is_empty() {
            (0, 0)
        } else {
            scan_ink_no_ref(ink_sites)
        };
        shape_or = bs | is;
        base_link_or = bl;
        ink_link_max = il;
    } else if input.frame.key {
        let (bs, bl, br) = scan_base_key_ref(base_sites);
        let (is, il, ir) = if ink_sites.is_empty() {
            (0, 0, 0)
        } else {
            scan_ink_key_ref(ink_sites)
        };
        shape_or = bs | is;
        base_link_or = bl;
        ink_link_max = il;
        if (br | ir) != 0 {
            return Err(WgpuError::InvalidInput(
                "keyframe site must not carry non-zero anchor reference",
            ));
        }
    } else {
        let (bs, bl, br) = scan_base_delta_ref(base_sites);
        let (is, il, ir) = if ink_sites.is_empty() {
            (0, 0, 0)
        } else {
            scan_ink_delta_ref(ink_sites)
        };
        shape_or = bs | is;
        base_link_or = bl;
        ink_link_max = il;
        if br.max(ir) > anchor_count {
            return Err(WgpuError::InvalidInput(
                "site reference exceeds latched anchor count",
            ));
        }
    }

    // `(s.shape & 0xff) >= 8` iff `(s.shape & 0xf8) != 0`.
    if (shape_or & 0xf8) != 0 {
        return Err(WgpuError::InvalidInput("site depth group exceeds 7"));
    }
    if (base_link_or & 0x00ff_ffff) != 0 {
        return Err(WgpuError::InvalidInput("base site has non-zero link"));
    }
    if ink_link_max > input.frame.split {
        return Err(WgpuError::InvalidInput("ink site link exceeds split"));
    }
    if patches_out_of_bounds(&input.patches[..patch_count], input.frame.count) {
        return Err(WgpuError::InvalidInput("patch index out of bounds"));
    }

    Ok(())
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let site_scan_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-site-scan"),
            source: wgpu::ShaderSource::Wgsl(SITE_SCAN_WGSL.into()),
        });
        let array_scan_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-array-scan"),
            source: wgpu::ShaderSource::Wgsl(ARRAY_SCAN_WGSL.into()),
        });
        let radix_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-radix"),
            source: wgpu::ShaderSource::Wgsl(RADIX_WGSL.into()),
        });
        let pack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-pack"),
            source: wgpu::ShaderSource::Wgsl(PACK_WGSL.into()),
        });

        let site_scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-site-scan-bgl"),
            entries: &[
                uniform_entry(0, size_of::<ScanParams>()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let site_scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-site-scan-pl"),
            bind_group_layouts: &[&site_scan_bgl],
            push_constant_ranges: &[],
        });

        let array_scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-array-scan-bgl"),
            entries: &[
                uniform_entry(0, size_of::<ArrayScanParams>()),
                storage_entry(1, false),
                storage_entry(2, false),
            ],
        });
        let array_scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-array-scan-pl"),
            bind_group_layouts: &[&array_scan_bgl],
            push_constant_ranges: &[],
        });

        let radix_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-radix-bgl"),
            entries: &[
                uniform_entry(0, size_of::<RadixParams>()),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let radix_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-radix-pl"),
            bind_group_layouts: &[&radix_bgl],
            push_constant_ranges: &[],
        });

        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-pack-bgl"),
            entries: &[
                uniform_entry(0, size_of::<PackParams>()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-pack-pl"),
            bind_group_layouts: &[&pack_bgl],
            push_constant_ranges: &[],
        });

        Self {
            site_scan_local: create_pipeline(
                device,
                "subwsp-site-scan-local",
                &site_scan_pl,
                &site_scan_mod,
                "site_scan_local",
            ),
            site_scan_apply: create_pipeline(
                device,
                "subwsp-site-scan-apply",
                &site_scan_pl,
                &site_scan_mod,
                "site_scan_apply",
            ),
            site_scan_bgl,

            array_scan_local: create_pipeline(
                device,
                "subwsp-array-scan-local",
                &array_scan_pl,
                &array_scan_mod,
                "array_scan_local",
            ),
            array_scan_add: create_pipeline(
                device,
                "subwsp-array-scan-add",
                &array_scan_pl,
                &array_scan_mod,
                "array_scan_add",
            ),
            array_scan_bgl,

            init_keys: create_pipeline(
                device,
                "subwsp-init-keys",
                &radix_pl,
                &radix_mod,
                "init_keys",
            ),
            radix_histogram: create_pipeline(
                device,
                "subwsp-radix-histogram",
                &radix_pl,
                &radix_mod,
                "radix_histogram",
            ),
            radix_scatter: create_pipeline(
                device,
                "subwsp-radix-scatter",
                &radix_pl,
                &radix_mod,
                "radix_scatter",
            ),
            radix_bgl,

            patch_mark: create_pipeline(
                device,
                "subwsp-patch-mark",
                &pack_pl,
                &pack_mod,
                "patch_mark",
            ),
            patch_apply: create_pipeline(
                device,
                "subwsp-patch-apply",
                &pack_pl,
                &pack_mod,
                "patch_apply",
            ),
            pack_points: create_pipeline(
                device,
                "subwsp-pack-points",
                &pack_pl,
                &pack_mod,
                "pack_points",
            ),
            pack_bgl,
        }
    }
}

impl RingSlot {
    fn allocate(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        param_stride: u32,
        anchors: &[AnchorSlot],
        site_cap: usize,
        patch_cap: usize,
        existing_param_buf: Option<wgpu::Buffer>,
    ) -> Self {
        let site_cap = clamp_capacity(site_cap, 1);
        let patch_cap = clamp_capacity(patch_cap, 1);
        let num_tiles = site_cap.div_ceil(WG_SIZE as usize).max(1);
        let tile_hist_elems = num_tiles
            .checked_mul(128)
            .expect("radix histogram size overflow")
            .max(1);
        let lvl1_elems = tile_hist_elems.div_ceil(WG_SIZE as usize).max(1);
        let lvl2_elems = lvl1_elems.div_ceil(WG_SIZE as usize).max(1);

        let param_buf = existing_param_buf.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-params"),
                size: (MAX_PARAM_SLOTS as u64)
                    .checked_mul(u64::from(param_stride))
                    .expect("uniform param buffer size overflow"),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let sites = create_storage_buf(
            device,
            "subwsp-sites",
            clamped_buf_bytes(site_cap, size_of::<ComputeSite>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let patches = create_storage_buf(
            device,
            "subwsp-patches",
            clamped_buf_bytes(patch_cap, size_of::<ComputePatch>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let surfaces = create_storage_buf(
            device,
            "subwsp-surfaces",
            clamped_buf_bytes(site_cap, 4),
            wgpu::BufferUsages::COPY_SRC,
        );
        let scan_vals = create_storage_buf(
            device,
            "subwsp-scan-vals",
            clamped_buf_bytes(site_cap, 4),
            wgpu::BufferUsages::empty(),
        );
        let block_sums = create_storage_buf(
            device,
            "subwsp-block-sums",
            clamped_buf_bytes(num_tiles, 4),
            wgpu::BufferUsages::empty(),
        );
        let lvl1 = create_storage_buf(
            device,
            "subwsp-scan-lvl1",
            clamped_buf_bytes(lvl1_elems, 4),
            wgpu::BufferUsages::empty(),
        );
        let lvl2 = create_storage_buf(
            device,
            "subwsp-scan-lvl2",
            clamped_buf_bytes(lvl2_elems, 4),
            wgpu::BufferUsages::empty(),
        );
        let lvl3 = create_storage_buf(device, "subwsp-scan-lvl3", 16, wgpu::BufferUsages::empty());
        let pairs_a = create_storage_buf(
            device,
            "subwsp-pairs-a",
            clamped_buf_bytes(site_cap, 8),
            wgpu::BufferUsages::empty(),
        );
        let pairs_b = create_storage_buf(
            device,
            "subwsp-pairs-b",
            clamped_buf_bytes(site_cap, 8),
            wgpu::BufferUsages::empty(),
        );
        let tile_hists = create_storage_buf(
            device,
            "subwsp-tile-hists",
            clamped_buf_bytes(tile_hist_elems, 4),
            wgpu::BufferUsages::empty(),
        );
        let patch_win = create_storage_buf(
            device,
            "subwsp-patch-win",
            clamped_buf_bytes(site_cap, 4),
            wgpu::BufferUsages::COPY_DST,
        );
        let output = create_storage_buf(
            device,
            "subwsp-output",
            clamped_buf_bytes(site_cap, 16),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
        );

        let bg_site_scan = anchors
            .iter()
            .map(|a| {
                create_site_scan_bg(
                    device,
                    pipelines,
                    &param_buf,
                    &sites,
                    &a.buffer,
                    &surfaces,
                    &scan_vals,
                    &block_sums,
                )
            })
            .collect();

        let mk_array_bg = |label: &str, data: &wgpu::Buffer, sums: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.array_scan_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_binding(&param_buf, size_of::<ArrayScanParams>()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sums.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_array_block_sums = mk_array_bg("subwsp-bg-array-block-sums", &block_sums, &lvl1);
        let bg_array_tile_hists = mk_array_bg("subwsp-bg-array-tile-hists", &tile_hists, &lvl1);
        let bg_array_lvl1 = mk_array_bg("subwsp-bg-array-lvl1", &lvl1, &lvl2);
        let bg_array_lvl2 = mk_array_bg("subwsp-bg-array-lvl2", &lvl2, &lvl3);

        let mk_radix_bg = |label: &str, pairs_in: &wgpu::Buffer, pairs_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.radix_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_binding(&param_buf, size_of::<RadixParams>()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sites.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: surfaces.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pairs_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pairs_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tile_hists.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_radix_a_to_b = mk_radix_bg("subwsp-bg-radix-a-to-b", &pairs_a, &pairs_b);
        let bg_radix_b_to_a = mk_radix_bg("subwsp-bg-radix-b-to-a", &pairs_b, &pairs_a);

        let bg_pack = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-bg-pack"),
            layout: &pipelines.pack_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_binding(&param_buf, size_of::<PackParams>()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sites.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surfaces.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: patches.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: patch_win.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pairs_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: output.as_entire_binding(),
                },
            ],
        });

        Self {
            site_cap,
            patch_cap,
            last_count: 0,
            generation: 0,
            #[cfg(not(target_arch = "wasm32"))]
            readback_ready: false,
            param_buf,
            sites,
            patches,
            surfaces,
            scan_vals,
            block_sums,
            patch_win,
            output,
            #[cfg(not(target_arch = "wasm32"))]
            readback: None,
            bg_site_scan,
            bg_array_block_sums,
            bg_array_tile_hists,
            bg_array_lvl1,
            bg_array_lvl2,
            bg_radix_a_to_b,
            bg_radix_b_to_a,
            bg_pack,
        }
    }

    fn rebuild_site_scan_bg_for_anchor(
        &mut self,
        device: &wgpu::Device,
        pipelines: &Pipelines,
        anchor_idx: usize,
        anchor_buffer: &wgpu::Buffer,
    ) {
        self.bg_site_scan[anchor_idx] = create_site_scan_bg(
            device,
            pipelines,
            &self.param_buf,
            &self.sites,
            anchor_buffer,
            &self.surfaces,
            &self.scan_vals,
            &self.block_sums,
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_readback(&mut self, device: &wgpu::Device) {
        let required_bytes = clamped_buf_bytes(self.site_cap, 16);
        let need_alloc = match &self.readback {
            Some(buf) => buf.size() < required_bytes,
            None => true,
        };
        if need_alloc {
            self.readback = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-readback"),
                size: required_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
    }
}

/// Multi-slot double/triple-buffered CPU↔GPU pipelined `WSP6` reconstructor.
///
/// Shares one set of compiled WGSL pipelines across `slots` independent per-slot
/// buffer rings (`sites`, `patches`, `surfaces`, scratch buffers, uniforms, `output`,
/// and lazy native readback buffers) plus a matching round-robin keyframe
/// `anchor_surfaces` ring.
///
/// Because each keyframe advances the anchor ring slot (`key_seq % slots`), a newly
/// submitted keyframe in slot `N + 1` never overwrites an anchor buffer still being
/// read by an in-flight delta frame in slot `N` (for up to `slots` overlapping frames
/// in flight).
///
/// Standard [`Self::submit_slot`] calls expect strict GOP order (each delta references
/// the most recently submitted keyframe). Callers that interleave frames across GOPs
/// can pass a keyframe's [`AnchorToken`] from [`SlotOutput::anchor_token`] into
/// [`Self::submit_delta_against`] to bind explicitly and reject stale anchors.
pub struct WgpuRingReconstructor {
    ring_id: u64,
    device: wgpu::Device,
    owning_queue: Option<wgpu::Queue>,
    pipelines: Pipelines,
    param_stride: u32,
    param_staging: Vec<u8>,
    slots: Vec<RingSlot>,
    anchors: Vec<AnchorSlot>,
    next_slot: usize,
    key_seq: u64,
    active_anchor: usize,
    anchor_count: u32,
}

impl WgpuRingReconstructor {
    /// Pre-compile all WGSL pipelines and allocate a double-buffered
    /// ([`DEFAULT_RING_SLOTS`]) GPU ring.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_slots(device, DEFAULT_RING_SLOTS)
    }

    /// Pre-compile all WGSL pipelines and allocate a GPU ring with `slots` independent
    /// frame slots (clamped to at least 1; 2 for double-buffering, 3 for triple-buffering).
    pub fn with_slots(device: &wgpu::Device, slots: usize) -> Self {
        Self::with_capacity(device, slots, INITIAL_SITE_CAP, INITIAL_PATCH_CAP)
    }

    /// Pre-compile all WGSL pipelines and allocate a GPU ring with `slots` independent
    /// frame slots pre-sized to `site_cap` sites and `patch_cap` patches per slot
    /// (clamped to `[INITIAL_*, MAX_RECORDS]`), avoiding mid-playback buffer reallocations
    /// when maximum frame counts are known.
    pub fn with_capacity(
        device: &wgpu::Device,
        slots: usize,
        site_cap: usize,
        patch_cap: usize,
    ) -> Self {
        let slot_count = slots.max(1);
        let site_cap = clamp_capacity(site_cap, INITIAL_SITE_CAP);
        let patch_cap = clamp_capacity(patch_cap, INITIAL_PATCH_CAP);
        let anchor_cap = clamp_capacity(site_cap, INITIAL_ANCHOR_CAP);
        let param_stride = device.limits().min_uniform_buffer_offset_alignment.max(256);

        let pipelines = Pipelines::new(device);
        let anchors: Vec<AnchorSlot> = (0..slot_count)
            .map(|_| create_anchor_slot(device, anchor_cap))
            .collect();
        let ring_slots: Vec<RingSlot> = (0..slot_count)
            .map(|_| {
                RingSlot::allocate(
                    device,
                    &pipelines,
                    param_stride,
                    &anchors,
                    site_cap,
                    patch_cap,
                    None,
                )
            })
            .collect();

        Self {
            ring_id: next_ring_id(),
            device: device.clone(),
            owning_queue: None,
            pipelines,
            param_stride,
            param_staging: Vec::with_capacity(MAX_PARAM_SLOTS * param_stride as usize),
            slots: ring_slots,
            anchors,
            next_slot: 0,
            key_seq: 0,
            active_anchor: 0,
            anchor_count: 0,
        }
    }

    /// Number of independent ring slots managed by this reconstructor.
    #[inline]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this reconstructor",
            ));
        }
        Ok(())
    }

    #[inline]
    fn validate_queue(&self, queue: &wgpu::Queue) -> Result<(), WgpuError> {
        if let Some(expected) = &self.owning_queue {
            if queue != expected {
                return Err(WgpuError::InvalidInput(
                    "wgpu::Queue does not match the queue bound to this reconstructor",
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn validate_slot_handle(&self, out: &SlotOutput) -> Result<&RingSlot, WgpuError> {
        if out.ring_id != self.ring_id {
            return Err(WgpuError::InvalidInput(
                "slot handle belongs to a different WgpuRingReconstructor",
            ));
        }
        let Some(slot) = self.slots.get(out.slot) else {
            return Err(WgpuError::InvalidInput("slot index out of bounds"));
        };
        if slot.generation != out.generation {
            return Err(WgpuError::InvalidInput(
                "slot handle is stale (slot was reused by a newer submission)",
            ));
        }
        Ok(slot)
    }

    #[inline]
    fn validate_anchor_token(&self, token: AnchorToken) -> Result<(usize, u32, u64), WgpuError> {
        if token.ring_id != self.ring_id {
            return Err(WgpuError::InvalidInput(
                "anchor token belongs to a different WgpuRingReconstructor",
            ));
        }
        let Some(anchor) = self.anchors.get(token.anchor_slot) else {
            return Err(WgpuError::InvalidInput("anchor slot index out of bounds"));
        };
        if token.generation == 0 || anchor.generation != token.generation {
            return Err(WgpuError::InvalidInput(
                "anchor token is stale (overwritten by a newer keyframe)",
            ));
        }
        Ok((token.anchor_slot, anchor.count, anchor.generation))
    }

    /// GPU-resident packed output buffer (`array<vec4<u32>>`, 16 bytes per splat)
    /// for the specified ring `slot`.
    #[inline]
    pub fn output_buffer(&self, slot: usize) -> &wgpu::Buffer {
        &self.slots[slot].output
    }

    /// Validated accessor returning the GPU-resident output buffer for a live [`SlotOutput`].
    ///
    /// Returns [`WgpuError::InvalidInput`] if `out` belongs to another reconstructor or
    /// its slot has already been reused by a newer submission.
    #[inline]
    pub fn output_buffer_for(&self, out: &SlotOutput) -> Result<&wgpu::Buffer, WgpuError> {
        Ok(&self.validate_slot_handle(out)?.output)
    }

    /// GPU-resident reconstructed `surfaces` buffer for the specified ring `slot`.
    #[inline]
    pub fn surfaces_buffer(&self, slot: usize) -> &wgpu::Buffer {
        &self.slots[slot].surfaces
    }

    /// GPU-resident anchor `surfaces` buffer for the specified `anchor_slot`.
    #[inline]
    pub fn anchor_surfaces_buffer(&self, anchor_slot: usize) -> &wgpu::Buffer {
        &self.anchors[anchor_slot].buffer
    }

    /// Currently active keyframe anchor ring slot index.
    #[inline]
    pub fn active_anchor_slot(&self) -> usize {
        self.active_anchor
    }

    /// Token for the currently active keyframe anchor, or `None` before any keyframe
    /// has been submitted.
    #[inline]
    pub fn active_anchor_token(&self) -> Option<AnchorToken> {
        let anchor = &self.anchors[self.active_anchor];
        if anchor.generation == 0 {
            None
        } else {
            Some(AnchorToken {
                ring_id: self.ring_id,
                anchor_slot: self.active_anchor,
                generation: anchor.generation,
                anchor_count: anchor.count,
            })
        }
    }

    /// Number of valid splat records written by the most recent submission to `slot`.
    #[inline]
    pub fn slot_count(&self, slot: usize) -> u32 {
        self.slots[slot].last_count
    }

    fn ensure_slot_and_anchor_capacity(
        &mut self,
        slot_idx: usize,
        anchor_idx: usize,
        sites_need: usize,
        patches_need: usize,
        is_key: bool,
    ) {
        // Grow target keyframe anchor buffer first without disturbing any other anchor slot
        // that might still be read by an overlapping in-flight delta frame.
        if is_key && sites_need > self.anchors[anchor_idx].cap {
            let new_anchor_cap = next_clamped_capacity(sites_need);
            self.anchors[anchor_idx] = create_anchor_slot(&self.device, new_anchor_cap);
            let anchor_buf = &self.anchors[anchor_idx].buffer;
            for slot in &mut self.slots {
                slot.rebuild_site_scan_bg_for_anchor(
                    &self.device,
                    &self.pipelines,
                    anchor_idx,
                    anchor_buf,
                );
            }
        }

        let slot = &self.slots[slot_idx];
        let need_site_grow = sites_need > slot.site_cap;
        let need_patch_grow = patches_need > slot.patch_cap;
        if !need_site_grow && !need_patch_grow {
            return;
        }

        let new_site_cap = if need_site_grow {
            next_clamped_capacity(sites_need)
        } else {
            slot.site_cap
        };
        let new_patch_cap = if need_patch_grow {
            next_clamped_capacity(patches_need)
        } else {
            slot.patch_cap
        };

        // Reallocate only `slot_idx`; all other ring slots and anchor buffers stay untouched.
        let prev_last_count = self.slots[slot_idx].last_count;
        let prev_generation = self.slots[slot_idx].generation;
        let mut rebuilt = RingSlot::allocate(
            &self.device,
            &self.pipelines,
            self.param_stride,
            &self.anchors,
            new_site_cap,
            new_patch_cap,
            None,
        );
        rebuilt.last_count = prev_last_count;
        rebuilt.generation = prev_generation;
        self.slots[slot_idx] = rebuilt;
    }

    /// Encode a hierarchical scan over `bg_lvl0` (`len` elements, `mode` in `0..=3`).
    fn encode_array_scan<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        pipelines: &'a Pipelines,
        slot: &'a RingSlot,
        bg_lvl0: &'a wgpu::BindGroup,
        params: &mut ParamWriter<'_>,
        len: u32,
        mode: u32,
    ) {
        if len == 0 {
            return;
        }
        let b1 = len.div_ceil(WG_SIZE);
        let off0 = params.push(&ArrayScanParams {
            len,
            mode,
            _pad0: 0,
            _pad1: 0,
        });
        pass.set_pipeline(&pipelines.array_scan_local);
        pass.set_bind_group(0, bg_lvl0, &[off0]);
        pass.dispatch_workgroups(b1, 1, 1);

        if b1 > 1 {
            let upper_mode = if mode == 2 { 3 } else { mode };
            let b2 = b1.div_ceil(WG_SIZE);
            let off1 = params.push(&ArrayScanParams {
                len: b1,
                mode: upper_mode,
                _pad0: 0,
                _pad1: 0,
            });
            pass.set_pipeline(&pipelines.array_scan_local);
            pass.set_bind_group(0, &slot.bg_array_lvl1, &[off1]);
            pass.dispatch_workgroups(b2, 1, 1);

            if b2 > 1 {
                let b3 = b2.div_ceil(WG_SIZE);
                debug_assert_eq!(b3, 1, "3-level scan supports up to 16,777,216 elements");
                let off2 = params.push(&ArrayScanParams {
                    len: b2,
                    mode: upper_mode,
                    _pad0: 0,
                    _pad1: 0,
                });
                pass.set_pipeline(&pipelines.array_scan_local);
                pass.set_bind_group(0, &slot.bg_array_lvl2, &[off2]);
                pass.dispatch_workgroups(b3, 1, 1);

                pass.set_pipeline(&pipelines.array_scan_add);
                pass.set_bind_group(0, &slot.bg_array_lvl1, &[off1]);
                pass.dispatch_workgroups(b2, 1, 1);
            }

            pass.set_pipeline(&pipelines.array_scan_add);
            pass.set_bind_group(0, bg_lvl0, &[off0]);
            pass.dispatch_workgroups(b1, 1, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_site_scan<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        pipelines: &'a Pipelines,
        slot: &'a RingSlot,
        bg_site_scan: &'a wgpu::BindGroup,
        params: &mut ParamWriter<'_>,
        offset: u32,
        len: u32,
        mode: u32,
        anchor_count: u32,
    ) {
        if len == 0 {
            return;
        }
        let num_blocks = len.div_ceil(WG_SIZE);
        let scan_off = params.push(&ScanParams {
            offset,
            len,
            mode,
            anchor_count,
        });

        pass.set_pipeline(&pipelines.site_scan_local);
        pass.set_bind_group(0, bg_site_scan, &[scan_off]);
        pass.dispatch_workgroups(num_blocks, 1, 1);

        if num_blocks > 1 {
            Self::encode_array_scan(
                pass,
                pipelines,
                slot,
                &slot.bg_array_block_sums,
                params,
                num_blocks,
                mode,
            );
        }

        pass.set_pipeline(&pipelines.site_scan_apply);
        pass.set_bind_group(0, bg_site_scan, &[scan_off]);
        pass.dispatch_workgroups(num_blocks, 1, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_slot_impl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
        explicit_anchor: Option<AnchorToken>,
        validate_elements: bool,
        #[cfg(not(target_arch = "wasm32"))] copy_readback: bool,
    ) -> Result<SlotOutput, WgpuError> {
        self.validate_device(device)?;
        self.validate_queue(queue)?;

        let (anchor_slot, resolved_anchor_count, resolved_anchor_gen) =
            if let Some(token) = explicit_anchor {
                if input.frame.key {
                    return Err(WgpuError::InvalidInput(
                        "submit_delta_against requires a delta frame (frame.key == false)",
                    ));
                }
                self.validate_anchor_token(token)?
            } else if input.frame.key {
                (
                    (self.key_seq as usize) % self.anchors.len(),
                    self.anchor_count,
                    self.key_seq.wrapping_add(1),
                )
            } else {
                let a = &self.anchors[self.active_anchor];
                (self.active_anchor, self.anchor_count, a.generation)
            };

        if validate_elements {
            validate_frame_input(input, resolved_anchor_count)?;
        } else {
            validate_metadata(input, resolved_anchor_count)?;
        }

        if self.owning_queue.is_none() {
            self.owning_queue = Some(queue.clone());
        }

        let count = input.frame.count;
        let split = input.frame.split;
        let patch_count = input.frame.patches;

        let slot_idx = self.next_slot;
        self.next_slot = (slot_idx + 1) % self.slots.len();

        if count == 0 {
            let slot = &mut self.slots[slot_idx];
            slot.last_count = 0;
            slot.generation = slot.generation.wrapping_add(1);
            let slot_gen = slot.generation;
            #[cfg(not(target_arch = "wasm32"))]
            {
                slot.readback_ready = copy_readback;
            }
            let out_anchor_count = if input.frame.key {
                self.key_seq = self.key_seq.wrapping_add(1);
                let new_gen = self.key_seq;
                self.anchors[anchor_slot].generation = new_gen;
                self.anchors[anchor_slot].count = 0;
                self.active_anchor = anchor_slot;
                self.anchor_count = 0;
                0
            } else {
                resolved_anchor_count
            };
            return Ok(SlotOutput {
                ring_id: self.ring_id,
                slot: slot_idx,
                generation: slot_gen,
                count: 0,
                anchor_slot,
                anchor_generation: resolved_anchor_gen,
                anchor_count: out_anchor_count,
                #[cfg(not(target_arch = "wasm32"))]
                readback_enabled: copy_readback,
                submission: None,
            });
        }

        self.ensure_slot_and_anchor_capacity(
            slot_idx,
            anchor_slot,
            count as usize,
            patch_count as usize,
            input.frame.key,
        );

        #[cfg(not(target_arch = "wasm32"))]
        if copy_readback {
            self.slots[slot_idx].ensure_readback(&self.device);
        }

        let scan_anchor_limit = if input.frame.key {
            0
        } else {
            resolved_anchor_count
        };

        let slot = &self.slots[slot_idx];
        let active_sites = &input.sites[..count as usize];
        queue.write_buffer(&slot.sites, 0, sites_as_bytes(active_sites));
        if patch_count > 0 {
            let active_patches = &input.patches[..patch_count as usize];
            queue.write_buffer(&slot.patches, 0, patches_as_bytes(active_patches));
        }

        self.param_staging.clear();
        let num_tiles = count.div_ceil(WG_SIZE);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("subwsp-reconstruct"),
            });

        // Clear patch winner scratch before the single fused compute pass so Stages 1–3
        // execute without splitting into multiple compute passes.
        if patch_count > 0 {
            encoder.clear_buffer(&slot.patch_win, 0, Some(u64::from(count) * 4));
        }

        {
            let mut params = ParamWriter {
                staging: &mut self.param_staging,
                stride: self.param_stride,
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-reconstruct-pass"),
                timestamp_writes: None,
            });

            // Stage 1: device-side slope & depth prefix scans (base 0..split, then ink split..count).
            if input.device_depth {
                let bg_site_scan = &slot.bg_site_scan[anchor_slot];
                if split > 0 {
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        slot,
                        bg_site_scan,
                        &mut params,
                        0,
                        split,
                        0, // slope
                        scan_anchor_limit,
                    );
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        slot,
                        bg_site_scan,
                        &mut params,
                        0,
                        split,
                        1, // depth
                        scan_anchor_limit,
                    );
                }
                let ink_len = count - split;
                if ink_len > 0 {
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        slot,
                        bg_site_scan,
                        &mut params,
                        split,
                        ink_len,
                        0, // slope
                        scan_anchor_limit,
                    );
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        slot,
                        bg_site_scan,
                        &mut params,
                        split,
                        ink_len,
                        1, // depth
                        scan_anchor_limit,
                    );
                }
            }

            // Stage 2: init (key, idx) pairs + 3-pass 19-bit stable LSD radix sort (7 + 7 + 5 bits).
            let init_off = params.push(&RadixParams {
                n: count,
                shift: 0,
                mask: 0,
                num_tiles,
                device_depth: u32::from(input.device_depth),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let pass0_off = params.push(&RadixParams {
                n: count,
                shift: 0,
                mask: 127,
                num_tiles,
                device_depth: u32::from(input.device_depth),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let pass1_off = params.push(&RadixParams {
                n: count,
                shift: 7,
                mask: 127,
                num_tiles,
                device_depth: u32::from(input.device_depth),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let pass2_off = params.push(&RadixParams {
                n: count,
                shift: 14,
                mask: 31,
                num_tiles,
                device_depth: u32::from(input.device_depth),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let pack_off = params.push(&PackParams {
                n: count,
                patch_count,
                _pad0: 0,
                _pad1: 0,
            });

            // Write initial (key, i) into pairs_a (bg_radix_b_to_a has pairs_out = pairs_a).
            pass.set_pipeline(&self.pipelines.init_keys);
            pass.set_bind_group(0, &slot.bg_radix_b_to_a, &[init_off]);
            pass.dispatch_workgroups(num_tiles, 1, 1);

            let radix_passes = [
                (pass0_off, 128u32, true),  // pairs_a -> pairs_b
                (pass1_off, 128u32, false), // pairs_b -> pairs_a
                (pass2_off, 32u32, true),   // pairs_a -> pairs_b
            ];
            for (r_off, bins, a_to_b) in radix_passes {
                let bg = if a_to_b {
                    &slot.bg_radix_a_to_b
                } else {
                    &slot.bg_radix_b_to_a
                };
                pass.set_pipeline(&self.pipelines.radix_histogram);
                pass.set_bind_group(0, bg, &[r_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);

                Self::encode_array_scan(
                    &mut pass,
                    &self.pipelines,
                    slot,
                    &slot.bg_array_tile_hists,
                    &mut params,
                    bins * num_tiles,
                    2, // exclusive u32 sum
                );

                pass.set_pipeline(&self.pipelines.radix_scatter);
                pass.set_bind_group(0, bg, &[r_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);
            }

            // Stage 3: deterministic last-wins ComputePatch replay + pack into vec4<u32>.
            if patch_count > 0 {
                let patch_wgs = patch_count.div_ceil(WG_SIZE);
                pass.set_pipeline(&self.pipelines.patch_mark);
                pass.set_bind_group(0, &slot.bg_pack, &[pack_off]);
                pass.dispatch_workgroups(patch_wgs, 1, 1);

                pass.set_pipeline(&self.pipelines.patch_apply);
                pass.set_bind_group(0, &slot.bg_pack, &[pack_off]);
                pass.dispatch_workgroups(patch_wgs, 1, 1);
            }
            pass.set_pipeline(&self.pipelines.pack_points);
            pass.set_bind_group(0, &slot.bg_pack, &[pack_off]);
            pass.dispatch_workgroups(num_tiles, 1, 1);
        }

        // Latch keyframe surfaces into the dedicated anchor ring slot after compute finishes
        // (covers both device_depth = true from Stage 1 and device_depth = false from init_keys).
        if input.frame.key {
            encoder.copy_buffer_to_buffer(
                &slot.surfaces,
                0,
                &self.anchors[anchor_slot].buffer,
                0,
                u64::from(count) * 4,
            );
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_readback {
            let readback = slot
                .readback
                .as_ref()
                .expect("readback buffer initialized above");
            encoder.copy_buffer_to_buffer(&slot.output, 0, readback, 0, u64::from(count) * 16);
        }

        queue.write_buffer(&slot.param_buf, 0, &self.param_staging);
        let submission = queue.submit(Some(encoder.finish()));

        let slot_mut = &mut self.slots[slot_idx];
        slot_mut.last_count = count;
        slot_mut.generation = slot_mut.generation.wrapping_add(1);
        let slot_gen = slot_mut.generation;
        #[cfg(not(target_arch = "wasm32"))]
        {
            slot_mut.readback_ready = copy_readback;
        }

        let out_anchor_count = if input.frame.key {
            self.key_seq = self.key_seq.wrapping_add(1);
            let new_gen = self.key_seq;
            self.anchors[anchor_slot].generation = new_gen;
            self.anchors[anchor_slot].count = count;
            self.active_anchor = anchor_slot;
            self.anchor_count = count;
            count
        } else {
            resolved_anchor_count
        };

        Ok(SlotOutput {
            ring_id: self.ring_id,
            slot: slot_idx,
            generation: slot_gen,
            count,
            anchor_slot,
            anchor_generation: resolved_anchor_gen,
            anchor_count: out_anchor_count,
            #[cfg(not(target_arch = "wasm32"))]
            readback_enabled: copy_readback,
            submission: Some(submission),
        })
    }

    /// Validate and submit a prepared `WSP6` frame into the next available ring slot.
    ///
    /// Returns immediately without stalling the GPU, allowing callers to overlap
    /// CPU `ComputeInput::prepare` for frame `N + 1` with GPU execution of frame `N`.
    ///
    /// Assumes strict GOP order: delta frames reference the most recently submitted
    /// keyframe. To submit deltas out of GOP order against an earlier still-live
    /// keyframe, use [`Self::submit_delta_against`].
    pub fn submit_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.submit_slot_impl(device, queue, input, None, true, false)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.submit_slot_impl(device, queue, input, None, true)
        }
    }

    /// Submit a trusted `WSP6` frame into the next ring slot, skipping the `O(N)`
    /// per-site and per-patch CPU validation scan.
    ///
    /// Intended for inputs produced directly by [`sub_windsplat_core::ComputeInput::prepare`].
    /// All `O(1)` metadata/slice bounds are still enforced on the CPU and all WGSL
    /// storage buffer accesses are bounds-guarded on the GPU, so malformed inputs remain
    /// memory-safe (though bit-exact output is only guaranteed for valid `WSP6` inputs).
    pub fn submit_slot_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.submit_slot_impl(device, queue, input, None, false, false)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.submit_slot_impl(device, queue, input, None, false)
        }
    }

    /// Validate and submit a delta `WSP6` frame explicitly bound to the keyframe
    /// identified by `anchor` (obtained from [`SlotOutput::anchor_token`]).
    ///
    /// Returns [`WgpuError::InvalidInput`] if `input.frame.key` is `true`, if `anchor`
    /// belongs to another reconstructor, or if `anchor`'s keyframe slot has already been
    /// overwritten by `>= slots()` subsequent keyframes.
    pub fn submit_delta_against(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        anchor: AnchorToken,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.submit_slot_impl(device, queue, input, Some(anchor), true, false)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.submit_slot_impl(device, queue, input, Some(anchor), true)
        }
    }

    /// Trusted variant of [`Self::submit_delta_against`] skipping the `O(N)` CPU scan.
    pub fn submit_delta_against_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        anchor: AnchorToken,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.submit_slot_impl(device, queue, input, Some(anchor), false, false)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.submit_slot_impl(device, queue, input, Some(anchor), false)
        }
    }

    /// Validate and submit a prepared `WSP6` frame into the next ring slot, fusing the
    /// output-to-staging readback copy into the same command encoder.
    ///
    /// Pair with [`Self::readback_slot`] after submitting subsequent frames into other
    /// ring slots to overlap CPU preparation, GPU compute, and host readback.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_slot_for_readback(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        self.submit_slot_impl(device, queue, input, None, true, true)
    }

    /// Trusted variant of [`Self::submit_slot_for_readback`] skipping the `O(N)` CPU scan.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_slot_for_readback_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        self.submit_slot_impl(device, queue, input, None, false, true)
    }

    /// Validate and submit a delta `WSP6` frame bound to `anchor`, fusing the
    /// output-to-staging readback copy into the same command encoder.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_delta_for_readback_against(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        anchor: AnchorToken,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        self.submit_slot_impl(device, queue, input, Some(anchor), true, true)
    }

    /// Trusted variant of [`Self::submit_delta_for_readback_against`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_delta_for_readback_against_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        anchor: AnchorToken,
        input: &ComputeFrameRef<'_>,
    ) -> Result<SlotOutput, WgpuError> {
        self.submit_slot_impl(device, queue, input, Some(anchor), false, true)
    }

    /// Wait for the GPU submission associated with a live `out` handle on native backends.
    ///
    /// Returns [`WgpuError::InvalidInput`] if `device` does not match the reconstructor's
    /// owning device, or if `out` belongs to another reconstructor or its slot has already
    /// been reused by a newer submission.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_slot(&self, device: &wgpu::Device, out: &SlotOutput) -> Result<(), WgpuError> {
        self.validate_device(device)?;
        let _ = self.validate_slot_handle(out)?;
        if let Some(sub) = &out.submission {
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(sub.clone()));
        }
        Ok(())
    }

    /// Map and read back the exact `out.count() * 16` little-endian `Point` bytes from a
    /// live slot previously submitted with [`Self::submit_slot_for_readback`] (or its
    /// `_trusted` / `_against` variants).
    ///
    /// Takes `&mut self` to prevent concurrent `map_async` calls on the same slot,
    /// validates owning device, ring identity, slot generation, and readback readiness
    /// before consuming the readback handle, and only calls `unmap()` when `map_async`
    /// actually succeeded (dropping failed/aborted staging buffers without unmapping an
    /// `Idle` buffer).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_slot(
        &mut self,
        device: &wgpu::Device,
        out: &SlotOutput,
    ) -> Result<Vec<u8>, WgpuError> {
        self.validate_device(device)?;
        if out.ring_id != self.ring_id {
            return Err(WgpuError::InvalidInput(
                "slot handle belongs to a different WgpuRingReconstructor",
            ));
        }
        let Some(slot) = self.slots.get_mut(out.slot) else {
            return Err(WgpuError::InvalidInput("slot index out of bounds"));
        };
        if slot.generation != out.generation {
            return Err(WgpuError::InvalidInput(
                "slot handle is stale (slot was reused by a newer submission)",
            ));
        }
        if !out.readback_enabled || !slot.readback_ready {
            return Err(WgpuError::InvalidInput(
                "slot was not submitted for readback or was already consumed",
            ));
        }
        slot.readback_ready = false;

        let count = out.count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count, 16)?;
        let readback = slot.readback.take().ok_or(WgpuError::ReadbackFailed(
            "slot readback staging buffer missing",
        ))?;

        let slice = readback.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        if let Some(sub) = &out.submission {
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

                let bytes = {
                    let _unmap_guard = UnmapGuard { buf: &readback };
                    let data = slice.get_mapped_range();
                    let bytes = data.to_vec();
                    drop(data);
                    bytes
                };
                slot.readback = Some(readback);
                Ok(bytes)
            }
            Ok(Err(_)) => {
                // `map_async` failed: buffer remains Idle in wgpu-core, so drop it without
                // calling `unmap()` and leave `slot.readback = None` to allocate cleanly next time.
                drop(readback);
                Err(WgpuError::ReadbackFailed("buffer map_async failed"))
            }
            Err(e) => {
                drop(readback);
                Err(e)
            }
        }
    }

    /// Reconstruct a prepared `WSP6` frame in the next ring slot and synchronously read
    /// back the exact `frame.count * 16` little-endian `Point` bytes into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reconstruct_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<Vec<u8>, WgpuError> {
        let out = self.submit_slot_for_readback(device, queue, input)?;
        self.readback_slot(device, &out)
    }

    /// Trusted variant of [`Self::reconstruct_to_vec`] skipping the `O(N)` CPU scan.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reconstruct_to_vec_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<Vec<u8>, WgpuError> {
        let out = self.submit_slot_for_readback_trusted(device, queue, input)?;
        self.readback_slot(device, &out)
    }
}

/// Reusable single-slot `wgpu` GPU compute reconstructor for `WSP6` frames.
///
/// Pre-compiles all WGSL compute pipelines once in [`Self::new`] and reuses GPU
/// scratch/output buffers across frames with zero per-frame shader compilation.
/// For overlapped multi-frame CPU↔GPU pipelining, prefer [`WgpuRingReconstructor`].
pub struct WgpuReconstructor {
    inner: WgpuRingReconstructor,
}

impl WgpuReconstructor {
    /// Pre-compile all WGSL compute pipelines and allocate initial reusable buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            inner: WgpuRingReconstructor::with_slots(device, 1),
        }
    }

    /// Reconstruct a prepared `WSP6` frame on the GPU and return the zero-copy GPU-resident
    /// output storage buffer containing `frame.count` packed 16-byte `Point` records
    /// (`array<vec4<u32>>`).
    ///
    /// On WebGPU (`wasm32`), consume the returned GPU-resident buffer directly in render
    /// pipelines (or map a staging copy asynchronously via `wgpu::BufferSlice::map_async`).
    pub fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let out = self.inner.submit_slot(device, queue, input)?;
        Ok(self.inner.output_buffer(out.slot()))
    }

    /// Fast trusted variant of [`Self::reconstruct`] that skips the `O(N)` per-site and
    /// per-patch CPU validation scan.
    ///
    /// Intended for inputs produced directly by [`sub_windsplat_core::ComputeInput::prepare`].
    /// All `O(1)` metadata/slice bounds are still enforced on the CPU and all WGSL
    /// storage buffer accesses are bounds-guarded on the GPU, so malformed inputs remain
    /// memory-safe (though bit-exact output is only guaranteed for valid `WSP6` inputs).
    pub fn reconstruct_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let out = self.inner.submit_slot_trusted(device, queue, input)?;
        Ok(self.inner.output_buffer(out.slot()))
    }

    /// Reconstruct a prepared `WSP6` frame on the GPU and read back the exact
    /// `frame.count * 16` little-endian `Point` bytes into host memory.
    ///
    /// Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because synchronous
    /// `device.poll(Maintain::Wait)` + blocking channel readback is unsupported on
    /// browser WebGPU; WebGPU callers should consume [`Self::reconstruct`] GPU-resident.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reconstruct_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<Vec<u8>, WgpuError> {
        self.inner.reconstruct_to_vec(device, queue, input)
    }

    /// Fast trusted variant of [`Self::reconstruct_to_vec`] skipping the `O(N)` CPU scan.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reconstruct_to_vec_trusted(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<Vec<u8>, WgpuError> {
        self.inner.reconstruct_to_vec_trusted(device, queue, input)
    }

    /// GPU-resident packed output buffer (`array<vec4<u32>>`, 16 bytes per splat).
    #[inline]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        self.inner.output_buffer(0)
    }

    /// Number of valid splat records written by the most recent [`Self::reconstruct`] call.
    #[inline]
    pub fn last_count(&self) -> u32 {
        self.inner.slot_count(0)
    }

    /// GPU-resident reconstructed `surfaces` buffer from the most recent frame.
    #[inline]
    pub fn surfaces_buffer(&self) -> &wgpu::Buffer {
        self.inner.surfaces_buffer(0)
    }

    /// GPU-resident anchor `surfaces` buffer latched from the most recent keyframe.
    #[inline]
    pub fn anchor_surfaces_buffer(&self) -> &wgpu::Buffer {
        self.inner.anchor_surfaces_buffer(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_site() -> ComputeSite {
        ComputeSite {
            xy: 8 | (8 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 1000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        }
    }

    #[test]
    fn rejects_out_of_bounds_patches_links_references_and_groups() {
        let base_frame = ComputeFrame {
            count: 2,
            split: 1,
            patches: 0,
            key: true,
        };

        // Valid baseline passes.
        let mut sites = [valid_site(), valid_site()];
        sites[1].link = (255 << 24) | 1; // ink site linking to base site 1 (1-based <= split=1)
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_ok());

        // 1. Out-of-bounds patch.from -> Err
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[ComputePatch { to: 0, from: 2 }],
                frame: ComputeFrame {
                    patches: 1,
                    ..base_frame
                },
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 2. Out-of-bounds patch.to -> Err
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[ComputePatch { to: 2, from: 0 }],
                frame: ComputeFrame {
                    patches: 1,
                    ..base_frame
                },
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 3. Patch count > MAX_RECORDS -> Err
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[],
                frame: ComputeFrame {
                    patches: MAX_RECORDS + 1,
                    ..base_frame
                },
                device_depth: false,
            },
            0,
        )
        .is_err());

        // 4. Non-zero link on base site (i < split) -> Err
        let mut bad_base_link = sites;
        bad_base_link[0].link = (255 << 24) | 1;
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_base_link,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 5. Ink site link > split -> Err
        let mut bad_ink_link = sites;
        bad_ink_link[1].link = (255 << 24) | 2;
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_ink_link,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 6. Non-zero reference on keyframe (device_depth = true) -> Err
        let mut bad_key_ref = sites;
        bad_key_ref[0].reference = 1;
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_key_ref,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            4,
        )
        .is_err());

        // 7. Delta site reference > anchor_count (device_depth = true) -> Err
        let mut bad_delta_ref = sites;
        bad_delta_ref[0].reference = 5;
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_delta_ref,
                patches: &[],
                frame: ComputeFrame {
                    key: false,
                    ..base_frame
                },
                device_depth: true,
            },
            4,
        )
        .is_err());

        // 8. Depth group >= 8 -> Err (including high bits inside 0..255)
        for bad_grp in [8u32, 9, 16, 128, 255] {
            let mut bad_group = sites;
            bad_group[0].shape = bad_grp | (16 << 8);
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &bad_group,
                    patches: &[],
                    frame: base_frame,
                    device_depth: false,
                },
                0,
            )
            .is_err());
        }
    }

    #[test]
    fn branchless_validation_catches_errors_across_chunk_and_tail_positions() {
        // Exercise both 4x-unrolled chunk positions (0..8) and tail positions (8..11)
        // for base sites, ink sites, and patches.
        let count = 11usize;
        let split = 6usize;
        let frame = ComputeFrame {
            count: count as u32,
            split: split as u32,
            patches: 5,
            key: false,
        };

        let mut base_valid = vec![valid_site(); count];
        for (i, s) in base_valid.iter_mut().enumerate() {
            s.shape = ((i % 8) as u32) | (16 << 8);
            s.reference = (i as u32 % 4) + 1;
            if i >= split {
                s.link = (255 << 24) | ((i - split + 1) as u32);
            }
        }
        let patches_valid = vec![
            ComputePatch { to: 0, from: 1 },
            ComputePatch { to: 2, from: 3 },
            ComputePatch { to: 4, from: 5 },
            ComputePatch { to: 6, from: 7 },
            ComputePatch { to: 10, from: 9 },
        ];

        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &base_valid,
                patches: &patches_valid,
                frame,
                device_depth: true,
            },
            4,
        )
        .is_ok());

        // Single bad site at EVERY position (both chunked and remainder) must be caught.
        for pos in 0..count {
            let mut bad_grp = base_valid.clone();
            bad_grp[pos].shape = 8 | (16 << 8);
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &bad_grp,
                    patches: &patches_valid,
                    frame,
                    device_depth: true,
                },
                4,
            )
            .is_err());

            let mut bad_ref = base_valid.clone();
            bad_ref[pos].reference = 5;
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &bad_ref,
                    patches: &patches_valid,
                    frame,
                    device_depth: true,
                },
                4,
            )
            .is_err());

            let mut bad_link = base_valid.clone();
            bad_link[pos].link = (255 << 24) | if pos < split { 1 } else { split as u32 + 1 };
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &bad_link,
                    patches: &patches_valid,
                    frame,
                    device_depth: true,
                },
                4,
            )
            .is_err());
        }

        // Bad patch at every position (chunk + remainder).
        for pos in 0..patches_valid.len() {
            let mut bad_patches = patches_valid.clone();
            bad_patches[pos].from = count as u32;
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &base_valid,
                    patches: &bad_patches,
                    frame,
                    device_depth: false,
                },
                4,
            )
            .is_err());
        }

        // High-bit boundary values (0x8000_0000, u32::MAX) must be caught by bit-31 check.
        for extreme in [0x8000_0000u32, u32::MAX, 0x7fff_ffff] {
            let mut bad_ref = base_valid.clone();
            bad_ref[3].reference = extreme;
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &bad_ref,
                    patches: &patches_valid,
                    frame,
                    device_depth: true,
                },
                4,
            )
            .is_err());

            let mut bad_patch = patches_valid.clone();
            bad_patch[0].to = extreme;
            assert!(validate_frame_input(
                &ComputeFrameRef {
                    sites: &base_valid,
                    patches: &bad_patch,
                    frame,
                    device_depth: false,
                },
                4,
            )
            .is_err());
        }

        // Empty frame with non-zero patch count must be rejected.
        assert!(validate_frame_input(
            &ComputeFrameRef {
                sites: &[],
                patches: &[ComputePatch { to: 0, from: 0 }],
                frame: ComputeFrame {
                    count: 0,
                    split: 0,
                    patches: 1,
                    key: true,
                },
                device_depth: false,
            },
            0,
        )
        .is_err());
    }

    #[test]
    fn capacity_clamping_prevents_byte_size_overflow() {
        let max_cap = MAX_RECORDS as usize;
        assert_eq!(clamp_capacity(0, INITIAL_SITE_CAP), INITIAL_SITE_CAP);
        assert_eq!(clamp_capacity(usize::MAX, INITIAL_SITE_CAP), max_cap);
        assert_eq!(
            clamp_capacity((1usize << (usize::BITS - 3)) + 1, INITIAL_PATCH_CAP),
            max_cap
        );
        assert_eq!(next_clamped_capacity(max_cap), max_cap);
        assert_eq!(next_clamped_capacity(usize::MAX), max_cap);
        assert_eq!(
            checked_buf_bytes(max_cap, size_of::<ComputeSite>()),
            Ok((MAX_RECORDS as u64) * 24)
        );
        assert_eq!(checked_buf_bytes(1, 4), Ok(16));
        assert!(checked_buf_bytes(usize::MAX, 64).is_err());
    }
}
