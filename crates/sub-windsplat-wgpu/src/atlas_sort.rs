//! Portable `wgpu` 3DGS camera-space depth sorter (4-pass 8-bit stable LSD radix sort).
//!
//! Reads `array<RenderGaussian>` (from [`crate::AtlasReconstructor::render_buffer`]),
//! generates order-preserving `u32` camera-depth keys, and sorts splat indices on the GPU
//! using baseline WGSL (`naga::Capabilities::empty()`, strict WebGPU §14.1 non-aliasing
//! bind-group layouts). Reuses all GPU buffers and bind groups across frames with zero
//! allocations while `count <= capacity`.

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};

use crate::{checked_buf_bytes, clamped_buf_bytes, create_storage_buf, WgpuError};

/// WGSL compute shader for camera-space depth key generation (`RenderGaussian` -> `KeyIdx`).
pub const ATLAS_DEPTH_KEYS_WGSL: &str = include_str!("shaders/atlas_depth_keys.wgsl");
/// WGSL compute shader for 4-pass 8-bit stable hierarchical LSD radix sort.
pub const ATLAS_RADIX_SORT_WGSL: &str = include_str!("shaders/atlas_radix_sort.wgsl");

const SORT_WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const MAX_SORTABLE_SPLATS: u32 = 16_000_000;
const INITIAL_SORT_CAP: usize = 1024;
const MAX_SORT_PARAM_SLOTS: usize = 32;

/// Camera parameters controlling 3DGS depth key generation in [`AtlasDepthSorter`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SortCameraParams {
    /// Camera position `(x, y, z)` in the same metric frame as `RenderGaussian::pos_alpha`.
    pub cam_pos: [f32; 3],
    /// Near-plane distance in metres (used when bit 1 of `flags` is set).
    pub near_plane: f32,
    /// Camera forward direction `(fx, fy, fz)` (unit-length recommended).
    pub cam_fwd: [f32; 3],
    /// Bit `0`: `0` = back-to-front (default 3DGS blending), `1` = front-to-back.
    /// Bit `1`: `1` = push splats with `depth < near_plane` to key `0xffff_ffff`.
    pub flags: u32,
}

impl SortCameraParams {
    /// Flag bit selecting front-to-back ascending depth order instead of back-to-front.
    pub const FLAG_FRONT_TO_BACK: u32 = 1;
    /// Flag bit pushing splats with `depth < near_plane` to the end (`key = u32::MAX`).
    pub const FLAG_CULL_BEHIND_NEAR: u32 = 2;

    /// Back-to-front depth sort (standard 3DGS alpha blending order).
    pub const fn back_to_front(cam_pos: [f32; 3], cam_fwd: [f32; 3]) -> Self {
        Self {
            cam_pos,
            near_plane: 0.0,
            cam_fwd,
            flags: 0,
        }
    }

    /// Front-to-back ascending depth sort.
    pub const fn front_to_back(cam_pos: [f32; 3], cam_fwd: [f32; 3]) -> Self {
        Self {
            cam_pos,
            near_plane: 0.0,
            cam_fwd,
            flags: Self::FLAG_FRONT_TO_BACK,
        }
    }

    /// Enable near-plane culling for splats with `depth < near_plane`.
    pub const fn with_near_cull(mut self, near_plane: f32) -> Self {
        self.near_plane = near_plane;
        self.flags |= Self::FLAG_CULL_BEHIND_NEAR;
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct DepthKeyParams {
    cam_pos: [f32; 3],
    near_plane: f32,
    cam_fwd: [f32; 3],
    flags: u32,
    splat_count: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct SortParams {
    n: u32,
    shift: u32,
    num_tiles: u32,
    _pad0: u32,
}

const _: () = {
    assert!(size_of::<SortCameraParams>() == 32);
    assert!(size_of::<DepthKeyParams>() == 48);
    assert!(size_of::<SortParams>() == 16);
};

struct SortParamWriter<'a> {
    staging: &'a mut Vec<u8>,
    stride: u32,
}

impl SortParamWriter<'_> {
    #[inline]
    fn push(&mut self, value: &SortParams) -> u32 {
        let offset = self.staging.len() as u32;
        self.staging.extend_from_slice(bytemuck::bytes_of(value));
        self.staging
            .resize(offset as usize + self.stride as usize, 0);
        debug_assert!(self.staging.len() <= MAX_SORT_PARAM_SLOTS * self.stride as usize);
        offset
    }
}

/// Reusable GPU 3DGS camera-space depth sorter (`atlas_depth_keys.wgsl` + `atlas_radix_sort.wgsl`).
pub struct AtlasDepthSorter {
    device: wgpu::Device,
    param_stride: u32,
    param_staging: Vec<u8>,

    keys_bgl: wgpu::BindGroupLayout,
    keys_pipeline: wgpu::ComputePipeline,
    keys_params_buf: wgpu::Buffer,

    radix_bgl: wgpu::BindGroupLayout,
    scan_bgl: wgpu::BindGroupLayout,
    extract_bgl: wgpu::BindGroupLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    scan_local_pipeline: wgpu::ComputePipeline,
    scan_add_pipeline: wgpu::ComputePipeline,
    extract_pipeline: wgpu::ComputePipeline,

    sort_params_buf: wgpu::Buffer,
    pairs_a: wgpu::Buffer,
    pairs_b: wgpu::Buffer,
    tile_hists: wgpu::Buffer,
    scan_lvl1: wgpu::Buffer,
    scan_lvl2: wgpu::Buffer,
    scan_lvl3: wgpu::Buffer,
    sorted_indices: wgpu::Buffer,

    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    bg_scan_hists: wgpu::BindGroup,
    bg_scan_lvl1: wgpu::BindGroup,
    bg_scan_lvl2: wgpu::BindGroup,
    bg_extract: wgpu::BindGroup,

    cap_splats: usize,
    buffer_generation: u64,
    last_count: u32,

    #[cfg(not(target_arch = "wasm32"))]
    readback_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_cap_splats: usize,
}

impl AtlasDepthSorter {
    /// Pre-compile depth-key & radix-sort WGSL pipelines with default initial capacity.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_SORT_CAP)
    }

    /// Pre-compile pipelines with GPU scratch buffers pre-sized for `initial_splats`.
    pub fn with_capacity(device: &wgpu::Device, initial_splats: usize) -> Self {
        let cap_splats = initial_splats.clamp(INITIAL_SORT_CAP, MAX_SORTABLE_SPLATS as usize);
        let align = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let param_stride = (size_of::<SortParams>() as u32).div_ceil(align) * align;

        let keys_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-depth-keys-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<DepthKeyParams>() as u64),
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
        });

        let keys_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-depth-keys-layout"),
            bind_group_layouts: &[&keys_bgl],
            push_constant_ranges: &[],
        });
        let keys_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-atlas-depth-keys-shader"),
            source: wgpu::ShaderSource::Wgsl(ATLAS_DEPTH_KEYS_WGSL.into()),
        });
        let keys_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subwsp-atlas-depth-keys-pipeline"),
            layout: Some(&keys_layout),
            module: &keys_module,
            entry_point: Some("atlas_depth_keys"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let sort_uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(size_of::<SortParams>() as u64),
            },
            count: None,
        };
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // Pass-specific non-aliasing bind group layouts (WebGPU §14.1 compliant):
        // - `radix_bgl`:   bindings 0, 1 (pairs_in RO), 2 (pairs_out RW), 3 (tile_hists RW)
        // - `scan_bgl`:    bindings 0, 4 (scan_data RW), 5 (scan_blocks RW)
        // - `extract_bgl`: bindings 0, 1 (pairs_in RO), 6 (sorted_indices RW)
        let radix_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-radix-bgl"),
            entries: &[
                sort_uniform_entry,
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-scan-bgl"),
            entries: &[
                sort_uniform_entry,
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let extract_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-extract-bgl"),
            entries: &[
                sort_uniform_entry,
                storage_entry(1, true),
                storage_entry(6, false),
            ],
        });

        let radix_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-radix-layout"),
            bind_group_layouts: &[&radix_bgl],
            push_constant_ranges: &[],
        });
        let scan_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-scan-layout"),
            bind_group_layouts: &[&scan_bgl],
            push_constant_ranges: &[],
        });
        let extract_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-extract-layout"),
            bind_group_layouts: &[&extract_bgl],
            push_constant_ranges: &[],
        });

        let sort_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-atlas-sort-shader"),
            source: wgpu::ShaderSource::Wgsl(ATLAS_RADIX_SORT_WGSL.into()),
        });
        let mk = |ep: &str, layout: &wgpu::PipelineLayout| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(layout),
                module: &sort_module,
                entry_point: Some(ep),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let histogram_pipeline = mk("radix_histogram", &radix_layout);
        let scatter_pipeline = mk("radix_scatter", &radix_layout);
        let scan_local_pipeline = mk("scan_local", &scan_layout);
        let scan_add_pipeline = mk("scan_add", &scan_layout);
        let extract_pipeline = mk("extract_indices", &extract_layout);

        let keys_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-depth-keys-params"),
            size: size_of::<DepthKeyParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sort_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-sort-params"),
            size: (MAX_SORT_PARAM_SLOTS as u64) * u64::from(param_stride),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (
            pairs_a,
            pairs_b,
            tile_hists,
            scan_lvl1,
            scan_lvl2,
            scan_lvl3,
            sorted_indices,
            bg_a_to_b,
            bg_b_to_a,
            bg_scan_hists,
            bg_scan_lvl1,
            bg_scan_lvl2,
            bg_extract,
        ) = Self::alloc_buffers(
            device,
            cap_splats,
            &radix_bgl,
            &scan_bgl,
            &extract_bgl,
            &sort_params_buf,
        );

        Self {
            device: device.clone(),
            param_stride,
            param_staging: Vec::with_capacity(MAX_SORT_PARAM_SLOTS * param_stride as usize),
            keys_bgl,
            keys_pipeline,
            keys_params_buf,
            radix_bgl,
            scan_bgl,
            extract_bgl,
            histogram_pipeline,
            scatter_pipeline,
            scan_local_pipeline,
            scan_add_pipeline,
            extract_pipeline,
            sort_params_buf,
            pairs_a,
            pairs_b,
            tile_hists,
            scan_lvl1,
            scan_lvl2,
            scan_lvl3,
            sorted_indices,
            bg_a_to_b,
            bg_b_to_a,
            bg_scan_hists,
            bg_scan_lvl1,
            bg_scan_lvl2,
            bg_extract,
            cap_splats,
            buffer_generation: 0,
            last_count: 0,
            #[cfg(not(target_arch = "wasm32"))]
            readback_buf: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_cap_splats: 0,
        }
    }

    #[allow(clippy::type_complexity)]
    fn alloc_buffers(
        device: &wgpu::Device,
        cap_splats: usize,
        radix_bgl: &wgpu::BindGroupLayout,
        scan_bgl: &wgpu::BindGroupLayout,
        extract_bgl: &wgpu::BindGroupLayout,
        sort_params_buf: &wgpu::Buffer,
    ) -> (
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
    ) {
        let num_tiles = cap_splats.div_ceil(SORT_WG_SIZE as usize).max(1);
        let hist_len = num_tiles * 256;
        let lvl1_len = hist_len.div_ceil(256).max(1);
        let lvl2_len = lvl1_len.div_ceil(256).max(1);

        let pairs_a = create_storage_buf(
            device,
            "subwsp-atlas-sort-pairs-a",
            clamped_buf_bytes(cap_splats, 8),
            wgpu::BufferUsages::empty(),
        );
        let pairs_b = create_storage_buf(
            device,
            "subwsp-atlas-sort-pairs-b",
            clamped_buf_bytes(cap_splats, 8),
            wgpu::BufferUsages::empty(),
        );
        let tile_hists = create_storage_buf(
            device,
            "subwsp-atlas-sort-hists",
            clamped_buf_bytes(hist_len, 4),
            wgpu::BufferUsages::empty(),
        );
        let scan_lvl1 = create_storage_buf(
            device,
            "subwsp-atlas-sort-lvl1",
            clamped_buf_bytes(lvl1_len, 4),
            wgpu::BufferUsages::empty(),
        );
        let scan_lvl2 = create_storage_buf(
            device,
            "subwsp-atlas-sort-lvl2",
            clamped_buf_bytes(lvl2_len, 4),
            wgpu::BufferUsages::empty(),
        );
        let scan_lvl3 = create_storage_buf(
            device,
            "subwsp-atlas-sort-lvl3",
            16,
            wgpu::BufferUsages::empty(),
        );
        let sorted_indices = create_storage_buf(
            device,
            "subwsp-atlas-sorted-indices",
            clamped_buf_bytes(cap_splats, 4),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::INDEX,
        );

        let param_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: sort_params_buf,
            offset: 0,
            size: NonZeroU64::new(size_of::<SortParams>() as u64),
        });

        let bg_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-sort-bg-a-to-b"),
            layout: radix_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_res.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pairs_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pairs_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tile_hists.as_entire_binding(),
                },
            ],
        });
        let bg_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-sort-bg-b-to-a"),
            layout: radix_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_res.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pairs_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pairs_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tile_hists.as_entire_binding(),
                },
            ],
        });

        let mk_scan_bg = |label: &str, data: &wgpu::Buffer, blocks: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: scan_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_res.clone(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: blocks.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_scan_hists = mk_scan_bg("subwsp-sort-scan-hists", &tile_hists, &scan_lvl1);
        let bg_scan_lvl1 = mk_scan_bg("subwsp-sort-scan-lvl1", &scan_lvl1, &scan_lvl2);
        let bg_scan_lvl2 = mk_scan_bg("subwsp-sort-scan-lvl2", &scan_lvl2, &scan_lvl3);

        let bg_extract = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-sort-bg-extract"),
            layout: extract_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_res,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pairs_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: sorted_indices.as_entire_binding(),
                },
            ],
        });

        (
            pairs_a,
            pairs_b,
            tile_hists,
            scan_lvl1,
            scan_lvl2,
            scan_lvl3,
            sorted_indices,
            bg_a_to_b,
            bg_b_to_a,
            bg_scan_hists,
            bg_scan_lvl1,
            bg_scan_lvl2,
            bg_extract,
        )
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this AtlasDepthSorter",
            ));
        }
        Ok(())
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.cap_splats {
            return;
        }
        let max_by_limit = (u64::from(device.limits().max_storage_buffer_binding_size) / 8)
            .min(u64::from(MAX_SORTABLE_SPLATS)) as usize;
        let new_cap = count
            .checked_next_power_of_two()
            .unwrap_or(count)
            .min(max_by_limit.max(count));
        let (
            pairs_a,
            pairs_b,
            tile_hists,
            scan_lvl1,
            scan_lvl2,
            scan_lvl3,
            sorted_indices,
            bg_a_to_b,
            bg_b_to_a,
            bg_scan_hists,
            bg_scan_lvl1,
            bg_scan_lvl2,
            bg_extract,
        ) = Self::alloc_buffers(
            device,
            new_cap,
            &self.radix_bgl,
            &self.scan_bgl,
            &self.extract_bgl,
            &self.sort_params_buf,
        );
        self.pairs_a = pairs_a;
        self.pairs_b = pairs_b;
        self.tile_hists = tile_hists;
        self.scan_lvl1 = scan_lvl1;
        self.scan_lvl2 = scan_lvl2;
        self.scan_lvl3 = scan_lvl3;
        self.sorted_indices = sorted_indices;
        self.bg_a_to_b = bg_a_to_b;
        self.bg_b_to_a = bg_b_to_a;
        self.bg_scan_hists = bg_scan_hists;
        self.bg_scan_lvl1 = bg_scan_lvl1;
        self.bg_scan_lvl2 = bg_scan_lvl2;
        self.bg_extract = bg_extract;
        self.cap_splats = new_cap;
        self.buffer_generation += 1;
    }

    fn submit_sort(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_buf: &wgpu::Buffer,
        count: u32,
        camera: &SortCameraParams,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        self.validate_device(device)?;
        if count > MAX_SORTABLE_SPLATS {
            return Err(WgpuError::InvalidInput(
                "sort count exceeds MAX_SORTABLE_SPLATS",
            ));
        }

        if count == 0 {
            self.last_count = 0;
            return Ok(None);
        }

        let active_render_bytes = u64::from(count)
            .checked_mul(64)
            .ok_or(WgpuError::InvalidInput("render buffer byte size overflow"))?;
        if render_buf.size() < active_render_bytes {
            return Err(WgpuError::InvalidInput(
                "render_buf smaller than count * size_of::<RenderGaussian>()",
            ));
        }

        let num_tiles = count.div_ceil(SORT_WG_SIZE);
        let hist_len = num_tiles
            .checked_mul(256)
            .ok_or(WgpuError::InvalidInput("radix histogram size overflow"))?;
        let max_binding = u64::from(device.limits().max_storage_buffer_binding_size);
        let pairs_bytes = checked_buf_bytes(count as usize, 8)?;
        let hist_bytes = checked_buf_bytes(hist_len as usize, 4)?;
        if active_render_bytes > max_binding
            || pairs_bytes > max_binding
            || hist_bytes > max_binding
        {
            return Err(WgpuError::InvalidInput(
                "sort buffer binding exceeds device max_storage_buffer_binding_size",
            ));
        }

        self.ensure_capacity(device, count as usize);
        self.last_count = count;

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback
            && (self.readback_buf.is_none() || count as usize > self.readback_cap_splats)
        {
            let new_cap = (count as usize)
                .checked_next_power_of_two()
                .unwrap_or(count as usize)
                .min(MAX_SORTABLE_SPLATS as usize);
            let rb_bytes = checked_buf_bytes(new_cap, 4)?;
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-atlas-sort-readback"),
                size: rb_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.readback_cap_splats = new_cap;
        }

        let wg_x = num_tiles.min(MAX_WG_PER_DIM);
        let wg_y = num_tiles.div_ceil(wg_x);
        let row_stride = wg_x * SORT_WG_SIZE;

        let keys_params = DepthKeyParams {
            cam_pos: camera.cam_pos,
            near_plane: camera.near_plane,
            cam_fwd: camera.cam_fwd,
            flags: camera.flags,
            splat_count: count,
            dispatch_row_stride: row_stride,
            _pad0: 0,
            _pad1: 0,
        };

        let lvl1_len = hist_len.div_ceil(256);
        let lvl2_len = lvl1_len.div_ceil(256);

        self.param_staging.clear();
        let mut pw = SortParamWriter {
            staging: &mut self.param_staging,
            stride: self.param_stride,
        };

        let pass_offsets: [u32; 4] = [
            pw.push(&SortParams {
                n: count,
                shift: 0,
                num_tiles,
                _pad0: 0,
            }),
            pw.push(&SortParams {
                n: count,
                shift: 8,
                num_tiles,
                _pad0: 0,
            }),
            pw.push(&SortParams {
                n: count,
                shift: 16,
                num_tiles,
                _pad0: 0,
            }),
            pw.push(&SortParams {
                n: count,
                shift: 24,
                num_tiles,
                _pad0: 0,
            }),
        ];
        let scan_hist_off = pw.push(&SortParams {
            n: hist_len,
            shift: 0,
            num_tiles,
            _pad0: 0,
        });
        let scan_lvl1_off = pw.push(&SortParams {
            n: lvl1_len,
            shift: 0,
            num_tiles,
            _pad0: 0,
        });
        let scan_lvl2_off = pw.push(&SortParams {
            n: lvl2_len,
            shift: 0,
            num_tiles,
            _pad0: 0,
        });

        queue.write_buffer(&self.keys_params_buf, 0, bytemuck::bytes_of(&keys_params));
        queue.write_buffer(&self.sort_params_buf, 0, &self.param_staging);

        // Bind ONLY the active `[0..count * 64)` byte slice of `render_buf` so oversized
        // render buffers never violate `max_storage_buffer_binding_size`.
        let keys_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-depth-keys-bg"),
            layout: &self.keys_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.keys_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: render_buf,
                        offset: 0,
                        size: NonZeroU64::new(active_render_bytes),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.pairs_a.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-depth-sort-encoder"),
        });

        // 1. Generate depth keys into `pairs_a`.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-depth-keys-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.keys_pipeline);
            pass.set_bind_group(0, &keys_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // 2. 4-pass 8-bit stable LSD radix sort (a->b, b->a, a->b, b->a => result in pairs_a).
        // Each compute pass binds only its single non-aliasing bind group (`radix_bgl` or `scan_bgl`).
        for (p, &p_off) in pass_offsets.iter().enumerate() {
            let radix_bg = if (p & 1) == 0 {
                &self.bg_a_to_b
            } else {
                &self.bg_b_to_a
            };

            // 2a. Per-tile 256-bin histogram.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("subwsp-sort-hist"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.histogram_pipeline);
                pass.set_bind_group(0, radix_bg, &[p_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);
            }

            // 2b. Hierarchical 3-level exclusive prefix scan over `tile_hists`.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("subwsp-sort-scan-l0"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scan_local_pipeline);
                pass.set_bind_group(0, &self.bg_scan_hists, &[scan_hist_off]);
                pass.dispatch_workgroups(lvl1_len, 1, 1);
            }
            if lvl1_len > 1 {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("subwsp-sort-scan-l1"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.scan_local_pipeline);
                    pass.set_bind_group(0, &self.bg_scan_lvl1, &[scan_lvl1_off]);
                    pass.dispatch_workgroups(lvl2_len, 1, 1);
                }
                if lvl2_len > 1 {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("subwsp-sort-scan-l2"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.scan_local_pipeline);
                        pass.set_bind_group(0, &self.bg_scan_lvl2, &[scan_lvl2_off]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("subwsp-sort-add-l1"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.scan_add_pipeline);
                        pass.set_bind_group(0, &self.bg_scan_lvl1, &[scan_lvl1_off]);
                        pass.dispatch_workgroups(lvl2_len, 1, 1);
                    }
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("subwsp-sort-add-l0"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.scan_add_pipeline);
                    pass.set_bind_group(0, &self.bg_scan_hists, &[scan_hist_off]);
                    pass.dispatch_workgroups(lvl1_len, 1, 1);
                }
            }

            // 2c. Stable tile scatter.
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("subwsp-sort-scatter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.scatter_pipeline);
                pass.set_bind_group(0, radix_bg, &[p_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);
            }
        }

        // 3. Extract flat sorted `u32` indices from `pairs_a`.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-sort-extract"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.extract_pipeline);
            pass.set_bind_group(0, &self.bg_extract, &[pass_offsets[0]]);
            pass.dispatch_workgroups(num_tiles, 1, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, 4)?;
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "sort readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.sorted_indices, 0, rb, 0, byte_len);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok(Some(sub))
    }

    /// Sort `count` [`crate::RenderGaussian`] records in `render_buf` by camera depth on
    /// the GPU and return the GPU-resident `array<u32>` sorted index buffer.
    pub fn sort_render_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_buf: &wgpu::Buffer,
        count: u32,
        camera: &SortCameraParams,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_sort(
            device,
            queue,
            render_buf,
            count,
            camera,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.sorted_indices)
    }

    /// Sort `count` [`crate::RenderGaussian`] records in `render_buf` on the GPU and
    /// synchronously read back the sorted `u32` splat indices into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sort_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_buf: &wgpu::Buffer,
        count: u32,
        camera: &SortCameraParams,
    ) -> Result<Vec<u32>, WgpuError> {
        let sub = self.submit_sort(device, queue, render_buf, count, camera, true)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = checked_buf_bytes(count as usize, 4)?;
        let readback = self.readback_buf.take().ok_or(WgpuError::ReadbackFailed(
            "sort readback staging buffer missing",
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
                    let _guard = UnmapGuard { buf: &readback };
                    let data = slice.get_mapped_range();
                    let words: &[u32] = bytemuck::cast_slice(&data);
                    let out = words[..count as usize].to_vec();
                    drop(data);
                    out
                };
                self.readback_buf = Some(readback);
                Ok(out)
            }
            Ok(Err(_)) => {
                drop(readback);
                self.readback_cap_splats = 0;
                Err(WgpuError::ReadbackFailed("buffer map_async failed"))
            }
            Err(e) => {
                drop(readback);
                self.readback_cap_splats = 0;
                Err(e)
            }
        }
    }

    /// GPU-resident sorted splat index buffer (`array<u32>`, `STORAGE | COPY_SRC | INDEX`).
    #[inline]
    pub fn sorted_indices_buffer(&self) -> &wgpu::Buffer {
        &self.sorted_indices
    }

    /// Number of valid sorted indices written by the most recent sort call.
    #[inline]
    pub fn last_count(&self) -> u32 {
        self.last_count
    }

    /// Current allocated splat capacity before GPU buffer growth is required.
    #[inline]
    pub fn capacity_splats(&self) -> usize {
        self.cap_splats
    }

    /// Monotonic counter incremented only when GPU buffers grow (`0` after construction).
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }
}
