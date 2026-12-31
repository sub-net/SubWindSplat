//! Portable `wgpu` GPU-accelerated Stage 1–2 batch encoder for AtlasLC (`WSA1`).
//!
//! Offloads coarse-cell `G x G x G` voxelization, atomic cell histogramming, 6-neighbor
//! exterior silhouette classification, importance scoring, and spherical rank key generation
//! to `atlas_gpu_encode.wgsl` (`naga::Capabilities::empty()`), then completes deterministic
//! water-filling selection, 1-to-1 collision-free spherical ordering, and Stage 3 `WSA1`
//! packing via [`sub_windsplat_core::atlas::pack_indexed_atlas_with`].

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::atlas::{AtlasOptions, Gaussian3D};
#[cfg(not(target_arch = "wasm32"))]
use sub_windsplat_core::atlas::{
    choose_atlas_dimensions, pack_indexed_atlas_with, AtlasInfo, NoZstdCodec,
};
#[cfg(not(target_arch = "wasm32"))]
use sub_windsplat_core::FrameEncoder;
use sub_windsplat_core::MAX_RECORDS;

use crate::{checked_buf_bytes, clamped_buf_bytes, create_storage_buf, WgpuError};

/// WGSL compute shader for GPU Stage 1-2 voxelization, boundary scoring, and spherical keys.
pub const ATLAS_GPU_ENCODE_WGSL: &str = include_str!("shaders/atlas_gpu_encode.wgsl");

const ENC_WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const INITIAL_ENC_CAP: usize = 1024;
const MAX_GRID_RES: u32 = 64;
const MAX_GRID_CELLS: usize = (MAX_GRID_RES as usize) * (MAX_GRID_RES as usize) * (MAX_GRID_RES as usize);

/// 64-byte (`16`-byte aligned) GPU input Gaussian layout for `atlas_gpu_encode.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuInputGaussian {
    /// `(x_m, y_m, z_m, logit_opacity)`.
    pub pos_opacity: [f32; 4],
    /// `(log_sx, log_sy, log_sz, 0.0)`.
    pub scale_pad: [f32; 4],
    /// `(w, x, y, z)` orientation quaternion.
    pub rot_quat: [f32; 4],
    /// `(sh_dc_r, sh_dc_g, sh_dc_b, 0.0)`.
    pub sh_dc_pad: [f32; 4],
}

impl From<&Gaussian3D> for GpuInputGaussian {
    #[inline]
    fn from(g: &Gaussian3D) -> Self {
        let fx = g.pos[0].is_finite();
        let fy = g.pos[1].is_finite();
        let fz = g.pos[2].is_finite();
        // Encode per-axis finiteness in `scale_pad[3]` (1..=7; 8 means all-non-finite so
        // `decode_fin_mask` never confuses it with legacy 0.0 == all-finite).
        let mask: u32 = (u32::from(fx)) | (u32::from(fy) << 1) | (u32::from(fz) << 2);
        let fin_tag = if mask == 0 { 8.0 } else { mask as f32 };
        Self {
            pos_opacity: [
                if fx { g.pos[0] } else { 0.0 },
                if fy { g.pos[1] } else { 0.0 },
                if fz { g.pos[2] } else { 0.0 },
                if g.opacity.is_finite() {
                    g.opacity
                } else {
                    -100.0
                },
            ],
            scale_pad: [g.scale[0], g.scale[1], g.scale[2], fin_tag],
            rot_quat: g.rot,
            sh_dc_pad: [g.sh_dc[0], g.sh_dc[1], g.sh_dc[2], 0.0],
        }
    }
}

/// Per-splat GPU-computed Stage 1–2 output (`cell_id`, boosted `importance`, quantized spherical keys).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSplatMetrics {
    pub cell_id: u32,
    pub importance: f32,
    /// `(theta_q14 << 14) | phi_q14`.
    pub sph_theta_phi: u32,
    /// `r_q14` in `0..=16383`.
    pub sph_r: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuEncodeParams {
    splat_count: u32,
    grid_res: u32,
    total_cells: u32,
    dispatch_row_stride: u32,
    bbox_min: [f32; 4],
    inv_extent: [f32; 4],
    center_inv_radius: [f32; 4],
    silhouette_weight: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(size_of::<GpuInputGaussian>() == 64);
    assert!(size_of::<GpuSplatMetrics>() == 16);
    assert!(size_of::<GpuEncodeParams>() == 80);
};

/// GPU-computed Stage 1–2 summary ready for deterministic water-filling & Stage 3 packing.
#[derive(Clone, Debug)]
pub struct GpuEncodeMetricsOutput {
    pub cell_counts: Vec<u32>,
    pub cell_boundary: Vec<u32>,
    pub metrics: Vec<GpuSplatMetrics>,
}

/// Reusable GPU Stage 1–2 batch encoder for AtlasLC (`WSA1`).
pub struct AtlasGpuEncoder {
    device: wgpu::Device,
    bgl: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    voxelize_pipeline: wgpu::ComputePipeline,
    boundary_pipeline: wgpu::ComputePipeline,
    boost_pipeline: wgpu::ComputePipeline,
    #[cfg(not(target_arch = "wasm32"))]
    spherical_pipeline: wgpu::ComputePipeline,

    params_buf: wgpu::Buffer,
    gaussians_buf: wgpu::Buffer,
    cell_counts_buf: wgpu::Buffer,
    cell_boundary_buf: wgpu::Buffer,
    metrics_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,

    cap_splats: usize,
    buffer_generation: u64,
    input_scratch: Vec<GpuInputGaussian>,

    #[cfg(not(target_arch = "wasm32"))]
    rb_counts: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    rb_boundary: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    rb_metrics: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    rb_metrics_cap: usize,
}

impl AtlasGpuEncoder {
    /// Pre-compile `atlas_gpu_encode.wgsl` pipelines and allocate reusable GPU buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_ENC_CAP)
    }

    /// Pre-compile pipelines with buffers pre-sized for `initial_splats` input Gaussians.
    pub fn with_capacity(device: &wgpu::Device, initial_splats: usize) -> Self {
        let cap_splats = initial_splats.clamp(INITIAL_ENC_CAP, MAX_RECORDS as usize);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-gpu-encode-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<GpuEncodeParams>() as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-gpu-encode-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-atlas-gpu-encode-shader"),
            source: wgpu::ShaderSource::Wgsl(ATLAS_GPU_ENCODE_WGSL.into()),
        });
        let mk = |ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(ep),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let clear_pipeline = mk("clear_cells");
        let voxelize_pipeline = mk("voxelize_and_metrics");
        let boundary_pipeline = mk("classify_boundary_cells");
        let boost_pipeline = mk("apply_boundary_boost");
        #[cfg(not(target_arch = "wasm32"))]
        let spherical_pipeline = mk("compute_spherical_keys");

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-params"),
            size: size_of::<GpuEncodeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gaussians_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-in",
            clamped_buf_bytes(cap_splats, size_of::<GpuInputGaussian>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let cell_counts_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-counts",
            clamped_buf_bytes(MAX_GRID_CELLS, 4),
            wgpu::BufferUsages::COPY_SRC,
        );
        let cell_boundary_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-boundary",
            clamped_buf_bytes(MAX_GRID_CELLS, 4),
            wgpu::BufferUsages::COPY_SRC,
        );
        let metrics_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-metrics",
            clamped_buf_bytes(cap_splats, size_of::<GpuSplatMetrics>()),
            wgpu::BufferUsages::COPY_SRC,
        );

        let bg = Self::build_bg(
            device,
            &bgl,
            &params_buf,
            &gaussians_buf,
            &cell_counts_buf,
            &cell_boundary_buf,
            &metrics_buf,
        );

        #[cfg(not(target_arch = "wasm32"))]
        let rb_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-rb-counts"),
            size: clamped_buf_bytes(MAX_GRID_CELLS, 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        #[cfg(not(target_arch = "wasm32"))]
        let rb_boundary = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-rb-boundary"),
            size: clamped_buf_bytes(MAX_GRID_CELLS, 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            device: device.clone(),
            bgl,
            clear_pipeline,
            voxelize_pipeline,
            boundary_pipeline,
            boost_pipeline,
            #[cfg(not(target_arch = "wasm32"))]
            spherical_pipeline,
            params_buf,
            gaussians_buf,
            cell_counts_buf,
            cell_boundary_buf,
            metrics_buf,
            bg,
            cap_splats,
            buffer_generation: 0,
            input_scratch: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            rb_counts,
            #[cfg(not(target_arch = "wasm32"))]
            rb_boundary,
            #[cfg(not(target_arch = "wasm32"))]
            rb_metrics: None,
            #[cfg(not(target_arch = "wasm32"))]
            rb_metrics_cap: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        gaussians_buf: &wgpu::Buffer,
        cell_counts_buf: &wgpu::Buffer,
        cell_boundary_buf: &wgpu::Buffer,
        metrics_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-gpu-encode-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gaussians_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_boundary_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: metrics_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this AtlasGpuEncoder",
            ));
        }
        Ok(())
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, count: usize) -> Result<(), WgpuError> {
        if count <= self.cap_splats {
            return Ok(());
        }
        let new_cap = count
            .checked_next_power_of_two()
            .unwrap_or(count)
            .min(MAX_RECORDS as usize);
        let in_bytes = checked_buf_bytes(new_cap, size_of::<GpuInputGaussian>())?;
        let m_bytes = checked_buf_bytes(new_cap, size_of::<GpuSplatMetrics>())?;
        self.gaussians_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-in",
            in_bytes,
            wgpu::BufferUsages::COPY_DST,
        );
        self.metrics_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-metrics",
            m_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        self.bg = Self::build_bg(
            device,
            &self.bgl,
            &self.params_buf,
            &self.gaussians_buf,
            &self.cell_counts_buf,
            &self.cell_boundary_buf,
            &self.metrics_buf,
        );
        self.cap_splats = new_cap;
        self.buffer_generation += 1;
        Ok(())
    }

    /// Execute GPU Stage 1–2 voxelization, 6-neighbor boundary classification, importance
    /// scoring, and spherical rank key generation on `splats`.
    pub fn dispatch_stage12_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_stage12(
            device,
            queue,
            splats,
            opts,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.metrics_buf)
    }

    fn submit_stage12(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<(u32, Option<wgpu::SubmissionIndex>), WgpuError> {
        self.validate_device(device)?;
        if splats.is_empty() {
            return Err(WgpuError::InvalidInput("input splat slice is empty"));
        }
        if splats.len() > MAX_RECORDS as usize {
            return Err(WgpuError::InvalidInput("splat count exceeds MAX_RECORDS"));
        }

        let grid_res = opts.grid_resolution.clamp(4, MAX_GRID_RES);
        let total_cells = grid_res * grid_res * grid_res;
        let count = splats.len() as u32;

        // Compute object AABB independently per axis (matching CPU `simd.rs` + `sort.rs`).
        let (min_p, max_p) = compute_per_axis_bounds(splats, None);
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let ex = max_p[0] - min_p[0];
        let ey = max_p[1] - min_p[1];
        let ez = max_p[2] - min_p[2];
        let max_r = 0.5 * (ex * ex + ey * ey + ez * ez).sqrt();
        let inv_max_r_q14 = if max_r > 1e-12 { 16383.0 / max_r } else { 0.0 };
        let inv_ext = [
            if ex > 0.0 { 1.0 / ex } else { 0.0 },
            if ey > 0.0 { 1.0 / ey } else { 0.0 },
            if ez > 0.0 { 1.0 / ez } else { 0.0 },
        ];

        self.ensure_capacity(device, splats.len())?;
        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback
            && (self.rb_metrics.is_none() || splats.len() > self.rb_metrics_cap)
        {
            let new_cap = splats
                .len()
                .checked_next_power_of_two()
                .unwrap_or(splats.len())
                .min(MAX_RECORDS as usize);
            let rb_bytes = checked_buf_bytes(new_cap, size_of::<GpuSplatMetrics>())?;
            self.rb_metrics = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-atlas-gpu-encode-rb-metrics"),
                size: rb_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.rb_metrics_cap = new_cap;
        }

        self.input_scratch.clear();
        self.input_scratch.reserve(splats.len());
        for g in splats {
            self.input_scratch.push(GpuInputGaussian::from(g));
        }

        let total_wg = count.div_ceil(ENC_WG_SIZE);
        let wg_x = total_wg.min(MAX_WG_PER_DIM);
        let wg_y = total_wg.div_ceil(wg_x);
        let row_stride = wg_x * ENC_WG_SIZE;
        let cell_wg = total_cells.div_ceil(ENC_WG_SIZE);

        let params = GpuEncodeParams {
            splat_count: count,
            grid_res,
            total_cells,
            dispatch_row_stride: row_stride,
            bbox_min: [min_p[0], min_p[1], min_p[2], 0.0],
            inv_extent: [inv_ext[0], inv_ext[1], inv_ext[2], 0.0],
            center_inv_radius: [center[0], center[1], center[2], inv_max_r_q14],
            silhouette_weight: opts.silhouette_weight.max(0.0),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.gaussians_buf, 0, bytemuck::cast_slice(&self.input_scratch));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-gpu-encode-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-clear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(cell_wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-voxelize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.voxelize_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-boundary"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.boundary_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(cell_wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-boost"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.boost_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let cell_bytes = checked_buf_bytes(total_cells as usize, 4)?;
            let metric_bytes = checked_buf_bytes(splats.len(), size_of::<GpuSplatMetrics>())?;
            let rb_m = self.rb_metrics.as_ref().ok_or(WgpuError::ReadbackFailed(
                "encoder metrics readback buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.cell_counts_buf, 0, &self.rb_counts, 0, cell_bytes);
            encoder.copy_buffer_to_buffer(
                &self.cell_boundary_buf,
                0,
                &self.rb_boundary,
                0,
                cell_bytes,
            );
            encoder.copy_buffer_to_buffer(&self.metrics_buf, 0, rb_m, 0, metric_bytes);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok((total_cells, Some(sub)))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn map_and_read<T: Pod>(
        device: &wgpu::Device,
        buf: &wgpu::Buffer,
        len: usize,
        sub: Option<&wgpu::SubmissionIndex>,
    ) -> Result<Vec<T>, WgpuError> {
        let byte_len = checked_buf_bytes(len, size_of::<T>())?;
        let slice = buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Some(s) = sub {
            device.poll(wgpu::Maintain::WaitForSubmissionIndex(s.clone()));
        } else {
            device.poll(wgpu::Maintain::Wait);
        }
        let res = match rx.try_recv() {
            Ok(r) => Ok(r),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|_| WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
        };
        match res {
            Ok(Ok(())) => {
                let data = slice.get_mapped_range();
                let typed: &[T] = bytemuck::cast_slice(&data);
                let out = typed[..len].to_vec();
                drop(data);
                buf.unmap();
                Ok(out)
            }
            Ok(Err(_)) => Err(WgpuError::ReadbackFailed("buffer map_async failed")),
            Err(e) => Err(e),
        }
    }

    /// Run GPU Stage 1–2 voxelization/boundary/spherical-key passes and read back the
    /// per-cell counts, boundary flags, and per-splat metrics.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_stage12_metrics(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<GpuEncodeMetricsOutput, WgpuError> {
        let (total_cells, sub) = self.submit_stage12(device, queue, splats, opts, true)?;
        let cell_counts = Self::map_and_read::<u32>(
            &self.device,
            &self.rb_counts,
            total_cells as usize,
            sub.as_ref(),
        )?;
        let cell_boundary = Self::map_and_read::<u32>(
            &self.device,
            &self.rb_boundary,
            total_cells as usize,
            None,
        )?;
        let rb_m = self.rb_metrics.as_ref().ok_or(WgpuError::ReadbackFailed(
            "encoder metrics readback buffer missing",
        ))?;
        let metrics = Self::map_and_read::<GpuSplatMetrics>(&self.device, rb_m, splats.len(), None)?;
        Ok(GpuEncodeMetricsOutput {
            cell_counts,
            cell_boundary,
            metrics,
        })
    }

    /// GPU-accelerated AtlasLC (`WSA1`) encode using a caller-supplied [`FrameEncoder`].
    ///
    /// Executes Stage 1 voxelization, 6-neighbor silhouette classification, importance
    /// scoring, and Stage 2 spherical rank key generation on the GPU, then performs
    /// deterministic silhouette-preserving water-filling + 2D rank ordering + Stage 3
    /// `WSA1` packing via [`pack_indexed_atlas_with`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_gaussians_with<E: FrameEncoder>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
        encoder: &mut E,
    ) -> Result<(Vec<u8>, AtlasInfo), WgpuError> {
        let mut gpu = self.compute_stage12_metrics(device, queue, splats, opts)?;
        let n = splats.len();
        let target = opts
            .target_splats
            .map(|t| (t as usize).clamp(1, n))
            .unwrap_or_else(|| {
                ((n as f32 * opts.retention_ratio).round() as usize).clamp(1, n)
            });

        let kept_indices = if target >= n {
            (0..n).collect::<Vec<usize>>()
        } else {
            water_fill_select_from_gpu(
                &gpu,
                target,
                opts.min_per_boundary_cell,
                opts.silhouette_weight.max(0.0),
            )
        };

        // Recompute GPU spherical rank keys against the post-prune retained AABB whenever
        // pruning removed an input extremum (matching CPU `mod.rs` / `sort.rs`).
        if kept_indices.len() < n {
            let pre_bounds = compute_per_axis_bounds(splats, None);
            let post_bounds = compute_per_axis_bounds(splats, Some(&kept_indices));
            if post_bounds != pre_bounds {
                gpu.metrics = self.recompute_spherical_keys_on_gpu(
                    device,
                    queue,
                    n as u32,
                    opts,
                    post_bounds.0,
                    post_bounds.1,
                )?;
            }
        }

        let (width, height) = choose_atlas_dimensions(kept_indices.len());
        let order = spherical_order_from_gpu_metrics(&kept_indices, &gpu.metrics, width, height);

        let (bytes, mut info) =
            pack_indexed_atlas_with(splats, &order, width, height, opts, encoder)
                .map_err(|_| WgpuError::InvalidInput("pack_indexed_atlas_with failed"))?;

        let occupied_cells = gpu.cell_counts.iter().filter(|&&c| c > 0).count() as u32;
        let boundary_total = gpu.cell_boundary.iter().filter(|&&b| b != 0).count() as u32;
        let mut retained_boundary = vec![false; gpu.cell_boundary.len()];
        for &idx in &order {
            let cid = gpu.metrics[idx].cell_id as usize;
            if gpu.cell_boundary[cid] != 0 {
                retained_boundary[cid] = true;
            }
        }
        info.input_splat_count = n as u32;
        info.kept_splat_count = order.len() as u32;
        info.occupied_cells = occupied_cells;
        info.boundary_cells_total = boundary_total;
        info.boundary_cells_retained = retained_boundary.into_iter().filter(|&b| b).count() as u32;
        Ok((bytes, info))
    }

    /// GPU-accelerated AtlasLC encode for `PlaneCodec::Rans` / `PlaneCodec::Raw` (zero Zstd dep).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_gaussians_no_zstd(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<(Vec<u8>, AtlasInfo), WgpuError> {
        let mut codec = NoZstdCodec;
        self.encode_gaussians_with(device, queue, splats, opts, &mut codec)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn recompute_spherical_keys_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        count: u32,
        opts: &AtlasOptions,
        min_p: [f32; 3],
        max_p: [f32; 3],
    ) -> Result<Vec<GpuSplatMetrics>, WgpuError> {
        let grid_res = opts.grid_resolution.clamp(4, MAX_GRID_RES);
        let total_cells = grid_res * grid_res * grid_res;
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let ex = max_p[0] - min_p[0];
        let ey = max_p[1] - min_p[1];
        let ez = max_p[2] - min_p[2];
        let max_r = 0.5 * (ex * ex + ey * ey + ez * ez).sqrt();
        let inv_max_r_q14 = if max_r > 1e-12 { 16383.0 / max_r } else { 0.0 };
        let inv_ext = [
            if ex > 0.0 { 1.0 / ex } else { 0.0 },
            if ey > 0.0 { 1.0 / ey } else { 0.0 },
            if ez > 0.0 { 1.0 / ez } else { 0.0 },
        ];
        let total_wg = count.div_ceil(ENC_WG_SIZE);
        let wg_x = total_wg.min(MAX_WG_PER_DIM);
        let wg_y = total_wg.div_ceil(wg_x);
        let row_stride = wg_x * ENC_WG_SIZE;

        let params = GpuEncodeParams {
            splat_count: count,
            grid_res,
            total_cells,
            dispatch_row_stride: row_stride,
            bbox_min: [min_p[0], min_p[1], min_p[2], 0.0],
            inv_extent: [inv_ext[0], inv_ext[1], inv_ext[2], 0.0],
            center_inv_radius: [center[0], center[1], center[2], inv_max_r_q14],
            silhouette_weight: opts.silhouette_weight.max(0.0),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let metric_bytes = checked_buf_bytes(count as usize, size_of::<GpuSplatMetrics>())?;
        let rb_m = self.rb_metrics.as_ref().ok_or(WgpuError::ReadbackFailed(
            "encoder metrics readback buffer missing",
        ))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-gpu-encode-respherical"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-respherical"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.spherical_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(&self.metrics_buf, 0, rb_m, 0, metric_bytes);
        let sub = queue.submit(std::iter::once(encoder.finish()));
        Self::map_and_read::<GpuSplatMetrics>(&self.device, rb_m, count as usize, Some(&sub))
    }

    /// GPU-resident metrics buffer written by [`Self::dispatch_stage12_on_gpu`].
    #[inline]
    pub fn metrics_buffer(&self) -> &wgpu::Buffer {
        &self.metrics_buf
    }

    /// Monotonic counter incremented only when GPU buffers grow (`0` after construction).
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }
}

/// Compute finite position AABB independently per axis (matching CPU `simd.rs` + `sort.rs`).
fn compute_per_axis_bounds(
    splats: &[Gaussian3D],
    indices: Option<&[usize]>,
) -> ([f32; 3], [f32; 3]) {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut acc = |pos: [f32; 3]| {
        for a in 0..3 {
            if pos[a].is_finite() {
                min_p[a] = min_p[a].min(pos[a]);
                max_p[a] = max_p[a].max(pos[a]);
            }
        }
    };
    match indices {
        Some(idxs) => {
            for &i in idxs {
                acc(splats[i].pos);
            }
        }
        None => {
            for g in splats {
                acc(g.pos);
            }
        }
    }
    for a in 0..3 {
        if !min_p[a].is_finite() || !max_p[a].is_finite() {
            min_p[a] = 0.0;
            max_p[a] = 0.0;
        }
    }
    (min_p, max_p)
}

/// Deterministic silhouette-preserving water-filling matching CPU `prune_local_competition`:
/// uses `(6 - occ) / 6.0` boundary scores, capacity-adjusted boundary minimums, and
/// boundary-weighted proportional spare water-filling.
#[cfg(not(target_arch = "wasm32"))]
fn water_fill_select_from_gpu(
    gpu: &GpuEncodeMetricsOutput,
    target: usize,
    min_per_boundary_cell: u32,
    silhouette_weight: f32,
) -> Vec<usize> {
    let total_cells = gpu.cell_counts.len();
    let n = gpu.metrics.len();

    // Build flat CSR buckets per cell.
    let mut offsets = vec![0usize; total_cells + 1];
    for c in 0..total_cells {
        offsets[c + 1] = offsets[c] + gpu.cell_counts[c] as usize;
    }
    let mut cursor = offsets[..total_cells].to_vec();
    let mut buckets = vec![0usize; n];
    for (i, m) in gpu.metrics.iter().enumerate() {
        let cid = m.cell_id as usize;
        let pos = cursor[cid];
        buckets[pos] = i;
        cursor[cid] = pos + 1;
    }

    let bscore = |c: usize| -> f32 { (gpu.cell_boundary[c] as f32) * (1.0 / 6.0) };

    let mut alloc = vec![0usize; total_cells];
    let mut allocated = 0usize;
    let min_b = min_per_boundary_cell.max(1) as usize;

    // Step 1: Capacity-adjusted guaranteed boundary floor matching CPU `prune.rs`.
    let boundary_cells: Vec<usize> = (0..total_cells)
        .filter(|&c| gpu.cell_counts[c] > 0 && gpu.cell_boundary[c] != 0)
        .collect();
    let total_min_b: usize = boundary_cells
        .iter()
        .map(|&c| (gpu.cell_counts[c] as usize).min(min_b))
        .sum();

    if total_min_b <= target {
        for &c in &boundary_cells {
            let take = (gpu.cell_counts[c] as usize).min(min_b);
            alloc[c] = take;
            allocated += take;
        }
    } else {
        // Budget smaller than boundary floor: rank boundary cells by max boosted importance.
        let mut ranked: Vec<(f32, usize)> = boundary_cells
            .iter()
            .map(|&c| {
                let max_imp = buckets[offsets[c]..offsets[c + 1]]
                    .iter()
                    .map(|&i| gpu.metrics[i].importance)
                    .fold(f32::NEG_INFINITY, f32::max);
                (max_imp, c)
            })
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, c) in ranked.iter().take(target) {
            alloc[c] = 1;
            allocated += 1;
        }
    }

    // Step 2: Boundary-weighted proportional water-filling matching CPU `prune.rs`.
    let sw = silhouette_weight.max(0.0);
    let mut rem = target.saturating_sub(allocated);
    while rem > 0 {
        let mut total_slack = 0usize;
        let mut total_weight = 0.0f64;
        for c in 0..total_cells {
            let cap = gpu.cell_counts[c] as usize;
            let slack = cap - alloc[c];
            if slack > 0 {
                total_slack += slack;
                total_weight += (slack as f64) * (1.0 + f64::from(sw * bscore(c)));
            }
        }
        if total_slack == 0 {
            break;
        }
        if rem >= total_slack {
            for c in 0..total_cells {
                alloc[c] = gpu.cell_counts[c] as usize;
            }
            break;
        }

        let mut added = 0usize;
        if total_weight > 0.0 {
            let inv_w = (rem as f64) / total_weight;
            for c in 0..total_cells {
                let cap = gpu.cell_counts[c] as usize;
                let slack = cap - alloc[c];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscore(c)));
                    let grant = ((w * inv_w) as usize).min(slack);
                    alloc[c] += grant;
                    added += grant;
                }
            }
        }
        rem -= added;

        if added == 0 {
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            for c in 0..total_cells {
                let cap = gpu.cell_counts[c] as usize;
                let slack = cap - alloc[c];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscore(c)));
                    candidates.push((w, c));
                }
            }
            candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, c) in candidates.iter().take(rem) {
                alloc[c] += 1;
            }
            break;
        }
    }

    // Step 3: Select top-k per cell via O(cell_len) partial selection.
    let mut kept = Vec::with_capacity(target);
    for c in 0..total_cells {
        let k = alloc[c];
        if k == 0 {
            continue;
        }
        let slice = &mut buckets[offsets[c]..offsets[c + 1]];
        if k < slice.len() {
            slice.select_nth_unstable_by(k - 1, |&a, &b| {
                gpu.metrics[b]
                    .importance
                    .total_cmp(&gpu.metrics[a].importance)
                    .then_with(|| a.cmp(&b))
            });
            kept.extend_from_slice(&slice[..k]);
        } else {
            kept.extend_from_slice(slice);
        }
    }
    kept
}

/// Deterministic collision-free 1-to-1 spherical 2D rank ordering matching CPU `sort.rs`:
/// row-aligned radial shells (`shell_rows = ceil(H / shells)`), polar sorting per shell,
/// and ascending `(phi, orig_idx)` ordering per `W`-wide latitudinal band.
#[cfg(not(target_arch = "wasm32"))]
fn spherical_order_from_gpu_metrics(
    kept: &[usize],
    metrics: &[GpuSplatMetrics],
    width: u32,
    height: u32,
) -> Vec<usize> {
    let w = width as usize;
    let h = height as usize;
    let n = kept.len();
    if n <= 1 {
        return kept.to_vec();
    }

    let radial_shells = if h >= 32 { 4usize } else { 1usize };
    let mut items: Vec<(u32, u32, u32, usize)> = kept
        .iter()
        .map(|&idx| {
            let m = metrics[idx];
            let theta = (m.sph_theta_phi >> 14) & 0x3fff;
            let phi = m.sph_theta_phi & 0x3fff;
            (m.sph_r, theta, phi, idx)
        })
        .collect();

    if radial_shells > 1 {
        items.sort_unstable_by_key(|&(r, theta, phi, idx)| (r, theta, phi, idx));
        let shell_rows = h.div_ceil(radial_shells);
        let shell_len = shell_rows * w;
        for shell in items.chunks_mut(shell_len) {
            shell.sort_unstable_by_key(|&(r, theta, phi, idx)| (theta, phi, idx, r));
            for band in shell.chunks_mut(w) {
                band.sort_unstable_by_key(|&(_, _, phi, idx)| (phi, idx));
            }
        }
    } else {
        items.sort_unstable_by_key(|&(r, theta, phi, idx)| (theta, phi, idx, r));
        for band in items.chunks_mut(w) {
            band.sort_unstable_by_key(|&(_, _, phi, idx)| (phi, idx));
        }
    }

    items.into_iter().map(|(_, _, _, idx)| idx).collect()
}
