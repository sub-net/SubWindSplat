use std::sync::{Mutex, MutexGuard, OnceLock};

use sub_windsplat_core::atlas::{
    decode_atlas, decode_atlas_planes, decode_atlas_raw_planes, decode_atlas_raw_planes_ruzstd,
    encode_atlas, encode_progressive_atlas, generate_synthetic_canopy_asset,
    prune_local_competition, quaternion_dot_abs, quaternion_to_rotation_matrix,
    rotation_matrix_det, spherical_sort_2d_indexed, AtlasHeader, AtlasOptions, AtlasPredictor,
    Gaussian3D, GpuPackedSplat, PlaneCodec, ProgressiveAtlasOptions, ProgressiveStreamDecoder,
};
use sub_windsplat_core::ZstdCodec;
use sub_windsplat_wgpu::{
    AtlasDepthSorter, AtlasGpuEncoder, AtlasReconstructor, RenderGaussian, SortCameraParams,
};

struct HeadlessGpu {
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

static HEADLESS_GPU: OnceLock<Option<HeadlessGpu>> = OnceLock::new();
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn acquire_headless_device() -> Option<(MutexGuard<'static, ()>, wgpu::Device, wgpu::Queue)> {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = HEADLESS_GPU
        .get_or_init(|| {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
                ..Default::default()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                }))?;
            let info = adapter.get_info();
            eprintln!(
                "Using headless wgpu adapter for AtlasLC parity: {} ({:?}, {:?})",
                info.name, info.device_type, info.backend
            );
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("subwsp-atlas-headless-test"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .ok()?;
            Some(HeadlessGpu {
                _instance: instance,
                _adapter: adapter,
                device,
                queue,
            })
        })
        .as_ref()?;
    Some((guard, gpu.device.clone(), gpu.queue.clone()))
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm]
}

/// Three asymmetric Gaussians positioned along `+X`, `+Y`, and `+Z` in the right-handed
/// metric object frame, each with distinct anisotropic scales and distinct 3D rotations.
fn asymmetric_landmarks() -> [Gaussian3D; 3] {
    [
        // +X landmark: 45 deg about Z
        Gaussian3D {
            pos: [2.25, 0.10, -0.05],
            scale: [-1.2, -3.4, -2.1],
            rot: normalize_quat([0.9238795, 0.0, 0.0, 0.3826834]),
            opacity: 2.4,
            sh_dc: [0.85, -0.20, 0.15],
            sh_rest: None,
        },
        // +Y landmark: 60 deg about X
        Gaussian3D {
            pos: [-0.15, 2.60, 0.20],
            scale: [-3.1, -1.0, -2.6],
            rot: normalize_quat([0.8660254, 0.5, 0.0, 0.0]),
            opacity: 1.9,
            sh_dc: [-0.30, 0.90, 0.05],
            sh_rest: None,
        },
        // +Z landmark: compound asymmetric rotation (non-axis-aligned)
        Gaussian3D {
            pos: [0.08, -0.22, 3.10],
            scale: [-2.8, -2.0, -0.9],
            rot: normalize_quat([0.65, 0.35, -0.55, 0.3905125]),
            opacity: 2.8,
            sh_dc: [0.10, 0.25, 0.92],
            sh_rest: None,
        },
    ]
}

fn verify_landmarks_unpacked(
    header: &AtlasHeader,
    packed_splats: &[GpuPackedSplat],
    expected_landmarks: &[Gaussian3D; 3],
) {
    let extent = header.extent_xyz_m();
    let max_pos_tol = extent[0].max(extent[1]).max(extent[2]) / 65_534.0 + 1e-4;

    let unpacked: Vec<Gaussian3D> = packed_splats.iter().map(|s| s.unpack(header)).collect();

    for (idx, expected) in expected_landmarks.iter().enumerate() {
        // Spherical sorting permutes splat order; locate the unique closest reconstructed landmark.
        let best = unpacked
            .iter()
            .min_by(|a, b| {
                let da = (a.pos[0] - expected.pos[0]).powi(2)
                    + (a.pos[1] - expected.pos[1]).powi(2)
                    + (a.pos[2] - expected.pos[2]).powi(2);
                let db = (b.pos[0] - expected.pos[0]).powi(2)
                    + (b.pos[1] - expected.pos[1]).powi(2)
                    + (b.pos[2] - expected.pos[2]).powi(2);
                da.total_cmp(&db)
            })
            .expect("non-empty unpacked splats");

        for axis in 0..3 {
            let err = (best.pos[axis] - expected.pos[axis]).abs();
            assert!(
                err <= max_pos_tol,
                "landmark {idx} axis {axis} position error {err} exceeds {max_pos_tol}"
            );
        }

        // Verify right-handed rotation matrix determinant det(R) = +1 and quaternion agreement.
        // `GpuPackedSplat` stores 7-bit smallest-three components (~0.8 deg quantization).
        let qdot = quaternion_dot_abs(best.rot, expected.rot);
        assert!(
            qdot >= 0.998,
            "landmark {idx} GPU-unpacked quaternion dot {qdot} below 0.998"
        );
        let r_hat = quaternion_to_rotation_matrix(best.rot);
        let det = rotation_matrix_det(&r_hat);
        assert!(
            (det - 1.0).abs() <= 1e-4,
            "landmark {idx} rotation matrix handedness det(R) = {det} (expected +1.0)"
        );

        // Verify principal axis direction (first column of R = R * e_x) matches within tolerance.
        let r_exp = quaternion_to_rotation_matrix(expected.rot);
        let axis_dot =
            r_hat[0][0] * r_exp[0][0] + r_hat[1][0] * r_exp[1][0] + r_hat[2][0] * r_exp[2][0];
        assert!(
            axis_dot >= 0.995,
            "landmark {idx} principal X-axis alignment dot {axis_dot} below 0.995"
        );
    }
}

#[test]
fn cpu_packed_splats_preserve_asymmetric_landmark_orientation() {
    let landmarks = asymmetric_landmarks();
    let mut splats = generate_synthetic_canopy_asset(600, 7, false);
    splats.extend_from_slice(&landmarks);

    let (encoded, _) = encode_atlas(&splats, &AtlasOptions::no_pruning()).unwrap();
    let planes = decode_atlas_planes(&encoded).unwrap();
    let packed = planes.pack_gpu_splats();
    assert_eq!(packed.len(), splats.len());
    verify_landmarks_unpacked(&planes.header, &packed, &landmarks);
}

#[test]
fn gpu_atlas_unpack_bit_exact_parity_and_landmark_orientation() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live AtlasLC GPU parity test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut reconstructor = AtlasReconstructor::new(&device);

    // Exercise multi-workgroup (> 1024 splats = > 256 words) and all tail mod-4 remainders
    // (0, 1, 2, 3), full 10-bit & compact 8-bit rotations, 12/14/16-bit positions, and
    // Zstd/rANS/Raw plane codecs.
    let configs = [
        (1103usize, 16u8, false, PlaneCodec::Zstd),
        (1024usize, 16u8, true, PlaneCodec::Zstd),
        (777usize, 16u8, false, PlaneCodec::Zstd),
        (515usize, 14u8, true, PlaneCodec::Rans),
        (4usize, 16u8, false, PlaneCodec::Raw),
        (3usize, 12u8, false, PlaneCodec::Raw),
        (2usize, 16u8, true, PlaneCodec::Zstd),
        (1usize, 16u8, true, PlaneCodec::Zstd),
    ];

    let mut settled_gen: Option<u64> = None;

    for (base_count, pos_bits, compact_rot, plane_codec) in configs {
        let mut splats = if base_count <= 3 {
            landmarks[..base_count].to_vec()
        } else {
            let mut cloud = generate_synthetic_canopy_asset(base_count - 3, 19, false);
            cloud.extend_from_slice(&landmarks);
            cloud
        };
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits,
            compact_rot,
            plane_codec,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&splats, &opts).unwrap();
        let planes = decode_atlas_planes(&encoded).unwrap();

        let cpu_packed = planes.pack_gpu_splats();
        let cpu_flat = planes.pack_gpu_splats_flat();

        let gpu_flat = reconstructor
            .unpack_to_u32_vec(&device, &queue, &planes)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "GPU vs CPU flat u32 mismatch (n={}, pos_bits={pos_bits}, compact_rot={compact_rot}, codec={plane_codec:?})",
            splats.len()
        );
        assert_eq!(reconstructor.last_count(), planes.header.splat_count);

        let gpu_packed = reconstructor
            .unpack_to_vec(&device, &queue, &planes)
            .unwrap();
        assert_eq!(gpu_packed, cpu_packed);

        if base_count >= 3 && pos_bits == 16 {
            verify_landmarks_unpacked(&planes.header, &gpu_packed, &landmarks);
        }

        // Also verify zero-copy GPU-resident `unpack()` path succeeds without readback.
        let buf = reconstructor.unpack(&device, &queue, &planes).unwrap();
        assert!(buf.size() >= (splats.len() as u64) * 16);

        // After the largest config (1103 splats) allocates capacity, all subsequent unpacks
        // at <= capacity (including full-rot <-> compact-rot switches) must perform zero
        // GPU buffer reallocations and zero bind-group rebuilds.
        if let Some(expected_gen) = settled_gen {
            assert_eq!(
                reconstructor.buffer_generation(),
                expected_gen,
                "unexpected GPU buffer reallocation / bind-group rebuild for count <= capacity"
            );
        } else {
            assert!(reconstructor.capacity_splats() >= base_count);
            settled_gen = Some(reconstructor.buffer_generation());
        }
        splats.clear();
    }
}

fn verify_render_gaussians_match_cpu(
    header: &AtlasHeader,
    cpu_packed: &[GpuPackedSplat],
    gpu_render: &[RenderGaussian],
) {
    assert_eq!(gpu_render.len(), cpu_packed.len());
    for (i, (packed, g)) in cpu_packed.iter().zip(gpu_render.iter()).enumerate() {
        let cpu = packed.unpack(header);
        for axis in 0..3 {
            let err = (g.pos_alpha[axis] - cpu.pos[axis]).abs();
            assert!(err <= 1e-4, "splat {i} pos[{axis}] err {err} > 1e-4");
            let exp_s = cpu.scale[axis].exp();
            let s_err = (g.scale_logit_op[axis] - exp_s).abs();
            let s_tol = 1e-4 + exp_s.abs() * 1e-4;
            assert!(
                s_err <= s_tol,
                "splat {i} exp(scale[{axis}]) err {s_err} > {s_tol}"
            );
            let sh_err = (g.sh_dc_pad[axis] - cpu.sh_dc[axis]).abs();
            assert!(
                sh_err <= 1e-4,
                "splat {i} sh_dc[{axis}] err {sh_err} > 1e-4"
            );
        }
        assert_eq!(g.sh_dc_pad[3], 0.0);

        let logit_err = (g.scale_logit_op[3] - cpu.opacity).abs();
        assert!(logit_err <= 1e-4, "splat {i} logit_op err {logit_err}");
        let expected_alpha = 1.0 / (1.0 + (-cpu.opacity.clamp(-80.0, 80.0)).exp());
        let alpha_err = (g.pos_alpha[3] - expected_alpha).abs();
        assert!(alpha_err <= 1e-4, "splat {i} alpha err {alpha_err}");

        assert!(
            g.rot_quat[0] >= -1e-6,
            "splat {i} quaternion w={} not canonicalized >= 0",
            g.rot_quat[0]
        );
        let qdot = quaternion_dot_abs(g.rot_quat, cpu.rot);
        assert!(
            qdot >= 0.99999,
            "splat {i} GPU dequant quat dot {qdot} < 0.99999"
        );
        let r = quaternion_to_rotation_matrix(g.rot_quat);
        let det = rotation_matrix_det(&r);
        assert!(
            (det - 1.0).abs() <= 1e-4,
            "splat {i} GPU dequant det(R) = {det} (expected +1.0)"
        );
    }
}

#[test]
fn gpu_atlas_unpredict_and_dequant_bit_exact_parity_across_all_predictors() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping GPU unpredict/dequant parity test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut reconstructor = AtlasReconstructor::new(&device);

    // Test every predictor explicitly (Raw, LeftDelta, Med2d, Paeth2d) plus auto-selected
    // predictor, across Zstd & rANS, full & compact rot, 12/14/16-bit pos, and both
    // W % 4 == 0 wavefront and non-multiple-of-4 counts.
    let cases: &[(usize, u8, bool, PlaneCodec, Option<AtlasPredictor>)] = &[
        (
            1103,
            16,
            false,
            PlaneCodec::Zstd,
            Some(AtlasPredictor::Med2d),
        ),
        (
            1024,
            16,
            false,
            PlaneCodec::Zstd,
            Some(AtlasPredictor::Paeth2d),
        ),
        (
            777,
            16,
            true,
            PlaneCodec::Rans,
            Some(AtlasPredictor::LeftDelta),
        ),
        (515, 14, true, PlaneCodec::Rans, Some(AtlasPredictor::Raw)),
        (603, 16, false, PlaneCodec::Zstd, None),
        (5, 12, false, PlaneCodec::Raw, Some(AtlasPredictor::Paeth2d)),
        (3, 16, true, PlaneCodec::Zstd, Some(AtlasPredictor::Med2d)),
        (
            1,
            16,
            false,
            PlaneCodec::Raw,
            Some(AtlasPredictor::LeftDelta),
        ),
    ];

    let mut settled_gen: Option<u64> = None;

    for &(base_count, pos_bits, compact_rot, plane_codec, predictor) in cases {
        let splats = if base_count <= 3 {
            landmarks[..base_count].to_vec()
        } else {
            let mut cloud = generate_synthetic_canopy_asset(base_count - 3, 29, false);
            cloud.extend_from_slice(&landmarks);
            cloud
        };
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits,
            compact_rot,
            plane_codec,
            predictor,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&splats, &opts).unwrap();
        let cpu_planes = decode_atlas_planes(&encoded).unwrap();
        let cpu_flat = cpu_planes.pack_gpu_splats_flat();
        let cpu_packed = cpu_planes.pack_gpu_splats();
        let raw_planes = decode_atlas_raw_planes(&encoded).unwrap();

        // 1. GPU unpredict + unpack must be 100% bit-exact with CPU decode_atlas_planes().
        let gpu_flat = reconstructor
            .unpack_raw_to_u32_vec(&device, &queue, &raw_planes)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "GPU unpredict+unpack mismatch (n={base_count}, pos_bits={pos_bits}, compact={compact_rot}, pred={predictor:?})"
        );

        // 2. Standalone dequantize_to_vec() on the unpacked buffer must match CPU unpack.
        let gpu_render_step = reconstructor
            .dequantize_to_vec(&device, &queue, &raw_planes.header)
            .unwrap();
        verify_render_gaussians_match_cpu(&raw_planes.header, &cpu_packed, &gpu_render_step);

        // 3. Fused single-submission raw -> unpredict -> unpack -> dequantize must match exactly.
        let gpu_render_fused = reconstructor
            .unpack_and_dequantize_raw_to_vec(&device, &queue, &raw_planes)
            .unwrap();
        assert_eq!(gpu_render_fused, gpu_render_step);

        // 4. Verify zero-copy GPU-resident entry points (`unpack_raw_planes_on_gpu`,
        // `dequantize_on_gpu`, `unpack_and_dequantize_raw`) and buffer/bind-group reuse.
        let _ = reconstructor
            .unpack_raw_planes_on_gpu(&device, &queue, &raw_planes)
            .unwrap();
        let _ = reconstructor
            .dequantize_on_gpu(&device, &queue, &raw_planes.header)
            .unwrap();
        let render_buf = reconstructor
            .unpack_and_dequantize_raw(&device, &queue, &raw_planes)
            .unwrap();
        assert!(render_buf.size() >= (splats.len() as u64) * 64);

        if let Some(expected_gen) = settled_gen {
            assert_eq!(
                reconstructor.buffer_generation(),
                expected_gen,
                "unexpected GPU buffer reallocation / bind-group rebuild at <= capacity"
            );
        } else {
            settled_gen = Some(reconstructor.buffer_generation());
        }
    }

    // Also exercise the non-multiple-of-4 width fallback explicitly by fabricating a small
    // 5x3 raw atlas (W = 5, H = 3) across LeftDelta, Med2d, and Paeth2d.
    let small_splats = generate_synthetic_canopy_asset(15, 77, false);
    for pred in [
        AtlasPredictor::LeftDelta,
        AtlasPredictor::Med2d,
        AtlasPredictor::Paeth2d,
    ] {
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            predictor: Some(pred),
            plane_codec: PlaneCodec::Raw,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&small_splats, &opts).unwrap();
        let mut raw = decode_atlas_raw_planes(&encoded).unwrap();
        // Reshape the 15+ pixels to 5x3 (W % 4 != 0) to hit the sequential WGSL fallback.
        raw.header.atlas_width = 5;
        raw.header.atlas_height = 3;
        raw.header.splat_count = 15;
        for p in [
            &mut raw.pos_x_hi,
            &mut raw.pos_x_lo,
            &mut raw.pos_y_hi,
            &mut raw.pos_y_lo,
            &mut raw.pos_z_hi,
            &mut raw.pos_z_lo,
            &mut raw.scale_x,
            &mut raw.scale_y,
            &mut raw.scale_z,
            &mut raw.rot_0,
            &mut raw.rot_1,
            &mut raw.rot_2,
            &mut raw.opacity,
            &mut raw.sh_dc_r,
            &mut raw.sh_dc_g,
            &mut raw.sh_dc_b,
        ] {
            p.truncate(15);
        }
        if let Some(ref mut r3) = raw.rot_3 {
            r3.truncate(15);
        }
        let cpu_unpred = raw.unpredict_cpu().unwrap();
        let cpu_flat = cpu_unpred.pack_gpu_splats_flat();
        let gpu_flat = reconstructor
            .unpack_raw_to_u32_vec(&device, &queue, &raw)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "non-multiple-of-4 width (5x3) GPU unpredict mismatch for {pred:?}"
        );
    }
}

fn cpu_depth_sort(gaussians: &[RenderGaussian], cam: &SortCameraParams) -> Vec<u32> {
    let front_to_back = (cam.flags & SortCameraParams::FLAG_FRONT_TO_BACK) != 0;
    let cull_near = (cam.flags & SortCameraParams::FLAG_CULL_BEHIND_NEAR) != 0;
    let mut keyed: Vec<(u32, u32)> = gaussians
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let d = (g.pos_alpha[0] - cam.cam_pos[0]) * cam.cam_fwd[0]
                + (g.pos_alpha[1] - cam.cam_pos[1]) * cam.cam_fwd[1]
                + (g.pos_alpha[2] - cam.cam_pos[2]) * cam.cam_fwd[2];
            let key = if cull_near && d < cam.near_plane {
                u32::MAX
            } else {
                let bits = if d == 0.0 { 0u32 } else { d.to_bits() };
                let mask = if (bits & 0x8000_0000) != 0 {
                    0xffff_ffff
                } else {
                    0x8000_0000
                };
                let asc = bits ^ mask;
                if front_to_back {
                    asc
                } else {
                    !asc
                }
            };
            (key, i as u32)
        })
        .collect();
    keyed.sort_by_key(|&(k, idx)| (k, idx));
    keyed.into_iter().map(|(_, idx)| idx).collect()
}

#[test]
fn gpu_atlas_depth_sorter_matches_cpu_back_to_front_and_front_to_back() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping GPU depth sorter parity test.");
        return;
    };

    let mut sorter = AtlasDepthSorter::new(&device);
    let mut settled_gen: Option<u64> = None;

    // Exercise non-power-of-2, single-element, multi-workgroup, and 3-level scan counts.
    for count in [4099usize, 1024, 257, 3, 1] {
        let mut gaussians = Vec::with_capacity(count);
        for i in 0..count {
            // Mix negative depths, -0.0 / +0.0, exact ties (every 7th splat shares depth), and large depths.
            let z = match i % 11 {
                0 => -0.0f32,
                1 => 0.0f32,
                2 => -3.5 - ((i / 11) as f32) * 0.25,
                3 | 4 => 1.75, // deliberate tie
                _ => ((i as i32 * 37 % 1009) - 500) as f32 * 0.03125,
            };
            let x = ((i * 13) % 97) as f32 * 0.05 - 2.0;
            let y = ((i * 17) % 89) as f32 * 0.05 - 2.0;
            gaussians.push(RenderGaussian {
                pos_alpha: [x, y, z, 0.9],
                scale_logit_op: [0.05, 0.05, 0.05, 2.0],
                rot_quat: [1.0, 0.0, 0.0, 0.0],
                sh_dc_pad: [0.5, 0.5, 0.5, 0.0],
            });
        }

        let render_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-sort-render-buf"),
            size: ((count * std::mem::size_of::<RenderGaussian>()) as u64).max(64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&render_buf, 0, bytemuck::cast_slice(&gaussians));

        let exact_cameras = [
            SortCameraParams::back_to_front([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            SortCameraParams::front_to_back([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            SortCameraParams::back_to_front([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).with_near_cull(0.0),
        ];

        for cam in &exact_cameras {
            let gpu_idx = sorter
                .sort_to_vec(&device, &queue, &render_buf, count as u32, cam)
                .unwrap();
            let cpu_idx = cpu_depth_sort(&gaussians, cam);
            assert_eq!(
                gpu_idx, cpu_idx,
                "GPU depth sort mismatch (count={count}, flags={})",
                cam.flags
            );
            assert_eq!(sorter.last_count(), count as u32);

            let _ = sorter
                .sort_render_buffer(&device, &queue, &render_buf, count as u32, cam)
                .unwrap();
        }

        // Also test an oblique 3D camera direction (hardware FMA in WGSL `dot()` may break
        // 1-ULP ties differently from scalar CPU add/mul, so verify exact permutation + monotonic depth).
        let oblique = SortCameraParams::front_to_back([0.5, -0.25, 1.0], [0.3, -0.4, 0.866_025_4]);
        let gpu_oblique = sorter
            .sort_to_vec(&device, &queue, &render_buf, count as u32, &oblique)
            .unwrap();
        assert_eq!(gpu_oblique.len(), count);
        let mut seen = vec![false; count];
        let mut prev_d = f32::NEG_INFINITY;
        for &idx in &gpu_oblique {
            let ui = idx as usize;
            assert!(!seen[ui], "duplicate splat index {ui} in oblique GPU sort");
            seen[ui] = true;
            let p = gaussians[ui].pos_alpha;
            let d = (p[0] - oblique.cam_pos[0]) * oblique.cam_fwd[0]
                + (p[1] - oblique.cam_pos[1]) * oblique.cam_fwd[1]
                + (p[2] - oblique.cam_pos[2]) * oblique.cam_fwd[2];
            assert!(
                d + 1e-5 >= prev_d,
                "oblique GPU sort not monotonic: prev={prev_d} cur={d}"
            );
            prev_d = d;
        }

        if let Some(expected_gen) = settled_gen {
            assert_eq!(
                sorter.buffer_generation(),
                expected_gen,
                "unexpected AtlasDepthSorter buffer reallocation at count={count} <= capacity"
            );
        } else {
            assert!(sorter.capacity_splats() >= count);
            settled_gen = Some(sorter.buffer_generation());
        }
    }
}

#[test]
fn gpu_atlas_encoder_preserves_silhouette_and_orientation() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping GPU encoder parity test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut splats = generate_synthetic_canopy_asset(6000, 42, false);
    splats.extend_from_slice(&landmarks);

    let mut gpu_enc = AtlasGpuEncoder::new(&device);
    let mut zstd = ZstdCodec::new().unwrap();

    // 1. 50% pruning with Zstd: must retain >= 95% exterior silhouette coarse cells.
    let opts_50 = AtlasOptions {
        grid_resolution: 32,
        retention_ratio: 0.5,
        ..AtlasOptions::default()
    };
    let (wsa1_50, info_50) = gpu_enc
        .encode_gaussians_with(&device, &queue, &splats, &opts_50, &mut zstd)
        .unwrap();
    let decoded_50 = decode_atlas(&wsa1_50).unwrap();
    assert_eq!(decoded_50.splat_count(), info_50.kept_splat_count as usize);

    let retention = info_50.boundary_cells_retained as f32 / info_50.boundary_cells_total as f32;
    assert!(
        retention >= 0.95,
        "GPU Stage 1-2 encoder exterior silhouette retention {retention:.4} < 0.95 ({}/{})",
        info_50.boundary_cells_retained,
        info_50.boundary_cells_total
    );
    // Independent CPU cross-check on decoded 3D positions in the same coarse G^3 voxel grid.
    let g = opts_50.grid_resolution as usize;
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for s in &splats {
        for a in 0..3 {
            min_p[a] = min_p[a].min(s.pos[a]);
            max_p[a] = max_p[a].max(s.pos[a]);
        }
    }
    let cell_of = |p: [f32; 3]| -> usize {
        let mut c = [0usize; 3];
        for a in 0..3 {
            let ext = max_p[a] - min_p[a];
            let t = if ext > 0.0 {
                ((p[a] - min_p[a]) / ext).clamp(0.0, 1.0)
            } else {
                0.0
            };
            c[a] = ((t * g as f32) as usize).min(g - 1);
        }
        (c[2] * g + c[1]) * g + c[0]
    };
    let mut orig_occ = vec![false; g * g * g];
    for s in &splats {
        orig_occ[cell_of(s.pos)] = true;
    }
    let mut dec_occ = vec![false; g * g * g];
    for s in &decoded_50.splats {
        dec_occ[cell_of(s.pos)] = true;
    }
    let mut total_b = 0usize;
    let mut kept_b = 0usize;
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let idx = (z * g + y) * g + x;
                if !orig_occ[idx] {
                    continue;
                }
                let is_boundary = x == 0
                    || x + 1 == g
                    || y == 0
                    || y + 1 == g
                    || z == 0
                    || z + 1 == g
                    || !orig_occ[idx - 1]
                    || !orig_occ[idx + 1]
                    || !orig_occ[idx - g]
                    || !orig_occ[idx + g]
                    || !orig_occ[idx - g * g]
                    || !orig_occ[idx + g * g];
                if is_boundary {
                    total_b += 1;
                    if dec_occ[idx] {
                        kept_b += 1;
                    }
                }
            }
        }
    }
    let decoded_ret = kept_b as f32 / total_b as f32;
    assert!(
        decoded_ret >= 0.95,
        "decoded GPU-encoded WSA1 exterior silhouette retention {decoded_ret:.4} < 0.95 ({kept_b}/{total_b})"
    );

    // 2. Full retention with rANS (no Zstd): verify >= 3 asymmetric landmarks & det(R)=+1.
    let opts_rans = AtlasOptions {
        retention_ratio: 1.0,
        plane_codec: PlaneCodec::Rans,
        ..AtlasOptions::default()
    };
    let (wsa1_rans, _) = gpu_enc
        .encode_gaussians_no_zstd(&device, &queue, &splats, &opts_rans)
        .unwrap();
    let planes_rans = decode_atlas_planes(&wsa1_rans).unwrap();
    verify_landmarks_unpacked(
        &planes_rans.header,
        &planes_rans.pack_gpu_splats(),
        &landmarks,
    );
}

#[test]
fn gpu_atlas_encoder_matches_cpu_on_pruned_extremum_extreme_logits_and_partial_nan() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping GPU encoder edge-case parity test.");
        return;
    };

    let mut gpu_enc = AtlasGpuEncoder::new(&device);
    let mut zstd = ZstdCodec::new().unwrap();

    // 1. Extreme negative logits (-21 vs -30) in the same coarse cell: GPU must preserve
    //    CPU `[-80, 80]` logit ordering and retain the -21 splat over the -30 splat.
    let mut logit_cloud = vec![
        Gaussian3D {
            pos: [0.0, 0.0, 0.0],
            scale: [-2.0, -2.0, -2.0],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: -30.0,
            sh_dc: [0.1, 0.0, 0.0],
            sh_rest: None,
        },
        Gaussian3D {
            pos: [0.01, 0.0, 0.0],
            scale: [-2.0, -2.0, -2.0],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: -21.0,
            sh_dc: [0.9, 0.0, 0.0],
            sh_rest: None,
        },
        // Anchor opposite corner so both test splats land in cell (0,0,0).
        Gaussian3D {
            pos: [4.0, 4.0, 4.0],
            scale: [-1.0, -1.0, -1.0],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: 4.0,
            sh_dc: [0.0, 0.9, 0.0],
            sh_rest: None,
        },
    ];
    let opts_logit = AtlasOptions {
        grid_resolution: 8,
        target_splats: Some(2),
        min_per_boundary_cell: 1,
        plane_codec: PlaneCodec::Raw,
        ..AtlasOptions::default()
    };
    let (gpu_logit_bytes, _) = gpu_enc
        .encode_gaussians_no_zstd(&device, &queue, &logit_cloud, &opts_logit)
        .unwrap();
    let gpu_logit_dec = decode_atlas(&gpu_logit_bytes).unwrap();
    let cpu_logit_dec = decode_atlas(&encode_atlas(&logit_cloud, &opts_logit).unwrap().0).unwrap();
    assert_eq!(gpu_logit_dec.splat_count(), 2);
    assert_eq!(cpu_logit_dec.splat_count(), 2);
    // Both CPU and GPU must keep the -21.0 splat (not -30.0).
    let min_gpu_op = gpu_logit_dec
        .splats
        .iter()
        .map(|s| s.opacity)
        .fold(f32::INFINITY, f32::min);
    assert!(
        (min_gpu_op - (-21.0)).abs() < 0.25,
        "GPU encoder failed to prefer logit -21 over -30 (min kept opacity = {min_gpu_op})"
    );
    logit_cloud.clear();

    // 2. Pruned outlier extremum: 16 distinct high-opacity boundary cells on a 4x4 YZ grid
    //    inside [-1, 1]^3 plus 1 far low-opacity outlier at [50.0, 0.0, 0.0] (17 boundary cells
    //    total). With target_splats = 16, both CPU and GPU must prune the far outlier so the
    //    post-prune AABB collapses from 50 m to [-1, 1]^3 before spherical key computation.
    let mut extremum_cloud = Vec::with_capacity(17);
    for iy in 0..4usize {
        for iz in 0..4usize {
            let i = iy * 4 + iz;
            let x = -1.0 + (i as f32) * (2.0 / 15.0);
            let y = -1.0 + (iy as f32) * (2.0 / 3.0);
            let z = -1.0 + (iz as f32) * (2.0 / 3.0);
            extremum_cloud.push(Gaussian3D {
                pos: [x, y, z],
                scale: [-2.0, -2.0, -2.0],
                rot: [1.0, 0.0, 0.0, 0.0],
                opacity: 3.0,
                sh_dc: [(i as f32) / 16.0, 0.2, 0.8],
                sh_rest: None,
            });
        }
    }
    extremum_cloud.push(Gaussian3D {
        pos: [50.0, 0.0, 0.0],
        scale: [-8.0, -8.0, -8.0],
        rot: [1.0, 0.0, 0.0, 0.0],
        opacity: -60.0,
        sh_dc: [0.0, 0.0, 0.0],
        sh_rest: None,
    });
    let opts_ext = AtlasOptions {
        grid_resolution: 16,
        target_splats: Some(16),
        min_per_boundary_cell: 1,
        plane_codec: PlaneCodec::Zstd,
        ..AtlasOptions::default()
    };
    let cpu_pruned = prune_local_competition(&extremum_cloud, &opts_ext);
    assert_eq!(cpu_pruned.kept_indices.len(), 16);
    assert!(!cpu_pruned.kept_indices.contains(&16));
    let cpu_layout = spherical_sort_2d_indexed(&extremum_cloud, &cpu_pruned.kept_indices);
    let (gpu_ext_bytes, _) = gpu_enc
        .encode_gaussians_with(&device, &queue, &extremum_cloud, &opts_ext, &mut zstd)
        .unwrap();
    let gpu_ext_dec = decode_atlas(&gpu_ext_bytes).unwrap();
    // Post-prune bounds must NOT include x = 50.0, and GPU spherical order must match CPU!
    assert!(
        gpu_ext_dec.header.pos_max_m[0] <= 1.05,
        "post-prune header max_x = {} unexpectedly retained pruned outlier",
        gpu_ext_dec.header.pos_max_m[0]
    );
    assert_eq!(gpu_ext_dec.splat_count(), cpu_layout.order.len());
    for (slot, &cpu_idx) in cpu_layout.order.iter().enumerate() {
        let g = gpu_ext_dec.splats[slot];
        let e = extremum_cloud[cpu_idx];
        for a in 0..3 {
            assert!(
                (g.pos[a] - e.pos[a]).abs() <= 1e-3,
                "post-prune spherical slot {slot} axis {a} diverged from CPU (gpu={}, cpu={})",
                g.pos[a],
                e.pos[a]
            );
        }
    }

    // 3. Partial-NaN axis bounds: a splat with `[NaN, 3.5, -2.5]` must still contribute its
    //    finite Y and Z coordinates to per-axis bounds (matching CPU `simd.rs`).
    let nan_cloud = vec![
        Gaussian3D {
            pos: [-1.0, -1.0, 0.0],
            scale: [-2.0; 3],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: 2.0,
            sh_dc: [0.5; 3],
            sh_rest: None,
        },
        Gaussian3D {
            pos: [1.0, 1.0, 1.0],
            scale: [-2.0; 3],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: 2.0,
            sh_dc: [0.5; 3],
            sh_rest: None,
        },
        Gaussian3D {
            pos: [f32::NAN, 3.5, -2.5],
            scale: [-2.0; 3],
            rot: [1.0, 0.0, 0.0, 0.0],
            opacity: 2.0,
            sh_dc: [0.5; 3],
            sh_rest: None,
        },
    ];
    let opts_nan = AtlasOptions {
        retention_ratio: 1.0,
        plane_codec: PlaneCodec::Raw,
        ..AtlasOptions::default()
    };
    let (gpu_nan_bytes, _) = gpu_enc
        .encode_gaussians_no_zstd(&device, &queue, &nan_cloud, &opts_nan)
        .unwrap();
    let gpu_nan_dec = decode_atlas(&gpu_nan_bytes).unwrap();
    assert!((gpu_nan_dec.header.pos_max_m[1] - 3.5).abs() <= 1e-5);
    assert!((gpu_nan_dec.header.pos_min_m[2] - (-2.5)).abs() <= 1e-5);
    assert!((gpu_nan_dec.header.pos_min_m[0] - (-1.0)).abs() <= 1e-5);
    assert!((gpu_nan_dec.header.pos_max_m[0] - 1.0).abs() <= 1e-5);
}

#[test]
fn gpu_progressive_three_layer_append_and_depth_sort_e2e() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping progressive WSAP GPU E2E test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut splats = generate_synthetic_canopy_asset(2048, 99, false);
    splats.extend_from_slice(&landmarks);

    let prog_opts = ProgressiveAtlasOptions::default();
    let (wsap, prog_info) = encode_progressive_atlas(&splats, &prog_opts).unwrap();
    assert_eq!(prog_info.header.layer_count, 3);

    let mut reconstructor = AtlasReconstructor::new(&device);
    let mut sorter = AtlasDepthSorter::new(&device);

    // Pre-reserve total capacity across all 3 layers -> zero reallocations during streaming.
    reconstructor
        .reserve_render_capacity(&device, prog_info.header.total_splat_count as usize)
        .unwrap();
    let reserved_gen = reconstructor.buffer_generation();

    let mut stream = ProgressiveStreamDecoder::new();
    let mut expected_render: Vec<RenderGaussian> = Vec::new();
    let mut dst_offset = 0u32;
    let cam = SortCameraParams::back_to_front([1.5, -2.0, 4.0], [-0.3, 0.4, -0.866_025_4]);

    for chunk in wsap.chunks(311) {
        stream.push_bytes(chunk).unwrap();
        while let Some((_layer_idx, layer_bytes)) = stream.take_next_layer_bytes() {
            let raw = decode_atlas_raw_planes_ruzstd(&layer_bytes).unwrap();
            let cpu_planes = raw.unpredict_cpu().unwrap();
            let cpu_packed = cpu_planes.pack_gpu_splats();

            let _ = reconstructor
                .unpack_and_dequantize_layer_into(&device, &queue, &raw, dst_offset)
                .unwrap();
            assert_eq!(
                reconstructor.buffer_generation(),
                reserved_gen,
                "progressive layer append must not reallocate after reserve_render_capacity"
            );

            dst_offset += raw.header.splat_count;
            assert_eq!(reconstructor.render_count(), dst_offset);

            // Accumulate CPU reference RenderGaussians for this layer.
            for p in &cpu_packed {
                let g = p.unpack(&raw.header);
                let alpha = 1.0 / (1.0 + (-g.opacity.clamp(-80.0, 80.0)).exp());
                expected_render.push(RenderGaussian {
                    pos_alpha: [g.pos[0], g.pos[1], g.pos[2], alpha],
                    scale_logit_op: [
                        g.scale[0].exp(),
                        g.scale[1].exp(),
                        g.scale[2].exp(),
                        g.opacity,
                    ],
                    rot_quat: g.rot,
                    sh_dc_pad: [g.sh_dc[0], g.sh_dc[1], g.sh_dc[2], 0.0],
                });
            }

            // Verify accumulated render_buffer contents + live GPU depth sort at EVERY layer!
            let gpu_accum = reconstructor
                .readback_render_buffer(&device, &queue, dst_offset)
                .unwrap();
            assert_eq!(gpu_accum.len(), expected_render.len());
            for (i, (g, e)) in gpu_accum.iter().zip(expected_render.iter()).enumerate() {
                for a in 0..3 {
                    assert!(
                        (g.pos_alpha[a] - e.pos_alpha[a]).abs() <= 1e-4,
                        "progressive splat {i} pos[{a}] mismatch"
                    );
                }
                assert!(
                    quaternion_dot_abs(g.rot_quat, e.rot_quat) >= 0.99999,
                    "progressive splat {i} rot mismatch"
                );
            }

            let gpu_sorted = sorter
                .sort_to_vec(
                    &device,
                    &queue,
                    reconstructor.render_buffer(),
                    dst_offset,
                    &cam,
                )
                .unwrap();
            let cpu_sorted = cpu_depth_sort(&gpu_accum, &cam);
            assert_eq!(
                gpu_sorted, cpu_sorted,
                "GPU depth sort mismatch after progressive layer (loaded={dst_offset})"
            );
        }
    }

    assert!(stream.is_complete());
    assert_eq!(dst_offset, prog_info.header.total_splat_count);

    // Regression test [P0]: calling `reserve_render_capacity` after unpacking must clear
    // stale `last_count`/`render_count` when buffers grow so `dequantize_on_gpu` and
    // `readback_render_buffer` reject reads against wiped replacement buffers cleanly.
    let small = generate_synthetic_canopy_asset(64, 17, false);
    let (small_wsa, _) = encode_atlas(&small, &AtlasOptions::no_pruning()).unwrap();
    let small_raw = decode_atlas_raw_planes(&small_wsa).unwrap();
    let mut fresh = AtlasReconstructor::new(&device);
    let _ = fresh
        .unpack_and_dequantize_raw(&device, &queue, &small_raw)
        .unwrap();
    assert_eq!(fresh.last_count(), 64);
    assert_eq!(fresh.render_count(), 64);

    fresh.reserve_render_capacity(&device, 2048).unwrap();
    assert_eq!(fresh.last_count(), 0);
    assert_eq!(fresh.render_count(), 0);
    assert!(fresh
        .dequantize_on_gpu(&device, &queue, &small_raw.header)
        .is_err());
    assert!(fresh.readback_render_buffer(&device, &queue, 1).is_err());

    // Also verify progressive append WITHOUT prior `reserve_render_capacity` preserves
    // Layer 0 records intact when Layer 1 forces GPU `render_buf` growth mid-stream.
    let mut unreserved = AtlasReconstructor::with_capacity(&device, 256);
    let mut stream2 = ProgressiveStreamDecoder::new();
    stream2.push_bytes(&wsap).unwrap();
    let mut off2 = 0u32;
    while let Some((_, layer_bytes)) = stream2.take_next_layer_bytes() {
        let raw = decode_atlas_raw_planes_ruzstd(&layer_bytes).unwrap();
        let _ = unreserved
            .unpack_and_dequantize_layer_into(&device, &queue, &raw, off2)
            .unwrap();
        off2 += raw.header.splat_count;
    }
    let grown_accum = unreserved
        .readback_render_buffer(&device, &queue, off2)
        .unwrap();
    assert_eq!(grown_accum.len(), expected_render.len());
    for (i, (g, e)) in grown_accum.iter().zip(expected_render.iter()).enumerate() {
        for a in 0..3 {
            assert!(
                (g.pos_alpha[a] - e.pos_alpha[a]).abs() <= 1e-4,
                "mid-stream grown progressive splat {i} pos[{a}] mismatch"
            );
        }
    }
}
