use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, OnceLock};

use sub_windsplat_core::{
    accelerate_with, encode_with, track_with, tree_with, ComputeFrame, ComputeInput, ComputePatch,
    ComputeSite, Decoder, Drawing, Options, Point, RuzstdDecoder, Timing, TrackOptions,
    TreeOptions, ZstdCodec,
};
use sub_windsplat_wgpu::{ComputeFrameRef, WgpuError, WgpuReconstructor, WgpuRingReconstructor};

struct HeadlessContext {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

static HEADLESS_CTX: OnceLock<Option<HeadlessContext>> = OnceLock::new();
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn request_device_from(
    adapter: &wgpu::Adapter,
    label: &str,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some(label),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()
}

fn init_headless_context() -> Option<&'static HeadlessContext> {
    HEADLESS_CTX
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
                "Using headless wgpu adapter: {} ({:?}, {:?})",
                info.name, info.device_type, info.backend
            );
            let (device, queue) = request_device_from(&adapter, "subwsp-headless-test")?;
            Some(HeadlessContext {
                _instance: instance,
                adapter,
                device,
                queue,
            })
        })
        .as_ref()
}

fn acquire_headless_adapter() -> Option<(MutexGuard<'static, ()>, &'static wgpu::Adapter)> {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = init_headless_context()?;
    Some((guard, &ctx.adapter))
}

fn acquire_headless_device() -> Option<(MutexGuard<'static, ()>, wgpu::Device, wgpu::Queue)> {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = init_headless_context()?;
    Some((guard, ctx.device.clone(), ctx.queue.clone()))
}

fn make_registered_frame(w: u32, h: u32, shift_x: i32, shift_y: i32, seed: u32) -> Vec<u8> {
    let mut records = Vec::new();
    // Keep colors/shapes mostly coherent across frames in a GOP (varying gently with `seed`)
    // while shifting spatially by `(shift_x, shift_y)` so WSP6 emits true motion-compensated
    // delta frames with `reference != 0` slope resets and `link != 0` ink links!
    for y in (4..h.saturating_sub(4)).step_by(2) {
        for x in (4..w.saturating_sub(4)).step_by(2) {
            let gx = (x as i32 + shift_x).clamp(0, w as i32 - 1) as u32;
            let gy = (y as i32 + shift_y).clamp(0, h as i32 - 1) as u32;
            let z = (58_000u32.saturating_sub(y * 300 + x * 9 + seed * 3)) as u16;
            records.push(Point {
                x: (gx * 16 + 8) as u16,
                y: (gy * 16 + 8) as u16,
                z,
                dx: 128u8.wrapping_add(((x * 3) % 19) as u8).wrapping_sub(9),
                dy: 128u8.wrapping_add(((y * 5) % 17) as u8).wrapping_sub(8),
                major: 16,
                minor: 10,
                angle: ((x * 7 + y * 11) & 0xff) as u8,
                thickness: 6,
                r: ((x * 5 + 31) & 0xff) as u8,
                g: ((y * 7 + 19) & 0xff) as u8,
                b: (((x ^ y) * 9 + 11) & 0xff) as u8,
                a: 255,
            });
            // Add ink splat (major == 12) on every 3rd cell to exercise base->ink link resets!
            if (x + y) % 6 == 0 {
                records.push(Point {
                    x: (gx * 16 + 8) as u16,
                    y: (gy * 16 + 8) as u16,
                    z: z.saturating_sub(2),
                    dx: 128u8.wrapping_add((x % 9) as u8).wrapping_sub(4),
                    dy: 128u8.wrapping_add((y % 9) as u8).wrapping_sub(4),
                    major: 12,
                    minor: 6,
                    angle: 0,
                    thickness: 4,
                    r: ((x * 13 + 7) & 0xff) as u8,
                    g: ((y * 15 + 5) & 0xff) as u8,
                    b: ((x + y + 3) & 0xff) as u8,
                    a: 220,
                });
            }
        }
    }

    // Sort descending by z (single depth group) and inject deterministic tie-break swaps
    // so WSP6 emits real ComputePatch entries.
    records.sort_by_key(|a| std::cmp::Reverse(a.z));
    if records.len() > 12 {
        records[5].z = records[4].z;
        records.swap(4, 5);
        records[9].z = records[8].z;
        records.swap(8, 9);
    }

    let mut raw = vec![0u8; records.len() * 16];
    for (i, p) in records.iter().enumerate() {
        p.write_le_bytes((&mut raw[i * 16..i * 16 + 16]).try_into().unwrap());
    }
    raw
}

fn build_wsp6(frames: &[Drawing], width: u32, height: u32) -> Vec<u8> {
    let opts = Options {
        stride: 16,
        width,
        height,
        group: 4,
        level: 3,
        motion: true,
        lattice: true,
        ..Options::default()
    };
    let mut z = ZstdCodec::new().unwrap();
    let mut wsp3 = Vec::new();
    encode_with(
        &mut wsp3,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    let mut wsp4 = Vec::new();
    track_with(
        &mut wsp4,
        wsp3.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TrackOptions {
            level: 3,
            tight: false,
            cuts: Vec::new(),
        },
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    let mut wsp5 = Vec::new();
    tree_with(
        &mut wsp5,
        wsp4.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TreeOptions {
            level: 3,
            tight: false,
        },
    )
    .unwrap();
    let mut wsp6 = Vec::new();
    accelerate_with(
        &mut wsp6,
        wsp5.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TreeOptions {
            level: 3,
            tight: false,
        },
    )
    .unwrap();
    wsp6
}

#[test]
fn gpu_wsp6_bit_exact_parity_against_cpu_decoder() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU parity test.");
        return;
    };

    // 5 frames (key + 3 deltas + next key) with >1000 splats/frame (multi-workgroup scan & sort).
    let frames: Vec<Drawing> = (0..5u32)
        .map(|i| Drawing {
            timing: Timing {
                frame: i * 2,
                hold: 2,
                lens: [24.0, 0.0, 0.0, 1.0],
            },
            records: make_registered_frame(128, 128, (i % 3) as i32, (i % 2) as i32, i),
            cut: false,
        })
        .collect();
    let wsp6 = build_wsp6(&frames, 128, 128);

    let mut cpu_dec = Decoder::from_slice_ruzstd(&wsp6).unwrap();
    let mut gpu = WgpuReconstructor::new(&device);

    for device_depth in [false, true] {
        let mut ci = ComputeInput::new(wsp6.as_slice(), RuzstdDecoder::new()).unwrap();
        let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
        let mut anchor_sites = vec![ComputeSite::default(); max_count];
        let mut working_sites = vec![ComputeSite::default(); max_count];
        let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

        let mut saw_delta = false;
        let mut saw_patches = false;
        let mut saw_ink = false;
        let mut saw_reference = false;
        let mut saw_link = false;

        for i in 0..frames.len() {
            let is_key = ci.index()[i].key as usize == i;
            let cf = if is_key {
                ci.prepare(i, &mut anchor_sites, None, &mut edits, device_depth, || {})
                    .unwrap()
            } else {
                saw_delta = true;
                ci.prepare(
                    i,
                    &mut working_sites,
                    Some(&anchor_sites),
                    &mut edits,
                    device_depth,
                    || {},
                )
                .unwrap()
            };
            saw_patches |= cf.patches > 0;
            saw_ink |= cf.split < cf.count;

            let sites_slice = if is_key {
                &anchor_sites[..cf.count as usize]
            } else {
                &working_sites[..cf.count as usize]
            };
            saw_reference |= sites_slice.iter().any(|s| s.reference != 0);
            saw_link |= sites_slice.iter().any(|s| (s.link & 0x00ff_ffff) != 0);
            let gpu_bytes = gpu
                .reconstruct_to_vec(
                    &device,
                    &queue,
                    &ComputeFrameRef {
                        sites: sites_slice,
                        patches: &edits[..cf.patches as usize],
                        frame: cf,
                        device_depth,
                    },
                )
                .unwrap();
            let cpu_bytes = cpu_dec.decode(i).unwrap();
            assert_eq!(
                gpu_bytes, cpu_bytes,
                "GPU vs CPU byte mismatch on frame {i} (device_depth={device_depth}, count={}, split={}, patches={})",
                cf.count, cf.split, cf.patches
            );
        }

        assert!(saw_delta, "expected at least one delta frame");
        assert!(
            saw_patches,
            "expected at least one frame with tie-break patches"
        );
        assert!(saw_ink, "expected base + ink split");
        assert!(
            saw_reference,
            "expected temporal reference != 0 slope resets"
        );
        assert!(saw_link, "expected base->ink link != 0 resets");
    }
}

#[test]
fn gpu_handles_empty_single_duplicate_patches_and_multilevel_scan() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU edge-case test.");
        return;
    };
    let mut gpu = WgpuReconstructor::new(&device);

    // 1. Empty frame (count == 0).
    let empty = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &[],
                patches: &[],
                frame: ComputeFrame {
                    count: 0,
                    split: 0,
                    patches: 0,
                    key: true,
                },
                device_depth: true,
            },
        )
        .unwrap();
    assert!(empty.is_empty());

    // 2. Duplicate patches targeting the same `to` index -> last patch MUST win!
    let sites = vec![
        ComputeSite {
            xy: (16u32) | (32u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 10 | (20 << 8) | (30 << 16) | (40 << 24),
            surface: 1000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
        ComputeSite {
            xy: (48u32) | (64u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 50 | (60 << 8) | (70 << 16) | (80 << 24),
            surface: 2000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
        ComputeSite {
            xy: (80u32) | (96u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 90 | (100 << 8) | (110 << 16) | (120 << 24),
            surface: 3000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
    ];
    let patches = vec![
        ComputePatch { to: 0, from: 0 },
        ComputePatch { to: 0, from: 1 },
        ComputePatch { to: 0, from: 2 }, // LAST patch must win at slot 0!
    ];
    let out = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &sites,
                patches: &patches,
                frame: ComputeFrame {
                    count: 3,
                    split: 3,
                    patches: 3,
                    key: true,
                },
                device_depth: false,
            },
        )
        .unwrap();
    let p0 = Point::from_le_bytes(out[0..16].try_into().unwrap());
    assert_eq!(p0.x, 80);
    assert_eq!(p0.y, 96);
    assert_eq!(p0.z, 3000);

    // 3. Full 3-level hierarchical scan (> 65,536 tile_hists elements -> 135,000 sites!)
    // Stage 1: 528 blocks (> 256) exercises 2-level site scan.
    // Stage 2: 128 * 528 = 67,584 tile_hists (> 65,536 -> b1 = 264 > 256, b2 = 2)
    // exercises all 3 levels (lvl0 -> lvl1 -> lvl2 -> lvl3) of `encode_array_scan`.
    let n = 135_000usize;
    let mut big_sites = Vec::with_capacity(n);
    let mut expected_surfaces = Vec::with_capacity(n);
    let mut prev_surf = 0u32;
    let mut prev_xy = 0u32;
    for i in 0..n {
        let xy =
            (((i as u32 % 512) * 16 + 8) & 0xffff) | ((((i as u32 / 512) * 16 + 8) & 0xffff) << 16);
        let dz = ((i * 13) & 0x3f) as u16;
        let dx_raw = ((i % 5) as u8).wrapping_sub(2);
        let dy_raw = ((i % 3) as u8).wrapping_sub(1);
        let group = (i % 8) as u32;
        big_sites.push(ComputeSite {
            xy,
            shape: group | (16 << 8) | (10 << 16) | (4 << 24),
            pigment: ((i & 0xff) as u32) | (((i >> 3) & 0xff) as u32) << 8,
            surface: u32::from(dz) | (u32::from(dx_raw) << 16) | (u32::from(dy_raw) << 24),
            link: 255 << 24,
            reference: 0,
        });

        let dot = ((xy & 65535) as i32 - (prev_xy & 65535) as i32)
            * (((prev_surf >> 16) & 255) as i32 - 128)
            + ((xy >> 16) as i32 - (prev_xy >> 16) as i32) * ((prev_surf >> 24) as i32 - 128);
        let unzig = (dz >> 1) ^ 0u16.wrapping_sub(dz & 1);
        let z = (prev_surf as u16)
            .wrapping_add((dot * 3 / 50) as u16)
            .wrapping_add(unzig);
        let dx = dx_raw.wrapping_add((prev_surf >> 16) as u8);
        let dy = dy_raw.wrapping_add((prev_surf >> 24) as u8);
        prev_surf = u32::from(z) | (u32::from(dx) << 16) | (u32::from(dy) << 24);
        prev_xy = xy;
        expected_surfaces.push(prev_surf);
    }

    let gpu_big = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &big_sites,
                patches: &[],
                frame: ComputeFrame {
                    count: n as u32,
                    split: n as u32,
                    patches: 0,
                    key: true,
                },
                device_depth: true,
            },
        )
        .unwrap();

    // CPU reference sort + pack for the 70,000-site multi-level scan frame.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| {
        let group = big_sites[i].shape & 255;
        let z = expected_surfaces[i] & 0xffff;
        (group << 16) | (0xffff - z)
    });
    let mut cpu_big = vec![0u8; n * 16];
    for (out_pos, &i) in order.iter().enumerate() {
        let s = big_sites[i];
        let surf = expected_surfaces[i];
        let g = (s.pigment >> 8) as u8;
        let r = (s.pigment as u8).wrapping_add(g);
        let b = ((s.pigment >> 16) as u8).wrapping_add(g);
        Point {
            x: (s.xy & 65535) as u16,
            y: (s.xy >> 16) as u16,
            z: (surf & 65535) as u16,
            dx: (surf >> 16) as u8,
            dy: (surf >> 24) as u8,
            major: (s.shape >> 8) as u8,
            minor: (s.shape >> 16) as u8,
            angle: (s.pigment >> 24) as u8,
            thickness: (s.shape >> 24) as u8,
            r,
            g,
            b,
            a: (s.link >> 24) as u8,
        }
        .write_le_bytes(
            (&mut cpu_big[out_pos * 16..out_pos * 16 + 16])
                .try_into()
                .unwrap(),
        );
    }
    assert_eq!(
        gpu_big, cpu_big,
        "135k-site multi-level GPU scan/sort mismatch"
    );
}

#[test]
fn gpu_ring_overlapped_2_and_3_slots_with_keyframe_anchor_transitions() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU ring parity test.");
        return;
    };

    // 10 frames across 3 GOPs (group=4 -> keyframes at 0, 4, 8) with varying site counts
    // (growing across keyframes so anchor reallocation occurs while prior deltas are in flight!).
    let frames: Vec<Drawing> = (0..10u32)
        .map(|i| {
            let dim = if i < 4 {
                96
            } else if i < 8 {
                128
            } else {
                144
            };
            Drawing {
                timing: Timing {
                    frame: i * 2,
                    hold: 2,
                    lens: [24.0, 0.0, 0.0, 1.0],
                },
                records: make_registered_frame(dim, dim, (i % 3) as i32, (i % 2) as i32, i),
                cut: false,
            }
        })
        .collect();
    let wsp6 = build_wsp6(&frames, 144, 144);

    let mut cpu_dec = Decoder::from_slice_ruzstd(&wsp6).unwrap();
    let cpu_expected: Vec<Vec<u8>> = (0..frames.len())
        .map(|i| cpu_dec.decode(i).unwrap().to_vec())
        .collect();

    for slot_count in [2usize, 3usize] {
        for device_depth in [false, true] {
            for trusted in [false, true] {
                let mut ring = WgpuRingReconstructor::with_slots(&device, slot_count);
                assert_eq!(ring.slots(), slot_count);

                let mut ci = ComputeInput::new(wsp6.as_slice(), RuzstdDecoder::new()).unwrap();
                let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
                let mut anchor_sites = vec![ComputeSite::default(); max_count];
                let mut working_sites = vec![ComputeSite::default(); max_count];
                let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

                // Keep up to `slot_count` frames simultaneously in flight on the GPU,
                // draining the oldest slot only right before that slot would be reused.
                let mut in_flight = VecDeque::with_capacity(slot_count);
                let mut key_count = 0usize;
                let mut delta_count = 0usize;

                for (i, expected_bytes) in cpu_expected.iter().enumerate() {
                    if in_flight.len() == slot_count {
                        let (prev_idx, prev_out) = in_flight.pop_front().unwrap();
                        let gpu_bytes = ring.readback_slot(&device, &prev_out).unwrap();
                        assert_eq!(
                            gpu_bytes, cpu_expected[prev_idx],
                            "ring parity mismatch frame {prev_idx} (slots={slot_count}, device_depth={device_depth}, trusted={trusted})"
                        );
                    }

                    let is_key = ci.index()[i].key as usize == i;
                    let cf = if is_key {
                        key_count += 1;
                        ci.prepare(i, &mut anchor_sites, None, &mut edits, device_depth, || {})
                            .unwrap()
                    } else {
                        delta_count += 1;
                        ci.prepare(
                            i,
                            &mut working_sites,
                            Some(&anchor_sites),
                            &mut edits,
                            device_depth,
                            || {},
                        )
                        .unwrap()
                    };
                    let sites_slice = if is_key {
                        &anchor_sites[..cf.count as usize]
                    } else {
                        &working_sites[..cf.count as usize]
                    };
                    let frame_ref = ComputeFrameRef {
                        sites: sites_slice,
                        patches: &edits[..cf.patches as usize],
                        frame: cf,
                        device_depth,
                    };
                    let out = if trusted {
                        ring.submit_slot_for_readback_trusted(&device, &queue, &frame_ref)
                            .unwrap()
                    } else {
                        ring.submit_slot_for_readback(&device, &queue, &frame_ref)
                            .unwrap()
                    };
                    assert_eq!(out.slot(), i % slot_count);
                    assert_eq!(out.count(), cf.count);
                    assert_eq!(ring.slot_count(out.slot()), cf.count);
                    let _ = expected_bytes;
                    in_flight.push_back((i, out));
                }

                // Drain remaining in-flight slots.
                while let Some((idx, out)) = in_flight.pop_front() {
                    let gpu_bytes = ring.readback_slot(&device, &out).unwrap();
                    assert_eq!(
                        gpu_bytes, cpu_expected[idx],
                        "ring drain parity mismatch frame {idx} (slots={slot_count}, device_depth={device_depth}, trusted={trusted})"
                    );
                }

                assert!(
                    key_count >= 3,
                    "expected >= 3 keyframes to exercise anchor wrap"
                );
                assert!(delta_count >= 6, "expected >= 6 delta frames");
            }
        }
    }
}

#[test]
fn gpu_trusted_path_guards_malformed_shader_indices_safely() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU trusted-bounds test.");
        return;
    };
    let mut gpu = WgpuReconstructor::new(&device);

    // First submit a valid small keyframe so anchor_count == 2.
    let key_sites = vec![
        ComputeSite {
            xy: 16 | (16 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 1000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
        ComputeSite {
            xy: 32 | (32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 2000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
    ];
    let _ = gpu
        .reconstruct_to_vec_trusted(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &key_sites,
                patches: &[],
                frame: ComputeFrame {
                    count: 2,
                    split: 1,
                    patches: 0,
                    key: true,
                },
                device_depth: true,
            },
        )
        .unwrap();

    // Now submit a delta with intentionally out-of-range group, link, reference, and patch
    // via `reconstruct_to_vec_trusted`: shader guards must keep execution 100% memory-safe.
    let malformed_sites = vec![
        ComputeSite {
            xy: 16 | (16 << 16),
            shape: 255 | (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 1000 | (128 << 16) | (128 << 24),
            link: (255 << 24) | 99_999,
            reference: 99_999,
        },
        ComputeSite {
            xy: 32 | (32 << 16),
            shape: 19 | (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 2000 | (128 << 16) | (128 << 24),
            link: (255 << 24) | 50_000,
            reference: 50_000,
        },
    ];
    let malformed_patches = vec![ComputePatch {
        to: 99_999,
        from: 88_888,
    }];
    let out = gpu
        .reconstruct_to_vec_trusted(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &malformed_sites,
                patches: &malformed_patches,
                frame: ComputeFrame {
                    count: 2,
                    split: 1,
                    patches: 1,
                    key: false,
                },
                device_depth: true,
            },
        )
        .unwrap();
    assert_eq!(out.len(), 32);
}

#[test]
fn gpu_ring_rejects_stale_non_readback_foreign_handles_and_clamps_capacity() {
    let Some((_gpu_guard, device, queue)) = acquire_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU ring hardening test.");
        return;
    };

    // Build 2 GOPs (K0, D1, K2) with distinct depths so reading the wrong anchor is unmistakable.
    let key_a_sites = vec![ComputeSite {
        xy: 16 | (16 << 16),
        shape: (16 << 8) | (10 << 16) | (4 << 24),
        pigment: 10 | (20 << 8) | (30 << 16) | (40 << 24),
        surface: 1000 | (130 << 16) | (132 << 24),
        link: 255 << 24,
        reference: 0,
    }];
    let key_b_sites = vec![ComputeSite {
        xy: 16 | (16 << 16),
        shape: (16 << 8) | (10 << 16) | (4 << 24),
        pigment: 50 | (60 << 8) | (70 << 16) | (80 << 24),
        surface: 2000 | (145 << 16) | (150 << 24),
        link: 255 << 24,
        reference: 0,
    }];
    // Delta referencing anchor site 1 (`reference = 1`): slope resets to anchor's (dx, dy)!
    let delta_sites = vec![ComputeSite {
        xy: 16 | (16 << 16),
        shape: (16 << 8) | (10 << 16) | (4 << 24),
        pigment: 1 | (2 << 8) | (3 << 16) | (4 << 24),
        surface: 0,
        link: 255 << 24,
        reference: 1,
    }];

    let key_frame = ComputeFrame {
        count: 1,
        split: 1,
        patches: 0,
        key: true,
    };
    let delta_frame = ComputeFrame {
        count: 1,
        split: 1,
        patches: 0,
        key: false,
    };
    let key_a_ref = ComputeFrameRef {
        sites: &key_a_sites,
        patches: &[],
        frame: key_frame,
        device_depth: true,
    };
    let key_b_ref = ComputeFrameRef {
        sites: &key_b_sites,
        patches: &[],
        frame: key_frame,
        device_depth: true,
    };
    let delta_ref = ComputeFrameRef {
        sites: &delta_sites,
        patches: &[],
        frame: delta_frame,
        device_depth: true,
    };

    let mut ring2 = WgpuRingReconstructor::with_slots(&device, 2);
    let mut ring3 = WgpuRingReconstructor::with_slots(&device, 3);

    // 1. Stale/overwritten SlotOutput handle rejection:
    // Submit A (slot 0, readback) -> B (slot 1) -> C (slot 0, reuses slot 0!).
    let handle_a = ring2
        .submit_slot_for_readback(&device, &queue, &key_a_ref)
        .unwrap();
    let tok_a = handle_a
        .anchor_token()
        .expect("keyframe must yield anchor token");
    let handle_b = ring2
        .submit_slot_for_readback(&device, &queue, &key_b_ref)
        .unwrap();
    let _handle_c = ring2.submit_slot(&device, &queue, &key_a_ref).unwrap(); // reuses slot 0 WITHOUT readback AND overwrites anchor slot 0!

    // `handle_a` is now stale (slot 0 reused) -> readback, output_buffer_for, wait_slot all Err!
    assert!(ring2.readback_slot(&device, &handle_a).is_err());
    assert!(ring2.output_buffer_for(&handle_a).is_err());
    assert!(ring2.wait_slot(&device, &handle_a).is_err());

    // `handle_c` was submitted WITHOUT readback on slot 0 (which previously had a readback buffer):
    // must be rejected instead of returning stale staging bytes!
    assert!(ring2.readback_slot(&device, &_handle_c).is_err());

    // `handle_b` (slot 1) is still live -> first readback succeeds, second readback is rejected!
    assert!(ring2.output_buffer_for(&handle_b).is_ok());
    assert!(ring2.wait_slot(&device, &handle_b).is_ok());
    let b_bytes = ring2.readback_slot(&device, &handle_b).unwrap();
    assert_eq!(b_bytes.len(), 16);
    assert!(ring2.readback_slot(&device, &handle_b).is_err());

    // 2. Stale AnchorToken rejection:
    // On 2-slot `ring2`, `handle_c` was the 3rd keyframe, overwriting `tok_a`'s anchor slot 0!
    assert!(ring2
        .submit_delta_against(&device, &queue, tok_a, &delta_ref)
        .is_err());

    // 3. Out-of-order delta bound to live AnchorToken on 3-slot `ring3`:
    // Submit Key A (anchor 0), then Key B (anchor 1), then delta explicitly against Key A!
    let k_a3 = ring3.submit_slot(&device, &queue, &key_a_ref).unwrap();
    let tok_a3 = k_a3.anchor_token().unwrap();
    let k_b3 = ring3.submit_slot(&device, &queue, &key_b_ref).unwrap();
    let tok_b3 = k_b3.anchor_token().unwrap();

    // Passing `ring3`'s handle/token to `ring2` (foreign ring, including slot index 2 >= 2) must Err!
    let d_a3 = ring3
        .submit_delta_for_readback_against(&device, &queue, tok_a3, &delta_ref)
        .unwrap();
    assert_eq!(d_a3.slot(), 2);
    assert!(ring2.readback_slot(&device, &d_a3).is_err());
    assert!(ring2.output_buffer_for(&d_a3).is_err());
    assert!(ring2.wait_slot(&device, &d_a3).is_err());
    assert!(ring2
        .submit_delta_against(&device, &queue, tok_a3, &delta_ref)
        .is_err());

    // Verify `d_a3` reconstructed against Key A's slope (130, 132), NOT Key B's (145, 150)!
    let da_bytes = ring3.readback_slot(&device, &d_a3).unwrap();
    let p_a = Point::from_le_bytes(da_bytes[0..16].try_into().unwrap());
    assert_eq!((p_a.dx, p_a.dy), (130, 132));

    // And a delta explicitly bound to Key B reconstructs against Key B's slope (145, 150)!
    let d_b3 = ring3
        .submit_delta_for_readback_against(&device, &queue, tok_b3, &delta_ref)
        .unwrap();
    let db_bytes = ring3.readback_slot(&device, &d_b3).unwrap();
    let p_b = Point::from_le_bytes(db_bytes[0..16].try_into().unwrap());
    assert_eq!((p_b.dx, p_b.dy), (145, 150));

    // Passing a keyframe to `submit_delta_against` must be rejected.
    assert!(ring3
        .submit_delta_against(&device, &queue, tok_b3, &key_a_ref)
        .is_err());

    // 4. Oversized `with_capacity` clamps cleanly to MAX_RECORDS without overflow or panic.
    let clamped = WgpuRingReconstructor::with_capacity(
        &device,
        1,
        usize::MAX,
        (1usize << (usize::BITS - 3)) + 1,
    );
    assert_eq!(clamped.slots(), 1);
}

#[test]
fn gpu_ring_rejects_foreign_device_and_handles_map_async_failure_without_panic() {
    let Some((_gpu_guard, adapter)) = acquire_headless_adapter() else {
        eprintln!("No headless GPU adapter available; skipping foreign-device test.");
        return;
    };
    let Some((device_a, queue_a)) = request_device_from(adapter, "subwsp-device-a") else {
        eprintln!("Could not create primary wgpu::Device; skipping foreign-device test.");
        return;
    };
    let Some((device_b, queue_b)) = request_device_from(adapter, "subwsp-device-b") else {
        eprintln!("Adapter did not provide a second wgpu::Device; skipping foreign-device test.");
        return;
    };
    assert_ne!(device_a, device_b);

    let key_sites = vec![ComputeSite {
        xy: 16 | (32 << 16),
        shape: (16 << 8) | (10 << 16) | (4 << 24),
        pigment: 10 | (20 << 8) | (30 << 16) | (40 << 24),
        surface: 1234 | (130 << 16) | (132 << 24),
        link: 255 << 24,
        reference: 0,
    }];
    let key_ref = ComputeFrameRef {
        sites: &key_sites,
        patches: &[],
        frame: ComputeFrame {
            count: 1,
            split: 1,
            patches: 0,
            key: true,
        },
        device_depth: false,
    };

    let mut ring = WgpuRingReconstructor::with_slots(&device_a, 2);
    let mut single = WgpuReconstructor::new(&device_a);

    // Submit a live readback slot on owning `device_a`.
    let out_a = ring
        .submit_slot_for_readback(&device_a, &queue_a, &key_ref)
        .unwrap();

    // Passing foreign `device_b` must return `Err(WgpuError::InvalidInput(_))` everywhere
    // without hanging or clearing `readback_ready`.
    assert!(matches!(
        ring.submit_slot(&device_b, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ring.submit_slot_trusted(&device_b, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ring.submit_slot_for_readback(&device_b, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ring.wait_slot(&device_b, &out_a),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ring.readback_slot(&device_b, &out_a),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        single.reconstruct(&device_b, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        single.reconstruct_to_vec(&device_b, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));

    // Passing owning `device_a` with foreign `queue_b` must also return `Err(InvalidInput)`
    // without mutating ring state.
    assert!(matches!(
        ring.submit_slot(&device_a, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));
    assert!(matches!(
        ring.submit_slot_for_readback(&device_a, &queue_b, &key_ref),
        Err(WgpuError::InvalidInput(_))
    ));

    // Original slot handle on `device_a` must still be intact and readable!
    ring.wait_slot(&device_a, &out_a).unwrap();
    let bytes = ring.readback_slot(&device_a, &out_a).unwrap();
    assert_eq!(bytes.len(), 16);
    let p = Point::from_le_bytes(bytes[0..16].try_into().unwrap());
    assert_eq!((p.x, p.y, p.z, p.dx, p.dy), (16, 32, 1234, 130, 132));

    // Exercise `map_async` failure on a destroyed device: must return `Err(ReadbackFailed(_))`
    // cleanly WITHOUT calling `unmap()` on an Idle buffer (`BufferAccessError::NotMapped`).
    if let Some((device_c, queue_c)) = request_device_from(adapter, "subwsp-device-c") {
        let errors = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let errors_cb = std::sync::Arc::clone(&errors);
        device_c.on_uncaptured_error(Box::new(move |err| {
            errors_cb.lock().unwrap().push(err.to_string());
        }));
        let mut ring_c = WgpuRingReconstructor::with_slots(&device_c, 1);
        let out_c = ring_c
            .submit_slot_for_readback(&device_c, &queue_c, &key_ref)
            .unwrap();
        device_c.destroy();
        let res = ring_c.readback_slot(&device_c, &out_c);
        assert!(
            matches!(res, Err(WgpuError::ReadbackFailed(_))),
            "expected Err(ReadbackFailed) after device.destroy(), got {res:?}"
        );
        let recorded = errors.lock().unwrap();
        assert!(
            !recorded
                .iter()
                .any(|msg| msg.contains("unmap") || msg.contains("NotMapped")),
            "readback_slot must NOT call unmap() on failed map_async; errors: {recorded:?}"
        );
    }
}
