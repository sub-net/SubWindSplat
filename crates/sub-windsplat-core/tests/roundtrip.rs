#![cfg(feature = "zstd")]

#[cfg(feature = "rayon")]
use sub_windsplat_core::parallel;
#[cfg(feature = "ruzstd")]
use sub_windsplat_core::RuzstdDecoder;
use sub_windsplat_core::{
    accelerate_with, checksum, encode_with, forest,
    grid::{self, Pose},
    lattice, ordered, rans, spatial, track_with, tree_with, ComputeInput, ComputePatch,
    ComputeSite, Decoder, Drawing, FrameDecoder, FrameEncoder, Grid, Options, Point, Timing,
    TrackOptions, TreeOptions, WriteSeekSink, ZstdCodec,
};

/// Generate a valid 16-byte registered drawing with multi-scale quadtree leaves (scales 0..3),
/// contour ink samples (major=12), smooth motion offset `(dx_px, dy_px)`, multiple depth groups,
/// and deterministic colors/normals.
fn make_registered_frame(
    width: u32,
    height: u32,
    dx_px: i32,
    dy_px: i32,
    frame_idx: u32,
    include_large_cloud: bool,
) -> Vec<u8> {
    let opts = Options {
        stride: 16,
        width,
        height,
        ..Options::default()
    };
    let grid = Grid::new(&opts);
    let mut records: Vec<Point> = Vec::new();

    let mut z_val = 60000u16;
    let tile_cols = grid.width / 8;
    let tile_rows = grid.height / 8;

    for ty in 1..tile_rows.saturating_sub(1) {
        for tx in 1..tile_cols.saturating_sub(1) {
            let bx = (tx * 8) as i32 + dx_px;
            let by = (ty * 8) as i32 + dy_px;
            if bx < 0 || by < 0 || (bx + 8) as u32 > grid.width || (by + 8) as u32 > grid.height {
                continue;
            }
            let bx = bx as u32;
            let by = by as u32;
            let kind_pick = (tx + ty + frame_idx) % 4;

            let emit_leaf =
                |records: &mut Vec<Point>, x: u32, y: u32, k: u32, z: &mut u16, seed: u32| {
                    let half = 1u32 << k;
                    let cx = (x * 16 + half * 8) as u16;
                    let cy = (y * 16 + half * 8) as u16;
                    let mut h = (x.wrapping_sub(dx_px as u32)).wrapping_mul(2654435761)
                        ^ (y.wrapping_sub(dy_px as u32)).wrapping_mul(2246822519)
                        ^ seed.wrapping_mul(3266489917);
                    h ^= h >> 16;
                    let g = (64 + ((h ^ (frame_idx * 3)) & 127)) as u8;
                    let dr = (((h >> 8) & 15) as i32 - 8) as u8;
                    let db = (((h >> 12) & 15) as i32 - 8) as u8;
                    let r = g.wrapping_add(dr);
                    let b = g.wrapping_add(db);
                    let major = match k {
                        0 => 18,
                        1 => 34,
                        2 => 66,
                        _ => 130,
                    };
                    records.push(Point {
                        x: cx,
                        y: cy,
                        z: *z,
                        dx: 128u8.wrapping_add((((h >> 16) & 7) as i32 - 4) as u8),
                        dy: 128u8.wrapping_add((((h >> 20) & 7) as i32 - 4) as u8),
                        major,
                        minor: major - 4,
                        angle: ((h >> 24) & 255) as u8,
                        thickness: 40,
                        r,
                        g,
                        b,
                        a: 254,
                    });
                    *z = z.saturating_sub(1);
                };

            match kind_pick {
                0 => {
                    if bx.is_multiple_of(8) && by.is_multiple_of(8) {
                        emit_leaf(&mut records, bx, by, 3, &mut z_val, tx * 17 + ty);
                    } else {
                        for sy in 0..8 {
                            for sx in 0..8 {
                                emit_leaf(
                                    &mut records,
                                    bx + sx,
                                    by + sy,
                                    0,
                                    &mut z_val,
                                    (bx + sx) + (by + sy),
                                );
                            }
                        }
                    }
                }
                1 => {
                    if bx.is_multiple_of(4) && by.is_multiple_of(4) {
                        for sy in (0..8).step_by(4) {
                            for sx in (0..8).step_by(4) {
                                emit_leaf(&mut records, bx + sx, by + sy, 2, &mut z_val, sx + sy);
                            }
                        }
                    } else {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx + sy);
                            }
                        }
                    }
                }
                2 => {
                    if bx.is_multiple_of(2) && by.is_multiple_of(2) {
                        for sy in (0..6).step_by(2) {
                            for sx in (0..6).step_by(2) {
                                emit_leaf(&mut records, bx + sx, by + sy, 1, &mut z_val, sx + sy);
                            }
                        }
                    } else {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx + sy);
                            }
                        }
                    }
                }
                _ => {
                    let limit = if include_large_cloud { 8 } else { 4 };
                    for sy in 0..limit {
                        for sx in 0..limit {
                            emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx * 3 + sy);
                            if (sx + sy) % 3 == 0 {
                                let x = bx + sx;
                                let y = by + sy;
                                records.push(Point {
                                    x: (x * 16 + 8) as u16,
                                    y: (y * 16 + 8) as u16,
                                    z: z_val,
                                    dx: 129,
                                    dy: 127,
                                    major: 12,
                                    minor: 10,
                                    angle: 0,
                                    thickness: 16,
                                    r: 40u8.wrapping_add(((x ^ y) & 31) as u8),
                                    g: 42u8.wrapping_add(((x + y) & 31) as u8),
                                    b: 44u8.wrapping_add(((x * 3 + y) & 31) as u8),
                                    a: 240,
                                });
                                z_val = z_val.saturating_sub(1);
                            }
                        }
                    }
                }
            }
        }
    }

    let len = records.len();
    if len > 20 {
        records[len - 5].z = records[len - 6].z.saturating_add(500);
        records.swap(2, 3);
    }

    let mut raw = vec![0u8; records.len() * 16];
    for (i, p) in records.iter().enumerate() {
        p.write_le_bytes((&mut raw[i * 16..i * 16 + 16]).try_into().unwrap());
    }
    raw
}

/// CPU reference implementation of the GPU reconstruction pass on `ComputeSite` + `ComputePatch`.
fn reconstruct_from_compute(
    sites: &[ComputeSite],
    anchor_surfaces: &[u32],
    patches: &[ComputePatch],
    device_depth: bool,
) -> (Vec<u8>, Vec<u32>) {
    let n = sites.len();
    let mut surfaces = vec![0u32; n];
    if device_depth {
        for i in 0..n {
            let s = sites[i];
            let link = s.link & 0x00ff_ffff;
            let j = if link != 0 { link as usize } else { i };
            let (from, at) = if j != 0 {
                (surfaces[j - 1], sites[j - 1].xy)
            } else {
                (0u32, 0u32)
            };
            let dot = ((s.xy & 65535) as i32 - (at & 65535) as i32)
                * (((from >> 16) & 255) as i32 - 128)
                + ((s.xy >> 16) as i32 - (at >> 16) as i32) * ((from >> 24) as i32 - 128);
            let dz = (s.surface & 65535) as u16;
            let unzig = (dz >> 1) ^ 0u16.wrapping_sub(dz & 1);
            let z = (from as u16)
                .wrapping_add((dot * 3 / 50) as u16)
                .wrapping_add(unzig);
            let slope = if s.reference != 0 {
                anchor_surfaces[(s.reference - 1) as usize]
            } else {
                from
            };
            let dx = ((s.surface >> 16) as u8).wrapping_add((slope >> 16) as u8);
            let dy = ((s.surface >> 24) as u8).wrapping_add((slope >> 24) as u8);
            surfaces[i] = u32::from(z) | (u32::from(dx) << 16) | (u32::from(dy) << 24);
        }
    } else {
        for i in 0..n {
            surfaces[i] = sites[i].surface;
        }
    }

    let bucket = |i: usize| -> usize {
        let group = (sites[i].shape & 255) as usize;
        let z = (surfaces[i] & 65535) as usize;
        (group << 16) + (65535 - z)
    };
    let max_b = (0..n).map(bucket).max().unwrap_or(0);
    let mut start = vec![0usize; max_b + 1];
    for i in 0..n {
        start[bucket(i)] += 1;
    }
    let mut base = 0usize;
    for slot in &mut start {
        let c = *slot;
        *slot = base;
        base += c;
    }

    let pack_point = |i: usize| -> Point {
        let s = sites[i];
        let surf = surfaces[i];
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
    };

    let mut out = vec![0u8; n * 16];
    for i in 0..n {
        let b = bucket(i);
        let at = start[b];
        start[b] += 1;
        pack_point(i).write_le_bytes((&mut out[at * 16..at * 16 + 16]).try_into().unwrap());
    }
    for patch in patches {
        let to = patch.to as usize;
        let from = patch.from as usize;
        pack_point(from).write_le_bytes((&mut out[to * 16..to * 16 + 16]).try_into().unwrap());
    }
    (out, surfaces)
}

#[test]
fn wsp2_ordered_32b_word_trial_and_random_seek() {
    let n_records = 128usize;
    let mut frames = Vec::new();
    for f in 0..6u32 {
        let mut buf = Vec::with_capacity(n_records * 32);
        for i in 0..n_records {
            let x = (i as f32) * 0.25 + (f as f32) * 0.1;
            let y = ((i % 16) as f32) * 0.5 - (f as f32) * 0.05;
            let z = 10.0f32 + (i as f32) * 0.01;
            let sx = 0.02f32;
            let sy = 0.03f32;
            let sz = 0.04f32;
            for val in [x, y, z, sx, sy, sz] {
                buf.extend_from_slice(&val.to_bits().to_le_bytes());
            }
            buf.extend_from_slice(&[(i & 255) as u8, (f * 13) as u8, 128, 255, 10, 20, 30, 40]);
        }
        frames.push(Drawing {
            timing: Timing {
                frame: f * 2,
                hold: 2,
                lens: [1.0, 0.5, 0.25, 0.0],
            },
            records: buf,
            cut: f == 3,
        });
    }

    let opts = Options {
        stride: 32,
        group: 4,
        level: 6,
        ..Options::default()
    };
    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    let stats = encode_with(
        &mut stream,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    assert_eq!(stats.records, (n_records * frames.len()) as u64);

    let mut dec_zstd = Decoder::from_slice_zstd(&stream).unwrap();
    assert_eq!(dec_zstd.version(), 2);
    assert_eq!(dec_zstd.find(5).unwrap(), 2);

    #[cfg(feature = "ruzstd")]
    let mut dec_ru = Decoder::from_slice_ruzstd(&stream).unwrap();
    #[cfg(feature = "ruzstd")]
    {
        assert_eq!(dec_ru.version(), 2);
        assert_eq!(dec_ru.find(7).unwrap(), 3);
    }

    for idx in [5, 0, 3, 2, 4, 1] {
        assert_eq!(
            dec_zstd.decode(idx).unwrap(),
            frames[idx].records.as_slice()
        );
        #[cfg(feature = "ruzstd")]
        assert_eq!(dec_ru.decode(idx).unwrap(), frames[idx].records.as_slice());
    }
}

#[test]
fn wsp2_spatial_and_motion_roundtrip() {
    let opts = Options {
        stride: 16,
        width: 128,
        height: 128,
        group: 4,
        level: 6,
        motion: true,
        lattice: false,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..5u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f,
                hold: 1,
                lens: [0.0; 4],
            },
            records: make_registered_frame(128, 128, (f as i32) * 2, f as i32, f, false),
            cut: false,
        })
        .collect();

    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    let stats = encode_with(
        &mut stream,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    assert_eq!(stats.spatial, frames.len() as u32);

    let mut dec_z = Decoder::from_slice_zstd(&stream).unwrap();
    assert_eq!(dec_z.version(), 2);
    #[cfg(feature = "ruzstd")]
    let mut dec_r = Decoder::from_slice_ruzstd(&stream).unwrap();

    for (i, fr) in frames.iter().enumerate() {
        assert_eq!(dec_z.decode(i).unwrap(), fr.records.as_slice());
        #[cfg(feature = "ruzstd")]
        assert_eq!(dec_r.decode(i).unwrap(), fr.records.as_slice());
    }
}

#[test]
fn full_wsp3_to_wsp6_pipeline_and_compute_parity() {
    let opts = Options {
        stride: 16,
        width: 256,
        height: 256,
        group: 4,
        level: 6,
        motion: true,
        lattice: true,
        plan: true,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..6u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f * 3,
                hold: 3,
                lens: [35.0, 0.0, 0.0, 1.0],
            },
            records: make_registered_frame(256, 256, (f as i32) * 2, (f as i32) - 1, f, true),
            cut: false,
        })
        .collect();
    assert!(frames[0].records.len() / 16 >= 1000);

    // Stage 1: WSP3
    let mut wsp3_1t = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    encode_with(
        &mut wsp3_1t,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();

    #[cfg(feature = "rayon")]
    {
        let mut wsp3_par = Vec::new();
        parallel::encode_parallel(&mut wsp3_par, &opts, frames.len() as u32, |i| {
            Ok(frames[i as usize].clone())
        })
        .unwrap();
        assert_eq!(wsp3_1t, wsp3_par, "WSP3 1T vs parallel mismatch");
    }

    // Stage 2: WSP4
    let track_opt = TrackOptions {
        level: 6,
        tight: false,
        cuts: Vec::new(),
    };
    let mut observed_frames = 0usize;
    let mut wsp4_1t = Vec::new();
    let t_stats = track_with(
        &mut wsp4_1t,
        wsp3_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &track_opt,
        Some(|_tick: u32, pts: &[sub_windsplat_core::TrackPoint]| {
            assert!(!pts.is_empty());
            observed_frames += 1;
        }),
    )
    .unwrap();
    assert_eq!(observed_frames, frames.len());
    assert!(t_stats.links > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp4_par = Vec::new();
        parallel::track_parallel(
            &mut wsp4_par,
            wsp3_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &track_opt,
            None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
        )
        .unwrap();
        assert_eq!(wsp4_1t, wsp4_par, "WSP4 1T vs parallel mismatch");
    }

    // Stage 3: WSP5
    let tree_opt = TreeOptions {
        level: 6,
        tight: false,
    };
    let mut wsp5_1t = Vec::new();
    let tr_stats = tree_with(
        &mut wsp5_1t,
        wsp4_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    assert!(tr_stats.trees > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp5_par = Vec::new();
        parallel::tree_parallel(
            &mut wsp5_par,
            wsp4_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &tree_opt,
        )
        .unwrap();
        assert_eq!(wsp5_1t, wsp5_par, "WSP5 1T vs parallel mismatch");
    }

    // Stage 4: WSP6
    let mut wsp6_1t = Vec::new();
    let f_stats = accelerate_with(
        &mut wsp6_1t,
        wsp5_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    assert!(f_stats.accelerated > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp6_par = Vec::new();
        parallel::accelerate_parallel(
            &mut wsp6_par,
            wsp5_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &tree_opt,
        )
        .unwrap();
        assert_eq!(wsp6_1t, wsp6_par, "WSP6 1T vs parallel mismatch");
    }

    // Verify WSP3..WSP6 decode identically across enabled backends
    for (ver, data) in [(3, &wsp3_1t), (4, &wsp4_1t), (5, &wsp5_1t), (6, &wsp6_1t)] {
        let mut dz = Decoder::from_slice_zstd(data).unwrap();
        assert_eq!(dz.version(), ver);
        #[cfg(feature = "ruzstd")]
        let mut dr = Decoder::from_slice_ruzstd(data).unwrap();
        #[cfg(feature = "ruzstd")]
        assert_eq!(dr.version(), ver);

        for (i, fr) in frames.iter().enumerate() {
            assert_eq!(dz.decode(i).unwrap(), fr.records.as_slice());
            #[cfg(feature = "ruzstd")]
            assert_eq!(dr.decode(i).unwrap(), fr.records.as_slice());
            let guide = dz.inspect(i).unwrap();
            assert_eq!(guide.len(), (fr.records.len() / 16) * 4);
        }
    }

    // Verify ComputeInput (WSP6 GPU feeder) in BOTH host-depth and device-depth modes + undersized anchor check
    for device_depth in [false, true] {
        #[cfg(feature = "ruzstd")]
        let mut ci = ComputeInput::new(wsp6_1t.as_slice(), RuzstdDecoder::new()).unwrap();
        #[cfg(not(feature = "ruzstd"))]
        let mut ci = ComputeInput::new(wsp6_1t.as_slice(), ZstdCodec::new().unwrap()).unwrap();

        let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
        let mut anchor_sites = vec![ComputeSite::default(); max_count];
        let mut anchor_surfaces = vec![0u32; max_count];
        let mut working_sites = vec![ComputeSite::default(); max_count];
        let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

        for (i, fr) in frames.iter().enumerate() {
            let is_key = ci.index()[i].key as usize == i;
            if !is_key {
                // Undersized anchor slice must return Err, never panic!
                let tiny_anchor = [ComputeSite::default(); 1];
                assert!(ci
                    .prepare(
                        i,
                        &mut working_sites,
                        Some(&tiny_anchor),
                        &mut edits,
                        device_depth,
                        || {}
                    )
                    .is_err());
            }
            let cf = if is_key {
                ci.prepare(i, &mut anchor_sites, None, &mut edits, device_depth, || {})
                    .unwrap()
            } else {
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
            let (rebuilt, surfaces) = reconstruct_from_compute(
                sites_slice,
                &anchor_surfaces,
                &edits[..cf.patches as usize],
                device_depth,
            );
            if is_key {
                anchor_surfaces[..surfaces.len()].copy_from_slice(&surfaces);
            }
            assert_eq!(
                rebuilt, fr.records,
                "ComputeInput mismatch at frame {i} (device_depth={device_depth})"
            );
        }
    }
}

#[test]
fn rejects_corrupt_streams_oob_key_overflow_and_sink_reuse() {
    let opts = Options {
        stride: 32,
        group: 4,
        level: 3,
        ..Options::default()
    };
    let d0 = Drawing {
        timing: Timing {
            frame: 0,
            hold: 1,
            lens: [0.0; 4],
        },
        records: vec![42u8; 32 * 40],
        cut: false,
    };
    let d1 = Drawing {
        timing: Timing {
            frame: 1,
            hold: 1,
            lens: [0.0; 4],
        },
        records: vec![43u8; 32 * 40],
        cut: false,
    };
    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    encode_with(
        &mut stream,
        &opts,
        2,
        |i| Ok(if i == 0 { d0.clone() } else { d1.clone() }),
        &mut z,
    )
    .unwrap();

    // 1. Reusing a non-empty Vec<u8> or non-empty WriteSeekSink must be rejected
    assert!(encode_with(&mut stream, &opts, 1, |_| Ok(d0.clone()), &mut z).is_err());
    let mut non_empty_cursor = WriteSeekSink(std::io::Cursor::new(vec![1u8, 2, 3]));
    assert!(encode_with(&mut non_empty_cursor, &opts, 1, |_| Ok(d0.clone()), &mut z).is_err());

    // 2. Crafted OOB e.key on entry 1 (with recomputed valid directory CRC) must return Err, not panic!
    for bad_key in [2u32, u32::MAX] {
        let mut crafted = stream.clone();
        // Entry 1 starts at 40 + 64 = 104; `key` is at +12 -> offset 116.
        crafted[116..120].copy_from_slice(&bad_key.to_le_bytes());
        // Recompute directory CRC over header + 2 entries (40 + 128 = 168 bytes) with bytes 36..40 zeroed.
        crafted[36..40].copy_from_slice(&0u32.to_le_bytes());
        let dir_crc = checksum(&crafted[..168]);
        crafted[36..40].copy_from_slice(&dir_crc.to_le_bytes());
        assert!(Decoder::from_slice_zstd(&crafted).is_err());
        #[cfg(feature = "ruzstd")]
        assert!(Decoder::from_slice_ruzstd(&crafted).is_err());
    }

    // 3. Crafted overflowing `color_bytes = u32::MAX` in packed lattice read_planes must return Err
    {
        let grid = Grid::new(&Options {
            stride: 16,
            width: 64,
            height: 64,
            lattice: true,
            ..Options::default()
        });
        let mut bad_raw = Vec::new();
        bad_raw.extend_from_slice(&1u32.to_le_bytes()); // split = 1
        bad_raw.extend_from_slice(&u32::MAX.to_le_bytes()); // color_bytes = u32::MAX
        for _ in 0..5 {
            bad_raw.extend_from_slice(&0u32.to_le_bytes()); // empty shape tables
        }
        let mut cached_tree = None;
        let mut work = lattice::Workspace::default();
        assert!(lattice::read_planes(
            &bad_raw,
            1,
            grid,
            None,
            true,
            1, // packed = true
            &mut cached_tree,
            &mut work,
            false,
            None,
        )
        .is_err());
    }

    // 4. Corrupt magic, directory CRC, packet CRC, out-of-bounds tick
    let mut bad_magic = stream.clone();
    bad_magic[3] = b'9';
    assert!(Decoder::from_slice_zstd(&bad_magic).is_err());

    let mut bad_dir_crc = stream.clone();
    bad_dir_crc[36] ^= 1;
    assert!(Decoder::from_slice_zstd(&bad_dir_crc).is_err());

    let mut bad_pkt = stream.clone();
    let last = bad_pkt.len() - 1;
    bad_pkt[last] ^= 0xff;
    let mut dec = Decoder::from_slice_zstd(&bad_pkt).unwrap();
    assert!(dec.decode(1).is_err());

    let dec_ok = Decoder::from_slice_zstd(&stream).unwrap();
    assert!(dec_ok.find(2).is_err());

    // 5. Trailing garbage and skippable Zstd frames rejected consistently across zstd & ruzstd
    let mut z_frame = z.compress(&[1u8, 2, 3, 4], 3).unwrap();
    z_frame.push(0x00);
    let mut out = [0u8; 4];
    assert!(z.decompress_exact(&z_frame, &mut out).is_err());
    #[cfg(feature = "ruzstd")]
    {
        let mut ru = RuzstdDecoder::new();
        assert!(ru.decompress_exact(&z_frame, &mut out).is_err());
    }
    let skippable = [0x50u8, 0x2A, 0x4D, 0x18, 0x00, 0x00, 0x00, 0x00];
    let mut empty_out = [];
    assert!(z.decompress_exact(&skippable, &mut empty_out).is_err());
    #[cfg(feature = "ruzstd")]
    {
        let mut ru = RuzstdDecoder::new();
        assert!(ru.decompress_exact(&skippable, &mut empty_out).is_err());
    }

    // 6. Direct low-level helper bounds & reuse guards
    let mut tmp_out = Vec::new();
    assert!(ordered::undo_ordered(&[0u8; 4], &[], &mut tmp_out, 32).is_err());
    let grid = Grid::new(&opts);
    let mut pose = Pose::default();
    assert!(spatial::undo_spatial(&[0u8; 2], 1, grid, &Vec::new(), &mut pose).is_err());
    let mut tiny_rgb = [0u8; 2];
    assert!(rans::paint::decode(&[0u8; 4], &mut tiny_rgb, 4).is_err());
    assert!(rans::context::decode::<false>(&[0u8; 4], &mut tiny_rgb, 4, 2, None).is_err());
    let mut book = lattice::ShapeBook::default();
    assert!(book.build(&[], grid));
    assert!(book.build(&[], grid));
}

#[test]
fn compute_input_rejects_mixed_device_depth_mode() {
    let opts = Options {
        stride: 16,
        width: 256,
        height: 256,
        group: 4,
        level: 3,
        motion: true,
        lattice: true,
        plan: true,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..3u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f,
                hold: 1,
                lens: [0.0; 4],
            },
            // Keep `frame_idx = 0` so quadtree tile structure matches across frames and motion
            // compensation produces genuine delta drawings referencing key 0.
            records: make_registered_frame(256, 256, (f as i32) * 2, f as i32, 0, true),
            cut: false,
        })
        .collect();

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

    let mut ci = ComputeInput::new(wsp6.as_slice(), ZstdCodec::new().unwrap()).unwrap();
    // Ensure we actually have at least one delta drawing referencing key 0.
    let delta_idx = ci
        .index()
        .iter()
        .enumerate()
        .find(|(i, e)| e.key as usize != *i)
        .map(|(i, _)| i)
        .expect("expected at least one delta drawing");
    let key_idx = ci.index()[delta_idx].key as usize;
    let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
    let mut anchor_sites = vec![ComputeSite::default(); max_count];
    let mut working_sites = vec![ComputeSite::default(); max_count];
    let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

    // Latch key with device_depth=true, then attempt delta with device_depth=false -> Err.
    ci.prepare(key_idx, &mut anchor_sites, None, &mut edits, true, || {})
        .unwrap();
    assert!(ci
        .prepare(
            delta_idx,
            &mut working_sites,
            Some(&anchor_sites),
            &mut edits,
            false,
            || {},
        )
        .is_err());
    // Matching device_depth=true must succeed.
    ci.prepare(
        delta_idx,
        &mut working_sites,
        Some(&anchor_sites),
        &mut edits,
        true,
        || {},
    )
    .unwrap();

    // Re-latch key with device_depth=false, then attempt delta with device_depth=true -> Err.
    ci.prepare(key_idx, &mut anchor_sites, None, &mut edits, false, || {})
        .unwrap();
    assert!(ci
        .prepare(
            delta_idx,
            &mut working_sites,
            Some(&anchor_sites),
            &mut edits,
            true,
            || {},
        )
        .is_err());
    // Matching device_depth=false must succeed.
    ci.prepare(
        delta_idx,
        &mut working_sites,
        Some(&anchor_sites),
        &mut edits,
        false,
        || {},
    )
    .unwrap();
}

#[test]
fn low_level_reuse_and_misaligned_base_guards() {
    // 1. ordered::undo_ordered with misaligned base (len % 4 != 0) under word_trial mode -> Err, no panic.
    let mut payload = Vec::new();
    payload.extend_from_slice(&4u32.to_le_bytes()); // count = 4 records
    payload.extend_from_slice(&13u32.to_le_bytes()); // mode = 1 | 4 (word_trial) | 8 (temporal)
    payload.extend_from_slice(&0u32.to_le_bytes()); // word_trial extra u32 header
    payload.resize(12 + 4 * 32, 0);
    let mut out = Vec::new();
    let misaligned_base = vec![0u8; 5];
    assert!(ordered::undo_ordered(&payload, &misaligned_base, &mut out, 32).is_err());

    // 2. grid::register_pose clears stale patches on reuse.
    let opts = Options {
        stride: 16,
        width: 128,
        height: 128,
        ..Options::default()
    };
    let grid = Grid::new(&opts);
    let raw0 = make_registered_frame(128, 128, 0, 0, 0, false);
    let raw1 = make_registered_frame(128, 128, 2, 1, 1, false);
    let mut sites_reused = Vec::new();
    let mut patches_reused = vec![0xAAu8; 24];
    assert!(grid::register_pose(
        &raw0,
        grid,
        &mut sites_reused,
        &mut patches_reused
    ));
    assert!(grid::register_pose(
        &raw1,
        grid,
        &mut sites_reused,
        &mut patches_reused
    ));
    let mut sites_fresh = Vec::new();
    let mut patches_fresh = Vec::new();
    assert!(grid::register_pose(
        &raw1,
        grid,
        &mut sites_fresh,
        &mut patches_fresh
    ));
    assert_eq!(sites_reused, sites_fresh);
    assert_eq!(patches_reused, patches_fresh);

    // 3. forest::Map::build clears stale occupancy tree on reuse.
    let mut sites0 = Vec::new();
    let mut p0 = Vec::new();
    assert!(grid::register_pose(&raw0, grid, &mut sites0, &mut p0));
    let split0 = sites0
        .iter()
        .position(|s| lattice::kind(s, grid) == 4)
        .unwrap_or(sites0.len());
    let split1 = sites_fresh
        .iter()
        .position(|s| lattice::kind(s, grid) == 4)
        .unwrap_or(sites_fresh.len());

    let mut map_reused = forest::Map::new(grid, Vec::new());
    assert!(map_reused.build(&sites0, split0));
    assert!(map_reused.build(&sites_fresh, split1));
    let mut map_fresh = forest::Map::new(grid, Vec::new());
    assert!(map_fresh.build(&sites_fresh, split1));
    assert_eq!(map_reused.tree, map_fresh.tree);

    // 4. ShapeMap default & missing-key lookup must return None cleanly (no panic or infinite loop).
    let empty_map = lattice::ShapeMap::default();
    assert_eq!(empty_map.rank_of(0), None);
    assert_eq!(empty_map.rank_of(0x1234_5678), None);
    let mut book = lattice::ShapeBook::default();
    assert!(book.build(&sites0, grid));
    let present_k = lattice::kind(&sites0[0], grid) as usize;
    let present_sh = lattice::shape(&sites0[0]);
    assert!(book.rank[present_k].rank_of(present_sh).is_some());
    assert_eq!(book.rank[present_k].rank_of(u32::MAX), None);

    // 5. read_planes invalidates stale cached_tree on new keyframe and bounds lanes/rgb views on shrink.
    let mut z = ZstdCodec::new().unwrap();
    let mut layout_big = lattice::Layout::new(grid, sites0.len());
    assert!(layout_big.prepare(&sites0));
    let small_sites = &sites0[..sites0.len().min(32)];
    let mut layout_small = lattice::Layout::new(grid, small_sites.len());
    assert!(layout_small.prepare(small_sites));
    let pkt_big = lattice::packet(&layout_big, &layout_big.raw, &[], &[], &mut z, 3).unwrap();
    let pkt_small = lattice::packet(&layout_small, &layout_small.raw, &[], &[], &mut z, 3).unwrap();
    let raw_big_len = z.frame_content_size(&pkt_big).unwrap() as usize;
    let raw_small_len = z.frame_content_size(&pkt_small).unwrap() as usize;
    let mut raw_big = vec![0u8; raw_big_len];
    let mut raw_small = vec![0u8; raw_small_len];
    z.decompress_exact(&pkt_big, &mut raw_big).unwrap();
    z.decompress_exact(&pkt_small, &mut raw_small).unwrap();

    let mut work = lattice::Workspace::default();
    let mut cached_tree = Some(Box::new(map_fresh));
    let res_big = lattice::read_planes(
        &raw_big,
        sites0.len(),
        grid,
        None,
        true,
        0,
        &mut cached_tree,
        &mut work,
        false,
        None,
    )
    .unwrap();
    // Keyframe decode with keep_tree=false must invalidate any prior cached_tree.
    assert!(cached_tree.is_none());
    assert_eq!(res_big.rgb(&raw_big, &work).len(), 3 * sites0.len());
    assert_eq!(res_big.lanes(&raw_big, &work).len(), 10 * sites0.len());

    // Shrinking into the same Workspace must still return exact bounded slice lengths.
    work.residual
        .resize(lattice::PLANES * sites0.len() + 512, 0xCC);
    let res_small = lattice::read_planes(
        &raw_small,
        small_sites.len(),
        grid,
        None,
        true,
        0,
        &mut cached_tree,
        &mut work,
        false,
        None,
    )
    .unwrap();
    assert_eq!(
        res_small.rgb(&raw_small, &work).len(),
        3 * small_sites.len()
    );
    assert_eq!(
        res_small.lanes(&raw_small, &work).len(),
        10 * small_sites.len()
    );
}

#[cfg(feature = "ruzstd")]
#[test]
fn ruzstd_and_zstd_parity_on_max_wsp2_size_frame() {
    // Max legal WSP2 ordered raw payload is 1,048,576 * 32 + 8 = 33,554,440 B (> 32 MiB).
    let raw_len = 33_554_440usize;
    let mut src = vec![0u8; raw_len];
    for (i, b) in src.iter_mut().step_by(4093).enumerate() {
        *b = (i as u8).wrapping_mul(37);
    }
    let mut z = ZstdCodec::new().unwrap();
    let compressed = z.compress(&src, 1).unwrap();

    let mut out_z = vec![0u8; raw_len];
    z.decompress_exact(&compressed, &mut out_z).unwrap();
    assert_eq!(checksum(&out_z), checksum(&src));

    let mut ru = RuzstdDecoder::new();
    let mut out_r = vec![0u8; raw_len];
    ru.decompress_exact(&compressed, &mut out_r).unwrap();
    assert_eq!(checksum(&out_r), checksum(&src));
}

#[cfg(feature = "rayon")]
#[test]
fn gop_windowed_parallel_bit_exact_parity_across_multiple_windows() {
    // 20 drawings with group=2 yields 10 GOPs (> MAX_WINDOW_GOPS=8), exercising multi-window
    // streaming, cross-window tracking continuity, cuts, and early keyframe fallback.
    let frames: Vec<Drawing> = (0..20u32)
        .map(|f| {
            let cut = f == 9;
            // Pairwise-matching `frame_idx = f / 2` produces real compensated deltas inside each
            // 2-frame GOP, while frame 5 jumps sharply + changes structure to trigger early keyframe switch.
            let (dx, dy, seed) = if f == 5 {
                (20, 20, 3)
            } else {
                ((f % 2) as i32 * 2, (f % 2) as i32, f / 2)
            };
            Drawing {
                timing: Timing {
                    frame: f * 2,
                    hold: 2,
                    lens: [24.0, 0.0, 0.0, 1.0],
                },
                records: make_registered_frame(128, 128, dx, dy, seed, false),
                cut,
            }
        })
        .collect();

    let mut z = ZstdCodec::new().unwrap();

    // Test both plan=false (speculative deltas + early keyframe switch) and plan=true (DP planner).
    for plan in [false, true] {
        let opts = Options {
            stride: 16,
            width: 128,
            height: 128,
            group: 2,
            level: 3,
            motion: true,
            lattice: true,
            plan,
            ..Options::default()
        };

        let mut wsp3_1t = Vec::new();
        encode_with(
            &mut wsp3_1t,
            &opts,
            frames.len() as u32,
            |i| Ok(frames[i as usize].clone()),
            &mut z,
        )
        .unwrap();

        let mut wsp3_par = Vec::new();
        parallel::encode_parallel(&mut wsp3_par, &opts, frames.len() as u32, |i| {
            Ok(frames[i as usize].clone())
        })
        .unwrap();
        assert_eq!(
            wsp3_1t, wsp3_par,
            "WSP3 1T vs parallel mismatch (plan={plan})"
        );

        if !plan {
            let track_opt = TrackOptions {
                level: 3,
                tight: false,
                cuts: vec![frames[9].timing.frame],
            };
            let mut obs_1t = Vec::new();
            let mut wsp4_1t = Vec::new();
            track_with(
                &mut wsp4_1t,
                wsp3_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &mut z,
                &track_opt,
                Some(|tick: u32, pts: &[sub_windsplat_core::TrackPoint]| {
                    obs_1t.push((tick, pts.len()));
                }),
            )
            .unwrap();

            let mut obs_par = Vec::new();
            let mut wsp4_par = Vec::new();
            parallel::track_parallel(
                &mut wsp4_par,
                wsp3_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &track_opt,
                Some(|tick: u32, pts: &[sub_windsplat_core::TrackPoint]| {
                    obs_par.push((tick, pts.len()));
                }),
            )
            .unwrap();
            assert_eq!(obs_1t, obs_par, "WSP4 observer mismatch");
            assert_eq!(wsp4_1t, wsp4_par, "WSP4 1T vs parallel mismatch");

            let tree_opt = TreeOptions {
                level: 3,
                tight: false,
            };
            let mut wsp5_1t = Vec::new();
            tree_with(
                &mut wsp5_1t,
                wsp4_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &mut z,
                &tree_opt,
            )
            .unwrap();
            let mut wsp5_par = Vec::new();
            parallel::tree_parallel(
                &mut wsp5_par,
                wsp4_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &tree_opt,
            )
            .unwrap();
            assert_eq!(wsp5_1t, wsp5_par, "WSP5 1T vs parallel mismatch");

            let mut wsp6_1t = Vec::new();
            accelerate_with(
                &mut wsp6_1t,
                wsp5_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &mut z,
                &tree_opt,
            )
            .unwrap();
            let mut wsp6_par = Vec::new();
            parallel::accelerate_parallel(
                &mut wsp6_par,
                wsp5_1t.as_slice(),
                ZstdCodec::new().unwrap(),
                &tree_opt,
            )
            .unwrap();
            assert_eq!(wsp6_1t, wsp6_par, "WSP6 1T vs parallel mismatch");

            // Verify final WSP6 decodes every single drawing bit-exact.
            let mut dec = Decoder::from_slice_zstd(&wsp6_par).unwrap();
            for (i, fr) in frames.iter().enumerate() {
                assert_eq!(dec.decode(i).unwrap(), fr.records.as_slice());
            }
        }
    }
}

#[test]
fn branchless_halfway_and_nudge_exhaustive_65536_pairs() {
    for a in 0u16..=255 {
        for b in 0u16..=255 {
            let a8 = a as u8;
            let b8 = b as u8;
            let d = ((b as i32 - a as i32 + 128) & 255) - 128;
            let ref_half = (a as i32 + d / 2) as u8;
            let ref_nudge = (a as i32 + d / 3) as u8;
            assert_eq!(
                lattice::halfway(a8, b8),
                ref_half,
                "halfway mismatch for ({a8}, {b8})"
            );
            assert_eq!(
                lattice::nudge(a8, b8),
                ref_nudge,
                "nudge mismatch for ({a8}, {b8})"
            );
        }
    }
}

#[cfg(all(feature = "rayon", feature = "ruzstd"))]
#[test]
fn parallel_stages_honor_caller_frame_decoder() {
    // Verify `track_parallel`, `tree_parallel`, and `accelerate_parallel` actually invoke
    // the caller-supplied `FrameDecoder` (here `RuzstdDecoder`) rather than hardcoding `ZstdCodec`.
    let opts = Options {
        stride: 16,
        width: 128,
        height: 128,
        group: 4,
        level: 3,
        motion: true,
        lattice: true,
        plan: false,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..4u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f,
                hold: 1,
                lens: [0.0; 4],
            },
            records: make_registered_frame(128, 128, f as i32 * 2, f as i32, 0, false),
            cut: false,
        })
        .collect();
    let mut wsp3 = Vec::new();
    parallel::encode_parallel(&mut wsp3, &opts, frames.len() as u32, |i| {
        Ok(frames[i as usize].clone())
    })
    .unwrap();

    struct CountingDecoder {
        inner: RuzstdDecoder,
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl FrameDecoder for CountingDecoder {
        fn frame_content_size(&self, src: &[u8]) -> sub_windsplat_core::Result<u64> {
            self.inner.frame_content_size(src)
        }
        fn decompress_exact(
            &mut self,
            src: &[u8],
            dst: &mut [u8],
        ) -> sub_windsplat_core::Result<()> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.decompress_exact(src, dst)
        }
    }

    let track_opt = TrackOptions {
        level: 3,
        tight: false,
        cuts: Vec::new(),
    };
    let tree_opt = TreeOptions {
        level: 3,
        tight: false,
    };

    let c1 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut wsp4 = Vec::new();
    parallel::track_parallel(
        &mut wsp4,
        wsp3.as_slice(),
        CountingDecoder {
            inner: RuzstdDecoder::new(),
            calls: c1.clone(),
        },
        &track_opt,
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    assert_eq!(c1.load(std::sync::atomic::Ordering::Relaxed), frames.len());

    let c2 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut wsp5 = Vec::new();
    parallel::tree_parallel(
        &mut wsp5,
        wsp4.as_slice(),
        CountingDecoder {
            inner: RuzstdDecoder::new(),
            calls: c2.clone(),
        },
        &tree_opt,
    )
    .unwrap();
    assert_eq!(c2.load(std::sync::atomic::Ordering::Relaxed), frames.len());

    let c3 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut wsp6 = Vec::new();
    parallel::accelerate_parallel(
        &mut wsp6,
        wsp5.as_slice(),
        CountingDecoder {
            inner: RuzstdDecoder::new(),
            calls: c3.clone(),
        },
        &tree_opt,
    )
    .unwrap();
    assert_eq!(c3.load(std::sync::atomic::Ordering::Relaxed), frames.len());

    // Must match ZstdCodec-decoded parallel output byte-for-byte.
    let mut wsp4_z = Vec::new();
    parallel::track_parallel(
        &mut wsp4_z,
        wsp3.as_slice(),
        ZstdCodec::new().unwrap(),
        &track_opt,
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    let mut wsp5_z = Vec::new();
    parallel::tree_parallel(
        &mut wsp5_z,
        wsp4_z.as_slice(),
        ZstdCodec::new().unwrap(),
        &tree_opt,
    )
    .unwrap();
    let mut wsp6_z = Vec::new();
    parallel::accelerate_parallel(
        &mut wsp6_z,
        wsp5_z.as_slice(),
        ZstdCodec::new().unwrap(),
        &tree_opt,
    )
    .unwrap();
    assert_eq!(wsp4, wsp4_z);
    assert_eq!(wsp5, wsp5_z);
    assert_eq!(wsp6, wsp6_z);
}

#[cfg(feature = "rayon")]
#[test]
fn multi_gop_batched_pack_early_keyframe_promotion_and_parallel_tracking_parity() {
    // 14 frames at 256x256 (> 2048 sites/frame so parallel Tracking::advance_parallel triggers!)
    // with group=4, cuts, AND multiple mid-GOP early keyframe promotions (frames 2 and 9 jump
    // cleanly in structure/color so delta >= key - 16 and promote mid-GOP!).
    let frames: Vec<Drawing> = (0..14u32)
        .map(|f| {
            let cut = f == 6;
            let (dx, dy, seed) = match f {
                // Mid-GOP promotions inside GOP [0..4) at f=2 and GOP [6..10) at f=9
                2 => (40, -30, 99),
                9 => (-36, 28, 77),
                _ => {
                    let g = if f < 2 {
                        0
                    } else if f < 6 {
                        2
                    } else if f < 9 {
                        6
                    } else {
                        9
                    };
                    let rel = (f - g) as i32;
                    (rel * 2, -rel, g)
                }
            };
            Drawing {
                timing: Timing {
                    frame: f * 2,
                    hold: 2,
                    lens: [35.0, 0.0, 0.0, 1.0],
                },
                records: make_registered_frame(256, 256, dx, dy, seed, true),
                cut,
            }
        })
        .collect();
    assert!(
        frames[0].records.len() / 16 >= 2048,
        "expected >= 2048 sites to exercise parallel Tracking::advance_parallel"
    );

    let opts = Options {
        stride: 16,
        width: 256,
        height: 256,
        group: 4,
        level: 3,
        motion: true,
        lattice: true,
        plan: false,
        ..Options::default()
    };

    let mut z = ZstdCodec::new().unwrap();
    let mut wsp3_1t = Vec::new();
    let s1 = encode_with(
        &mut wsp3_1t,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();

    let mut wsp3_par = Vec::new();
    let sp = parallel::encode_parallel(&mut wsp3_par, &opts, frames.len() as u32, |i| {
        Ok(frames[i as usize].clone())
    })
    .unwrap();
    assert_eq!(s1, sp, "WSP3 stats mismatch with mid-GOP promotions");
    assert_eq!(
        wsp3_1t, wsp3_par,
        "WSP3 bytes mismatch with mid-GOP promotions"
    );

    // Verify early keyframe promotion actually happened (more keys than nominal cuts + group=4).
    let dec3 = Decoder::from_slice_zstd(&wsp3_par).unwrap();
    assert_eq!(
        dec3.index()[2].key,
        2,
        "expected frame 2 to promote mid-GOP to keyframe"
    );
    assert_eq!(
        dec3.index()[9].key,
        9,
        "expected frame 9 to promote mid-GOP to keyframe"
    );

    // Full 4-stage parity (exercises parallel per-GOP decode + parallel Tracking::advance_parallel).
    let track_opt = TrackOptions {
        level: 3,
        tight: false,
        cuts: vec![frames[6].timing.frame],
    };
    let mut wsp4_1t = Vec::new();
    let ts1 = track_with(
        &mut wsp4_1t,
        wsp3_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &track_opt,
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    let mut wsp4_par = Vec::new();
    let tsp = parallel::track_parallel(
        &mut wsp4_par,
        wsp3_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &track_opt,
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    assert_eq!(ts1, tsp, "TrackStats 1T vs parallel mismatch");
    assert_eq!(wsp4_1t, wsp4_par, "WSP4 1T vs parallel mismatch");

    let tree_opt = TreeOptions {
        level: 3,
        tight: false,
    };
    let mut wsp5_1t = Vec::new();
    let trs1 = tree_with(
        &mut wsp5_1t,
        wsp4_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    let mut wsp5_par = Vec::new();
    let trsp = parallel::tree_parallel(
        &mut wsp5_par,
        wsp4_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &tree_opt,
    )
    .unwrap();
    assert_eq!(trs1, trsp, "TreeStats 1T vs parallel mismatch");
    assert_eq!(wsp5_1t, wsp5_par, "WSP5 1T vs parallel mismatch");

    let mut wsp6_1t = Vec::new();
    let fs1 = accelerate_with(
        &mut wsp6_1t,
        wsp5_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    let mut wsp6_par = Vec::new();
    let fsp = parallel::accelerate_parallel(
        &mut wsp6_par,
        wsp5_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &tree_opt,
    )
    .unwrap();
    assert_eq!(fs1, fsp, "FastStats 1T vs parallel mismatch");
    assert_eq!(wsp6_1t, wsp6_par, "WSP6 1T vs parallel mismatch");

    // Verify WSP6 decodes bit-exact (fast playback path with full_site_ids=false + DecodeLookup).
    let mut dec6 = Decoder::from_slice_zstd(&wsp6_par).unwrap();
    for (i, fr) in frames.iter().enumerate() {
        assert_eq!(dec6.decode(i).unwrap(), fr.records.as_slice());
        assert_eq!(dec6.inspect(i).unwrap().len(), (fr.records.len() / 16) * 4);
    }
}
