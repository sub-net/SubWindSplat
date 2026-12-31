use sub_windsplat_core::atlas::{
    active_simd_backend, crc32c, decode_atlas, decode_atlas_no_zstd, decode_atlas_planes,
    decode_atlas_planes_no_zstd, decode_atlas_raw_planes, decode_atlas_raw_planes_no_zstd,
    encode_atlas, encode_atlas_no_zstd, encode_progressive_atlas, encode_progressive_atlas_no_zstd,
    evaluate_boundary_retention, extract_progressive_layer, generate_synthetic_canopy_asset,
    inspect_atlas, pack_indexed_atlas, pack_indexed_atlas_no_zstd, pack_ordered_atlas,
    pack_ordered_atlas_no_zstd, prune_global_top_k_opacity, prune_local_competition,
    quaternion_dot_abs, quaternion_to_rotation_matrix, read_atlas_header, read_progressive_header,
    rotation_matrix_det, simd, spherical_sort_2d, spherical_sort_2d_indexed, AtlasOptions,
    AtlasPredictor, Gaussian3D, PlaneCodec, ProgressiveAtlasOptions, ProgressiveStreamDecoder,
    ATLAS_HEADER_SIZE, FLAG_COMPACT_ROT_8BIT, FLAG_HAS_SH1, FLAG_RANS_PLANES, FLAG_ZSTD_PLANES,
    MAX_ATLAS_DIM, PROGRESSIVE_HEADER_SIZE, RAW_3DGS_PLY_BYTES_PER_SPLAT,
};
use sub_windsplat_core::MAX_RECORDS;

#[cfg(feature = "ruzstd")]
use sub_windsplat_core::atlas::{
    decode_atlas_planes_ruzstd, decode_atlas_raw_planes_ruzstd, decode_atlas_ruzstd,
};

fn rewrite_header_crc(buf: &mut [u8]) {
    let crc = crc32c(&buf[0..68]);
    buf[68..72].copy_from_slice(&crc.to_le_bytes());
}

fn axis_angle_quat(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let half = 0.5 * angle_rad;
    let s = half.sin() / len;
    [half.cos(), axis[0] * s, axis[1] * s, axis[2] * s]
}

#[test]
fn crc32c_matches_rfc3720_check_value() {
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
}

#[test]
fn silhouette_local_competition_beats_global_top_k_at_50_percent() {
    // 25,000-splat porous canopy shell + opaque core + trunk (fast in debug mode;
    // exercises identical coarse-grid silhouette physics as 100k benchmark).
    let cloud = generate_synthetic_canopy_asset(25_000, 0x2026_0001, false);
    let opts = AtlasOptions {
        grid_resolution: 32,
        retention_ratio: 0.5,
        silhouette_weight: 2.0,
        min_per_boundary_cell: 1,
        ..AtlasOptions::default()
    };

    let lc1 = prune_local_competition(&cloud, &opts);
    let lc2 = prune_local_competition(&cloud, &opts);
    assert_eq!(lc1, lc2, "local-competition pruning must be deterministic");
    assert_eq!(lc1.kept_indices.len(), 12_500);

    let (lc_ret, total_b) = evaluate_boundary_retention(&cloud, &lc1.kept_indices, 32);
    assert_eq!(lc_ret, lc1.boundary_cells_retained);
    assert_eq!(total_b, lc1.boundary_cells_total);
    assert!(total_b > 500, "expected rich exterior boundary shell");

    let lc_ratio = (lc_ret as f64) / (total_b as f64);
    assert!(
        lc_ratio >= 0.95,
        "local-competition must retain >=95% exterior boundary cells, got {:.2}% ({lc_ret}/{total_b})",
        lc_ratio * 100.0
    );

    let global_kept = prune_global_top_k_opacity(&cloud, 12_500);
    let (gk_ret, gk_total) = evaluate_boundary_retention(&cloud, &global_kept, 32);
    assert_eq!(gk_total, total_b);
    let gk_ratio = (gk_ret as f64) / (total_b as f64);
    assert!(
        lc_ratio > gk_ratio + 0.10,
        "local-competition ({:.2}%) must substantially beat global top-k ({:.2}%)",
        lc_ratio * 100.0,
        gk_ratio * 100.0
    );
}

#[test]
fn spherical_sort_is_exact_1_to_1_bijection() {
    let cloud = generate_synthetic_canopy_asset(4_099, 0x5047_1234, false);
    let layout1 = spherical_sort_2d(&cloud);
    let layout2 = spherical_sort_2d(&cloud);
    assert_eq!(layout1, layout2, "spherical sort must be deterministic");
    assert_eq!(layout1.order.len(), cloud.len());
    assert!(
        u64::from(layout1.width) * u64::from(layout1.height) >= cloud.len() as u64,
        "atlas dimensions must fit all splats"
    );

    let mut seen = vec![false; cloud.len()];
    for &idx in &layout1.order {
        assert!(idx < cloud.len(), "index out of bounds");
        assert!(!seen[idx], "duplicate splat index {idx} in spherical order");
        seen[idx] = true;
    }
    assert!(
        seen.into_iter().all(|v| v),
        "missing splat index in bijection"
    );
}

#[test]
fn quantization_bounds_and_asymmetric_landmark_orientation() {
    // 5 asymmetric landmarks along +X, +Y, +Z, -X+2Y, and diagonal with distinct
    // anisotropic scales and rotations across all four smallest-three argmax quadrants.
    let landmarks = vec![
        Gaussian3D {
            pos: [2.5, 0.0, 0.0],
            scale: [-3.2, -4.5, -2.8],
            rot: axis_angle_quat([1.0, 0.2, -0.3], 0.65),
            opacity: 2.2,
            sh_dc: [0.9, 0.1, 0.1],
            sh_rest: Some([
                [0.12, -0.05, 0.02],
                [-0.03, 0.08, 0.01],
                [0.04, 0.02, -0.07],
            ]),
        },
        Gaussian3D {
            pos: [0.0, 3.1, 0.0],
            scale: [-2.1, -3.9, -4.2],
            rot: axis_angle_quat([0.0, 1.0, 0.0], 2.15), // y-dominant
            opacity: 1.5,
            sh_dc: [0.1, 0.85, 0.2],
            sh_rest: Some([
                [-0.08, 0.11, 0.03],
                [0.05, -0.04, 0.09],
                [0.01, -0.06, 0.02],
            ]),
        },
        Gaussian3D {
            pos: [0.0, 0.0, 4.4],
            scale: [-4.0, -2.5, -3.1],
            rot: axis_angle_quat([0.0, 0.0, 1.0], 2.40), // z-dominant
            opacity: -0.4,
            sh_dc: [0.15, 0.25, 0.92],
            sh_rest: Some([
                [0.03, 0.04, -0.10],
                [-0.09, 0.02, 0.06],
                [0.07, -0.03, 0.05],
            ]),
        },
        Gaussian3D {
            pos: [-1.7, 2.2, -0.9],
            scale: [-2.9, -3.3, -2.4],
            rot: axis_angle_quat([1.0, 0.0, 0.0], 2.55), // x-dominant
            opacity: 0.7,
            sh_dc: [0.7, 0.6, 0.1],
            sh_rest: Some([
                [0.06, -0.07, 0.08],
                [0.02, 0.05, -0.04],
                [-0.05, 0.09, 0.01],
            ]),
        },
        Gaussian3D {
            pos: [-0.8, -1.5, 1.8],
            scale: [-3.7, -2.8, -3.6],
            rot: axis_angle_quat([-0.4, 0.7, 0.5], 1.75),
            opacity: 3.1,
            sh_dc: [0.4, 0.3, 0.8],
            sh_rest: Some([
                [-0.02, 0.03, 0.04],
                [0.06, -0.08, 0.02],
                [0.03, 0.01, -0.05],
            ]),
        },
    ];

    for compact_rot in [false, true] {
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits: 16,
            compact_rot,
            include_sh1: true,
            plane_codec: PlaneCodec::Zstd,
            ..AtlasOptions::default()
        };
        let (blob, info) = encode_atlas(&landmarks, &opts).unwrap();
        assert_eq!(info.kept_splat_count as usize, landmarks.len());
        assert_eq!(info.header.compact_rot(), compact_rot);
        assert!(info.header.has_sh1());

        let decoded = decode_atlas(&blob).unwrap();
        assert_eq!(decoded.splats.len(), landmarks.len());

        let planes = decode_atlas_planes(&blob).unwrap();
        let gpu_packed = planes.pack_gpu_splats();
        assert_eq!(gpu_packed.len(), landmarks.len());
        let gpu_unpacked: Vec<Gaussian3D> = gpu_packed
            .iter()
            .map(|p| p.unpack(&planes.header))
            .collect();

        let extent = decoded.header.extent_xyz_m();
        // Match each original landmark to its unique nearest reconstructed splat (atlas reorders
        // splats into spherical order).
        for src in &landmarks {
            let (best_idx, best_cpu) = decoded
                .splats
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.pos[0] - src.pos[0]).powi(2)
                        + (a.pos[1] - src.pos[1]).powi(2)
                        + (a.pos[2] - src.pos[2]).powi(2);
                    let db = (b.pos[0] - src.pos[0]).powi(2)
                        + (b.pos[1] - src.pos[1]).powi(2)
                        + (b.pos[2] - src.pos[2]).powi(2);
                    da.total_cmp(&db)
                })
                .unwrap();

            // Position quantization bound: max(|pos - pos_hat|) <= extent / 65534.
            for a in 0..3 {
                let err = (src.pos[a] - best_cpu.pos[a]).abs();
                let bound = extent[a] / 65534.0 + 1e-6;
                assert!(
                    err <= bound,
                    "pos axis {a} error {err} exceeded bound {bound} (compact_rot={compact_rot})"
                );
            }

            // Quaternion accuracy & right-handedness on CPU decode.
            let dot_cpu = quaternion_dot_abs(src.rot, best_cpu.rot);
            let min_dot = if compact_rot { 0.999 } else { 0.9999 };
            assert!(
                dot_cpu >= min_dot,
                "CPU quat dot {dot_cpu} < {min_dot} (compact_rot={compact_rot})"
            );
            assert!(best_cpu.rot[0] >= 0.0, "decoded quaternion must be w >= 0");

            let r_src = quaternion_to_rotation_matrix(src.rot);
            let r_cpu = quaternion_to_rotation_matrix(best_cpu.rot);
            let det_cpu = rotation_matrix_det(&r_cpu);
            assert!(
                (det_cpu - 1.0).abs() < 1e-4,
                "CPU rotation det(R) = {det_cpu}, expected +1.0"
            );
            // Principal axes alignment: each column of R_cpu closely matches R_src.
            for col in 0..3 {
                let axis_dot = r_src[0][col] * r_cpu[0][col]
                    + r_src[1][col] * r_cpu[1][col]
                    + r_src[2][col] * r_cpu[2][col];
                assert!(
                    axis_dot >= 0.995,
                    "CPU principal axis {col} alignment {axis_dot} too low"
                );
            }

            // Verify GPU packed unpack matches same landmark & det(R) = +1.
            let best_gpu = &gpu_unpacked[best_idx];
            for a in 0..3 {
                let err = (src.pos[a] - best_gpu.pos[a]).abs();
                assert!(err <= extent[a] / 65534.0 + 1e-6);
            }
            let dot_gpu = quaternion_dot_abs(src.rot, best_gpu.rot);
            assert!(
                dot_gpu >= 0.999,
                "GPU unpacked quat dot {dot_gpu} < 0.999 (compact_rot={compact_rot})"
            );
            let r_gpu = quaternion_to_rotation_matrix(best_gpu.rot);
            let det_gpu = rotation_matrix_det(&r_gpu);
            assert!(
                (det_gpu - 1.0).abs() < 1e-4,
                "GPU rotation det(R) = {det_gpu}, expected +1.0"
            );
        }
    }
}

#[test]
fn zstd_ruzstd_rans_and_predictors_roundtrip() {
    let cloud = generate_synthetic_canopy_asset(1_500, 0xC0DE_CAFE, true);

    // 1. Zstd encode -> native decode == ruzstd decode bit-exact.
    for pos_bits in [12u8, 14, 16] {
        for pred in [
            AtlasPredictor::Raw,
            AtlasPredictor::LeftDelta,
            AtlasPredictor::Med2d,
            AtlasPredictor::Paeth2d,
        ] {
            let opts = AtlasOptions {
                retention_ratio: 0.6,
                pos_bits,
                compact_rot: pos_bits == 12,
                include_sh1: pos_bits == 14,
                predictor: Some(pred),
                plane_codec: PlaneCodec::Zstd,
                zstd_level: 3,
                ..AtlasOptions::default()
            };
            let (blob, info) = encode_atlas(&cloud, &opts).unwrap();
            assert_eq!(info.header.flags & FLAG_ZSTD_PLANES, FLAG_ZSTD_PLANES);
            assert_eq!(info.header.pos_bits, pos_bits);

            let inspected = inspect_atlas(&blob).unwrap();
            assert_eq!(inspected.header, info.header);
            assert_eq!(inspected.planes, info.planes);

            let native_planes = decode_atlas_planes(&blob).unwrap();
            let native_dec = decode_atlas(&blob).unwrap();
            assert_eq!(native_dec.splats, native_planes.unpack_to_gaussians());
            assert_eq!(
                native_dec.to_flat_f32(),
                native_planes.unpack_attributes_f32()
            );
            let expected_pos: Vec<f32> = native_dec.splats.iter().flat_map(|s| s.pos).collect();
            assert_eq!(expected_pos, native_planes.unpack_positions_f32());

            #[cfg(feature = "ruzstd")]
            {
                let ruz_planes = decode_atlas_planes_ruzstd(&blob).unwrap();
                let ruz_dec = decode_atlas_ruzstd(&blob).unwrap();
                assert_eq!(native_planes, ruz_planes);
                assert_eq!(native_dec, ruz_dec);
            }
        }
    }

    // 2. Pure no_std rANS plane codec across all 4 predictors + SH1 + compact rot.
    for pred in [
        AtlasPredictor::Raw,
        AtlasPredictor::LeftDelta,
        AtlasPredictor::Med2d,
        AtlasPredictor::Paeth2d,
    ] {
        let opts = AtlasOptions {
            retention_ratio: 0.5,
            pos_bits: 16,
            compact_rot: pred == AtlasPredictor::Paeth2d,
            include_sh1: pred == AtlasPredictor::Med2d,
            predictor: Some(pred),
            plane_codec: PlaneCodec::Rans,
            ..AtlasOptions::default()
        };
        let (blob, info) = encode_atlas_no_zstd(&cloud, &opts).unwrap();
        assert_eq!(info.header.flags & FLAG_RANS_PLANES, FLAG_RANS_PLANES);

        let planes = decode_atlas_planes_no_zstd(&blob).unwrap();
        let dec = decode_atlas_no_zstd(&blob).unwrap();
        assert_eq!(dec.header, info.header);
        assert_eq!(dec.splats.len(), info.kept_splat_count as usize);
        assert_eq!(dec.splats, planes.unpack_to_gaussians());
    }

    // 3. Raw uncompressed planes roundtrip.
    let raw_opts = AtlasOptions {
        retention_ratio: 0.5,
        plane_codec: PlaneCodec::Raw,
        ..AtlasOptions::default()
    };
    let (raw_blob, raw_info) = encode_atlas_no_zstd(&cloud, &raw_opts).unwrap();
    let raw_dec = decode_atlas_no_zstd(&raw_blob).unwrap();
    assert_eq!(raw_dec.header, raw_info.header);
    assert_eq!(raw_dec.splats.len(), raw_info.kept_splat_count as usize);
}

#[test]
fn compression_ratio_meets_target_on_synthetic_canopy() {
    // 20,000-Gaussian synthetic object (~4.72 MB raw PLY equivalent); ratios scale identically
    // to 100k while staying fast in debug tests.
    let n = 20_000usize;
    let cloud = generate_synthetic_canopy_asset(n, 0xA71A_5000, false);
    let raw_ply_bytes = n * RAW_3DGS_PLY_BYTES_PER_SPLAT;

    let zstd_opts = AtlasOptions {
        retention_ratio: 0.5,
        pos_bits: 16,
        compact_rot: false,
        include_sh1: false,
        plane_codec: PlaneCodec::Zstd,
        zstd_level: 6,
        ..AtlasOptions::default()
    };
    let (zstd_blob, zstd_info) = encode_atlas(&cloud, &zstd_opts).unwrap();
    let zstd_ratio = (raw_ply_bytes as f64) / (zstd_blob.len() as f64);
    assert!(
        zstd_ratio >= 30.0,
        "expected >=30x Zstd compression ratio vs raw 3DGS PLY, got {:.2}x ({} -> {} B)",
        zstd_ratio,
        raw_ply_bytes,
        zstd_blob.len()
    );
    assert_eq!(zstd_info.kept_splat_count, 10_000);

    // Verify zero-copy indexed Stage 2+3 matches encode_atlas bit-for-bit.
    let pruned = prune_local_competition(&cloud, &zstd_opts);
    let indexed_layout = spherical_sort_2d_indexed(&cloud, &pruned.kept_indices);
    assert_eq!(indexed_layout.order.len(), pruned.kept_indices.len());
    let mut sorted_in = pruned.kept_indices.clone();
    sorted_in.sort_unstable();
    let mut sorted_out = indexed_layout.order.clone();
    sorted_out.sort_unstable();
    assert_eq!(
        sorted_in, sorted_out,
        "indexed sort must be exact 1-to-1 bijection"
    );

    let (indexed_blob, _) = pack_indexed_atlas(
        &cloud,
        &indexed_layout.order,
        indexed_layout.width,
        indexed_layout.height,
        &zstd_opts,
    )
    .unwrap();
    assert_eq!(indexed_blob, zstd_blob);

    let ordered: Vec<Gaussian3D> = indexed_layout.order.iter().map(|&i| cloud[i]).collect();
    let (stage3_blob, _) = pack_ordered_atlas(
        &ordered,
        indexed_layout.width,
        indexed_layout.height,
        &zstd_opts,
    )
    .unwrap();
    assert_eq!(stage3_blob, zstd_blob);

    let rans_opts = AtlasOptions {
        plane_codec: PlaneCodec::Rans,
        ..zstd_opts
    };
    let (rans_blob, _) = encode_atlas_no_zstd(&cloud, &rans_opts).unwrap();
    let (indexed_rans, _) = pack_indexed_atlas_no_zstd(
        &cloud,
        &indexed_layout.order,
        indexed_layout.width,
        indexed_layout.height,
        &rans_opts,
    )
    .unwrap();
    assert_eq!(indexed_rans, rans_blob);
    let (stage3_rans, _) = pack_ordered_atlas_no_zstd(
        &ordered,
        indexed_layout.width,
        indexed_layout.height,
        &rans_opts,
    )
    .unwrap();
    assert_eq!(stage3_rans, rans_blob);
    let rans_ratio = (raw_ply_bytes as f64) / (rans_blob.len() as f64);
    assert!(
        rans_ratio >= 30.0,
        "expected >=30x rANS compression ratio vs raw 3DGS PLY, got {:.2}x ({} -> {} B)",
        rans_ratio,
        raw_ply_bytes,
        rans_blob.len()
    );
}

#[test]
fn adversarial_inputs_return_clean_errors_without_panicking() {
    let cloud = generate_synthetic_canopy_asset(128, 0xBAD0_F00D, false);
    let (valid_zstd, _) = encode_atlas(
        &cloud,
        &AtlasOptions {
            retention_ratio: 1.0,
            plane_codec: PlaneCodec::Zstd,
            zstd_level: 3,
            ..AtlasOptions::default()
        },
    )
    .unwrap();
    let (valid_rans, _) = encode_atlas_no_zstd(
        &cloud,
        &AtlasOptions {
            retention_ratio: 1.0,
            plane_codec: PlaneCodec::Rans,
            ..AtlasOptions::default()
        },
    )
    .unwrap();

    // 1. Empty / short headers.
    assert!(read_atlas_header(&[]).is_err());
    assert!(read_atlas_header(&valid_zstd[..ATLAS_HEADER_SIZE - 1]).is_err());

    // 2. Bad magic.
    let mut bad_magic = valid_zstd.clone();
    bad_magic[0..4].copy_from_slice(b"WSP6");
    rewrite_header_crc(&mut bad_magic);
    assert!(read_atlas_header(&bad_magic).is_err());
    assert!(decode_atlas(&bad_magic).is_err());

    // 3. Bad CRC32C.
    let mut bad_crc = valid_zstd.clone();
    bad_crc[10] ^= 0x01;
    assert!(read_atlas_header(&bad_crc).is_err());
    assert!(decode_atlas(&bad_crc).is_err());

    // 4. width * height < splat_count.
    let mut small_atlas = valid_zstd.clone();
    small_atlas[12..16].copy_from_slice(&4u32.to_le_bytes());
    small_atlas[16..20].copy_from_slice(&4u32.to_le_bytes());
    rewrite_header_crc(&mut small_atlas);
    assert!(read_atlas_header(&small_atlas).is_err());

    // 5. splat_count > MAX_RECORDS and splat_count == 0.
    let mut huge_count = valid_zstd.clone();
    huge_count[8..12].copy_from_slice(&(MAX_RECORDS + 1).to_le_bytes());
    huge_count[12..16].copy_from_slice(&2048u32.to_le_bytes());
    huge_count[16..20].copy_from_slice(&2048u32.to_le_bytes());
    rewrite_header_crc(&mut huge_count);
    assert!(read_atlas_header(&huge_count).is_err());

    let mut zero_count = valid_zstd.clone();
    zero_count[8..12].copy_from_slice(&0u32.to_le_bytes());
    rewrite_header_crc(&mut zero_count);
    assert!(read_atlas_header(&zero_count).is_err());

    // 6. Oversized dimensions > MAX_ATLAS_DIM.
    let mut huge_dim = valid_zstd.clone();
    huge_dim[12..16].copy_from_slice(&(MAX_ATLAS_DIM + 1).to_le_bytes());
    rewrite_header_crc(&mut huge_dim);
    assert!(read_atlas_header(&huge_dim).is_err());

    // 7. Conflicting codec flags (Zstd + Rans simultaneously) & invalid pos_bits & NaN bounds.
    let mut bad_flags = valid_zstd.clone();
    bad_flags[5] = FLAG_ZSTD_PLANES | FLAG_RANS_PLANES;
    rewrite_header_crc(&mut bad_flags);
    assert!(read_atlas_header(&bad_flags).is_err());

    let mut bad_bits = valid_zstd.clone();
    bad_bits[6] = 11;
    rewrite_header_crc(&mut bad_bits);
    assert!(read_atlas_header(&bad_bits).is_err());

    let mut nan_bounds = valid_zstd.clone();
    nan_bounds[20..24].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    rewrite_header_crc(&mut nan_bounds);
    assert!(read_atlas_header(&nan_bounds).is_err());

    // 8. Truncated Zstd & rANS payloads and trailing garbage.
    assert!(decode_atlas(&valid_zstd[..valid_zstd.len() - 1]).is_err());
    assert!(decode_atlas_no_zstd(&valid_rans[..valid_rans.len() - 1]).is_err());

    let mut trailing = valid_zstd.clone();
    trailing.push(0xAA);
    assert!(decode_atlas(&trailing).is_err());

    // 9. Corrupt compressed payload bytes (Zstd frame header and rANS tail state).
    let mut corrupt_zstd = valid_zstd.clone();
    let first_payload = ATLAS_HEADER_SIZE + 17 * 12;
    corrupt_zstd[first_payload] ^= 0xFF;
    assert!(decode_atlas(&corrupt_zstd).is_err());

    let mut corrupt_rans = valid_rans.clone();
    let rlast = corrupt_rans.len() - 1;
    corrupt_rans[rlast] ^= 0xFF;
    assert!(decode_atlas_no_zstd(&corrupt_rans).is_err());

    // 10. Plane table violations (unexpected Rot3 when COMPACT_ROT_8BIT set, unexpected SH1).
    let mut bad_compact = valid_zstd.clone();
    bad_compact[5] |= FLAG_COMPACT_ROT_8BIT;
    rewrite_header_crc(&mut bad_compact);
    assert!(decode_atlas(&bad_compact).is_err());

    let mut bad_sh1 = valid_zstd.clone();
    bad_sh1[5] |= FLAG_HAS_SH1;
    rewrite_header_crc(&mut bad_sh1);
    assert!(decode_atlas(&bad_sh1).is_err());

    // 11. Duplicate plane ID in table.
    let mut dup_plane = valid_zstd.clone();
    dup_plane[ATLAS_HEADER_SIZE + 12] = dup_plane[ATLAS_HEADER_SIZE];
    assert!(decode_atlas(&dup_plane).is_err());

    // 12. Invalid predictor ID in table.
    let mut bad_pred = valid_zstd.clone();
    bad_pred[ATLAS_HEADER_SIZE + 1] = 99;
    assert!(decode_atlas(&bad_pred).is_err());
}

#[test]
fn simd_kernels_match_scalar_bit_exact_across_edge_widths() {
    let backend = active_simd_backend();
    assert!(
        matches!(
            backend,
            "avx2" | "sse2" | "neon" | "wasm-simd128" | "scalar"
        ),
        "unexpected SIMD backend string: {backend}"
    );

    let widths = [1usize, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 224, 515];
    let mut state = 0x51AD_1234_5678_9ABCu64;
    let mut next_u8 = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };

    for &w in &widths {
        let cur: Vec<u8> = (0..w).map(|_| next_u8()).collect();
        let prev: Vec<u8> = (0..w).map(|_| next_u8()).collect();

        // 1. Forward LeftDelta.
        let mut dst_simd = vec![0u8; w];
        let mut dst_scalar = vec![0u8; w];
        dst_simd[0] = cur[0].wrapping_sub(prev[0]);
        dst_scalar[0] = dst_simd[0];
        simd::predict_left_delta_row(&cur, &mut dst_simd);
        simd::predict_left_delta_row_scalar(&cur, &mut dst_scalar);
        assert_eq!(dst_simd, dst_scalar, "LeftDelta mismatch at width={w}");

        // 2. Inverse LeftDelta (roundtrip + scalar parity).
        let mut inv_simd = dst_simd.clone();
        let mut inv_scalar = dst_scalar.clone();
        inv_simd[0] = cur[0];
        inv_scalar[0] = cur[0];
        simd::unpredict_left_delta_row(&mut inv_simd);
        simd::unpredict_left_delta_row_scalar(&mut inv_scalar);
        assert_eq!(
            inv_simd, inv_scalar,
            "Inverse LeftDelta mismatch at width={w}"
        );
        assert_eq!(
            inv_simd, cur,
            "Inverse LeftDelta roundtrip failed at width={w}"
        );

        // 3. Forward Med2d.
        let mut med_simd = vec![0u8; w];
        let mut med_scalar = vec![0u8; w];
        med_simd[0] = cur[0].wrapping_sub(prev[0]);
        med_scalar[0] = med_simd[0];
        simd::predict_med2d_row(&cur, &prev, &mut med_simd);
        simd::predict_med2d_row_scalar(&cur, &prev, &mut med_scalar);
        assert_eq!(med_simd, med_scalar, "Med2d mismatch at width={w}");

        // 4. Forward Paeth2d.
        let mut paeth_simd = vec![0u8; w];
        let mut paeth_scalar = vec![0u8; w];
        paeth_simd[0] = cur[0].wrapping_sub(prev[0]);
        paeth_scalar[0] = paeth_simd[0];
        simd::predict_paeth2d_row(&cur, &prev, &mut paeth_simd);
        simd::predict_paeth2d_row_scalar(&cur, &prev, &mut paeth_scalar);
        assert_eq!(paeth_simd, paeth_scalar, "Paeth2d mismatch at width={w}");
    }

    // 5. SIMD AABB bounds match scalar (finite + non-finite fallback).
    let mut cloud = generate_synthetic_canopy_asset(257, 0xB0AD_5000, false);
    assert_eq!(
        simd::compute_pos_bounds_simd(&cloud),
        simd::compute_pos_bounds_scalar(&cloud)
    );
    cloud[123].pos[1] = f32::NAN;
    cloud[200].pos[2] = f32::INFINITY;
    assert_eq!(
        simd::compute_pos_bounds_simd(&cloud),
        simd::compute_pos_bounds_scalar(&cloud)
    );
}

#[test]
fn raw_planes_decode_and_unpredict_cpu_matches_decode_atlas_planes() {
    let cloud = generate_synthetic_canopy_asset(1_029, 0x9A11_7777, true);
    for (codec, compact_rot, include_sh1, pred) in [
        (PlaneCodec::Zstd, false, false, None),
        (PlaneCodec::Zstd, true, true, Some(AtlasPredictor::Raw)),
        (
            PlaneCodec::Zstd,
            false,
            true,
            Some(AtlasPredictor::LeftDelta),
        ),
        (PlaneCodec::Zstd, true, false, Some(AtlasPredictor::Med2d)),
        (
            PlaneCodec::Zstd,
            false,
            false,
            Some(AtlasPredictor::Paeth2d),
        ),
        (PlaneCodec::Rans, false, true, Some(AtlasPredictor::Med2d)),
        (PlaneCodec::Rans, true, false, Some(AtlasPredictor::Paeth2d)),
    ] {
        let opts = AtlasOptions {
            retention_ratio: 0.5,
            pos_bits: 16,
            compact_rot,
            include_sh1,
            predictor: pred,
            plane_codec: codec,
            zstd_level: 3,
            ..AtlasOptions::default()
        };
        let (blob, _) = match codec {
            PlaneCodec::Zstd => encode_atlas(&cloud, &opts).unwrap(),
            _ => encode_atlas_no_zstd(&cloud, &opts).unwrap(),
        };

        let expected = match codec {
            PlaneCodec::Zstd => decode_atlas_planes(&blob).unwrap(),
            _ => decode_atlas_planes_no_zstd(&blob).unwrap(),
        };
        let raw = match codec {
            PlaneCodec::Zstd => decode_atlas_raw_planes(&blob).unwrap(),
            _ => decode_atlas_raw_planes_no_zstd(&blob).unwrap(),
        };

        assert_eq!(raw.gpu_plane_count(), if compact_rot { 16 } else { 17 });
        let expected_stride = (raw.header.atlas_width * raw.header.atlas_height).div_ceil(4);
        assert_eq!(raw.gpu_plane_stride_words(), expected_stride);
        assert_eq!(
            raw.to_gpu_raw_plane_words().len(),
            raw.gpu_plane_count() * expected_stride as usize
        );
        let preds = raw.gpu_plane_predictors();
        assert_eq!(preds[0], preds[1]);
        assert_eq!(preds[2], preds[3]);
        assert_eq!(preds[4], preds[5]);

        let unpred = raw.unpredict_cpu().unwrap();
        assert_eq!(unpred, expected);

        #[cfg(feature = "ruzstd")]
        {
            let raw_ruz = decode_atlas_raw_planes_ruzstd(&blob).unwrap();
            assert_eq!(raw_ruz, raw);
            assert_eq!(raw_ruz.unpredict_cpu().unwrap(), expected);
        }
    }
}

#[test]
fn progressive_wsap_silhouette_first_streaming_and_adversarial() {
    // 60,000-splat porous canopy shell + trunk -> 50% kept = 30,000 splats across 3 layers
    // (Layer 0 = 4,500 splats >= ~4,100 occupied G=32 boundary cells -> >=95% silhouette in <=25% bytes).
    let cloud = generate_synthetic_canopy_asset(60_000, 0x2026_0900, false);
    let zstd_opts = ProgressiveAtlasOptions {
        layer_fractions: vec![0.15, 0.35, 0.50],
        base_options: AtlasOptions {
            grid_resolution: 32,
            retention_ratio: 0.5,
            plane_codec: PlaneCodec::Zstd,
            zstd_level: 6,
            ..AtlasOptions::default()
        },
    };
    let (wsap_zstd, info_zstd) = encode_progressive_atlas(&cloud, &zstd_opts).unwrap();
    assert_eq!(info_zstd.header.layer_count, 3);
    assert_eq!(info_zstd.header.total_splat_count, 30_000);
    assert_eq!(info_zstd.header.total_bytes as usize, wsap_zstd.len());

    // Layer 0 silhouette retention >= 90% in <= 25% of total bytes!
    let l0_bytes_frac = (info_zstd.header.layers[0].byte_len as f64) / (wsap_zstd.len() as f64);
    let l0_sil_frac =
        (info_zstd.layer0_boundary_cells_retained as f64) / (info_zstd.boundary_cells_total as f64);
    assert!(
        l0_sil_frac >= 0.90,
        "Layer 0 silhouette retention {:.2}% < 90% ({}/{})",
        l0_sil_frac * 100.0,
        info_zstd.layer0_boundary_cells_retained,
        info_zstd.boundary_cells_total
    );
    assert!(
        l0_bytes_frac <= 0.25,
        "Layer 0 byte fraction {:.2}% > 25% ({}/{})",
        l0_bytes_frac * 100.0,
        info_zstd.header.layers[0].byte_len,
        wsap_zstd.len()
    );

    // Header + zero-copy extract_progressive_layer roundtrip across zstd & ruzstd.
    let parsed_hdr = read_progressive_header(&wsap_zstd).unwrap();
    assert_eq!(parsed_hdr, info_zstd.header);
    let mut union_count = 0usize;
    let mut extracted = Vec::new();
    for (l, layer_entry) in parsed_hdr.layers.iter().enumerate() {
        let slice = extract_progressive_layer(&wsap_zstd, l).unwrap();
        let dec = decode_atlas(slice).unwrap();
        assert_eq!(dec.splats.len(), layer_entry.splat_count as usize);
        #[cfg(feature = "ruzstd")]
        {
            let dec_ruz = decode_atlas_ruzstd(slice).unwrap();
            assert_eq!(dec_ruz, dec);
        }
        union_count += dec.splats.len();
        extracted.push(slice.to_vec());
    }
    assert_eq!(union_count, info_zstd.header.total_splat_count as usize);

    // Incremental streaming decode in 257-byte chunks must yield Layer 0 BEFORE stream ends
    // and reproduce exact layer bytes.
    let mut stream = ProgressiveStreamDecoder::new();
    let mut popped: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut l0_ready_before_eof = false;
    let mut fed = 0usize;
    for chunk in wsap_zstd.chunks(257) {
        fed += chunk.len();
        let ready = stream.push_bytes(chunk).unwrap();
        if ready > 0 && popped.is_empty() && fed < wsap_zstd.len() {
            l0_ready_before_eof = true;
        }
        while let Some(item) = stream.take_next_layer_bytes() {
            popped.push(item);
        }
    }
    assert!(l0_ready_before_eof, "Layer 0 must become ready before EOF");
    assert!(stream.is_complete());
    assert_eq!(stream.completed_layer_count(), 3);
    assert_eq!(stream.ready_layer_count(), 0);
    assert_eq!(popped.len(), 3);
    for (idx, bytes) in &popped {
        assert_eq!(bytes, &extracted[*idx]);
        assert_eq!(stream.layer_bytes(*idx).unwrap(), bytes.as_slice());
    }

    // Pure no_std rANS progressive roundtrip.
    let rans_opts = ProgressiveAtlasOptions {
        layer_fractions: vec![0.20, 0.30, 0.50],
        base_options: AtlasOptions {
            retention_ratio: 0.5,
            plane_codec: PlaneCodec::Rans,
            ..AtlasOptions::default()
        },
    };
    let small_cloud = generate_synthetic_canopy_asset(2_000, 0x9999_0001, false);
    let (wsap_rans, info_rans) =
        encode_progressive_atlas_no_zstd(&small_cloud, &rans_opts).unwrap();
    let mut rans_total = 0usize;
    for l in 0..3 {
        let slice = extract_progressive_layer(&wsap_rans, l).unwrap();
        let dec = decode_atlas_no_zstd(slice).unwrap();
        rans_total += dec.splats.len();
    }
    assert_eq!(rans_total, info_rans.header.total_splat_count as usize);

    // Adversarial checks (bad magic, bad header CRC, bad layer CRC, truncation, trailing bytes).
    assert!(read_progressive_header(&[]).is_err());
    assert!(read_progressive_header(&wsap_rans[..PROGRESSIVE_HEADER_SIZE - 1]).is_err());

    let mut bad_magic = wsap_rans.clone();
    bad_magic[0..4].copy_from_slice(b"WSA1");
    let crc = crc32c(&bad_magic[0..28]);
    bad_magic[28..32].copy_from_slice(&crc.to_le_bytes());
    assert!(read_progressive_header(&bad_magic).is_err());

    let mut bad_hdr_crc = wsap_rans.clone();
    bad_hdr_crc[10] ^= 0x01;
    assert!(read_progressive_header(&bad_hdr_crc).is_err());

    let mut bad_layer_crc = wsap_rans.clone();
    let last = bad_layer_crc.len() - 1;
    bad_layer_crc[last] ^= 0xFF;
    assert!(extract_progressive_layer(&bad_layer_crc, 2).is_err());
    let mut bad_stream = ProgressiveStreamDecoder::new();
    assert!(bad_stream.push_bytes(&bad_layer_crc).is_err());

    assert!(extract_progressive_layer(&wsap_rans[..wsap_rans.len() - 1], 2).is_err());
    let mut trailing = wsap_rans.clone();
    trailing.push(0xAA);
    assert!(extract_progressive_layer(&trailing, 0).is_err());
    let mut trailing_stream = ProgressiveStreamDecoder::new();
    assert!(trailing_stream.push_bytes(&trailing).is_err());
}

#[test]
fn review_regressions_wsap_oom_rayon_tls_permutation_invariance_and_nan_bbox() {
    // 1. Untrusted WSAP OOM DoS: CRC-valid 52-byte prefix declaring total_bytes = u32::MAX.
    let mut oom_prefix = vec![0u8; 52];
    oom_prefix[0..4].copy_from_slice(b"WSAP");
    oom_prefix[4] = 1; // version
    oom_prefix[5] = 1; // layer_count = 1
    oom_prefix[8..12].copy_from_slice(&1u32.to_le_bytes()); // total_splat_count = 1
    oom_prefix[12..16].copy_from_slice(&u32::MAX.to_le_bytes()); // adversarial 4 GiB total_bytes
    oom_prefix[16] = FLAG_ZSTD_PLANES;
    oom_prefix[17] = 16; // pos_bits
    let hdr_crc = crc32c(&oom_prefix[0..28]);
    oom_prefix[28..32].copy_from_slice(&hdr_crc.to_le_bytes());
    oom_prefix[32] = 0; // layer_index = 0
    oom_prefix[36..40].copy_from_slice(&52u32.to_le_bytes()); // byte_offset = 52
    oom_prefix[40..44].copy_from_slice(&(u32::MAX - 52).to_le_bytes()); // byte_len
    oom_prefix[44..48].copy_from_slice(&1u32.to_le_bytes()); // splat_count
    assert!(read_progressive_header(&oom_prefix).is_err());
    let mut oom_stream = ProgressiveStreamDecoder::new();
    assert!(oom_stream.push_bytes(&oom_prefix).is_err());
    assert!(oom_stream.header().is_none());

    // 2. Permutation invariance of spherical_sort_2d_indexed for n > 64 on tied & canopy clouds.
    let tied_cloud = vec![
        Gaussian3D {
            pos: [1.0, 2.0, 3.0],
            ..Gaussian3D::default()
        };
        200
    ];
    let asc: Vec<usize> = (0..200).collect();
    let rev: Vec<usize> = (0..200).rev().collect();
    assert_eq!(
        spherical_sort_2d_indexed(&tied_cloud, &asc),
        spherical_sort_2d_indexed(&tied_cloud, &rev),
        "100%-tied cloud must be strictly permutation-invariant"
    );

    let canopy = generate_synthetic_canopy_asset(2_048, 0x5047_9999, false);
    let pruned = prune_local_competition(&canopy, &AtlasOptions::default());
    let mut rev_kept = pruned.kept_indices.clone();
    rev_kept.reverse();
    assert_eq!(
        spherical_sort_2d_indexed(&canopy, &pruned.kept_indices),
        spherical_sort_2d_indexed(&canopy, &rev_kept),
        "canopy cloud with tied 14-bit buckets must be strictly permutation-invariant"
    );

    // 3. Rayon TLS RefCell reentrancy regression: concurrent Zstd + rANS (>= 2048 pixels)
    //    raw-plane decoding through both native zstd and ruzstd parallel entry points.
    let big_cloud = generate_synthetic_canopy_asset(6_000, 0x7150_BEEF, false);
    let (rans_blob, _) = encode_atlas_no_zstd(
        &big_cloud,
        &AtlasOptions {
            retention_ratio: 0.6, // 3,600 splats >= PARALLEL_PLANE_MIN_PIXELS (2048)
            plane_codec: PlaneCodec::Rans,
            ..AtlasOptions::default()
        },
    )
    .unwrap();
    let (zstd_blob, _) = encode_atlas(
        &big_cloud,
        &AtlasOptions {
            retention_ratio: 0.6,
            plane_codec: PlaneCodec::Zstd,
            zstd_level: 3,
            ..AtlasOptions::default()
        },
    )
    .unwrap();
    let expected_rans = decode_atlas_planes_no_zstd(&rans_blob).unwrap();
    let expected_zstd = decode_atlas_planes(&zstd_blob).unwrap();
    for _ in 0..4 {
        let r1 = decode_atlas_raw_planes(&rans_blob).unwrap();
        assert_eq!(r1.unpredict_cpu().unwrap(), expected_rans);
        let z1 = decode_atlas_raw_planes(&zstd_blob).unwrap();
        assert_eq!(z1.unpredict_cpu().unwrap(), expected_zstd);
        #[cfg(feature = "ruzstd")]
        {
            let r2 = decode_atlas_raw_planes_ruzstd(&rans_blob).unwrap();
            assert_eq!(r2.unpredict_cpu().unwrap(), expected_rans);
            let z2 = decode_atlas_raw_planes_ruzstd(&zstd_blob).unwrap();
            assert_eq!(z2.unpredict_cpu().unwrap(), expected_zstd);
        }
    }

    // 4. Pre-allocation dimension bounds check in pack_ordered_atlas (no OOM attempt).
    let tiny = vec![Gaussian3D::default(); 4];
    assert!(pack_ordered_atlas(&tiny, MAX_ATLAS_DIM + 1, 1, &AtlasOptions::default()).is_err());
    assert!(pack_ordered_atlas(&tiny, 4096, 4096, &AtlasOptions::default()).is_err());

    // 5. All-NaN/Inf 16k chunk must NOT pollute parallel AABB bounds with 0.0.
    let mut nan_cloud = vec![
        Gaussian3D {
            pos: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            ..Gaussian3D::default()
        };
        16_500
    ];
    for i in 0..500 {
        let t = (i as f32) / 499.0;
        nan_cloud.push(Gaussian3D {
            pos: [10.0 + 10.0 * t, 15.0 + 5.0 * t, 20.0 + 10.0 * t],
            ..Gaussian3D::default()
        });
    }
    let serial_bounds = simd::compute_pos_bounds_scalar(&nan_cloud);
    assert!((serial_bounds.0[0] - 10.0).abs() < 1e-5);
    assert!((serial_bounds.1[0] - 20.0).abs() < 1e-5);
    let (blob_nan, _) = encode_atlas(
        &nan_cloud,
        &AtlasOptions {
            retention_ratio: 0.05,
            ..AtlasOptions::default()
        },
    )
    .unwrap();
    let hdr_nan = read_atlas_header(&blob_nan).unwrap();
    // Ensure parallel chunk reduction didn't inject 0.0 into [10..20] bounding box!
    assert!(
        hdr_nan.pos_min_m[0] >= 0.0 && hdr_nan.pos_max_m[0] <= 20.0 + 1e-4,
        "unexpected bounds {:?}",
        hdr_nan.pos_min_m
    );
    // Direct check on finite-only tail + all-NaN first 16k chunk via simd raw merge:
    let mut finite_only_nan_first = vec![
        Gaussian3D {
            pos: [f32::NAN, f32::NAN, f32::NAN],
            ..Gaussian3D::default()
        };
        16_384
    ];
    finite_only_nan_first.push(Gaussian3D {
        pos: [10.0, 12.0, 14.0],
        ..Gaussian3D::default()
    });
    finite_only_nan_first.push(Gaussian3D {
        pos: [20.0, 22.0, 24.0],
        ..Gaussian3D::default()
    });
    let pruned_nan = prune_local_competition(
        &finite_only_nan_first,
        &AtlasOptions {
            retention_ratio: 1.0,
            ..AtlasOptions::default()
        },
    );
    assert_eq!(pruned_nan.kept_indices.len(), finite_only_nan_first.len());
    // Directly verify chunk-0 raw SIMD bounds stay (INF, -INF) and never return 0.0!
    let raw_nan = simd::compute_pos_bounds_raw_simd(&finite_only_nan_first[..16_384]);
    assert!(raw_nan.0[0].is_infinite() && raw_nan.0[0] > 0.0);
    assert!(raw_nan.1[0].is_infinite() && raw_nan.1[0] < 0.0);
}
