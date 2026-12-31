#![cfg(feature = "zstd")]

use std::ffi::CStr;
use std::io::Cursor;
use std::ptr;

use sub_windsplat::{
    sub_wsp_atlas_decode, sub_wsp_atlas_decode_ruzstd, sub_wsp_atlas_encode, sub_wsp_atlas_free,
    sub_wsp_atlas_info, sub_wsp_atlas_lod_encode, sub_wsp_atlas_lod_extract_layer,
    sub_wsp_atlas_lod_info, sub_wsp_atlas_options_default, sub_wsp_close, sub_wsp_decode,
    sub_wsp_entry_info, sub_wsp_find_tick, sub_wsp_info, sub_wsp_last_error, sub_wsp_open_bytes,
    sub_wsp_open_bytes_ruzstd, sub_wsp_verify, sub_wsp_version, SubWspAtlasBuffer,
    SubWspAtlasGaussian, SubWspAtlasInfo, SubWspAtlasLodInfo, SubWspAtlasOptions, SubWspEntryInfo,
    SubWspStreamInfo, SUB_WSP_ATLAS_CODEC_RANS, SUB_WSP_ATLAS_CODEC_ZSTD,
    SUB_WSP_ATLAS_FLAG_COMPACT_ROT_8BIT, SUB_WSP_ATLAS_FLAG_HAS_SH1,
    SUB_WSP_ATLAS_FLAG_RANS_PLANES, SUB_WSP_ATLAS_FLAG_ZSTD_PLANES, SUB_WSP_ERR_BUFFER_TOO_SMALL,
    SUB_WSP_ERR_CODEC, SUB_WSP_ERR_INVALID_ARG, SUB_WSP_ERR_NULL_POINTER, SUB_WSP_OK,
};
use sub_windsplat_core::atlas::{
    generate_synthetic_canopy_asset, quaternion_dot_abs, quaternion_to_rotation_matrix,
    rotation_matrix_det,
};
use sub_windsplat_core::{encode, Drawing, Options, Timing};

fn last_error_str() -> String {
    let ptr = sub_wsp_last_error();
    assert!(!ptr.is_null());
    // SAFETY: `sub_wsp_last_error` always returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn make_sample_stream() -> (Vec<u8>, Vec<Vec<u8>>) {
    let opts = Options {
        stride: 32,
        fps_num: 24,
        fps_den: 1,
        width: 128,
        height: 128,
        group: 4,
        level: 3,
        ..Options::default()
    };

    let mut frames = Vec::new();
    for f in 0u32..3 {
        let mut records = vec![0u8; 32 * 64];
        for (i, byte) in records.iter_mut().enumerate() {
            *byte = ((i as u32).wrapping_mul(31).wrapping_add(f * 17) & 0xff) as u8;
        }
        frames.push(records);
    }

    let mut out = Cursor::new(Vec::new());
    encode(&mut out, &opts, frames.len() as u32, |k| {
        Ok(Drawing {
            timing: Timing {
                frame: k * 2,
                hold: 2,
                lens: [1.0, 2.0, 3.0, 4.0],
            },
            records: frames[k as usize].clone(),
            cut: k == 0,
        })
    })
    .expect("encode sample stream");

    (out.into_inner(), frames)
}

#[test]
fn ffi_version_and_null_safety() {
    let ver = unsafe { CStr::from_ptr(sub_wsp_version()) }
        .to_str()
        .expect("utf-8 version");
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    unsafe {
        // Closing NULL is a safe no-op.
        sub_wsp_close(ptr::null_mut());

        // Null / empty open fails cleanly with thread-local error.
        assert!(sub_wsp_open_bytes(ptr::null(), 10).is_null());
        let err = last_error_str();
        assert!(!err.is_empty());

        // sub_wsp_version and sub_wsp_close preserve last_error.
        let _ = sub_wsp_version();
        sub_wsp_close(ptr::null_mut());
        assert_eq!(last_error_str(), err);

        let dummy = [0u8; 8];
        assert!(sub_wsp_open_bytes(dummy.as_ptr(), 0).is_null());
        assert!(!last_error_str().is_empty());

        // Corrupt stream fails cleanly.
        assert!(sub_wsp_open_bytes(dummy.as_ptr(), dummy.len()).is_null());
        assert!(!last_error_str().is_empty());

        // Null decoder pointers return SUB_WSP_ERR_NULL_POINTER.
        let mut info = SubWspStreamInfo::default();
        let mut entry = SubWspEntryInfo::default();
        let mut idx = 0u32;
        let mut len = 0usize;
        assert_eq!(
            sub_wsp_info(ptr::null(), &mut info),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_entry_info(ptr::null(), 0, &mut entry),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_find_tick(ptr::null(), 0, &mut idx),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_decode(ptr::null_mut(), 0, ptr::null_mut(), 0, &mut len),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(sub_wsp_verify(ptr::null_mut()), SUB_WSP_ERR_NULL_POINTER);
    }
}

#[test]
fn ffi_roundtrip_zstd_and_ruzstd() {
    let (stream, frames) = make_sample_stream();

    unsafe {
        let dec_zstd = sub_wsp_open_bytes(stream.as_ptr(), stream.len());
        assert!(!dec_zstd.is_null(), "open failed: {}", last_error_str());
        assert_eq!(last_error_str(), "");

        let mut info = SubWspStreamInfo::default();
        assert_eq!(sub_wsp_info(dec_zstd, &mut info), SUB_WSP_OK);
        assert_eq!(info.format_version, 2);
        assert_eq!(info.drawing_count, 3);
        assert_eq!(info.stride, 32);
        assert_eq!(info.width, 128);
        assert_eq!(info.height, 128);
        assert_eq!(info.fps_num, 24);
        assert_eq!(info.fps_den, 1);
        assert_eq!(info.max_frame_bytes, 32 * 64);
        assert_eq!(info.total_raw_bytes, 3 * 32 * 64);

        // Out-of-bounds index check.
        let mut entry = SubWspEntryInfo::default();
        assert_eq!(
            sub_wsp_entry_info(dec_zstd, 99, &mut entry),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert!(!last_error_str().is_empty());

        // Timeline tick lookup.
        let mut tick_idx = 999u32;
        assert_eq!(sub_wsp_find_tick(dec_zstd, 3, &mut tick_idx), SUB_WSP_OK);
        assert_eq!(tick_idx, 1);
        assert_eq!(
            sub_wsp_find_tick(dec_zstd, 99, &mut tick_idx),
            SUB_WSP_ERR_INVALID_ARG
        );

        // Size query via NULL out_buf / 0 cap returns SUB_WSP_ERR_BUFFER_TOO_SMALL + exact length.
        let mut needed = 0usize;
        assert_eq!(
            sub_wsp_decode(dec_zstd, 0, ptr::null_mut(), 0, &mut needed),
            SUB_WSP_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(needed, frames[0].len());

        // Null buffer with non-zero cap is rejected.
        assert_eq!(
            sub_wsp_decode(dec_zstd, 0, ptr::null_mut(), 16, &mut needed),
            SUB_WSP_ERR_NULL_POINTER
        );

        // Overlapping out_buf and out_len is rejected with SUB_WSP_ERR_INVALID_ARG.
        let mut overlap = vec![0usize; frames[0].len().div_ceil(std::mem::size_of::<usize>())];
        let overlap_bytes = overlap.len() * std::mem::size_of::<usize>();
        assert_eq!(
            sub_wsp_decode(
                dec_zstd,
                0,
                overlap.as_mut_ptr().cast::<u8>(),
                overlap_bytes,
                overlap.as_mut_ptr(),
            ),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert!(last_error_str().contains("overlap"));

        assert_eq!(sub_wsp_verify(dec_zstd), SUB_WSP_OK);

        // Decode all frames and verify byte-exact equality.
        for (i, expected) in frames.iter().enumerate() {
            assert_eq!(
                sub_wsp_entry_info(dec_zstd, i as u32, &mut entry),
                SUB_WSP_OK
            );
            assert_eq!(entry.decoded_bytes as usize, expected.len());
            assert_eq!(entry.frame, (i as u32) * 2);
            assert_eq!(entry.hold, 2);

            let mut buf = vec![0u8; expected.len()];
            let mut out_len = 0usize;
            assert_eq!(
                sub_wsp_decode(
                    dec_zstd,
                    i as u32,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len
                ),
                SUB_WSP_OK
            );
            assert_eq!(out_len, expected.len());
            assert_eq!(&buf, expected);
        }
        sub_wsp_close(dec_zstd);

        // Verify pure-Rust ruzstd backend parity.
        #[cfg(feature = "ruzstd")]
        {
            let dec_ru = sub_wsp_open_bytes_ruzstd(stream.as_ptr(), stream.len());
            assert!(
                !dec_ru.is_null(),
                "ruzstd open failed: {}",
                last_error_str()
            );
            assert_eq!(sub_wsp_verify(dec_ru), SUB_WSP_OK);
            for (i, expected) in frames.iter().enumerate() {
                let mut buf = vec![0u8; expected.len()];
                let mut out_len = 0usize;
                assert_eq!(
                    sub_wsp_decode(dec_ru, i as u32, buf.as_mut_ptr(), buf.len(), &mut out_len),
                    SUB_WSP_OK
                );
                assert_eq!(out_len, expected.len());
                assert_eq!(&buf, expected);
            }
            sub_wsp_close(dec_ru);
        }
    }
}

#[test]
fn ffi_atlas_null_safety_and_errors() {
    unsafe {
        sub_wsp_atlas_free(ptr::null_mut());
        sub_wsp_atlas_options_default(ptr::null_mut());

        let mut info = SubWspAtlasInfo::default();
        assert_eq!(
            sub_wsp_atlas_info(ptr::null(), 16, &mut info),
            SUB_WSP_ERR_NULL_POINTER
        );
        let err = last_error_str();
        assert!(!err.is_empty());

        // sub_wsp_atlas_free and sub_wsp_atlas_options_default preserve last_error.
        sub_wsp_atlas_free(ptr::null_mut());
        let mut opts = SubWspAtlasOptions::default();
        sub_wsp_atlas_options_default(&mut opts);
        assert_eq!(last_error_str(), err);

        let garbage = [0xAAu8; 72];
        assert_eq!(
            sub_wsp_atlas_info(garbage.as_ptr(), garbage.len(), &mut info),
            SUB_WSP_ERR_CODEC
        );
        assert_eq!(
            sub_wsp_atlas_info(garbage.as_ptr(), 0, &mut info),
            SUB_WSP_ERR_INVALID_ARG
        );

        let mut buf = SubWspAtlasBuffer {
            data: ptr::dangling_mut::<u8>(),
            len: 42,
            _capacity: 64,
        };
        assert_eq!(
            sub_wsp_atlas_encode(ptr::null(), 4, ptr::null(), &mut buf),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert!(buf.data.is_null());
        assert_eq!(buf.len, 0);
        assert_eq!(buf._capacity, 0);

        let sample = SubWspAtlasGaussian::default();
        buf.len = 99;
        assert_eq!(
            sub_wsp_atlas_encode(&sample, 0, ptr::null(), &mut buf),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert!(buf.data.is_null());
        assert_eq!(buf.len, 0);

        // Overlapping `data` and `out_info` in sub_wsp_atlas_info must reject cleanly.
        let mut overlap_info = SubWspAtlasInfo::default();
        assert_eq!(
            sub_wsp_atlas_info(
                (&overlap_info as *const SubWspAtlasInfo).cast::<u8>(),
                std::mem::size_of::<SubWspAtlasInfo>(),
                &mut overlap_info,
            ),
            SUB_WSP_ERR_INVALID_ARG
        );

        // Overlapping `splats` / `out_buf` or `options` / `out_buf` must reject cleanly without
        // clobbering caller input memory.
        let mut overlap_splat = SubWspAtlasGaussian {
            pos: [1.25, -2.5, 3.75],
            opacity: 1.5,
            ..SubWspAtlasGaussian::default()
        };
        let saved_splat = overlap_splat;
        assert_eq!(
            sub_wsp_atlas_encode(
                &overlap_splat,
                1,
                ptr::null(),
                (&mut overlap_splat as *mut SubWspAtlasGaussian).cast::<SubWspAtlasBuffer>(),
            ),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert_eq!(overlap_splat, saved_splat);

        let mut overlap_opts = SubWspAtlasOptions::default();
        sub_wsp_atlas_options_default(&mut overlap_opts);
        let saved_opts = overlap_opts;
        assert_eq!(
            sub_wsp_atlas_encode(
                &sample,
                1,
                &overlap_opts,
                (&mut overlap_opts as *mut SubWspAtlasOptions).cast::<SubWspAtlasBuffer>(),
            ),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert_eq!(overlap_opts, saved_opts);

        let mut out_count = 0usize;
        assert_eq!(
            sub_wsp_atlas_decode(ptr::null(), 16, ptr::null_mut(), 0, &mut out_count),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_atlas_decode(
                garbage.as_ptr(),
                garbage.len(),
                ptr::null_mut(),
                4,
                &mut out_count
            ),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_atlas_decode(
                garbage.as_ptr(),
                garbage.len(),
                ptr::null_mut(),
                0,
                &mut out_count
            ),
            SUB_WSP_ERR_CODEC
        );
    }
}

#[test]
fn ffi_atlas_roundtrip_zstd_ruzstd_and_rans() {
    let cloud = generate_synthetic_canopy_asset(256, 0xCAFE_0001, true);
    let c_splats: Vec<SubWspAtlasGaussian> = cloud.iter().map(SubWspAtlasGaussian::from).collect();

    unsafe {
        // 1. Default Zstd + SH1 + full 32-bit rotation roundtrip.
        let mut opts = SubWspAtlasOptions::default();
        sub_wsp_atlas_options_default(&mut opts);
        opts.retention_ratio = 0.5;
        opts.include_sh1 = 1;
        opts.plane_codec = SUB_WSP_ATLAS_CODEC_ZSTD;

        let mut encoded = SubWspAtlasBuffer::default();
        assert_eq!(
            sub_wsp_atlas_encode(c_splats.as_ptr(), c_splats.len(), &opts, &mut encoded),
            SUB_WSP_OK,
            "atlas encode failed: {}",
            last_error_str()
        );
        assert!(!encoded.data.is_null());
        assert!(encoded.len > 72);

        let mut info = SubWspAtlasInfo::default();
        assert_eq!(
            sub_wsp_atlas_info(encoded.data, encoded.len, &mut info),
            SUB_WSP_OK
        );
        assert_eq!(info.version, 1);
        assert_eq!(info.splat_count, 128);
        assert_eq!(info.pos_bits, 16);
        assert_ne!(info.flags & SUB_WSP_ATLAS_FLAG_HAS_SH1, 0);
        assert_ne!(info.flags & SUB_WSP_ATLAS_FLAG_ZSTD_PLANES, 0);
        assert_eq!(info.plane_count, 26);
        assert_eq!(info.encoded_bytes as usize, encoded.len);

        // Size query via NULL output returns SUB_WSP_ERR_BUFFER_TOO_SMALL + exact count.
        let mut needed = 0usize;
        assert_eq!(
            sub_wsp_atlas_decode(encoded.data, encoded.len, ptr::null_mut(), 0, &mut needed),
            SUB_WSP_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(needed, 128);

        let mut decoded_zstd = vec![SubWspAtlasGaussian::default(); needed];
        let mut got_zstd = 0usize;
        assert_eq!(
            sub_wsp_atlas_decode(
                encoded.data,
                encoded.len,
                decoded_zstd.as_mut_ptr(),
                decoded_zstd.len(),
                &mut got_zstd,
            ),
            SUB_WSP_OK,
            "atlas decode failed: {}",
            last_error_str()
        );
        assert_eq!(got_zstd, 128);

        // Verify orientation handedness det(R) == +1 and SH1 presence.
        for g in &decoded_zstd {
            assert_eq!(g.has_sh1, 1);
            let det = rotation_matrix_det(&quaternion_to_rotation_matrix(g.rot));
            assert!((det - 1.0).abs() < 1e-3, "expected det(R)=+1, got {det}");
        }

        // Cross-check bit-exact parity with pure-Rust ruzstd decoder.
        #[cfg(feature = "ruzstd")]
        {
            let mut decoded_ru = vec![SubWspAtlasGaussian::default(); needed];
            let mut got_ru = 0usize;
            assert_eq!(
                sub_wsp_atlas_decode_ruzstd(
                    encoded.data,
                    encoded.len,
                    decoded_ru.as_mut_ptr(),
                    decoded_ru.len(),
                    &mut got_ru,
                ),
                SUB_WSP_OK,
                "atlas ruzstd decode failed: {}",
                last_error_str()
            );
            assert_eq!(got_ru, got_zstd);
            assert_eq!(decoded_ru, decoded_zstd);
        }

        sub_wsp_atlas_free(&mut encoded);
        assert!(encoded.data.is_null());
        assert_eq!(encoded.len, 0);
        // Double free on zeroed buffer is a safe no-op.
        sub_wsp_atlas_free(&mut encoded);

        // 2. Compact 24-bit rotation + rANS planes + no pruning on asymmetric landmarks.
        let mut rans_opts = SubWspAtlasOptions::default();
        sub_wsp_atlas_options_default(&mut rans_opts);
        rans_opts.retention_ratio = 1.0;
        rans_opts.compact_rot = 1;
        rans_opts.include_sh1 = 0;
        rans_opts.plane_codec = SUB_WSP_ATLAS_CODEC_RANS;

        let landmarks = [
            SubWspAtlasGaussian {
                pos: [2.0, 0.0, 0.0],
                scale: [-3.0, -4.0, -2.5],
                rot: [0.9238795, 0.3826834, 0.0, 0.0],
                opacity: 2.0,
                sh_dc: [0.8, 0.1, 0.1],
                ..SubWspAtlasGaussian::default()
            },
            SubWspAtlasGaussian {
                pos: [0.0, 3.0, 0.0],
                scale: [-2.5, -3.5, -4.0],
                rot: [
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                ],
                opacity: 1.0,
                sh_dc: [0.1, 0.8, 0.2],
                ..SubWspAtlasGaussian::default()
            },
            SubWspAtlasGaussian {
                pos: [0.0, 0.0, 4.0],
                scale: [-4.0, -2.2, -3.0],
                rot: [0.5, 0.0, 0.0, 0.8660254],
                opacity: 0.5,
                sh_dc: [0.2, 0.2, 0.9],
                ..SubWspAtlasGaussian::default()
            },
        ];

        let mut rans_buf = SubWspAtlasBuffer::default();
        assert_eq!(
            sub_wsp_atlas_encode(
                landmarks.as_ptr(),
                landmarks.len(),
                &rans_opts,
                &mut rans_buf
            ),
            SUB_WSP_OK
        );
        let mut rans_info = SubWspAtlasInfo::default();
        assert_eq!(
            sub_wsp_atlas_info(rans_buf.data, rans_buf.len, &mut rans_info),
            SUB_WSP_OK
        );
        assert_ne!(rans_info.flags & SUB_WSP_ATLAS_FLAG_RANS_PLANES, 0);
        assert_ne!(rans_info.flags & SUB_WSP_ATLAS_FLAG_COMPACT_ROT_8BIT, 0);
        assert_eq!(rans_info.splat_count, 3);

        let mut out_lm = vec![SubWspAtlasGaussian::default(); 3];
        let mut out_lm_n = 0usize;
        assert_eq!(
            sub_wsp_atlas_decode(
                rans_buf.data,
                rans_buf.len,
                out_lm.as_mut_ptr(),
                out_lm.len(),
                &mut out_lm_n,
            ),
            SUB_WSP_OK
        );
        assert_eq!(out_lm_n, 3);
        for lm in &landmarks {
            let matched = out_lm
                .iter()
                .find(|d| {
                    (d.pos[0] - lm.pos[0]).abs() < 1e-3
                        && (d.pos[1] - lm.pos[1]).abs() < 1e-3
                        && (d.pos[2] - lm.pos[2]).abs() < 1e-3
                })
                .expect("landmark must be preserved after AtlasLC roundtrip");
            assert!(quaternion_dot_abs(lm.rot, matched.rot) >= 0.99);
            let det = rotation_matrix_det(&quaternion_to_rotation_matrix(matched.rot));
            assert!((det - 1.0).abs() < 1e-3);
        }
        sub_wsp_atlas_free(&mut rans_buf);
    }
}

#[test]
fn ffi_atlas_lod_roundtrip_and_safety() {
    let cloud = generate_synthetic_canopy_asset(512, 0x10D0_0001, false);
    let c_splats: Vec<SubWspAtlasGaussian> = cloud.iter().map(SubWspAtlasGaussian::from).collect();

    unsafe {
        // Null / invalid / overlap checks.
        let mut buf = SubWspAtlasBuffer::default();
        assert_eq!(
            sub_wsp_atlas_lod_encode(ptr::null(), 8, ptr::null(), ptr::null(), 0, &mut buf),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_atlas_lod_encode(c_splats.as_ptr(), 8, ptr::null(), ptr::null(), 2, &mut buf),
            SUB_WSP_ERR_NULL_POINTER
        );
        let fracs = [0.2f32, 0.3, 0.5];
        assert_eq!(
            sub_wsp_atlas_lod_encode(
                c_splats.as_ptr(),
                8,
                ptr::null(),
                fracs.as_ptr(),
                9,
                &mut buf
            ),
            SUB_WSP_ERR_INVALID_ARG
        );

        let mut overlap_splat = c_splats[0];
        let saved_splat = overlap_splat;
        assert_eq!(
            sub_wsp_atlas_lod_encode(
                &overlap_splat,
                1,
                ptr::null(),
                ptr::null(),
                0,
                (&mut overlap_splat as *mut SubWspAtlasGaussian).cast::<SubWspAtlasBuffer>(),
            ),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert_eq!(overlap_splat, saved_splat);

        let mut lod_info = SubWspAtlasLodInfo::default();
        assert_eq!(
            sub_wsp_atlas_lod_info(ptr::null(), 32, &mut lod_info),
            SUB_WSP_ERR_NULL_POINTER
        );
        let bad = [0x55u8; 64];
        assert_eq!(
            sub_wsp_atlas_lod_info(bad.as_ptr(), bad.len(), &mut lod_info),
            SUB_WSP_ERR_CODEC
        );

        // 3-layer Zstd WSAP encode -> info -> zero-copy extract -> decode + ruzstd parity.
        let mut opts = SubWspAtlasOptions::default();
        sub_wsp_atlas_options_default(&mut opts);
        opts.retention_ratio = 0.5;
        opts.plane_codec = SUB_WSP_ATLAS_CODEC_ZSTD;

        assert_eq!(
            sub_wsp_atlas_lod_encode(
                c_splats.as_ptr(),
                c_splats.len(),
                &opts,
                fracs.as_ptr(),
                fracs.len(),
                &mut buf,
            ),
            SUB_WSP_OK,
            "lod encode failed: {}",
            last_error_str()
        );
        assert!(!buf.data.is_null());
        assert!(buf.len > 32);

        assert_eq!(
            sub_wsp_atlas_lod_info(buf.data, buf.len, &mut lod_info),
            SUB_WSP_OK
        );
        assert_eq!(lod_info.version, 1);
        assert_eq!(lod_info.layer_count, 3);
        assert_eq!(lod_info.total_splat_count, 256);
        assert_eq!(lod_info.total_bytes as usize, buf.len);

        let mut total_decoded = 0usize;
        for layer in 0u32..3 {
            let mut layer_ptr: *const u8 = ptr::null();
            let mut layer_len: usize = 0;
            assert_eq!(
                sub_wsp_atlas_lod_extract_layer(
                    buf.data,
                    buf.len,
                    layer,
                    &mut layer_ptr,
                    &mut layer_len,
                ),
                SUB_WSP_OK
            );
            assert_eq!(layer_len, lod_info.layers[layer as usize].byte_len as usize);

            let mut ainfo = SubWspAtlasInfo::default();
            assert_eq!(
                sub_wsp_atlas_info(layer_ptr, layer_len, &mut ainfo),
                SUB_WSP_OK
            );
            assert_eq!(
                ainfo.splat_count,
                lod_info.layers[layer as usize].splat_count
            );

            let n = ainfo.splat_count as usize;
            let mut out_z = vec![SubWspAtlasGaussian::default(); n];
            let mut got_z = 0usize;
            assert_eq!(
                sub_wsp_atlas_decode(layer_ptr, layer_len, out_z.as_mut_ptr(), n, &mut got_z),
                SUB_WSP_OK
            );
            assert_eq!(got_z, n);

            #[cfg(feature = "ruzstd")]
            {
                let mut out_r = vec![SubWspAtlasGaussian::default(); n];
                let mut got_r = 0usize;
                assert_eq!(
                    sub_wsp_atlas_decode_ruzstd(
                        layer_ptr,
                        layer_len,
                        out_r.as_mut_ptr(),
                        n,
                        &mut got_r,
                    ),
                    SUB_WSP_OK
                );
                assert_eq!(got_r, n);
                assert_eq!(out_z, out_r);
            }
            total_decoded += got_z;
        }
        assert_eq!(total_decoded, lod_info.total_splat_count as usize);

        // Out-of-range layer index fails cleanly.
        let mut bad_ptr: *const u8 = ptr::null();
        let mut bad_len: usize = 0;
        assert_eq!(
            sub_wsp_atlas_lod_extract_layer(buf.data, buf.len, 3, &mut bad_ptr, &mut bad_len),
            SUB_WSP_ERR_CODEC
        );

        sub_wsp_atlas_free(&mut buf);
        assert!(buf.data.is_null());
    }
}
