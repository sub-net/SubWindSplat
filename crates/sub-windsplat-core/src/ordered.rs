use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::wire::{put_u32, read_u32, set_u32};

/// WSP2 Transform 0: 32-bit word-plane bit-exact trial for the first 6 words of 32B records.
fn word_trial<E: FrameEncoder>(
    input: &[u8],
    base: &[u8],
    mut choice: Vec<u8>,
    mut word_planes: Vec<u8>,
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    let n = input.len() / 32;
    word_planes.resize(4 * n, 0);
    let mut values = vec![0u32; n];
    let mut modes = 0u32;

    for k in 0..6usize {
        let start = 8 + n * 4 * k;
        let first = read_u32(input, 4 * k);
        let mut j = 1usize;
        while j < n && read_u32(input, j * 32 + 4 * k) == first {
            j += 1;
        }
        if j == n {
            continue;
        }
        let mut best = z.price(&choice[start..start + n * 4], 1)?;
        let mut selected = 0u32;
        let max_m = if base.is_empty() { 4u32 } else { 8u32 };
        for m in 1..max_m {
            // The first three trials are successive differences of the input.
            // Restart with the temporal residual for mode 4, then difference it
            // in place for modes 5..7 instead of gathering the records again.
            if m == 1 || m == 4 {
                for (i, dst) in values.iter_mut().enumerate() {
                    let at = i * 32 + k * 4;
                    *dst = read_u32(input, at);
                    if m == 4 && at < base.len() {
                        *dst = dst.wrapping_sub(read_u32(base, at));
                    }
                }
            }
            if m != 4 {
                let mut last = 0;
                for v in &mut values {
                    let cur = *v;
                    *v = cur.wrapping_sub(last);
                    last = cur;
                }
            }
            let (a, rest) = word_planes.split_at_mut(n);
            let (b, rest) = rest.split_at_mut(n);
            let (c, d) = rest.split_at_mut(n);
            for (i, &v) in values.iter().enumerate() {
                [a[i], b[i], c[i], d[i]] = v.to_le_bytes();
            }
            let price = z.price(&word_planes, 1)?;
            if price < best {
                best = price;
                selected = m;
                choice[start..start + word_planes.len()].copy_from_slice(&word_planes);
            }
        }
        if selected != 0 {
            let keep = !(15u32 << (k * 4));
            let p_mask = read_u32(&choice, 0) & keep;
            let t_mask =
                (read_u32(&choice, 4) & keep) | if (selected & 4) != 0 { !keep } else { 0 };
            set_u32(&mut choice, 0, p_mask);
            set_u32(&mut choice, 4, t_mask);
            modes |= selected << (k * 4);
        }
    }

    if modes == 0 || (!base.is_empty() && read_u32(&choice, 4) == 0) {
        return Ok(Vec::new());
    }
    put_u32(&mut choice, modes);
    z.compress(&choice, level)
}

/// WSP2 Transform 0 encoder: byte-plane shuffle/delta + optional 32-bit word predictor.
pub fn encode_ordered<E: FrameEncoder>(
    input: &[u8],
    base: &[u8],
    w: usize,
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    check(w == 16 || w == 32, "Record width")?;
    check(input.len().is_multiple_of(w), "Invalid ordered input")?;
    check(
        base.is_empty() || base.len().is_multiple_of(4),
        "Invalid ordered base",
    )?;
    let n = input.len() / w;
    // Keyframes never price temporal candidates. Share a single workspace
    // across lanes and only allocate the extra two planes for delta trials.
    let mut scratch = vec![0u8; n * if base.is_empty() { 2 } else { 4 }];
    let (a, rest) = scratch.split_at_mut(n);
    let (b, rest) = rest.split_at_mut(n);
    let (c, d) = rest.split_at_mut(rest.len() / 2);
    let try_words = w == 32 && n >= 32 && level >= 3;
    let mut buf = Vec::with_capacity(8 + input.len() + 4 * usize::from(try_words));
    buf.resize(8 + input.len(), 0);
    let mut predict = 0u32;
    let mut temporal = 0u32;

    for l in 0..w {
        let mut last = 0u8;
        for (i, record) in input.chunks_exact(w).enumerate() {
            let cur = record[l];
            a[i] = cur;
            b[i] = cur.wrapping_sub(last);
            last = cur;
        }
        let mut prev = 0u8;
        for (i, (ct, dt)) in c.iter_mut().zip(d.iter_mut()).enumerate() {
            let diff = a[i].wrapping_sub(base.get(i * w + l).copied().unwrap_or(0));
            *ct = diff;
            *dt = diff.wrapping_sub(prev);
            prev = diff;
        }
        let candidates: [&[u8]; 4] = [a, b, c, d];
        let mut best = 0usize;
        let mut cost = n + 1000;
        let limit = if base.is_empty() { 2 } else { 4 };
        for (k, cand) in candidates.iter().enumerate().take(limit) {
            let size = z.price(cand, 1)?;
            if size < cost {
                best = k;
                cost = size;
            }
        }
        if (best & 1) != 0 {
            predict |= 1u32 << l;
        }
        if (best & 2) != 0 {
            temporal |= 1u32 << l;
        }
        buf[8 + l * n..8 + (l + 1) * n].copy_from_slice(candidates[best]);
    }
    set_u32(&mut buf, 0, predict);
    set_u32(&mut buf, 4, temporal);
    let plain = if !base.is_empty() && temporal == 0 {
        Vec::new()
    } else {
        z.compress(&buf, level)?
    };
    if try_words {
        let alt = word_trial(input, base, buf, scratch, z, level)?;
        if !alt.is_empty() && (plain.is_empty() || alt.len() < plain.len()) {
            return Ok(alt);
        }
    }
    Ok(plain)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_scalar_range(
    planes: &[u8],
    base: &[u8],
    out: &mut [u8],
    w: usize,
    n: usize,
    predict: u32,
    temporal_eff: u32,
    modes: u32,
    word_lane_mask: u32,
    carry: &mut [u8; 32],
    word_last: &mut [[u32; 3]; 6],
    start: usize,
    stop: usize,
) {
    if start >= stop {
        return;
    }
    for l in 0..w {
        if ((word_lane_mask >> l) & 1) != 0 {
            continue;
        }
        let diff = ((predict >> l) & 1) != 0;
        let is_ref = ((temporal_eff >> l) & 1) != 0;
        let mut val = carry[l];
        let plane = &planes[l * n + start..l * n + stop];
        let mut j = start * w + l;
        for &byte in plane {
            val = byte.wrapping_add(if diff { val } else { 0 });
            let base_byte = if is_ref && j < base.len() { base[j] } else { 0 };
            out[j] = val.wrapping_add(base_byte);
            j += w;
        }
        carry[l] = val;
    }
    if modes != 0 {
        for (g, last) in word_last.iter_mut().enumerate() {
            let mode = (modes >> (g * 4)) & 7;
            if mode == 0 {
                continue;
            }
            let l = g * 4;
            let order = (mode & 3) as usize;
            let use_base = (mode & 4) != 0;
            let p_base = n * l;
            let mut j = start * w + l;
            for i in start..stop {
                let mut v = u32::from(planes[p_base + i])
                    | (u32::from(planes[p_base + i + n]) << 8)
                    | (u32::from(planes[p_base + i + 2 * n]) << 16)
                    | (u32::from(planes[p_base + i + 3 * n]) << 24);
                for b in (0..order).rev() {
                    v = v.wrapping_add(last[b]);
                    last[b] = v;
                }
                if use_base && j < base.len() {
                    v = v.wrapping_add(read_u32(base, j));
                }
                set_u32(out, j, v);
                j += w;
            }
        }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(feature = "std", target_feature = "avx2", target_feature = "sse2")
))]
mod simd_x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn prefix_sum_32_local(mut v: __m256i) -> __m256i {
        // Wrapping byte prefix sum within each 128-bit half (starting from 0;
        // cross-block carry is applied post-transpose in vector registers).
        v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));
        // Propagate low-128 byte 15 into all 16 bytes of high-128.
        let lo_last = _mm256_shuffle_epi8(v, _mm256_set1_epi8(15));
        let cross = _mm256_permute2x128_si256::<0x08>(lo_last, lo_last);
        _mm256_add_epi8(v, cross)
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn psum4_u32_256(mut v: __m256i) -> __m256i {
        v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
        v
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn prefix_sum_u32_32(
        v0: &mut __m256i,
        v1: &mut __m256i,
        v2: &mut __m256i,
        v3: &mut __m256i,
        carry: &mut u32,
    ) {
        let p0 = psum4_u32_256(*v0);
        let p1 = psum4_u32_256(*v1);
        let p2 = psum4_u32_256(*v2);
        let p3 = psum4_u32_256(*v3);
        let t0 = _mm256_shuffle_epi32::<0xFF>(p0);
        let t1 = _mm256_shuffle_epi32::<0xFF>(p1);
        let t2 = _mm256_shuffle_epi32::<0xFF>(p2);
        let t3 = _mm256_shuffle_epi32::<0xFF>(p3);
        let s01 = _mm256_add_epi32(t0, t1);
        let s012 = _mm256_add_epi32(s01, t2);
        let s0123 = _mm256_add_epi32(s012, t3);
        let c_in = _mm256_set1_epi32(*carry as i32);
        let cross = _mm256_permute2x128_si256::<0x08>(s0123, s0123);
        let c_base = _mm256_add_epi32(c_in, cross);
        *v0 = _mm256_add_epi32(p0, c_base);
        *v1 = _mm256_add_epi32(p1, _mm256_add_epi32(c_base, t0));
        *v2 = _mm256_add_epi32(p2, _mm256_add_epi32(c_base, s01));
        *v3 = _mm256_add_epi32(p3, _mm256_add_epi32(c_base, s012));
        let hi = _mm256_extracti128_si256::<1>(*v3);
        *carry = _mm_extract_epi32::<3>(hi) as u32;
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_half_32(
        p_ptr: *const u8,
        n: usize,
        i: usize,
        lane_off: usize,
        predict_half: u32,
        modes_half: u32,
        word_last: &mut [[u32; 3]],
    ) -> [__m256i; 16] {
        let mut b = [_mm256_setzero_si256(); 16];
        // Fixed groups let LLVM keep the transpose intermediates in registers
        // and branch on constant bits of the predictor masks.
        let mut group = |g: usize| {
            let l0 = lane_off + g * 4;
            let mut r0 = _mm256_loadu_si256(p_ptr.add(l0 * n + i).cast::<__m256i>());
            let mut r1 = _mm256_loadu_si256(p_ptr.add((l0 + 1) * n + i).cast::<__m256i>());
            let mut r2 = _mm256_loadu_si256(p_ptr.add((l0 + 2) * n + i).cast::<__m256i>());
            let mut r3 = _mm256_loadu_si256(p_ptr.add((l0 + 3) * n + i).cast::<__m256i>());
            let g_pred = (predict_half >> (g * 4)) & 15;
            if g_pred != 0 {
                if (g_pred & 1) != 0 {
                    r0 = prefix_sum_32_local(r0);
                }
                if (g_pred & 2) != 0 {
                    r1 = prefix_sum_32_local(r1);
                }
                if (g_pred & 4) != 0 {
                    r2 = prefix_sum_32_local(r2);
                }
                if (g_pred & 8) != 0 {
                    r3 = prefix_sum_32_local(r3);
                }
            }
            let a0 = _mm256_unpacklo_epi8(r0, r1);
            let a1 = _mm256_unpacklo_epi8(r2, r3);
            let a2 = _mm256_unpackhi_epi8(r0, r1);
            let a3 = _mm256_unpackhi_epi8(r2, r3);
            let mut v0 = _mm256_unpacklo_epi16(a0, a1);
            let mut v1 = _mm256_unpackhi_epi16(a0, a1);
            let mut v2 = _mm256_unpacklo_epi16(a2, a3);
            let mut v3 = _mm256_unpackhi_epi16(a2, a3);
            let order = ((modes_half >> (g * 4)) & 3) as usize;
            if order != 0 {
                let last = &mut word_last[g];
                for stage in (0..order).rev() {
                    prefix_sum_u32_32(&mut v0, &mut v1, &mut v2, &mut v3, &mut last[stage]);
                }
            }
            b[g] = v0;
            b[4 + g] = v1;
            b[8 + g] = v2;
            b[12 + g] = v3;
        };
        group(0);
        group(1);
        group(2);
        group(3);
        let mut c = [_mm256_setzero_si256(); 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = _mm256_unpacklo_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = _mm256_unpackhi_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [_mm256_setzero_si256(); 16];
        for g in (0..16).step_by(2) {
            out[g] = _mm256_unpacklo_epi64(c[g], c[g + 1]);
            out[g + 1] = _mm256_unpackhi_epi64(c[g], c[g + 1]);
        }
        out
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_avx2<const PLAIN_LO: bool, const PLAIN_HI: bool>(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal_eff: u32,
        modes: u32,
        word_base_mask: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        word_last: &mut [[u32; 3]; 6],
        start: usize,
        stop: usize,
    ) -> usize {
        // A temporal-only word (mode 4) needs the 32-bit base add after the
        // transpose, but no running sum. Keep its word_base_mask intact.
        let lanes = (if PLAIN_LO { 0 } else { 0xffff }) | (if PLAIN_HI { 0 } else { 0xffff_0000 });
        let predict = predict & lanes;
        let modes = modes & lanes;
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut tmask_byte_arr = [0u8; 32];
        let mut tmask_word_arr = [0u8; 32];
        let mut pmask_arr = [0u8; 32];
        for l in 0..w {
            if ((temporal_eff >> l) & 1) != 0 {
                tmask_byte_arr[l] = 0xFF;
            }
            if ((word_base_mask >> l) & 1) != 0 {
                tmask_word_arr[l] = 0xFF;
            }
            if ((predict >> l) & 1) != 0 {
                pmask_arr[l] = 0xFF;
            }
        }

        let mut i = start;
        if w == 16 {
            let tmask = _mm_loadu_si128(tmask_byte_arr.as_ptr().cast::<__m128i>());
            let pmask = _mm_loadu_si128(pmask_arr.as_ptr().cast::<__m128i>());
            let mut cvec = _mm_and_si128(_mm_loadu_si128(carry.as_ptr().cast::<__m128i>()), pmask);
            let mut dummy_last = [[0u32; 3]; 4];
            let has_pred = predict != 0;
            while i + 32 <= stop {
                let tr = transpose_half_32(p_ptr, n, i, 0, predict, 0, &mut dummy_last);
                for (k, &v) in tr.iter().enumerate() {
                    let mut lo = _mm256_castsi256_si128(v);
                    let mut hi = _mm256_extracti128_si256::<1>(v);
                    if has_pred {
                        lo = _mm_add_epi8(lo, cvec);
                        hi = _mm_add_epi8(hi, cvec);
                    }
                    let off_lo = (i + k) * 16;
                    let off_hi = (i + 16 + k) * 16;
                    if k == 15 && has_pred {
                        cvec = _mm_and_si128(hi, pmask);
                    }
                    if has_base {
                        let blo = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off_lo).cast()), tmask);
                        let bhi = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off_hi).cast()), tmask);
                        lo = _mm_add_epi8(lo, blo);
                        hi = _mm_add_epi8(hi, bhi);
                    }
                    _mm_storeu_si128(o_ptr.add(off_lo).cast(), lo);
                    _mm_storeu_si128(o_ptr.add(off_hi).cast(), hi);
                }
                i += 32;
            }
            if has_pred {
                _mm_storeu_si128(carry.as_mut_ptr().cast::<__m128i>(), cvec);
            }
        } else {
            let tmask_byte = _mm256_loadu_si256(tmask_byte_arr.as_ptr().cast::<__m256i>());
            let tmask_word = _mm256_loadu_si256(tmask_word_arr.as_ptr().cast::<__m256i>());
            let pmask = _mm256_loadu_si256(pmask_arr.as_ptr().cast::<__m256i>());
            let mut cvec =
                _mm256_and_si256(_mm256_loadu_si256(carry.as_ptr().cast::<__m256i>()), pmask);
            let has_pred = predict != 0;
            let has_byte_base = has_base && temporal_eff != 0;
            let has_word_base = has_base && word_base_mask != 0;
            let modes_lo = modes & 0xFFFF;
            let modes_hi = modes >> 16;
            while i + 32 <= stop {
                let tr_lo = transpose_half_32(
                    p_ptr,
                    n,
                    i,
                    0,
                    predict & 0xFFFF,
                    modes_lo,
                    &mut word_last[0..4],
                );
                let tr_hi = transpose_half_32(
                    p_ptr,
                    n,
                    i,
                    16,
                    predict >> 16,
                    modes_hi,
                    &mut word_last[4..6],
                );
                for k in 0..16 {
                    let mut rec_a = _mm256_permute2x128_si256::<0x20>(tr_lo[k], tr_hi[k]);
                    let mut rec_b = _mm256_permute2x128_si256::<0x31>(tr_lo[k], tr_hi[k]);
                    if has_pred {
                        rec_a = _mm256_add_epi8(rec_a, cvec);
                        rec_b = _mm256_add_epi8(rec_b, cvec);
                        if k == 15 {
                            cvec = _mm256_and_si256(rec_b, pmask);
                        }
                    }
                    let off_a = (i + k) * 32;
                    let off_b = (i + 16 + k) * 32;
                    if has_byte_base || has_word_base {
                        let ba = _mm256_loadu_si256(b_ptr.add(off_a).cast());
                        let bb = _mm256_loadu_si256(b_ptr.add(off_b).cast());
                        if has_byte_base {
                            rec_a = _mm256_add_epi8(rec_a, _mm256_and_si256(ba, tmask_byte));
                            rec_b = _mm256_add_epi8(rec_b, _mm256_and_si256(bb, tmask_byte));
                        }
                        if has_word_base {
                            rec_a = _mm256_add_epi32(rec_a, _mm256_and_si256(ba, tmask_word));
                            rec_b = _mm256_add_epi32(rec_b, _mm256_and_si256(bb, tmask_word));
                        }
                    }
                    _mm256_storeu_si256(o_ptr.add(off_a).cast(), rec_a);
                    _mm256_storeu_si256(o_ptr.add(off_b).cast(), rec_b);
                }
                i += 32;
            }
            if has_pred {
                _mm256_storeu_si256(carry.as_mut_ptr().cast::<__m256i>(), cvec);
            }
        }
        i
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn prefix_sum_16_local(mut v: __m128i) -> __m128i {
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn psum4_u32_128(mut v: __m128i) -> __m128i {
        v = _mm_add_epi32(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi32(v, _mm_slli_si128::<8>(v));
        v
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn prefix_sum_u32_16(
        v0: &mut __m128i,
        v1: &mut __m128i,
        v2: &mut __m128i,
        v3: &mut __m128i,
        carry: &mut u32,
    ) {
        let p0 = psum4_u32_128(*v0);
        let p1 = psum4_u32_128(*v1);
        let p2 = psum4_u32_128(*v2);
        let p3 = psum4_u32_128(*v3);
        let t0 = _mm_shuffle_epi32::<0xFF>(p0);
        let t1 = _mm_shuffle_epi32::<0xFF>(p1);
        let t2 = _mm_shuffle_epi32::<0xFF>(p2);
        let s01 = _mm_add_epi32(t0, t1);
        let s012 = _mm_add_epi32(s01, t2);
        let c = _mm_set1_epi32(*carry as i32);
        *v0 = _mm_add_epi32(p0, c);
        *v1 = _mm_add_epi32(p1, _mm_add_epi32(c, t0));
        *v2 = _mm_add_epi32(p2, _mm_add_epi32(c, s01));
        *v3 = _mm_add_epi32(p3, _mm_add_epi32(c, s012));
        *carry = _mm_cvtsi128_si32(_mm_shuffle_epi32::<0xFF>(*v3)) as u32;
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn transpose_half_16(
        p_ptr: *const u8,
        n: usize,
        i: usize,
        lane_off: usize,
        predict_half: u32,
        modes_half: u32,
        word_last: &mut [[u32; 3]],
    ) -> [__m128i; 16] {
        let mut b = [_mm_setzero_si128(); 16];
        for g in 0..4usize {
            let l0 = lane_off + g * 4;
            let mut r0 = _mm_loadu_si128(p_ptr.add(l0 * n + i).cast::<__m128i>());
            let mut r1 = _mm_loadu_si128(p_ptr.add((l0 + 1) * n + i).cast::<__m128i>());
            let mut r2 = _mm_loadu_si128(p_ptr.add((l0 + 2) * n + i).cast::<__m128i>());
            let mut r3 = _mm_loadu_si128(p_ptr.add((l0 + 3) * n + i).cast::<__m128i>());
            let g_pred = (predict_half >> (g * 4)) & 15;
            if g_pred != 0 {
                if (g_pred & 1) != 0 {
                    r0 = prefix_sum_16_local(r0);
                }
                if (g_pred & 2) != 0 {
                    r1 = prefix_sum_16_local(r1);
                }
                if (g_pred & 4) != 0 {
                    r2 = prefix_sum_16_local(r2);
                }
                if (g_pred & 8) != 0 {
                    r3 = prefix_sum_16_local(r3);
                }
            }
            let a0 = _mm_unpacklo_epi8(r0, r1);
            let a1 = _mm_unpacklo_epi8(r2, r3);
            let a2 = _mm_unpackhi_epi8(r0, r1);
            let a3 = _mm_unpackhi_epi8(r2, r3);
            let mut v0 = _mm_unpacklo_epi16(a0, a1);
            let mut v1 = _mm_unpackhi_epi16(a0, a1);
            let mut v2 = _mm_unpacklo_epi16(a2, a3);
            let mut v3 = _mm_unpackhi_epi16(a2, a3);
            let mode = (modes_half >> (g * 4)) & 7;
            if mode != 0 {
                let order = (mode & 3) as usize;
                let last = &mut word_last[g];
                for stage in (0..order).rev() {
                    prefix_sum_u32_16(&mut v0, &mut v1, &mut v2, &mut v3, &mut last[stage]);
                }
            }
            b[g] = v0;
            b[4 + g] = v1;
            b[8 + g] = v2;
            b[12 + g] = v3;
        }
        let mut c = [_mm_setzero_si128(); 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = _mm_unpacklo_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = _mm_unpackhi_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [_mm_setzero_si128(); 16];
        for g in (0..16).step_by(2) {
            out[g] = _mm_unpacklo_epi64(c[g], c[g + 1]);
            out[g + 1] = _mm_unpackhi_epi64(c[g], c[g + 1]);
        }
        out
    }

    #[cfg(target_feature = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_sse2(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal_eff: u32,
        modes: u32,
        word_base_mask: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        word_last: &mut [[u32; 3]; 6],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut tmask_byte_arr = [0u8; 32];
        let mut tmask_word_arr = [0u8; 32];
        let mut pmask_arr = [0u8; 32];
        for l in 0..w {
            if ((temporal_eff >> l) & 1) != 0 {
                tmask_byte_arr[l] = 0xFF;
            }
            if ((word_base_mask >> l) & 1) != 0 {
                tmask_word_arr[l] = 0xFF;
            }
            if ((predict >> l) & 1) != 0 {
                pmask_arr[l] = 0xFF;
            }
        }
        let tmask_lo = _mm_loadu_si128(tmask_byte_arr.as_ptr().cast::<__m128i>());
        let tmask_hi = _mm_loadu_si128(tmask_byte_arr.as_ptr().add(16).cast::<__m128i>());
        let wmask_lo = _mm_loadu_si128(tmask_word_arr.as_ptr().cast::<__m128i>());
        let wmask_hi = _mm_loadu_si128(tmask_word_arr.as_ptr().add(16).cast::<__m128i>());
        let pmask_lo = _mm_loadu_si128(pmask_arr.as_ptr().cast::<__m128i>());
        let pmask_hi = _mm_loadu_si128(pmask_arr.as_ptr().add(16).cast::<__m128i>());
        let mut cvec_lo =
            _mm_and_si128(_mm_loadu_si128(carry.as_ptr().cast::<__m128i>()), pmask_lo);
        let mut cvec_hi = _mm_and_si128(
            _mm_loadu_si128(carry.as_ptr().add(16).cast::<__m128i>()),
            pmask_hi,
        );
        let has_pred_lo = (predict & 0xFFFF) != 0;
        let has_pred_hi = (predict >> 16) != 0;
        let has_byte_base = has_base && temporal_eff != 0;
        let has_word_base = has_base && word_base_mask != 0;
        let modes_lo = modes & 0xFFFF;
        let modes_hi = modes >> 16;

        let mut i = start;
        while i + 16 <= stop {
            let tr_lo = transpose_half_16(
                p_ptr,
                n,
                i,
                0,
                predict & 0xFFFF,
                modes_lo,
                &mut word_last[0..4],
            );
            if w == 16 {
                for (k, &v0) in tr_lo.iter().enumerate() {
                    let mut v = if has_pred_lo {
                        _mm_add_epi8(v0, cvec_lo)
                    } else {
                        v0
                    };
                    if k == 15 && has_pred_lo {
                        cvec_lo = _mm_and_si128(v, pmask_lo);
                    }
                    let off = (i + k) * 16;
                    if has_byte_base {
                        let bv = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off).cast()), tmask_lo);
                        v = _mm_add_epi8(v, bv);
                    }
                    _mm_storeu_si128(o_ptr.add(off).cast(), v);
                }
            } else {
                let tr_hi = transpose_half_16(
                    p_ptr,
                    n,
                    i,
                    16,
                    predict >> 16,
                    modes_hi,
                    &mut word_last[4..6],
                );
                for k in 0..16 {
                    let mut v0 = if has_pred_lo {
                        _mm_add_epi8(tr_lo[k], cvec_lo)
                    } else {
                        tr_lo[k]
                    };
                    let mut v1 = if has_pred_hi {
                        _mm_add_epi8(tr_hi[k], cvec_hi)
                    } else {
                        tr_hi[k]
                    };
                    if k == 15 {
                        if has_pred_lo {
                            cvec_lo = _mm_and_si128(v0, pmask_lo);
                        }
                        if has_pred_hi {
                            cvec_hi = _mm_and_si128(v1, pmask_hi);
                        }
                    }
                    let off = (i + k) * 32;
                    if has_byte_base || has_word_base {
                        let b0 = _mm_loadu_si128(b_ptr.add(off).cast());
                        let b1 = _mm_loadu_si128(b_ptr.add(off + 16).cast());
                        if has_byte_base {
                            v0 = _mm_add_epi8(v0, _mm_and_si128(b0, tmask_lo));
                            v1 = _mm_add_epi8(v1, _mm_and_si128(b1, tmask_hi));
                        }
                        if has_word_base {
                            v0 = _mm_add_epi32(v0, _mm_and_si128(b0, wmask_lo));
                            v1 = _mm_add_epi32(v1, _mm_and_si128(b1, wmask_hi));
                        }
                    }
                    _mm_storeu_si128(o_ptr.add(off).cast(), v0);
                    _mm_storeu_si128(o_ptr.add(off + 16).cast(), v1);
                }
            }
            i += 16;
        }
        if has_pred_lo {
            _mm_storeu_si128(carry.as_mut_ptr().cast::<__m128i>(), cvec_lo);
        }
        if w == 32 && has_pred_hi {
            _mm_storeu_si128(carry.as_mut_ptr().add(16).cast::<__m128i>(), cvec_hi);
        }
        i
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod simd_neon {
    use core::arch::aarch64::*;

    #[inline]
    unsafe fn prefix_sum_16_local(mut v: uint8x16_t) -> uint8x16_t {
        let z = vdupq_n_u8(0);
        v = vaddq_u8(v, vextq_u8::<15>(z, v));
        v = vaddq_u8(v, vextq_u8::<14>(z, v));
        v = vaddq_u8(v, vextq_u8::<12>(z, v));
        v = vaddq_u8(v, vextq_u8::<8>(z, v));
        v
    }

    #[inline]
    unsafe fn psum4_u32(mut v: uint32x4_t) -> uint32x4_t {
        let z = vdupq_n_u32(0);
        v = vaddq_u32(v, vextq_u32::<3>(z, v));
        v = vaddq_u32(v, vextq_u32::<2>(z, v));
        v
    }

    #[inline]
    unsafe fn prefix_sum_u32_16(
        b0: &mut uint8x16_t,
        b1: &mut uint8x16_t,
        b2: &mut uint8x16_t,
        b3: &mut uint8x16_t,
        carry: &mut u32,
    ) {
        let p0 = psum4_u32(vreinterpretq_u32_u8(*b0));
        let p1 = psum4_u32(vreinterpretq_u32_u8(*b1));
        let p2 = psum4_u32(vreinterpretq_u32_u8(*b2));
        let p3 = psum4_u32(vreinterpretq_u32_u8(*b3));
        let t0 = vdupq_laneq_u32::<3>(p0);
        let t1 = vdupq_laneq_u32::<3>(p1);
        let t2 = vdupq_laneq_u32::<3>(p2);
        let s01 = vaddq_u32(t0, t1);
        let s012 = vaddq_u32(s01, t2);
        let c = vdupq_n_u32(*carry);
        let r0 = vaddq_u32(p0, c);
        let r1 = vaddq_u32(p1, vaddq_u32(c, t0));
        let r2 = vaddq_u32(p2, vaddq_u32(c, s01));
        let r3 = vaddq_u32(p3, vaddq_u32(c, s012));
        *carry = vgetq_lane_u32::<3>(r3);
        *b0 = vreinterpretq_u8_u32(r0);
        *b1 = vreinterpretq_u8_u32(r1);
        *b2 = vreinterpretq_u8_u32(r2);
        *b3 = vreinterpretq_u8_u32(r3);
    }

    #[inline]
    unsafe fn transpose_half_16(
        p_ptr: *const u8,
        n: usize,
        i: usize,
        lane_off: usize,
        predict_half: u32,
        modes_half: u32,
        word_last: &mut [[u32; 3]],
    ) -> [uint8x16_t; 16] {
        let z = vdupq_n_u8(0);
        let mut b = [z; 16];
        for g in 0..4usize {
            let l0 = lane_off + g * 4;
            let mut r0 = vld1q_u8(p_ptr.add(l0 * n + i));
            let mut r1 = vld1q_u8(p_ptr.add((l0 + 1) * n + i));
            let mut r2 = vld1q_u8(p_ptr.add((l0 + 2) * n + i));
            let mut r3 = vld1q_u8(p_ptr.add((l0 + 3) * n + i));
            let g_pred = (predict_half >> (g * 4)) & 15;
            if g_pred != 0 {
                if (g_pred & 1) != 0 {
                    r0 = prefix_sum_16_local(r0);
                }
                if (g_pred & 2) != 0 {
                    r1 = prefix_sum_16_local(r1);
                }
                if (g_pred & 4) != 0 {
                    r2 = prefix_sum_16_local(r2);
                }
                if (g_pred & 8) != 0 {
                    r3 = prefix_sum_16_local(r3);
                }
            }
            let a0 = vreinterpretq_u16_u8(vzip1q_u8(r0, r1));
            let a1 = vreinterpretq_u16_u8(vzip1q_u8(r2, r3));
            let a2 = vreinterpretq_u16_u8(vzip2q_u8(r0, r1));
            let a3 = vreinterpretq_u16_u8(vzip2q_u8(r2, r3));
            let mut v0 = vreinterpretq_u8_u16(vzip1q_u16(a0, a1));
            let mut v1 = vreinterpretq_u8_u16(vzip2q_u16(a0, a1));
            let mut v2 = vreinterpretq_u8_u16(vzip1q_u16(a2, a3));
            let mut v3 = vreinterpretq_u8_u16(vzip2q_u16(a2, a3));
            let mode = (modes_half >> (g * 4)) & 7;
            if mode != 0 {
                let order = (mode & 3) as usize;
                let last = &mut word_last[g];
                for stage in (0..order).rev() {
                    prefix_sum_u32_16(&mut v0, &mut v1, &mut v2, &mut v3, &mut last[stage]);
                }
            }
            b[g] = v0;
            b[4 + g] = v1;
            b[8 + g] = v2;
            b[12 + g] = v3;
        }
        let mut c = [z; 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                let x = vreinterpretq_u32_u8(b[q + 2 * m]);
                let y = vreinterpretq_u32_u8(b[q + 2 * m + 1]);
                c[q + m] = vreinterpretq_u8_u32(vzip1q_u32(x, y));
                c[q + 2 + m] = vreinterpretq_u8_u32(vzip2q_u32(x, y));
            }
        }
        let mut out = [z; 16];
        for g in (0..16).step_by(2) {
            let x = vreinterpretq_u64_u8(c[g]);
            let y = vreinterpretq_u64_u8(c[g + 1]);
            out[g] = vreinterpretq_u8_u64(vzip1q_u64(x, y));
            out[g + 1] = vreinterpretq_u8_u64(vzip2q_u64(x, y));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_neon(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal_eff: u32,
        modes: u32,
        word_base_mask: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        word_last: &mut [[u32; 3]; 6],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut tmask_byte_arr = [0u8; 32];
        let mut tmask_word_arr = [0u8; 32];
        let mut pmask_arr = [0u8; 32];
        for l in 0..w {
            if ((temporal_eff >> l) & 1) != 0 {
                tmask_byte_arr[l] = 0xFF;
            }
            if ((word_base_mask >> l) & 1) != 0 {
                tmask_word_arr[l] = 0xFF;
            }
            if ((predict >> l) & 1) != 0 {
                pmask_arr[l] = 0xFF;
            }
        }
        let tmask_lo = vld1q_u8(tmask_byte_arr.as_ptr());
        let tmask_hi = vld1q_u8(tmask_byte_arr.as_ptr().add(16));
        let wmask_lo = vld1q_u8(tmask_word_arr.as_ptr());
        let wmask_hi = vld1q_u8(tmask_word_arr.as_ptr().add(16));
        let pmask_lo = vld1q_u8(pmask_arr.as_ptr());
        let pmask_hi = vld1q_u8(pmask_arr.as_ptr().add(16));
        let mut cvec_lo = vandq_u8(vld1q_u8(carry.as_ptr()), pmask_lo);
        let mut cvec_hi = vandq_u8(vld1q_u8(carry.as_ptr().add(16)), pmask_hi);
        let has_pred_lo = (predict & 0xFFFF) != 0;
        let has_pred_hi = (predict >> 16) != 0;
        let has_byte_base = has_base && temporal_eff != 0;
        let has_word_base = has_base && word_base_mask != 0;
        let modes_lo = modes & 0xFFFF;
        let modes_hi = modes >> 16;

        let mut i = start;
        while i + 16 <= stop {
            let tr_lo = transpose_half_16(
                p_ptr,
                n,
                i,
                0,
                predict & 0xFFFF,
                modes_lo,
                &mut word_last[0..4],
            );
            if w == 16 {
                for (k, &v0) in tr_lo.iter().enumerate() {
                    let mut v = if has_pred_lo {
                        vaddq_u8(v0, cvec_lo)
                    } else {
                        v0
                    };
                    if k == 15 && has_pred_lo {
                        cvec_lo = vandq_u8(v, pmask_lo);
                    }
                    let off = (i + k) * 16;
                    if has_byte_base {
                        let bv = vandq_u8(vld1q_u8(b_ptr.add(off)), tmask_lo);
                        v = vaddq_u8(v, bv);
                    }
                    vst1q_u8(o_ptr.add(off), v);
                }
            } else {
                let tr_hi = transpose_half_16(
                    p_ptr,
                    n,
                    i,
                    16,
                    predict >> 16,
                    modes_hi,
                    &mut word_last[4..6],
                );
                for k in 0..16 {
                    let mut v0 = if has_pred_lo {
                        vaddq_u8(tr_lo[k], cvec_lo)
                    } else {
                        tr_lo[k]
                    };
                    let mut v1 = if has_pred_hi {
                        vaddq_u8(tr_hi[k], cvec_hi)
                    } else {
                        tr_hi[k]
                    };
                    if k == 15 {
                        if has_pred_lo {
                            cvec_lo = vandq_u8(v0, pmask_lo);
                        }
                        if has_pred_hi {
                            cvec_hi = vandq_u8(v1, pmask_hi);
                        }
                    }
                    let off = (i + k) * 32;
                    if has_byte_base || has_word_base {
                        let b0 = vld1q_u8(b_ptr.add(off));
                        let b1 = vld1q_u8(b_ptr.add(off + 16));
                        if has_byte_base {
                            v0 = vaddq_u8(v0, vandq_u8(b0, tmask_lo));
                            v1 = vaddq_u8(v1, vandq_u8(b1, tmask_hi));
                        }
                        if has_word_base {
                            v0 = vreinterpretq_u8_u32(vaddq_u32(
                                vreinterpretq_u32_u8(v0),
                                vreinterpretq_u32_u8(vandq_u8(b0, wmask_lo)),
                            ));
                            v1 = vreinterpretq_u8_u32(vaddq_u32(
                                vreinterpretq_u32_u8(v1),
                                vreinterpretq_u32_u8(vandq_u8(b1, wmask_hi)),
                            ));
                        }
                    }
                    vst1q_u8(o_ptr.add(off), v0);
                    vst1q_u8(o_ptr.add(off + 16), v1);
                }
            }
            i += 16;
        }
        if has_pred_lo {
            vst1q_u8(carry.as_mut_ptr(), cvec_lo);
        }
        if w == 32 && has_pred_hi {
            vst1q_u8(carry.as_mut_ptr().add(16), cvec_hi);
        }
        i
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm {
    use core::arch::wasm32::*;

    #[inline]
    fn prefix_sum_16_local(mut v: v128) -> v128 {
        let z = u8x16_splat(0);
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(v, z),
        );
        v
    }

    #[inline]
    fn psum4_u32(mut v: v128) -> v128 {
        let z = u32x4_splat(0);
        v = u32x4_add(v, u32x4_shuffle::<4, 0, 1, 2>(v, z));
        v = u32x4_add(v, u32x4_shuffle::<4, 4, 0, 1>(v, z));
        v
    }

    #[inline]
    fn prefix_sum_u32_16(
        v0: &mut v128,
        v1: &mut v128,
        v2: &mut v128,
        v3: &mut v128,
        carry: &mut u32,
    ) {
        let p0 = psum4_u32(*v0);
        let p1 = psum4_u32(*v1);
        let p2 = psum4_u32(*v2);
        let p3 = psum4_u32(*v3);
        let t0 = u32x4_shuffle::<3, 3, 3, 3>(p0, p0);
        let t1 = u32x4_shuffle::<3, 3, 3, 3>(p1, p1);
        let t2 = u32x4_shuffle::<3, 3, 3, 3>(p2, p2);
        let s01 = u32x4_add(t0, t1);
        let s012 = u32x4_add(s01, t2);
        let c = u32x4_splat(*carry);
        *v0 = u32x4_add(p0, c);
        *v1 = u32x4_add(p1, u32x4_add(c, t0));
        *v2 = u32x4_add(p2, u32x4_add(c, s01));
        *v3 = u32x4_add(p3, u32x4_add(c, s012));
        *carry = u32x4_extract_lane::<3>(*v3);
    }

    #[inline]
    unsafe fn transpose_half_16(
        p_ptr: *const u8,
        n: usize,
        i: usize,
        lane_off: usize,
        predict_half: u32,
        modes_half: u32,
        word_last: &mut [[u32; 3]],
    ) -> [v128; 16] {
        let z = u8x16_splat(0);
        let mut b = [z; 16];
        for g in 0..4usize {
            let l0 = lane_off + g * 4;
            let mut r0 = v128_load(p_ptr.add(l0 * n + i).cast::<v128>());
            let mut r1 = v128_load(p_ptr.add((l0 + 1) * n + i).cast::<v128>());
            let mut r2 = v128_load(p_ptr.add((l0 + 2) * n + i).cast::<v128>());
            let mut r3 = v128_load(p_ptr.add((l0 + 3) * n + i).cast::<v128>());
            let g_pred = (predict_half >> (g * 4)) & 15;
            if g_pred != 0 {
                if (g_pred & 1) != 0 {
                    r0 = prefix_sum_16_local(r0);
                }
                if (g_pred & 2) != 0 {
                    r1 = prefix_sum_16_local(r1);
                }
                if (g_pred & 4) != 0 {
                    r2 = prefix_sum_16_local(r2);
                }
                if (g_pred & 8) != 0 {
                    r3 = prefix_sum_16_local(r3);
                }
            }
            let a0 =
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r0, r1);
            let a1 =
                u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r2, r3);
            let a2 = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                r0, r1,
            );
            let a3 = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                r2, r3,
            );
            let mut v0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a0, a1);
            let mut v1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a0, a1);
            let mut v2 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a2, a3);
            let mut v3 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a2, a3);
            let mode = (modes_half >> (g * 4)) & 7;
            if mode != 0 {
                let order = (mode & 3) as usize;
                let last = &mut word_last[g];
                for stage in (0..order).rev() {
                    prefix_sum_u32_16(&mut v0, &mut v1, &mut v2, &mut v3, &mut last[stage]);
                }
            }
            b[g] = v0;
            b[4 + g] = v1;
            b[8 + g] = v2;
            b[12 + g] = v3;
        }
        let mut c = [z; 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = u32x4_shuffle::<0, 4, 1, 5>(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = u32x4_shuffle::<2, 6, 3, 7>(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [z; 16];
        for g in (0..16).step_by(2) {
            out[g] = u64x2_shuffle::<0, 2>(c[g], c[g + 1]);
            out[g + 1] = u64x2_shuffle::<1, 3>(c[g], c[g + 1]);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_wasm(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal_eff: u32,
        modes: u32,
        word_base_mask: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        word_last: &mut [[u32; 3]; 6],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut tmask_byte_arr = [0u8; 32];
        let mut tmask_word_arr = [0u8; 32];
        let mut pmask_arr = [0u8; 32];
        for l in 0..w {
            if ((temporal_eff >> l) & 1) != 0 {
                tmask_byte_arr[l] = 0xFF;
            }
            if ((word_base_mask >> l) & 1) != 0 {
                tmask_word_arr[l] = 0xFF;
            }
            if ((predict >> l) & 1) != 0 {
                pmask_arr[l] = 0xFF;
            }
        }
        let tmask_lo = v128_load(tmask_byte_arr.as_ptr().cast::<v128>());
        let tmask_hi = v128_load(tmask_byte_arr.as_ptr().add(16).cast::<v128>());
        let wmask_lo = v128_load(tmask_word_arr.as_ptr().cast::<v128>());
        let wmask_hi = v128_load(tmask_word_arr.as_ptr().add(16).cast::<v128>());
        let pmask_lo = v128_load(pmask_arr.as_ptr().cast::<v128>());
        let pmask_hi = v128_load(pmask_arr.as_ptr().add(16).cast::<v128>());
        let mut cvec_lo = v128_and(v128_load(carry.as_ptr().cast::<v128>()), pmask_lo);
        let mut cvec_hi = v128_and(v128_load(carry.as_ptr().add(16).cast::<v128>()), pmask_hi);
        let has_pred_lo = (predict & 0xFFFF) != 0;
        let has_pred_hi = (predict >> 16) != 0;
        let has_byte_base = has_base && temporal_eff != 0;
        let has_word_base = has_base && word_base_mask != 0;
        let modes_lo = modes & 0xFFFF;
        let modes_hi = modes >> 16;

        let mut i = start;
        while i + 16 <= stop {
            let tr_lo = transpose_half_16(
                p_ptr,
                n,
                i,
                0,
                predict & 0xFFFF,
                modes_lo,
                &mut word_last[0..4],
            );
            if w == 16 {
                for (k, &v0) in tr_lo.iter().enumerate() {
                    let mut v = if has_pred_lo {
                        u8x16_add(v0, cvec_lo)
                    } else {
                        v0
                    };
                    if k == 15 && has_pred_lo {
                        cvec_lo = v128_and(v, pmask_lo);
                    }
                    let off = (i + k) * 16;
                    if has_byte_base {
                        let bv = v128_and(v128_load(b_ptr.add(off).cast::<v128>()), tmask_lo);
                        v = u8x16_add(v, bv);
                    }
                    v128_store(o_ptr.add(off).cast::<v128>(), v);
                }
            } else {
                let tr_hi = transpose_half_16(
                    p_ptr,
                    n,
                    i,
                    16,
                    predict >> 16,
                    modes_hi,
                    &mut word_last[4..6],
                );
                for k in 0..16 {
                    let mut v0 = if has_pred_lo {
                        u8x16_add(tr_lo[k], cvec_lo)
                    } else {
                        tr_lo[k]
                    };
                    let mut v1 = if has_pred_hi {
                        u8x16_add(tr_hi[k], cvec_hi)
                    } else {
                        tr_hi[k]
                    };
                    if k == 15 {
                        if has_pred_lo {
                            cvec_lo = v128_and(v0, pmask_lo);
                        }
                        if has_pred_hi {
                            cvec_hi = v128_and(v1, pmask_hi);
                        }
                    }
                    let off = (i + k) * 32;
                    if has_byte_base || has_word_base {
                        let b0 = v128_load(b_ptr.add(off).cast::<v128>());
                        let b1 = v128_load(b_ptr.add(off + 16).cast::<v128>());
                        if has_byte_base {
                            v0 = u8x16_add(v0, v128_and(b0, tmask_lo));
                            v1 = u8x16_add(v1, v128_and(b1, tmask_hi));
                        }
                        if has_word_base {
                            v0 = u32x4_add(v0, v128_and(b0, wmask_lo));
                            v1 = u32x4_add(v1, v128_and(b1, wmask_hi));
                        }
                    }
                    v128_store(o_ptr.add(off).cast::<v128>(), v0);
                    v128_store(o_ptr.add(off + 16).cast::<v128>(), v1);
                }
            }
            i += 16;
        }
        if has_pred_lo {
            v128_store(carry.as_mut_ptr().cast::<v128>(), cvec_lo);
        }
        if w == 32 && has_pred_hi {
            v128_store(carry.as_mut_ptr().add(16).cast::<v128>(), cvec_hi);
        }
        i
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_byte_range(
    planes: &[u8],
    base: &[u8],
    out: &mut [u8],
    w: usize,
    n: usize,
    predict: u32,
    temporal_eff: u32,
    modes: u32,
    word_lane_mask: u32,
    #[allow(unused_variables)] word_base_mask: u32,
    has_base: bool,
    carry: &mut [u8; 32],
    word_last: &mut [[u32; 3]; 6],
    start: usize,
    stop: usize,
) {
    #[allow(unused_mut)]
    let mut i = start;
    if stop.saturating_sub(i) >= 16 {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(feature = "std", target_feature = "avx2", target_feature = "sse2")
        ))]
        {
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            {
                #[cfg(feature = "std")]
                let avx2 = std::is_x86_feature_detected!("avx2");
                #[cfg(not(feature = "std"))]
                let avx2 = true;
                if stop - i >= 32 && avx2 {
                    // Specialize each 16-plane half independently. Only the low
                    // two bits of each mode specify prefix-sum order.
                    let sums = predict | (modes & 0x0033_3333);
                    let decode = match (sums as u16 == 0, sums >> 16 == 0) {
                        (true, true) => simd_x86::decode_blocks_avx2::<true, true>,
                        (true, false) => simd_x86::decode_blocks_avx2::<true, false>,
                        (false, true) => simd_x86::decode_blocks_avx2::<false, true>,
                        (false, false) => simd_x86::decode_blocks_avx2::<false, false>,
                    };
                    // SAFETY: AVX2 detected or guaranteed by target. The caller validated
                    // n records in planes and stop records in out and (when used) base.
                    i = unsafe {
                        decode(
                            planes,
                            base,
                            out,
                            w,
                            n,
                            predict,
                            temporal_eff,
                            modes,
                            word_base_mask,
                            has_base,
                            carry,
                            word_last,
                            i,
                            stop,
                        )
                    };
                }
            }
            #[cfg(target_feature = "sse2")]
            if stop - i >= 16 {
                // SAFETY: SSE2 enabled at compile time; slice bounds validated by caller.
                i = unsafe {
                    simd_x86::decode_blocks_sse2(
                        planes,
                        base,
                        out,
                        w,
                        n,
                        predict,
                        temporal_eff,
                        modes,
                        word_base_mask,
                        has_base,
                        carry,
                        word_last,
                        i,
                        stop,
                    )
                };
            }
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            // SAFETY: NEON enabled at compile time; slice bounds validated by caller.
            i = unsafe {
                simd_neon::decode_blocks_neon(
                    planes,
                    base,
                    out,
                    w,
                    n,
                    predict,
                    temporal_eff,
                    modes,
                    word_base_mask,
                    has_base,
                    carry,
                    word_last,
                    i,
                    stop,
                )
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // SAFETY: WASM simd128 enabled at compile time; slice bounds validated by caller.
            i = unsafe {
                simd_wasm::decode_blocks_wasm(
                    planes,
                    base,
                    out,
                    w,
                    n,
                    predict,
                    temporal_eff,
                    modes,
                    word_base_mask,
                    has_base,
                    carry,
                    word_last,
                    i,
                    stop,
                )
            };
        }
    }
    decode_scalar_range(
        planes,
        base,
        out,
        w,
        n,
        predict,
        if has_base { temporal_eff } else { 0 },
        modes,
        word_lane_mask,
        carry,
        word_last,
        i,
        stop,
    );
}

/// WSP2 Transform 0 decoder.
pub fn undo_ordered(data: &[u8], base: &[u8], out: &mut Vec<u8>, w: usize) -> Result<()> {
    check(w == 16 || w == 32, "Record width")?;
    check(data.len() >= 8, "Ordered size")?;
    check(
        base.is_empty() || base.len().is_multiple_of(4),
        "Invalid ordered base",
    )?;
    let n = (data.len() - 8) / w;
    check(
        data.len() == 8 + n * w || (w == 32 && data.len() == 12 + n * w),
        "Ordered size",
    )?;
    let modes = if data.len() == 12 + n * w {
        read_u32(data, 8 + n * w)
    } else {
        0
    };
    check((modes & 0xff88_8888) == 0, "Unknown word predictor")?;
    let predict = read_u32(data, 0);
    let temporal = read_u32(data, 4);
    check(
        (temporal != 0) == (!base.is_empty()) && (w == 32 || ((predict | temporal) >> 16) == 0),
        "Invalid ordered mode",
    )?;

    let mut word_lane_mask = 0u32;
    let mut word_base_mask = 0u32;
    if modes != 0 {
        for g in 0..6usize {
            let mode = (modes >> (g * 4)) & 7;
            if mode != 0 {
                let l = g * 4;
                let expected_t = if (mode & 4) != 0 { 15u32 } else { 0u32 };
                check(
                    (predict & (15u32 << l)) == 0 && ((temporal >> l) & 15) == expected_t,
                    "Inconsistent word masks",
                )?;
                word_lane_mask |= 15u32 << l;
                if (mode & 4) != 0 {
                    word_base_mask |= 15u32 << l;
                }
            }
        }
    }

    out.resize(n * w, 0);
    if n == 0 {
        return Ok(());
    }

    let planes = &data[8..8 + n * w];
    let temporal_eff = temporal & !word_lane_mask;
    let mut carry = [0u8; 32];
    let mut word_last = [[0u32; 3]; 6];

    if temporal == 0 {
        decode_byte_range(
            planes,
            base,
            out,
            w,
            n,
            predict,
            0,
            modes,
            word_lane_mask,
            0,
            false,
            &mut carry,
            &mut word_last,
            0,
            n,
        );
    } else {
        let base_full = (base.len() / w).min(n);
        if base_full > 0 {
            decode_byte_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                temporal_eff,
                modes,
                word_lane_mask,
                word_base_mask,
                true,
                &mut carry,
                &mut word_last,
                0,
                base_full,
            );
        }
        let base_cover = base.len().div_ceil(w).min(n);
        if base_cover > base_full {
            decode_scalar_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                temporal_eff,
                modes,
                word_lane_mask,
                &mut carry,
                &mut word_last,
                base_full,
                base_cover,
            );
        }
        if base_cover < n {
            decode_byte_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                0,
                modes,
                word_lane_mask,
                0,
                false,
                &mut carry,
                &mut word_last,
                base_cover,
                n,
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_word_add_carries_across_bytes_in_plain_and_predicted_halves() {
        let n = 67;
        let base = vec![0xff; 32 * n];
        for predict in [0, 1 << 12, 1 << 28, (1 << 12) | (1 << 28)] {
            let mut src = vec![0u8; 8];
            set_u32(&mut src, 0, predict);
            set_u32(&mut src, 4, 0x000f_000f);
            src.extend((0..32 * n).map(|i| (i * 41 + 95) as u8));
            put_u32(&mut src, 0x0004_0004);
            let mut expected = vec![0; 32 * n];
            decode_scalar_range(
                &src[8..],
                &base,
                &mut expected,
                32,
                n,
                predict,
                0,
                0x0004_0004,
                0x000f_000f,
                &mut [0; 32],
                &mut [[0; 3]; 6],
                0,
                n,
            );
            let mut out = Vec::new();
            undo_ordered(&src, &base, &mut out, 32).unwrap();
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn plain_transpose_matches_scalar_with_temporal_masks_and_partial_base() {
        for w in [16, 32] {
            for n in [31, 32, 33, 65, 129] {
                let mut src = vec![0u8; 8];
                src.extend((0..n * w).map(|i| (i * 37 + i / 11) as u8));
                for base_len in [0, 32 * w + 4, n * w] {
                    let base: Vec<u8> = (0..base_len).map(|i| (i * 59 + 23) as u8).collect();
                    let temporal = if base.is_empty() {
                        0
                    } else {
                        0x5aa5_8253 >> (32 - w)
                    };
                    set_u32(&mut src, 4, temporal);
                    let mut expected = vec![0; n * w];
                    decode_scalar_range(
                        &src[8..],
                        &base,
                        &mut expected,
                        w,
                        n,
                        0,
                        temporal,
                        0,
                        0,
                        &mut [0; 32],
                        &mut [[0; 3]; 6],
                        0,
                        n,
                    );
                    let mut out = Vec::new();
                    undo_ordered(&src, &base, &mut out, w).unwrap();
                    assert_eq!(out, expected);
                }
            }
        }
    }
}
