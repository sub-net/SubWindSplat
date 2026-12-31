//! Isolated runtime-dispatched SIMD kernels for `atlas` 2D spatial predictors and bounds.
//!
//! Matches `crate::ordered`'s safety and portability conventions:
//! - `#[allow(unsafe_code)]` is strictly confined to this module; all other `atlas` modules
//!   compile under `#[deny(unsafe_code)]`.
//! - Runtime AVX2 detection under `std` on `x86`/`x86_64`, compile-time `#[cfg(target_feature)]`
//!   under `#![no_std]` (`x86_64-unknown-none`), `aarch64` NEON, `wasm32` `simd128` when compiled
//!   with `-C target-feature=+simd128`, and a bit-exact safe scalar fallback everywhere else.

#![allow(unsafe_code)]

use super::Gaussian3D;

/// Return the name of the active SIMD backend selected on this CPU / target build:
/// `"avx2"`, `"sse2"`, `"neon"`, `"wasm-simd128"`, or `"scalar"`.
pub fn active_simd_backend() -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(feature = "std")]
        {
            if std::is_x86_feature_detected!("avx2") {
                return "avx2";
            }
            if std::is_x86_feature_detected!("sse2") {
                return "sse2";
            }
            return "scalar";
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_feature = "avx2")]
            {
                return "avx2";
            }
            #[cfg(all(not(target_feature = "avx2"), target_feature = "sse2"))]
            {
                return "sse2";
            }
            #[cfg(not(any(target_feature = "avx2", target_feature = "sse2")))]
            {
                return "scalar";
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return "neon";
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return "wasm-simd128";
    }
    #[allow(unreachable_code)]
    "scalar"
}

// --- Safe scalar reference implementations (also used directly in SIMD-vs-scalar parity tests) ---

#[inline(always)]
pub(crate) fn med_pred_scalar(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    (a + b - c).clamp(lo, hi)
}

#[inline(always)]
pub(crate) fn paeth_pred_scalar(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Scalar reference for forward `LeftDelta` row (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_left_delta_row_scalar(cur: &[u8], dst: &mut [u8]) {
    let w = cur.len().min(dst.len());
    for c in 1..w {
        dst[c] = cur[c].wrapping_sub(cur[c - 1]);
    }
}

/// Scalar reference for forward `Med2d` row (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_med2d_row_scalar(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let w = cur.len().min(prev.len()).min(dst.len());
    for c in 1..w {
        let p = med_pred_scalar(
            i32::from(cur[c - 1]),
            i32::from(prev[c]),
            i32::from(prev[c - 1]),
        ) as u8;
        dst[c] = cur[c].wrapping_sub(p);
    }
}

/// Scalar reference for forward `Paeth2d` row (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_paeth2d_row_scalar(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    let w = cur.len().min(prev.len()).min(dst.len());
    for c in 1..w {
        let p = paeth_pred_scalar(
            i32::from(cur[c - 1]),
            i32::from(prev[c]),
            i32::from(prev[c - 1]),
        ) as u8;
        dst[c] = cur[c].wrapping_sub(p);
    }
}

/// Scalar reference for in-place inverse `LeftDelta` row prefix sum (`row[0]` already restored).
#[inline]
pub fn unpredict_left_delta_row_scalar(row: &mut [u8]) {
    if row.len() <= 1 {
        return;
    }
    let mut left = row[0];
    for slot in &mut row[1..] {
        left = slot.wrapping_add(left);
        *slot = left;
    }
}

/// Scalar reference for unfinalized finite-safe AABB computation over `splats`.
///
/// Axes with no finite values remain `(f32::INFINITY, f32::NEG_INFINITY)` so parallel chunk
/// reductions can merge with `min`/`max` without all-NaN/Inf chunks polluting bounds with `0.0`.
#[inline]
pub fn compute_pos_bounds_raw_scalar(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for s in splats {
        let x = s.pos[0];
        let y = s.pos[1];
        let z = s.pos[2];
        if x.is_finite() {
            lo[0] = lo[0].min(x);
            hi[0] = hi[0].max(x);
        }
        if y.is_finite() {
            lo[1] = lo[1].min(y);
            hi[1] = hi[1].max(y);
        }
        if z.is_finite() {
            lo[2] = lo[2].min(z);
            hi[2] = hi[2].max(z);
        }
    }
    (lo, hi)
}

/// Finalize raw AABB bounds by replacing any axis with no finite observations with `(0.0, 0.0)`.
#[inline]
pub fn finalize_pos_bounds((mut lo, mut hi): ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
    for a in 0..3 {
        if !lo[a].is_finite() || !hi[a].is_finite() {
            lo[a] = 0.0;
            hi[a] = 0.0;
        }
    }
    (lo, hi)
}

/// Scalar reference for finite-safe AABB computation over `splats`.
#[inline]
pub fn compute_pos_bounds_scalar(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    finalize_pos_bounds(compute_pos_bounds_raw_scalar(splats))
}

// --- x86 / x86_64 AVX2 & SSE2 implementations ---

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(feature = "std", target_feature = "avx2", target_feature = "sse2")
))]
mod x86_impl {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    use super::{compute_pos_bounds_raw_scalar, med_pred_scalar, paeth_pred_scalar};
    use crate::atlas::Gaussian3D;

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn predict_left_delta_avx2(cur: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 32 <= w {
            let v_cur = _mm256_loadu_si256(cp.add(c).cast::<__m256i>());
            let v_left = _mm256_loadu_si256(cp.add(c - 1).cast::<__m256i>());
            let res = _mm256_sub_epi8(v_cur, v_left);
            _mm256_storeu_si256(dp.add(c).cast::<__m256i>(), res);
            c += 32;
        }
        while c < w {
            *dp.add(c) = (*cp.add(c)).wrapping_sub(*cp.add(c - 1));
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn predict_med2d_avx2(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 32 <= w {
            let v_cur = _mm256_loadu_si256(cp.add(c).cast::<__m256i>());
            let a = _mm256_loadu_si256(cp.add(c - 1).cast::<__m256i>());
            let b = _mm256_loadu_si256(pp.add(c).cast::<__m256i>());
            let d = _mm256_loadu_si256(pp.add(c - 1).cast::<__m256i>());
            // Exact unsigned 8-bit MED: min(hi, adds_sat(lo, subs_sat(hi, d))).
            let lo = _mm256_min_epu8(a, b);
            let hi = _mm256_max_epu8(a, b);
            let pred = _mm256_min_epu8(hi, _mm256_adds_epu8(lo, _mm256_subs_epu8(hi, d)));
            let res = _mm256_sub_epi8(v_cur, pred);
            _mm256_storeu_si256(dp.add(c).cast::<__m256i>(), res);
            c += 32;
        }
        while c < w {
            let p = med_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn predict_paeth2d_avx2(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        let mask_lo = _mm256_set1_epi16(0x00ff);
        while c + 16 <= w {
            let v_cur = _mm_loadu_si128(cp.add(c).cast::<__m128i>());
            let a16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(cp.add(c - 1).cast::<__m128i>()));
            let b16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pp.add(c).cast::<__m128i>()));
            let c16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pp.add(c - 1).cast::<__m128i>()));
            let da = _mm256_sub_epi16(b16, c16);
            let db = _mm256_sub_epi16(a16, c16);
            let pa = _mm256_abs_epi16(da);
            let pb = _mm256_abs_epi16(db);
            let pc = _mm256_abs_epi16(_mm256_add_epi16(da, db));
            // use_a = (pa <= pb) && (pa <= pc) <=> !(pa > pb) && !(pa > pc)
            let a_gt_b = _mm256_cmpgt_epi16(pa, pb);
            let a_gt_c = _mm256_cmpgt_epi16(pa, pc);
            let not_a = _mm256_or_si256(a_gt_b, a_gt_c);
            let b_gt_c = _mm256_cmpgt_epi16(pb, pc);
            // If b_gt_c then c16 else b16; then if not_a then (b_or_c) else a16.
            let bc = _mm256_blendv_epi8(b16, c16, b_gt_c);
            let pred16 = _mm256_and_si256(_mm256_blendv_epi8(a16, bc, not_a), mask_lo);
            let lo_half = _mm256_castsi256_si128(pred16);
            let hi_half = _mm256_extracti128_si256::<1>(pred16);
            let pred8 = _mm_packus_epi16(lo_half, hi_half);
            let res = _mm_sub_epi8(v_cur, pred8);
            _mm_storeu_si128(dp.add(c).cast::<__m128i>(), res);
            c += 16;
        }
        while c < w {
            let p = paeth_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn unpredict_left_delta_avx2(row: &mut [u8]) {
        let w = row.len();
        if w <= 1 {
            return;
        }
        let rp = row.as_mut_ptr();
        let mut carry = *rp;
        let mut c = 1usize;
        let shuf15 = _mm256_set1_epi8(15);
        while c + 32 <= w {
            let mut v = _mm256_loadu_si256(rp.add(c).cast::<__m256i>());
            v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
            v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));
            let lo_last = _mm256_shuffle_epi8(v, shuf15);
            let cross = _mm256_permute2x128_si256::<0x08>(lo_last, lo_last);
            v = _mm256_add_epi8(v, cross);
            let carry_vec = _mm256_set1_epi8(carry as i8);
            v = _mm256_add_epi8(v, carry_vec);
            _mm256_storeu_si256(rp.add(c).cast::<__m256i>(), v);
            carry = *rp.add(c + 31);
            c += 32;
        }
        while c < w {
            carry = (*rp.add(c)).wrapping_add(carry);
            *rp.add(c) = carry;
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "sse2"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn predict_left_delta_sse2(cur: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = _mm_loadu_si128(cp.add(c).cast::<__m128i>());
            let v_left = _mm_loadu_si128(cp.add(c - 1).cast::<__m128i>());
            _mm_storeu_si128(dp.add(c).cast::<__m128i>(), _mm_sub_epi8(v_cur, v_left));
            c += 16;
        }
        while c < w {
            *dp.add(c) = (*cp.add(c)).wrapping_sub(*cp.add(c - 1));
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "sse2"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn predict_med2d_sse2(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = _mm_loadu_si128(cp.add(c).cast::<__m128i>());
            let a = _mm_loadu_si128(cp.add(c - 1).cast::<__m128i>());
            let b = _mm_loadu_si128(pp.add(c).cast::<__m128i>());
            let d = _mm_loadu_si128(pp.add(c - 1).cast::<__m128i>());
            let lo = _mm_min_epu8(a, b);
            let hi = _mm_max_epu8(a, b);
            let pred = _mm_min_epu8(hi, _mm_adds_epu8(lo, _mm_subs_epu8(hi, d)));
            _mm_storeu_si128(dp.add(c).cast::<__m128i>(), _mm_sub_epi8(v_cur, pred));
            c += 16;
        }
        while c < w {
            let p = med_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "sse2"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn predict_paeth2d_sse2(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        let zero = _mm_setzero_si128();
        #[inline(always)]
        unsafe fn abs_epi16_sse2(x: __m128i) -> __m128i {
            let sign = _mm_srai_epi16::<15>(x);
            _mm_sub_epi16(_mm_xor_si128(x, sign), sign)
        }
        while c + 8 <= w {
            let a8 = _mm_loadl_epi64(cp.add(c - 1).cast::<__m128i>());
            let b8 = _mm_loadl_epi64(pp.add(c).cast::<__m128i>());
            let c8 = _mm_loadl_epi64(pp.add(c - 1).cast::<__m128i>());
            let cur8 = _mm_loadl_epi64(cp.add(c).cast::<__m128i>());
            let a16 = _mm_unpacklo_epi8(a8, zero);
            let b16 = _mm_unpacklo_epi8(b8, zero);
            let c16 = _mm_unpacklo_epi8(c8, zero);
            let da = _mm_sub_epi16(b16, c16);
            let db = _mm_sub_epi16(a16, c16);
            let pa = abs_epi16_sse2(da);
            let pb = abs_epi16_sse2(db);
            let pc = abs_epi16_sse2(_mm_add_epi16(da, db));
            let not_a = _mm_or_si128(_mm_cmpgt_epi16(pa, pb), _mm_cmpgt_epi16(pa, pc));
            let b_gt_c = _mm_cmpgt_epi16(pb, pc);
            let bc = _mm_or_si128(_mm_and_si128(b_gt_c, c16), _mm_andnot_si128(b_gt_c, b16));
            let pred16 = _mm_or_si128(_mm_and_si128(not_a, bc), _mm_andnot_si128(not_a, a16));
            let pred8 = _mm_packus_epi16(pred16, zero);
            let res8 = _mm_sub_epi8(cur8, pred8);
            _mm_storel_epi64(dp.add(c).cast::<__m128i>(), res8);
            c += 8;
        }
        while c < w {
            let p = paeth_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "sse2"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn unpredict_left_delta_sse2(row: &mut [u8]) {
        let w = row.len();
        if w <= 1 {
            return;
        }
        let rp = row.as_mut_ptr();
        let mut carry = *rp;
        let mut c = 1usize;
        while c + 16 <= w {
            let mut v = _mm_loadu_si128(rp.add(c).cast::<__m128i>());
            v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
            v = _mm_add_epi8(v, _mm_set1_epi8(carry as i8));
            _mm_storeu_si128(rp.add(c).cast::<__m128i>(), v);
            carry = *rp.add(c + 15);
            c += 16;
        }
        while c < w {
            carry = (*rp.add(c)).wrapping_add(carry);
            *rp.add(c) = carry;
            c += 1;
        }
    }

    #[cfg(any(feature = "std", target_feature = "sse2"))]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn compute_pos_bounds_raw_sse2(
        splats: &[Gaussian3D],
    ) -> ([f32; 3], [f32; 3]) {
        if splats.is_empty() {
            return ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        }
        let mut vlo = _mm_set1_ps(f32::INFINITY);
        let mut vhi = _mm_set1_ps(f32::NEG_INFINITY);
        let mut non_finite = _mm_setzero_ps();
        let inf_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7f80_0000));
        for s in splats {
            let v = _mm_set_ps(0.0, s.pos[2], s.pos[1], s.pos[0]);
            let is_nf = _mm_cmpeq_ps(_mm_and_ps(v, inf_mask), inf_mask);
            non_finite = _mm_or_ps(non_finite, is_nf);
            vlo = _mm_min_ps(vlo, v);
            vhi = _mm_max_ps(vhi, v);
        }
        if _mm_movemask_ps(non_finite) != 0 {
            return compute_pos_bounds_raw_scalar(splats);
        }
        let mut lo_arr = [0.0f32; 4];
        let mut hi_arr = [0.0f32; 4];
        _mm_storeu_ps(lo_arr.as_mut_ptr(), vlo);
        _mm_storeu_ps(hi_arr.as_mut_ptr(), vhi);
        (
            [lo_arr[0], lo_arr[1], lo_arr[2]],
            [hi_arr[0], hi_arr[1], hi_arr[2]],
        )
    }
}

// --- aarch64 NEON implementations ---

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_impl {
    use core::arch::aarch64::*;

    use super::{med_pred_scalar, paeth_pred_scalar};

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn predict_left_delta_neon(cur: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = vld1q_u8(cp.add(c));
            let v_left = vld1q_u8(cp.add(c - 1));
            vst1q_u8(dp.add(c), vsubq_u8(v_cur, v_left));
            c += 16;
        }
        while c < w {
            *dp.add(c) = (*cp.add(c)).wrapping_sub(*cp.add(c - 1));
            c += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn predict_med2d_neon(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = vld1q_u8(cp.add(c));
            let a = vld1q_u8(cp.add(c - 1));
            let b = vld1q_u8(pp.add(c));
            let d = vld1q_u8(pp.add(c - 1));
            let lo = vminq_u8(a, b);
            let hi = vmaxq_u8(a, b);
            let pred = vminq_u8(hi, vqaddq_u8(lo, vqsubq_u8(hi, d)));
            vst1q_u8(dp.add(c), vsubq_u8(v_cur, pred));
            c += 16;
        }
        while c < w {
            let p = med_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn predict_paeth2d_neon(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 8 <= w {
            let cur8 = vld1_u8(cp.add(c));
            let a16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(cp.add(c - 1))));
            let b16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pp.add(c))));
            let c16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pp.add(c - 1))));
            let da = vsubq_s16(b16, c16);
            let db = vsubq_s16(a16, c16);
            let pa = vabsq_s16(da);
            let pb = vabsq_s16(db);
            let pc = vabsq_s16(vaddq_s16(da, db));
            let use_a = vandq_u16(vcleq_s16(pa, pb), vcleq_s16(pa, pc));
            let use_b = vcleq_s16(pb, pc);
            let bc = vbslq_s16(use_b, b16, c16);
            let pred16 = vbslq_s16(use_a, a16, bc);
            let pred8 = vmovn_u16(vreinterpretq_u16_s16(pred16));
            vst1_u8(dp.add(c), vsub_u8(cur8, pred8));
            c += 8;
        }
        while c < w {
            let p = paeth_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn unpredict_left_delta_neon(row: &mut [u8]) {
        let w = row.len();
        if w <= 1 {
            return;
        }
        let rp = row.as_mut_ptr();
        let zero = vdupq_n_u8(0);
        let mut carry = *rp;
        let mut c = 1usize;
        while c + 16 <= w {
            let mut v = vld1q_u8(rp.add(c));
            v = vaddq_u8(v, vextq_u8(zero, v, 15));
            v = vaddq_u8(v, vextq_u8(zero, v, 14));
            v = vaddq_u8(v, vextq_u8(zero, v, 12));
            v = vaddq_u8(v, vextq_u8(zero, v, 8));
            v = vaddq_u8(v, vdupq_n_u8(carry));
            vst1q_u8(rp.add(c), v);
            carry = *rp.add(c + 15);
            c += 16;
        }
        while c < w {
            carry = (*rp.add(c)).wrapping_add(carry);
            *rp.add(c) = carry;
            c += 1;
        }
    }
}

// --- wasm32 simd128 implementations ---

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_impl {
    use core::arch::wasm32::*;

    use super::{med_pred_scalar, paeth_pred_scalar};

    pub(super) unsafe fn predict_left_delta_wasm(cur: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = v128_load(cp.add(c).cast::<v128>());
            let v_left = v128_load(cp.add(c - 1).cast::<v128>());
            v128_store(dp.add(c).cast::<v128>(), i8x16_sub(v_cur, v_left));
            c += 16;
        }
        while c < w {
            *dp.add(c) = (*cp.add(c)).wrapping_sub(*cp.add(c - 1));
            c += 1;
        }
    }

    pub(super) unsafe fn predict_med2d_wasm(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 16 <= w {
            let v_cur = v128_load(cp.add(c).cast::<v128>());
            let a = v128_load(cp.add(c - 1).cast::<v128>());
            let b = v128_load(pp.add(c).cast::<v128>());
            let d = v128_load(pp.add(c - 1).cast::<v128>());
            let lo = u8x16_min(a, b);
            let hi = u8x16_max(a, b);
            let pred = u8x16_min(hi, u8x16_add_sat(lo, u8x16_sub_sat(hi, d)));
            v128_store(dp.add(c).cast::<v128>(), i8x16_sub(v_cur, pred));
            c += 16;
        }
        while c < w {
            let p = med_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    pub(super) unsafe fn predict_paeth2d_wasm(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
        let w = cur.len().min(prev.len()).min(dst.len());
        let mut c = 1usize;
        let cp = cur.as_ptr();
        let pp = prev.as_ptr();
        let dp = dst.as_mut_ptr();
        while c + 8 <= w {
            let a16 = u16x8_extend_low_u8x16(v128_load64_zero(cp.add(c - 1).cast::<u64>()));
            let b16 = u16x8_extend_low_u8x16(v128_load64_zero(pp.add(c).cast::<u64>()));
            let c16 = u16x8_extend_low_u8x16(v128_load64_zero(pp.add(c - 1).cast::<u64>()));
            let cur8 = v128_load64_zero(cp.add(c).cast::<u64>());
            let da = i16x8_sub(b16, c16);
            let db = i16x8_sub(a16, c16);
            let pa = i16x8_abs(da);
            let pb = i16x8_abs(db);
            let pc = i16x8_abs(i16x8_add(da, db));
            let use_a = v128_and(i16x8_le(pa, pb), i16x8_le(pa, pc));
            let use_b = i16x8_le(pb, pc);
            let bc = v128_bitselect(b16, c16, use_b);
            let pred16 = v128_bitselect(a16, bc, use_a);
            let pred8 = u8x16_narrow_i16x8(pred16, pred16);
            let res8 = i8x16_sub(cur8, pred8);
            let lo64 = u64x2_extract_lane::<0>(res8);
            core::ptr::copy_nonoverlapping(lo64.to_le_bytes().as_ptr(), dp.add(c), 8);
            c += 8;
        }
        while c < w {
            let p = paeth_pred_scalar(
                i32::from(*cp.add(c - 1)),
                i32::from(*pp.add(c)),
                i32::from(*pp.add(c - 1)),
            ) as u8;
            *dp.add(c) = (*cp.add(c)).wrapping_sub(p);
            c += 1;
        }
    }

    pub(super) unsafe fn unpredict_left_delta_wasm(row: &mut [u8]) {
        let w = row.len();
        if w <= 1 {
            return;
        }
        let rp = row.as_mut_ptr();
        let zero = u8x16_splat(0);
        let mut carry = *rp;
        let mut c = 1usize;
        while c + 16 <= w {
            let mut v = v128_load(rp.add(c).cast::<v128>());
            v = i8x16_add(
                v,
                i8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(v, zero),
            );
            v = i8x16_add(
                v,
                i8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(v, zero),
            );
            v = i8x16_add(
                v,
                i8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(v, zero),
            );
            v = i8x16_add(
                v,
                i8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(v, zero),
            );
            v = i8x16_add(v, u8x16_splat(carry));
            v128_store(rp.add(c).cast::<v128>(), v);
            carry = *rp.add(c + 15);
            c += 16;
        }
        while c < w {
            carry = (*rp.add(c)).wrapping_add(carry);
            *rp.add(c) = carry;
            c += 1;
        }
    }
}

// --- Runtime/compile-time dispatched public helpers ---

/// Vectorized forward `LeftDelta` row prediction (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_left_delta_row(cur: &[u8], dst: &mut [u8]) {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime; slices bounds-checked inside.
            unsafe {
                x86_impl::predict_left_delta_avx2(cur, dst);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support verified at runtime; slices bounds-checked inside.
            unsafe {
                x86_impl::predict_left_delta_sse2(cur, dst);
            }
            return;
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        // SAFETY: AVX2 target feature enabled at compile time.
        unsafe {
            x86_impl::predict_left_delta_avx2(cur, dst);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "sse2"
    ))]
    {
        // SAFETY: SSE2 target feature enabled at compile time.
        unsafe {
            x86_impl::predict_left_delta_sse2(cur, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON target feature enabled on aarch64.
        unsafe {
            neon_impl::predict_left_delta_neon(cur, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: wasm32 simd128 enabled at compile time.
        unsafe {
            wasm_impl::predict_left_delta_wasm(cur, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    predict_left_delta_row_scalar(cur, dst);
}

/// Vectorized forward `Med2d` row prediction (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_med2d_row(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                x86_impl::predict_med2d_avx2(cur, prev, dst);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            unsafe {
                x86_impl::predict_med2d_sse2(cur, prev, dst);
            }
            return;
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe {
            x86_impl::predict_med2d_avx2(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "sse2"
    ))]
    {
        unsafe {
            x86_impl::predict_med2d_sse2(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe {
            neon_impl::predict_med2d_neon(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            wasm_impl::predict_med2d_wasm(cur, prev, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    predict_med2d_row_scalar(cur, prev, dst);
}

/// Vectorized forward `Paeth2d` row prediction (`c in 1..w`, `dst[0]` already written).
#[inline]
pub fn predict_paeth2d_row(cur: &[u8], prev: &[u8], dst: &mut [u8]) {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                x86_impl::predict_paeth2d_avx2(cur, prev, dst);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            unsafe {
                x86_impl::predict_paeth2d_sse2(cur, prev, dst);
            }
            return;
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe {
            x86_impl::predict_paeth2d_avx2(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "sse2"
    ))]
    {
        unsafe {
            x86_impl::predict_paeth2d_sse2(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe {
            neon_impl::predict_paeth2d_neon(cur, prev, dst);
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            wasm_impl::predict_paeth2d_wasm(cur, prev, dst);
        }
        return;
    }
    #[allow(unreachable_code)]
    predict_paeth2d_row_scalar(cur, prev, dst);
}

/// Vectorized in-place inverse `LeftDelta` row prefix sum (`row[0]` already restored).
#[inline]
pub fn unpredict_left_delta_row(row: &mut [u8]) {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                x86_impl::unpredict_left_delta_avx2(row);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            unsafe {
                x86_impl::unpredict_left_delta_sse2(row);
            }
            return;
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        target_feature = "avx2"
    ))]
    {
        unsafe {
            x86_impl::unpredict_left_delta_avx2(row);
        }
        return;
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        not(target_feature = "avx2"),
        target_feature = "sse2"
    ))]
    {
        unsafe {
            x86_impl::unpredict_left_delta_sse2(row);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe {
            neon_impl::unpredict_left_delta_neon(row);
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            wasm_impl::unpredict_left_delta_wasm(row);
        }
        return;
    }
    #[allow(unreachable_code)]
    unpredict_left_delta_row_scalar(row);
}

/// Vectorized unfinalized AABB reduction over `splats` (empty/all-NaN axes stay `(INF, -INF)`).
#[inline]
pub fn compute_pos_bounds_raw_simd(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    {
        if std::is_x86_feature_detected!("sse2") {
            return unsafe { x86_impl::compute_pos_bounds_raw_sse2(splats) };
        }
    }
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(feature = "std"),
        target_feature = "sse2"
    ))]
    {
        return unsafe { x86_impl::compute_pos_bounds_raw_sse2(splats) };
    }
    #[allow(unreachable_code)]
    compute_pos_bounds_raw_scalar(splats)
}

/// Vectorized AABB `[min_xyz, max_xyz]` reduction over `splats`.
#[inline]
pub fn compute_pos_bounds_simd(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    finalize_pos_bounds(compute_pos_bounds_raw_simd(splats))
}
