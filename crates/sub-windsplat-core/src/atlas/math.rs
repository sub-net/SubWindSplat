//! Pure `#![no_std]` zero-`unsafe` floating-point math helpers for `atlas`.
//!
//! Provides both full-precision `f64`-backed transcendentals and fast single-precision
//! approximations for hot Stage 1/2/3 scoring and sorting paths without external crates.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI, SQRT_2, TAU};

/// Square root for `f32`, returning `0.0` for non-positive inputs.
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let xd = f64::from(x);
    // Initial IEEE-754 exponent-halving estimate in f32, refined with 4 Newton steps in f64.
    let est = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    let mut y = f64::from(est);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y as f32
}

/// Fast pure-`f32` inverse square root `1 / sqrt(x)` accurate to `~4.3e-6` relative error
/// (2 Newton-Raphson iterations from `0x5f37_5a86`). Returns `0.0` for `x <= 0`.
#[inline(always)]
pub(crate) fn fast_inv_sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let half_x = 0.5 * x;
    let mut y = f32::from_bits(0x5f37_5a86 - (x.to_bits() >> 1));
    y *= 1.5 - half_x * y * y;
    y *= 1.5 - half_x * y * y;
    y
}

/// Fast pure-`f32` square root `x * fast_inv_sqrt_f32(x)` accurate to `~4.3e-6` relative error.
#[inline(always)]
pub(crate) fn fast_sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    x * fast_inv_sqrt_f32(x)
}

/// Fast pure-`f32` natural exponential `e^x` (`< 2e-6` relative error) for hot importance scoring.
#[inline(always)]
pub(crate) fn fast_exp_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x > 0.0 { f32::MAX } else { 0.0 };
    }
    if x >= 88.0 {
        return f32::MAX;
    }
    if x <= -87.0 {
        return 0.0;
    }
    let kf = x * core::f32::consts::LOG2_E;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = x - (k as f32) * core::f32::consts::LN_2;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0)))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    p * scale
}

/// Fast logistic sigmoid `1 / (1 + exp(-x))` using [`fast_exp_f32`].
#[inline(always)]
pub(crate) fn fast_sigmoid_f32(x: f32) -> f32 {
    if x >= 80.0 {
        1.0
    } else if x <= -80.0 || x.is_nan() {
        0.0
    } else {
        1.0 / (1.0 + fast_exp_f32(-x))
    }
}

/// Natural exponential `e^x` for `f32`, clamped to finite `f32` bounds.
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    if x >= 88.722_84 {
        return f32::MAX;
    }
    if x <= -87.336_55 {
        return 0.0;
    }
    let xd = f64::from(x);
    let k_f = floor_f64(xd / LN_2 + 0.5);
    let k = k_f as i32;
    let r = xd - k_f * LN_2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r / 40320.0)))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    (p * scale) as f32
}

/// Natural logarithm `ln(x)` for positive finite `f32`.
#[inline]
pub(crate) fn ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return -80.0;
    }
    let bits = f64::from(x).to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 / 13.0))))));
    (f64::from(exp) * LN_2 + poly) as f32
}

/// Simultaneous `(sin(x), cos(x))` for `f32`.
#[inline]
pub(crate) fn sin_cos_f32(x: f32) -> (f32, f32) {
    let mut xd = f64::from(x);
    if !xd.is_finite() {
        return (0.0, 1.0);
    }
    let turns = floor_f64(xd / TAU + 0.5);
    xd -= turns * TAU;
    let q = floor_f64(xd / FRAC_PI_2 + 0.5) as i32;
    let r = xd - f64::from(q) * FRAC_PI_2;
    debug_assert!(r.abs() <= FRAC_PI_4 + 1e-9);
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40_320.0 - r2 / 3_628_800.0))));
    let (so, co) = match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    let _ = PI;
    (so as f32, co as f32)
}

/// Floor for bounded `f64` values (`|x| < 2^52`).
#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    let i = x as i64;
    let f = i as f64;
    if f > x {
        (i - 1) as f64
    } else {
        f
    }
}

/// Round half away from zero for bounded `f32` values.
#[inline]
pub(crate) fn round_f32(x: f32) -> f32 {
    if x >= 0.0 {
        floor_f64(f64::from(x) + 0.5) as f32
    } else {
        -floor_f64(-f64::from(x) + 0.5) as f32
    }
}

/// Integer ceiling square root `ceil(sqrt(n))`.
#[inline]
pub(crate) fn isqrt_ceil(n: u32) -> u32 {
    if n <= 1 {
        return n;
    }
    let mut lo = 1u32;
    let mut hi = n.min(65536);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u64::from(mid) * u64::from(mid) >= u64::from(n) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
