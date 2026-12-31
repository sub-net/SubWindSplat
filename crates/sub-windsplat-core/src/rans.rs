use alloc::vec;
use alloc::vec::Vec;

use crate::error::{check, Result};
use crate::wire::{put_u32, read_u32};

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`(x >> 20) < w`), `x < w * 2^20`, so:
/// - `u64::from(x) * RECIP_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_U64[w]) >> 44) as u32 == x / w` with zero error
///   for all `w in 1..=4096` and all `x < (w << 20)`.
static RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[inline(always)]
fn rans_div(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RECIP_U64[width as usize]) >> 44) as u32
}

/// Keep a scalar `u32` rANS state in a general-purpose integer register on `x86_64` targets
/// with `sse4.1`+ (e.g. `target-cpu=native` on Zen 4), preventing LLVM's SLP vectorizer from
/// packing `[s0..s3]` into XMM registers and emitting `vpgatherqd` + `vpextrd`/`vpinsrd`
/// cross-domain round-trips. Zero instructions are emitted.
#[inline(always)]
fn pin_gpr(#[allow(unused_mut)] mut x: u32) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
    // SAFETY: Empty inline asm comment with `pure, nomem, nostack, preserves_flags` is a pure
    // register-class constraint that preserves `x` with zero emitted instructions.
    unsafe {
        core::arch::asm!(
            "/* {0:e} */",
            inout(reg) x,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

/// Branchless single-load 4-lane backward 16-bit rANS refill.
///
/// Callers must guarantee `*pos >= 8` and `*pos <= src.len()`.
#[inline(always)]
fn refill4(src: &[u8], pos: &mut usize, s0: &mut u32, s1: &mut u32, s2: &mut u32, s3: &mut u32) {
    let p = *pos;
    debug_assert!(p >= 8 && p <= src.len());
    // SAFETY: Callers validate `p >= at >= 8` and `p <= src.len()` before every call.
    let word =
        u64::from_le(unsafe { core::ptr::read_unaligned(src.as_ptr().add(p - 8).cast::<u64>()) });
    let r0 = *s0 < paint::LOWER;
    let r1 = *s1 < paint::LOWER;
    let r2 = *s2 < paint::LOWER;
    let r3 = *s3 < paint::LOWER;
    let c1 = u32::from(r0);
    let c2 = c1 + u32::from(r1);
    let c3 = c2 + u32::from(r2);
    let w0 = (word >> 48) as u32;
    let w1 = ((word >> (48 - 16 * c1)) as u32) & 0xFFFF;
    let w2 = ((word >> (48 - 16 * c2)) as u32) & 0xFFFF;
    let w3 = ((word >> (48 - 16 * c3)) as u32) & 0xFFFF;
    *s0 = pin_gpr(if r0 { (*s0 << 16) | w0 } else { *s0 });
    *s1 = pin_gpr(if r1 { (*s1 << 16) | w1 } else { *s1 });
    *s2 = pin_gpr(if r2 { (*s2 << 16) | w2 } else { *s2 });
    *s3 = pin_gpr(if r3 { (*s3 << 16) | w3 } else { *s3 });
    *pos = p - 2 * (c3 + u32::from(r3)) as usize;
}

/// Branchless single-lane backward 16-bit rANS refill.
///
/// Callers must guarantee `*pos >= 2` and `*pos <= src.len()`.
#[inline(always)]
fn refill1(src: &[u8], pos: &mut usize, x: &mut u32) {
    let p = *pos;
    debug_assert!(p >= 2 && p <= src.len());
    // SAFETY: Callers validate `p >= at >= 2` and `p <= src.len()` before every call.
    let extra = u32::from(u16::from_le(unsafe {
        core::ptr::read_unaligned(src.as_ptr().add(p - 2).cast::<u16>())
    }));
    let refill = *x < paint::LOWER;
    *pos = p - 2 * usize::from(refill);
    *x = if refill { (*x << 16) | extra } else { *x };
}

static DIST8_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let d = if i < 256 - i { i } else { 256 - i };
        lut[i] = d as u8;
        i += 1;
    }
    lut
};

static BAND8_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let d = if i < 256 - i { i } else { 256 - i };
        lut[i] = ((d > 2) as u8) + ((d > 8) as u8) + ((d > 25) as u8);
        i += 1;
    }
    lut
};

/// Circular distance modulo 256.
#[inline]
pub const fn distance8(d: i32) -> u32 {
    let x = (d & 255) as u32;
    if x < 256 - x {
        x
    } else {
        256 - x
    }
}

/// WSP3 9-model, 4-state rANS codec for RGB paint planes.
pub mod paint {
    use super::*;

    pub const BITS: u32 = 12;
    pub const TOTAL: u32 = 1 << BITS;
    pub const LOWER: u32 = 65536;
    pub const MODELS: usize = 9;
    pub const HEADER_BYTES: usize = 2 * 256 * MODELS + 4 * 4;

    pub type Table = [u32; 256];

    #[inline]
    pub const fn band(x: u32) -> usize {
        (x > 2) as usize + (x > 8) as usize + (x > 25) as usize
    }

    #[inline]
    pub const fn model(k: usize, g: u8, r: u8) -> usize {
        if k == 0 {
            return 0;
        }
        let value = distance8(g as i32);
        if k == 1 {
            return 1 + band(value);
        }
        let r2 = distance8(r as i32) * 2;
        5 + band(if value > r2 { value } else { r2 })
    }

    /// Reserve one slot for each nonzero bin and distribute remaining slots by cumulative mass.
    pub fn normalize(table: &mut Table) {
        let mut used = 0u32;
        let mut n = 0u32;
        for &x in table.iter() {
            used += u32::from(x != 0);
            n += x;
        }
        if n == 0 {
            table[0] = TOTAL;
            return;
        }
        let mut end = 0u32;
        let mut cur = u64::from(n / 2);
        let rem = u64::from(TOTAL - used);
        let n64 = u64::from(n);
        for x in table.iter_mut() {
            if *x != 0 {
                cur += u64::from(*x) * rem;
                let next = (cur / n64) as u32;
                *x = 1 + next - end;
                end = next;
            }
        }
    }

    #[inline]
    pub fn append16(b: &mut Vec<u8>, v: u32) {
        b.push(v as u8);
        b.push((v >> 8) as u8);
    }

    pub fn encode(rgb: &[u8], n: usize) -> Vec<u8> {
        let green = &rgb[n..2 * n];
        let mut freq = vec![[0u32; 256]; MODELS];
        let mut base = vec![[0u32; 256]; MODELS];
        for i in 0..n {
            freq[0][green[i] as usize] += 1;
            freq[model(1, green[i], 0)][rgb[i] as usize] += 1;
            freq[model(2, green[i], rgb[i])][rgb[2 * n + i] as usize] += 1;
        }
        let mut result = Vec::with_capacity(HEADER_BYTES + 3 * n);
        for t in 0..MODELS {
            normalize(&mut freq[t]);
            let mut sum = 0u32;
            for j in 0..256 {
                append16(&mut result, freq[t][j]);
                base[t][j] = sum;
                sum += freq[t][j];
            }
        }
        let mut state = [LOWER; 4];
        for k in (0..3usize).rev() {
            let lane = match k {
                0 => &rgb[n..2 * n],
                1 => &rgb[0..n],
                _ => &rgb[2 * n..3 * n],
            };
            for i in (0..n).rev() {
                let context = model(k, green[i], rgb[i]);
                let symbol = lane[i] as usize;
                let width = freq[context][symbol];
                let x = &mut state[i & 3];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut result, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + base[context][symbol];
            }
        }
        for x in state {
            put_u32(&mut result, x);
        }
        result
    }

    pub fn decode(data: &[u8], rgb: &mut [u8], n: usize) -> Result<()> {
        decode_with_scratch(data, rgb, n, None)
    }

    /// Decode WSP3 9-model RGB paint planes reusing caller-provided LUT scratch (`>= 9 * 4096` `u32`s).
    pub fn decode_with_scratch(
        data: &[u8],
        rgb: &mut [u8],
        n: usize,
        scratch: Option<&mut Vec<u32>>,
    ) -> Result<()> {
        let mut bytes = data.len();
        check(
            n.checked_mul(3).is_some_and(|need| rgb.len() >= need),
            "Invalid paint output buffer",
        )?;
        check(
            bytes >= HEADER_BYTES && bytes.is_multiple_of(2),
            "Invalid paint size",
        )?;

        let need_lut = TOTAL as usize * MODELS;
        let mut local = Vec::new();
        let tables: &mut [u32] = match scratch {
            Some(buf) => {
                if buf.len() < need_lut {
                    buf.resize(need_lut, 0);
                }
                &mut buf[..need_lut]
            }
            None => {
                local.resize(need_lut, 0);
                &mut local[..need_lut]
            }
        };

        let mut det_sym = [None::<u8>; MODELS];
        let mut at = 0usize;
        for (t, det_slot) in det_sym.iter_mut().enumerate() {
            let mut sum = 0u32;
            let base_idx = t * TOTAL as usize;
            for j in 0..256u32 {
                let width = u32::from(data[at]) | (u32::from(data[at + 1]) << 8);
                at += 2;
                check(sum + width <= TOTAL, "Bad paint table")?;
                if width != 0 {
                    if width == TOTAL {
                        *det_slot = Some(j as u8);
                        // Skip filling model 0 when deterministic (fast-path fills green directly).
                        if t != 0 {
                            let entry = ((width - 1) << 20) | j;
                            tables[base_idx..base_idx + TOTAL as usize].fill(entry);
                        }
                    } else {
                        let entry = ((width - 1) << 20) | (sum << 8) | j;
                        tables[base_idx + sum as usize..base_idx + (sum + width) as usize]
                            .fill(entry);
                    }
                    sum += width;
                }
            }
            check(sum == TOTAL, "Incomplete paint table")?;
        }

        bytes -= 16;
        let mut state = [0u32; 4];
        for (j, s) in state.iter_mut().enumerate() {
            *s = read_u32(data, bytes + 4 * j);
            check(*s >= LOWER, "Bad paint state")?;
        }

        let table_ptr = tables.as_ptr();
        let [mut s0, mut s1, mut s2, mut s3] = state;
        let (r_plane, rest) = rgb[..3 * n].split_at_mut(n);
        let (g_plane, b_plane) = rest.split_at_mut(n);

        // Decode green (k=0).
        if let Some(sym0) = det_sym[0] {
            g_plane.fill(sym0);
        } else {
            let g_ptr = g_plane.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                let r0 = s0 & (TOTAL - 1);
                let r1 = s1 & (TOTAL - 1);
                let r2 = s2 & (TOTAL - 1);
                let r3 = s3 & (TOTAL - 1);
                // SAFETY: `r0..r3 < 4096 <= tables.len()`, and `i + 4 <= n == g_plane.len()`.
                unsafe {
                    let e0 = *table_ptr.add(r0 as usize);
                    let e1 = *table_ptr.add(r1 as usize);
                    let e2 = *table_ptr.add(r2 as usize);
                    let e3 = *table_ptr.add(r3 as usize);
                    *g_ptr.add(i) = e0 as u8;
                    *g_ptr.add(i + 1) = e1 as u8;
                    *g_ptr.add(i + 2) = e2 as u8;
                    *g_ptr.add(i + 3) = e3 as u8;
                    s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                    s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                    s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                    s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                }
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[r as usize];
                g_plane[i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
            [s0, s1, s2, s3] = state;
        }

        // Decode red (k=1).
        {
            let g_ptr = g_plane.as_ptr();
            let r_ptr = r_plane.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n == g_plane.len() == r_plane.len()`, `c0..c3 in 1..=4`,
                // and `r0..r3 < 4096`.
                unsafe {
                    let c0 = 1 + usize::from(BAND8_LUT[*g_ptr.add(i) as usize]);
                    let c1 = 1 + usize::from(BAND8_LUT[*g_ptr.add(i + 1) as usize]);
                    let c2 = 1 + usize::from(BAND8_LUT[*g_ptr.add(i + 2) as usize]);
                    let c3 = 1 + usize::from(BAND8_LUT[*g_ptr.add(i + 3) as usize]);
                    let r0 = s0 & (TOTAL - 1);
                    let r1 = s1 & (TOTAL - 1);
                    let r2 = s2 & (TOTAL - 1);
                    let r3 = s3 & (TOTAL - 1);
                    let e0 = *table_ptr.add((c0 << BITS) | r0 as usize);
                    let e1 = *table_ptr.add((c1 << BITS) | r1 as usize);
                    let e2 = *table_ptr.add((c2 << BITS) | r2 as usize);
                    let e3 = *table_ptr.add((c3 << BITS) | r3 as usize);
                    *r_ptr.add(i) = e0 as u8;
                    *r_ptr.add(i + 1) = e1 as u8;
                    *r_ptr.add(i + 2) = e2 as u8;
                    *r_ptr.add(i + 3) = e3 as u8;
                    s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                    s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                    s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                    s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                }
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let ctx = 1 + usize::from(BAND8_LUT[g_plane[i] as usize]);
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[ctx * TOTAL as usize + r as usize];
                r_plane[i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
            [s0, s1, s2, s3] = state;
        }

        // Decode blue (k=2).
        {
            let g_ptr = g_plane.as_ptr();
            let r_ptr = r_plane.as_ptr();
            let b_ptr = b_plane.as_mut_ptr();
            let mut i = 0usize;
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n == g_plane.len() == r_plane.len() == b_plane.len()`,
                // `c0..c3 in 5..=8`, and `r0..r3 < 4096`.
                unsafe {
                    let g0 = u32::from(DIST8_LUT[*g_ptr.add(i) as usize]);
                    let g1 = u32::from(DIST8_LUT[*g_ptr.add(i + 1) as usize]);
                    let g2 = u32::from(DIST8_LUT[*g_ptr.add(i + 2) as usize]);
                    let g3 = u32::from(DIST8_LUT[*g_ptr.add(i + 3) as usize]);
                    let d0 = u32::from(DIST8_LUT[*r_ptr.add(i) as usize]) * 2;
                    let d1 = u32::from(DIST8_LUT[*r_ptr.add(i + 1) as usize]) * 2;
                    let d2 = u32::from(DIST8_LUT[*r_ptr.add(i + 2) as usize]) * 2;
                    let d3 = u32::from(DIST8_LUT[*r_ptr.add(i + 3) as usize]) * 2;
                    let c0 = 5 + band(g0.max(d0));
                    let c1 = 5 + band(g1.max(d1));
                    let c2 = 5 + band(g2.max(d2));
                    let c3 = 5 + band(g3.max(d3));
                    let r0 = s0 & (TOTAL - 1);
                    let r1 = s1 & (TOTAL - 1);
                    let r2 = s2 & (TOTAL - 1);
                    let r3 = s3 & (TOTAL - 1);
                    let e0 = *table_ptr.add((c0 << BITS) | r0 as usize);
                    let e1 = *table_ptr.add((c1 << BITS) | r1 as usize);
                    let e2 = *table_ptr.add((c2 << BITS) | r2 as usize);
                    let e3 = *table_ptr.add((c3 << BITS) | r3 as usize);
                    *b_ptr.add(i) = e0 as u8;
                    *b_ptr.add(i + 1) = e1 as u8;
                    *b_ptr.add(i + 2) = e2 as u8;
                    *b_ptr.add(i + 3) = e3 as u8;
                    s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                    s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                    s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                    s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                }
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let ctx = model(2, g_plane[i], r_plane[i]);
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[ctx * TOTAL as usize + r as usize];
                b_plane[i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
        }

        for x in state {
            check(x == LOWER, "Bad final paint state")?;
        }
        check(at == bytes, "Trailing paint data")?;
        Ok(())
    }
}

/// WSP4/5/6 41-model and 100-model 4-state rANS codec over 8 attribute lanes.
pub mod context {
    use super::paint::{append16, band, normalize, Table, BITS, LOWER, TOTAL};
    use super::*;

    pub const LANES: [usize; 8] = [3, 5, 7, 8, 9, 11, 10, 12];
    pub const RAW_LANES: [usize; 5] = [0, 1, 2, 4, 6];
    pub const BANKS: usize = 41;
    pub const MINIMUM: usize = 512 * BANKS + 16;
    pub const EXTENDED: usize = 100;
    pub const EXPANDED: usize = EXTENDED * 512 + 16;

    #[inline(always)]
    const fn lane_layout<const DETAIL: bool, const LANE: usize>() -> (usize, usize, usize) {
        if !DETAIL {
            match LANE {
                3 => (0, 5, 1),
                5 => (5, 5, 1),
                7 => (10, 4, 1),
                8 => (14, 4, 1),
                9 => (18, 10, 1),
                11 => (28, 5, 1),
                10 => (33, 4, 1),
                12 => (37, 4, 1),
                _ => unreachable!(),
            }
        } else {
            match LANE {
                3 => (0, 20, 2),
                5 => (20, 10, 1),
                7 => (30, 8, 2),
                8 => (38, 8, 2),
                9 => (46, 20, 2),
                11 => (66, 10, 2),
                10 => (76, 12, 3),
                12 => (88, 12, 3),
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    fn level(b: &[u8], i: usize, split: usize) -> usize {
        if i < split {
            (b[i] & 3) as usize
        } else {
            4
        }
    }

    #[inline(always)]
    fn model<const LANE: usize>(b: &[u8], i: usize, n: usize, split: usize) -> usize {
        let k = level(b, i, split);
        let z = b[5 * n + i];
        match LANE {
            3 => k,
            5 => 5 + k,
            7 => 10 + usize::from(z > 0) + usize::from(z > 3) + usize::from(z > 12),
            8 => 14 + 2 * usize::from(z > 2) + usize::from(b[7 * n + i] != 0),
            9 => 18 + 2 * k + usize::from(b[3 * n + i] != 0),
            11 => {
                if k == 4 {
                    28
                } else {
                    29 + 2 * usize::from(k > 0) + usize::from(b[3 * n + i] > 0)
                }
            }
            10 => 33 + band(distance8(b[11 * n + i] as i32)),
            12 => {
                let d11 = distance8(b[11 * n + i] as i32);
                let d10 = distance8(b[10 * n + i] as i32) * 2;
                37 + band(if d11 > d10 { d11 } else { d10 })
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn detail<const LANE: usize>(b: &[u8], i: usize, n: usize, split: usize, prior: u8) -> usize {
        let k = level(b, i, split);
        let value = model::<LANE>(b, i, n, split);
        match LANE {
            3 => 4 * k + 2 * usize::from(b[4 * n + i] == 254) + usize::from(prior != 0),
            5 => 20 + 2 * k + usize::from(i > 0 && level(b, i - 1, split) == k && b[i] <= 3),
            7 => 30 + 2 * (value - 10) + usize::from(prior != 0),
            8 => 38 + 2 * (value - 14) + usize::from(prior != 0),
            9 => 46 + 2 * (value - 18) + usize::from(prior != 0),
            11 => 66 + 2 * (value - 28) + usize::from(distance8(prior as i32) > 8),
            10 => {
                let d = distance8(prior as i32);
                76 + 3 * (value - 33) + usize::from(d > 2) + usize::from(d > 12)
            }
            12 => {
                let d = distance8(prior as i32);
                88 + 3 * (value - 37) + usize::from(d > 2) + usize::from(d > 12)
            }
            _ => unreachable!(),
        }
    }

    /// Monotone integer search frequency allocator used by WSP6 (`accelerate`).
    pub fn refine(scale: &mut Table) {
        let mut active_idx = [0u8; 256];
        let mut active_h = [0u32; 256];
        let mut m = 0usize;
        let mut n64 = 0u64;
        for (j, &x) in scale.iter().enumerate() {
            if x != 0 {
                active_idx[m] = j as u8;
                active_h[m] = x;
                m += 1;
                n64 += u64::from(x);
            }
        }
        if m == 0 {
            scale[0] = TOTAL;
            return;
        }
        if m == 1 {
            scale[active_idx[0] as usize] = TOTAL;
            return;
        }

        // Exact 45-bit reciprocal for `a / n64` with `a = h * q + n64 / 2 < 2^45` (`q <= 4225`,
        // `n64 <= 256 * u32::MAX < 2^40`, `a * recip < 2^58 < u64::MAX`).
        let half = n64 >> 1;
        let recip = (1u64 << 45) / n64;
        let slots = |value: u32, q: u32| -> u32 {
            let a = u64::from(value) * u64::from(q) + half;
            let mut v = (a * recip) >> 45;
            v += u64::from(a - v * n64 >= n64);
            (v as u32).max(1)
        };

        // Exact bracket: `q - m/2 < S(q) <= q + m`, so `S(TOTAL - m) <= TOTAL < S(TOTAL + ceil(m/2) + 1)`.
        let m32 = m as u32;
        let mut left = TOTAL - m32;
        let mut right = TOTAL + m32.div_ceil(2) + 1;
        while left + 1 < right {
            let q = (left + right) / 2;
            let mut s = 0u32;
            for &x in &active_h[..m] {
                s += slots(x, q);
                if s > TOTAL {
                    break;
                }
            }
            if s <= TOTAL {
                left = q;
            } else {
                right = q;
            }
        }

        let mut active_s = [0u32; 256];
        let mut used = 0u32;
        for k in 0..m {
            let v = slots(active_h[k], left);
            active_s[k] = v;
            used += v;
        }

        let rem = TOTAL - used;
        if rem > 0 {
            if rem <= 4 {
                for _ in 0..rem {
                    let mut best = 0usize;
                    for k in 1..m {
                        if u64::from(active_h[k]) * u64::from(2 * active_s[best] + 1)
                            > u64::from(active_h[best]) * u64::from(2 * active_s[k] + 1)
                        {
                            best = k;
                        }
                    }
                    active_s[best] += 1;
                }
            } else {
                // Exact tie-broken max-heap ordered by `h / (2*s + 1)` desc, original bin index asc.
                let mut heap = [0u8; 256];
                for (k, slot) in heap.iter_mut().enumerate().take(m) {
                    *slot = k as u8;
                }
                let better = |a: usize, b: usize, s: &[u32; 256]| -> bool {
                    let lhs = u64::from(active_h[a]) * u64::from(2 * s[b] + 1);
                    let rhs = u64::from(active_h[b]) * u64::from(2 * s[a] + 1);
                    lhs > rhs || (lhs == rhs && a < b)
                };
                let sift_down = |heap: &mut [u8; 256], mut pos: usize, s: &[u32; 256]| {
                    let item = heap[pos] as usize;
                    loop {
                        let left_c = 2 * pos + 1;
                        if left_c >= m {
                            break;
                        }
                        let right_c = left_c + 1;
                        let best_c = if right_c < m
                            && better(heap[right_c] as usize, heap[left_c] as usize, s)
                        {
                            right_c
                        } else {
                            left_c
                        };
                        if better(heap[best_c] as usize, item, s) {
                            heap[pos] = heap[best_c];
                            pos = best_c;
                        } else {
                            break;
                        }
                    }
                    heap[pos] = item as u8;
                };
                for start in (0..(m / 2)).rev() {
                    sift_down(&mut heap, start, &active_s);
                }
                for _ in 0..rem {
                    let best = heap[0] as usize;
                    active_s[best] += 1;
                    sift_down(&mut heap, 0, &active_s);
                }
            }
        }

        for k in 0..m {
            scale[active_idx[k] as usize] = active_s[k];
        }
    }

    fn count_lane<const DETAIL: bool, const LANE: usize>(
        p: &[u8],
        n: usize,
        split: usize,
        freq: &mut [Table],
        models_out: &mut [u8],
    ) {
        for i in 0..n {
            let m = if DETAIL {
                let prior = if i > 0 { p[LANE * n + i - 1] } else { 0 };
                detail::<LANE>(p, i, n, split, prior)
            } else {
                model::<LANE>(p, i, n, split)
            };
            let mut v = p[LANE * n + i];
            if (LANE == 10 || LANE == 12) && p[11 * n + i] > 127 {
                v = v.wrapping_neg();
            }
            freq[m][v as usize] += 1;
            models_out[i] = m as u8;
        }
    }

    pub fn encode<const DETAIL: bool>(
        residual: &[u8],
        n: usize,
        split: usize,
        tune: bool,
    ) -> Vec<u8> {
        let count = if DETAIL { EXTENDED } else { BANKS };
        let mut freq = vec![[0u32; 256]; count];
        let mut base = vec![[0u32; 256]; count];
        let mut models = vec![0u8; 8 * n];

        count_lane::<DETAIL, 3>(residual, n, split, &mut freq, &mut models[0..n]);
        count_lane::<DETAIL, 5>(residual, n, split, &mut freq, &mut models[n..2 * n]);
        count_lane::<DETAIL, 7>(residual, n, split, &mut freq, &mut models[2 * n..3 * n]);
        count_lane::<DETAIL, 8>(residual, n, split, &mut freq, &mut models[3 * n..4 * n]);
        count_lane::<DETAIL, 9>(residual, n, split, &mut freq, &mut models[4 * n..5 * n]);
        count_lane::<DETAIL, 11>(residual, n, split, &mut freq, &mut models[5 * n..6 * n]);
        count_lane::<DETAIL, 10>(residual, n, split, &mut freq, &mut models[6 * n..7 * n]);
        count_lane::<DETAIL, 12>(residual, n, split, &mut freq, &mut models[7 * n..8 * n]);

        let mut result = Vec::with_capacity(count * 512 + 16 + 4 * n);
        for t in 0..count {
            if tune {
                refine(&mut freq[t]);
            } else {
                normalize(&mut freq[t]);
            }
            let mut sum = 0u32;
            for j in 0..256 {
                append16(&mut result, freq[t][j]);
                base[t][j] = sum;
                sum += freq[t][j];
            }
        }

        let mut state = [LOWER; 4];
        for plane in (0..8usize).rev() {
            let lane_id = LANES[plane];
            let data = &residual[lane_id * n..(lane_id + 1) * n];
            let which = &models[plane * n..(plane + 1) * n];
            let green = &residual[11 * n..12 * n];
            let flip_chroma = lane_id == 10 || lane_id == 12;
            for i in (0..n).rev() {
                let t = which[i] as usize;
                let mut sym = data[i];
                if flip_chroma && green[i] > 127 {
                    sym = sym.wrapping_neg();
                }
                let width = freq[t][sym as usize];
                let x = &mut state[i & 3];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut result, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + base[t][sym as usize];
            }
        }
        for x in state {
            put_u32(&mut result, x);
        }
        result
    }

    /// Pre-sliced disjoint plane pointers for zero-bounds-check context decoding.
    struct PlanePtrs {
        p0: *const u8,
        p3: *const u8,
        p4: *const u8,
        p5: *const u8,
        p7: *const u8,
        p10: *const u8,
        p11: *const u8,
    }

    impl PlanePtrs {
        #[inline(always)]
        unsafe fn from_buf(base: *const u8, n: usize) -> Self {
            Self {
                p0: base,
                p3: base.add(3 * n),
                p4: base.add(4 * n),
                p5: base.add(5 * n),
                p7: base.add(7 * n),
                p10: base.add(10 * n),
                p11: base.add(11 * n),
            }
        }
    }

    /// Compute lane-local model index (for `stride == 1`) or group index (for `DETAIL` `stride > 1`)
    /// using only the planes actually read by `LANE`, with `IN_BASE` specialized to eliminate
    /// per-site `i < split` branches.
    #[inline(always)]
    unsafe fn lane_group_unchecked<const DETAIL: bool, const LANE: usize, const IN_BASE: bool>(
        ptrs: &PlanePtrs,
        i: usize,
        split: usize,
    ) -> usize {
        if !DETAIL {
            match LANE {
                3 | 5 => {
                    if IN_BASE {
                        (*ptrs.p0.add(i) & 3) as usize
                    } else {
                        4
                    }
                }
                7 => {
                    let z = *ptrs.p5.add(i);
                    usize::from(z > 0) + usize::from(z > 3) + usize::from(z > 12)
                }
                8 => 2 * usize::from(*ptrs.p5.add(i) > 2) + usize::from(*ptrs.p7.add(i) != 0),
                9 => {
                    let k = if IN_BASE {
                        (*ptrs.p0.add(i) & 3) as usize
                    } else {
                        4
                    };
                    2 * k + usize::from(*ptrs.p3.add(i) != 0)
                }
                11 => {
                    if !IN_BASE {
                        0
                    } else {
                        let k = (*ptrs.p0.add(i) & 3) as usize;
                        1 + 2 * usize::from(k > 0) + usize::from(*ptrs.p3.add(i) > 0)
                    }
                }
                10 => usize::from(BAND8_LUT[*ptrs.p11.add(i) as usize]),
                12 => {
                    let d11 = u32::from(DIST8_LUT[*ptrs.p11.add(i) as usize]);
                    let d10 = u32::from(DIST8_LUT[*ptrs.p10.add(i) as usize]) * 2;
                    band(d11.max(d10))
                }
                _ => unreachable!(),
            }
        } else {
            match LANE {
                3 => {
                    let k = if IN_BASE {
                        (*ptrs.p0.add(i) & 3) as usize
                    } else {
                        4
                    };
                    2 * k + usize::from(*ptrs.p4.add(i) == 254)
                }
                5 => {
                    if IN_BASE {
                        let b0 = *ptrs.p0.add(i);
                        let k = (b0 & 3) as usize;
                        let same_prev =
                            i > 0 && ((*ptrs.p0.add(i - 1) & 3) as usize == k) && b0 <= 3;
                        2 * k + usize::from(same_prev)
                    } else {
                        8 + usize::from(i > split && *ptrs.p0.add(i) <= 3)
                    }
                }
                7 => {
                    let z = *ptrs.p5.add(i);
                    usize::from(z > 0) + usize::from(z > 3) + usize::from(z > 12)
                }
                8 => 2 * usize::from(*ptrs.p5.add(i) > 2) + usize::from(*ptrs.p7.add(i) != 0),
                9 => {
                    let k = if IN_BASE {
                        (*ptrs.p0.add(i) & 3) as usize
                    } else {
                        4
                    };
                    2 * k + usize::from(*ptrs.p3.add(i) != 0)
                }
                11 => {
                    if !IN_BASE {
                        0
                    } else {
                        let k = (*ptrs.p0.add(i) & 3) as usize;
                        1 + 2 * usize::from(k > 0) + usize::from(*ptrs.p3.add(i) > 0)
                    }
                }
                10 => usize::from(BAND8_LUT[*ptrs.p11.add(i) as usize]),
                12 => {
                    let d11 = u32::from(DIST8_LUT[*ptrs.p11.add(i) as usize]);
                    let d10 = u32::from(DIST8_LUT[*ptrs.p10.add(i) as usize]) * 2;
                    band(d11.max(d10))
                }
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    unsafe fn store_sym_unchecked<const LANE: usize>(
        out_ptr: *mut u8,
        p11_ptr: *const u8,
        i: usize,
        sym: u8,
    ) {
        let v = if (LANE == 10 || LANE == 12) && *p11_ptr.add(i) > 127 {
            sym.wrapping_neg()
        } else {
            sym
        };
        *out_ptr.add(i) = v;
    }

    /// Build flat `[u32; active_models * 4096]` LUT for stride-1 lanes (`!DETAIL` or `DETAIL L5`).
    fn build_stride1_flat(src: &[u8], base_model: usize, active_models: usize, table: &mut [u32]) {
        for lm in 0..active_models {
            let hdr = &src[(base_model + lm) * 512..];
            let dst = &mut table[lm * TOTAL as usize..(lm + 1) * TOTAL as usize];
            let mut sum = 0u32;
            for j in 0..256u32 {
                let off = 2 * j as usize;
                let w = u32::from(hdr[off]) | (u32::from(hdr[off + 1]) << 8);
                if w != 0 {
                    let entry = ((w - 1) << 20) | (sum << 8) | j;
                    dst[sum as usize..(sum + w) as usize].fill(entry);
                    sum += w;
                }
            }
        }
    }

    /// Build compact L1-friendly packed `[u16; groups * 4096]` symbol table +
    /// `[u32; active_models * 256]` `(width << 16) | cdf` params for `DETAIL` stride-2 lanes.
    fn build_stride2_compact(
        src: &[u8],
        base_model: usize,
        active_models: usize,
        sym_lut: &mut [u16],
        params: &mut [u32],
    ) {
        let groups = active_models / 2;
        for g in 0..groups {
            let m0 = 2 * g;
            let m1 = m0 + 1;
            let h0 = &src[(base_model + m0) * 512..];
            let h1 = &src[(base_model + m1) * 512..];
            let (p0, p1) = params[m0 * 256..(m1 + 1) * 256].split_at_mut(256);
            let dst = &mut sym_lut[g * TOTAL as usize..(g + 1) * TOTAL as usize];
            let (mut j0, mut rem0, mut s0, mut sym0) = (0usize, 0usize, 0u32, 0u16);
            let (mut j1, mut rem1, mut s1, mut sym1) = (0usize, 0usize, 0u32, 0u16);
            let mut pos = 0usize;
            while pos < TOTAL as usize {
                while rem0 == 0 {
                    let w = usize::from(u16::from_le_bytes([h0[2 * j0], h0[2 * j0 + 1]]));
                    if w != 0 {
                        rem0 = w;
                        p0[j0] = ((w as u32) << 16) | s0;
                        sym0 = j0 as u16;
                        s0 += w as u32;
                    }
                    j0 += 1;
                }
                while rem1 == 0 {
                    let w = usize::from(u16::from_le_bytes([h1[2 * j1], h1[2 * j1 + 1]]));
                    if w != 0 {
                        rem1 = w;
                        p1[j1] = ((w as u32) << 16) | s1;
                        sym1 = (j1 as u16) << 8;
                        s1 += w as u32;
                    }
                    j1 += 1;
                }
                let run = rem0.min(rem1);
                dst[pos..pos + run].fill(sym0 | sym1);
                rem0 -= run;
                rem1 -= run;
                pos += run;
            }
        }
    }

    /// Build compact packed `[u32; groups * 4096]` symbol table (`sym0 | sym1<<8 | sym2<<16`) +
    /// `[u32; active_models * 256]` `(width << 16) | cdf` params for `DETAIL` stride-3 lanes.
    fn build_stride3_compact(
        src: &[u8],
        base_model: usize,
        active_models: usize,
        sym_lut: &mut [u32],
        params: &mut [u32],
    ) {
        let groups = active_models / 3;
        for g in 0..groups {
            let m0 = 3 * g;
            let m1 = m0 + 1;
            let m2 = m0 + 2;
            let h0 = &src[(base_model + m0) * 512..];
            let h1 = &src[(base_model + m1) * 512..];
            let h2 = &src[(base_model + m2) * 512..];
            let dst = &mut sym_lut[g * TOTAL as usize..(g + 1) * TOTAL as usize];
            let (mut j0, mut rem0, mut s0, mut sym0) = (0usize, 0usize, 0u32, 0u32);
            let (mut j1, mut rem1, mut s1, mut sym1) = (0usize, 0usize, 0u32, 0u32);
            let (mut j2, mut rem2, mut s2, mut sym2) = (0usize, 0usize, 0u32, 0u32);
            let mut pos = 0usize;
            while pos < TOTAL as usize {
                while rem0 == 0 {
                    let w = usize::from(u16::from_le_bytes([h0[2 * j0], h0[2 * j0 + 1]]));
                    if w != 0 {
                        rem0 = w;
                        params[m0 * 256 + j0] = ((w as u32) << 16) | s0;
                        sym0 = j0 as u32;
                        s0 += w as u32;
                    }
                    j0 += 1;
                }
                while rem1 == 0 {
                    let w = usize::from(u16::from_le_bytes([h1[2 * j1], h1[2 * j1 + 1]]));
                    if w != 0 {
                        rem1 = w;
                        params[m1 * 256 + j1] = ((w as u32) << 16) | s1;
                        sym1 = (j1 as u32) << 8;
                        s1 += w as u32;
                    }
                    j1 += 1;
                }
                while rem2 == 0 {
                    let w = usize::from(u16::from_le_bytes([h2[2 * j2], h2[2 * j2 + 1]]));
                    if w != 0 {
                        rem2 = w;
                        params[m2 * 256 + j2] = ((w as u32) << 16) | s2;
                        sym2 = (j2 as u32) << 16;
                        s2 += w as u32;
                    }
                    j2 += 1;
                }
                let run = rem0.min(rem1).min(rem2);
                dst[pos..pos + run].fill(sym0 | sym1 | sym2);
                rem0 -= run;
                rem1 -= run;
                rem2 -= run;
                pos += run;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_stride1_range<const DETAIL: bool, const LANE: usize, const IN_BASE: bool>(
        src: &[u8],
        at: usize,
        size: &mut usize,
        table_ptr: *const u32,
        ptrs: &PlanePtrs,
        out_ptr: *mut u8,
        split: usize,
        mut i: usize,
        stop: usize,
        state: &mut [u32; 4],
    ) -> Result<()> {
        if i >= stop {
            return Ok(());
        }
        while i < stop && (i & 3) != 0 {
            let m = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i, split);
            let x = &mut state[i & 3];
            let r = *x & (TOTAL - 1);
            let e = *table_ptr.add((m << BITS) | r as usize);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i, e as u8);
            *x = ((e >> 20) + 1) * (*x >> BITS) + r - ((e >> 8) & (TOTAL - 1));
            refill1(src, size, x);
            check(*size >= at, "Truncated context data")?;
            i += 1;
        }
        let [mut s0, mut s1, mut s2, mut s3] = *state;
        while i + 4 <= stop {
            let m0 = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i, split);
            let m1 = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i + 1, split);
            let m2 = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i + 2, split);
            let m3 = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i + 3, split);
            let r0 = s0 & (TOTAL - 1);
            let r1 = s1 & (TOTAL - 1);
            let r2 = s2 & (TOTAL - 1);
            let r3 = s3 & (TOTAL - 1);
            let e0 = *table_ptr.add((m0 << BITS) | r0 as usize);
            let e1 = *table_ptr.add((m1 << BITS) | r1 as usize);
            let e2 = *table_ptr.add((m2 << BITS) | r2 as usize);
            let e3 = *table_ptr.add((m3 << BITS) | r3 as usize);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i, e0 as u8);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 1, e1 as u8);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 2, e2 as u8);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 3, e3 as u8);
            s0 = pin_gpr(((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1)));
            s1 = pin_gpr(((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1)));
            s2 = pin_gpr(((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1)));
            s3 = pin_gpr(((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1)));
            refill4(src, size, &mut s0, &mut s1, &mut s2, &mut s3);
            check(*size >= at, "Truncated context data")?;
            i += 4;
        }
        *state = [s0, s1, s2, s3];
        while i < stop {
            let m = lane_group_unchecked::<DETAIL, LANE, IN_BASE>(ptrs, i, split);
            let x = &mut state[i & 3];
            let r = *x & (TOTAL - 1);
            let e = *table_ptr.add((m << BITS) | r as usize);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i, e as u8);
            *x = ((e >> 20) + 1) * (*x >> BITS) + r - ((e >> 8) & (TOTAL - 1));
            refill1(src, size, x);
            check(*size >= at, "Truncated context data")?;
            i += 1;
        }
        Ok(())
    }

    #[inline(always)]
    fn prior_sel2<const LANE: usize>(prior: u8) -> usize {
        if LANE == 11 {
            usize::from(prior.wrapping_add(8) > 16)
        } else {
            usize::from(prior != 0)
        }
    }

    #[inline(always)]
    fn prior_sel3(prior: u8) -> usize {
        usize::from(prior.wrapping_add(2) > 4) + usize::from(prior.wrapping_add(12) > 24)
    }

    /// 3-phase decoupled `DETAIL` stride-2 decoder:
    /// Phase A loads 4 packed `u16` `(sym_a | sym_b<<8)` words in parallel,
    /// Phase B resolves the 4-step `prior` chain in registers only (zero memory/mul),
    /// Phase C fetches compact L1 `params` and updates all 4 states + `refill4` in parallel.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_detail2_range<const LANE: usize, const IN_BASE: bool>(
        src: &[u8],
        at: usize,
        size: &mut usize,
        sym_ptr: *const u16,
        params_ptr: *const u32,
        ptrs: &PlanePtrs,
        out_ptr: *mut u8,
        split: usize,
        mut i: usize,
        stop: usize,
        prior: &mut u8,
        state: &mut [u32; 4],
    ) -> Result<()> {
        if i >= stop {
            return Ok(());
        }
        let mut pr = *prior;
        while i < stop && (i & 3) != 0 {
            let g = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i, split);
            let x = &mut state[i & 3];
            let r = *x & (TOTAL - 1);
            let packed = u32::from(*sym_ptr.add((g << BITS) | r as usize));
            let sel = prior_sel2::<LANE>(pr);
            let sym = (packed >> (sel << 3)) as u8;
            pr = sym;
            let param = *params_ptr.add(((2 * g + sel) << 8) | usize::from(sym));
            *out_ptr.add(i) = sym;
            *x = (param >> 16) * (*x >> BITS) + r - (param & 0xFFFF);
            refill1(src, size, x);
            check(*size >= at, "Truncated context data")?;
            i += 1;
        }
        let [mut s0, mut s1, mut s2, mut s3] = *state;
        while i + 4 <= stop {
            // Phase A: independent group + packed u16 symbol loads.
            let g0 = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i, split);
            let g1 = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i + 1, split);
            let g2 = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i + 2, split);
            let g3 = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i + 3, split);
            let r0 = s0 & (TOTAL - 1);
            let r1 = s1 & (TOTAL - 1);
            let r2 = s2 & (TOTAL - 1);
            let r3 = s3 & (TOTAL - 1);
            let w0 = u32::from(*sym_ptr.add((g0 << BITS) | r0 as usize));
            let w1 = u32::from(*sym_ptr.add((g1 << BITS) | r1 as usize));
            let w2 = u32::from(*sym_ptr.add((g2 << BITS) | r2 as usize));
            let w3 = u32::from(*sym_ptr.add((g3 << BITS) | r3 as usize));

            // Phase B: register-only 4-step `prior` select chain.
            let sel0 = prior_sel2::<LANE>(pr);
            let sym0 = (w0 >> (sel0 << 3)) as u8;
            let sel1 = prior_sel2::<LANE>(sym0);
            let sym1 = (w1 >> (sel1 << 3)) as u8;
            let sel2 = prior_sel2::<LANE>(sym1);
            let sym2 = (w2 >> (sel2 << 3)) as u8;
            let sel3 = prior_sel2::<LANE>(sym2);
            let sym3 = (w3 >> (sel3 << 3)) as u8;
            pr = sym3;

            // Phase C: parallel L1 param loads, stores, scalar GPR state updates, and refill.
            let p0 = *params_ptr.add(((2 * g0 + sel0) << 8) | usize::from(sym0));
            let p1 = *params_ptr.add(((2 * g1 + sel1) << 8) | usize::from(sym1));
            let p2 = *params_ptr.add(((2 * g2 + sel2) << 8) | usize::from(sym2));
            let p3 = *params_ptr.add(((2 * g3 + sel3) << 8) | usize::from(sym3));
            *out_ptr.add(i) = sym0;
            *out_ptr.add(i + 1) = sym1;
            *out_ptr.add(i + 2) = sym2;
            *out_ptr.add(i + 3) = sym3;
            s0 = pin_gpr((p0 >> 16) * (s0 >> BITS) + r0 - (p0 & 0xFFFF));
            s1 = pin_gpr((p1 >> 16) * (s1 >> BITS) + r1 - (p1 & 0xFFFF));
            s2 = pin_gpr((p2 >> 16) * (s2 >> BITS) + r2 - (p2 & 0xFFFF));
            s3 = pin_gpr((p3 >> 16) * (s3 >> BITS) + r3 - (p3 & 0xFFFF));
            refill4(src, size, &mut s0, &mut s1, &mut s2, &mut s3);
            check(*size >= at, "Truncated context data")?;
            i += 4;
        }
        *state = [s0, s1, s2, s3];
        while i < stop {
            let g = lane_group_unchecked::<true, LANE, IN_BASE>(ptrs, i, split);
            let x = &mut state[i & 3];
            let r = *x & (TOTAL - 1);
            let packed = u32::from(*sym_ptr.add((g << BITS) | r as usize));
            let sel = prior_sel2::<LANE>(pr);
            let sym = (packed >> (sel << 3)) as u8;
            pr = sym;
            let param = *params_ptr.add(((2 * g + sel) << 8) | usize::from(sym));
            *out_ptr.add(i) = sym;
            *x = (param >> 16) * (*x >> BITS) + r - (param & 0xFFFF);
            refill1(src, size, x);
            check(*size >= at, "Truncated context data")?;
            i += 1;
        }
        *prior = pr;
        Ok(())
    }

    /// 3-phase decoupled `DETAIL` stride-3 decoder (`LANE == 10` or `12`, chroma-sign flip).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_detail3_range<const LANE: usize>(
        src: &[u8],
        at: usize,
        size: &mut usize,
        sym_ptr: *const u32,
        params_ptr: *const u32,
        ptrs: &PlanePtrs,
        out_ptr: *mut u8,
        stop: usize,
        state: &mut [u32; 4],
    ) -> Result<()> {
        let mut pr = 0u8;
        let mut i = 0usize;
        let [mut s0, mut s1, mut s2, mut s3] = *state;
        while i + 4 <= stop {
            // Phase A: independent group + packed u32 symbol loads.
            let g0 = lane_group_unchecked::<true, LANE, true>(ptrs, i, 0);
            let g1 = lane_group_unchecked::<true, LANE, true>(ptrs, i + 1, 0);
            let g2 = lane_group_unchecked::<true, LANE, true>(ptrs, i + 2, 0);
            let g3 = lane_group_unchecked::<true, LANE, true>(ptrs, i + 3, 0);
            let r0 = s0 & (TOTAL - 1);
            let r1 = s1 & (TOTAL - 1);
            let r2 = s2 & (TOTAL - 1);
            let r3 = s3 & (TOTAL - 1);
            let w0 = *sym_ptr.add((g0 << BITS) | r0 as usize);
            let w1 = *sym_ptr.add((g1 << BITS) | r1 as usize);
            let w2 = *sym_ptr.add((g2 << BITS) | r2 as usize);
            let w3 = *sym_ptr.add((g3 << BITS) | r3 as usize);

            // Phase B: register-only 4-step `prior` select chain.
            let sel0 = prior_sel3(pr);
            let sym0 = (w0 >> (sel0 << 3)) as u8;
            let sel1 = prior_sel3(sym0);
            let sym1 = (w1 >> (sel1 << 3)) as u8;
            let sel2 = prior_sel3(sym1);
            let sym2 = (w2 >> (sel2 << 3)) as u8;
            let sel3 = prior_sel3(sym2);
            let sym3 = (w3 >> (sel3 << 3)) as u8;
            pr = sym3;

            // Phase C: parallel L1 param loads, chroma-flipped stores, scalar GPR state updates.
            let p0 = *params_ptr.add(((3 * g0 + sel0) << 8) | usize::from(sym0));
            let p1 = *params_ptr.add(((3 * g1 + sel1) << 8) | usize::from(sym1));
            let p2 = *params_ptr.add(((3 * g2 + sel2) << 8) | usize::from(sym2));
            let p3 = *params_ptr.add(((3 * g3 + sel3) << 8) | usize::from(sym3));
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i, sym0);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 1, sym1);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 2, sym2);
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i + 3, sym3);
            s0 = pin_gpr((p0 >> 16) * (s0 >> BITS) + r0 - (p0 & 0xFFFF));
            s1 = pin_gpr((p1 >> 16) * (s1 >> BITS) + r1 - (p1 & 0xFFFF));
            s2 = pin_gpr((p2 >> 16) * (s2 >> BITS) + r2 - (p2 & 0xFFFF));
            s3 = pin_gpr((p3 >> 16) * (s3 >> BITS) + r3 - (p3 & 0xFFFF));
            refill4(src, size, &mut s0, &mut s1, &mut s2, &mut s3);
            check(*size >= at, "Truncated context data")?;
            i += 4;
        }
        *state = [s0, s1, s2, s3];
        while i < stop {
            let g = lane_group_unchecked::<true, LANE, true>(ptrs, i, 0);
            let x = &mut state[i & 3];
            let r = *x & (TOTAL - 1);
            let packed = *sym_ptr.add((g << BITS) | r as usize);
            let sel = prior_sel3(pr);
            let sym = (packed >> (sel << 3)) as u8;
            pr = sym;
            let param = *params_ptr.add(((3 * g + sel) << 8) | usize::from(sym));
            store_sym_unchecked::<LANE>(out_ptr, ptrs.p11, i, sym);
            *x = (param >> 16) * (*x >> BITS) + r - (param & 0xFFFF);
            refill1(src, size, x);
            check(*size >= at, "Truncated context data")?;
            i += 1;
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_lane<const DETAIL: bool, const LANE: usize>(
        src: &[u8],
        at: usize,
        size: &mut usize,
        table: &mut [u32],
        blank: &[bool],
        p: &mut [u8],
        n: usize,
        split: usize,
        state: &mut [u32; 4],
    ) -> Result<()> {
        let (base_model, num_models, stride) = lane_layout::<DETAIL, LANE>();
        let lane_blank = &blank[base_model..base_model + num_models];

        // If every model in this lane is deterministic zero (freq[0] == 4096), skip table build & decode.
        if lane_blank.iter().all(|&b| b) {
            p[LANE * n..LANE * n + n].fill(0);
            return Ok(());
        }

        let mut stop = n;
        let mut active_models = num_models;
        if LANE == 3 || LANE == 9 {
            let tail_models = if DETAIL {
                4
            } else if LANE == 3 {
                1
            } else {
                2
            };
            let tail_start = num_models - tail_models;
            if lane_blank[tail_start..num_models].iter().all(|&b| b) {
                stop = split;
                p[LANE * n + stop..LANE * n + n].fill(0);
                active_models = tail_start;
            }
        }

        if stop == 0 {
            return Ok(());
        }

        // SAFETY: `decode` verified `split <= n` and `p.len() >= 13 * n`. Every lane writes only
        // to `p[LANE * n .. (LANE + 1) * n]` and reads only strictly disjoint planes.
        let base_ptr = p.as_mut_ptr();
        let ptrs = unsafe { PlanePtrs::from_buf(base_ptr.cast_const(), n) };
        let out_ptr = unsafe { base_ptr.add(LANE * n) };
        let base_stop = split.min(stop);

        if !DETAIL || LANE == 5 {
            assert!(table.len() >= active_models * TOTAL as usize);
            build_stride1_flat(src, base_model, active_models, table);
            let table_ptr = table.as_ptr();
            // SAFETY: `table.len() >= active_models * 4096`, `base_stop <= split <= n`, `stop <= n`,
            // and `LANE` never writes to any plane read by `lane_group_unchecked`.
            unsafe {
                if LANE == 7 || LANE == 8 || LANE == 10 || LANE == 12 {
                    decode_stride1_range::<DETAIL, LANE, true>(
                        src, at, size, table_ptr, &ptrs, out_ptr, split, 0, stop, state,
                    )?;
                } else {
                    decode_stride1_range::<DETAIL, LANE, true>(
                        src, at, size, table_ptr, &ptrs, out_ptr, split, 0, base_stop, state,
                    )?;
                    decode_stride1_range::<DETAIL, LANE, false>(
                        src, at, size, table_ptr, &ptrs, out_ptr, split, base_stop, stop, state,
                    )?;
                }
            }
            return Ok(());
        }

        if stride == 2 {
            let groups = active_models / 2;
            let sym_u32_words = groups * (TOTAL as usize / 2);
            let param_words = active_models * 256;
            assert!(table.len() >= sym_u32_words + param_words);
            let (sym_raw, rest) = table.split_at_mut(sym_u32_words);
            let params = &mut rest[..param_words];
            // SAFETY: `sym_raw` is aligned to 4 bytes (`>= align_of::<u16>()`) and exclusively borrowed.
            let sym_lut: &mut [u16] = unsafe {
                core::slice::from_raw_parts_mut(
                    sym_raw.as_mut_ptr().cast::<u16>(),
                    groups * TOTAL as usize,
                )
            };
            build_stride2_compact(src, base_model, active_models, sym_lut, params);
            let sym_ptr = sym_lut.as_ptr();
            let params_ptr = params.as_ptr();
            let mut prior = 0u8;
            // SAFETY: `sym_lut.len() == groups * 4096`, `params.len() == active_models * 256`,
            // `base_stop <= split <= n`, `stop <= n`, and output plane is disjoint from read planes.
            unsafe {
                if LANE == 7 || LANE == 8 {
                    decode_detail2_range::<LANE, true>(
                        src, at, size, sym_ptr, params_ptr, &ptrs, out_ptr, split, 0, stop,
                        &mut prior, state,
                    )?;
                } else {
                    decode_detail2_range::<LANE, true>(
                        src, at, size, sym_ptr, params_ptr, &ptrs, out_ptr, split, 0, base_stop,
                        &mut prior, state,
                    )?;
                    decode_detail2_range::<LANE, false>(
                        src, at, size, sym_ptr, params_ptr, &ptrs, out_ptr, split, base_stop, stop,
                        &mut prior, state,
                    )?;
                }
            }
            return Ok(());
        }

        // `DETAIL` stride == 3 (`LANE == 10` or `LANE == 12`).
        let groups = active_models / 3;
        let sym_words = groups * TOTAL as usize;
        let param_words = active_models * 256;
        assert!(table.len() >= sym_words + param_words);
        let (sym_lut, rest) = table.split_at_mut(sym_words);
        let params = &mut rest[..param_words];
        build_stride3_compact(src, base_model, active_models, sym_lut, params);
        // SAFETY: `sym_lut.len() == groups * 4096`, `params.len() == active_models * 256`,
        // `stop <= n`, and output plane (`10` or `12`) is disjoint from read planes (`11`, `10`).
        unsafe {
            decode_detail3_range::<LANE>(
                src,
                at,
                size,
                sym_lut.as_ptr(),
                params.as_ptr(),
                &ptrs,
                out_ptr,
                stop,
                state,
            )?;
        }
        Ok(())
    }

    pub fn decode<const DETAIL: bool>(
        src: &[u8],
        p: &mut [u8],
        n: usize,
        split: usize,
        scratch: Option<&mut Vec<u32>>,
    ) -> Result<()> {
        check(
            split <= n && n.checked_mul(13).is_some_and(|need| p.len() >= need),
            "Bad context buffer",
        )?;
        let count = if DETAIL { EXTENDED } else { BANKS };
        let min_bytes = count * 512 + 16;
        let max_bytes = n
            .checked_mul(16)
            .and_then(|v| min_bytes.checked_add(v))
            .ok_or(crate::Error::Invalid("Bad context length"))?;
        let mut size = src.len();
        check(
            size >= min_bytes && size <= max_bytes && (size & 1) == 0,
            "Bad context length",
        )?;

        // Validate all frequency tables up front and detect deterministic zero models.
        let mut blank = [false; EXTENDED];
        let mut at = 0usize;
        for blank_slot in blank.iter_mut().take(count) {
            let mut sum = 0u32;
            for j in 0..256u32 {
                let width = u32::from(src[at]) | (u32::from(src[at + 1]) << 8);
                at += 2;
                check(sum + width <= TOTAL, "Bad context frequency")?;
                if j == 0 && width == TOTAL {
                    *blank_slot = true;
                }
                sum += width;
            }
            check(sum == TOTAL, "Incomplete context table")?;
        }

        size -= 16;
        let mut state = [0u32; 4];
        for (j, s) in state.iter_mut().enumerate() {
            *s = read_u32(src, size + 4 * j);
            check(*s >= LOWER, "Bad initial context state")?;
        }

        // Compact lane-local L2-resident scratch (at most 10 flat models = 160 KiB for L5/!DETAIL,
        // and <= 100 KiB for compact DETAIL stride-2/stride-3 symbol+param tables).
        let need_table = TOTAL as usize * 10;
        let mut local = Vec::new();
        let table: &mut [u32] = match scratch {
            Some(buf) => {
                if buf.len() < need_table {
                    buf.resize(need_table, 0);
                }
                &mut buf[..need_table]
            }
            None => {
                local.resize(need_table, 0);
                &mut local[..need_table]
            }
        };

        decode_lane::<DETAIL, 3>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 5>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 7>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 8>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 9>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 11>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 10>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 12>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;

        check(size == at, "Trailing context data")?;
        for x in state {
            check(x == LOWER, "Bad final context state")?;
        }
        Ok(())
    }
}

/// WSP6 1,136-model, 8-state static binary rANS tree coder.
pub mod batch {
    use super::paint::{append16, BITS, LOWER, TOTAL};
    use super::*;

    /// Total binary decision models (`816 + 4*32 + 7*4 + 3 + 160 + 1`).
    pub const DECISIONS: usize = 1136;
    const CUT_BYTES: usize = DECISIONS * 2;
    const STATE_BYTES: usize = 8 * 4;

    pub struct BatchEncoder {
        tokens: Vec<u16>,
    }

    impl BatchEncoder {
        pub fn new() -> Self {
            Self { tokens: Vec::new() }
        }

        #[inline(always)]
        pub fn bit(&mut self, index: usize, v: bool) -> bool {
            self.tokens.push((index * 2 + usize::from(v)) as u16);
            v
        }

        pub fn finish(self) -> Vec<u8> {
            let mut freq = vec![0u32; 2 * DECISIONS];
            for &tok in &self.tokens {
                freq[tok as usize] += 1;
            }
            let mut cut = vec![0u16; DECISIONS];
            let mut data = Vec::with_capacity(CUT_BYTES + self.tokens.len() / 4 + STATE_BYTES);
            for j in 0..DECISIONS {
                let b = freq[2 * j];
                let a = freq[2 * j + 1];
                let c = if a == 0 {
                    0u32
                } else if b == 0 {
                    TOTAL
                } else {
                    let sum = u64::from(a) + u64::from(b);
                    let scaled = ((u64::from(a) * u64::from(TOTAL) + sum / 2) / sum) as u32;
                    scaled.clamp(1, TOTAL - 1)
                };
                cut[j] = c as u16;
                append16(&mut data, c);
            }
            let mut state = [LOWER; 8];
            for (i, &tok) in self.tokens.iter().enumerate().rev() {
                let p = u32::from(cut[(tok >> 1) as usize]);
                let v = (tok & 1) != 0;
                let width = if v { p } else { TOTAL - p };
                let x = &mut state[i & 7];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut data, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + if v { 0 } else { p };
            }
            for x in state {
                put_u32(&mut data, x);
            }
            data
        }
    }

    impl Default for BatchEncoder {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct BatchDecoder<'a> {
        state: [u32; 8],
        cut: [u16; DECISIONS],
        src: &'a [u8],
        pos: usize,
        cursor: usize,
        fast: bool,
        failed: bool,
    }

    impl<'a> BatchDecoder<'a> {
        pub fn new(src: &'a [u8]) -> Result<Self> {
            check(
                src.len() >= CUT_BYTES + STATE_BYTES && (src.len() & 1) == 0,
                "Short batch",
            )?;
            let mut cut = [0u16; DECISIONS];
            for (j, slot) in cut.iter_mut().enumerate() {
                let c = u16::from_le_bytes([src[2 * j], src[2 * j + 1]]);
                check(u32::from(c) <= TOTAL, "Bad split frequency")?;
                *slot = c;
            }
            let pos = src.len() - STATE_BYTES;
            let mut state = [0u32; 8];
            for (j, s) in state.iter_mut().enumerate() {
                let v = read_u32(src, pos + 4 * j);
                check(v >= LOWER, "Bad batch state")?;
                *s = v;
            }
            let fast = pos >= CUT_BYTES + 16;
            Ok(Self {
                state,
                cut,
                src,
                pos,
                cursor: 0,
                fast,
                failed: false,
            })
        }

        /// Returns `true` when all non-empty root tile ink-presence models
        /// (`root_state in 1..=3`, `top == 0`, `left == 0`) are deterministic zero.
        #[inline]
        pub fn ink_roots_all_zero(&self) -> bool {
            self.cut[788] == 0 && self.cut[792] == 0 && self.cut[796] == 0
        }

        /// Refill any of the 8 states below `LOWER` in ascending lane order `0..8`.
        ///
        /// Caller guarantees `self.pos >= CUT_BYTES + 16` (so at most 8 * 2 = 16 bytes
        /// are consumed without underflowing `CUT_BYTES`).
        #[inline(always)]
        fn flush_deferred(&mut self) {
            #[cfg(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2"
            ))]
            let (m0, m1) = {
                #[cfg(target_arch = "x86")]
                use core::arch::x86::*;
                #[cfg(target_arch = "x86_64")]
                use core::arch::x86_64::*;
                // SAFETY: `self.state` is `[u32; 8]` (32 bytes); SSE2 is enabled at compile time.
                unsafe {
                    let ptr = self.state.as_ptr().cast::<__m128i>();
                    let v0 = _mm_loadu_si128(ptr);
                    let v1 = _mm_loadu_si128(ptr.add(1));
                    let z = _mm_setzero_si128();
                    let n0 = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(v0), z);
                    let n1 = _mm_cmpeq_epi32(_mm_srli_epi32::<16>(v1), z);
                    (
                        _mm_movemask_ps(_mm_castsi128_ps(n0)) as u32,
                        _mm_movemask_ps(_mm_castsi128_ps(n1)) as u32,
                    )
                }
            };
            #[cfg(not(all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2"
            )))]
            let (m0, m1) = (
                u32::from(self.state[0] < LOWER)
                    | (u32::from(self.state[1] < LOWER) << 1)
                    | (u32::from(self.state[2] < LOWER) << 2)
                    | (u32::from(self.state[3] < LOWER) << 3),
                u32::from(self.state[4] < LOWER)
                    | (u32::from(self.state[5] < LOWER) << 1)
                    | (u32::from(self.state[6] < LOWER) << 2)
                    | (u32::from(self.state[7] < LOWER) << 3),
            );

            if (m0 | m1) == 0 {
                return;
            }
            self.flush_deferred_slow(m0, m1);
        }

        #[cold]
        #[inline(never)]
        fn flush_deferred_slow(&mut self, m0: u32, m1: u32) {
            let mut p = self.pos;
            let src = self.src;
            let mut m = m0 | (m1 << 4);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                p -= 2;
                // SAFETY: `self.pos >= CUT_BYTES + 16` at entry and loop runs at most 8 times,
                // so `p >= CUT_BYTES` and `p + 2 <= src.len()`.
                let extra = unsafe {
                    u32::from(u16::from_le_bytes([
                        *src.get_unchecked(p),
                        *src.get_unchecked(p + 1),
                    ]))
                };
                self.state[lane] = (self.state[lane] << 16) | extra;
            }
            self.pos = p;
            self.fast = p >= CUT_BYTES + 16;
        }

        #[cold]
        #[inline(never)]
        fn bit_slow(&mut self, index: usize) -> Result<bool> {
            if self.failed {
                return Err(crate::Error::Invalid("Short batch"));
            }
            check(index < DECISIONS, "Bad split model")?;
            let w = u32::from(self.cut[index]);
            let lane = self.cursor & 7;
            self.cursor = self.cursor.wrapping_add(1);
            if (w & (TOTAL - 1)) == 0 {
                return Ok(w != 0);
            }
            let x = &mut self.state[lane];
            let r = *x & (TOTAL - 1);
            let yes = r < w;
            *x = (*x >> BITS) * (if yes { w } else { TOTAL - w }) + r - if yes { 0 } else { w };
            let peek = u32::from(u16::from_le_bytes([
                self.src[self.pos - 2],
                self.src[self.pos - 1],
            ]));
            let refill = *x < LOWER;
            self.pos -= 2 * usize::from(refill);
            if self.pos < CUT_BYTES {
                self.failed = true;
                return Err(crate::Error::Invalid("Short batch"));
            }
            *x = if refill { (*x << 16) | peek } else { *x };
            Ok(yes)
        }

        #[inline(always)]
        pub fn bit(&mut self, index: usize) -> Result<bool> {
            if !self.fast {
                return self.bit_slow(index);
            }
            if index >= DECISIONS {
                return Err(crate::Error::Invalid("Bad split model"));
            }
            // SAFETY: `index < DECISIONS == self.cut.len()`.
            let w = u32::from(unsafe { *self.cut.get_unchecked(index) });
            let lane = self.cursor & 7;
            self.cursor = self.cursor.wrapping_add(1);
            // Deterministic splits advance the lane cursor without touching state or refill.
            let yes = if (w & (TOTAL - 1)) == 0 {
                w != 0
            } else {
                let x = &mut self.state[lane];
                let r = *x & (TOTAL - 1);
                let yes = r < w;
                *x = (*x >> BITS) * (if yes { w } else { TOTAL - w }) + r - if yes { 0 } else { w };
                yes
            };
            if lane == 7 {
                self.flush_deferred();
            }
            Ok(yes)
        }

        pub fn finish(mut self) -> Result<()> {
            if self.fast && (self.cursor & 7) != 0 {
                self.flush_deferred();
            }
            check(!self.failed && self.pos == CUT_BYTES, "Long batch")?;
            for x in self.state {
                check(x == LOWER, "Bad batch tail")?;
            }
            Ok(())
        }
    }
}
