use alloc::vec;
use alloc::vec::Vec;

use crate::error::{check, Result};
use crate::wire::{put_u32, read_u32, Options};

/// 16-byte registered splat record.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Point {
    pub x: u16,
    pub y: u16,
    pub z: u16,
    pub dx: u8,
    pub dy: u8,
    pub major: u8,
    pub minor: u8,
    pub angle: u8,
    pub thickness: u8,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Point {
    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self {
            x: u16::from_le_bytes([b[0], b[1]]),
            y: u16::from_le_bytes([b[2], b[3]]),
            z: u16::from_le_bytes([b[4], b[5]]),
            dx: b[6],
            dy: b[7],
            major: b[8],
            minor: b[9],
            angle: b[10],
            thickness: b[11],
            r: b[12],
            g: b[13],
            b: b[14],
            a: b[15],
        }
    }

    #[inline]
    pub fn write_le_bytes(&self, out: &mut [u8; 16]) {
        out[0..2].copy_from_slice(&self.x.to_le_bytes());
        out[2..4].copy_from_slice(&self.y.to_le_bytes());
        out[4..6].copy_from_slice(&self.z.to_le_bytes());
        out[6] = self.dx;
        out[7] = self.dy;
        out[8] = self.major;
        out[9] = self.minor;
        out[10] = self.angle;
        out[11] = self.thickness;
        out[12] = self.r;
        out[13] = self.g;
        out[14] = self.b;
        out[15] = self.a;
    }

    /// Access record byte `l` (`0..16`, matching `((uint8_t*)&p)[l]` on little-endian;
    /// returns `0` for `l >= 16`).
    #[inline]
    pub fn byte(&self, l: usize) -> u8 {
        match l {
            0 => self.x as u8,
            1 => (self.x >> 8) as u8,
            2 => self.y as u8,
            3 => (self.y >> 8) as u8,
            4 => self.z as u8,
            5 => (self.z >> 8) as u8,
            6 => self.dx,
            7 => self.dy,
            8 => self.major,
            9 => self.minor,
            10 => self.angle,
            11 => self.thickness,
            12 => self.r,
            13 => self.g,
            14 => self.b,
            15 => self.a,
            _ => 0,
        }
    }

    /// Set record byte `l` (`0..16`; no-op for `l >= 16`).
    #[inline]
    pub fn set_byte(&mut self, l: usize, v: u8) {
        match l {
            0 => self.x = (self.x & 0xFF00) | u16::from(v),
            1 => self.x = (self.x & 0x00FF) | (u16::from(v) << 8),
            2 => self.y = (self.y & 0xFF00) | u16::from(v),
            3 => self.y = (self.y & 0x00FF) | (u16::from(v) << 8),
            4 => self.z = (self.z & 0xFF00) | u16::from(v),
            5 => self.z = (self.z & 0x00FF) | (u16::from(v) << 8),
            6 => self.dx = v,
            7 => self.dy = v,
            8 => self.major = v,
            9 => self.minor = v,
            10 => self.angle = v,
            11 => self.thickness = v,
            12 => self.r = v,
            13 => self.g = v,
            14 => self.b = v,
            15 => self.a = v,
            _ => {}
        }
    }
}

/// Site in the spatially sorted registration grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Site {
    pub id: u32,
    pub p: Point,
    pub group: u8,
}

pub type Frame = Vec<Site>;

/// Decoded pose containing both spatially sorted sites and draw-order raw bytes.
#[derive(Clone, Debug, Default)]
pub struct Pose {
    pub sites: Frame,
    pub bytes: Vec<u8>,
    pub spatial: bool,
    pub unsorted_guide: Vec<u8>,
    pub guide: Vec<u8>,
}

const CENTER_OFFSETS: [u16; 256] = {
    let mut lut = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let m = i >> 2;
        let adjust = if (i & 3) != 0 { 0 } else { 8 };
        let x = (m & 1) + ((m >> 1) & 2) + ((m >> 2) & 4);
        let y = ((m >> 1) & 1) + ((m >> 2) & 2) + ((m >> 3) & 4);
        lut[i] = (((y * 16 + adjust) << 8) | (x * 16 + adjust)) as u16;
        i += 1;
    }
    lut
};

/// 8x8 Morton-tiled registration grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    pub grid: u32,
}

impl Grid {
    #[inline]
    pub const fn new(o: &Options) -> Self {
        let width = (o.width + 7) & !7u32;
        let height = (o.height + 7) & !7u32;
        Self {
            width,
            height,
            grid: width * height,
        }
    }

    #[inline]
    pub const fn address(&self, g: Point) -> u32 {
        let x = (g.x / 16) as u32;
        let y = (g.y / 16) as u32;
        if g.major == 12 {
            return self.grid * 4 + y * self.width + x;
        }
        let m = (x & 1) + 2 * (y & 1) + 2 * (x & 2) + 4 * (y & 2) + 4 * (x & 4) + 8 * (y & 4);
        let power = if (g.x & 8) != 0 {
            0
        } else if (g.x & 16) != 0 {
            1
        } else if (g.x & 32) != 0 {
            2
        } else {
            3
        };
        ((y / 8 * (self.width / 8) + x / 8) * 64 + m) * 4 + power
    }

    #[inline]
    pub fn center(&self, k: u32, g: &mut Point) {
        if k >= self.grid * 4 {
            let k = k - self.grid * 4;
            g.x = ((k % self.width) * 16 + 8) as u16;
            g.y = ((k / self.width) * 16 + 8) as u16;
            return;
        }
        let t = k >> 8;
        let cols = self.width / 8;
        let off = CENTER_OFFSETS[(k & 255) as usize];
        g.x = ((t % cols) * 128 + u32::from(off & 255)) as u16;
        g.y = ((t / cols) * 128 + u32::from(off >> 8)) as u16;
    }
}

#[inline]
pub const fn bucket(s: &Site) -> u32 {
    ((s.group as u32) << 16) + (65535 - s.p.z as u32)
}

#[inline]
pub fn decorrelate(p: &mut Point) {
    p.r = p.r.wrapping_sub(p.g);
    p.b = p.b.wrapping_sub(p.g);
}

#[inline]
pub fn correlate(p: &mut Point) {
    p.r = p.r.wrapping_add(p.g);
    p.b = p.b.wrapping_add(p.g);
}

/// Extrapolate depth from `prev` in 1/16 pixel units using truncating signed division.
#[inline]
pub const fn plane(p: &Point, prev: &Point) -> u16 {
    let dot = (p.x as i32 - prev.x as i32) * (prev.dx as i32 - 128)
        + (p.y as i32 - prev.y as i32) * (prev.dy as i32 - 128);
    prev.z.wrapping_add((dot * 3 / 50) as u16)
}

#[inline]
pub const fn zig(d: u16) -> u16 {
    (d << 1) ^ if d >= 32768 { 0xFFFF } else { 0 }
}

#[inline]
pub const fn unzig(d: u16) -> u16 {
    (d >> 1) ^ 0u16.wrapping_sub(d & 1)
}

const NARROW_COUNTING_MAX: usize = 4096;
const RADIX_LO_BITS: u32 = 10;
const RADIX_LO_SIZE: usize = 1 << RADIX_LO_BITS;
const RADIX_LO_MASK: u32 = (RADIX_LO_SIZE as u32) - 1;
const RADIX_HI_SIZE: usize = 1 << (19 - RADIX_LO_BITS);
const RADIX_HIST_TOTAL: usize = RADIX_LO_SIZE + RADIX_HI_SIZE;
const PACKED_IDX_LIMIT: usize = 1 << 23;
const PACKED_IDX_MASK: u32 = (PACKED_IDX_LIMIT as u32) - 1;

/// Stable adaptive sort into painter draw order (narrow counting or 2-pass 10+9-bit LSD radix).
pub fn draw_order(a: &[Site], dst: &mut Vec<u32>) -> Result<()> {
    let n = a.len();
    dst.resize(n, 0);
    if n == 0 {
        return Ok(());
    }
    let mut min_b = u32::MAX;
    let mut max_b = 0u32;
    for s in a {
        let b = bucket(s);
        min_b = min_b.min(b);
        max_b = max_b.max(b);
    }
    check(max_b < 8 * 65536, "Depth groups")?;
    let span = (max_b - min_b) as usize + 1;
    if span <= NARROW_COUNTING_MAX {
        let mut start = vec![0u32; span];
        for s in a {
            start[(bucket(s) - min_b) as usize] += 1;
        }
        let mut at = 0u32;
        for v in &mut start {
            let c = *v;
            *v = at;
            at += c;
        }
        for (i, s) in a.iter().enumerate() {
            let k = (bucket(s) - min_b) as usize;
            dst[start[k] as usize] = i as u32;
            start[k] += 1;
        }
        return Ok(());
    }

    let mut scratch = vec![0u32; RADIX_HIST_TOTAL + n];
    let (hists, tmp) = scratch.split_at_mut(RADIX_HIST_TOTAL);
    let (hist0, hist1) = hists.split_at_mut(RADIX_LO_SIZE);
    for s in a {
        let b = bucket(s);
        hist0[(b & RADIX_LO_MASK) as usize] += 1;
        hist1[(b >> RADIX_LO_BITS) as usize] += 1;
    }
    let mut at0 = 0u32;
    for v in hist0.iter_mut() {
        let c = *v;
        *v = at0;
        at0 += c;
    }
    let mut at1 = 0u32;
    for v in hist1.iter_mut() {
        let c = *v;
        *v = at1;
        at1 += c;
    }

    if n <= PACKED_IDX_LIMIT {
        for (i, s) in a.iter().enumerate() {
            let b = bucket(s);
            let lo = (b & RADIX_LO_MASK) as usize;
            let pos = hist0[lo] as usize;
            hist0[lo] += 1;
            tmp[pos] = ((b >> RADIX_LO_BITS) << 23) | (i as u32);
        }
        for &packed in tmp.iter() {
            let hi = (packed >> 23) as usize;
            let pos = hist1[hi] as usize;
            hist1[hi] += 1;
            dst[pos] = packed & PACKED_IDX_MASK;
        }
    } else {
        for (i, s) in a.iter().enumerate() {
            let lo = (bucket(s) & RADIX_LO_MASK) as usize;
            let pos = hist0[lo] as usize;
            hist0[lo] += 1;
            tmp[pos] = i as u32;
        }
        for &idx in tmp.iter() {
            let hi = (bucket(&a[idx as usize]) >> RADIX_LO_BITS) as usize;
            let pos = hist1[hi] as usize;
            hist1[hi] += 1;
            dst[pos] = idx;
        }
    }
    Ok(())
}

/// Stable adaptive sort directly into `pose.bytes`, applying tie-break patches.
///
/// Uses an L1-resident narrow counting fast path when `(max_b - min_b) < 4096` and
/// a stable 2-pass 10+9-bit LSD radix sort (4 KiB + 2 KiB L1 histograms) otherwise.
pub fn scatter(
    pose: &mut Pose,
    data: &[u8],
    first: usize,
    end: usize,
    scratch: Option<&mut Vec<u32>>,
) -> Result<()> {
    let mut min_b = u32::MAX;
    let mut max_b = 0u32;
    for q in &pose.sites {
        let b = bucket(q);
        min_b = min_b.min(b);
        max_b = max_b.max(b);
    }
    scatter_with_minmax(pose, data, first, end, scratch, min_b, max_b)
}

#[inline(always)]
fn write_correlated_point(out_bytes: &mut [u8], at: usize, mut p: Point) {
    correlate(&mut p);
    let dst = &mut out_bytes[16 * at..16 * at + 16];
    p.write_le_bytes(dst.try_into().unwrap());
}

/// Stable adaptive sort directly into `pose.bytes`, applying tie-break patches,
/// using caller-provided bucket bounds `[min_b, max_b]` (`min_b <= bucket(s) <= max_b`
/// for every site in `pose.sites` when `!pose.sites.is_empty()`).
#[allow(clippy::too_many_arguments)]
pub fn scatter_with_minmax(
    pose: &mut Pose,
    data: &[u8],
    first: usize,
    end: usize,
    scratch: Option<&mut Vec<u32>>,
    min_b: u32,
    max_b: u32,
) -> Result<()> {
    check(
        first <= end && end <= data.len() && (end - first).is_multiple_of(8),
        "Invalid permutation",
    )?;
    let n = pose.sites.len();
    pose.bytes.resize(n * 16, 0);
    let inspect = pose.unsorted_guide.len() == n * 4;
    pose.guide.resize(if inspect { n * 4 } else { 0 }, 0);

    if n > 0 {
        check(min_b <= max_b && max_b < 8 * 65536, "Depth groups")?;

        let mut local = Vec::new();
        let buf = match scratch {
            Some(s) => s,
            None => &mut local,
        };

        let span = (max_b - min_b) as usize + 1;
        if span <= NARROW_COUNTING_MAX {
            buf.clear();
            buf.resize(span, 0);
            for q in &pose.sites {
                let k = (bucket(q).wrapping_sub(min_b)) as usize;
                check(k < span, "Depth groups")?;
                buf[k] += 1;
            }
            let mut base = 0u32;
            for v in buf.iter_mut() {
                let count = *v;
                *v = base;
                base += count;
            }
            if inspect {
                for (idx, q) in pose.sites.iter().enumerate() {
                    let k = (bucket(q) - min_b) as usize;
                    let at = buf[k] as usize;
                    buf[k] += 1;
                    write_correlated_point(&mut pose.bytes, at, q.p);
                    pose.guide[4 * at..4 * at + 4]
                        .copy_from_slice(&pose.unsorted_guide[4 * idx..4 * idx + 4]);
                }
            } else {
                let out_ptr = pose.bytes.as_mut_ptr();
                let counts_ptr = buf.as_mut_ptr();
                for q in &pose.sites {
                    let k = (bucket(q) - min_b) as usize;
                    // SAFETY: Pass 1 verified `k < span == buf.len()` for every site in
                    // `pose.sites`, and the prefix sum guarantees every increment produces
                    // `at < n`, so `16 * at + 16 <= pose.bytes.len()`.
                    unsafe {
                        let slot = counts_ptr.add(k);
                        let at = *slot as usize;
                        *slot = (at + 1) as u32;
                        let mut p = q.p;
                        correlate(&mut p);
                        let mut rec = [0u8; 16];
                        p.write_le_bytes(&mut rec);
                        core::ptr::copy_nonoverlapping(rec.as_ptr(), out_ptr.add(16 * at), 16);
                    }
                }
            }
        } else {
            let need = RADIX_HIST_TOTAL + n;
            if buf.len() < need {
                buf.resize(need, 0);
            }
            buf[..RADIX_HIST_TOTAL].fill(0);
            let (hists, rest) = buf.split_at_mut(RADIX_HIST_TOTAL);
            let (hist0, hist1) = hists.split_at_mut(RADIX_LO_SIZE);
            let tmp = &mut rest[..n];

            for q in &pose.sites {
                let b = bucket(q);
                check(b >= min_b && b <= max_b, "Depth groups")?;
                hist0[(b & RADIX_LO_MASK) as usize] += 1;
                hist1[(b >> RADIX_LO_BITS) as usize] += 1;
            }
            let mut base0 = 0u32;
            for v in hist0.iter_mut() {
                let count = *v;
                *v = base0;
                base0 += count;
            }
            let mut base1 = 0u32;
            for v in hist1.iter_mut() {
                let count = *v;
                *v = base1;
                base1 += count;
            }

            if n <= PACKED_IDX_LIMIT {
                let tmp_ptr = tmp.as_mut_ptr();
                let h0_ptr = hist0.as_mut_ptr();
                for (idx, q) in pose.sites.iter().enumerate() {
                    let b = bucket(q);
                    let lo = (b & RADIX_LO_MASK) as usize;
                    // SAFETY: `lo < RADIX_LO_SIZE == hist0.len()` and prefix sum guarantees
                    // `pos < n == tmp.len()`.
                    unsafe {
                        let slot = h0_ptr.add(lo);
                        let pos = *slot as usize;
                        *slot = (pos + 1) as u32;
                        *tmp_ptr.add(pos) = ((b >> RADIX_LO_BITS) << 23) | (idx as u32);
                    }
                }
                if inspect {
                    for &packed in tmp.iter() {
                        let hi = (packed >> 23) as usize;
                        let idx = (packed & PACKED_IDX_MASK) as usize;
                        let at = hist1[hi] as usize;
                        hist1[hi] += 1;
                        write_correlated_point(&mut pose.bytes, at, pose.sites[idx].p);
                        pose.guide[4 * at..4 * at + 4]
                            .copy_from_slice(&pose.unsorted_guide[4 * idx..4 * idx + 4]);
                    }
                } else {
                    let out_ptr = pose.bytes.as_mut_ptr();
                    let sites_ptr = pose.sites.as_ptr();
                    let h1_ptr = hist1.as_mut_ptr();
                    for &packed in tmp.iter() {
                        let hi = (packed >> 23) as usize;
                        let idx = (packed & PACKED_IDX_MASK) as usize;
                        // SAFETY: `hi < RADIX_HI_SIZE == hist1.len()`, `idx < n == pose.sites.len()`,
                        // and prefix sum guarantees `at < n` so `16 * at + 16 <= pose.bytes.len()`.
                        unsafe {
                            let slot = h1_ptr.add(hi);
                            let at = *slot as usize;
                            *slot = (at + 1) as u32;
                            let mut p = (*sites_ptr.add(idx)).p;
                            correlate(&mut p);
                            let mut rec = [0u8; 16];
                            p.write_le_bytes(&mut rec);
                            core::ptr::copy_nonoverlapping(rec.as_ptr(), out_ptr.add(16 * at), 16);
                        }
                    }
                }
            } else {
                for (idx, q) in pose.sites.iter().enumerate() {
                    let lo = (bucket(q) & RADIX_LO_MASK) as usize;
                    let pos = hist0[lo] as usize;
                    hist0[lo] += 1;
                    tmp[pos] = idx as u32;
                }
                for &idx_u32 in tmp.iter() {
                    let idx = idx_u32 as usize;
                    let hi = (bucket(&pose.sites[idx]) >> RADIX_LO_BITS) as usize;
                    let at = hist1[hi] as usize;
                    hist1[hi] += 1;
                    write_correlated_point(&mut pose.bytes, at, pose.sites[idx].p);
                    if inspect {
                        pose.guide[4 * at..4 * at + 4]
                            .copy_from_slice(&pose.unsorted_guide[4 * idx..4 * idx + 4]);
                    }
                }
            }
        }
    }

    let mut i = first;
    while i < end {
        let at = read_u32(data, i) as usize;
        let from = read_u32(data, i + 4) as usize;
        check(at < n && from < n, "Invalid permutation")?;
        write_correlated_point(&mut pose.bytes, at, pose.sites[from].p);
        if inspect {
            pose.guide[4 * at..4 * at + 4]
                .copy_from_slice(&pose.unsorted_guide[4 * from..4 * from + 4]);
        }
        i += 8;
    }
    Ok(())
}

/// Attempt reversible registration onto `grid`. Returns `false` if any record falls
/// outside the grid, fails exact center recovery, exceeds 8 depth groups, or needs
/// too many tie-break patches.
pub fn register_pose(raw: &[u8], grid: Grid, f: &mut Frame, patches: &mut Vec<u8>) -> bool {
    patches.clear();
    if u64::from(grid.grid) * 5 > (1u64 << 24) || !raw.len().is_multiple_of(16) {
        return false;
    }
    let n = raw.len() / 16;
    f.resize(n, Site::default());
    let mut group = 0u32;
    for i in 0..n {
        let mut p = Point::from_le_bytes(raw[16 * i..16 * i + 16].try_into().unwrap());
        if u32::from(p.x / 16) >= grid.width || u32::from(p.y / 16) >= grid.height {
            return false;
        }
        let id = grid.address(p);
        let mut test = Point::default();
        grid.center(id, &mut test);
        if p.x != test.x || p.y != test.y {
            return false;
        }
        if i > 0 && p.z > f[i - 1].p.z {
            group += 1;
        }
        if group >= 8 {
            return false;
        }
        decorrelate(&mut p);
        f[i] = Site {
            id,
            p,
            group: group as u8,
        };
    }

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by_key(|&idx| f[idx].id);

    let mut temp = Vec::with_capacity(n);
    let mut inverse = vec![0u32; n];
    for (i, &orig) in indices.iter().enumerate() {
        temp.push(f[orig]);
        inverse[orig] = i as u32;
    }
    *f = temp;

    let mut order = Vec::new();
    if draw_order(f, &mut order).is_err() {
        return false;
    }
    for i in 0..n {
        if order[i] != inverse[i] {
            put_u32(patches, i as u32);
            put_u32(patches, inverse[i]);
        }
    }
    patches.len() <= n * 2
}
