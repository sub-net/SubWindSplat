use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::grid::{plane, scatter, unzig, zig, Frame, Grid, Point, Pose, Site};
use crate::wire::{read_u32, set_u32};

const FLOW: u32 = 1 << 16;
const SLOPE: u32 = 1 << 12;
const FOLD: u32 = 1 << 13;

/// Encoded key and optional delta candidate packets.
#[derive(Default)]
pub struct Candidate {
    pub key: Vec<u8>,
    pub delta: Vec<u8>,
}

/// 32x32 screen-space motion estimator and lookup for WSP2 Transform 1 (`spatial`).
pub struct Motion<'a> {
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub count: usize,
    ref_frame: &'a [Site],
    raster: Vec<i32>,
}

impl<'a> Motion<'a> {
    pub fn new(grid: Grid, f: &'a [Site]) -> Self {
        let cols = grid.width.div_ceil(32);
        let count = (cols * grid.height.div_ceil(32)) as usize;
        let mut raster = vec![-1i32; (grid.width * grid.height) as usize];
        for (i, s) in f.iter().enumerate() {
            let p = s.p;
            raster[(p.y / 16) as usize * grid.width as usize + (p.x / 16) as usize] = i as i32;
        }
        Self {
            width: grid.width,
            height: grid.height,
            cols,
            count,
            ref_frame: f,
            raster,
        }
    }

    #[inline]
    pub fn tile(&self, p: &Point) -> usize {
        (u32::from(p.x) / 512 + (u32::from(p.y) / 512) * self.cols) as usize
    }

    #[inline]
    pub fn get(&self, p: &Point, dx: i32, dy: i32) -> Option<&Point> {
        let x = (i32::from(p.x / 16) + dx) as u32;
        let y = (i32::from(p.y / 16) + dy) as u32;
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = self.raster[(x + y * self.width) as usize];
        if idx < 0 {
            None
        } else {
            Some(&self.ref_frame[idx as usize].p)
        }
    }

    #[inline]
    pub fn at(&self, p: &Point, field: &[u8]) -> Option<&Point> {
        let t = self.tile(p);
        self.get(
            p,
            i32::from(field[t]) - 128,
            i32::from(field[self.count + t]) - 128,
        )
    }

    pub fn estimate(&self, frame: &[Site]) -> Vec<u8> {
        let mut bins = vec![Vec::<usize>::new(); self.count];
        for (i, s) in frame.iter().enumerate() {
            bins[self.tile(&s.p)].push(i);
        }
        let mut field = vec![128u8; self.count * 2];
        for (t, b) in bins.iter().enumerate() {
            if b.is_empty() {
                continue;
            }
            let mut best = u32::MAX;
            let mut best_x = 0i32;
            let mut best_y = 0i32;
            let step_b = b.len().div_ceil(32);

            let score = |dx: i32, dy: i32, best: &mut u32, best_x: &mut i32, best_y: &mut i32| {
                if dx.abs() > 127 || dy.abs() > 127 {
                    return;
                }
                let mut loss = (dx.abs() + dy.abs()) as u32;
                let mut j = 0usize;
                while j < b.len() {
                    let p = &frame[b[j]].p;
                    match self.get(p, dx, dy) {
                        None => loss += 128,
                        Some(q) => {
                            let gray = (i32::from(p.g) - i32::from(q.g)).abs() * 2;
                            let normal = (i32::from(p.dx) - i32::from(q.dx)).abs()
                                + (i32::from(p.dy) - i32::from(q.dy)).abs();
                            let err = gray
                                + normal
                                + (i32::from(p.major) - i32::from(q.major)).abs()
                                + (i32::from(p.a) - i32::from(q.a)).abs() / 4;
                            loss += err.min(128) as u32;
                        }
                    }
                    if loss >= *best {
                        return;
                    }
                    j += step_b;
                }
                *best = loss;
                *best_x = dx;
                *best_y = dy;
            };

            score(0, 0, &mut best, &mut best_x, &mut best_y);
            if t % self.cols as usize != 0 {
                let k = t - 1;
                score(
                    i32::from(field[k]) - 128,
                    i32::from(field[k + self.count]) - 128,
                    &mut best,
                    &mut best_x,
                    &mut best_y,
                );
            }
            if t >= self.cols as usize {
                let k = t - self.cols as usize;
                score(
                    i32::from(field[k]) - 128,
                    i32::from(field[k + self.count]) - 128,
                    &mut best,
                    &mut best_x,
                    &mut best_y,
                );
            }
            let mut step = 32i32;
            while step != 0 {
                let a = best_x;
                let c = best_y;
                let mut u = -step;
                while u <= step {
                    let mut v = -step;
                    while v <= step {
                        if u != 0 || v != 0 {
                            score(a + u, c + v, &mut best, &mut best_x, &mut best_y);
                        }
                        v += step;
                    }
                    u += step;
                }
                step /= 2;
            }
            field[t] = (128 + best_x) as u8;
            field[t + self.count] = (128 + best_y) as u8;
        }
        field
    }
}

/// WSP2 Transform 1 encoder (`spatial`).
pub fn encode_spatial<E: FrameEncoder>(
    motion: bool,
    grid: Grid,
    frame: &[Site],
    prev: &[Site],
    patches: &[u8],
    z: &mut E,
    level: i32,
) -> Result<Candidate> {
    let n = frame.len();
    let mut buf = vec![0u8; 4 + n * 16];
    let mut inter = vec![0u8; 4 + n * 16];
    let mut depth = vec![0u8; n * 2];
    let mut normal = vec![0u8; n * 2];

    let mut last_key = 0u32;
    let mut pr = 0usize;
    let mut last = Point::default();

    for (j, s) in frame.iter().enumerate() {
        let p = s.p;
        let diff = s.id.wrapping_sub(last_key);
        last_key = s.id;
        buf[4 + j] = diff as u8;
        buf[4 + n + j] = (diff >> 8) as u8;
        buf[4 + n * 2 + j] = (diff >> 16) as u8;
        buf[4 + n * 3 + j] = s.group;

        let mut r = last;
        r.major = 0;
        r.minor = 0;
        r.angle = 0;
        r.thickness = 0;
        r.a = 0;

        while pr < prev.len() && prev[pr].id < s.id {
            pr += 1;
        }
        let base = if pr < prev.len() && prev[pr].id == s.id {
            let bp = prev[pr].p;
            pr += 1;
            bp
        } else {
            r
        };

        let emit = |row: &mut [u8], predicted: &Point| {
            let v = p.z.wrapping_sub(predicted.z);
            row[4 + n * 4 + j] = v as u8;
            row[4 + n * 5 + j] = (v >> 8) as u8;
            for l in 6..16usize {
                row[4 + n * l + j] = p.byte(l).wrapping_sub(predicted.byte(l));
            }
        };
        emit(&mut buf, &r);
        emit(&mut inter, &base);

        let v = p.z.wrapping_sub(plane(&p, &last));
        depth[j] = v as u8;
        depth[n + j] = (v >> 8) as u8;
        normal[j] = p.dx;
        normal[n + j] = p.dy;
        last = p;
    }

    buf.extend_from_slice(patches);
    let dz_start = 4 + n * 4;
    let standard = buf[dz_start..dz_start + n * 2].to_vec();
    let mut cost = z.price(&buf[dz_start..dz_start + n * 2], 1)?;
    let mut mode = 0u32;

    for flag in [SLOPE, FOLD, SLOPE | FOLD] {
        let src: &[u8] = if (flag & SLOPE) != 0 {
            &depth
        } else {
            &standard
        };
        let mut alt = src.to_vec();
        if (flag & FOLD) != 0 {
            for i in 0..n {
                let x = zig(u16::from(src[i]) | (u16::from(src[i + n]) << 8));
                alt[i] = x as u8;
                alt[i + n] = (x >> 8) as u8;
            }
        }
        let price = z.price(&alt, 1)?;
        if price < cost {
            mode = flag;
            cost = price;
            buf[dz_start..dz_start + n * 2].copy_from_slice(&alt);
        }
    }

    for k in 0..2usize {
        let a = &normal[n * k..n * (k + 1)];
        let b_start = 4 + n * (6 + k);
        if z.price(a, 1)? < z.price(&buf[b_start..b_start + n], 1)? {
            mode |= 1u32 << (14 + k);
            buf[b_start..b_start + n].copy_from_slice(a);
        }
    }

    set_u32(&mut buf, 0, mode);
    let mut result = Candidate {
        key: z.compress(&buf, level)?,
        delta: Vec::new(),
    };

    if !prev.is_empty() {
        let mut trial = |residual: &[u8], field: &[u8]| -> Result<()> {
            let mut choice = buf.clone();
            let mut flags = mode;
            let mut mask = 0u32;
            let mut l = 0usize;
            while l < 12 {
                let length = n * if l != 0 { 1 } else { 2 };
                let off = 4 + n * (4 + l);
                if z.price(&residual[off..off + length], 1)?
                    < z.price(&choice[off..off + length], 1)?
                {
                    mask |= 1u32 << l;
                    choice[off..off + length].copy_from_slice(&residual[off..off + length]);
                    if l == 0 {
                        flags &= !(SLOPE | FOLD);
                    }
                    if l == 2 || l == 3 {
                        flags &= !(1u32 << (12 + l));
                    }
                }
                l += if l != 0 { 1 } else { 2 };
            }
            if mask != 0 {
                set_u32(
                    &mut choice,
                    0,
                    flags | mask | if field.is_empty() { 0 } else { FLOW },
                );
                choice.extend_from_slice(field);
                let compressed = z.compress(&choice, level)?;
                if result.delta.is_empty() || compressed.len() < result.delta.len() {
                    result.delta = compressed;
                }
            }
            Ok(())
        };

        trial(&inter, &[])?;
        if motion && n >= 1024 {
            let m = Motion::new(grid, prev);
            let field = m.estimate(frame);
            let mut prior = Point::default();
            for (j, s) in frame.iter().enumerate() {
                let p = s.p;
                prior.major = 0;
                prior.minor = 0;
                prior.angle = 0;
                prior.thickness = 0;
                prior.a = 0;
                let base = m.at(&p, &field).unwrap_or(&prior);
                let v = p.z.wrapping_sub(base.z);
                inter[4 + n * 4 + j] = v as u8;
                inter[4 + n * 5 + j] = (v >> 8) as u8;
                for l in 6..16usize {
                    inter[4 + n * l + j] = p.byte(l).wrapping_sub(base.byte(l));
                }
                prior = p;
            }
            trial(&inter, &field)?;
        }
    }

    Ok(result)
}

/// WSP2 Transform 1 decoder (`spatial`).
pub fn undo_spatial(
    data: &[u8],
    n: usize,
    g: Grid,
    previous: &Frame,
    pose: &mut Pose,
) -> Result<()> {
    undo_spatial_with_scratch(data, n, g, previous, pose, None)
}

/// WSP2 Transform 1 decoder (`spatial`) reusing caller-provided scatter scratch.
pub fn undo_spatial_with_scratch(
    data: &[u8],
    n: usize,
    g: Grid,
    previous: &Frame,
    pose: &mut Pose,
    scratch: Option<&mut Vec<u32>>,
) -> Result<()> {
    let min_len = n
        .checked_mul(16)
        .and_then(|v| v.checked_add(4))
        .ok_or(crate::Error::Invalid("Spatial size"))?;
    check(data.len() >= min_len, "Spatial size")?;
    let mode = read_u32(data, 0);
    check(
        (mode & !0x1fffd) == 0 && ((mode & 0xffd) != 0) == !previous.is_empty(),
        "Invalid spatial mode",
    )?;
    let mut end = data.len();
    let motion = if (mode & FLOW) != 0 {
        check(!previous.is_empty(), "Motion without reference")?;
        let m = Motion::new(g, previous);
        check(end >= 4 + 16 * n + m.count * 2, "Missing motion vectors")?;
        end -= m.count * 2;
        Some(m)
    } else {
        None
    };
    check(
        end <= 4 + 18 * n && (end - 4).is_multiple_of(8),
        "Invalid patch length",
    )?;

    pose.sites.resize(n, Site::default());
    let mut key = 0u32;
    let mut pr = 0usize;
    let mut last = Point::default();

    for (i, slot) in pose.sites.iter_mut().enumerate().take(n) {
        let base = 4 + i;
        let delta_key = u32::from(data[base])
            | (u32::from(data[base + n]) << 8)
            | (u32::from(data[base + n * 2]) << 16);
        key = key.wrapping_add(delta_key);
        check(u64::from(key) < u64::from(g.grid) * 5, "Site outside grid")?;
        let mut p = Point::default();
        g.center(key, &mut p);

        let ref_p = if let Some(ref m) = motion {
            m.at(&p, &data[end..])
        } else {
            while pr < previous.len() && previous[pr].id < key {
                pr += 1;
            }
            if pr < previous.len() && previous[pr].id == key {
                let rp = &previous[pr].p;
                pr += 1;
                Some(rp)
            } else {
                None
            }
        };

        let mut d = u16::from(data[base + n * 4]) | (u16::from(data[base + n * 5]) << 8);
        if (mode & FOLD) != 0 {
            d = unzig(d);
        }
        let z_base = if let (Some(rp), true) = (ref_p, (mode & 1) != 0) {
            rp.z
        } else if (mode & SLOPE) != 0 {
            plane(&p, &last)
        } else {
            last.z
        };
        p.z = d.wrapping_add(z_base);

        for l in 2..12usize {
            let r = if let (Some(rp), true) = (ref_p, (mode & (1u32 << l)) != 0) {
                rp.byte(4 + l)
            } else if ((l == 2 || l == 3) && (mode & (1u32 << (12 + l))) == 0)
                || (8..=10).contains(&l)
            {
                last.byte(4 + l)
            } else {
                0
            };
            p.set_byte(l + 4, data[base + n * (4 + l)].wrapping_add(r));
        }

        let group = data[base + n * 3];
        check(group < 8, "Invalid layer")?;
        *slot = Site { id: key, p, group };
        last = p;
    }

    scatter(pose, data, 4 + 16 * n, end, scratch)
}
