use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::forest;
use crate::grid::{plane, scatter_with_minmax, unzig, zig, Frame, Grid, Point, Pose, Site};
use crate::rans::{self, distance8};
use crate::wire::{put_u32, read_u32, Options};

pub const PLANES: usize = 13;
pub const SIDE: u32 = 32;
pub const CONTOUR: u32 = 4;
pub const SURFACE: u32 = 8;

/// Zero-float integer LUT equivalent to `int(5.0 * log2(1.0 + distance8(i)) + 0.5)`.
const COST_LUT: [i32; 256] = [
    0, 5, 8, 10, 12, 13, 14, 15, 16, 17, 17, 18, 19, 19, 20, 20, 20, 21, 21, 22, 22, 22, 23, 23,
    23, 24, 24, 24, 24, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 28, 28, 28,
    28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 30, 30, 30, 30, 31, 31, 31, 31,
    31, 31, 31, 31, 31, 31, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33,
    33, 33, 33, 33, 33, 33, 33, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 35,
    35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 34, 34, 34, 34, 34, 34,
    34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 30, 30, 30,
    30, 30, 30, 30, 30, 30, 29, 29, 29, 29, 29, 29, 29, 29, 28, 28, 28, 28, 28, 28, 27, 27, 27, 27,
    27, 27, 26, 26, 26, 26, 26, 25, 25, 25, 25, 25, 24, 24, 24, 24, 23, 23, 23, 22, 22, 22, 21, 21,
    20, 20, 20, 19, 19, 18, 17, 17, 16, 15, 14, 13, 12, 10, 8, 5,
];

#[inline(always)]
pub const fn kind(s: &Site, g: Grid) -> u32 {
    if s.id >= 4 * g.grid {
        4
    } else {
        s.id & 3
    }
}

#[inline(always)]
pub const fn area(ty: u32) -> u32 {
    1u32 << (ty * 2)
}

#[inline(always)]
pub const fn shift(ty: u32) -> u32 {
    if ty == 0 {
        0
    } else {
        3u32 << (2 * ty - 2)
    }
}

#[inline(always)]
pub const fn shape(s: &Site) -> u32 {
    let p = &s.p;
    (s.group as u32)
        | ((p.major as u32) << 8)
        | ((p.minor as u32) << 16)
        | ((p.thickness as u32) << 24)
}

#[inline(always)]
pub const fn halfway(a: u8, b: u8) -> u8 {
    let d = b.wrapping_sub(a) as i8 as i32;
    let step = (d + ((d as u32) >> 31) as i32) >> 1;
    a.wrapping_add(step as u8)
}

/// Exact truncating division by 3 for `|d| <= 255` without hardware division.
#[inline(always)]
pub(crate) const fn div3_trunc(d: i32) -> i32 {
    let sign = d >> 31;
    let mag = ((d.unsigned_abs() * 171) >> 9) as i32;
    (mag ^ sign) - sign
}

#[inline(always)]
pub const fn nudge(a: u8, b: u8) -> u8 {
    let d = b.wrapping_sub(a) as i8 as i32;
    a.wrapping_add(div3_trunc(d) as u8)
}

/// Stack-local `O(K * m)` top-K selector ordered by `(count desc, code asc)`.
#[inline]
pub(crate) fn select_top_k<const K: usize>(active: &[u32], counts: &[u32]) -> ([u32; K], usize) {
    let mut top = [0u32; K];
    let mut top_c = [0u32; K];
    let mut len = 0usize;
    for &code in active {
        let c = counts[code as usize];
        if len == K {
            let last_c = top_c[K - 1];
            if c < last_c || (c == last_c && code >= top[K - 1]) {
                continue;
            }
        }
        let mut pos = if len < K {
            let p = len;
            len += 1;
            p
        } else {
            K - 1
        };
        while pos > 0 {
            let prev_c = top_c[pos - 1];
            if c > prev_c || (c == prev_c && code < top[pos - 1]) {
                top[pos] = top[pos - 1];
                top_c[pos] = prev_c;
                pos -= 1;
            } else {
                break;
            }
        }
        top[pos] = code;
        top_c[pos] = c;
    }
    (top, len)
}

const SPREAD: [u8; 8] = [0, 1, 4, 5, 16, 17, 20, 21];

/// Compact 512-slot flat open-addressing map for up to 256 unique shapes per scale.
#[derive(Clone, Debug, Default)]
pub struct ShapeMap {
    slots: Vec<(u32, u32)>,
    len: usize,
}

impl ShapeMap {
    #[inline(always)]
    const fn hash(key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) >> 23) as usize
    }

    fn clear(&mut self) {
        if self.slots.len() != 512 {
            self.slots.resize(512, (0, 0));
        } else {
            self.slots.fill((0, 0));
        }
        self.len = 0;
    }

    #[inline(always)]
    fn insert_or_inc(&mut self, key: u32, table: &mut Vec<u32>) -> bool {
        let mut pos = Self::hash(key);
        loop {
            let entry = &mut self.slots[pos];
            if entry.1 == 0 {
                if self.len >= 256 {
                    return false;
                }
                *entry = (key, 1);
                self.len += 1;
                table.push(key);
                return true;
            }
            if entry.0 == key {
                entry.1 += 1;
                return true;
            }
            pos = (pos + 1) & 511;
        }
    }

    #[inline(always)]
    fn get_val(&self, key: u32) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let mut pos = Self::hash(key);
        loop {
            let entry = self.slots[pos];
            if entry.1 == 0 {
                return None;
            }
            if entry.0 == key {
                return Some(entry.1);
            }
            pos = (pos + 1) & 511;
        }
    }

    #[inline(always)]
    fn set_val(&mut self, key: u32, val: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mut pos = Self::hash(key);
        loop {
            let entry = &mut self.slots[pos];
            if entry.1 == 0 {
                return;
            }
            if entry.0 == key {
                entry.1 = val;
                return;
            }
            pos = (pos + 1) & 511;
        }
    }

    #[inline(always)]
    pub fn rank_of(&self, key: u32) -> Option<u32> {
        self.get_val(key).map(|v| v - 1)
    }
}

/// Per-drawing, per-scale shape dictionary (max 256 unique shapes per scale).
#[derive(Clone, Debug, Default)]
pub struct ShapeBook {
    pub table: [Vec<u32>; 5],
    pub rank: [ShapeMap; 5],
}

impl ShapeBook {
    pub fn build(&mut self, f: &[Site], grid: Grid) -> bool {
        for k in 0..5 {
            self.table[k].clear();
            self.rank[k].clear();
        }
        for s in f {
            let k = kind(s, grid) as usize;
            if !self.rank[k].insert_or_inc(shape(s), &mut self.table[k]) {
                return false;
            }
        }
        for k in 0..5 {
            let m = &mut self.rank[k];
            let a = &mut self.table[k];
            a.sort_unstable_by(|&l, &r| {
                m.get_val(r)
                    .unwrap_or(0)
                    .cmp(&m.get_val(l).unwrap_or(0))
                    .then_with(|| l.cmp(&r))
            });
            for (i, &sh) in a.iter().enumerate() {
                m.set_val(sh, i as u32 + 1);
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pixel {
    pub leaf: u32,
    pub ink: u32,
}

/// Sparse 8x8 tile occupancy index into a sorted frame slice (1-based indices).
pub struct Lookup {
    pub g: Grid,
    pub tiles: Vec<u32>,
    pub raster: Vec<Pixel>,
}

impl Lookup {
    pub fn new(grid: Grid, f: &[Site]) -> Self {
        let mut l = Self {
            g: grid,
            tiles: Vec::new(),
            raster: Vec::new(),
        };
        l.reset(f);
        l
    }

    pub fn reset(&mut self, f: &[Site]) {
        self.tiles.clear();
        self.tiles.resize((self.g.grid / 64) as usize, 0);
        let mut count = 0u32;
        let tile_cols = (self.g.width / 8) as usize;
        for s in f {
            let idx = (s.p.y as usize / 128) * tile_cols + (s.p.x as usize / 128);
            if self.tiles[idx] == 0 {
                self.tiles[idx] = 1 + count * 64;
                count += 1;
            }
        }
        let need = (count * 64 + 1) as usize;
        if need > self.raster.capacity() {
            let cap = (self.g.grid as usize + 1).min(need + need / 3);
            self.raster.reserve(cap - self.raster.len());
        }
        self.raster.clear();
        self.raster.resize(need, Pixel::default());
    }

    #[inline(always)]
    pub fn offset(&self, x: u32, y: u32) -> usize {
        let t = self.tiles[((y >> 3) * (self.g.width >> 3) + (x >> 3)) as usize];
        if t != 0 {
            (t + ((y & 7) << 3) + (x & 7)) as usize
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn add(&mut self, f: &[Site], i: usize) {
        let s = &f[i];
        let k = kind(s, self.g);
        let x = u32::from(s.p.x / 16);
        let y = u32::from(s.p.y / 16);
        let val = (i + 1) as u32;
        if k == 4 {
            let at = self.offset(x, y);
            self.raster[at].ink = val;
            return;
        }
        let len = 1u32 << k;
        let at = self.offset(x & !(len - 1), y & !(len - 1));
        if len == 1 {
            self.raster[at].leaf = val;
            return;
        }
        if len == 2 {
            self.raster[at].leaf = val;
            self.raster[at + 1].leaf = val;
            self.raster[at + 8].leaf = val;
            self.raster[at + 9].leaf = val;
            return;
        }
        let len_u = len as usize;
        for y0 in 0..len_u {
            for x0 in 0..len_u {
                self.raster[at + y0 * 8 + x0].leaf = val;
            }
        }
    }

    #[inline(always)]
    pub fn find_idx(&self, x: i32, y: i32, ink: bool) -> Option<usize> {
        if (x as u32) >= self.g.width || (y as u32) >= self.g.height {
            return None;
        }
        let a = self.raster[self.offset(x as u32, y as u32)];
        let i = if ink { a.ink } else { a.leaf };
        if i != 0 {
            Some((i - 1) as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn find<'a>(&self, f: &'a [Site], x: i32, y: i32, ink: bool) -> Option<&'a Site> {
        self.find_idx(x, y, ink).map(|idx| &f[idx])
    }
}

/// Split-plane 8x8 tile occupancy index for decoding (256 B/tile for leaf; optional ink).
///
/// Tile index `0` is a 64-entry all-zero sentinel tile so empty-tile lookups require zero
/// branches and pixel indexing `[((y & 7) << 3) | (x & 7)]` is statically `< 64`.
pub(crate) struct DecodeLookup {
    pub g: Grid,
    pub tiles: Vec<u32>,
    pub leaf: Vec<[u32; 64]>,
    pub ink: Vec<[u32; 64]>,
    pub has_ink: bool,
}

impl DecodeLookup {
    pub(crate) fn empty(g: Grid) -> Self {
        Self {
            g,
            tiles: Vec::new(),
            leaf: Vec::new(),
            ink: Vec::new(),
            has_ink: false,
        }
    }

    pub(crate) fn prepare_tiles(&mut self, g: Grid) {
        self.g = g;
        let ntiles = (g.grid >> 6) as usize;
        if self.tiles.len() != ntiles {
            self.tiles.clear();
            self.tiles.resize(ntiles, 0);
        } else {
            self.tiles.fill(0);
        }
    }

    pub(crate) fn finish_planes(&mut self, tile_count: u32, alloc_ink: bool) {
        let need = tile_count as usize + 1;
        if need > self.leaf.capacity() {
            let max_tiles = (self.g.grid >> 6) as usize + 1;
            let cap = max_tiles.min(need + need / 3);
            self.leaf.reserve(cap - self.leaf.len());
        }
        self.leaf.clear();
        self.leaf.resize(need, [0; 64]);
        self.has_ink = alloc_ink;
        if alloc_ink {
            if need > self.ink.capacity() {
                let max_tiles = (self.g.grid >> 6) as usize + 1;
                let cap = max_tiles.min(need + need / 3);
                self.ink.reserve(cap - self.ink.len());
            }
            self.ink.clear();
            self.ink.resize(need, [0; 64]);
        }
    }

    #[inline(always)]
    pub(crate) fn find_leaf_idx(&self, x: u32, y: u32) -> u32 {
        let t = self.tiles[((y >> 3) * (self.g.width >> 3) + (x >> 3)) as usize] as usize;
        self.leaf[t][(((y & 7) << 3) | (x & 7)) as usize]
    }

    #[inline(always)]
    pub(crate) fn find_ink_or_leaf_idx(&self, x: u32, y: u32) -> u32 {
        let t = self.tiles[((y >> 3) * (self.g.width >> 3) + (x >> 3)) as usize] as usize;
        let off = (((y & 7) << 3) | (x & 7)) as usize;
        if self.has_ink {
            let ink = self.ink[t][off];
            if ink != 0 {
                return ink;
            }
        }
        self.leaf[t][off]
    }

    fn copy_to_lookup(&self, dst: &mut Lookup) {
        dst.g = self.g;
        dst.tiles.clear();
        dst.tiles.resize(self.tiles.len(), 0);
        let mut count = 0u32;
        for (i, &t) in self.tiles.iter().enumerate() {
            if t != 0 {
                dst.tiles[i] = 1 + (t - 1) * 64;
                count = count.max(t);
            }
        }
        let need = (count * 64 + 1) as usize;
        dst.raster.clear();
        dst.raster.resize(need, Pixel::default());
        for t in 1..self.leaf.len() {
            let base = 1 + (t - 1) * 64;
            let lf = &self.leaf[t];
            if self.has_ink {
                let ik = &self.ink[t];
                for p in 0..64 {
                    dst.raster[base + p] = Pixel {
                        leaf: lf[p],
                        ink: ik[p],
                    };
                }
            } else {
                for p in 0..64 {
                    dst.raster[base + p].leaf = lf[p];
                }
            }
        }
    }

    fn copy_from_lookup(&mut self, src: &Lookup) {
        self.g = src.g;
        self.tiles.clear();
        self.tiles.resize(src.tiles.len(), 0);
        let mut max_tile = 0u32;
        for (i, &t) in src.tiles.iter().enumerate() {
            if t != 0 {
                let ti = ((t - 1) >> 6) + 1;
                self.tiles[i] = ti;
                max_tile = max_tile.max(ti);
            }
        }
        let need = max_tile as usize + 1;
        self.leaf.clear();
        self.leaf.resize(need, [0; 64]);
        let mut any_ink = false;
        for (t, lf) in self.leaf.iter_mut().enumerate().skip(1) {
            let base = 1 + (t - 1) * 64;
            for (p, dst) in lf.iter_mut().enumerate() {
                let px = src.raster[base + p];
                *dst = px.leaf;
                if px.ink != 0 {
                    any_ink = true;
                }
            }
        }
        self.has_ink = any_ink;
        if any_ink {
            self.ink.clear();
            self.ink.resize(need, [0; 64]);
            for (t, ik) in self.ink.iter_mut().enumerate().skip(1) {
                let base = 1 + (t - 1) * 64;
                for (p, dst) in ik.iter_mut().enumerate() {
                    *dst = src.raster[base + p].ink;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Prediction {
    pub z: u16,
    pub dx: u8,
    pub dy: u8,
    pub angle: u8,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

#[inline(always)]
fn local(p: &Point, last: &Point, parent: Option<&Site>) -> Prediction {
    let mut src = last;
    if let Some(par) = parent {
        let dist = |q: &Point| {
            (i32::from(p.x) - i32::from(q.x)).abs() + (i32::from(p.y) - i32::from(q.y)).abs()
        };
        if dist(&par.p) <= dist(last) {
            src = &par.p;
        }
    }
    Prediction {
        z: plane(p, src),
        dx: src.dx,
        dy: src.dy,
        angle: 0,
        r: last.r,
        g: last.g,
        b: last.b,
    }
}

#[inline(always)]
pub fn spatial_tap<const LAYER: i32>(
    f: &[Site],
    last: &Point,
    lookup: &mut Lookup,
    i: usize,
) -> Prediction {
    let s = &f[i];
    let p = &s.p;
    let x = i32::from(p.x / 16);
    let y = i32::from(p.y / 16);
    let k = kind(s, lookup.g);
    let ink = if LAYER < 0 { k == 4 } else { LAYER == 1 };
    let stride = if ink { 1i32 } else { 1i32 << k };
    let parent = if ink {
        lookup.find(f, x, y, false)
    } else {
        None
    };
    let mut pred = local(p, last, parent);
    let left = lookup.find(f, x - stride, y, ink);
    let top = lookup.find(f, x, y - stride, ink);
    if let (Some(l), Some(t)) = (left, top) {
        pred.r = halfway(l.p.r, t.p.r);
        pred.b = halfway(l.p.b, t.p.b);
        pred.g = ((u32::from(l.p.g) + u32::from(t.p.g)) >> 1) as u8;
    } else if let Some(q) = left.or(top) {
        pred.r = q.p.r;
        pred.b = q.p.b;
        pred.g = q.p.g;
    }
    if let Some(par) = parent {
        pred.r = nudge(pred.r, par.p.r);
        pred.g = pred
            .g
            .wrapping_add(div3_trunc(i32::from(par.p.g) - i32::from(pred.g)) as u8);
        pred.b = nudge(pred.b, par.p.b);
    }
    if !ink {
        if let Some(q) = left.or(top) {
            pred.angle = q.p.angle;
        }
        if let (Some(l), Some(t)) = (left, top) {
            if distance8(i32::from(l.p.angle) - i32::from(t.p.angle)) < 50 {
                pred.angle = halfway(l.p.angle, t.p.angle);
            }
        }
    }
    if ink {
        let at = lookup.offset(x as u32, y as u32);
        lookup.raster[at].ink = (i + 1) as u32;
    } else {
        lookup.add(f, i);
    }
    pred
}

/// Prepared intra lattice planes and spatial predictions for a drawing.
#[derive(Clone, Debug)]
pub struct Layout {
    pub grid: Grid,
    pub n: usize,
    pub split: usize,
    pub book: ShapeBook,
    pub raw: Vec<u8>,
    pub guesses: Vec<Prediction>,
}

impl Layout {
    pub fn new(grid: Grid, n: usize) -> Self {
        Self {
            grid,
            n,
            split: n,
            book: ShapeBook::default(),
            raw: Vec::new(),
            guesses: Vec::new(),
        }
    }

    pub fn prepare(&mut self, f: &[Site]) -> bool {
        self.n = f.len();
        self.split = f.len();
        if !self.book.build(f, self.grid) {
            return false;
        }
        let n = self.n;
        self.raw.resize(PLANES * n, 0);
        self.guesses.resize(n, Prediction::default());
        let mut next = 0u32;
        let mut lookup = Lookup::new(self.grid, f);
        let mut last = Point::default();

        for i in 0..n {
            let s = &f[i];
            let p = s.p;
            let k = kind(s, self.grid);
            let code: u32;
            if k != 4 {
                let start = (s.id >> 2).wrapping_sub(shift(k));
                if (start & (area(k) - 1)) != 0 || start >= self.grid.grid {
                    return false;
                }
                code = start.wrapping_sub(next).wrapping_mul(4).wrapping_add(k);
                next = start + area(k);
            } else {
                if self.split == n {
                    self.split = i;
                    next = 0;
                }
                let pix = s.id - 4 * self.grid.grid;
                code = pix.wrapping_sub(next);
                next = pix + 1;
            }

            self.raw[i] = code as u8;
            self.raw[n + i] = (code >> 8) as u8;
            self.raw[2 * n + i] = (code >> 16) as u8;
            self.raw[3 * n + i] = self.book.rank[k as usize]
                .rank_of(shape(s))
                .expect("shape present in book") as u8;
            self.raw[4 * n + i] = p.a;

            let pred = spatial_tap::<-1>(f, &last, &mut lookup, i);
            self.guesses[i] = pred;

            let z = zig(p.z.wrapping_sub(pred.z));
            self.raw[5 * n + i] = z as u8;
            self.raw[6 * n + i] = (z >> 8) as u8;
            self.raw[7 * n + i] = p.dx.wrapping_sub(pred.dx);
            self.raw[8 * n + i] = p.dy.wrapping_sub(pred.dy);
            self.raw[9 * n + i] = p.angle.wrapping_sub(pred.angle);
            self.raw[10 * n + i] = p.r.wrapping_sub(pred.r);
            self.raw[11 * n + i] = p.g.wrapping_sub(pred.g);
            self.raw[12 * n + i] = p.b.wrapping_sub(pred.b);
            last = p;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vec2 {
    pub x: i32,
    pub y: i32,
}

#[inline(always)]
pub fn match_site<'a>(
    lookup: &Lookup,
    ref_frame: &'a [Site],
    s: &Site,
    v: Vec2,
) -> Option<&'a Site> {
    let x = i32::from(s.p.x / 16) + v.x;
    let y = i32::from(s.p.y / 16) + v.y;
    let ink = kind(s, lookup.g) == 4;
    if ink {
        if let Some(p) = lookup.find(ref_frame, x, y, true) {
            return Some(p);
        }
    }
    lookup.find(ref_frame, x, y, false)
}

/// 16px or 32px block motion field `(vx + 128, vy + 128, mask)`.
#[derive(Clone, Debug)]
pub struct Field {
    pub span: u32,
    pub cols: u32,
    pub count: usize,
    pub data: Vec<u8>,
}

impl Field {
    pub fn new(grid: Grid, tile_side: u32) -> Self {
        let cols = grid.width.div_ceil(tile_side);
        let count = (cols * grid.height.div_ceil(tile_side)) as usize;
        Self {
            span: tile_side,
            cols,
            count,
            data: vec![0u8; 3 * count],
        }
    }

    #[inline(always)]
    pub fn tile(&self, p: &Point) -> usize {
        let sh = if self.span == 16 { 8 } else { 9 };
        (((u32::from(p.y) >> sh) * self.cols) + (u32::from(p.x) >> sh)) as usize
    }

    #[inline(always)]
    pub fn get(&self, t: usize) -> Vec2 {
        Vec2 {
            x: i32::from(self.data[t]) - 128,
            y: i32::from(self.data[t + self.count]) - 128,
        }
    }

    #[inline(always)]
    pub fn put_vector(&mut self, t: usize, v: Vec2, mask: u32) {
        self.data[t] = (128 + v.x) as u8;
        self.data[t + self.count] = (128 + v.y) as u8;
        self.data[t + self.count * 2] = mask as u8;
    }
}

#[derive(Clone, Copy, Default)]
struct VoteBucket {
    size: u32,
    id: [u32; 6],
}

/// Rare paint/angle signature displacement voting table.
pub struct Votes {
    bins: Vec<VoteBucket>,
    counts: Vec<u32>,
    used: Vec<u16>,
    active: Vec<u32>,
}

impl Votes {
    #[inline(always)]
    fn signature(p: &Point) -> usize {
        ((p.g as usize) >> 3)
            | (((p.r as usize) >> 4) << 5)
            | (((p.b as usize) >> 4) << 9)
            | (((p.angle as usize) >> 5) << 13)
    }

    pub fn empty() -> Self {
        Self {
            bins: vec![VoteBucket::default(); 65536],
            counts: vec![0u32; 65536],
            used: Vec::new(),
            active: Vec::new(),
        }
    }

    pub fn reset(&mut self, anchor: &[Site]) {
        if self.bins.len() != 65536 {
            self.bins.resize(65536, VoteBucket::default());
        } else if self.used.len() <= 16384 {
            for &sig in &self.used {
                self.bins[sig as usize].size = 0;
            }
        } else {
            for b in &mut self.bins {
                b.size = 0;
            }
        }
        self.used.clear();
        if self.counts.len() != 65536 {
            self.counts.resize(65536, 0);
        }
        for (i, s) in anchor.iter().enumerate() {
            let sig = Self::signature(&s.p);
            let b = &mut self.bins[sig];
            if b.size == 0 {
                self.used.push(sig as u16);
            }
            if b.size < 6 {
                b.id[b.size as usize] = i as u32;
            }
            b.size += 1;
        }
    }

    pub fn new(anchor: &[Site]) -> Self {
        let mut v = Self::empty();
        v.reset(anchor);
        v
    }

    pub fn propose<F: FnMut(i32, i32)>(
        &mut self,
        anchor: &[Site],
        current: &[Site],
        ids: &[usize],
        mut test: F,
    ) {
        self.active.clear();
        for &i in ids {
            let p = &current[i].p;
            let a = &self.bins[Self::signature(p)];
            if a.size > 6 {
                continue;
            }
            for j in 0..a.size as usize {
                let q = &anchor[a.id[j] as usize].p;
                let dx = i32::from(q.x / 16) - i32::from(p.x / 16);
                let dy = i32::from(q.y / 16) - i32::from(p.y / 16);
                if dx.abs() > 127 || dy.abs() > 127 || (dx == 0 && dy == 0) {
                    continue;
                }
                let code = ((128 + dx) + (128 + dy) * 256) as u32;
                let c = &mut self.counts[code as usize];
                if *c == 0 {
                    self.active.push(code);
                }
                *c += 1;
            }
        }
        if !self.active.is_empty() {
            let (top, n) = select_top_k::<6>(&self.active, &self.counts);
            for &c in &top[..n] {
                test((c % 256) as i32 - 128, (c / 256) as i32 - 128);
            }
        }
        for &c in &self.active {
            self.counts[c as usize] = 0;
        }
    }

    pub(crate) fn propose_u32<F: FnMut(i32, i32)>(
        &mut self,
        anchor: &[Site],
        current: &[Site],
        ids: &[u32],
        mut test: F,
    ) {
        self.active.clear();
        for &i_u32 in ids {
            let p = &current[i_u32 as usize].p;
            let a = &self.bins[Self::signature(p)];
            if a.size > 6 {
                continue;
            }
            for j in 0..a.size as usize {
                let q = &anchor[a.id[j] as usize].p;
                let dx = i32::from(q.x / 16) - i32::from(p.x / 16);
                let dy = i32::from(q.y / 16) - i32::from(p.y / 16);
                if dx.abs() > 127 || dy.abs() > 127 || (dx == 0 && dy == 0) {
                    continue;
                }
                let code = ((128 + dx) + (128 + dy) * 256) as u32;
                let c = &mut self.counts[code as usize];
                if *c == 0 {
                    self.active.push(code);
                }
                *c += 1;
            }
        }
        if !self.active.is_empty() {
            let (top, n) = select_top_k::<6>(&self.active, &self.counts);
            for &c in &top[..n] {
                test((c % 256) as i32 - 128, (c / 256) as i32 - 128);
            }
        }
        for &c in &self.active {
            self.counts[c as usize] = 0;
        }
    }
}

/// Compact tile-invariant intra residual cost per site (4 bytes/site).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SiteIntra {
    pub c: u8,
    pub a: u8,
    pub n: u8,
    pub k: u8,
}

/// Block motion search and quarter-bit residual gain scorer using flat CSR tile bins.
pub struct Search<'a> {
    pub(crate) f: &'a [Site],
    pub(crate) ref_frame: &'a [Site],
    pub(crate) ref_lookup: &'a Lookup,
    pub(crate) l: &'a Layout,
    pub(crate) field: Field,
    pub(crate) offsets: Vec<u32>,
    pub(crate) indices: Vec<u32>,
    pub(crate) intra: Vec<SiteIntra>,
}

impl<'a> Search<'a> {
    pub fn new(
        current: &'a [Site],
        past_frame: &'a [Site],
        past_lookup: &'a Lookup,
        layout: &'a Layout,
        span: u32,
    ) -> Self {
        let field = Field::new(layout.grid, span);
        let mut offsets = vec![0u32; field.count + 1];
        for s in current {
            offsets[field.tile(&s.p) + 1] += 1;
        }
        for t in 0..field.count {
            offsets[t + 1] += offsets[t];
        }
        let mut indices = vec![0u32; current.len()];
        let mut intra = vec![SiteIntra::default(); current.len()];
        let mut write = offsets[..field.count].to_vec();
        let grid = layout.grid;
        for (i, s) in current.iter().enumerate() {
            let p = &s.p;
            let pred = &layout.guesses[i];
            let t = field.tile(p);
            let pos = write[t] as usize;
            indices[pos] = i as u32;
            let k = kind(s, grid);
            let ic = Self::cost(i32::from(p.r) - i32::from(pred.r))
                + Self::cost(i32::from(p.g) - i32::from(pred.g))
                + Self::cost(i32::from(p.b) - i32::from(pred.b));
            let ia = if k != 4 {
                Self::cost(i32::from(p.angle) - i32::from(pred.angle))
            } else {
                0
            };
            let inorm = Self::cost(i32::from(p.dx) - i32::from(pred.dx))
                + Self::cost(i32::from(p.dy) - i32::from(pred.dy));
            intra[pos] = SiteIntra {
                c: ic as u8,
                a: ia as u8,
                n: inorm as u8,
                k: k as u8,
            };
            write[t] += 1;
        }
        Self {
            f: current,
            ref_frame: past_frame,
            ref_lookup: past_lookup,
            l: layout,
            field,
            offsets,
            indices,
            intra,
        }
    }

    #[inline(always)]
    pub fn sites(&self) -> &'a [Site] {
        self.f
    }

    #[inline(always)]
    pub fn ref_frame(&self) -> &'a [Site] {
        self.ref_frame
    }

    #[inline(always)]
    pub fn ref_lookup(&self) -> &'a Lookup {
        self.ref_lookup
    }

    #[inline(always)]
    pub fn layout(&self) -> &'a Layout {
        self.l
    }

    #[inline(always)]
    pub fn field(&self) -> &Field {
        &self.field
    }

    #[inline(always)]
    pub fn into_field(self) -> Field {
        self.field
    }

    #[inline(always)]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    #[inline(always)]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    #[inline(always)]
    pub fn tile_points(&self, t: usize) -> &[u32] {
        &self.indices[self.offsets[t] as usize..self.offsets[t + 1] as usize]
    }

    #[inline(always)]
    pub(crate) fn tile_intra_totals(&self, t: usize) -> (i32, i32, i32) {
        let slice = &self.intra[self.offsets[t] as usize..self.offsets[t + 1] as usize];
        let mut tc = 0i32;
        let mut ta = 0i32;
        let mut tn = 0i32;
        for si in slice {
            tc += i32::from(si.c);
            ta += i32::from(si.a);
            tn += i32::from(si.n);
        }
        (tc, ta, tn)
    }

    #[inline(always)]
    pub const fn cost(delta: i32) -> i32 {
        COST_LUT[(delta & 255) as usize]
    }

    pub fn motion(&self, t: usize, votes: &mut Votes) -> Vec2 {
        let mut best = u32::MAX;
        let mut v = Vec2::default();
        let points = self.tile_points(t);
        let step_p = points.len().div_ceil(32);

        // Pre-pack the <= 32 sampled sites into L1-resident stack memory once per tile
        // to avoid indirect `self.f[points[j]]` loads and repeated `kind`/`/16` across ~65 tests.
        #[derive(Clone, Copy, Default)]
        struct MotionSample {
            x: i32,
            y: i32,
            k: u8,
            r: u8,
            g: u8,
            b: u8,
            angle: u8,
            major: u8,
        }
        let mut samples = [MotionSample::default(); 32];
        let mut n_samples = 0usize;
        let grid = self.l.grid;
        let mut j = 0usize;
        while j < points.len() {
            let s = &self.f[points[j] as usize];
            let p = &s.p;
            samples[n_samples] = MotionSample {
                x: i32::from(p.x >> 4),
                y: i32::from(p.y >> 4),
                k: kind(s, grid) as u8,
                r: p.r,
                g: p.g,
                b: p.b,
                angle: p.angle,
                major: p.major,
            };
            n_samples += 1;
            j += step_p;
        }
        let sample_slice = &samples[..n_samples];

        // Open-addressed dedup table for up to ~65 packed `(dx+128) | ((dy+128)<<8)` offsets;
        // `dx in -127..=127` implies low byte >= 1, so `0u16` is a collision-free empty slot.
        let mut seen = [0u16; 128];

        let mut test = |dx: i32, dy: i32, best: &mut u32, v: &mut Vec2| {
            if dx.abs() > 127 || dy.abs() > 127 {
                return;
            }
            let code = ((dx + 128) as u16) | (((dy + 128) as u16) << 8);
            let mut slot = ((code.wrapping_mul(0x9E37)) >> 9) as usize & 127;
            loop {
                let cur = seen[slot];
                if cur == code {
                    return;
                }
                if cur == 0 {
                    seen[slot] = code;
                    break;
                }
                slot = (slot + 1) & 127;
            }
            let mut score = ((dx.abs() + dy.abs()) / 4) as u32;
            for sm in sample_slice {
                let rx = sm.x + dx;
                let ry = sm.y + dy;
                let found = if sm.k == 4 {
                    self.ref_lookup
                        .find(self.ref_frame, rx, ry, true)
                        .or_else(|| self.ref_lookup.find(self.ref_frame, rx, ry, false))
                } else {
                    self.ref_lookup.find(self.ref_frame, rx, ry, false)
                };
                match found {
                    None => score += 120,
                    Some(q) => {
                        let r = &q.p;
                        let mut error = (i32::from(sm.g) - i32::from(r.g)).unsigned_abs() * 2
                            + distance8(i32::from(sm.r) - i32::from(r.r))
                            + distance8(i32::from(sm.b) - i32::from(r.b));
                        if u32::from(sm.k) != kind(q, grid) {
                            error += 16;
                        } else {
                            error += (distance8(i32::from(sm.angle) - i32::from(r.angle)) / 2)
                                .min(40)
                                + ((i32::from(sm.major) - i32::from(r.major)).unsigned_abs() * 3)
                                    .min(16);
                        }
                        score += error.min(120);
                    }
                }
                if score >= *best {
                    return;
                }
            }
            *best = score;
            *v = Vec2 { x: dx, y: dy };
        };

        test(0, 0, &mut best, &mut v);
        let cols = self.field.cols as usize;
        if !t.is_multiple_of(cols) {
            let a = self.field.get(t - 1);
            if a.x != 0 || a.y != 0 {
                test(a.x, a.y, &mut best, &mut v);
            }
        }
        if t >= cols {
            let a = self.field.get(t - cols);
            if a.x != 0 || a.y != 0 {
                test(a.x, a.y, &mut best, &mut v);
            }
        }
        if best == 0 {
            return v;
        }
        votes.propose_u32(self.ref_frame, self.f, points, |dx, dy| {
            test(dx, dy, &mut best, &mut v)
        });
        let mut step = 64i32;
        while step != 0 {
            let c = v;
            let mut x = -step;
            while x <= step {
                let mut y = -step;
                while y <= step {
                    if x != 0 || y != 0 {
                        test(c.x + x, c.y + y, &mut best, &mut v);
                    }
                    y += step;
                }
                x += step;
            }
            step /= 2;
        }
        v
    }

    /// Exact gain evaluation with monotone suffix-sum upper-bound pruning.
    ///
    /// Returns `None` only when it is mathematically guaranteed that `final_gain <= threshold`,
    /// preserving 100% bit-exact tie-breaking with [`Self::gains`].
    #[inline]
    pub(crate) fn gains_bounded(
        &self,
        t: usize,
        v: Vec2,
        threshold: i32,
        tot_c: i32,
        tot_a: i32,
        tot_n: i32,
    ) -> Option<(i32, u32)> {
        let start = self.offsets[t] as usize;
        let end = self.offsets[t + 1] as usize;
        let points = &self.indices[start..end];
        let intra_slice = &self.intra[start..end];
        let n = points.len() as i32;
        let c_pen = n * 2;
        let c_thresh = 40 + c_pen;
        let a_pen = n / 2;
        let a_thresh = 38 + a_pen;
        let n_thresh = 54 + a_pen;

        let upper_bound = |bc: i32, a: i32, norm: i32| -> i32 {
            let mut u = 0i32;
            if bc > c_thresh {
                u += bc - c_pen;
            }
            if a > a_thresh {
                u += a - a_pen;
            }
            if norm > n_thresh {
                u += norm - a_pen;
            }
            u
        };

        if threshold >= 0 && upper_bound(tot_c, tot_a, tot_n) <= threshold {
            return None;
        }

        let mut direct = 0i32;
        let mut blend = 0i32;
        let mut angle = 0i32;
        let mut normals = 0i32;
        let mut rem_c = tot_c;
        let mut rem_a = tot_a;
        let mut rem_n = tot_n;
        let grid = self.l.grid;
        let prune = threshold >= 0;

        for (idx, (&i_u32, &si)) in points.iter().zip(intra_slice.iter()).enumerate() {
            let ic = i32::from(si.c);
            let ia = i32::from(si.a);
            let inorm = i32::from(si.n);
            rem_c -= ic;
            rem_a -= ia;
            rem_n -= inorm;

            let i = i_u32 as usize;
            let s = &self.f[i];
            let p = &s.p;
            let rx = i32::from(p.x >> 4) + v.x;
            let ry = i32::from(p.y >> 4) + v.y;
            let matched = if si.k == 4 {
                self.ref_lookup
                    .find(self.ref_frame, rx, ry, true)
                    .or_else(|| self.ref_lookup.find(self.ref_frame, rx, ry, false))
            } else {
                self.ref_lookup.find(self.ref_frame, rx, ry, false)
            };
            if let Some(r) = matched {
                let pred = &self.l.guesses[i];
                let q = &r.p;
                direct += ic
                    - (Self::cost(i32::from(p.r) - i32::from(q.r))
                        + Self::cost(i32::from(p.g) - i32::from(q.g))
                        + Self::cost(i32::from(p.b) - i32::from(q.b)));
                blend += ic
                    - (Self::cost(i32::from(p.r) - i32::from(halfway(pred.r, q.r)))
                        + Self::cost(
                            i32::from(p.g)
                                - i32::from(((u32::from(pred.g) + u32::from(q.g)) >> 1) as u8),
                        )
                        + Self::cost(i32::from(p.b) - i32::from(halfway(pred.b, q.b))));
                if si.k != 4 && kind(r, grid) == u32::from(si.k) {
                    angle += ia - Self::cost(i32::from(p.angle) - i32::from(q.angle));
                }
                normals += inorm
                    - Self::cost(i32::from(p.dx) - i32::from(q.dx))
                    - Self::cost(i32::from(p.dy) - i32::from(q.dy));
            }

            if prune
                && (idx & 3) == 3
                && upper_bound(direct.max(blend) + rem_c, angle + rem_a, normals + rem_n)
                    <= threshold
            {
                return None;
            }
        }

        let mut gain = 0i32;
        let mut flags = 0u32;
        let best_color = direct.max(blend);
        if best_color > c_thresh {
            gain += best_color - c_pen;
            flags |= if direct >= blend { 1 } else { 2 };
        }
        if angle > a_thresh {
            gain += angle - a_pen;
            flags |= CONTOUR;
        }
        if normals > n_thresh {
            gain += normals - a_pen;
            flags |= SURFACE;
        }
        Some((gain, flags))
    }

    pub fn gains(&self, t: usize, v: Vec2) -> (i32, u32) {
        self.gains_bounded(t, v, -1, 0, 0, 0).unwrap()
    }

    pub fn solve(&mut self, search: bool) {
        self.solve_with_votes(search, None);
    }

    pub(crate) fn solve_with_votes(&mut self, search: bool, reusable_votes: Option<&mut Votes>) {
        self.solve_with_votes_and_stationary(search, reusable_votes, None);
    }

    pub(crate) fn solve_with_votes_and_stationary(
        &mut self,
        search: bool,
        reusable_votes: Option<&mut Votes>,
        mut stationary_out: Option<&mut Field>,
    ) {
        let mut local_votes = if search && reusable_votes.is_none() {
            Some(Votes::new(self.ref_frame))
        } else {
            None
        };
        let mut votes = match reusable_votes {
            Some(v) if search => {
                v.reset(self.ref_frame);
                Some(v)
            }
            _ => local_votes.as_mut(),
        };
        let cols = self.field.cols as usize;
        for t in 0..self.field.count {
            if self.tile_points(t).len() < 8 {
                self.field.put_vector(t, Vec2::default(), 0);
                if let Some(ref mut sf) = stationary_out {
                    sf.put_vector(t, Vec2::default(), 0);
                }
                continue;
            }
            let mut v = Vec2::default();
            let mut best = self.gains(t, v);
            if let Some(ref mut sf) = stationary_out {
                sf.put_vector(t, Vec2::default(), best.1);
            }
            if search {
                let (tot_c, tot_a, tot_n) = self.tile_intra_totals(t);
                let center = self.motion(t, votes.as_deref_mut().unwrap());
                let mut tried = [0u16; 12];
                let mut tried_len = 0usize;
                let mut try_offset = |offset: Vec2, best: &mut (i32, u32), v: &mut Vec2| {
                    if offset.x.abs() > 127
                        || offset.y.abs() > 127
                        || (offset.x == 0 && offset.y == 0)
                    {
                        return;
                    }
                    let code = ((offset.x + 128) as u16) | (((offset.y + 128) as u16) << 8);
                    if tried[..tried_len].contains(&code) {
                        return;
                    }
                    tried[tried_len] = code;
                    tried_len += 1;
                    if let Some(mut candidate) =
                        self.gains_bounded(t, offset, best.0 + 64, tot_c, tot_a, tot_n)
                    {
                        candidate.0 -= 64;
                        if candidate.0 > best.0 {
                            *best = candidate;
                            *v = offset;
                        }
                    }
                };
                try_offset(center, &mut best, &mut v);
                if !t.is_multiple_of(cols) {
                    try_offset(self.field.get(t - 1), &mut best, &mut v);
                }
                if t >= cols {
                    try_offset(self.field.get(t - cols), &mut best, &mut v);
                }
                for step in [2i32, 1i32] {
                    let c = if step == 2 { center } else { v };
                    try_offset(
                        Vec2 {
                            x: c.x - step,
                            y: c.y,
                        },
                        &mut best,
                        &mut v,
                    );
                    try_offset(
                        Vec2 {
                            x: c.x + step,
                            y: c.y,
                        },
                        &mut best,
                        &mut v,
                    );
                    try_offset(
                        Vec2 {
                            x: c.x,
                            y: c.y - step,
                        },
                        &mut best,
                        &mut v,
                    );
                    try_offset(
                        Vec2 {
                            x: c.x,
                            y: c.y + step,
                        },
                        &mut best,
                        &mut v,
                    );
                }
            }
            self.field.put_vector(t, v, best.1);
        }
    }
}

#[inline(always)]
pub fn compensate(
    g: Grid,
    s: &Site,
    mut pred: Prediction,
    past_frame: &[Site],
    past_lookup: &Lookup,
    field: &Field,
) -> Prediction {
    let t = field.tile(&s.p);
    let mask = u32::from(field.data[t + 2 * field.count]);
    if mask == 0 {
        return pred;
    }
    let Some(r) = match_site(past_lookup, past_frame, s, field.get(t)) else {
        return pred;
    };
    let q = &r.p;
    if (mask & 1) != 0 {
        pred.r = q.r;
        pred.g = q.g;
        pred.b = q.b;
    } else if (mask & 2) != 0 {
        pred.r = halfway(pred.r, q.r);
        pred.g = ((u32::from(pred.g) + u32::from(q.g)) >> 1) as u8;
        pred.b = halfway(pred.b, q.b);
    }
    if (mask & CONTOUR) != 0 && kind(s, g) != 4 && kind(s, g) == kind(r, g) {
        pred.angle = q.angle;
    }
    if (mask & SURFACE) != 0 {
        pred.dx = q.dx;
        pred.dy = q.dy;
    }
    pred
}

pub fn residuals(
    f: &[Site],
    l: &Layout,
    past_frame: &[Site],
    past_lookup: &Lookup,
    field: &Field,
) -> Vec<u8> {
    let mut result = l.raw.clone();
    let n = l.n;
    for (i, s) in f.iter().enumerate() {
        let p = &s.p;
        let pred = compensate(l.grid, s, l.guesses[i], past_frame, past_lookup, field);
        result[7 * n + i] = p.dx.wrapping_sub(pred.dx);
        result[8 * n + i] = p.dy.wrapping_sub(pred.dy);
        result[9 * n + i] = p.angle.wrapping_sub(pred.angle);
        result[10 * n + i] = p.r.wrapping_sub(pred.r);
        result[11 * n + i] = p.g.wrapping_sub(pred.g);
        result[12 * n + i] = p.b.wrapping_sub(pred.b);
    }
    result
}

pub fn packet<E: FrameEncoder>(
    l: &Layout,
    residual: &[u8],
    vectors: &[u8],
    patches: &[u8],
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    put_u32(&mut buf, l.split as u32);
    let mut color = Vec::new();
    let rgb = &residual[10 * l.n..13 * l.n];
    if l.n >= 8192 && level >= 6 {
        color = rans::paint::encode(rgb, l.n);
        let standard = z.price(rgb, 6)?;
        if z.price(&color, 6)? + 64 >= standard {
            color.clear();
        }
    }
    put_u32(&mut buf, color.len() as u32);
    for table in &l.book.table {
        put_u32(&mut buf, table.len() as u32);
        for &v in table {
            put_u32(&mut buf, v);
        }
    }
    buf.extend_from_slice(vectors);
    if color.is_empty() {
        buf.extend_from_slice(residual);
    } else {
        buf.extend_from_slice(&residual[..10 * l.n]);
    }
    buf.extend_from_slice(&color);
    buf.extend_from_slice(patches);
    z.compress(&buf, level)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_with_lookup<E: FrameEncoder>(
    o: &Options,
    l: &Layout,
    f: &[Site],
    previous: &[Site],
    lookup: &Lookup,
    patches: &[u8],
    z: &mut E,
    votes: Option<&mut Votes>,
) -> Result<Vec<u8>> {
    let mut search = Search::new(f, previous, lookup, l, SIDE);
    let mut stationary_field = if o.plan && o.motion {
        Some(Field::new(l.grid, SIDE))
    } else {
        None
    };
    search.solve_with_votes_and_stationary(o.motion, votes, stationary_field.as_mut());
    let data = residuals(f, l, previous, lookup, &search.field);
    let mut best = packet(l, &data, &search.field.data, patches, z, o.level)?;
    if let Some(ref sf) = stationary_field {
        if sf.data != search.field.data {
            let s_data = residuals(f, l, previous, lookup, sf);
            let stationary = packet(l, &s_data, &sf.data, patches, z, o.level)?;
            if stationary.len() < best.len() {
                best = stationary;
            }
        }
    }
    Ok(best)
}

pub fn delta<E: FrameEncoder>(
    o: &Options,
    l: &Layout,
    f: &[Site],
    previous: &[Site],
    patches: &[u8],
    z: &mut E,
) -> Result<Vec<u8>> {
    let mut lookup = Lookup::new(l.grid, previous);
    for i in 0..previous.len() {
        lookup.add(previous, i);
    }
    delta_with_lookup(o, l, f, previous, &lookup, patches, z, None)
}

/// DP keyframe group planner (16-frame / 48 MiB bounded window).
#[derive(Default)]
pub struct Planner {
    groups: Vec<PlanGroup>,
    first: u32,
    best: usize,
    bytes: usize,
    votes: Option<Votes>,
}

struct PlanGroup {
    anchor: Frame,
    lookup: Option<Lookup>,
    packets: Vec<Vec<u8>>,
    cost: u64,
    parent: usize,
}

impl Planner {
    pub fn full(&self) -> bool {
        self.groups.len() >= 16 || self.bytes >= (48usize << 20)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append<E: FrameEncoder>(
        &mut self,
        o: &Options,
        z: &mut E,
        index: u32,
        key: Vec<u8>,
        f: Frame,
        l: &Layout,
        patches: &[u8],
    ) -> Result<()> {
        let here = self.groups.len();
        let mut current = PlanGroup {
            anchor: Frame::new(),
            lookup: None,
            packets: Vec::new(),
            cost: 0,
            parent: 0,
        };
        if here == 0 {
            self.first = index;
        } else {
            current.parent = self.best;
            current.cost = self.groups[self.best].cost;
        }
        self.bytes += key.len();
        current.cost += key.len() as u64;
        current.packets.push(key);
        self.best = here;
        let mut price = current.cost;

        if here >= o.group as usize {
            let retired = &mut self.groups[here - o.group as usize];
            retired.anchor = Frame::new();
            retired.lookup = None;
        }
        if o.motion && here > 0 && self.votes.is_none() {
            self.votes = Some(Votes::empty());
        }
        let max_back = (o.group as usize).min(here + 1);
        for back in 1..max_back {
            let g = &mut self.groups[here - back];
            let d = delta_with_lookup(
                o,
                l,
                &f,
                &g.anchor,
                g.lookup.as_ref().unwrap(),
                patches,
                z,
                self.votes.as_mut(),
            )?;
            self.bytes += d.len();
            g.cost += d.len() as u64;
            g.packets.push(d);
            if g.cost < price {
                self.best = here - back;
                price = g.cost;
            }
        }
        let mut lookup = Lookup::new(l.grid, &f);
        for i in 0..f.len() {
            lookup.add(&f, i);
        }
        current.anchor = f;
        current.lookup = Some(lookup);
        self.groups.push(current);
        Ok(())
    }

    #[cfg(all(feature = "rayon", feature = "zstd"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_parallel(
        &mut self,
        o: &Options,
        index: u32,
        key: Vec<u8>,
        f: Frame,
        l: &Layout,
        patches: &[u8],
    ) -> Result<()> {
        use crate::codec::ZstdCodec;
        use rayon::prelude::*;

        let here = self.groups.len();
        let mut current = PlanGroup {
            anchor: Frame::new(),
            lookup: None,
            packets: Vec::new(),
            cost: 0,
            parent: 0,
        };
        if here == 0 {
            self.first = index;
        } else {
            current.parent = self.best;
            current.cost = self.groups[self.best].cost;
        }
        self.bytes += key.len();
        current.cost += key.len() as u64;
        current.packets.push(key);
        self.best = here;
        let mut price = current.cost;

        if here >= o.group as usize {
            let retired = &mut self.groups[here - o.group as usize];
            retired.anchor = Frame::new();
            retired.lookup = None;
        }
        let max_back = (o.group as usize).min(here + 1);
        if max_back > 1 {
            let groups = &self.groups;
            let deltas: Vec<Vec<u8>> = (1..max_back)
                .into_par_iter()
                .map_init(
                    || {
                        let z = ZstdCodec::new();
                        let v = if o.motion { Some(Votes::empty()) } else { None };
                        (z, v)
                    },
                    |(z_res, votes_opt), back| -> Result<Vec<u8>> {
                        let z = match z_res {
                            Ok(z) => z,
                            Err(e) => return Err(e.clone()),
                        };
                        let g = &groups[here - back];
                        delta_with_lookup(
                            o,
                            l,
                            &f,
                            &g.anchor,
                            g.lookup.as_ref().unwrap(),
                            patches,
                            z,
                            votes_opt.as_mut(),
                        )
                    },
                )
                .collect::<Result<Vec<_>>>()?;

            for (offset, d) in deltas.into_iter().enumerate() {
                let back = offset + 1;
                let g = &mut self.groups[here - back];
                self.bytes += d.len();
                g.cost += d.len() as u64;
                g.packets.push(d);
                if g.cost < price {
                    self.best = here - back;
                    price = g.cost;
                }
            }
        }
        let mut lookup = Lookup::new(l.grid, &f);
        for i in 0..f.len() {
            lookup.add(&f, i);
        }
        current.anchor = f;
        current.lookup = Some(lookup);
        self.groups.push(current);
        Ok(())
    }

    pub fn flush<F>(&mut self, mut emit: F) -> Result<()>
    where
        F: FnMut(u32, u32, &[u8]) -> Result<()>,
    {
        if self.groups.is_empty() {
            return Ok(());
        }
        let mut path = vec![0usize; self.groups.len()];
        let mut end = self.groups.len();
        let mut idx = self.best;
        while end > 0 {
            path[idx..end].fill(idx);
            end = idx;
            idx = self.groups[idx].parent;
        }
        for (i, &id) in path.iter().enumerate() {
            emit(
                self.first + i as u32,
                self.first + id as u32,
                &self.groups[id].packets[i - id],
            )?;
        }
        self.groups.clear();
        self.bytes = 0;
        Ok(())
    }
}

/// Reusable decoder scratch space for lattice packets.
#[derive(Default)]
pub struct Workspace {
    pub residual: Vec<u8>,
    pub nodes: Vec<u8>,
    pub key_nodes: Vec<u8>,
    pub models: Vec<u32>,
    pub depth: Vec<u32>,
    pub working: Option<Box<Lookup>>,
    pub(crate) working_dec: Option<Box<DecodeLookup>>,
    pub(crate) ref_dec_compat: Option<Box<DecodeLookup>>,
    pub centers: Vec<u32>,
    pub row_ref: Vec<u32>,
    pub row_y: Vec<u32>,
}

/// Decoded plane views returned by [`read_planes`].
pub struct Residuals {
    pub field: Field,
    pub shapes: [Vec<u32>; 5],
    pub has_direct: bool,
    pub lanes_in_work: bool,
    pub lanes_offset: usize,
    pub lanes_len: usize,
    pub rgb_in_work: bool,
    pub rgb_offset: usize,
    pub rgb_len: usize,
    pub split: usize,
    pub end: usize,
}

impl Residuals {
    #[inline(always)]
    pub fn lanes<'a>(&self, data: &'a [u8], work: &'a Workspace) -> &'a [u8] {
        if self.lanes_in_work {
            &work.residual[self.lanes_offset..self.lanes_offset + self.lanes_len]
        } else {
            &data[self.lanes_offset..self.lanes_offset + self.lanes_len]
        }
    }

    #[inline(always)]
    pub fn rgb<'a>(&self, data: &'a [u8], work: &'a Workspace) -> &'a [u8] {
        if self.rgb_in_work {
            &work.residual[self.rgb_offset..self.rgb_offset + self.rgb_len]
        } else {
            &data[self.rgb_offset..self.rgb_offset + self.rgb_len]
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn read_planes(
    data: &[u8],
    n: usize,
    g: Grid,
    past_frame: Option<&[Site]>,
    key: bool,
    flags: u32,
    cached_tree: &mut Option<Box<forest::Map>>,
    work: &mut Workspace,
    keep_tree: bool,
    mut dest: Option<&mut [u32]>,
) -> Result<Residuals> {
    if key {
        if let Some(t) = cached_tree.take() {
            work.key_nodes = t.tree;
        }
    }

    let mut pos = 0usize;
    let take = |pos: &mut usize| -> Result<u32> {
        check(*pos + 4 <= data.len(), "Truncated lattice header")?;
        let v = read_u32(data, *pos);
        *pos += 4;
        Ok(v)
    };

    let split = take(&mut pos)? as usize;
    let color_bytes = take(&mut pos)? as usize;
    let packed = (flags & 1) != 0;
    if packed {
        let min_ctx = if (flags & 16) != 0 {
            rans::context::EXPANDED
        } else {
            rans::context::MINIMUM
        };
        let max_ctx = n
            .checked_mul(16)
            .and_then(|v| min_ctx.checked_add(v))
            .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
        check(
            color_bytes >= min_ctx && color_bytes <= max_ctx,
            "Bad context length",
        )?;
    } else {
        let max_paint = n
            .checked_mul(6)
            .and_then(|v| rans::paint::HEADER_BYTES.checked_add(v))
            .ok_or(crate::Error::Invalid("Oversized paint section"))?;
        check(
            color_bytes == 0 || color_bytes <= max_paint,
            "Oversized paint section",
        )?;
    }
    check(split <= n, "Invalid refinement offset")?;

    let mut shapes: [Vec<u32>; 5] = Default::default();
    for (k, table) in shapes.iter_mut().enumerate() {
        let length = take(&mut pos)? as usize;
        check(length <= 256, "Invalid shape table length")?;
        table.resize(length, 0);
        for value in table.iter_mut() {
            let v = take(&mut pos)?;
            check(
                (v & 255) < 8 && (((v >> 8) & 255) == 12) == (k == 4),
                "Invalid lattice shape",
            )?;
            *value = v;
        }
    }

    let mut field = Field::new(g, if (flags & 2) != 0 { 16 } else { SIDE });
    if !key {
        let flen = field.data.len();
        check(pos + flen <= data.len(), "Truncated motion field")?;
        field.data.copy_from_slice(&data[pos..pos + flen]);
        pos += flen;
        for i in 0..field.count {
            let mask = field.data[2 * field.count + i];
            check(mask < 16 && (mask & 3) != 3, "Invalid motion mode")?;
        }
    }

    let is_tree = (flags & 4) != 0;
    let tree_size = if is_tree { take(&mut pos)? as usize } else { 0 };
    let branch_start = pos;
    if is_tree {
        check(
            tree_size >= 4 && tree_size <= 3 * n && tree_size <= data.len() - pos,
            "Tree length",
        )?;
        pos += tree_size;
    }

    let plane_count = if is_tree {
        2usize
    } else if packed {
        5usize
    } else {
        10usize
    };
    let color_section = if color_bytes != 0 {
        color_bytes
    } else {
        n.checked_mul(3)
            .ok_or(crate::Error::Invalid("Invalid lattice planes"))?
    };
    let plane_bytes = plane_count
        .checked_mul(n)
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    let end = pos
        .checked_add(plane_bytes)
        .and_then(|v| v.checked_add(color_section))
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    let max_patches = n
        .checked_mul(2)
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    check(
        end <= data.len()
            && data.len() - end <= max_patches
            && (data.len() - end).is_multiple_of(8),
        "Invalid lattice planes",
    )?;

    let planes_start = pos;
    let (lanes_in_work, lanes_offset, lanes_len, rgb_in_work, rgb_offset, rgb_len);

    if packed {
        check(color_bytes > 0, "Missing model data")?;
        let need_res = PLANES * n;
        if work.residual.len() < need_res {
            work.residual.resize(need_res, 0);
        }
        let res_buf = &mut work.residual[..need_res];
        if is_tree {
            if (flags & 8) != 0 && cached_tree.is_none() {
                let pf = past_frame.ok_or(crate::Error::Invalid("Missing key tree"))?;
                let mut boundary = 0usize;
                while boundary < pf.len() && kind(&pf[boundary], g) < 4 {
                    boundary += 1;
                }
                let storage = core::mem::take(&mut work.key_nodes);
                let mut m = Box::new(forest::Map::new(g, storage));
                check(m.build(pf, boundary), "Overlapping key tree")?;
                m.mark(pf, boundary);
                *cached_tree = Some(m);
            }
            let storage = if keep_tree && key {
                core::mem::take(&mut work.key_nodes)
            } else {
                core::mem::take(&mut work.nodes)
            };
            let past_map = if (flags & 8) != 0 {
                cached_tree.as_deref()
            } else {
                None
            };
            let mut walker =
                forest::Walker::new(g, &field, past_map, None, Some(res_buf), n, split, storage);
            walker.direct = dest.take();
            walker.mark_ink = keep_tree && key;
            let branch = &data[branch_start..branch_start + tree_size];
            if (flags & 32) != 0 {
                walker.decode_batch(branch)?;
            } else {
                walker.decode_range(branch)?;
            }
            if keep_tree && key {
                *cached_tree = Some(Box::new(walker.map));
            } else {
                work.nodes = walker.map.tree;
            }
        }
        let res_buf = &mut work.residual[..need_res];
        let mut raw_idx = 0usize;
        for &k in &rans::context::RAW_LANES {
            if is_tree && k < 3 {
                continue;
            }
            let src_off = planes_start + raw_idx * n;
            res_buf[k * n..(k + 1) * n].copy_from_slice(&data[src_off..src_off + n]);
            raw_idx += 1;
        }
        let ctx_src = &data[planes_start + raw_idx * n..planes_start + raw_idx * n + color_bytes];
        if (flags & 16) != 0 {
            rans::context::decode::<true>(ctx_src, res_buf, n, split, Some(&mut work.models))?;
        } else {
            rans::context::decode::<false>(ctx_src, res_buf, n, split, Some(&mut work.models))?;
        }
        lanes_in_work = true;
        lanes_offset = 0;
        lanes_len = PLANES * n;
        rgb_in_work = true;
        rgb_offset = 10 * n;
        rgb_len = 3 * n;
    } else if color_bytes != 0 {
        let paint_src = &data[planes_start + 10 * n..planes_start + 10 * n + color_bytes];
        let need_rgb = 3 * n;
        if work.residual.len() < need_rgb {
            work.residual.resize(need_rgb, 0);
        }
        rans::paint::decode_with_scratch(
            paint_src,
            &mut work.residual[..need_rgb],
            n,
            Some(&mut work.models),
        )?;
        lanes_in_work = false;
        lanes_offset = planes_start;
        lanes_len = 10 * n;
        rgb_in_work = true;
        rgb_offset = 0;
        rgb_len = 3 * n;
    } else {
        lanes_in_work = false;
        lanes_offset = planes_start;
        lanes_len = 10 * n;
        rgb_in_work = false;
        rgb_offset = planes_start + 10 * n;
        rgb_len = 3 * n;
    }

    Ok(Residuals {
        field,
        shapes,
        has_direct: is_tree,
        lanes_in_work,
        lanes_offset,
        lanes_len,
        rgb_in_work,
        rgb_offset,
        rgb_len,
        split,
        end,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn unpack(
    data: &[u8],
    n: usize,
    g: Grid,
    anchor_sites: &[Site],
    previous: &mut Option<Box<Lookup>>,
    key: bool,
    pose: &mut Pose,
    flags: u32,
    cached_tree: &mut Option<Box<forest::Map>>,
    work: &mut Workspace,
    capture_inspect: bool,
) -> Result<()> {
    check(key || previous.is_some(), "Missing reference")?;
    let mut ref_dec = work.ref_dec_compat.take();
    if !key {
        let lu = previous.as_deref().unwrap();
        let dec = ref_dec.get_or_insert_with(|| Box::new(DecodeLookup::empty(g)));
        dec.copy_from_lookup(lu);
    }
    let res = unpack_decoded(
        data,
        n,
        g,
        anchor_sites,
        &mut ref_dec,
        key,
        pose,
        flags,
        cached_tree,
        work,
        capture_inspect,
        false,
        true,
    );
    if res.is_ok() && key {
        if let Some(ref dec) = ref_dec {
            let lu = previous.get_or_insert_with(|| {
                Box::new(Lookup {
                    g,
                    tiles: Vec::new(),
                    raster: Vec::new(),
                })
            });
            dec.copy_to_lookup(lu);
        }
    }
    work.ref_dec_compat = ref_dec;
    res
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_decoded(
    data: &[u8],
    n: usize,
    g: Grid,
    anchor_sites: &[Site],
    previous: &mut Option<Box<DecodeLookup>>,
    key: bool,
    pose: &mut Pose,
    flags: u32,
    cached_tree: &mut Option<Box<forest::Map>>,
    work: &mut Workspace,
    capture_inspect: bool,
    keep_tree: bool,
    full_site_ids: bool,
) -> Result<()> {
    check(key || previous.is_some(), "Missing reference")?;
    let past_frame = if key { None } else { Some(anchor_sites) };
    let mut centers = core::mem::take(&mut work.centers);
    let direct_arg = if (flags & 4) != 0 {
        if centers.len() < n {
            centers.resize(n, 0);
        }
        Some(&mut centers[..n])
    } else {
        None
    };
    let inputs_res = read_planes(
        data,
        n,
        g,
        past_frame,
        key,
        flags,
        cached_tree,
        work,
        keep_tree,
        direct_arg,
    );
    work.centers = centers;
    let inputs = inputs_res?;

    let planes_start = if inputs.lanes_in_work {
        &work.residual[inputs.lanes_offset..]
    } else {
        &data[inputs.lanes_offset..]
    };
    let split = inputs.split;
    let end = inputs.end;

    // Prepare split-plane DecodeLookup and fuse tile registration into site_init.
    let mut active_lookup = if !key {
        let mut l = work
            .working_dec
            .take()
            .unwrap_or_else(|| Box::new(DecodeLookup::empty(g)));
        l.prepare_tiles(g);
        l
    } else {
        let mut l = previous
            .take()
            .unwrap_or_else(|| Box::new(DecodeLookup::empty(g)));
        l.prepare_tiles(g);
        l
    };

    let tile_cols = (g.width >> 3) as usize;
    let mut tile_count = 0u32;
    let mut last_tile = usize::MAX;

    pose.sites.resize(n, Site::default());
    let sites_out = &mut pose.sites[..n];

    let l3 = &planes_start[3 * n..4 * n];
    let l4 = &planes_start[4 * n..5 * n];

    if inputs.has_direct {
        let centers = &work.centers[..n];
        let l0 = &planes_start[..split];
        if full_site_ids {
            let tile_cols_u32 = g.width >> 3;
            for i in 0..split {
                let xy = centers[i];
                let k = u32::from(l0[i] & 3);
                let px = xy as u16;
                let py = (xy >> 16) as u16;
                let cx = u32::from(px >> 4);
                let cy = u32::from(py >> 4);
                let tx = (cx >> 3) as usize;
                let ty = (cy >> 3) as usize;
                let tile_idx = ty * tile_cols + tx;
                if tile_idx != last_tile {
                    last_tile = tile_idx;
                    let slot = &mut active_lookup.tiles[tile_idx];
                    if *slot == 0 {
                        tile_count += 1;
                        *slot = tile_count;
                    }
                }
                let m = u32::from(SPREAD[(cx & 7) as usize] | (SPREAD[(cy & 7) as usize] << 1));
                let id = (((cy >> 3) * tile_cols_u32 + (cx >> 3)) << 8) + (m << 2) + k;
                let index = l3[i] as usize;
                let shapes_k = &inputs.shapes[k as usize];
                check(index < shapes_k.len(), "Invalid shape index")?;
                let sh = shapes_k[index];
                sites_out[i] = Site {
                    id,
                    p: Point {
                        x: px,
                        y: py,
                        major: (sh >> 8) as u8,
                        minor: (sh >> 16) as u8,
                        thickness: (sh >> 24) as u8,
                        a: l4[i],
                        ..Point::default()
                    },
                    group: sh as u8,
                };
            }
            let ink_shapes = &inputs.shapes[4];
            let ink_base = 4 * g.grid;
            for i in split..n {
                let xy = centers[i];
                let px = xy as u16;
                let py = (xy >> 16) as u16;
                let cx = u32::from(px >> 4);
                let cy = u32::from(py >> 4);
                let tile_idx = ((cy >> 3) as usize) * tile_cols + ((cx >> 3) as usize);
                if tile_idx != last_tile {
                    last_tile = tile_idx;
                    let slot = &mut active_lookup.tiles[tile_idx];
                    if *slot == 0 {
                        tile_count += 1;
                        *slot = tile_count;
                    }
                }
                let id = ink_base + cy * g.width + cx;
                let index = l3[i] as usize;
                check(index < ink_shapes.len(), "Invalid shape index")?;
                let sh = ink_shapes[index];
                sites_out[i] = Site {
                    id,
                    p: Point {
                        x: px,
                        y: py,
                        major: (sh >> 8) as u8,
                        minor: (sh >> 16) as u8,
                        thickness: (sh >> 24) as u8,
                        a: l4[i],
                        ..Point::default()
                    },
                    group: sh as u8,
                };
            }
        } else {
            // Fast playback path: skip Morton/linear id recomputation; store `k` (`0..3`) for base
            // and `4 * g.grid` for ink so `kind(s, g)` and `s.id & 3` remain exact.
            for i in 0..split {
                let xy = centers[i];
                let k = u32::from(l0[i] & 3);
                let px = xy as u16;
                let py = (xy >> 16) as u16;
                let tile_idx = ((py >> 7) as usize) * tile_cols + ((px >> 7) as usize);
                if tile_idx != last_tile {
                    last_tile = tile_idx;
                    let slot = &mut active_lookup.tiles[tile_idx];
                    if *slot == 0 {
                        tile_count += 1;
                        *slot = tile_count;
                    }
                }
                let index = l3[i] as usize;
                let shapes_k = &inputs.shapes[k as usize];
                check(index < shapes_k.len(), "Invalid shape index")?;
                let sh = shapes_k[index];
                sites_out[i] = Site {
                    id: k,
                    p: Point {
                        x: px,
                        y: py,
                        major: (sh >> 8) as u8,
                        minor: (sh >> 16) as u8,
                        thickness: (sh >> 24) as u8,
                        a: l4[i],
                        ..Point::default()
                    },
                    group: sh as u8,
                };
            }
            let ink_shapes = &inputs.shapes[4];
            let ink_id = 4 * g.grid;
            for i in split..n {
                let xy = centers[i];
                let px = xy as u16;
                let py = (xy >> 16) as u16;
                let tile_idx = ((py >> 7) as usize) * tile_cols + ((px >> 7) as usize);
                if tile_idx != last_tile {
                    last_tile = tile_idx;
                    let slot = &mut active_lookup.tiles[tile_idx];
                    if *slot == 0 {
                        tile_count += 1;
                        *slot = tile_count;
                    }
                }
                let index = l3[i] as usize;
                check(index < ink_shapes.len(), "Invalid shape index")?;
                let sh = ink_shapes[index];
                sites_out[i] = Site {
                    id: ink_id,
                    p: Point {
                        x: px,
                        y: py,
                        major: (sh >> 8) as u8,
                        minor: (sh >> 16) as u8,
                        thickness: (sh >> 24) as u8,
                        a: l4[i],
                        ..Point::default()
                    },
                    group: sh as u8,
                };
            }
        }
    } else {
        let mut next = 0u32;
        for i in 0..n {
            let code = u32::from(planes_start[i])
                | (u32::from(planes_start[n + i]) << 8)
                | (u32::from(planes_start[2 * n + i]) << 16);
            let k: u32;
            let id: u32;
            if i < split {
                k = code & 3;
                let start = next.wrapping_add(code >> 2) & 0x3fffff;
                check(
                    start < g.grid && (start & (area(k) - 1)) == 0,
                    "Invalid leaf",
                )?;
                id = 4 * (start + shift(k)) + k;
                next = start + area(k);
            } else {
                if i == split {
                    next = 0;
                }
                k = 4;
                let pix = next.wrapping_add(code) & 0xffffff;
                check(pix < g.grid, "Invalid refinement")?;
                id = 4 * g.grid + pix;
                next = pix + 1;
            }
            check(i == 0 || id >= sites_out[i - 1].id, "Unsorted lattice")?;
            let mut p = Point::default();
            g.center(id, &mut p);
            let tile_idx = ((p.y >> 7) as usize) * tile_cols + ((p.x >> 7) as usize);
            if tile_idx != last_tile {
                last_tile = tile_idx;
                let slot = &mut active_lookup.tiles[tile_idx];
                if *slot == 0 {
                    tile_count += 1;
                    *slot = tile_count;
                }
            }
            let index = l3[i] as usize;
            check(
                index < inputs.shapes[k as usize].len(),
                "Invalid shape index",
            )?;
            let sh = inputs.shapes[k as usize][index];
            p.major = (sh >> 8) as u8;
            p.minor = (sh >> 16) as u8;
            p.thickness = (sh >> 24) as u8;
            p.a = l4[i];
            sites_out[i] = Site {
                id,
                p,
                group: sh as u8,
            };
        }
    }

    // Allocate leaf plane (256 B/tile) and ink plane ONLY on keyframes that have ink sites.
    active_lookup.finish_planes(tile_count, key && split < n);

    if capture_inspect {
        pose.unsorted_guide.resize(4 * n, 0);
    } else {
        pose.unsorted_guide.clear();
    }

    let mut last = Point::default();
    let mut min_b = u32::MAX;
    let mut max_b = 0u32;

    #[allow(clippy::too_many_arguments)]
    fn recover_base<const DELTA: bool>(
        g: Grid,
        sites: &mut [Site],
        lookup: &mut DecodeLookup,
        past_frame: &[Site],
        past_lookup: Option<&DecodeLookup>,
        field: &Field,
        planes_start: &[u8],
        rgb: &[u8],
        n: usize,
        split: usize,
        last: &mut Point,
        guide: &mut [u8],
        min_b: &mut u32,
        max_b: &mut u32,
    ) {
        if split == 0 {
            return;
        }
        let capture = !guide.is_empty();
        let tile_cols = (g.width >> 3) as usize;
        let mv_shift = if field.span == 16 { 1usize } else { 2usize };
        let field_cols = field.cols as usize;
        let field_count = field.count;

        let p_zlo = &planes_start[5 * n..5 * n + split];
        let p_zhi = &planes_start[6 * n..6 * n + split];
        let p_dx = &planes_start[7 * n..7 * n + split];
        let p_dy = &planes_start[8 * n..8 * n + split];
        let p_ang = &planes_start[9 * n..9 * n + split];
        let p_r = &rgb[..split];
        let p_g = &rgb[n..n + split];
        let p_b = &rgb[2 * n..2 * n + split];

        let mut cur_tile = usize::MAX;
        let mut cur_slot = 0usize;
        let mut left_slot = 0usize;
        let mut top_slot = 0usize;
        let mut tile_mask = 0u32;
        let mut tile_vx = 0i32;
        let mut tile_vy = 0i32;
        let mut loc_min = *min_b;
        let mut loc_max = *max_b;

        for i in 0..split {
            let s = sites[i];
            let p = s.p;
            let x = (p.x >> 4) as usize;
            let y = (p.y >> 4) as usize;
            let k = s.id & 3;
            let stride = 1usize << k;
            let tx = x >> 3;
            let ty = y >> 3;
            let tile_idx = ty * tile_cols + tx;

            if tile_idx != cur_tile {
                cur_tile = tile_idx;
                cur_slot = lookup.tiles[tile_idx] as usize;
                left_slot = if tx > 0 {
                    lookup.tiles[tile_idx - 1] as usize
                } else {
                    0
                };
                top_slot = if ty > 0 {
                    lookup.tiles[tile_idx - tile_cols] as usize
                } else {
                    0
                };
                if DELTA {
                    let mt = (ty >> mv_shift) * field_cols + (tx >> mv_shift);
                    tile_mask = u32::from(field.data[mt + 2 * field_count]);
                    tile_vx = i32::from(field.data[mt]) - 128;
                    tile_vy = i32::from(field.data[mt + field_count]) - 128;
                }
            }
            let lx = x & 7;
            let ly = y & 7;

            let mut pred = Prediction {
                z: plane(&p, last),
                dx: last.dx,
                dy: last.dy,
                angle: 0,
                r: last.r,
                g: last.g,
                b: last.b,
            };

            let mut guide_mode = 0u8;
            if !DELTA || tile_mask == 0 {
                let left_idx = if lx >= stride {
                    lookup.leaf[cur_slot][(ly << 3) | (lx - stride)]
                } else {
                    lookup.leaf[left_slot][(ly << 3) | (lx.wrapping_sub(stride) & 7)]
                };
                let top_idx = if ly >= stride {
                    lookup.leaf[cur_slot][((ly - stride) << 3) | lx]
                } else {
                    lookup.leaf[top_slot][((ly.wrapping_sub(stride) & 7) << 3) | lx]
                };

                if left_idx != 0 && top_idx != 0 {
                    let lp = &sites[(left_idx - 1) as usize].p;
                    let tp = &sites[(top_idx - 1) as usize].p;
                    pred.r = halfway(lp.r, tp.r);
                    pred.b = halfway(lp.b, tp.b);
                    pred.g = ((u32::from(lp.g) + u32::from(tp.g)) >> 1) as u8;
                    pred.angle = if distance8(i32::from(lp.angle) - i32::from(tp.angle)) < 50 {
                        halfway(lp.angle, tp.angle)
                    } else {
                        lp.angle
                    };
                } else if left_idx != 0 {
                    let qp = &sites[(left_idx - 1) as usize].p;
                    pred.r = qp.r;
                    pred.b = qp.b;
                    pred.g = qp.g;
                    pred.angle = qp.angle;
                } else if top_idx != 0 {
                    let qp = &sites[(top_idx - 1) as usize].p;
                    pred.r = qp.r;
                    pred.b = qp.b;
                    pred.g = qp.g;
                    pred.angle = qp.angle;
                }
            } else {
                let rx = (x as i32 + tile_vx) as u32;
                let ry = (y as i32 + tile_vy) as u32;
                let past_site = if rx < g.width && ry < g.height {
                    let pi = past_lookup.unwrap().find_leaf_idx(rx, ry);
                    if pi != 0 {
                        Some(&past_frame[(pi - 1) as usize])
                    } else {
                        None
                    }
                } else {
                    None
                };

                let copy_rgb = past_site.is_some() && (tile_mask & 1) != 0;
                let copy_ang =
                    (tile_mask & CONTOUR) != 0 && past_site.is_some_and(|r| (r.id & 3) == k);

                if !(copy_rgb && copy_ang) {
                    let left_idx = if lx >= stride {
                        lookup.leaf[cur_slot][(ly << 3) | (lx - stride)]
                    } else {
                        lookup.leaf[left_slot][(ly << 3) | (lx.wrapping_sub(stride) & 7)]
                    };
                    let top_idx = if ly >= stride {
                        lookup.leaf[cur_slot][((ly - stride) << 3) | lx]
                    } else {
                        lookup.leaf[top_slot][((ly.wrapping_sub(stride) & 7) << 3) | lx]
                    };

                    if left_idx != 0 && top_idx != 0 {
                        let lp = &sites[(left_idx - 1) as usize].p;
                        let tp = &sites[(top_idx - 1) as usize].p;
                        if !copy_rgb {
                            pred.r = halfway(lp.r, tp.r);
                            pred.b = halfway(lp.b, tp.b);
                            pred.g = ((u32::from(lp.g) + u32::from(tp.g)) >> 1) as u8;
                        }
                        if !copy_ang {
                            pred.angle =
                                if distance8(i32::from(lp.angle) - i32::from(tp.angle)) < 50 {
                                    halfway(lp.angle, tp.angle)
                                } else {
                                    lp.angle
                                };
                        }
                    } else if left_idx != 0 {
                        let qp = &sites[(left_idx - 1) as usize].p;
                        pred.r = qp.r;
                        pred.b = qp.b;
                        pred.g = qp.g;
                        pred.angle = qp.angle;
                    } else if top_idx != 0 {
                        let qp = &sites[(top_idx - 1) as usize].p;
                        pred.r = qp.r;
                        pred.b = qp.b;
                        pred.g = qp.g;
                        pred.angle = qp.angle;
                    }
                }

                if let Some(r) = past_site {
                    let q = &r.p;
                    if copy_rgb {
                        pred.r = q.r;
                        pred.g = q.g;
                        pred.b = q.b;
                    } else if (tile_mask & 2) != 0 {
                        pred.r = halfway(pred.r, q.r);
                        pred.g = ((u32::from(pred.g) + u32::from(q.g)) >> 1) as u8;
                        pred.b = halfway(pred.b, q.b);
                    }
                    if copy_ang {
                        pred.angle = q.angle;
                    }
                    if (tile_mask & SURFACE) != 0 {
                        pred.dx = q.dx;
                        pred.dy = q.dy;
                    }
                    guide_mode = (tile_mask & 3) as u8;
                }
            }

            // Write leaf occupancy directly into the cached 64-entry active tile.
            let val = (i + 1) as u32;
            let cur_leaf = &mut lookup.leaf[cur_slot];
            if stride == 1 {
                cur_leaf[(ly << 3) | lx] = val;
            } else if stride == 2 {
                let at = ((ly & !1) << 3) | (lx & !1);
                cur_leaf[at] = val;
                cur_leaf[at + 1] = val;
                cur_leaf[at + 8] = val;
                cur_leaf[at + 9] = val;
            } else if stride == 4 {
                let at = ((ly & !3) << 3) | (lx & !3);
                for row in 0..4 {
                    let r = at + (row << 3);
                    cur_leaf[r] = val;
                    cur_leaf[r + 1] = val;
                    cur_leaf[r + 2] = val;
                    cur_leaf[r + 3] = val;
                }
            } else {
                cur_leaf.fill(val);
            }

            if capture {
                let gslot = &mut guide[4 * i..4 * i + 4];
                gslot[0] = pred.r.wrapping_add(pred.g);
                gslot[1] = pred.g;
                gslot[2] = pred.b.wrapping_add(pred.g);
                gslot[3] = guide_mode;
            }

            let out_p = &mut sites[i].p;
            let dz = u16::from(p_zlo[i]) | (u16::from(p_zhi[i]) << 8);
            let out_z = pred.z.wrapping_add(unzig(dz));
            out_p.z = out_z;
            out_p.dx = pred.dx.wrapping_add(p_dx[i]);
            out_p.dy = pred.dy.wrapping_add(p_dy[i]);
            out_p.angle = pred.angle.wrapping_add(p_ang[i]);
            out_p.r = pred.r.wrapping_add(p_r[i]);
            out_p.g = pred.g.wrapping_add(p_g[i]);
            out_p.b = pred.b.wrapping_add(p_b[i]);
            *last = *out_p;

            let b = (u32::from(s.group) << 16) + (65535 - u32::from(out_z));
            loc_min = loc_min.min(b);
            loc_max = loc_max.max(b);
        }
        *min_b = loc_min;
        *max_b = loc_max;
    }

    #[allow(clippy::too_many_arguments)]
    fn recover_ink<const DELTA: bool>(
        g: Grid,
        sites: &mut [Site],
        lookup: &mut DecodeLookup,
        past_frame: &[Site],
        past_lookup: Option<&DecodeLookup>,
        field: &Field,
        planes_start: &[u8],
        rgb: &[u8],
        n: usize,
        split: usize,
        last: &mut Point,
        guide: &mut [u8],
        row_ref: &mut Vec<u32>,
        row_y: &mut Vec<u32>,
        min_b: &mut u32,
        max_b: &mut u32,
    ) {
        if split >= n {
            return;
        }
        let capture = !guide.is_empty();
        let tile_cols = (g.width >> 3) as usize;
        let mv_shift = if field.span == 16 { 1usize } else { 2usize };
        let field_cols = field.cols as usize;
        let field_count = field.count;

        let p_zlo = &planes_start[5 * n..6 * n];
        let p_zhi = &planes_start[6 * n..7 * n];
        let p_dx = &planes_start[7 * n..8 * n];
        let p_dy = &planes_start[8 * n..9 * n];
        let p_ang = &planes_start[9 * n..10 * n];
        let p_r = &rgb[..n];
        let p_g = &rgb[n..2 * n];
        let p_b = &rgb[2 * n..3 * n];

        row_ref.clear();
        row_ref.resize(g.width as usize, 0);
        row_y.clear();
        row_y.resize(g.width as usize, 0);

        let mut prevxy = u32::MAX;
        let mut left_idx = 0u32;
        let mut top_idx = 0u32;
        let mut cur_tile = usize::MAX;
        let mut cur_slot = 0usize;
        let mut tile_mask = 0u32;
        let mut tile_vx = 0i32;
        let mut tile_vy = 0i32;
        let mut loc_min = *min_b;
        let mut loc_max = *max_b;

        for i in split..n {
            let s = sites[i];
            let p = s.p;
            let x = (p.x >> 4) as usize;
            let y = (p.y >> 4) as usize;
            let xy = u32::from(p.x) | (u32::from(p.y) << 16);
            let tx = x >> 3;
            let ty = y >> 3;
            let tile_idx = ty * tile_cols + tx;

            if tile_idx != cur_tile {
                cur_tile = tile_idx;
                cur_slot = lookup.tiles[tile_idx] as usize;
                if DELTA {
                    let mt = (ty >> mv_shift) * field_cols + (tx >> mv_shift);
                    tile_mask = u32::from(field.data[mt + 2 * field_count]);
                    tile_vx = i32::from(field.data[mt]) - 128;
                    tile_vy = i32::from(field.data[mt + field_count]) - 128;
                }
            }
            let at = ((y & 7) << 3) | (x & 7);
            let parent_idx = lookup.leaf[cur_slot][at];
            let parent = if parent_idx != 0 {
                Some(&sites[(parent_idx - 1) as usize])
            } else {
                None
            };

            if prevxy != xy {
                left_idx = if xy.wrapping_sub(16) == prevxy {
                    i as u32
                } else {
                    0
                };
                top_idx = if row_y[x] == y as u32 { row_ref[x] } else { 0 };
                prevxy = xy;
            }
            row_y[x] = (y + 1) as u32;
            row_ref[x] = (i + 1) as u32;

            let mut pred = local(&p, last, parent);

            let past_site: Option<&Site> = if DELTA && tile_mask != 0 {
                let rx = (x as i32 + tile_vx) as u32;
                let ry = (y as i32 + tile_vy) as u32;
                if rx < g.width && ry < g.height {
                    let pi = past_lookup.unwrap().find_ink_or_leaf_idx(rx, ry);
                    if pi != 0 {
                        Some(&past_frame[(pi - 1) as usize])
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let copy_rgb = DELTA && past_site.is_some() && (tile_mask & 1) != 0;
            if !copy_rgb {
                if left_idx != 0 && top_idx != 0 {
                    let lp = &sites[(left_idx - 1) as usize].p;
                    let tp = &sites[(top_idx - 1) as usize].p;
                    pred.r = halfway(lp.r, tp.r);
                    pred.b = halfway(lp.b, tp.b);
                    pred.g = ((u32::from(lp.g) + u32::from(tp.g)) >> 1) as u8;
                } else if left_idx != 0 {
                    let qp = &sites[(left_idx - 1) as usize].p;
                    pred.r = qp.r;
                    pred.b = qp.b;
                    pred.g = qp.g;
                } else if top_idx != 0 {
                    let qp = &sites[(top_idx - 1) as usize].p;
                    pred.r = qp.r;
                    pred.b = qp.b;
                    pred.g = qp.g;
                }
                if let Some(par) = parent {
                    pred.r = nudge(pred.r, par.p.r);
                    pred.g = pred
                        .g
                        .wrapping_add(div3_trunc(i32::from(par.p.g) - i32::from(pred.g)) as u8);
                    pred.b = nudge(pred.b, par.p.b);
                }
            }

            if !DELTA {
                lookup.ink[cur_slot][at] = (i + 1) as u32;
            } else if let Some(r) = past_site {
                let q = &r.p;
                if (tile_mask & 1) != 0 {
                    pred.r = q.r;
                    pred.g = q.g;
                    pred.b = q.b;
                } else if (tile_mask & 2) != 0 {
                    pred.r = halfway(pred.r, q.r);
                    pred.g = ((u32::from(pred.g) + u32::from(q.g)) >> 1) as u8;
                    pred.b = halfway(pred.b, q.b);
                }
                if (tile_mask & SURFACE) != 0 {
                    pred.dx = q.dx;
                    pred.dy = q.dy;
                }
            }

            if capture {
                let gslot = &mut guide[4 * i..4 * i + 4];
                gslot[0] = pred.r.wrapping_add(pred.g);
                gslot[1] = pred.g;
                gslot[2] = pred.b.wrapping_add(pred.g);
                gslot[3] = if DELTA && past_site.is_some() {
                    (tile_mask & 3) as u8
                } else {
                    0
                };
            }

            let out_p = &mut sites[i].p;
            let dz = u16::from(p_zlo[i]) | (u16::from(p_zhi[i]) << 8);
            let out_z = pred.z.wrapping_add(unzig(dz));
            out_p.z = out_z;
            out_p.dx = pred.dx.wrapping_add(p_dx[i]);
            out_p.dy = pred.dy.wrapping_add(p_dy[i]);
            out_p.angle = pred.angle.wrapping_add(p_ang[i]);
            out_p.r = pred.r.wrapping_add(p_r[i]);
            out_p.g = pred.g.wrapping_add(p_g[i]);
            out_p.b = pred.b.wrapping_add(p_b[i]);
            *last = *out_p;

            let b = (u32::from(s.group) << 16) + (65535 - u32::from(out_z));
            loc_min = loc_min.min(b);
            loc_max = loc_max.max(b);
        }
        *min_b = loc_min;
        *max_b = loc_max;
    }

    let planes_start = if inputs.lanes_in_work {
        &work.residual[inputs.lanes_offset..]
    } else {
        &data[inputs.lanes_offset..]
    };
    let rgb = if inputs.rgb_in_work {
        &work.residual[inputs.rgb_offset..]
    } else {
        &data[inputs.rgb_offset..]
    };

    if !key {
        let past_lookup_ref = previous.as_deref();
        recover_base::<true>(
            g,
            &mut pose.sites,
            &mut active_lookup,
            anchor_sites,
            past_lookup_ref,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            &mut last,
            &mut pose.unsorted_guide,
            &mut min_b,
            &mut max_b,
        );
        recover_ink::<true>(
            g,
            &mut pose.sites,
            &mut active_lookup,
            anchor_sites,
            past_lookup_ref,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            &mut last,
            &mut pose.unsorted_guide,
            &mut work.row_ref,
            &mut work.row_y,
            &mut min_b,
            &mut max_b,
        );
        work.working_dec = Some(active_lookup);
    } else {
        recover_base::<false>(
            g,
            &mut pose.sites,
            &mut active_lookup,
            anchor_sites,
            None,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            &mut last,
            &mut pose.unsorted_guide,
            &mut min_b,
            &mut max_b,
        );
        recover_ink::<false>(
            g,
            &mut pose.sites,
            &mut active_lookup,
            anchor_sites,
            None,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            &mut last,
            &mut pose.unsorted_guide,
            &mut work.row_ref,
            &mut work.row_y,
            &mut min_b,
            &mut max_b,
        );
        *previous = Some(active_lookup);
    }

    scatter_with_minmax(
        pose,
        data,
        end,
        data.len(),
        Some(&mut work.depth),
        min_b,
        max_b,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::register_pose;
    use crate::wire::Options;

    #[test]
    fn search_gains_bounded_matches_exact_gains() {
        let opts = Options {
            stride: 16,
            width: 128,
            height: 128,
            lattice: true,
            motion: true,
            ..Options::default()
        };
        let grid = Grid::new(&opts);
        let build_raw = |dx: i32, dy: i32| -> Vec<u8> {
            let mut raw = Vec::new();
            let mut z = 50000u16;
            for ty in 1..15i32 {
                for tx in 1..15i32 {
                    for sy in 0..4i32 {
                        for sx in 0..4i32 {
                            let x = tx * 8 + sx + dx;
                            let y = ty * 8 + sy + dy;
                            if x < 0 || y < 0 || x as u32 >= grid.width || y as u32 >= grid.height {
                                continue;
                            }
                            let h = ((tx * 8 + sx) as u32).wrapping_mul(2654435761)
                                ^ ((ty * 8 + sy) as u32).wrapping_mul(2246822519);
                            let g = (64 + (h & 127)) as u8;
                            let p = Point {
                                x: (x * 16 + 8) as u16,
                                y: (y * 16 + 8) as u16,
                                z,
                                dx: 128u8.wrapping_add(((h >> 8) & 7) as u8),
                                dy: 128u8.wrapping_add(((h >> 12) & 7) as u8),
                                major: 18,
                                minor: 14,
                                angle: ((h >> 16) & 255) as u8,
                                thickness: 40,
                                r: g.wrapping_add(((h >> 4) & 15) as u8),
                                g,
                                b: g.wrapping_sub(((h >> 20) & 15) as u8),
                                a: 254,
                            };
                            z = z.saturating_sub(1);
                            let mut b = [0u8; 16];
                            p.write_le_bytes(&mut b);
                            raw.extend_from_slice(&b);
                        }
                    }
                }
            }
            raw
        };

        let raw0 = build_raw(0, 0);
        let raw1 = build_raw(3, -2);
        let mut f0 = Vec::new();
        let mut p0 = Vec::new();
        assert!(register_pose(&raw0, grid, &mut f0, &mut p0));
        let mut f1 = Vec::new();
        let mut p1 = Vec::new();
        assert!(register_pose(&raw1, grid, &mut f1, &mut p1));

        let mut l1 = Layout::new(grid, f1.len());
        assert!(l1.prepare(&f1));
        let mut lu0 = Lookup::new(grid, &f0);
        for i in 0..f0.len() {
            lu0.add(&f0, i);
        }

        let search = Search::new(&f1, &f0, &lu0, &l1, SIDE);
        let test_vecs = [
            Vec2 { x: 0, y: 0 },
            Vec2 { x: -3, y: 2 },
            Vec2 { x: -2, y: 1 },
            Vec2 { x: 5, y: -4 },
            Vec2 { x: 16, y: 16 },
        ];
        let mut pruned_count = 0usize;
        for t in 0..search.field.count {
            if search.tile_points(t).len() < 4 {
                continue;
            }
            let (tc, ta, tn) = search.tile_intra_totals(t);
            let base = search.gains(t, Vec2 { x: 0, y: 0 });
            for &v in &test_vecs {
                let exact = search.gains(t, v);
                for thresh in [0, base.0, base.0 + 64, exact.0 - 1, exact.0, exact.0 + 1] {
                    match search.gains_bounded(t, v, thresh, tc, ta, tn) {
                        Some(bounded) => assert_eq!(
                            bounded, exact,
                            "gains_bounded exact mismatch tile={t} v={v:?} thresh={thresh}"
                        ),
                        None => {
                            pruned_count += 1;
                            assert!(
                                exact.0 <= thresh,
                                "gains_bounded pruned winning candidate exact={} > thresh={thresh}",
                                exact.0
                            );
                        }
                    }
                }
            }
        }
        assert!(
            pruned_count > 0,
            "expected gains_bounded to prune losing candidates"
        );
    }
}
