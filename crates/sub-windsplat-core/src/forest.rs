use alloc::vec;
use alloc::vec::Vec;

use crate::error::{check, Result};
use crate::grid::{Grid, Site};
use crate::lattice::{area, kind, shift, Field, Vec2};
use crate::rans::batch::{BatchDecoder, BatchEncoder};

pub const LEAF: u8 = 128;

#[derive(Clone, Copy)]
struct Count {
    one: u16,
    total: u16,
}

impl Default for Count {
    fn default() -> Self {
        Self { one: 1, total: 2 }
    }
}

impl Count {
    #[inline(always)]
    fn observe(&mut self, v: bool) {
        self.one += u16::from(v);
        self.total += 1;
        if self.total == 4096 {
            self.one = (self.one + 1) >> 1;
            self.total = 2049;
        }
    }
}

/// Precomputed exact 64-bit reciprocals `ceil(2^64 / d)` for `d in 2..=4095`.
///
/// For `num = (hi - lo) * one < 2^44` and `d = total in [2, 4095]`:
/// `((u128::from(num) * u128::from(RANGE_RECIP[d])) >> 64) == num / d`
/// with zero rounding error (`num * (d - 1) < 2^56 << 2^64`).
static RANGE_RECIP: [u64; 4096] = {
    let mut lut = [0u64; 4096];
    let mut d = 2usize;
    while d < 4096 {
        lut[d] = (1u128 << 64).div_ceil(d as u128) as u64;
        d += 1;
    }
    lut
};

#[inline(always)]
fn range_div(num: u64, total: u16) -> u32 {
    let recip = RANGE_RECIP[total as usize];
    ((u128::from(num) * u128::from(recip)) >> 64) as u32
}

/// Trait abstracting adaptive binary range coding (WSP5) and batched static binary rANS (WSP6).
pub trait TreeCoder {
    const READ: bool;
    fn bit(&mut self, index: usize, v: bool) -> Result<bool>;
}

/// WSP5 adaptive binary range encoder.
pub struct RangeEncoder {
    lo: u32,
    hi: u32,
    data: Vec<u8>,
    models: Vec<Count>,
}

impl RangeEncoder {
    pub fn new() -> Self {
        Self {
            lo: 0,
            hi: u32::MAX,
            data: Vec::new(),
            models: vec![Count::default(); 1280],
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        for j in [24u32, 16, 8, 0] {
            self.data.push((self.lo >> j) as u8);
        }
        self.data
    }
}

impl Default for RangeEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TreeCoder for RangeEncoder {
    const READ: bool = false;

    #[inline(always)]
    fn bit(&mut self, index: usize, v: bool) -> Result<bool> {
        let m = self
            .models
            .get_mut(index)
            .ok_or(crate::Error::Invalid("Bad tree model"))?;
        let mid = self.lo + range_div(u64::from(self.hi - self.lo) * u64::from(m.one), m.total);
        if v {
            self.hi = mid;
        } else {
            self.lo = mid + 1;
        }
        m.observe(v);
        while ((self.lo ^ self.hi) >> 24) == 0 {
            self.data.push((self.lo >> 24) as u8);
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 255;
        }
        Ok(v)
    }
}

/// WSP5 adaptive binary range decoder.
pub struct RangeDecoder<'a> {
    lo: u32,
    hi: u32,
    code: u32,
    src: &'a [u8],
    pos: usize,
    models: Vec<Count>,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(src: &'a [u8]) -> Result<Self> {
        check(src.len() >= 4, "Truncated tree")?;
        let code = u32::from_be_bytes([src[0], src[1], src[2], src[3]]);
        Ok(Self {
            lo: 0,
            hi: u32::MAX,
            code,
            src,
            pos: 4,
            models: vec![Count::default(); 1280],
        })
    }

    pub fn finish(self) -> Result<()> {
        check(
            self.pos == self.src.len() && self.code == self.lo,
            "Bad tree termination",
        )
    }
}

impl TreeCoder for RangeDecoder<'_> {
    const READ: bool = true;

    #[inline(always)]
    fn bit(&mut self, index: usize, _v: bool) -> Result<bool> {
        let m = self
            .models
            .get_mut(index)
            .ok_or(crate::Error::Invalid("Bad tree model"))?;
        let mid = self.lo + range_div(u64::from(self.hi - self.lo) * u64::from(m.one), m.total);
        let v = self.code <= mid;
        if v {
            self.hi = mid;
        } else {
            self.lo = mid + 1;
        }
        m.observe(v);
        while ((self.lo ^ self.hi) >> 24) == 0 {
            check(self.pos < self.src.len(), "Truncated tree")?;
            self.code = (self.code << 8) | u32::from(self.src[self.pos]);
            self.pos += 1;
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 255;
        }
        Ok(v)
    }
}

impl TreeCoder for BatchEncoder {
    const READ: bool = false;

    #[inline(always)]
    fn bit(&mut self, index: usize, v: bool) -> Result<bool> {
        Ok(BatchEncoder::bit(self, index, v))
    }
}

impl TreeCoder for BatchDecoder<'_> {
    const READ: bool = true;

    #[inline(always)]
    fn bit(&mut self, index: usize, _v: bool) -> Result<bool> {
        BatchDecoder::bit(self, index)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    pub leaves: u64,
    pub splits: u64,
    pub merges: u64,
    pub same: u64,
    pub duplicates: u64,
    pub branches: u64,
    pub ink: u64,
}

/// 4-level footprint occupancy quadtree + 1-bit/pixel ink mask.
#[derive(Clone, Debug)]
pub struct Map {
    pub g: Grid,
    pub base: [usize; 4],
    pub tree: Vec<u8>,
    pub ink: Vec<u8>,
}

impl Map {
    pub fn new(grid: Grid, mut storage: Vec<u8>) -> Self {
        let len = (grid.grid / 64 * 85) as usize;
        storage.clear();
        storage.resize(len, 0);
        let mut base = [0usize; 4];
        let mut off = 0usize;
        for (k, slot) in base.iter_mut().enumerate() {
            *slot = off;
            off += (grid.grid >> (2 * k)) as usize;
        }
        Self {
            g: grid,
            base,
            tree: storage,
            ink: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn index(&self, x: u32, y: u32, k: u32) -> usize {
        self.base[k as usize] + ((y >> k) * (self.g.width >> k) + (x >> k)) as usize
    }

    /// Empty (0), single leaf (1), full split (2), partial split (3).
    #[inline(always)]
    pub fn state(value: u8, k: u32) -> usize {
        if value == 0 {
            0
        } else if value == LEAF {
            1
        } else if u32::from(value) == area(k) {
            2
        } else {
            3
        }
    }

    #[inline]
    pub fn line(&self, x: i32, y: i32) -> u32 {
        if (y as u32) >= self.g.height || x <= -8 || x >= self.g.width as i32 {
            return 0;
        }
        let i = (y as u32 * (self.g.width / 8)) as usize;
        if x < 0 {
            return (u32::from(self.ink[i]) << (-x)) & 255;
        }
        let xu = x as usize;
        let mut v = u32::from(self.ink[i + (xu >> 3)]);
        if (xu & 7) != 0 && ((x + 8) as u32) < self.g.width {
            v |= u32::from(self.ink[i + (xu >> 3) + 1]) << 8;
        }
        (v >> (xu & 7)) & 255
    }

    pub fn mark(&mut self, f: &[Site], split: usize) {
        self.ink.clear();
        self.ink.resize((self.g.grid / 8) as usize, 0);
        let row_bytes = (self.g.width / 8) as usize;
        for s in &f[split..] {
            let x = (s.p.x / 16) as usize;
            let y = (s.p.y / 16) as usize;
            self.ink[y * row_bytes + (x >> 3)] |= 1u8 << (x & 7);
        }
    }

    pub fn build(&mut self, f: &[Site], split: usize) -> bool {
        self.tree.fill(0);
        if split > f.len() {
            return false;
        }
        let mut end = 0u32;
        for i in 0..split {
            let s = &f[i];
            if i > 0 && s.id == f[i - 1].id {
                continue;
            }
            let k = kind(s, self.g);
            if k > 3 {
                return false;
            }
            let start = (s.id >> 2).wrapping_sub(shift(k));
            if start < end {
                return false;
            }
            end = start + area(k);
            let x = u32::from(s.p.x / 16);
            let y = u32::from(s.p.y / 16);
            let idx = self.index(x, y, k);
            self.tree[idx] = LEAF;
            let a_val = area(k) as u8;
            for a in (k + 1)..=3 {
                let aidx = self.index(x, y, a);
                self.tree[aidx] = self.tree[aidx].wrapping_add(a_val);
            }
        }
        true
    }
}

/// Reversible occupancy quadtree & contour walker generic over [`TreeCoder`].
pub struct Walker<'a> {
    pub g: Grid,
    pub field: &'a Field,
    pub past: Option<&'a Map>,
    pub map: Map,
    pub input: Option<&'a [Site]>,
    pub raw: Option<&'a mut [u8]>,
    pub direct: Option<&'a mut [u32]>,
    /// When `true` during decode, populates `self.map.ink` in-place while decoding `contour_layer`.
    pub mark_ink: bool,
    pub n: usize,
    pub split: usize,
    pub i: usize,
    pub cursor: u32,
    pub tally: Metrics,
    pub vec: Vec2,
}

impl<'a> Walker<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        g: Grid,
        field: &'a Field,
        past: Option<&'a Map>,
        input: Option<&'a [Site]>,
        raw: Option<&'a mut [u8]>,
        n: usize,
        split: usize,
        storage: Vec<u8>,
    ) -> Self {
        Self {
            g,
            field,
            past,
            map: Map::new(g, storage),
            input,
            raw,
            direct: None,
            mark_ink: false,
            n,
            split,
            i: 0,
            cursor: 0,
            tally: Metrics::default(),
            vec: Vec2::default(),
        }
    }

    /// Reset walk cursors and motion/metrics state to reuse the already-built `self.map`
    /// with a new `past` reference map.
    pub fn reset_walk(&mut self, past: Option<&'a Map>) {
        self.past = past;
        self.i = 0;
        self.cursor = 0;
        self.tally = Metrics::default();
        self.vec = Vec2::default();
    }

    fn validate_encode(&self) -> Result<&'a [Site]> {
        let input = self
            .input
            .ok_or(crate::Error::Invalid("Missing input sites"))?;
        check(
            self.split <= self.n && self.n <= input.len(),
            "Invalid tree input",
        )?;
        Ok(input)
    }

    fn validate_decode(&self) -> Result<()> {
        check(self.split <= self.n, "Invalid refinement offset")?;
        let raw = self
            .raw
            .as_deref()
            .ok_or(crate::Error::Invalid("Missing raw buffer"))?;
        if let Some(ref direct) = self.direct {
            check(
                raw.len() >= self.n && direct.len() >= self.n,
                "Short decode buffer",
            )?;
        } else {
            check(
                self.n.checked_mul(3).is_some_and(|need| raw.len() >= need),
                "Short decode buffer",
            )?;
        }
        Ok(())
    }

    #[inline(always)]
    fn address(&mut self, val: u32, x: u32, y: u32, extent: u32) -> Result<()> {
        check(self.i < self.n, "Too many tree sites")?;
        let i = self.i;
        let n = self.n;
        let raw = self
            .raw
            .as_deref_mut()
            .ok_or(crate::Error::Invalid("Missing raw buffer"))?;
        if let Some(ref mut direct) = self.direct {
            // SAFETY: `validate_decode` verified `raw.len() >= n` and `direct.len() >= n`,
            // and `i < n` was checked above.
            unsafe {
                *raw.get_unchecked_mut(i) = val as u8;
                *direct.get_unchecked_mut(i) =
                    (x * 16 + extent * 8) | ((y * 16 + extent * 8) << 16);
            }
            return Ok(());
        }
        // SAFETY: `validate_decode` verified `raw.len() >= 3 * n`, and `i < n`.
        unsafe {
            *raw.get_unchecked_mut(i) = val as u8;
            *raw.get_unchecked_mut(i + n) = (val >> 8) as u8;
            *raw.get_unchecked_mut(i + 2 * n) = (val >> 16) as u8;
        }
        Ok(())
    }

    #[inline(always)]
    fn reference_past(past: &Map, g: Grid, vec: Vec2, x: u32, y: u32, k: u32) -> usize {
        let rx = x as i32 + vec.x + ((1i32 << k) >> 1);
        let ry = y as i32 + vec.y + ((1i32 << k) >> 1);
        if (rx as u32) >= g.width || (ry as u32) >= g.height {
            return 0;
        }
        let value = past.tree[past.index(rx as u32, ry as u32, k)];
        if value == LEAF {
            1
        } else if value != 0 {
            2
        } else {
            0
        }
    }

    #[inline(always)]
    fn node_state<const K: u32>(v: u8) -> usize {
        if K == 0 {
            (v >> 7) as usize
        } else {
            Map::state(v, K)
        }
    }

    fn walk<const K: u32, const HAS_PAST: bool, C: TreeCoder>(
        &mut self,
        coder: &mut C,
        x: u32,
        y: u32,
        start: u32,
        full: bool,
    ) -> Result<()> {
        let idx = self.map.index(x, y, K);
        let mut state = if C::READ {
            0
        } else {
            Self::node_state::<K>(self.map.tree[idx])
        };
        if full && K == 0 {
            state = 1;
        } else {
            let l = if x != 0 {
                Self::node_state::<K>(self.map.tree[idx - 1])
            } else {
                0
            };
            let t = if y != 0 {
                Self::node_state::<K>(self.map.tree[idx - (self.g.width >> K) as usize])
            } else {
                0
            };
            let prior = if HAS_PAST {
                // SAFETY / invariant: `HAS_PAST` is only `true` when `self.past.is_some()`.
                if let Some(past) = self.past {
                    Self::reference_past(past, self.g, self.vec, x, y, K)
                } else {
                    0
                }
            } else {
                0
            };
            let model = (K as usize) * 48 + prior * 16 + l + 4 * t;
            if !full && !coder.bit(model, state != 0)? {
                return Ok(());
            }
            if K > 0 {
                let branch = coder.bit(192 + model + if full { 192 } else { 0 }, state >= 2)?;
                let partial = branch && !full && coder.bit(576 + model, state == 3)?;
                state = if branch {
                    if partial {
                        3
                    } else {
                        2
                    }
                } else {
                    1
                };
                if !C::READ {
                    if branch && prior == 1 {
                        self.tally.splits += 1;
                    }
                    if !branch && prior == 2 {
                        self.tally.merges += 1;
                    }
                    if !branch && prior == 1 {
                        self.tally.same += 1;
                    }
                }
            } else {
                state = 1;
            }
        }

        if C::READ {
            self.map.tree[idx] = if state == 1 {
                LEAF
            } else if state == 2 {
                area(K) as u8
            } else {
                1
            };
        }

        if K > 0 && state >= 2 {
            if !C::READ {
                self.tally.branches += 1;
            }
            let half = 1u32 << (K - 1);
            let step = area(K - 1);
            let child_full = state == 2;
            match K {
                3 => {
                    self.walk::<2, HAS_PAST, C>(coder, x, y, start, child_full)?;
                    self.walk::<2, HAS_PAST, C>(coder, x + half, y, start + step, child_full)?;
                    self.walk::<2, HAS_PAST, C>(coder, x, y + half, start + 2 * step, child_full)?;
                    self.walk::<2, HAS_PAST, C>(
                        coder,
                        x + half,
                        y + half,
                        start + 3 * step,
                        child_full,
                    )?;
                }
                2 => {
                    self.walk::<1, HAS_PAST, C>(coder, x, y, start, child_full)?;
                    self.walk::<1, HAS_PAST, C>(coder, x + half, y, start + step, child_full)?;
                    self.walk::<1, HAS_PAST, C>(coder, x, y + half, start + 2 * step, child_full)?;
                    self.walk::<1, HAS_PAST, C>(
                        coder,
                        x + half,
                        y + half,
                        start + 3 * step,
                        child_full,
                    )?;
                }
                1 => {
                    self.walk::<0, HAS_PAST, C>(coder, x, y, start, child_full)?;
                    self.walk::<0, HAS_PAST, C>(coder, x + half, y, start + step, child_full)?;
                    self.walk::<0, HAS_PAST, C>(coder, x, y + half, start + 2 * step, child_full)?;
                    self.walk::<0, HAS_PAST, C>(
                        coder,
                        x + half,
                        y + half,
                        start + 3 * step,
                        child_full,
                    )?;
                }
                _ => unreachable!(),
            }
            if C::READ && state == 3 {
                let sum = |xx: u32, yy: u32| -> u32 {
                    let value = self.map.tree[self.map.index(xx, yy, K - 1)];
                    if value == LEAF {
                        step
                    } else {
                        u32::from(value)
                    }
                };
                let used =
                    sum(x, y) + sum(x + half, y) + sum(x, y + half) + sum(x + half, y + half);
                check(used != 0 && used < area(K), "Invalid partial branch")?;
                self.map.tree[idx] = used as u8;
            }
            return Ok(());
        }

        if !C::READ {
            self.tally.leaves += 1;
        }
        let mut duplicate = false;
        loop {
            check(self.i < self.split, "Excess tree leaf")?;
            if C::READ {
                let val = start
                    .wrapping_sub(self.cursor)
                    .wrapping_mul(4)
                    .wrapping_add(K);
                self.address(val, x, y, 1u32 << K)?;
            } else {
                let input = self
                    .input
                    .ok_or(crate::Error::Invalid("Missing input sites"))?;
                check(
                    input[self.i].id == 4 * (start + shift(K)) + K,
                    "Unexpected tree site",
                )?;
            }
            self.cursor = start + area(K);
            self.i += 1;
            if !C::READ {
                self.tally.duplicates += u64::from(duplicate);
            }
            let more = if !C::READ {
                let input = self
                    .input
                    .ok_or(crate::Error::Invalid("Missing input sites"))?;
                self.i < self.split && input[self.i].id == input[self.i - 1].id
            } else {
                false
            };
            duplicate = coder.bit(768 + (K as usize) * 2 + usize::from(duplicate), more)?;
            if !duplicate {
                break;
            }
        }
        Ok(())
    }

    fn base_layer_inner<const HAS_PAST: bool, C: TreeCoder>(
        &mut self,
        coder: &mut C,
    ) -> Result<()> {
        let mut start = 0u32;
        let mut y = 0u32;
        while y < self.g.height {
            let mut x = 0u32;
            while x < self.g.width {
                if HAS_PAST {
                    let tile =
                        ((y / self.field.span) * self.field.cols + x / self.field.span) as usize;
                    self.vec = if self.field.data[tile + 2 * self.field.count] != 0 {
                        self.field.get(tile)
                    } else {
                        Vec2::default()
                    };
                }
                self.walk::<3, HAS_PAST, C>(coder, x, y, start, false)?;
                x += 8;
                start += 64;
            }
            y += 8;
        }
        check(self.i == self.split, "Missing tree leaves")
    }

    fn base_layer<C: TreeCoder>(&mut self, coder: &mut C) -> Result<()> {
        if self.past.is_some() {
            self.base_layer_inner::<true, C>(coder)
        } else {
            self.base_layer_inner::<false, C>(coder)
        }
    }

    fn contour_layer_inner<const HAS_PAST: bool, C: TreeCoder>(
        &mut self,
        coder: &mut C,
    ) -> Result<bool> {
        let w = (self.g.width / 8) as usize;
        let mut prev_row = vec![0u64; w];
        let mut cur_row = vec![0u64; w];
        let mut monotone_y = true;

        if !C::READ {
            let input = self
                .input
                .ok_or(crate::Error::Invalid("Missing input sites"))?;
            let mut prev_y = 0u32;
            for j in self.split..self.n {
                let p = input[j].p;
                let x = u32::from(p.x / 16);
                let y = u32::from(p.y / 16);
                if j > self.split && input[j].id == input[j - 1].id {
                    return Ok(false);
                }
                if x >= self.g.width || y >= self.g.height {
                    return Ok(false);
                }
                if self.map.tree[self.map.index(x, y, 3)] == 0 {
                    return Ok(false);
                }
                if j > self.split && y < prev_y {
                    monotone_y = false;
                }
                prev_y = y;
            }
        } else if self.mark_ink {
            self.map.ink.clear();
            self.map.ink.resize((self.g.grid / 8) as usize, 0);
        }

        let mut ink_cursor = self.split;
        self.cursor = 0;
        let mut y = 0u32;
        let row_width1 = self.g.width >> 1;
        let row_width2 = self.g.width >> 2;
        while y < self.g.height {
            cur_row.fill(0);
            if !C::READ {
                let input = self
                    .input
                    .ok_or(crate::Error::Invalid("Missing input sites"))?;
                if monotone_y {
                    while ink_cursor < self.n {
                        let p = input[ink_cursor].p;
                        let py = u32::from(p.y / 16);
                        if py >= y + 8 {
                            break;
                        }
                        let px = u32::from(p.x / 16);
                        cur_row[(px >> 3) as usize] |= 1u64 << (8 * (py & 7) + (px & 7));
                        ink_cursor += 1;
                    }
                } else {
                    for site in &input[self.split..self.n] {
                        let py = u32::from(site.p.y / 16);
                        if py >= y && py < y + 8 {
                            let px = u32::from(site.p.x / 16);
                            cur_row[(px >> 3) as usize] |= 1u64 << (8 * (py & 7) + (px & 7));
                        }
                    }
                }
            }

            let tile_row_base = (y as usize / 8) * w;
            let mut strip_any = false;
            for tx in 0..w {
                let x = (tx as u32) * 8;
                let root = self.map.tree[self.map.base[3] + tile_row_base + tx];
                if root == 0 {
                    continue;
                }
                if HAS_PAST {
                    let t =
                        ((y / self.field.span) * self.field.cols + x / self.field.span) as usize;
                    self.vec = if self.field.data[t + 2 * self.field.count] != 0 {
                        self.field.get(t)
                    } else {
                        Vec2::default()
                    };
                }
                let top = if y != 0 { prev_row[tx] } else { 0 };
                let left = if tx != 0 { cur_row[tx - 1] } else { 0 };
                let root_state = Map::state(root, 3);
                let model = usize::from(top != 0) * 2 + usize::from(left != 0) + 4 * root_state;
                let value = cur_row[tx];
                if !coder.bit(784 + model, value != 0)? {
                    continue;
                }
                strip_any = true;
                let root_leaf = usize::from(root == LEAF);
                let mut recovered = 0u64;
                let mut up = (top >> 56) as u32;
                let row_model_base = 800 + 4 * root_state;
                for j in 0..8u32 {
                    let row = ((value >> (8 * j)) & 255) as u32;
                    let prev = if HAS_PAST {
                        match self.past {
                            Some(past) => {
                                past.line(x as i32 + self.vec.x, (y + j) as i32 + self.vec.y)
                            }
                            None => 0,
                        }
                    } else {
                        0
                    };
                    let mut l = ((left >> (8 * j + 7)) & 1) as usize;
                    let mut line = 0u32;
                    if coder.bit(row_model_base + if up != 0 { 2 } else { 0 } + l, row != 0)? {
                        let py = y + j;
                        let row0 = self.map.base[0] + (py * self.g.width + x) as usize;
                        let row1 = self.map.base[1] + ((py >> 1) * row_width1 + (x >> 1)) as usize;
                        let row2 = self.map.base[2] + ((py >> 2) * row_width2 + (x >> 2)) as usize;
                        let tree = &self.map.tree;
                        let t0 = &tree[row0..row0 + 8];
                        let t1 = &tree[row1..row1 + 4];
                        let t2 = &tree[row2..row2 + 2];
                        let r2_0 = 2 * usize::from(t2[0] >> 7);
                        let r2_1 = 2 * usize::from(t2[1] >> 7);
                        let up_shifted = up << 1;
                        let mut col_base = [0usize; 8];
                        for c in 0..8usize {
                            let k = 4usize
                                - 4 * usize::from(t0[c] >> 7)
                                - 3 * usize::from(t1[c >> 1] >> 7)
                                - if c < 4 { r2_0 } else { r2_1 }
                                - root_leaf;
                            let neighborhood = ((up_shifted >> c) & 7) as usize;
                            let prev_off = if HAS_PAST {
                                160 * (((prev >> c) & 1) as usize)
                            } else {
                                0
                            };
                            col_base[c] = 816 + 32 * k + 4 * neighborhood + prev_off;
                        }
                        for (c, &base_m) in col_base.iter().enumerate() {
                            let hit = coder.bit(base_m + l, ((row >> c) & 1) != 0)?;
                            line |= u32::from(hit) << c;
                            l = (l * 2 + usize::from(hit)) & 3;
                        }
                        check(line != 0, "Empty ink line")?;
                    }
                    recovered |= u64::from(line) << (8 * j);
                    up = line;
                }
                check(recovered != 0, "Empty ink tile")?;
                cur_row[tx] = recovered;
                if C::READ && self.mark_ink {
                    for j in 0..8usize {
                        self.map.ink[(y as usize + j) * w + tx] = (recovered >> (8 * j)) as u8;
                    }
                }
            }

            if C::READ && strip_any {
                for j in 0..8u32 {
                    let py = y + j;
                    let shift_j = j * 8;
                    for (col, &tile_bits) in cur_row.iter().enumerate() {
                        let mut row = ((tile_bits >> shift_j) & 255) as u32;
                        while row != 0 {
                            let bit_idx = row.trailing_zeros();
                            let px = 8 * col as u32 + bit_idx;
                            let pixel = py * self.g.width + px;
                            self.address(pixel.wrapping_sub(self.cursor), px, py, 1)?;
                            self.cursor = pixel + 1;
                            self.i += 1;
                            row &= row - 1;
                        }
                    }
                }
            }
            core::mem::swap(&mut prev_row, &mut cur_row);
            y += 8;
        }
        if C::READ {
            check(self.i == self.n, "Missing ink samples")?;
        }
        self.tally.ink = (self.n - self.split) as u64;
        Ok(true)
    }

    fn contour_layer<C: TreeCoder>(&mut self, coder: &mut C) -> Result<bool> {
        if self.past.is_some() {
            self.contour_layer_inner::<true, C>(coder)
        } else {
            self.contour_layer_inner::<false, C>(coder)
        }
    }

    /// Encode with WSP5 adaptive binary range coder assuming `self.map` is already built.
    pub fn encode_range_prebuilt(&mut self) -> Result<Vec<u8>> {
        self.validate_encode()?;
        let mut writer = RangeEncoder::new();
        self.base_layer(&mut writer)?;
        if !self.contour_layer(&mut writer)? {
            return Ok(Vec::new());
        }
        Ok(writer.finish())
    }

    /// Encode with WSP6 batched 8-state static binary rANS coder assuming `self.map` is already built.
    pub fn encode_batch_prebuilt(&mut self) -> Result<Vec<u8>> {
        self.validate_encode()?;
        let mut writer = BatchEncoder::new();
        self.base_layer(&mut writer)?;
        if !self.contour_layer(&mut writer)? {
            return Ok(Vec::new());
        }
        Ok(writer.finish())
    }

    /// Encode with WSP5 adaptive binary range coder.
    pub fn encode_range(&mut self) -> Result<Vec<u8>> {
        let input = self.validate_encode()?;
        if !self.map.build(input, self.split) {
            return Ok(Vec::new());
        }
        self.encode_range_prebuilt()
    }

    /// Encode with WSP6 batched 8-state static binary rANS coder.
    pub fn encode_batch(&mut self) -> Result<Vec<u8>> {
        let input = self.validate_encode()?;
        if !self.map.build(input, self.split) {
            return Ok(Vec::new());
        }
        self.encode_batch_prebuilt()
    }

    /// Decode with WSP5 adaptive binary range coder.
    pub fn decode_range(&mut self, src: &[u8]) -> Result<()> {
        self.validate_decode()?;
        let mut reader = RangeDecoder::new(src)?;
        self.base_layer(&mut reader)?;
        self.contour_layer(&mut reader)?;
        reader.finish()
    }

    /// Decode with WSP6 batched 8-state static binary rANS coder.
    pub fn decode_batch(&mut self, src: &[u8]) -> Result<()> {
        self.validate_decode()?;
        let mut reader = BatchDecoder::new(src)?;
        self.base_layer(&mut reader)?;
        if self.split == self.n && reader.ink_roots_all_zero() {
            if self.mark_ink {
                self.map.ink.clear();
                self.map.ink.resize((self.g.grid / 8) as usize, 0);
            }
            self.cursor = 0;
            self.tally.ink = 0;
        } else {
            self.contour_layer(&mut reader)?;
        }
        reader.finish()
    }
}
