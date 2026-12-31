use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::codec::{FrameDecoder, FrameEncoder};
use crate::decoder::Decoder;
use crate::error::{check, Result};
use crate::forest;
use crate::grid::{unzig, Frame, Grid, Point, Site};
use crate::lattice::{self, area, halfway, shift, Field, Residuals, PLANES};
use crate::rans::{self, distance8};
use crate::wire::{put_u32, read_u32, set_u32, Entry, Options, StreamSource, TreeOptions};

/// 24-byte GPU-ready site descriptor produced by [`ComputeInput::prepare`].
///
/// Matches the `ComputeSite` bridge struct for Metal / `wgpu` WGSL reconstruction.
/// All non-zero dependency indices (`link`, `reference`) are 1-based; zero `link` means previous site.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeSite {
    pub xy: u32,
    pub shape: u32,
    pub pigment: u32,
    pub surface: u32,
    pub link: u32,
    pub reference: u32,
}

/// 8-byte tie-break painter-order replacement patch for GPU reconstruction.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePatch {
    pub to: u32,
    pub from: u32,
}

const _: () = {
    assert!(core::mem::size_of::<ComputeSite>() == 24);
    assert!(core::mem::size_of::<ComputePatch>() == 8);
};

/// Metadata returned by [`ComputeInput::prepare`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputeFrame {
    pub count: u32,
    pub split: u32,
    pub patches: u32,
    pub key: bool,
}

/// Repack a single WSP5 packet into a WSP6 interleaved-tree + refined-table packet.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accelerate_packet<E: FrameEncoder>(
    grid: Grid,
    key: bool,
    original_coding: u32,
    n: usize,
    raw: &[u8],
    packet: &[u8],
    sites: &[Site],
    prior: Option<&forest::Map>,
    predecoded_residual: Option<&[u8]>,
    map_storage: &mut Vec<u8>,
    models_scratch: &mut Vec<u32>,
    opt: &TreeOptions,
    z: &mut E,
) -> Result<(Vec<u8>, u32, bool)> {
    if (original_coding & 4) == 0 {
        return Ok((packet.to_vec(), original_coding, false));
    }

    let split = read_u32(raw, 0) as usize;
    let mut at = 8usize;
    for _ in 0..5 {
        at += 4 + 4 * read_u32(raw, at) as usize;
    }
    let mut field = Field::new(grid, if (original_coding & 2) != 0 { 16 } else { 32 });
    if !key {
        let flen = field.data.len();
        field.data.copy_from_slice(&raw[at..at + flen]);
        at += flen;
    }

    let tree_size = read_u32(raw, at) as usize;
    let old_start = at + 4;
    let data_start = old_start + tree_size;
    let color_start = data_start + 2 * n;
    let color_len = read_u32(raw, 4) as usize;
    let end = color_start + color_len;
    let base = original_coding & !8u32;

    let mut local_residual = Vec::new();
    let residual_slice: &[u8] = if let Some(res) = predecoded_residual {
        res
    } else {
        local_residual.resize(PLANES * n, 0);
        {
            let past_map = if (original_coding & 8) != 0 {
                prior
            } else {
                None
            };
            let storage = core::mem::take(map_storage);
            let mut r = forest::Walker::new(
                grid,
                &field,
                past_map,
                None,
                Some(&mut local_residual),
                n,
                split,
                storage,
            );
            r.decode_range(&raw[old_start..old_start + tree_size])?;
            *map_storage = r.map.tree;
        }
        local_residual[n * 4..n * 5].copy_from_slice(&raw[data_start..data_start + n]);
        local_residual[n * 6..n * 7].copy_from_slice(&raw[data_start + n..data_start + 2 * n]);

        if (original_coding & 16) != 0 {
            rans::context::decode::<true>(
                &raw[color_start..end],
                &mut local_residual,
                n,
                split,
                Some(models_scratch),
            )?;
        } else {
            rans::context::decode::<false>(
                &raw[color_start..end],
                &mut local_residual,
                n,
                split,
                Some(models_scratch),
            )?;
        }
        &local_residual
    };

    let tuned = if (original_coding & 16) != 0 {
        rans::context::encode::<true>(residual_slice, n, split, true)
    } else {
        rans::context::encode::<false>(residual_slice, n, split, true)
    };

    let mut fast = Vec::new();
    let mut code = original_coding;
    let max_level = z.max_level();

    let storage = core::mem::take(map_storage);
    let mut current = forest::Walker::new(grid, &field, None, Some(sites), None, n, split, storage);
    if current.map.build(sites, split) {
        let mut try_tree = |tree: &[u8], has_prior: bool| -> Result<()> {
            if tree.is_empty() || tree.len() > 3 * n {
                return Ok(());
            }
            let mut b = Vec::with_capacity(raw.len() + 2560);
            b.extend_from_slice(&raw[..at]);
            set_u32(&mut b, 4, tuned.len() as u32);
            put_u32(&mut b, tree.len() as u32);
            b.extend_from_slice(tree);
            b.extend_from_slice(&raw[data_start..color_start]);
            b.extend_from_slice(&tuned);
            b.extend_from_slice(&raw[end..]);

            let mut attempt = |level: i32| -> Result<()> {
                if z.compress_into_if_smaller(&b, level, &mut fast)? {
                    code = base | 32 | if has_prior { 8 } else { 0 };
                }
                Ok(())
            };
            attempt(opt.level)?;
            if opt.tight {
                for level in [19, 22] {
                    if level != opt.level && level <= max_level {
                        attempt(level)?;
                    }
                }
            }
            Ok(())
        };

        let self_tree = current.encode_batch_prebuilt()?;
        try_tree(&self_tree, false)?;
        if !key {
            if let Some(pr) = prior {
                current.reset_walk(Some(pr));
                let guided_tree = current.encode_batch_prebuilt()?;
                if guided_tree != self_tree {
                    try_tree(&guided_tree, true)?;
                }
            }
        }
    }
    *map_storage = current.map.tree;

    if !fast.is_empty() {
        Ok((fast, code, true))
    } else {
        Ok((packet.to_vec(), original_coding, false))
    }
}

#[derive(Default)]
struct Directory {
    pitch: u32,
    head: u32,
    offsets: Vec<u32>,
    base_cells: Vec<[u32; 64]>,
    ink_cells: Vec<[u32; 64]>,
    has_ink: bool,
    row_ref: Vec<u32>,
    row_y: Vec<u32>,
}

impl Directory {
    fn begin_rows(&mut self, width: u32) {
        self.row_ref.clear();
        self.row_ref.resize(width as usize, 0);
        self.row_y.clear();
        self.row_y.resize(width as usize, 0);
    }

    fn reset(&mut self, g: Grid, count: u32, alloc_ink: bool) {
        self.pitch = g.width / 8 + 2;
        self.offsets.clear();
        self.offsets
            .resize(((g.height / 8 + 2) * self.pitch) as usize, 0);
        self.base_cells.clear();
        self.base_cells.push([0; 64]);
        self.has_ink = alloc_ink;
        if alloc_ink {
            self.ink_cells.clear();
            self.ink_cells.push([0; 64]);
        }
        self.head = 0;
        let est = (count / 24) as usize;
        if self.base_cells.capacity() < est {
            let cap = ((g.grid / 64 + 1) as usize).min((count / 20 + 1) as usize);
            self.base_cells
                .reserve(cap.saturating_sub(self.base_cells.len()));
            if alloc_ink {
                self.ink_cells
                    .reserve(cap.saturating_sub(self.ink_cells.len()));
            }
        }
    }

    #[inline(always)]
    fn tile(&self, x: i32, y: i32) -> usize {
        ((((y + 8) as u32) >> 3) * self.pitch + (((x + 8) as u32) >> 3)) as usize
    }

    #[inline(always)]
    fn touch(&mut self, t: usize) -> usize {
        let mut i = self.offsets[t];
        if i == 0 {
            self.head += 1;
            i = self.head;
            self.offsets[t] = i;
            self.base_cells.push([0; 64]);
            if self.has_ink {
                self.ink_cells.push([0; 64]);
            }
        }
        i as usize
    }

    #[inline(always)]
    fn at(x: i32, y: i32) -> usize {
        (((y & 7) * 8) + (x & 7)) as usize
    }

    #[inline(always)]
    fn get<const INK: bool>(&self, x: i32, y: i32) -> u32 {
        let cell = self.offsets[self.tile(x, y)] as usize;
        let idx = Self::at(x, y);
        if INK {
            if self.has_ink {
                self.ink_cells[cell][idx]
            } else {
                0
            }
        } else {
            self.base_cells[cell][idx]
        }
    }

    #[inline(always)]
    fn put<const INK: bool>(&mut self, v: u32, x: i32, y: i32, length: i32) {
        let t = self.tile(x, y);
        let cell_idx = self.touch(t);
        if INK {
            self.ink_cells[cell_idx][Self::at(x, y)] = v;
        } else {
            let q = &mut self.base_cells[cell_idx];
            let base = Self::at(x & -length, y & -length);
            if length == 1 {
                q[base] = v;
                return;
            }
            if length == 2 {
                q[base] = v;
                q[base + 1] = v;
                q[base + 8] = v;
                q[base + 9] = v;
                return;
            }
            let len = length as usize;
            for row in 0..len {
                for col in 0..len {
                    q[base + row * 8 + col] = v;
                }
            }
        }
    }
}

#[inline(always)]
const fn px(v: u32) -> i32 {
    (v & 65535) as i32
}

#[inline(always)]
const fn py(v: u32) -> i32 {
    (v >> 16) as i32
}

#[inline(always)]
const fn separation(a: u32, b: u32) -> i32 {
    (px(a) - px(b)).abs() + (py(a) - py(b)).abs()
}

#[inline(always)]
const fn scale_of(xy: u32) -> u32 {
    if (xy & 8) != 0 {
        0
    } else if (xy & 16) != 0 {
        1
    } else if (xy & 32) != 0 {
        2
    } else {
        3
    }
}

#[derive(Clone, Copy)]
struct Tint {
    r: u8,
    g: u8,
    b: u8,
    angle: u8,
}

impl Tint {
    #[inline(always)]
    const fn from_bits(v: u32) -> Self {
        Self {
            r: v as u8,
            g: (v >> 8) as u8,
            b: (v >> 16) as u8,
            angle: (v >> 24) as u8,
        }
    }

    #[inline(always)]
    const fn bits(self) -> u32 {
        (self.r as u32)
            | ((self.g as u32) << 8)
            | ((self.b as u32) << 16)
            | ((self.angle as u32) << 24)
    }

    #[inline(always)]
    fn mix(&mut self, other: Self) {
        self.r = halfway(self.r, other.r);
        self.g = ((u32::from(self.g) + u32::from(other.g)) >> 1) as u8;
        self.b = halfway(self.b, other.b);
    }

    #[inline(always)]
    #[allow(dead_code)]
    fn nudge(&mut self, other: Self) {
        self.r = lattice::nudge(self.r, other.r);
        self.g = self
            .g
            .wrapping_add(lattice::div3_trunc(i32::from(other.g) - i32::from(self.g)) as u8);
        self.b = lattice::nudge(self.b, other.b);
    }
}

#[allow(clippy::too_many_arguments)]
fn rebuild<const INK: bool, const DELTA: bool, const DEVICE_DEPTH: bool>(
    g: Grid,
    in_res: &Residuals,
    d: &[u8],
    rgb: &[u8],
    direct: Option<&[u32]>,
    n: usize,
    target: &mut Directory,
    past: &Directory,
    sites: &mut [ComputeSite],
    anchor: &[ComputeSite],
) -> Result<()> {
    let field = &in_res.field;
    if INK {
        target.begin_rows(g.width);
    }
    let mut prevxy = u32::MAX;
    let mut left = 0u32;
    let mut top = 0u32;
    let mut next = 0u32;
    let mut prior = 0u32;
    let start = if INK { in_res.split } else { 0 };
    let stop = if INK { n } else { in_res.split };
    let mut last = if start != 0 {
        sites[start - 1].pigment
    } else {
        0
    };

    for i in start..stop {
        let k: u32;
        let xy: u32;
        let mut p = Point::default();
        if let Some(dir) = direct {
            xy = dir[i];
            k = if INK { 4 } else { u32::from(d[i] & 3) };
            p.x = xy as u16;
            p.y = (xy >> 16) as u16;
        } else {
            let code =
                u32::from(d[i]) | (u32::from(d[n + i]) << 8) | (u32::from(d[2 * n + i]) << 16);
            let id = if INK {
                k = 4;
                let pix = next.wrapping_add(code) & 0xffffff;
                check(pix < g.grid, "Invalid refinement")?;
                next = pix + 1;
                4 * g.grid + pix
            } else {
                k = code & 3;
                let a = next.wrapping_add(code >> 2) & 0x3fffff;
                check(a < g.grid && (a & (area(k) - 1)) == 0, "Invalid leaf")?;
                next = a + area(k);
                4 * (a + shift(k)) + k
            };
            check(id >= prior, "Unsorted lattice")?;
            prior = id;
            g.center(id, &mut p);
            xy = u32::from(p.x) | (u32::from(p.y) << 16);
        }

        let shape_idx = d[3 * n + i] as usize;
        check(
            shape_idx < in_res.shapes[k as usize].len(),
            "Invalid shape index",
        )?;
        let shape_val = in_res.shapes[k as usize][shape_idx];
        let x = i32::from(p.x / 16);
        let y = i32::from(p.y / 16);
        let len = if INK { 1i32 } else { 1i32 << k };
        let parent = if INK { target.get::<false>(x, y) } else { 0 };

        if INK {
            if prevxy != xy {
                left = if xy.wrapping_sub(16) == prevxy {
                    i as u32
                } else {
                    0
                };
                top = if target.row_y[x as usize] == y as u32 {
                    target.row_ref[x as usize]
                } else {
                    0
                };
                prevxy = xy;
            }
            target.row_y[x as usize] = (y + 1) as u32;
            target.row_ref[x as usize] = (i + 1) as u32;
        } else {
            left = target.get::<false>(x - len, y);
            top = target.get::<false>(x, y - len);
        }

        let first = if left != 0 { left } else { top };
        let mut pred = Tint::from_bits(if first != 0 {
            sites[(first - 1) as usize].pigment
        } else {
            last
        });
        if first == 0 || INK {
            pred.angle = 0;
        }
        if left != 0 && top != 0 {
            let second = Tint::from_bits(sites[(top - 1) as usize].pigment);
            pred.mix(second);
            if !INK && distance8(i32::from(pred.angle) - i32::from(second.angle)) < 50 {
                pred.angle = halfway(pred.angle, second.angle);
            }
        }

        let mut link = 0u32;
        let mut ref_idx = 0u32;
        if INK && parent != 0 {
            let under = sites[(parent - 1) as usize];
            pred.r = lattice::nudge(pred.r, (under.pigment) as u8);
            pred.g = pred.g.wrapping_add(lattice::div3_trunc(
                i32::from((under.pigment >> 8) as u8) - i32::from(pred.g),
            ) as u8);
            pred.b = lattice::nudge(pred.b, (under.pigment >> 16) as u8);
            if separation(xy, under.xy) <= separation(xy, sites[i - 1].xy) {
                link = parent;
            }
        }

        if DELTA {
            let block = field.tile(&p);
            let mask = field.data[2 * field.count + block];
            if mask != 0 {
                let mv = field.get(block);
                let rx = x + mv.x;
                let ry = y + mv.y;
                if (rx as u32) < g.width && (ry as u32) < g.height {
                    let mut m = if INK { past.get::<true>(rx, ry) } else { 0 };
                    if m == 0 {
                        m = past.get::<false>(rx, ry);
                    }
                    if m != 0 {
                        let a = anchor[(m - 1) as usize];
                        let key_tint = Tint::from_bits(a.pigment);
                        if (mask & 1) != 0 {
                            pred.r = key_tint.r;
                            pred.g = key_tint.g;
                            pred.b = key_tint.b;
                        } else if (mask & 2) != 0 {
                            pred.mix(key_tint);
                        }
                        if !INK && (mask & 4) != 0 && k == scale_of(a.xy) {
                            pred.angle = key_tint.angle;
                        }
                        if (mask & 8) != 0 {
                            ref_idx = m;
                        }
                    }
                }
            }
        }

        pred.r = pred.r.wrapping_add(rgb[i]);
        pred.g = pred.g.wrapping_add(rgb[n + i]);
        pred.b = pred.b.wrapping_add(rgb[2 * n + i]);
        pred.angle = pred.angle.wrapping_add(d[9 * n + i]);
        let pigment = pred.bits();
        last = pigment;

        let dz = u32::from(d[5 * n + i]) | (u32::from(d[6 * n + i]) << 8);
        let dx = d[7 * n + i];
        let dy = d[8 * n + i];
        let surface = if DEVICE_DEPTH {
            dz | (u32::from(dx) << 16) | (u32::from(dy) << 24)
        } else {
            let j = if link != 0 { link as usize } else { i };
            let (from, at) = if j != 0 {
                (sites[j - 1].surface, sites[j - 1].xy)
            } else {
                (0u32, 0u32)
            };
            let dot = (px(xy) - px(at)) * (((from >> 16) & 255) as i32 - 128)
                + (py(xy) - py(at)) * ((from >> 24) as i32 - 128);
            let z = (from as u16)
                .wrapping_add((dot * 3 / 50) as u16)
                .wrapping_add(unzig(dz as u16));
            let slope = if ref_idx != 0 {
                anchor[(ref_idx - 1) as usize].surface
            } else {
                from
            };
            let out_dx = dx.wrapping_add((slope >> 16) as u8);
            let out_dy = dy.wrapping_add((slope >> 24) as u8);
            u32::from(z) | (u32::from(out_dx) << 16) | (u32::from(out_dy) << 24)
        };

        sites[i] = ComputeSite {
            xy,
            shape: shape_val,
            pigment,
            surface,
            link: link | (u32::from(d[4 * n + i]) << 24),
            reference: ref_idx,
        };

        if !INK || !DELTA {
            target.put::<INK>((i + 1) as u32, x, y, len);
        }
    }
    Ok(())
}

/// WSP6 CPU entropy & causal pigment/angle feeder for GPU (`wgpu` / Metal) reconstruction.
pub struct ComputeInput<S: StreamSource, D: FrameDecoder> {
    reader: Decoder<S, D>,
    anchor_dir: Directory,
    delta_dir: Directory,
    centers: Vec<u32>,
    key: u32,
    anchor_device_depth: Option<bool>,
}

impl<S: StreamSource, D: FrameDecoder> ComputeInput<S, D> {
    pub fn new(source: S, zstd: D) -> Result<Self> {
        let reader = Decoder::new(source, zstd)?;
        check(
            reader.version() == 6 && reader.options().stride == 16,
            "Compute requires registered WSP6",
        )?;
        for e in reader.index() {
            check(e.lattice, "Compute needs lattice packets")?;
        }
        Ok(Self {
            reader,
            anchor_dir: Directory::default(),
            delta_dir: Directory::default(),
            centers: Vec::new(),
            key: u32::MAX,
            anchor_device_depth: None,
        })
    }

    pub fn index(&self) -> &[Entry] {
        self.reader.index()
    }

    pub fn options(&self) -> &Options {
        self.reader.options()
    }

    /// Decode entropy & causal pigment/angle taps for drawing `i` into caller-supplied
    /// `sites` and `edits` buffers (ready for upload to a `wgpu` storage buffer).
    ///
    /// `before_writes` is invoked after Zstd + rANS decoding completes and before
    /// touching `sites` or `edits` (matching Metal/GPU fence synchronization).
    pub fn prepare<F: FnOnce()>(
        &mut self,
        i: usize,
        sites: &mut [ComputeSite],
        anchor: Option<&[ComputeSite]>,
        edits: &mut [ComputePatch],
        device_depth: bool,
        before_writes: F,
    ) -> Result<ComputeFrame> {
        let e = *self
            .reader
            .index()
            .get(i)
            .ok_or(crate::Error::Invalid("Drawing index out of range"))?;
        let key = e.key as usize == i;
        if key {
            self.key = u32::MAX;
            self.anchor_device_depth = None;
        } else {
            let anchor_count = self.reader.index()[e.key as usize].count as usize;
            check(
                e.key == self.key && anchor.is_some_and(|a| a.len() >= anchor_count),
                "Unprepared reference",
            )?;
            check(
                self.anchor_device_depth == Some(device_depth),
                "Mismatched device_depth mode",
            )?;
        }
        let n = e.count as usize;
        check(sites.len() >= n, "ComputeSite buffer too small")?;

        let grid = Grid::new(self.reader.options());
        let mut preserve = false;
        if key {
            let toc = self.reader.index();
            let mut j = i + 1;
            while j < toc.len() && toc[j].key as usize == i {
                preserve |= (toc[j].coding & 8) != 0;
                j += 1;
            }
        }

        self.reader.inflate(i)?;
        if self.centers.len() < n {
            self.centers.resize(n, 0);
        }
        let raw_slice = &self.reader.raw[..self.reader.raw_len];
        let in_res = lattice::read_planes(
            raw_slice,
            n,
            grid,
            None,
            key,
            e.coding,
            &mut self.reader.tree,
            &mut self.reader.scratch,
            preserve,
            Some(&mut self.centers[..n]),
        )?;
        let has_tree = preserve && self.reader.tree.is_some();

        before_writes();

        let raw_slice = &self.reader.raw[..self.reader.raw_len];
        let patches = (raw_slice.len() - in_res.end) / 8;
        check(edits.len() >= patches, "ComputePatch buffer too small")?;
        for (j, slot) in edits.iter_mut().take(patches).enumerate() {
            let off = in_res.end + j * 8;
            let to = read_u32(raw_slice, off);
            let from = read_u32(raw_slice, off + 4);
            check(to < e.count && from < e.count, "Invalid permutation")?;
            *slot = ComputePatch { to, from };
        }

        let d = in_res.lanes(raw_slice, &self.reader.scratch);
        let rgb = in_res.rgb(raw_slice, &self.reader.scratch);
        let direct = if in_res.has_direct {
            Some(&self.centers[..n])
        } else {
            None
        };
        let anchor_slice = anchor.unwrap_or(&[]);

        if key {
            self.anchor_dir.reset(grid, e.count, in_res.split < n);
            let dummy = Directory::default();
            if device_depth {
                rebuild::<false, false, true>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.anchor_dir,
                    &dummy,
                    sites,
                    anchor_slice,
                )?;
                rebuild::<true, false, true>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.anchor_dir,
                    &dummy,
                    sites,
                    anchor_slice,
                )?;
            } else {
                rebuild::<false, false, false>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.anchor_dir,
                    &dummy,
                    sites,
                    anchor_slice,
                )?;
                rebuild::<true, false, false>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.anchor_dir,
                    &dummy,
                    sites,
                    anchor_slice,
                )?;
            }
        } else {
            self.delta_dir.reset(grid, e.count, false);
            if device_depth {
                rebuild::<false, true, true>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.delta_dir,
                    &self.anchor_dir,
                    sites,
                    anchor_slice,
                )?;
                rebuild::<true, true, true>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.delta_dir,
                    &self.anchor_dir,
                    sites,
                    anchor_slice,
                )?;
            } else {
                rebuild::<false, true, false>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.delta_dir,
                    &self.anchor_dir,
                    sites,
                    anchor_slice,
                )?;
                rebuild::<true, true, false>(
                    grid,
                    &in_res,
                    d,
                    rgb,
                    direct,
                    n,
                    &mut self.delta_dir,
                    &self.anchor_dir,
                    sites,
                    anchor_slice,
                )?;
            }
        }

        if preserve && !has_tree {
            let mut f = Frame::with_capacity(n);
            for s in sites.iter().take(n) {
                let mut p = Point {
                    x: px(s.xy) as u16,
                    y: py(s.xy) as u16,
                    major: (s.shape >> 8) as u8,
                    ..Point::default()
                };
                let id = grid.address(p);
                p.z = 0;
                f.push(Site { id, p, group: 0 });
            }
            let storage = core::mem::take(&mut self.reader.scratch.key_nodes);
            let mut m = Box::new(forest::Map::new(grid, storage));
            check(m.build(&f, in_res.split), "Overlapping key tree")?;
            m.mark(&f, in_res.split);
            self.reader.tree = Some(m);
        }

        if key {
            self.key = i as u32;
            self.anchor_device_depth = Some(device_depth);
        }
        Ok(ComputeFrame {
            count: e.count,
            split: in_res.split as u32,
            patches: patches as u32,
            key,
        })
    }
}
