use alloc::vec;
use alloc::vec::Vec;
#[cfg(all(feature = "rayon", target_has_atomic = "64"))]
use core::sync::atomic::{AtomicU64, Ordering};

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::grid::{Point, Site};
use crate::lattice::{kind, select_top_k, Field, Layout, Lookup, Search, Vec2};
use crate::rans::{self, distance8};
use crate::wire::{put_u32, TrackOptions, TrackStats};
#[cfg(all(feature = "rayon", target_has_atomic = "64"))]
use rayon::prelude::*;

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Pair {
    error: u32,
    other: u32,
}

/// Reusable scratch space for repeated `Tracking::advance_parallel` calls (eliminates per-frame
/// multi-MiB allocations across Stage C).
#[cfg(feature = "rayon")]
#[derive(Default)]
pub(crate) struct AdvanceScratch {
    #[cfg(target_has_atomic = "64")]
    tiles: Vec<u32>,
    #[cfg(target_has_atomic = "64")]
    forward: Vec<u32>,
    #[cfg(target_has_atomic = "64")]
    parent: Vec<Pair>,
    #[cfg(target_has_atomic = "64")]
    child: Vec<AtomicU64>,
    #[cfg(target_has_atomic = "64")]
    next: Vec<Trail>,
}

/// Lightweight 8x8 tile directory for `Tracking::advance`'s forward projection table.
/// Avoids allocating/zeroing `Lookup::raster` (which `advance` never reads).
struct ForwardTiles<'a> {
    width: u32,
    tiles: &'a [u32],
    slots: usize,
}

impl<'a> ForwardTiles<'a> {
    fn build_into(g: crate::grid::Grid, f: &[Site], tiles: &'a mut Vec<u32>) -> Self {
        let ntiles = (g.grid / 64) as usize;
        if tiles.len() != ntiles {
            tiles.clear();
            tiles.resize(ntiles, 0);
        } else {
            tiles.fill(0);
        }
        let mut count = 0u32;
        let tile_cols = (g.width / 8) as usize;
        let mut last_idx = usize::MAX;
        for s in f {
            let idx = (s.p.y as usize / 128) * tile_cols + (s.p.x as usize / 128);
            if idx != last_idx {
                last_idx = idx;
                if tiles[idx] == 0 {
                    tiles[idx] = 1 + count * 64;
                    count += 1;
                }
            }
        }
        Self {
            width: g.width,
            tiles: tiles.as_slice(),
            slots: (count * 64 + 1) as usize,
        }
    }

    #[inline(always)]
    fn offset(&self, x: u32, y: u32) -> usize {
        let t = self.tiles[((y >> 3) * (self.width >> 3) + (x >> 3)) as usize];
        if t != 0 {
            (t + ((y & 7) << 3) + (x & 7)) as usize
        } else {
            0
        }
    }
}

#[inline(always)]
fn distance_bounded(p: &Point, q: &Point, ink: bool) -> u32 {
    let mut cost = 2 * (i32::from(p.g) - i32::from(q.g)).unsigned_abs();
    if cost > 52 {
        return cost;
    }
    cost += distance8(i32::from(p.r) - i32::from(q.r)) + distance8(i32::from(p.b) - i32::from(q.b));
    if cost > 52 {
        return cost;
    }
    if !ink {
        cost += (distance8(i32::from(p.angle) - i32::from(q.angle)) / 2).min(32)
            + 2 * (i32::from(p.major) - i32::from(q.major))
                .unsigned_abs()
                .min(12);
    }
    cost += ((i32::from(p.a) - i32::from(q.a)).unsigned_abs() / 3).min(18);
    cost
}

#[inline(always)]
fn improve_pair(choice: &mut Pair, err: u32, candidate: u32) {
    if err < choice.error {
        *choice = Pair {
            error: err,
            other: candidate,
        };
    } else if err == choice.error && choice.other != candidate {
        choice.other = NONE;
    }
}

#[cfg(all(feature = "rayon", target_has_atomic = "64"))]
#[inline(always)]
fn atomic_improve(slot: &AtomicU64, err: u32, candidate: u32) {
    let mut cur = slot.load(Ordering::Relaxed);
    loop {
        let cur_err = (cur >> 32) as u32;
        if err > cur_err {
            return;
        }
        let next = if err < cur_err {
            (u64::from(err) << 32) | u64::from(candidate)
        } else {
            let cur_other = cur as u32;
            if cur_other == candidate || cur_other == NONE {
                return;
            }
            (u64::from(err) << 32) | u64::from(NONE)
        };
        match slot.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

/// Offline encoder-only persistent trajectory state per site.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trail {
    pub id: u64,
    pub life: u32,
    pub prior: u32,
    pub anchor: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Tracking {
    pub tracks: Vec<Trail>,
    pub key_ids: Vec<u64>,
}

impl Tracking {
    pub fn mark_key(&mut self) {
        self.key_ids.resize(self.tracks.len(), 0);
        for (i, tr) in self.tracks.iter_mut().enumerate() {
            self.key_ids[i] = tr.id;
            tr.anchor = i as u32;
        }
    }

    #[inline(always)]
    pub const fn xy(p: &Point) -> u32 {
        (p.x / 16) as u32 + (((p.y / 16) as u32) << 16)
    }

    #[inline(always)]
    pub const fn diff(a: u32, b: u32) -> Vec2 {
        Vec2 {
            x: (a & 65535) as i32 - (b & 65535) as i32,
            y: (a >> 16) as i32 - (b >> 16) as i32,
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.key_ids.clear();
    }

    pub fn first(&mut self, f: &[Site], index: u32) {
        self.tracks.resize(f.len(), Trail::default());
        for (i, slot) in self.tracks.iter_mut().enumerate() {
            *slot = Trail {
                id: (u64::from(index) << 32) | (i as u64),
                life: 1,
                prior: 0,
                anchor: NONE,
            };
        }
    }

    #[inline]
    pub fn distance(p: &Point, q: &Point, ink: bool) -> u32 {
        let mut cost = 2 * (i32::from(p.g) - i32::from(q.g)).unsigned_abs()
            + distance8(i32::from(p.r) - i32::from(q.r))
            + distance8(i32::from(p.b) - i32::from(q.b));
        if !ink {
            cost += (distance8(i32::from(p.angle) - i32::from(q.angle)) / 2).min(32)
                + 2 * (i32::from(p.major) - i32::from(q.major))
                    .unsigned_abs()
                    .min(12);
        }
        cost += ((i32::from(p.a) - i32::from(q.a)).unsigned_abs() / 3).min(18);
        cost
    }

    #[allow(clippy::too_many_arguments)]
    fn build_forward_into<'a>(
        &self,
        f: &[Site],
        past_frame: &[Site],
        past_grid: crate::grid::Grid,
        elapsed: u32,
        prior_ticks: u32,
        tiles_buf: &'a mut Vec<u32>,
        forward_buf: &mut Vec<u32>,
    ) -> ForwardTiles<'a> {
        let velocity = |delta: Vec2| -> Vec2 {
            let scale = |dx: i32| -> i32 {
                ((i64::from(dx) * i64::from(elapsed)) / i64::from(prior_ticks)).clamp(-127, 127)
                    as i32
            };
            Vec2 {
                x: scale(delta.x),
                y: scale(delta.y),
            }
        };
        let current = ForwardTiles::build_into(past_grid, f, tiles_buf);
        let need = current.slots * 2;
        if forward_buf.len() < need {
            forward_buf.resize(need, NONE);
        }
        forward_buf[..need].fill(NONE);
        for (j, tr) in self.tracks.iter().enumerate() {
            if tr.life < 2 {
                continue;
            }
            let s = &past_frame[j];
            let p = &s.p;
            let v = velocity(Self::diff(Self::xy(p), tr.prior));
            let x = i32::from(p.x / 16) + v.x;
            let y = i32::from(p.y / 16) + v.y;
            if (x as u32) >= past_grid.width || (y as u32) >= past_grid.height {
                continue;
            }
            let at = current.offset(x as u32, y as u32);
            if at == 0 {
                continue;
            }
            let slot = &mut forward_buf[2 * at + usize::from(kind(s, past_grid) == 4)];
            if *slot == NONE || tr.life > self.tracks[*slot as usize].life {
                *slot = j as u32;
            }
        }
        current
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn match_site_candidates<F: FnMut(usize, u32)>(
        &self,
        i: usize,
        s: &Site,
        past_frame: &[Site],
        past: &Lookup,
        current: &ForwardTiles<'_>,
        forward: &[u32],
        field: &Field,
        coarse: &Field,
        elapsed: u32,
        prior_ticks: u32,
        mut on_child: F,
    ) -> Pair {
        let p = &s.p;
        let k = kind(s, past.g);
        let ink = k == 4;
        let x = i32::from(p.x / 16);
        let y = i32::from(p.y / 16);
        let t = field.tile(p);
        let alt = coarse.get(t);
        let linked = field.data[2 * field.count + t] != 0;
        let v = if linked { field.get(t) } else { alt };

        let mut best_parent = Pair {
            error: u32::MAX,
            other: 0,
        };
        let mut seen = [0u32; 12];
        let mut seen_len = 0usize;

        let mut try_pair = |j: usize, best_parent: &mut Pair| {
            let j32 = j as u32;
            if seen[..seen_len].contains(&j32) {
                return;
            }
            seen[seen_len] = j32;
            seen_len += 1;

            let r = &past_frame[j];
            let q = &r.p;
            if kind(r, past.g) != k {
                return;
            }
            let mut err = distance_bounded(p, q, ink);
            if err > 52 {
                return;
            }
            let dx = i32::from(q.x / 16) - x;
            let dy = i32::from(q.y / 16) - y;
            let offset =
                ((dx - v.x).abs() + (dy - v.y).abs()).min((dx - alt.x).abs() + (dy - alt.y).abs());
            let mut penalty = (offset * 3).min((dx.abs() + dy.abs()) * 2 + 4).min(28);
            let tr = &self.tracks[j];
            if tr.life > 1 {
                let d = Self::diff(tr.prior, Self::xy(q));
                let sx = ((i64::from(d.x) * i64::from(elapsed)) / i64::from(prior_ticks))
                    .clamp(-127, 127) as i32;
                let sy = ((i64::from(d.y) * i64::from(elapsed)) / i64::from(prior_ticks))
                    .clamp(-127, 127) as i32;
                penalty = penalty.min(2 * ((dx - sx).abs() + (dy - sy).abs()));
            }
            err += penalty as u32;
            if err > 52 {
                return;
            }
            improve_pair(best_parent, err, j32);
            on_child(j, err);
        };

        macro_rules! sample {
            ($dx:expr, $dy:expr) => {
                if let Some(j) = past.find_idx(x + ($dx), y + ($dy), ink) {
                    try_pair(j, &mut best_parent);
                }
            };
        }

        sample!(v.x, v.y);
        if v.x != 0 || v.y != 0 {
            sample!(0, 0);
        }
        if v.x != alt.x || v.y != alt.y {
            sample!(alt.x, alt.y);
        }
        let adv = forward[2 * current.offset(x as u32, y as u32) + usize::from(ink)];
        if adv != NONE {
            try_pair(adv as usize, &mut best_parent);
        }
        if best_parent.error > 6 {
            let step = if ink { 1i32 } else { 1i32 << k };
            sample!(v.x - step, v.y);
            sample!(v.x + step, v.y);
            sample!(v.x, v.y - step);
            sample!(v.x, v.y + step);
            if best_parent.error > 12 {
                sample!(v.x - step, v.y - step);
                sample!(v.x + step, v.y + step);
                sample!(v.x - step, v.y + step);
                sample!(v.x + step, v.y - step);
            }
        }
        let _ = i;
        best_parent
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        f: &[Site],
        index: u32,
        past_frame: &[Site],
        past: &Lookup,
        field: &Field,
        coarse: &Field,
        stats: &mut TrackStats,
        elapsed: u32,
        prior_ticks: u32,
    ) {
        let mut parent = vec![
            Pair {
                error: u32::MAX,
                other: 0,
            };
            f.len()
        ];
        let mut child = vec![
            Pair {
                error: u32::MAX,
                other: 0,
            };
            past_frame.len()
        ];

        let mut tiles_buf = Vec::new();
        let mut forward = Vec::new();
        let current = self.build_forward_into(
            f,
            past_frame,
            past.g,
            elapsed,
            prior_ticks,
            &mut tiles_buf,
            &mut forward,
        );

        for (i, s) in f.iter().enumerate() {
            parent[i] = self.match_site_candidates(
                i,
                s,
                past_frame,
                past,
                &current,
                &forward,
                field,
                coarse,
                elapsed,
                prior_ticks,
                |j, err| improve_pair(&mut child[j], err, i as u32),
            );
        }

        let mut next = vec![Trail::default(); f.len()];
        for i in 0..f.len() {
            let p = parent[i];
            let j = p.other;
            if p.error == u32::MAX || j == NONE || child[j as usize].other != i as u32 {
                next[i] = Trail {
                    id: (u64::from(index) << 32) | (i as u64),
                    life: 1,
                    prior: 0,
                    anchor: NONE,
                };
                continue;
            }
            let old = self.tracks[j as usize];
            let q = &past_frame[j as usize].p;
            next[i] = Trail {
                id: old.id,
                life: old.life + 1,
                prior: Self::xy(q),
                anchor: old.anchor,
            };
            stats.links += 1;
            if Self::xy(q) != Self::xy(&f[i].p) {
                stats.displaced += 1;
            }
            if old.life >= 2 {
                stats.continued += 1;
            }
            stats.longest = stats.longest.max(old.life + 1);
        }
        self.tracks = next;
    }

    /// Rayon-parallelized `advance` producing 100% deterministic bit-exact mutual-best matches.
    ///
    /// Commutative/associative tie-breaking on `child[j]` is resolved lock-free via packed
    /// `(error << 32 | candidate)` `AtomicU64` CAS updates on 64-bit-atomic targets (falling back
    /// cleanly to sequential `advance` on 32-bit targets without `AtomicU64`).
    #[cfg(feature = "rayon")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn advance_parallel(
        &mut self,
        f: &[Site],
        index: u32,
        past_frame: &[Site],
        past: &Lookup,
        field: &Field,
        coarse: &Field,
        stats: &mut TrackStats,
        elapsed: u32,
        prior_ticks: u32,
        scratch: &mut AdvanceScratch,
    ) {
        #[cfg(not(target_has_atomic = "64"))]
        {
            let _ = scratch;
            self.advance(
                f,
                index,
                past_frame,
                past,
                field,
                coarse,
                stats,
                elapsed,
                prior_ticks,
            );
            return;
        }
        #[cfg(target_has_atomic = "64")]
        {
            if f.len() < 2048 {
                self.advance(
                    f,
                    index,
                    past_frame,
                    past,
                    field,
                    coarse,
                    stats,
                    elapsed,
                    prior_ticks,
                );
                return;
            }

            let current = self.build_forward_into(
                f,
                past_frame,
                past.g,
                elapsed,
                prior_ticks,
                &mut scratch.tiles,
                &mut scratch.forward,
            );
            let forward = &scratch.forward[..];

            scratch.parent.resize(
                f.len(),
                Pair {
                    error: u32::MAX,
                    other: 0,
                },
            );
            let init_child = u64::from(u32::MAX) << 32;
            if scratch.child.len() < past_frame.len() {
                scratch
                    .child
                    .resize_with(past_frame.len(), || AtomicU64::new(init_child));
            }
            let child = &scratch.child[..past_frame.len()];
            for slot in child {
                slot.store(init_child, Ordering::Relaxed);
            }

            const CHUNK: usize = 1536;
            let this: &Self = self;
            scratch
                .parent
                .par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, p_chunk)| {
                    let base = chunk_idx * CHUNK;
                    for (off, slot) in p_chunk.iter_mut().enumerate() {
                        let i = base + off;
                        *slot = this.match_site_candidates(
                            i,
                            &f[i],
                            past_frame,
                            past,
                            &current,
                            forward,
                            field,
                            coarse,
                            elapsed,
                            prior_ticks,
                            |j, err| atomic_improve(&child[j], err, i as u32),
                        );
                    }
                });

            scratch.next.resize(f.len(), Trail::default());
            let parent_ref = &scratch.parent[..f.len()];
            let tracks_ref = &self.tracks[..];
            let mut l_links = 0u64;
            let mut l_disp = 0u64;
            let mut l_cont = 0u64;
            let mut l_long = 0u32;
            for (i, slot) in scratch.next.iter_mut().enumerate() {
                let p = parent_ref[i];
                let j = p.other;
                if p.error == u32::MAX
                    || j == NONE
                    || (child[j as usize].load(Ordering::Relaxed) as u32) != i as u32
                {
                    *slot = Trail {
                        id: (u64::from(index) << 32) | (i as u64),
                        life: 1,
                        prior: 0,
                        anchor: NONE,
                    };
                    continue;
                }
                let old = tracks_ref[j as usize];
                let q = &past_frame[j as usize].p;
                let life = old.life + 1;
                *slot = Trail {
                    id: old.id,
                    life,
                    prior: Self::xy(q),
                    anchor: old.anchor,
                };
                l_links += 1;
                if Self::xy(q) != Self::xy(&f[i].p) {
                    l_disp += 1;
                }
                if old.life >= 2 {
                    l_cont += 1;
                }
                l_long = l_long.max(life);
            }

            stats.links += l_links;
            stats.displaced += l_disp;
            stats.continued += l_cont;
            stats.longest = stats.longest.max(l_long);
            core::mem::swap(&mut self.tracks, &mut scratch.next);
        }
    }

    pub fn propose<F: FnMut(Vec2)>(
        &self,
        f: &[Site],
        points: &[usize],
        anchor: &[Site],
        count: &mut [u32],
        mut test: F,
    ) -> Result<()> {
        let mut active = Vec::new();
        for &i in points {
            let tr = self.tracks[i];
            if tr.anchor == NONE {
                continue;
            }
            let aidx = tr.anchor as usize;
            check(
                aidx < anchor.len() && aidx < self.key_ids.len() && self.key_ids[aidx] == tr.id,
                "Bad track origin",
            )?;
            let v = Self::diff(Self::xy(&anchor[aidx].p), Self::xy(&f[i].p));
            if v.x.abs() > 127 || v.y.abs() > 127 || (v.x == 0 && v.y == 0) {
                continue;
            }
            let id = ((128 + v.x) + 256 * (128 + v.y)) as u32;
            if count[id as usize] == 0 {
                active.push(id);
            }
            count[id as usize] += tr.life.min(6);
        }
        if !active.is_empty() {
            let (top, n) = select_top_k::<5>(&active, count);
            for &x in &top[..n] {
                test(Vec2 {
                    x: (x & 255) as i32 - 128,
                    y: (x >> 8) as i32 - 128,
                });
            }
        }
        for id in active {
            count[id as usize] = 0;
        }
        Ok(())
    }

    pub(crate) fn propose_u32<F: FnMut(Vec2)>(
        &self,
        f: &[Site],
        points: &[u32],
        anchor: &[Site],
        count: &mut [u32],
        active: &mut Vec<u32>,
        mut test: F,
    ) -> Result<()> {
        active.clear();
        for &i_u32 in points {
            let i = i_u32 as usize;
            let tr = self.tracks[i];
            if tr.anchor == NONE {
                continue;
            }
            let aidx = tr.anchor as usize;
            check(
                aidx < anchor.len() && aidx < self.key_ids.len() && self.key_ids[aidx] == tr.id,
                "Bad track origin",
            )?;
            let v = Self::diff(Self::xy(&anchor[aidx].p), Self::xy(&f[i].p));
            if v.x.abs() > 127 || v.y.abs() > 127 || (v.x == 0 && v.y == 0) {
                continue;
            }
            let id = ((128 + v.x) + 256 * (128 + v.y)) as u32;
            if count[id as usize] == 0 {
                active.push(id);
            }
            count[id as usize] += tr.life.min(6);
        }
        if !active.is_empty() {
            let (top, n) = select_top_k::<5>(active, count);
            for &x in &top[..n] {
                test(Vec2 {
                    x: (x & 255) as i32 - 128,
                    y: (x >> 8) as i32 - 128,
                });
            }
        }
        for &id in active.iter() {
            count[id as usize] = 0;
        }
        Ok(())
    }
}

/// Cached per-span CSR tile bins, stage-0 (`gains(t, 0)` + `prior`) baseline, tile intra budgets,
/// and exact-score candidate cache across guided stages (`pair` -> `tracking`).
pub(crate) struct GuidedSearch<'a> {
    search: Search<'a>,
    base_best: Vec<(i32, u32)>,
    base_vec: Vec<Vec2>,
    base_pv: Vec<Vec2>,
    tile_intra: Vec<(i32, i32, i32)>,
    stage0_field: Field,
    penalty: i32,
    /// Up to 5 cached exact (unpruned) `(packed_v, gain, flags)` evaluations per tile from `pair`.
    score_cache: Vec<(u16, i32, u32)>,
}

impl<'a> GuidedSearch<'a> {
    pub(crate) fn new(
        layout: &'a Layout,
        f: &'a [Site],
        key_frame: &'a [Site],
        key_lookup: &'a Lookup,
        prior: &Field,
        span: u32,
    ) -> Self {
        let search = Search::new(f, key_frame, key_lookup, layout, span);
        let count = search.field.count;
        let penalty = if span == 16 { 72 } else { 64 };
        let mut base_best = vec![(0i32, 0u32); count];
        let mut base_vec = vec![Vec2::default(); count];
        let mut base_pv = vec![Vec2::default(); count];
        let mut tile_intra = vec![(0i32, 0i32, 0i32); count];
        let mut stage0_field = Field::new(layout.grid, span);

        for t in 0..count {
            let pts = search.tile_points(t);
            let mut vector = Vec2::default();
            let mut best = (0i32, 0u32);
            let mut pv = Vec2::default();
            if pts.len() >= 4 {
                let (tot_c, tot_a, tot_n) = search.tile_intra_totals(t);
                tile_intra[t] = (tot_c, tot_a, tot_n);
                best = search.gains(t, Vec2::default());
                let first_p = &f[pts[0] as usize].p;
                pv = prior.get(prior.tile(first_p));
                if pv.x != 0 || pv.y != 0 {
                    if let Some(mut score) =
                        search.gains_bounded(t, pv, best.0 + penalty, tot_c, tot_a, tot_n)
                    {
                        score.0 -= penalty;
                        if score.0 > best.0 {
                            best = score;
                            vector = pv;
                        }
                    }
                }
            }
            base_best[t] = best;
            base_vec[t] = vector;
            base_pv[t] = pv;
            stage0_field.put_vector(t, vector, best.1);
        }

        Self {
            search,
            base_best,
            base_vec,
            base_pv,
            tile_intra,
            stage0_field,
            penalty,
            score_cache: vec![(0, 0, 0); count * 5],
        }
    }

    #[inline]
    pub(crate) fn stage0(&self) -> &Field {
        &self.stage0_field
    }

    pub(crate) fn run(
        &mut self,
        track: &Tracking,
        votes: &mut [u32],
        active: &mut Vec<u32>,
        populate_cache: bool,
    ) -> Result<Field> {
        let count = self.search.field.count;
        let mut field = Field::new(self.search.l.grid, self.search.field.span);
        let penalty = self.penalty;
        for t in 0..count {
            let pts = self.search.tile_points(t);
            let mut vector = self.base_vec[t];
            let mut best = self.base_best[t];
            if pts.len() >= 4 {
                let pv = self.base_pv[t];
                let (tot_c, tot_a, tot_n) = self.tile_intra[t];
                let cache_slot = &mut self.score_cache[t * 5..t * 5 + 5];
                let mut cache_write = 0usize;
                let mut seen = [0u16; 6];
                let mut seen_len = 0usize;
                let search = &self.search;

                let consider = |v: Vec2| {
                    if (v.x == 0 && v.y == 0) || v == pv {
                        return;
                    }
                    let code = ((v.x + 128) as u16) | (((v.y + 128) as u16) << 8);
                    if seen[..seen_len].contains(&code) {
                        return;
                    }
                    seen[seen_len] = code;
                    seen_len += 1;

                    if !populate_cache {
                        for &(cc, cg, cf) in cache_slot.iter() {
                            if cc == 0 {
                                break;
                            }
                            if cc == code {
                                let net = cg - penalty;
                                if net > best.0 {
                                    best = (net, cf);
                                    vector = v;
                                }
                                return;
                            }
                        }
                    }

                    if let Some(score) =
                        search.gains_bounded(t, v, best.0 + penalty, tot_c, tot_a, tot_n)
                    {
                        if populate_cache && cache_write < 5 {
                            cache_slot[cache_write] = (code, score.0, score.1);
                            cache_write += 1;
                        }
                        let net = score.0 - penalty;
                        if net > best.0 {
                            best = (net, score.1);
                            vector = v;
                        }
                    }
                };
                track.propose_u32(
                    self.search.f,
                    pts,
                    self.search.ref_frame,
                    votes,
                    active,
                    consider,
                )?;
            }
            field.put_vector(t, vector, best.1);
        }
        Ok(field)
    }
}

/// Project trajectory correspondences onto a rate-scored 16px or 32px motion field.
pub fn guided(
    track: Option<&Tracking>,
    layout: &Layout,
    f: &[Site],
    key_frame: &[Site],
    key_lookup: &Lookup,
    prior: &Field,
    span: u32,
) -> Result<Field> {
    let mut gs = GuidedSearch::new(layout, f, key_frame, key_lookup, prior, span);
    match track {
        None => Ok(gs.stage0_field),
        Some(tr) => {
            let mut votes = vec![0u32; 65536];
            let mut active = Vec::new();
            gs.run(tr, &mut votes, &mut active, false)
        }
    }
}

/// Encode a WSP4 context-coded lattice packet.
pub fn recode<E: FrameEncoder>(
    l: &Layout,
    residual: &[u8],
    field: &[u8],
    patches: &[u8],
    z: &mut E,
    opt: &TrackOptions,
) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    let coded = rans::context::encode::<false>(residual, l.n, l.split, false);
    put_u32(&mut b, l.split as u32);
    put_u32(&mut b, coded.len() as u32);
    for table in &l.book.table {
        put_u32(&mut b, table.len() as u32);
        for &entry in table {
            put_u32(&mut b, entry);
        }
    }
    b.extend_from_slice(field);
    for &k in &rans::context::RAW_LANES {
        b.extend_from_slice(&residual[k * l.n..(k + 1) * l.n]);
    }
    b.extend_from_slice(&coded);
    b.extend_from_slice(patches);
    let mut packet = z.compress(&b, opt.level)?;
    if opt.tight {
        let max_level = z.max_level();
        for level in [19, 22] {
            if level == opt.level || level > max_level {
                continue;
            }
            z.compress_into_if_smaller(&b, level, &mut packet)?;
        }
    }
    Ok(packet)
}
