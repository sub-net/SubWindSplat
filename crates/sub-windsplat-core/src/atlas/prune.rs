//! Stage 1: Coarse-cell local-competition pruning (silhouette-preserving).
//!
//! Uses flat dense `G^3` counting/CSR prefix-sum buckets, a 1-cell zero-padded occupancy
//! grid for branchless 6-neighbor boundary detection, water-filling computed before per-splat
//! scoring, compact `u32`-only CSR scatter for partially-pruned cells, fast single-precision
//! importance scoring only on partially-pruned cells, and `O(cell_len)` partial selection
//! (`select_nth_unstable_by`). Under `rayon`, coarse-chunked parallel bbox, cell-id/histogram
//! reduction, and per-cell selection accelerate large clouds deterministically.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::math::{fast_exp_f32, fast_sigmoid_f32, round_f32};
use super::simd;
use super::{AtlasOptions, Gaussian3D};

/// Minimum splats before engaging coarse-chunk Rayon parallelism in Stage 1.
#[cfg(feature = "rayon")]
const PRUNE_RAYON_MIN_SPLATS: usize = 16_384;

/// Outcome of Stage 1 coarse-cell local-competition pruning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneResult {
    /// Original indices of surviving Gaussians (unique, strictly in `0..input.len()`).
    pub kept_indices: Vec<usize>,
    /// Number of occupied coarse cells in the `G^3` grid.
    pub occupied_cells: u32,
    /// Number of occupied exterior boundary coarse cells (`< 6` occupied 6-neighbors).
    pub boundary_cells_total: u32,
    /// Number of occupied exterior boundary coarse cells with `>= 1` surviving Gaussian.
    pub boundary_cells_retained: u32,
}

#[cfg(feature = "rayon")]
#[inline]
fn merge_bounds(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
    (
        [a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
        [a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
    )
}

/// Compute axis-aligned bounding box `[min_xyz, max_xyz]` over non-empty `splats`.
pub(crate) fn compute_pos_bounds(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    #[cfg(feature = "rayon")]
    if splats.len() >= PRUNE_RAYON_MIN_SPLATS {
        let raw = splats
            .par_chunks(16_384)
            .map(simd::compute_pos_bounds_raw_simd)
            .reduce(
                || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
                merge_bounds,
            );
        return simd::finalize_pos_bounds(raw);
    }
    simd::compute_pos_bounds_simd(splats)
}

/// Compute axis-aligned bounding box over an indexed subset of `splats`.
pub(crate) fn compute_pos_bounds_indexed(
    splats: &[Gaussian3D],
    indices: &[usize],
) -> ([f32; 3], [f32; 3]) {
    let chunk_bounds = |chunk: &[usize]| -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &idx in chunk {
            let s = &splats[idx];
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
    };

    #[cfg(feature = "rayon")]
    let (mut lo, mut hi) = if indices.len() >= PRUNE_RAYON_MIN_SPLATS {
        indices.par_chunks(16_384).map(chunk_bounds).reduce(
            || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
            merge_bounds,
        )
    } else {
        chunk_bounds(indices)
    };

    #[cfg(not(feature = "rayon"))]
    let (mut lo, mut hi) = chunk_bounds(indices);

    for a in 0..3 {
        if !lo[a].is_finite() || !hi[a].is_finite() {
            lo[a] = 0.0;
            hi[a] = 0.0;
        }
    }
    (lo, hi)
}

#[inline(always)]
fn cell_coord_scaled(val: f32, lo: f32, scale_g: f32, g_max: usize) -> usize {
    if scale_g == 0.0 || !val.is_finite() {
        return 0;
    }
    let t = (val - lo) * scale_g;
    // A saturating conversion maps negative and NaN coordinates to cell zero.
    usize::from(t as u8).min(g_max)
}

/// Branchless 6-neighbor boundary score using a 1-cell zero-padded occupancy grid (`p = g + 2`).
#[inline(always)]
fn padded_boundary_score(occ: &[u8], gx: usize, gy: usize, gz: usize, p: usize, p2: usize) -> f32 {
    let pid = (gz + 1) * p2 + (gy + 1) * p + (gx + 1);
    let occ_neighbors = u32::from(occ[pid - 1])
        + u32::from(occ[pid + 1])
        + u32::from(occ[pid - p])
        + u32::from(occ[pid + p])
        + u32::from(occ[pid - p2])
        + u32::from(occ[pid + p2]);
    ((6 - occ_neighbors) as f32) * (1.0 / 6.0)
}

#[inline(always)]
fn base_importance(s: &Gaussian3D) -> f32 {
    let alpha = fast_sigmoid_f32(s.opacity);
    let mean_log_s = ((s.scale[0] + s.scale[1] + s.scale[2]) * (1.0 / 3.0)).clamp(-20.0, 10.0);
    alpha * fast_exp_f32(mean_log_s)
}

/// Stage 1: Coarse-cell local-competition pruning with boundary retention and deterministic
/// water-filling to `target_count`.
pub fn prune_local_competition(splats: &[Gaussian3D], opts: &AtlasOptions) -> PruneResult {
    prune_with_meta(splats, opts, None)
}

fn prune_with_meta(
    splats: &[Gaussian3D],
    opts: &AtlasOptions,
    mut metadata: Option<&mut Vec<KeptSplatMeta>>,
) -> PruneResult {
    let n = splats.len();
    if n == 0 {
        return PruneResult {
            kept_indices: Vec::new(),
            occupied_cells: 0,
            boundary_cells_total: 0,
            boundary_cells_retained: 0,
        };
    }

    let g = opts.grid_resolution.clamp(4, 64) as usize;
    let g_max = g - 1;
    let g2 = g * g;
    let g3 = g2 * g;
    let p = g + 2;
    let p2 = p * p;
    let p3 = p2 * p;

    let target = match opts.target_splats {
        Some(t) => (t as usize).clamp(1, n),
        None => {
            let ratio = opts.retention_ratio.clamp(0.0, 1.0);
            if ratio >= 1.0 {
                n
            } else {
                (round_f32((n as f32) * ratio) as usize).clamp(1, n)
            }
        }
    };

    let (lo, hi) = compute_pos_bounds(splats);
    let gf = g as f32;
    let scale_g = [
        if hi[0] > lo[0] {
            gf / (hi[0] - lo[0])
        } else {
            0.0
        },
        if hi[1] > lo[1] {
            gf / (hi[1] - lo[1])
        } else {
            0.0
        },
        if hi[2] > lo[2] {
            gf / (hi[2] - lo[2])
        } else {
            0.0
        },
    ];

    // Pass 1: count splats per coarse cell and mark zero-padded occupancy grid.
    let mut cell_of = vec![0u32; n];
    let mut counts = vec![0u32; g3];
    let mut occ = vec![0u8; p3];

    let assign = |ids: &mut [u32], points: &[Gaussian3D], hist: &mut [u32]| {
        for (dst, s) in ids.iter_mut().zip(points) {
            let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
            let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
            let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
            let cid = cz * g2 + cy * g + cx;
            *dst = cid as u32;
            hist[cid] += 1;
        }
    };
    #[cfg(feature = "rayon")]
    if n >= PRUNE_RAYON_MIN_SPLATS && rayon::current_num_threads() > 1 {
        // Limit dense histograms to the worker count even on large clouds.
        let chunk_size = n.div_ceil(rayon::current_num_threads()).max(16_384);
        let local_counts: Vec<Vec<u32>> = cell_of
            .par_chunks_mut(chunk_size)
            .zip(splats.par_chunks(chunk_size))
            .map(|(ids, points)| {
                let mut local = vec![0u32; g3];
                assign(ids, points, &mut local);
                local
            })
            .collect();
        for local in local_counts {
            for (dst, &v) in counts.iter_mut().zip(local.iter()) {
                *dst += v;
            }
        }
    } else {
        assign(&mut cell_of, splats, &mut counts);
    }
    #[cfg(not(feature = "rayon"))]
    assign(&mut cell_of, splats, &mut counts);

    for (z, slab) in counts.chunks_exact(g2).enumerate() {
        for (y, row) in slab.chunks_exact(g).enumerate() {
            let start = (z + 1) * p2 + (y + 1) * p + 1;
            for (dst, &cnt) in occ[start..start + g].iter_mut().zip(row) {
                *dst = u8::from(cnt != 0);
            }
        }
    }

    // Pass 2: linear scan over counts produces occupied cells in canonical (cz, cy, cx) order
    // without sorting, computing branchless 6-neighbor boundary scores in one pass.
    let mut active_caps: Vec<u32> = Vec::with_capacity(g2.min(n));
    // Reuse each count slot for its active ID once its capacity has been saved.
    let mut active_id_of = counts;
    let mut bscores: Vec<f32> = Vec::with_capacity(g2.min(n));
    let mut boundary_total = 0u32;

    for cz in 0..g {
        let cz_g2 = cz * g2;
        for cy in 0..g {
            let row = cz_g2 + cy * g;
            for cx in 0..g {
                let cid = row + cx;
                let cnt = active_id_of[cid];
                if cnt != 0 {
                    let aid = active_caps.len() as u32;
                    active_id_of[cid] = aid;
                    active_caps.push(cnt);
                    let b = padded_boundary_score(&occ, cx, cy, cz, p, p2);
                    if b > 0.0 {
                        boundary_total += 1;
                    }
                    bscores.push(b);
                }
            }
        }
    }

    drop(occ);
    let num_occ = active_caps.len();

    // WSAP needs the same occupancy and competition results. Reuse the dense-to-active
    // map instead of rebuilding a second grid and projecting all positions again.
    let mut finish = |kept_indices: Vec<usize>, boundary_cells_retained| {
        if let Some(kept) = metadata.as_mut() {
            kept.reserve(kept_indices.len());
            let mut best = vec![usize::MAX; num_occ];
            for &orig_idx in &kept_indices {
                let aid = active_id_of[cell_of[orig_idx] as usize] as usize;
                let importance = base_importance(&splats[orig_idx]);
                let boundary_score = bscores[aid];
                if boundary_score > 0.0 {
                    let slot = &mut best[aid];
                    let (score, idx) = kept
                        .get(*slot)
                        .map_or((f32::NEG_INFINITY, usize::MAX), |m| {
                            (m.importance, m.orig_idx)
                        });
                    if importance > score || (importance == score && orig_idx < idx) {
                        *slot = kept.len();
                    }
                }
                kept.push(KeptSplatMeta {
                    orig_idx,
                    importance,
                    boundary_score,
                    is_boundary_rep: false,
                });
            }
            for pos in best.into_iter().filter(|&i| i != usize::MAX) {
                kept[pos].is_boundary_rep = true;
            }
        }
        PruneResult {
            kept_indices,
            occupied_cells: num_occ as u32,
            boundary_cells_total: boundary_total,
            boundary_cells_retained,
        }
    };
    if target >= n {
        return finish((0..n).collect(), boundary_total);
    }

    // Pass 3: guaranteed boundary floor + deterministic proportional water-filling BEFORE
    // scattering or scoring any splats.
    let sw = opts.silhouette_weight.max(0.0);
    let mut keep = vec![0usize; num_occ];
    let mut allocated = 0usize;
    let min_b = opts.min_per_boundary_cell.max(1) as usize;

    let boundary_aids: Vec<usize> = (0..num_occ).filter(|&a| bscores[a] > 0.0).collect();
    let total_min_b: usize = boundary_aids
        .iter()
        .map(|&a| (active_caps[a] as usize).min(min_b))
        .sum();

    if total_min_b <= target {
        for &a in &boundary_aids {
            let cap = active_caps[a] as usize;
            let grant = cap.min(min_b);
            keep[a] = grant;
            allocated += grant;
        }
    } else {
        let mut cell_max = vec![f32::NEG_INFINITY; num_occ];
        for (i, &cid) in cell_of.iter().enumerate() {
            let aid = active_id_of[cid as usize] as usize;
            if bscores[aid] > 0.0 {
                let sc = base_importance(&splats[i]) * (1.0 + sw * bscores[aid]);
                if sc > cell_max[aid] {
                    cell_max[aid] = sc;
                }
            }
        }
        let mut ranked: Vec<(f32, usize)> =
            boundary_aids.iter().map(|&a| (cell_max[a], a)).collect();
        if target < ranked.len() {
            ranked.select_nth_unstable_by(target - 1, |x, y| {
                y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
            });
        }
        for &(_, a) in ranked.iter().take(target) {
            keep[a] = 1;
            allocated += 1;
        }
    }

    let mut rem = target.saturating_sub(allocated);
    while rem > 0 {
        let mut total_slack = 0usize;
        let mut total_weight = 0.0f64;
        for a in 0..num_occ {
            let cap = active_caps[a] as usize;
            let slack = cap - keep[a];
            if slack > 0 {
                total_slack += slack;
                total_weight += (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
            }
        }
        if total_slack == 0 {
            break;
        }
        if rem >= total_slack {
            for a in 0..num_occ {
                keep[a] = active_caps[a] as usize;
            }
            break;
        }

        let mut added = 0usize;
        if total_weight > 0.0 {
            let inv_w = (rem as f64) / total_weight;
            for a in 0..num_occ {
                let cap = active_caps[a] as usize;
                let slack = cap - keep[a];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
                    let grant = ((w * inv_w) as usize).min(slack);
                    keep[a] += grant;
                    added += grant;
                }
            }
        }
        rem -= added;

        if added == 0 {
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            for a in 0..num_occ {
                let cap = active_caps[a] as usize;
                let slack = cap - keep[a];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
                    candidates.push((w, a));
                }
            }
            if rem < candidates.len() {
                candidates.select_nth_unstable_by(rem - 1, |x, y| {
                    y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
                });
            }
            for &(_, a) in candidates.iter().take(rem) {
                keep[a] += 1;
            }
            break;
        }
    }

    // Pass 4: build compact u32-only CSR buckets ONLY for partially-pruned cells (0 < k < cap).
    let mut partial_cursor = vec![0usize; num_occ];
    let mut partial_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(num_occ);
    let mut partial_total = 0usize;
    let mut boundary_retained = 0u32;
    for a in 0..num_occ {
        partial_cursor[a] = partial_total;
        let k = keep[a];
        let cap = active_caps[a] as usize;
        if k > 0 && bscores[a] > 0.0 {
            boundary_retained += 1;
        }
        if k > 0 && k < cap {
            partial_tasks.push((partial_total, partial_total + cap, k));
            partial_total += cap;
        }
    }

    let mut kept_indices = Vec::with_capacity(target);
    let mut partial_members = vec![0u32; partial_total];

    for (i, &cid) in cell_of.iter().enumerate() {
        let aid = active_id_of[cid as usize] as usize;
        let k = keep[aid];
        if k == 0 {
            continue;
        }
        let cap = active_caps[aid] as usize;
        if k == cap {
            kept_indices.push(i);
        } else {
            let pos = partial_cursor[aid];
            partial_members[pos] = i as u32;
            partial_cursor[aid] = pos + 1;
        }
    }

    // Pass 5: L1-resident per-cell importance scoring + O(cap) partial selection ONLY on
    // partially-pruned cells. Parallelized in coarse chunks under `rayon` deterministically.
    #[cfg(feature = "rayon")]
    if partial_total >= PRUNE_RAYON_MIN_SPLATS && partial_tasks.len() >= 128 {
        let chunks: Vec<Vec<usize>> = partial_tasks
            .par_chunks(128)
            .map(|task_chunk| {
                let cap_est: usize = task_chunk.iter().map(|&(_, _, k)| k).sum();
                let mut local_kept = Vec::with_capacity(cap_est);
                let mut cell_buf: Vec<(f32, u32)> = Vec::with_capacity(64);
                for &(start, end, k) in task_chunk {
                    cell_buf.clear();
                    for &idx in &partial_members[start..end] {
                        cell_buf.push((base_importance(&splats[idx as usize]), idx));
                    }
                    if k < cell_buf.len() {
                        cell_buf.select_nth_unstable_by(k - 1, |x, y| {
                            y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
                        });
                    }
                    for &(_, idx) in &cell_buf[..k] {
                        local_kept.push(idx as usize);
                    }
                }
                local_kept
            })
            .collect();
        for chunk in chunks {
            kept_indices.extend_from_slice(&chunk);
        }
    } else {
        let mut cell_buf: Vec<(f32, u32)> = Vec::with_capacity(64);
        for &(start, end, k) in &partial_tasks {
            cell_buf.clear();
            for &idx in &partial_members[start..end] {
                cell_buf.push((base_importance(&splats[idx as usize]), idx));
            }
            if k < cell_buf.len() {
                cell_buf.select_nth_unstable_by(k - 1, |x, y| {
                    y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
                });
            }
            for &(_, idx) in &cell_buf[..k] {
                kept_indices.push(idx as usize);
            }
        }
    }

    #[cfg(not(feature = "rayon"))]
    {
        let mut cell_buf: Vec<(f32, u32)> = Vec::with_capacity(64);
        for &(start, end, k) in &partial_tasks {
            cell_buf.clear();
            for &idx in &partial_members[start..end] {
                cell_buf.push((base_importance(&splats[idx as usize]), idx));
            }
            if k < cell_buf.len() {
                cell_buf.select_nth_unstable_by(k - 1, |x, y| {
                    y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
                });
            }
            for &(_, idx) in &cell_buf[..k] {
                kept_indices.push(idx as usize);
            }
        }
    }

    drop(partial_members);
    drop(partial_tasks);
    drop(partial_cursor);
    drop(active_caps);
    drop(keep);
    finish(kept_indices, boundary_retained)
}

/// Per-kept-splat metadata returned by [`prune_local_competition_detailed`] for progressive
/// silhouette-first layer partitioning (`WSAP`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct KeptSplatMeta {
    pub orig_idx: usize,
    pub importance: f32,
    pub boundary_score: f32,
    /// `true` for the single highest-importance retained splat in each occupied exterior cell.
    pub is_boundary_rep: bool,
}

pub(crate) struct DetailedPruneResult {
    pub kept: Vec<KeptSplatMeta>,
    pub occupied_cells: u32,
    pub boundary_cells_total: u32,
    pub boundary_cells_retained: u32,
}

/// Stage 1 pruning variant that also returns per-kept-splat boundary representative flags and
/// importance scores so progressive LOD encoding can pack exterior silhouettes into Layer 0.
pub(crate) fn prune_local_competition_detailed(
    splats: &[Gaussian3D],
    opts: &AtlasOptions,
) -> DetailedPruneResult {
    let mut kept = Vec::new();
    let base = prune_with_meta(splats, opts, Some(&mut kept));
    DetailedPruneResult {
        kept,
        occupied_cells: base.occupied_cells,
        boundary_cells_total: base.boundary_cells_total,
        boundary_cells_retained: base.boundary_cells_retained,
    }
}

/// Baseline global top-k opacity pruning (for silhouette retention A/B verification).
pub fn prune_global_top_k_opacity(splats: &[Gaussian3D], target_count: usize) -> Vec<usize> {
    let n = splats.len();
    let k = target_count.min(n);
    if k == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(f32, u32)> = splats
        .iter()
        .enumerate()
        .map(|(i, s)| (s.opacity, i as u32))
        .collect();
    if k < n {
        ranked.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
    }
    let mut out: Vec<usize> = ranked[..k].iter().map(|&(_, i)| i as usize).collect();
    out.sort_unstable();
    out
}

/// Evaluate `(retained_boundary_cells, total_boundary_cells)` on a `grid_resolution^3` coarse grid
/// for any candidate subset `kept_indices` of `all_splats`.
pub fn evaluate_boundary_retention(
    all_splats: &[Gaussian3D],
    kept_indices: &[usize],
    grid_resolution: u32,
) -> (u32, u32) {
    if all_splats.is_empty() {
        return (0, 0);
    }
    let g = grid_resolution.clamp(4, 64) as usize;
    let g_max = g - 1;
    let g2 = g * g;
    let g3 = g2 * g;
    let p = g + 2;
    let p2 = p * p;
    let p3 = p2 * p;
    let (lo, hi) = compute_pos_bounds(all_splats);
    let gf = g as f32;
    let scale_g = [
        if hi[0] > lo[0] {
            gf / (hi[0] - lo[0])
        } else {
            0.0
        },
        if hi[1] > lo[1] {
            gf / (hi[1] - lo[1])
        } else {
            0.0
        },
        if hi[2] > lo[2] {
            gf / (hi[2] - lo[2])
        } else {
            0.0
        },
    ];

    let mut occ = vec![0u8; p3];
    for s in all_splats {
        let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
        let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
        let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
        occ[(cz + 1) * p2 + (cy + 1) * p + (cx + 1)] = 1;
    }

    let mut kept_occ = vec![false; g3];
    for &idx in kept_indices {
        if let Some(s) = all_splats.get(idx) {
            let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
            let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
            let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
            kept_occ[cz * g2 + cy * g + cx] = true;
        }
    }

    let mut total_b = 0u32;
    let mut kept_b = 0u32;
    for cz in 0..g {
        for cy in 0..g {
            for cx in 0..g {
                let pid = (cz + 1) * p2 + (cy + 1) * p + (cx + 1);
                if occ[pid] != 0 && padded_boundary_score(&occ, cx, cy, cz, p, p2) > 0.0 {
                    total_b += 1;
                    if kept_occ[cz * g2 + cy * g + cx] {
                        kept_b += 1;
                    }
                }
            }
        }
    }
    (kept_b, total_b)
}
