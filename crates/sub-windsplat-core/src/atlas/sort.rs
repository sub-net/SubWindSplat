//! Stage 2: Deterministic spherical sort-based conditional 2D rank ordering.
//!
//! Eliminates all `acos` and `atan2` transcendentals:
//! - Polar angle key uses `-dz * fast_inv_sqrt(r^2)` (strictly monotonic with `acos(dz / r)`).
//! - Radial key uses `r = r^2 * fast_inv_sqrt(r^2)` to partition concentric radial shells so
//!   interior core and exterior canopy splats occupy distinct coherent 2D surfaces.
//! - Azimuth key uses the branchless diamond angle of `(dy, dx)` (strictly monotonic with `atan2`).
//! - Stores full `usize` original indices alongside packed `(r_14, theta_14, phi_14)` keys (zero
//!   22-bit truncation) and resolves boundary tie-runs canonically by `(spatial, orig_idx)` so
//!   [`spherical_sort_2d_indexed`] is strictly permutation-invariant for all `N` and all tie patterns.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::math::{fast_inv_sqrt_f32, fast_sqrt_f32, isqrt_ceil};
use super::prune::{compute_pos_bounds, compute_pos_bounds_indexed};
use super::Gaussian3D;

/// Engage coarse multi-shell Rayon parallelism (4 shell tasks + coarse keygen chunks) once
/// `n >= 16,384` so 50k–100k+ clouds scale across cores with zero micro-task jitter.
#[cfg(feature = "rayon")]
const SORT_RAYON_MIN_SPLATS: usize = 16_384;

/// Result of Stage 2 conditional 2D spherical rank ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasLayout {
    /// 2D atlas width `W`.
    pub width: u32,
    /// 2D atlas height `H` (`W * H >= order.len()`).
    pub height: u32,
    /// Exact 1-to-1 permutation mapping atlas slot `row * W + col` (`0..N`) -> splat index.
    pub order: Vec<usize>,
}

/// Choose compact 2D atlas dimensions `(width, height)` with `width * height >= count`.
///
/// For `count >= 256`, `width` is rounded up to a multiple of `16` (giving exact squares
/// such as `128x128` for `16,384` and `256x256` for `65,536` while keeping padding low
/// for non-square counts).
pub fn choose_atlas_dimensions(count: usize) -> (u32, u32) {
    if count == 0 {
        return (0, 0);
    }
    let n = count as u32;
    let s = isqrt_ceil(n);
    let width = if n >= 256 {
        s.div_ceil(16) * 16
    } else {
        s.max(1)
    };
    let height = n.div_ceil(width);
    (width, height)
}

/// Branchless diamond angle strictly monotonic with `atan2(dy, dx)` over `(-pi, +pi]`,
/// normalized to `[0.0, 1.0]` (`0.0` at `-pi`, `0.5` at `0`, `1.0` at `+pi`).
#[inline(always)]
fn diamond_angle_unit(dy: f32, dx: f32) -> f32 {
    let denom = dx.abs() + dy.abs();
    if denom <= 1e-20 {
        return 0.5;
    }
    let d = 1.0 - dx / denom;
    let signed = if dy >= 0.0 { d } else { -d };
    (signed * 0.25 + 0.5).clamp(0.0, 1.0)
}

/// Compact sort entry preserving full `usize` original index with zero bit-width truncation.
///
/// `spatial` packs `(primary_14 << 50) | (secondary_14 << 36) | (phi_14 << 22)`.
#[derive(Clone, Copy, Default)]
struct SortKey {
    spatial: u64,
    orig_idx: usize,
}

/// Stable 2-pass 7-bit LSD radix sort on the top 14 bits (`bits [50..64]`) of `keys.spatial`,
/// reusing caller-supplied `scratch` (`scratch.len() >= keys.len()`).
fn radix_sort_top14_with_scratch(keys: &mut [SortKey], scratch: &mut [SortKey]) {
    let n = keys.len();
    if n <= 64 {
        keys.sort_unstable_by_key(|k| (k.spatial, k.orig_idx));
        return;
    }
    let tmp = &mut scratch[..n];

    let mut count_lo = [0usize; 128];
    let mut count_hi = [0usize; 128];
    for k in keys.iter() {
        count_lo[((k.spatial >> 50) & 0x7f) as usize] += 1;
        count_hi[(k.spatial >> 57) as usize] += 1;
    }

    let mut off_lo = [0usize; 128];
    let mut sum = 0usize;
    for b in 0..128 {
        off_lo[b] = sum;
        sum += count_lo[b];
    }
    for &k in keys.iter() {
        let b = ((k.spatial >> 50) & 0x7f) as usize;
        let dst = off_lo[b];
        tmp[dst] = k;
        off_lo[b] = dst + 1;
    }

    let mut off_hi = [0usize; 128];
    let mut sum = 0usize;
    for b in 0..128 {
        off_hi[b] = sum;
        sum += count_hi[b];
    }
    for &k in tmp.iter() {
        let b = (k.spatial >> 57) as usize;
        let dst = off_hi[b];
        keys[dst] = k;
        off_hi[b] = dst + 1;
    }
}

/// Canonicalize tie-runs straddling any `chunk_len` split boundary after radix sorting on the
/// top 14 bits (`spatial >> 50`).
///
/// Guarantees exact permutation invariance regardless of input index order while touching only
/// elements whose 14-bit primary bucket actually straddles a boundary (`O(1)` extra work on
/// typical clouds; gracefully handles 100%-tied clouds without re-sorting overlapping runs).
fn canonicalize_boundary_ties(keys: &mut [SortKey], chunk_len: usize) {
    let n = keys.len();
    if chunk_len == 0 || n <= chunk_len {
        return;
    }
    let mut cut = chunk_len;
    while cut < n {
        let key_at_cut = keys[cut].spatial >> 50;
        if (keys[cut - 1].spatial >> 50) == key_at_cut {
            let mut start = cut - 1;
            while start > 0 && (keys[start - 1].spatial >> 50) == key_at_cut {
                start -= 1;
            }
            let mut end = cut + 1;
            while end < n && (keys[end].spatial >> 50) == key_at_cut {
                end += 1;
            }
            keys[start..end].sort_unstable_by_key(|k| (k.spatial, k.orig_idx));
            // Advance past any subsequent cuts already covered inside `[start..end)`.
            while cut < end {
                cut += chunk_len;
            }
        } else {
            cut += chunk_len;
        }
    }
}

#[inline(always)]
fn pack_spherical_key(
    s: &Gaussian3D,
    orig_idx: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    inv_max_r: f32,
) -> SortKey {
    let dx = if s.pos[0].is_finite() {
        s.pos[0] - cx
    } else {
        0.0
    };
    let dy = if s.pos[1].is_finite() {
        s.pos[1] - cy
    } else {
        0.0
    };
    let dz = if s.pos[2].is_finite() {
        s.pos[2] - cz
    } else {
        0.0
    };
    let r2 = dx * dx + dy * dy + dz * dz;
    let (neg_cos_theta, r) = if r2 > 1e-24 {
        let inv_r = fast_inv_sqrt_f32(r2);
        ((-(dz * inv_r)).clamp(-1.0, 1.0), r2 * inv_r)
    } else {
        (0.0, 0.0)
    };
    let r_14 = ((r * inv_max_r + 0.5).clamp(0.0, 16383.0) as u16) as u64;
    let theta_14 = (((neg_cos_theta * 0.5 + 0.5) * 16383.0) + 0.5) as u16 as u64;
    let phi_14 = (diamond_angle_unit(dy, dx) * 16383.0 + 0.5) as u16 as u64;
    SortKey {
        spatial: (r_14 << 50) | (theta_14 << 36) | (phi_14 << 22),
        orig_idx,
    }
}

// Within a latitude band only azimuth and the original index matter. Use the
// existing radix workspace, then resolve equal azimuths in canonical index order.
fn sort_bands(shell: &mut [SortKey], scratch: &mut [SortKey], w: usize) {
    for band in shell.chunks_mut(w) {
        for k in band.iter_mut() {
            k.spatial <<= 28;
        }
        radix_sort_top14_with_scratch(band, scratch);
        for run in band.chunk_by_mut(|a, b| a.spatial == b.spatial) {
            if run.len() > 1 {
                run.sort_unstable_by_key(|k| k.orig_idx);
            }
        }
    }
}

fn sort_packed_keys(mut keys: Vec<SortKey>, width: u32, height: u32) -> AtlasLayout {
    let n = keys.len();
    let w = width as usize;
    let h = height as usize;
    let radial_shells = if h >= 32 { 4 } else { 1 };

    let mut scratch = vec![SortKey::default(); n];

    // Step 1: Partition into concentric radial shells (O(N) radix sort on r_14 + canonical
    // boundary tie-break), then partition each shell into latitudinal bands by theta_14 (+
    // canonical row-boundary tie-break), then sort each row of width W by (phi_14, orig_idx).
    if radial_shells > 1 {
        let shell_rows = h.div_ceil(radial_shells);
        let shell_len = shell_rows * w;

        radix_sort_top14_with_scratch(&mut keys, &mut scratch);
        canonicalize_boundary_ties(&mut keys, shell_len);

        let process_shell = |(shell, tmp): (&mut [SortKey], &mut [SortKey])| {
            for k in shell.iter_mut() {
                let theta = (k.spatial >> 36) & 0x3fff;
                let phi = (k.spatial >> 22) & 0x3fff;
                k.spatial = (theta << 50) | (phi << 22);
            }
            radix_sort_top14_with_scratch(shell, tmp);
            canonicalize_boundary_ties(shell, w);
            sort_bands(shell, tmp, w);
        };

        #[cfg(feature = "rayon")]
        if n >= SORT_RAYON_MIN_SPLATS {
            keys.par_chunks_mut(shell_len)
                .zip(scratch.par_chunks_mut(shell_len))
                .for_each(process_shell);
        } else {
            for pair in keys
                .chunks_mut(shell_len)
                .zip(scratch.chunks_mut(shell_len))
            {
                process_shell(pair);
            }
        }

        #[cfg(not(feature = "rayon"))]
        for pair in keys
            .chunks_mut(shell_len)
            .zip(scratch.chunks_mut(shell_len))
        {
            process_shell(pair);
        }
    } else {
        for k in keys.iter_mut() {
            let theta = (k.spatial >> 36) & 0x3fff;
            let phi = (k.spatial >> 22) & 0x3fff;
            k.spatial = (theta << 50) | (phi << 22);
        }
        radix_sort_top14_with_scratch(&mut keys, &mut scratch);
        canonicalize_boundary_ties(&mut keys, w);
        sort_bands(&mut keys, &mut scratch, w);
    }

    let order = keys.into_iter().map(|k| k.orig_idx).collect();
    AtlasLayout {
        width,
        height,
        order,
    }
}

/// Stage 2 (zero-copy indexed): Deterministic spherical conditional 2D rank ordering over an
/// indexed subset `indices` of `splats`, without materializing an intermediate `Vec<Gaussian3D>`.
///
/// The returned `AtlasLayout::order` contains original indices into `splats` (a guaranteed
/// 1-to-1 bijection with `indices`) and is strictly invariant to the input order of `indices`.
pub fn spherical_sort_2d_indexed(splats: &[Gaussian3D], indices: &[usize]) -> AtlasLayout {
    let n = indices.len();
    if n == 0 {
        return AtlasLayout {
            width: 0,
            height: 0,
            order: Vec::new(),
        };
    }

    let (width, height) = choose_atlas_dimensions(n);
    let (lo, hi) = compute_pos_bounds_indexed(splats, indices);
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy = 0.5 * (lo[1] + hi[1]);
    let cz = 0.5 * (lo[2] + hi[2]);
    let ex = hi[0] - lo[0];
    let ey = hi[1] - lo[1];
    let ez = hi[2] - lo[2];
    let max_r = 0.5 * fast_sqrt_f32(ex * ex + ey * ey + ez * ez);
    let inv_max_r = if max_r > 1e-12 { 16383.0 / max_r } else { 0.0 };

    let mut keys = vec![SortKey::default(); n];
    #[cfg(feature = "rayon")]
    if n >= SORT_RAYON_MIN_SPLATS {
        keys.par_chunks_mut(8192)
            .zip(indices.par_chunks(8192))
            .for_each(|(k_chunk, idx_chunk)| {
                for (dst, &orig_idx) in k_chunk.iter_mut().zip(idx_chunk.iter()) {
                    *dst = pack_spherical_key(&splats[orig_idx], orig_idx, cx, cy, cz, inv_max_r);
                }
            });
    } else {
        for (dst, &orig_idx) in keys.iter_mut().zip(indices.iter()) {
            *dst = pack_spherical_key(&splats[orig_idx], orig_idx, cx, cy, cz, inv_max_r);
        }
    }
    #[cfg(not(feature = "rayon"))]
    for (dst, &orig_idx) in keys.iter_mut().zip(indices.iter()) {
        *dst = pack_spherical_key(&splats[orig_idx], orig_idx, cx, cy, cz, inv_max_r);
    }
    sort_packed_keys(keys, width, height)
}

/// Stage 2: Deterministic spherical sort-based conditional 2D rank ordering over all `splats`.
///
/// Produces a guaranteed collision-free 1-to-1 bijection between `0..splats.len()` and
/// row-major 2D atlas coordinates `(row, col)` with `row = slot / width`, `col = slot % width`.
pub fn spherical_sort_2d(splats: &[Gaussian3D]) -> AtlasLayout {
    let n = splats.len();
    if n == 0 {
        return AtlasLayout {
            width: 0,
            height: 0,
            order: Vec::new(),
        };
    }

    let (width, height) = choose_atlas_dimensions(n);
    let (lo, hi) = compute_pos_bounds(splats);
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy = 0.5 * (lo[1] + hi[1]);
    let cz = 0.5 * (lo[2] + hi[2]);
    let ex = hi[0] - lo[0];
    let ey = hi[1] - lo[1];
    let ez = hi[2] - lo[2];
    let max_r = 0.5 * fast_sqrt_f32(ex * ex + ey * ey + ez * ez);
    let inv_max_r = if max_r > 1e-12 { 16383.0 / max_r } else { 0.0 };

    let mut keys = vec![SortKey::default(); n];
    #[cfg(feature = "rayon")]
    if n >= SORT_RAYON_MIN_SPLATS {
        keys.par_chunks_mut(8192)
            .enumerate()
            .for_each(|(chunk_idx, k_chunk)| {
                let base = chunk_idx * 8192;
                for (j, dst) in k_chunk.iter_mut().enumerate() {
                    let i = base + j;
                    *dst = pack_spherical_key(&splats[i], i, cx, cy, cz, inv_max_r);
                }
            });
    } else {
        for (i, (dst, s)) in keys.iter_mut().zip(splats.iter()).enumerate() {
            *dst = pack_spherical_key(s, i, cx, cy, cz, inv_max_r);
        }
    }
    #[cfg(not(feature = "rayon"))]
    for (i, (dst, s)) in keys.iter_mut().zip(splats.iter()).enumerate() {
        *dst = pack_spherical_key(s, i, cx, cy, cz, inv_max_r);
    }
    sort_packed_keys(keys, width, height)
}
