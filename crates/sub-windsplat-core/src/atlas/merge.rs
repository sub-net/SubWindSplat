//! Camera-free SPARSE Stage II (arXiv:2612.45159, §3.4). Object coordinates
//! stay right-handed XYZ. Columns of R map local scale axes into object space.
use alloc::{vec, vec::Vec};
use core::array::from_fn;

use super::math::{exp_f32, ln_f32};
use super::{quaternion_to_rotation_matrix, Gaussian3D};
use crate::error::{check, Result};
use crate::MAX_RECORDS;

type Matrix = [[f64; 3]; 3];

// The inputs here are positive normal f64 values. Keep the small eigenvalues
// of thin splats in double precision even on targets without std.
fn sqrt(x: f64) -> f64 {
    let mut y = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        y = 0.5 * (y + x / y);
    }
    y
}

// Cyclic symmetric Jacobi. Each plane rotation has determinant +1.
// Keep columns in sweep order, including for repeated eigenvalues.
fn jacobi(mut a: Matrix) -> ([f32; 3], [f32; 4]) {
    let mut r = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..12 {
        let mut changed = false;
        for (p, q, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let b = a[p][q];
            let h = (a[q][q] - a[p][p]) * 0.5;
            if b.abs() <= (f64::EPSILON * h.abs()).max(1e-100) {
                continue;
            }
            changed = true;
            let t = b / (h + sqrt(h * h + b * b).copysign(h));
            let c = 1.0 / sqrt(1.0 + t * t);
            let s = t * c;
            a[p][p] -= t * b;
            a[q][q] += t * b;
            a[p][q] = 0.;
            a[q][p] = 0.;
            let (x, y) = (a[k][p], a[k][q]);
            a[k][p] = c * x - s * y;
            a[k][q] = s * x + c * y;
            a[p][k] = a[k][p];
            a[q][k] = a[k][q];
            for row in &mut r {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
        }
        if !changed {
            break;
        }
    }
    let logs = from_fn(|i| ln_f32(sqrt(a[i][i].max(1e-70)).min(f32::MAX as f64) as f32));
    (logs, quaternion(r))
}

fn quaternion(r: Matrix) -> [f32; 4] {
    // Jacobi rotates by <= 45 degrees per step, but the accumulated
    // orientation may be near a half turn. Divide by the largest component.
    let [x, y, z] = [r[0][0], r[1][1], r[2][2]];
    let diag = [
        1. + x + y + z,
        1. + x - y - z,
        1. - x + y - z,
        1. - x - y + z,
    ];
    let mut k = 0;
    for i in 1..4 {
        if diag[i] > diag[k] {
            k = i;
        }
    }
    let [wx, wy, wz] = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let [xy, xz, yz] = [r[0][1] + r[1][0], r[0][2] + r[2][0], r[1][2] + r[2][1]];
    let d = diag[k];
    let q = match k {
        0 => [d, wx, wy, wz],
        1 => [wx, d, xy, xz],
        2 => [wy, xy, d, yz],
        _ => [wz, xz, yz, d],
    };
    let scale = 0.5_f64.copysign(q[0]) / sqrt(d);
    q.map(|v| (v * scale) as f32)
}

fn moments(g: &Gaussian3D) -> (f64, Matrix) {
    let r = quaternion_to_rotation_matrix(g.rot);
    let sigma = g.scale.map(|x| f64::from(exp_f32(x)));
    let alpha = 1.0 / (1.0 + f64::from(exp_f32(-g.opacity)));
    let mass = alpha * sigma.iter().product::<f64>();
    let cov = from_fn(|i| {
        from_fn(|j| {
            (0..3)
                .map(|k| f64::from(r[i][k]) * f64::from(r[j][k]) * sigma[k] * sigma[k])
                .sum()
        })
    });
    (mass, cov)
}

fn merge(a: &Gaussian3D, b: &Gaussian3D) -> Gaussian3D {
    let (ma, ca) = moments(a);
    let (mb, cb) = moments(b);
    let (wa, wb) = (ma / (ma + mb), mb / (ma + mb));
    let blend = |x: [f32; 3], y: [f32; 3]| {
        from_fn(|i| (wa * f64::from(x[i]) + wb * f64::from(y[i])) as f32)
    };
    let delta: [f64; 3] = from_fn(|i| f64::from(a.pos[i]) - f64::from(b.pos[i]));
    let (scale, rot) = jacobi(from_fn(|i| {
        from_fn(|j| wa * ca[i][j] + wb * cb[i][j] + wa * wb * delta[i] * delta[j])
    }));
    // logit(1 - (1-alpha_a)(1-alpha_b)) via log-sum-exp of the odds.
    let odds = [a.opacity, b.opacity, (a.opacity + b.opacity).min(f32::MAX)];
    let max = odds[0].max(odds[1]).max(odds[2]);
    let opacity = max + ln_f32(odds.iter().map(|x| exp_f32(x - max)).sum());
    let sh_rest = a.sh_rest.or(b.sh_rest).map(|_| {
        let x = a.sh_rest.unwrap_or_default();
        let y = b.sh_rest.unwrap_or_default();
        from_fn(|i| blend(x[i], y[i]))
    });
    Gaussian3D {
        pos: blend(a.pos, b.pos),
        scale,
        rot,
        opacity,
        sh_dc: blend(a.sh_dc, b.sh_dc),
        sh_rest,
    }
}

const K: usize = 16;

// Implicit balanced kd-tree. Each slice's median stores bounds for the whole
// slice. Index bounds also let us prune large sets of coincident centres.
#[derive(Clone, Copy)]
struct Node {
    id: u32,
    lo: [f32; 3],
    hi: [f32; 3],
    first: u32,
    last: u32,
}

fn build(nodes: &mut [Node], cloud: &[Gaussian3D]) {
    if nodes.len() <= 1 {
        return;
    }
    let mut bounds = nodes[0];
    for n in &nodes[1..] {
        for d in 0..3 {
            bounds.lo[d] = bounds.lo[d].min(n.lo[d]);
            bounds.hi[d] = bounds.hi[d].max(n.hi[d]);
        }
        bounds.first = bounds.first.min(n.id);
        bounds.last = bounds.last.max(n.id);
    }
    let axis = (0..3)
        .max_by(|&i, &j| (bounds.hi[i] - bounds.lo[i]).total_cmp(&(bounds.hi[j] - bounds.lo[j])))
        .unwrap();
    let (left, mid, right) = nodes.select_nth_unstable_by(nodes.len() / 2, |a, b| {
        cloud[a.id as usize].pos[axis]
            .total_cmp(&cloud[b.id as usize].pos[axis])
            .then(a.id.cmp(&b.id))
    });
    *mid = Node {
        id: mid.id,
        ..bounds
    };
    build(left, cloud);
    build(right, cloud);
}

// Nonnegative finite squared distances sort in IEEE bit order. Prefer closer
// input indices on spatial ties so a coincident cloud can halve in one pass.
type Neighbor = (u64, u32, u32);
const MISSING: Neighbor = (u64::MAX, u32::MAX, u32::MAX);

fn distance(a: [f32; 3], b: [f32; 3]) -> u64 {
    let d: [f64; 3] = from_fn(|i| f64::from(a[i]) - f64::from(b[i]));
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).to_bits()
}

fn lower_bound(nodes: &[Node], pos: [f32; 3], id: u32) -> Neighbor {
    if nodes.is_empty() {
        return MISSING;
    }
    let n = &nodes[nodes.len() / 2];
    let closest = from_fn(|i| pos[i].clamp(n.lo[i], n.hi[i]));
    (
        distance(pos, closest),
        id.abs_diff(id.clamp(n.first, n.last)),
        n.first,
    )
}

fn nearest(nodes: &[Node], cloud: &[Gaussian3D], id: u32, best: &mut [Neighbor; K]) {
    let pos = cloud[id as usize].pos;
    let (left, rest) = nodes.split_at(nodes.len() / 2);
    let mid = rest[0].id;
    let right = &rest[1..];
    if mid != id {
        let key = (
            distance(pos, cloud[mid as usize].pos),
            id.abs_diff(mid),
            mid,
        );
        if key < best[K - 1] {
            let at = best.partition_point(|entry| *entry < key);
            best.copy_within(at..K - 1, at + 1);
            best[at] = key;
        }
    }
    let mut children = [
        (lower_bound(left, pos, id), left),
        (lower_bound(right, pos, id), right),
    ];
    if children[1].0 < children[0].0 {
        children.swap(0, 1);
    }
    for (bound, child) in children {
        if bound < best[K - 1] {
            nearest(child, cloud, id, best);
        }
    }
}

fn edges(cloud: &[Gaussian3D]) -> Vec<(u64, u32, u32)> {
    let mut nodes: Vec<_> = cloud
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let id = i as u32;
            Node {
                id,
                lo: g.pos,
                hi: g.pos,
                first: id,
                last: id,
            }
        })
        .collect();
    build(&mut nodes, cloud);
    let mut edges = Vec::with_capacity(cloud.len() * K.min(cloud.len() - 1));
    for id in 0..cloud.len() as u32 {
        let mut best = [MISSING; K];
        nearest(&nodes, cloud, id, &mut best);
        for &(cost, _, other) in &best {
            if other == u32::MAX {
                break;
            }
            edges.push((cost, id.min(other), id.max(other)));
        }
    }
    edges.sort_unstable();
    edges
}

/// Reduce a nonempty static WSA1 cloud to exactly `target` splats. Pass the
/// result to [super::encode_atlas_with] with pruning disabled. Independent
/// passes greedily match disjoint edges of the 16-nearest-centre graph.
/// Ties use input indices. An absent SH1 band contributes zero.
///
/// Requires finite attributes and representable positive standard deviations.
/// Scratch is linear in input size (up to 16 edges of 16 bytes per splat).
pub fn merge_stage2(splats: &[Gaussian3D], target: usize) -> Result<Vec<Gaussian3D>> {
    check(
        splats.len() <= MAX_RECORDS as usize && (1..=splats.len()).contains(&target),
        "Invalid Stage II input count or target",
    )?;
    for g in splats {
        check(
            g.pos
                .iter()
                .chain(&g.rot)
                .chain(&g.sh_dc)
                .chain(g.sh_rest.iter().flatten().flatten())
                .all(|v| v.is_finite())
                && g.opacity.is_finite()
                && g.scale.iter().all(|v| (-80.0..=80.0).contains(v)),
            "Non-finite Stage II attribute or log scale outside [-80, 80]",
        )?;
    }
    let mut cloud = splats.to_vec();
    while cloud.len() > target {
        let mut remaining = cloud.len() - target;
        let mut used = vec![false; cloud.len()];
        let mut removed = vec![false; cloud.len()];
        for (_, a, b) in edges(&cloud) {
            let (a, b) = (a as usize, b as usize);
            if used[a] || used[b] {
                continue;
            }
            cloud[a] = merge(&cloud[a], &cloud[b]);
            used[a] = true;
            used[b] = true;
            removed[b] = true;
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        // Preserve the ordering of each cluster's lowest original index.
        let mut remove = removed.into_iter();
        cloud.retain(|_| !remove.next().unwrap());
    }
    Ok(cloud)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::{generate_synthetic_canopy_asset, rotation_matrix_det};

    #[test]
    fn asymmetric_pair_preserves_object_space_moments_and_sh() {
        let a = Gaussian3D {
            pos: [1., 2., -3.],
            scale: [0., ln_f32(2.), ln_f32(3.)],
            rot: [0.5; 4],
            sh_dc: [4., -4., 2.],
            sh_rest: Some([[4., 8., 12.]; 3]),
            ..Default::default()
        };
        let b = Gaussian3D {
            pos: [-3., 6., 5.],
            scale: [ln_f32(2.), ln_f32(2.), ln_f32(3.)],
            opacity: ln_f32(3.),
            ..Default::default()
        };
        // Local +X,+2Y,+3Z about a map to +Y,+2Z,+3X, respectively.
        let r = quaternion_to_rotation_matrix(a.rot);
        for (i, expected) in [[1., 3., -3.], [1., 2., -1.], [4., 2., -3.]]
            .iter()
            .enumerate()
        {
            for j in 0..3 {
                assert!((a.pos[j] + (i + 1) as f32 * r[j][i] - expected[j]).abs() < 5e-5);
            }
        }
        let m = merge(&a, &b);
        assert!(m.rot[0] >= 0.);
        assert!((rotation_matrix_det(&quaternion_to_rotation_matrix(m.rot)) - 1.).abs() < 5e-5);
        // Masses 3 and 9. Between-centre spread adds 3,3,12 to the diagonal.
        let (_, cov) = moments(&m);
        let expected = [[8.25, -3., -6.], [-3., 6.25, 6.], [-6., 6., 19.75]];
        for i in 0..3 {
            assert!((m.pos[i] - [-2., 5., 3.][i]).abs() < 1e-5);
            assert!((m.sh_dc[i] - [1., -1., 0.5][i]).abs() < 1e-5);
            assert!((m.sh_rest.unwrap()[0][i] - [1., 2., 3.][i]).abs() < 1e-5);
            for j in 0..3 {
                assert!((cov[i][j] - expected[i][j]).abs() < 5e-4, "{cov:?}");
            }
        }
        assert!((m.opacity - ln_f32(7.)).abs() < 1e-5);
    }

    #[test]
    fn kd_edges_match_exhaustive_search_with_ties() {
        let mut cloud = generate_synthetic_canopy_asset(101, 13, false);
        for g in &mut cloud[..32] {
            g.pos = [0.; 3];
        }
        let mut expected = Vec::new();
        for (i, a) in cloud.iter().enumerate() {
            let mut candidates: Vec<_> = cloud
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(j, b)| (distance(a.pos, b.pos), i.abs_diff(j), j))
                .collect();
            candidates.sort_unstable();
            for &(cost, _, j) in &candidates[..K] {
                expected.push((cost, i.min(j) as u32, i.max(j) as u32));
            }
        }
        expected.sort_unstable();
        assert_eq!(edges(&cloud), expected);
        let reduced = merge_stage2(&cloud, 9).unwrap();
        assert_eq!(reduced.len(), 9);
        assert_eq!(reduced, merge_stage2(&cloud, 9).unwrap());
    }

    #[test]
    fn degenerate_pairs_and_invalid_attributes() {
        let mut g = Gaussian3D::default();
        assert!(merge_stage2(&[], 1).is_err());
        assert!(merge_stage2(&[g], 0).is_err());
        assert!(merge_stage2(&[g], 2).is_err());
        assert_eq!(merge_stage2(&[g], 1).unwrap(), [g]);
        g.opacity = 100.;
        let out = merge_stage2(&[g; 33], 1).unwrap()[0];
        assert_eq!(out.rot, g.rot);
        assert_eq!(out.scale, g.scale);
        assert!(out.opacity.is_finite());
        g.sh_rest = Some([[f32::NAN; 3]; 3]);
        assert!(merge_stage2(&[g; 2], 1).is_err());
    }
}
