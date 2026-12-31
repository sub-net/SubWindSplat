// Portable WGSL compute shader for AtlasLC Stage 1-2 GPU batch encoding.
//
// Executes four passes over input 3D Gaussians matching CPU `prune.rs` and `sort.rs`:
//   1. `clear_cells`: zero per-cell counts and empty-neighbor boundary counts.
//   2. `voxelize_and_metrics`: coarse GxGxG voxel assignment, atomic per-cell histogram,
//      base perceptual/geometric importance score (with `[-80, 80]` logit clamp matching
//      CPU `math.rs`), and quantized spherical rank keys `(r_q14, theta_q14, phi_q14)`.
//   3. `classify_boundary_cells`: stores exact empty 6-neighbor count `(6 - occ)` in `0..=6`
//      for every occupied cell (`bscore = (6 - occ) / 6.0`).
//   4. `apply_boundary_boost`: boosts importance by `(1.0 + silhouette_weight * bscore)`.
//   5. `compute_spherical_keys`: recomputes `(r_q14, theta_q14, phi_q14)` against the
//      post-prune retained AABB whenever pruning removes an input extremum.
// Strictly compatible with baseline `naga::Capabilities::empty()`.

struct GpuInputGaussian {
    pos_opacity: vec4<f32>,
    // xyz = log-scales; w = 3-bit position finiteness mask (bit0=X, bit1=Y, bit2=Z; 0 = all finite)
    scale_pad: vec4<f32>,
    rot_quat: vec4<f32>,
    sh_dc_pad: vec4<f32>,
};

struct GpuSplatMetrics {
    cell_id: u32,
    importance: f32,
    sph_theta_phi: u32,
    sph_r: u32,
};

struct GpuEncodeParams {
    splat_count: u32,
    grid_res: u32,
    total_cells: u32,
    dispatch_row_stride: u32,
    bbox_min: vec4<f32>,
    inv_extent: vec4<f32>,
    center_inv_radius: vec4<f32>,
    silhouette_weight: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: GpuEncodeParams;
@group(0) @binding(1) var<storage, read> gaussians: array<GpuInputGaussian>;
@group(0) @binding(2) var<storage, read_write> cell_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_boundary: array<u32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<GpuSplatMetrics>;

// Exact phase-aligned branchless diamond angle matching CPU `sort.rs::diamond_angle_unit`:
// strictly monotonic with `atan2(dy, dx)` over `(-pi, +pi]`, normalized to `[0.0, 1.0]`
// (`0.0` at `-pi`, `0.5` at `0`, `1.0` at `+pi`).
fn diamond_angle_unit(dy: f32, dx: f32) -> f32 {
    let denom = abs(dx) + abs(dy);
    if (denom <= 1e-20) {
        return 0.5;
    }
    let d = 1.0 - dx / denom;
    let signed_d = select(-d, d, dy >= 0.0);
    return clamp(signed_d * 0.25 + 0.5, 0.0, 1.0);
}

fn decode_fin_mask(mask_f: f32) -> u32 {
    let raw = u32(mask_f);
    // Preserve backward compatibility for callers setting `scale_pad.w = 0.0` (meaning all finite).
    return select(raw, 7u, raw == 0u);
}

fn pack_spherical_keys(pos: vec3<f32>, fin_mask: u32) -> vec2<u32> {
    let c = params.center_inv_radius.xyz;
    let dx = select(0.0, pos.x - c.x, (fin_mask & 1u) != 0u);
    let dy = select(0.0, pos.y - c.y, (fin_mask & 2u) != 0u);
    let dz = select(0.0, pos.z - c.z, (fin_mask & 4u) != 0u);
    let r2 = dx * dx + dy * dy + dz * dz;
    let has_r = r2 > 1e-24;
    let inv_r = select(0.0, inverseSqrt(r2), has_r);
    let r = select(0.0, r2 * inv_r, has_r);
    let neg_cos_theta = select(0.0, clamp(-(dz * inv_r), -1.0, 1.0), has_r);

    // Match CPU `sort.rs::pack_spherical_key` quantization (`center_inv_radius.w = 16383.0 / max_r`).
    let r_q = u32(clamp(r * params.center_inv_radius.w + 0.5, 0.0, 16383.0)) & 0x3fffu;
    let theta_q = u32(clamp((neg_cos_theta * 0.5 + 0.5) * 16383.0 + 0.5, 0.0, 16383.0)) & 0x3fffu;
    let phi_q = u32(clamp(diamond_angle_unit(dy, dx) * 16383.0 + 0.5, 0.0, 16383.0)) & 0x3fffu;
    return vec2<u32>((theta_q << 14u) | phi_q, r_q);
}

@compute @workgroup_size(256)
fn clear_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c < params.total_cells) {
        atomicStore(&cell_counts[c], 0u);
        cell_boundary[c] = 0u;
    }
}

@compute @workgroup_size(256)
fn voxelize_and_metrics(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_row_stride + gid.x;
    if (i >= params.splat_count) {
        return;
    }

    let g = gaussians[i];
    let pos = g.pos_opacity.xyz;
    let logit_op = g.pos_opacity.w;
    let log_s = g.scale_pad.xyz;
    let fin_mask = decode_fin_mask(g.scale_pad.w);

    let gf = f32(params.grid_res);
    let max_g = params.grid_res - 1u;
    let norm = clamp((pos - params.bbox_min.xyz) * params.inv_extent.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let gx = select(0u, min(u32(norm.x * gf), max_g), (fin_mask & 1u) != 0u);
    let gy = select(0u, min(u32(norm.y * gf), max_g), (fin_mask & 2u) != 0u);
    let gz = select(0u, min(u32(norm.z * gf), max_g), (fin_mask & 4u) != 0u);
    let cell_id = (gz * params.grid_res + gy) * params.grid_res + gx;

    atomicAdd(&cell_counts[cell_id], 1u);

    // Match CPU `math.rs::fast_sigmoid_f32` `[-80, 80]` bounds so extreme negative logits
    // (`-30` vs `-21`) preserve exact relative ordering.
    var alpha: f32 = 0.0;
    if (logit_op >= 80.0) {
        alpha = 1.0;
    } else if (logit_op > -80.0) {
        alpha = 1.0 / (1.0 + exp(-logit_op));
    }
    let mean_log_s = clamp((log_s.x + log_s.y + log_s.z) * (1.0 / 3.0), -20.0, 10.0);
    let base_imp = alpha * exp(mean_log_s);

    let sph = pack_spherical_keys(pos, fin_mask);
    metrics[i] = GpuSplatMetrics(cell_id, base_imp, sph.x, sph.y);
}

@compute @workgroup_size(256)
fn classify_boundary_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.total_cells) {
        return;
    }
    if (atomicLoad(&cell_counts[c]) == 0u) {
        cell_boundary[c] = 0u;
        return;
    }

    let g = params.grid_res;
    let g2 = g * g;
    let gz = c / g2;
    let rem = c - gz * g2;
    let gy = rem / g;
    let gx = rem - gy * g;

    var occ: u32 = 0u;
    if (gx > 0u && atomicLoad(&cell_counts[c - 1u]) != 0u) { occ = occ + 1u; }
    if (gx + 1u < g && atomicLoad(&cell_counts[c + 1u]) != 0u) { occ = occ + 1u; }
    if (gy > 0u && atomicLoad(&cell_counts[c - g]) != 0u) { occ = occ + 1u; }
    if (gy + 1u < g && atomicLoad(&cell_counts[c + g]) != 0u) { occ = occ + 1u; }
    if (gz > 0u && atomicLoad(&cell_counts[c - g2]) != 0u) { occ = occ + 1u; }
    if (gz + 1u < g && atomicLoad(&cell_counts[c + g2]) != 0u) { occ = occ + 1u; }

    // Store exact empty 6-neighbor count `(6 - occ)` in `0..=6` so `bscore = (6 - occ) / 6.0`.
    cell_boundary[c] = 6u - occ;
}

@compute @workgroup_size(256)
fn apply_boundary_boost(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_row_stride + gid.x;
    if (i >= params.splat_count) {
        return;
    }
    let m = metrics[i];
    let empty_neighbors = cell_boundary[m.cell_id];
    if (empty_neighbors != 0u) {
        let bscore = f32(empty_neighbors) * (1.0 / 6.0);
        metrics[i].importance = m.importance * (1.0 + params.silhouette_weight * bscore);
    }
}

@compute @workgroup_size(256)
fn compute_spherical_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_row_stride + gid.x;
    if (i >= params.splat_count) {
        return;
    }
    let g = gaussians[i];
    let fin_mask = decode_fin_mask(g.scale_pad.w);
    let sph = pack_spherical_keys(g.pos_opacity.xyz, fin_mask);
    metrics[i].sph_theta_phi = sph.x;
    metrics[i].sph_r = sph.y;
}
