use super::*;
use std::array::from_fn;
use sub_windsplat_core::atlas::evaluate_cloud_retention;

const SIDE: usize = 256;

// Orthographic SH0 diagnostic only. The same source-space box frames all
// candidates. View from +Z, +X, +Y with XY, YZ, ZX right/up axes respectively.
struct Frame {
    centre: [f64; 3],
    pixels_per_m: f64,
}

impl Frame {
    fn new(source: &[Gaussian3D]) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for g in source {
            for i in 0..3 {
                lo[i] = lo[i].min(g.pos[i] as f64);
                hi[i] = hi[i].max(g.pos[i] as f64);
            }
        }
        let extent = (0..3).map(|i| hi[i] - lo[i]).fold(0., f64::max);
        Self {
            centre: from_fn(|i| (lo[i] + hi[i]) * 0.5),
            pixels_per_m: if extent > 0. {
                0.9 * SIDE as f64 / extent
            } else {
                1.
            },
        }
    }

    fn render(&self, cloud: &[Gaussian3D]) -> Result<Vec<[f64; 3]>> {
        let mut images = vec![[0.; 3]; 3 * SIDE * SIDE];
        let mut order: Vec<_> = cloud.iter().collect();
        for (u, image) in images.chunks_exact_mut(SIDE * SIDE).enumerate() {
            let (v, depth) = ((u + 1) % 3, (u + 2) % 3);
            // Back to front over black. Pixel rows run down, so evaluate
            // vertical offsets in the opposite direction in object space.
            order.sort_by(|a, b| a.pos[depth].total_cmp(&b.pos[depth]));
            for g in &order {
                let r = quaternion_to_rotation_matrix(g.rot);
                let sigma = g.scale.map(|x| (x as f64).exp() * self.pixels_per_m);
                let cov = |i: usize, j: usize| -> f64 {
                    (0..3)
                        .map(|k| r[i][k] as f64 * r[j][k] as f64 * sigma[k] * sigma[k])
                        .sum()
                };
                let (a, b, c) = (cov(u, u) + 0.3, cov(u, v), cov(v, v) + 0.3);
                let det = a * c - b * b;
                if !det.is_finite() || det <= 0. {
                    return Err(err("Degenerate projected covariance"));
                }
                let half = (SIDE as f64 - 1.) * 0.5;
                let x = half + (g.pos[u] as f64 - self.centre[u]) * self.pixels_per_m;
                let y = half - (g.pos[v] as f64 - self.centre[v]) * self.pixels_per_m;
                let span = |centre: f64, var: f64| {
                    let radius = 3. * var.sqrt();
                    let start = (centre - radius).ceil() as usize;
                    let end = ((centre + radius).floor() + 1.) as usize;
                    start..end.min(SIDE)
                };
                let alpha = 1. / (1. + (-g.opacity as f64).exp());
                let rgb = g
                    .sh_dc
                    .map(|dc| (0.5 + 0.28209479177387814 * dc as f64).clamp(0., 1.));
                for j in span(y, c) {
                    let dy = y - j as f64;
                    for i in span(x, a) {
                        let dx = i as f64 - x;
                        let q = (c * dx * dx - 2. * b * dx * dy + a * dy * dy) / det;
                        if q > 9. {
                            continue;
                        }
                        let w = alpha * (-0.5 * q).exp();
                        for (dst, src) in image[j * SIDE + i].iter_mut().zip(rgb) {
                            *dst += w * (src - *dst);
                        }
                    }
                }
            }
        }
        Ok(images)
    }
}

pub(crate) fn run(args: &[OsString]) -> Result<()> {
    if args.len() != 3 {
        return Err(err("Usage: sub-windsplat atlas-merge-bench IN.ply"));
    }
    let (source, _) = read_ply_gaussians(Path::new(&args[2]))?;
    if source.is_empty()
        || source.iter().any(|g| {
            !g.pos
                .iter()
                .chain(&g.rot)
                .chain(&g.sh_dc)
                .all(|x| x.is_finite())
                || !g.opacity.is_finite()
                || g.scale.iter().any(|s| !(-80.0..=80.0).contains(s))
        })
    {
        return Err(err("Invalid SH0 benchmark cloud"));
    }
    let frame = Frame::new(&source);
    let reference = frame.render(&source)?;
    println!(
        "source={} splats={}",
        Path::new(&args[2]).display(),
        source.len()
    );
    println!("rho method kept PSNR_dB boundary total WSA1_bytes encode_ms");
    for ratio in [0.10, 0.20, 0.50] {
        let opts = AtlasOptions {
            retention_ratio: ratio,
            ..Default::default()
        };
        let mut baseline_count = 0;
        for method in ["local", "merge"] {
            let start = Instant::now();
            let (bytes, _) = if method == "local" {
                encode_atlas(&source, &opts)?
            } else {
                pack_merged(&source, &opts)?
            };
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let decoded = decode_atlas(&bytes)?.splats;
            if method == "local" {
                baseline_count = decoded.len();
            }
            if decoded.len() != baseline_count {
                return Err(err("Mismatched WSA1 budgets"));
            }
            let (kept, total) = evaluate_cloud_retention(&source, &decoded, opts.grid_resolution);
            let image = frame.render(&decoded)?;
            let mse = image
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                / (3 * image.len()) as f64;
            let psnr = -10. * mse.log10();
            println!(
                "{ratio:.2} {method} {} {psnr:.3} {kept} {total} {} {ms:.2}",
                decoded.len(),
                bytes.len()
            );
        }
    }
    Ok(())
}

#[test]
fn orthographic_views_preserve_axis_order_and_screen_up() {
    let frame = Frame {
        centre: [0.; 3],
        pixels_per_m: 1.,
    };
    let landmark = Gaussian3D {
        pos: [2.5, -4.5, 8.5],
        ..Default::default()
    };
    let images = frame.render(&[landmark]).unwrap();
    for (view, (x, y)) in images
        .chunks_exact(SIDE * SIDE)
        .zip([(130, 132), (123, 119), (136, 125)])
    {
        let peak = view
            .iter()
            .enumerate()
            .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .unwrap();
        assert_eq!(peak.0, y * SIDE + x);
        assert_eq!(peak.1, [0.25; 3].as_ref());
    }
}
