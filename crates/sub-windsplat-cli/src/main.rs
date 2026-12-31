use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use sub_windsplat_core::{
    accelerate, encode, parallel, track, tree, Decoder, Drawing, Error, FastStats, FileSource,
    FrameDecoder, Options, Result, Stats, Timing, TrackOptions, TrackStats, TreeOptions,
    TreeStats, WriteSeekSink, ZstdCodec, MAX_RECORDS,
};

const HELP: &str = "\
SubWindSplat 0.9.3  |  lossless animated splats (WSP2-WSP6) & AtlasLC 3DGS atlases (WSA1)
sub-windsplat pack OUT.wsp [options] FRAME...
sub-windsplat pack OUT.wsp [options] --timeline SHOT.tsv
sub-windsplat track IN.wsp OUT.wsp [--cut TICK ...] [--level N] [--tight] [--parallel]
sub-windsplat tree IN.wsp OUT.wsp [--level N] [--tight] [--parallel]
sub-windsplat accelerate IN.wsp OUT.wsp [--level N] [--tight] [--no-growth] [--parallel]
sub-windsplat info [--decoder zstd|ruzstd] IN.wsp
sub-windsplat verify [--decoder zstd|ruzstd] IN.wsp
sub-windsplat bench [--decoder zstd|ruzstd] IN.wsp
sub-windsplat extract [--decoder zstd|ruzstd] IN.wsp TICK OUT
sub-windsplat unpack [--decoder zstd|ruzstd] IN.wsp NEW_DIR
sub-windsplat compare IN.wsp LEVEL [--whole] [--temporal]

AtlasLC object-centric 3DGS commands (WSA1, arxiv:2607.26525):
sub-windsplat atlas-pack IN.ply OUT.wsa [atlas options]
sub-windsplat atlas-pack --synthetic N OUT.wsa [atlas options]
sub-windsplat atlas-unpack [--decoder zstd|ruzstd] [--ascii] IN.wsa OUT.ply
sub-windsplat atlas-info [--planes] IN.wsa
sub-windsplat atlas-verify [--decoder zstd|ruzstd] IN.wsa
sub-windsplat atlas-merge-bench IN.ply
sub-windsplat atlas-bench [--count N] [--seed S] [--retention R] [--codec zstd|rans|raw] [--level N] [--compact-rot] [--sh1] [--assert-gates]

Progressive LOD streaming commands (WSAP, inspired by arxiv:2609.18624):
sub-windsplat atlas-pack-lod IN.ply OUT.wsap [--layers F0,F1,...] [atlas options]
sub-windsplat atlas-pack-lod --synthetic N OUT.wsap [--layers F0,F1,...] [atlas options]
sub-windsplat atlas-unpack-lod [--decoder zstd|ruzstd] [--max-layer K] [--ascii] IN.wsap OUT.ply
sub-windsplat atlas-info-lod IN.wsap
sub-windsplat atlas-verify-lod [--decoder zstd|ruzstd] IN.wsap

Options before the first frame (pack):
  --stride 32|16   bytes per record, default 32
  --fps N[/D]      ticks per second, default 24
  --grid W H       registration size, default 1920 1080
  --group N        max drawings per keyframe, 1 to 64
  --level N        Zstd effort, 1 to 19
  --tight          retry chosen packets at Zstd levels 19 and 22
  --plan           optimize reference groups (--lattice, --group 1..4)
  --lattice        WSP3, two-layer prediction (requires --stride 16)
  --motion         test 32 pixel motion blocks on registered input
  --parallel       use rayon multi-threaded encoding (bit-exact with 1T)
  --               end of options
Options for accelerate:
  --no-growth      reject an accelerated stream larger than its WSP5 input
Options for atlas-pack / atlas-pack-lod / atlas-bench:
  --synthetic N        generate N synthetic object-centric 3DGS Gaussians (pack/pack-lod)
  --count N            synthetic Gaussian count, default 100000 (atlas-bench)
  --iters K            timed median iterations, default 3 (atlas-bench)
  --seed S             deterministic RNG seed for synthetic generation, default 1
  --layers F0,F1,...   comma-separated layer fractions (1..=8), default 0.15,0.35,0.50 (pack-lod)
  --grid G             Stage 1 coarse voxel grid resolution 4..=64, default 32
  --retention R        Stage 1 retention ratio in (0, 1], default 0.5
  --target N           Stage 1 explicit target splat budget (overrides --retention)
  --no-prune           disable Stage 1 pruning (--retention 1.0)
  --silhouette-weight W  exterior boundary cell boost weight, default 2.0
  --min-boundary N     minimum splats retained per occupied boundary cell, default 1
  --pos-bits B         position quantization bit depth 12..=16, default 16
  --compact-rot        use compact 24-bit smallest-three quaternion planes
  --sh1                include degree-1 spherical harmonic planes
  --predictor P        2D predictor: auto|raw|left|med|paeth, default auto
  --codec C            plane codec: zstd|rans|raw, default zstd
  --level N            Zstd compression level 1..=19, default 6
  --merge-stage2       experimental camera-free merging instead of pruning (atlas-pack only)
  --assert-gates       fail if any AtlasLC quality/ratio/speed gate misses (atlas-bench)
Timeline rows: tick hold cut lens0 lens1 lens2 lens3 path (relative to timeline).
";

fn err(msg: impl Into<String>) -> Error {
    Error::Message(msg.into())
}

fn arg_str(arg: &OsStr) -> Result<&str> {
    arg.to_str()
        .ok_or_else(|| err("Expected valid UTF-8 option or numeric argument"))
}

fn parse_u32(s: &str) -> Result<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err("Expected unsigned integer"));
    }
    s.parse::<u32>()
        .map_err(|_| err("Integer exceeds 32 bits"))
}

fn fresh(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        _ => Err(err(format!("Choose a new output: {}", path.display()))),
    }
}

struct Input {
    when: Timing,
    cut: bool,
    file: PathBuf,
}

fn load_drawing(x: &Input, stride: u32) -> Result<Drawing> {
    let data = fs::read(&x.file)
        .map_err(|_| err(format!("Invalid or missing frame: {}", x.file.display())))?;
    let max_bytes = stride as usize * MAX_RECORDS as usize;
    if data.is_empty() || data.len() > max_bytes || data.len() % stride as usize != 0 {
        return Err(err(format!(
            "Invalid or missing frame: {}",
            x.file.display()
        )));
    }
    Ok(Drawing {
        timing: x.when,
        records: data,
        cut: x.cut,
    })
}

fn output_file<F>(path: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&mut File) -> Result<()>,
{
    fresh(path)?;
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".partial");
    let tmp_dir = PathBuf::from(tmp);
    fs::create_dir(&tmp_dir).map_err(|_| err("Busy or stale .partial directory"))?;
    let scratch = tmp_dir.join("stream");
    let res = (|| -> Result<()> {
        let mut f = File::create(&scratch)?;
        write_fn(&mut f)?;
        f.flush()?;
        drop(f);
        fs::hard_link(&scratch, path)?;
        Ok(())
    })();
    let _ = fs::remove_file(&scratch);
    let _ = fs::remove_dir(&tmp_dir);
    res
}

fn save_file(path: &Path, data: &[u8]) -> Result<()> {
    fresh(path)?;
    let mut f = File::create(path)?;
    f.write_all(data)?;
    f.flush()?;
    Ok(())
}

fn duration_seconds<D: FrameDecoder>(d: &Decoder<FileSource, D>) -> f64 {
    let ix = d.index();
    let o = d.options();
    let ticks =
        u64::from(ix.last().unwrap().timing.frame) + u64::from(ix.last().unwrap().timing.hold)
            - u64::from(ix.first().unwrap().timing.frame);
    (ticks as f64) * f64::from(o.fps_den) / f64::from(o.fps_num)
}

fn cmd_pack(args: &[OsString]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Use sub-windsplat --help"));
    }
    let out_path = PathBuf::from(&args[2]);
    let mut o = Options::default();
    let mut parallel_mode = false;
    let mut files: Vec<Input> = Vec::new();
    let mut i = 3usize;
    let next_os = |i: &mut usize| -> Result<&OsStr> {
        if *i >= args.len() {
            return Err(err("Missing option argument"));
        }
        let s = args[*i].as_os_str();
        *i += 1;
        Ok(s)
    };
    let next_arg = |i: &mut usize| -> Result<&str> { arg_str(next_os(i)?) };

    while i < args.len() && args[i].to_str().is_some_and(|s| s.starts_with("--")) {
        let flag = next_arg(&mut i)?;
        if flag == "--" {
            break;
        }
        match flag {
            "--stride" => o.stride = parse_u32(next_arg(&mut i)?)?,
            "--grid" => {
                o.width = parse_u32(next_arg(&mut i)?)?;
                o.height = parse_u32(next_arg(&mut i)?)?;
            }
            "--fps" => {
                let s = next_arg(&mut i)?;
                if let Some((a, b)) = s.split_once('/') {
                    o.fps_num = parse_u32(a)?;
                    o.fps_den = parse_u32(b)?;
                } else {
                    o.fps_num = parse_u32(s)?;
                    o.fps_den = 1;
                }
            }
            "--level" => o.level = parse_u32(next_arg(&mut i)?)? as i32,
            "--group" => o.group = parse_u32(next_arg(&mut i)?)?,
            "--tight" => o.tight = true,
            "--plan" => o.plan = true,
            "--lattice" => o.lattice = true,
            "--motion" => o.motion = true,
            "--parallel" => parallel_mode = true,
            "--timeline" => {
                let path = PathBuf::from(next_os(&mut i)?);
                if i != args.len() {
                    return Err(err("Timeline must replace frame arguments"));
                }
                let file = File::open(&path).map_err(|_| err("Missing timeline"))?;
                let reader = BufReader::new(file);
                let parent = path.parent().unwrap_or_else(|| Path::new(""));
                for line in reader.lines() {
                    let line = line?;
                    let line = line.trim_end_matches('\r');
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let mut parts = line.split_whitespace();
                    let start = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let hold = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let cut_s = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let cut = match cut_s {
                        "0" => false,
                        "1" => true,
                        _ => return Err(err("Invalid timeline row")),
                    };
                    let mut lens = [0.0f32; 4];
                    for slot in &mut lens {
                        let ls = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                        *slot = ls
                            .parse::<f32>()
                            .map_err(|_| err("Invalid timeline row"))?;
                    }
                    // Remaining substring is the path (may contain spaces).
                    let name_idx = line
                        .split_whitespace()
                        .take(7)
                        .fold(0usize, |acc, tok| {
                            let rest = &line[acc..];
                            let pos = rest.find(tok).unwrap();
                            acc + pos + tok.len()
                        });
                    let name = line[name_idx..].trim_start();
                    if name.is_empty() {
                        return Err(err("Invalid timeline row"));
                    }
                    files.push(Input {
                        when: Timing {
                            frame: parse_u32(start)?,
                            hold: parse_u32(hold)?,
                            lens,
                        },
                        cut,
                        file: parent.join(name),
                    });
                }
            }
            _ => return Err(err(format!("Unknown option {flag}"))),
        }
    }

    while i < args.len() {
        let idx = files.len() as u32;
        files.push(Input {
            when: Timing {
                frame: idx,
                hold: 1,
                lens: [0.0; 4],
            },
            cut: false,
            file: PathBuf::from(&args[i]),
        });
        i += 1;
    }
    if files.is_empty() {
        return Err(err("Supply at least one frame"));
    }

    let mut stats = Stats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            stats = parallel::encode_parallel(&mut sink, &o, files.len() as u32, |k| {
                load_drawing(&files[k as usize], o.stride)
            })?;
        } else {
            stats = encode(f, &o, files.len() as u32, |k| {
                load_drawing(&files[k as usize], o.stride)
            })?;
        }
        Ok(())
    })?;

    println!(
        "{} drawings, {} keys, {} registered, {} records\n{} raw bytes, {} {} {} stream bytes",
        files.len(),
        stats.keys,
        stats.spatial,
        stats.records,
        stats.uncompressed,
        stats.intra,
        if o.tight {
            "intra bytes before sweep,"
        } else {
            "intra bytes,"
        },
        stats.encoded
    );
    Ok(())
}

fn cmd_track(args: &[OsString]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TrackOptions::default();
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match arg_str(&args[i])? {
            "--tight" => opt.tight = true,
            "--parallel" => parallel_mode = true,
            "--cut" if i + 1 < args.len() => {
                i += 1;
                opt.cuts.push(parse_u32(arg_str(&args[i])?)?);
            }
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(arg_str(&args[i])?)? as i32;
            }
            flag => return Err(err(format!("Bad tracking option {flag}"))),
        }
        i += 1;
    }

    let mut t = TrackStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            t = parallel::track_parallel(
                &mut sink,
                source,
                z_dec,
                &opt,
                None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
            )?;
        } else {
            t = track(f, &in_path, &opt)?;
        }
        Ok(())
    })?;

    println!(
        "{} links, {} continuations past two drawings, {} longest track\n{} input bytes, {} with contexts, {} with retiling, {} with fresh pairs, {} with persistent tracks",
        t.links, t.continued, t.longest, t.input, t.control, t.unlinked, t.pairwise, t.output
    );
    Ok(())
}

fn cmd_tree(args: &[OsString]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and a new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TreeOptions::default();
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match arg_str(&args[i])? {
            "--tight" => opt.tight = true,
            "--parallel" => parallel_mode = true,
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(arg_str(&args[i])?)? as i32;
            }
            flag => return Err(err(format!("Bad tree option {flag}"))),
        }
        i += 1;
    }

    let mut s = TreeStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            s = parallel::tree_parallel(&mut sink, source, z_dec, &opt)?;
        } else {
            s = tree(f, &in_path, &opt)?;
        }
        Ok(())
    })?;

    println!(
        "{} input, {} spatial, {} temporal, {} final bytes\n{} tree packets of {} tested, {} key trees used, {} detail packets\n{} split and {} merge candidates, {} duplicate sites",
        s.input,
        s.spatial,
        s.temporal,
        s.output,
        s.trees,
        s.tested,
        s.referenced,
        s.detail,
        s.splits,
        s.merges,
        s.duplicates
    );
    Ok(())
}

fn cmd_accelerate(args: &[OsString]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and a new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TreeOptions::default();
    let mut no_growth = false;
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match arg_str(&args[i])? {
            "--tight" => opt.tight = true,
            "--no-growth" => no_growth = true,
            "--parallel" => parallel_mode = true,
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(arg_str(&args[i])?)? as i32;
            }
            flag => return Err(err(format!("Bad accelerate option {flag}"))),
        }
        i += 1;
    }

    let mut s = FastStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            s = parallel::accelerate_parallel(&mut sink, source, z_dec, &opt)?;
        } else {
            s = accelerate(f, &in_path, &opt)?;
        }
        if no_growth && s.output > s.input {
            return Err(err(format!(
                "Accelerated stream would grow by {} bytes. Keep the WSP5 stream or try --tight.",
                s.output - s.input
            )));
        }
        Ok(())
    })?;

    println!(
        "{} input, {} final bytes, {} fast packets of {} tested",
        s.input, s.output, s.accelerated, s.tested
    );
    Ok(())
}

fn run_bench<D: FrameDecoder>(d: &mut Decoder<FileSource, D>) -> Result<()> {
    let n = d.index().len();
    let mut ids: Vec<usize> = (0..n).collect();
    for pass in 0..2 {
        let mut ms = Vec::with_capacity(n * 3);
        let mut state = 7u64;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        for _ in 0..3 {
            if pass == 1 {
                for i in (1..ids.len()).rev() {
                    let j = (next_u64() % (i + 1) as u64) as usize;
                    ids.swap(i, j);
                }
            }
            for &i in &ids {
                let t = Instant::now();
                d.decode(i)?;
                ms.push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "{} ms per drawing, median {:.3} p95 {:.3} max {:.3}",
            if pass == 1 { "shuffled" } else { "sequential" },
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100],
            ms[ms.len() - 1]
        );
        if pass == 0 {
            let elapsed: f64 = ms.iter().sum::<f64>() / 3.0;
            if elapsed > 0.0 {
                println!(
                    "{:.3} ms per sequential pass, {:.2}x timeline speed (decode only, includes holds in timeline)",
                    elapsed,
                    1000.0 * duration_seconds(d) / elapsed
                );
            }
        }
    }
    Ok(())
}

fn run_info<D: FrameDecoder>(d: &Decoder<FileSource, D>, path: &Path) -> Result<()> {
    let ix = d.index();
    let o = d.options();
    let mut bytes = 0u64;
    let mut keys = 0u32;
    let mut spatial = 0u32;
    let mut fast = 0u32;
    let mut largest = 0u32;
    for (i, e) in ix.iter().enumerate() {
        bytes += u64::from(o.stride) * u64::from(e.count);
        keys += u32::from(e.key as usize == i);
        spatial += u32::from(e.spatial);
        fast += u32::from((e.coding & 32) != 0);
        largest = largest.max(e.count);
    }
    let file_size = fs::metadata(path)?.len();
    let dur = duration_seconds(d);
    println!(
        "WSP{} | {} drawings, {} keys, {} registered | ticks [{}, {}) at {}/{} fps\nstride {}, grid {} x {}, group {}, raw {} bytes, stream {} bytes\n{:.3} seconds, {:.2} MB/min at this mix, largest page {} bytes, {} interleaved tree packets",
        d.version(),
        ix.len(),
        keys,
        spatial,
        ix.first().unwrap().timing.frame,
        ix.last().unwrap().timing.frame + ix.last().unwrap().timing.hold,
        o.fps_num,
        o.fps_den,
        o.stride,
        o.width,
        o.height,
        o.group,
        bytes,
        file_size,
        dur,
        (file_size as f64) * 60.0 / (1e6 * dur),
        u64::from(largest) * u64::from(o.stride),
        fast
    );
    Ok(())
}

fn run_verify<D: FrameDecoder>(d: &mut Decoder<FileSource, D>) -> Result<()> {
    let n = d.index().len();
    for i in 0..n {
        d.decode(i)?;
    }
    println!("Verified {n} drawings and their checksums");
    Ok(())
}

fn run_unpack<D: FrameDecoder>(d: &mut Decoder<FileSource, D>, dir: &Path) -> Result<()> {
    fs::create_dir(dir).map_err(|_| err("Use a new output directory"))?;
    let mut timeline = File::create(dir.join("timeline.tsv"))?;
    let n = d.index().len();
    let stride = d.options().stride;
    for i in 0..n {
        let name = format!(
            "{:07}{}",
            i,
            if stride == 32 { ".splat" } else { ".raw" }
        );
        let data = d.decode(i)?;
        save_file(&dir.join(&name), data)?;
        let e = d.index()[i];
        write!(
            timeline,
            "{}\t{}\t{}",
            e.timing.frame,
            e.timing.hold,
            u8::from(i == e.key as usize)
        )?;
        for f in e.timing.lens {
            write!(timeline, "\t{f}")?;
        }
        writeln!(timeline, "\t{name}")?;
    }
    timeline.flush()?;
    Ok(())
}

fn cmd_compare(args: &[OsString]) -> Result<()> {
    if args.len() < 4 || args.len() > 6 {
        return Err(err("Usage: sub-windsplat compare FILE.wsp LEVEL [--whole] [--temporal]"));
    }
    let path = PathBuf::from(&args[2]);
    let level: i32 = arg_str(&args[3])?
        .parse()
        .map_err(|_| err("Supply a supported positive Zstandard level"))?;
    if level < 1 || level > zstd_safe::max_c_level() {
        return Err(err("Supply a supported positive Zstandard level"));
    }
    let mut whole = false;
    let mut temporal = false;
    for flag in &args[4..] {
        match arg_str(flag)? {
            "--whole" if !whole => whole = true,
            "--temporal" if !temporal => temporal = true,
            _ => return Err(err("Usage: sub-windsplat compare FILE.wsp LEVEL [--whole] [--temporal]")),
        }
    }

    let mut decoder = Decoder::open(&path)?;
    let stride = decoder.options().stride as usize;
    let n = decoder.index().len();
    let raw: u64 = decoder
        .index()
        .iter()
        .map(|e| u64::from(e.count) * stride as u64)
        .sum();
    if whole && raw > 256 * 1024 * 1024 {
        return Err(err(
            "Over 256 MiB of records. Omit --whole for bounded memory.",
        ));
    }
    let wsp_bytes = fs::metadata(&path)?.len();
    println!(
        "WSP{}   {} drawings   stride {}   Zstd {}   level {}\nraw_bytes {}\nwsp_bytes {}",
        decoder.version(),
        n,
        stride,
        ZstdCodec::version_string(),
        level,
        raw,
        wsp_bytes
    );

    let mut cctx = zstd_safe::CCtx::create();
    let mut dctx = zstd_safe::DCtx::create();
    let mut compressed = Vec::new();
    let mut restored = Vec::new();

    let mut round_trip = |bytes: &[u8]| -> Result<(u64, Vec<u8>)> {
        let bound = zstd_safe::compress_bound(bytes.len());
        if compressed.len() < bound {
            compressed.resize(bound, 0);
        }
        let cn = cctx
            .compress(&mut compressed[..bound], bytes, level)
            .map_err(|_| err("Zstd compress failed"))?;
        restored.resize(bytes.len(), 0);
        let dn = dctx
            .decompress(&mut restored, &compressed[..cn])
            .map_err(|_| err("Zstd decompress failed"))?;
        if dn != bytes.len() || restored != bytes {
            return Err(err("Zstd round trip failed"));
        }
        Ok((cn as u64, restored.clone()))
    };

    let shuffle = |src: &[u8], diff: bool| -> Vec<u8> {
        let mut dst = vec![0u8; src.len()];
        let count = src.len() / stride;
        for b in 0..stride {
            let mut prev = 0u8;
            for j in 0..count {
                let x = src[j * stride + b];
                dst[b * count + j] = x.wrapping_sub(prev);
                if diff {
                    prev = x;
                }
            }
        }
        dst
    };

    let verify_unshuffle = |data: &[u8], diff: bool, src: &[u8]| -> Result<()> {
        let count = src.len() / stride;
        for b in 0..stride {
            let mut prev = 0u8;
            for j in 0..count {
                let x = data[b * count + j].wrapping_add(prev);
                if src[j * stride + b] != x {
                    return Err(err("Shuffle round trip failed"));
                }
                if diff {
                    prev = x;
                }
            }
        }
        Ok(())
    };

    let mut independent = [0u64; 3];
    let mut joined = if whole {
        Vec::with_capacity(raw as usize)
    } else {
        Vec::new()
    };
    let mut anchor = Vec::new();
    let mut key_idx = 0usize;
    let mut t_totals = [0u64; 2];
    let mut t_best = 0u64;
    let mut t_indep = 0u64;
    let mut t_deltas = 0u32;
    let mut t_selected = 0u32;

    for i in 0..n {
        let src = decoder.decode(i)?.to_vec();
        let ref_key = decoder.index()[i].key as usize;
        let mut direct = [0u64; 3];
        direct[0] = round_trip(&src)?.0;
        for (k, slot) in direct.iter_mut().enumerate().skip(1) {
            let sh = shuffle(&src, k == 2);
            let (cost, dec) = round_trip(&sh)?;
            verify_unshuffle(&dec, k == 2, &src)?;
            *slot = cost;
        }
        for k in 0..3 {
            independent[k] += direct[k];
        }
        if temporal {
            let plain = direct[0].min(direct[1]).min(direct[2]);
            t_indep += plain;
            if ref_key == i {
                key_idx = i;
                anchor = src.clone();
                t_totals[0] += direct[1];
                t_totals[1] += direct[1];
                t_best += plain;
            } else {
                if key_idx != ref_key || anchor.is_empty() {
                    return Err(err("Unexpected temporal reference"));
                }
                t_deltas += 1;
                let mut winner = plain;
                let shared = src.len().min(anchor.len());
                let count = src.len() / stride;
                for (mode, tot) in t_totals.iter_mut().enumerate() {
                    let mut res = src.clone();
                    for j in 0..shared {
                        res[j] = if mode == 1 {
                            src[j] ^ anchor[j]
                        } else {
                            src[j].wrapping_sub(anchor[j])
                        };
                    }
                    let (cost, dec) = round_trip(&shuffle(&res, false))?;
                    for j in 0..src.len() {
                        let v = dec[(j % stride) * count + (j / stride)];
                        let base = if j < shared { anchor[j] } else { 0 };
                        let exact = if mode == 1 {
                            v ^ base
                        } else {
                            v.wrapping_add(base)
                        };
                        if exact != src[j] {
                            return Err(err("Temporal round trip failed"));
                        }
                    }
                    *tot += cost;
                    winner = winner.min(cost);
                }
                if winner < plain {
                    t_selected += 1;
                }
                t_best += winner;
            }
        }
        if whole {
            joined.extend_from_slice(&src);
        }
    }

    let names = ["zstd", "shuffle_zstd", "delta_shuffle_zstd"];
    for k in 0..3 {
        println!("{}_per_drawing {}", names[k], independent[k]);
    }
    if whole {
        let mut contiguous = [0u64; 3];
        contiguous[0] = round_trip(&joined)?.0;
        for (k, slot) in contiguous.iter_mut().enumerate().skip(1) {
            let (cost, dec) = round_trip(&shuffle(&joined, k == 2))?;
            verify_unshuffle(&dec, k == 2, &joined)?;
            *slot = cost;
        }
        for k in 0..3 {
            println!("{}_whole {}", names[k], contiguous[k]);
        }
    }
    if temporal {
        println!(
            "key_delta_shuffle_zstd {}\nkey_xor_shuffle_zstd {}\nbest_independent_per_drawing {}\nbest_including_key_per_drawing {}\npreferred_key {} of {} deltas",
            t_totals[0], t_totals[1], t_indep, t_best, t_selected, t_deltas
        );
    }
    println!("All baseline transforms round-tripped exactly.");
    Ok(())
}

fn strip_decoder_flag(args: &[OsString]) -> Result<(bool, Vec<OsString>)> {
    let mut use_ruzstd = false;
    let mut rest = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--decoder" {
            if i + 1 >= args.len() {
                return Err(err("Missing --decoder value (zstd|ruzstd)"));
            }
            match arg_str(&args[i + 1])? {
                "zstd" => use_ruzstd = false,
                "ruzstd" => use_ruzstd = true,
                other => return Err(err(format!("Unknown decoder: {other}"))),
            }
            i += 2;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((use_ruzstd, rest))
}

fn run() -> Result<()> {
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    if raw_args.len() == 1 || raw_args[1] == "--help" || raw_args[1] == "-h" {
        print!("{HELP}");
        return Ok(());
    }

    let subcmd = arg_str(&raw_args[1])?;
    match subcmd {
        "atlas-pack" => return atlas_cli::cmd_atlas_pack(&raw_args),
        "atlas-unpack" => return atlas_cli::cmd_atlas_unpack(&raw_args),
        "atlas-info" => return atlas_cli::cmd_atlas_info(&raw_args),
        "atlas-verify" => return atlas_cli::cmd_atlas_verify(&raw_args),
        "atlas-merge-bench" => return atlas_cli::merge_bench::run(&raw_args),
        "atlas-bench" => return atlas_cli::cmd_atlas_bench(&raw_args),
        "atlas-pack-lod" => return atlas_cli::cmd_atlas_pack_lod(&raw_args),
        "atlas-unpack-lod" => return atlas_cli::cmd_atlas_unpack_lod(&raw_args),
        "atlas-info-lod" => return atlas_cli::cmd_atlas_info_lod(&raw_args),
        "atlas-verify-lod" => return atlas_cli::cmd_atlas_verify_lod(&raw_args),
        _ => {}
    }

    if raw_args.len() < 3 {
        return Err(err("Use sub-windsplat --help"));
    }

    match subcmd {
        "pack" => return cmd_pack(&raw_args),
        "track" => return cmd_track(&raw_args),
        "tree" => return cmd_tree(&raw_args),
        "accelerate" => return cmd_accelerate(&raw_args),
        "compare" => return cmd_compare(&raw_args),
        _ => {}
    }

    let (use_ruzstd, args) = strip_decoder_flag(&raw_args)?;
    if args.len() < 2 {
        return Err(err("Use sub-windsplat --help"));
    }
    let cmd = arg_str(&args[1])?;

    if cmd == "extract" && args.len() == 5 {
        let tick = parse_u32(arg_str(&args[3])?)?;
        let out_path = Path::new(&args[4]);
        if use_ruzstd {
            let mut d = Decoder::open_ruzstd(&args[2])?;
            let idx = d.find(tick)?;
            save_file(out_path, d.decode(idx)?)?;
        } else {
            let mut d = Decoder::open(&args[2])?;
            let idx = d.find(tick)?;
            save_file(out_path, d.decode(idx)?)?;
        }
        return Ok(());
    }

    if cmd == "unpack" && args.len() == 4 {
        let dir = Path::new(&args[3]);
        if use_ruzstd {
            let mut d = Decoder::open_ruzstd(&args[2])?;
            run_unpack(&mut d, dir)?;
        } else {
            let mut d = Decoder::open(&args[2])?;
            run_unpack(&mut d, dir)?;
        }
        return Ok(());
    }

    if args.len() != 3 {
        return Err(err("Check arguments with sub-windsplat --help"));
    }

    match cmd {
        "info" => {
            if use_ruzstd {
                let d = Decoder::open_ruzstd(&args[2])?;
                run_info(&d, Path::new(&args[2]))
            } else {
                let d = Decoder::open(&args[2])?;
                run_info(&d, Path::new(&args[2]))
            }
        }
        "verify" => {
            if use_ruzstd {
                let mut d = Decoder::open_ruzstd(&args[2])?;
                run_verify(&mut d)
            } else {
                let mut d = Decoder::open(&args[2])?;
                run_verify(&mut d)
            }
        }
        "bench" => {
            if use_ruzstd {
                let mut d = Decoder::open_ruzstd(&args[2])?;
                run_bench(&mut d)
            } else {
                let mut d = Decoder::open(&args[2])?;
                run_bench(&mut d)
            }
        }
        _ => Err(err("Use sub-windsplat --help")),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("sub-windsplat: {e}");
        std::process::exit(1);
    }
}

mod atlas_cli {
    use std::ffi::OsString;
    use std::fs::{self, File};
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use sub_windsplat_core::atlas::{
        active_simd_backend, decode_atlas, decode_atlas_no_zstd, decode_atlas_planes,
        decode_atlas_planes_ruzstd, decode_atlas_raw_planes, decode_atlas_raw_planes_ruzstd,
        decode_atlas_ruzstd, encode_atlas, encode_atlas_no_zstd, encode_progressive_atlas,
        evaluate_boundary_retention, extract_progressive_layer, generate_synthetic_canopy_asset,
        inspect_atlas, pack_indexed_atlas, prune_global_top_k_opacity, prune_local_competition,
        quaternion_dot_abs, quaternion_to_rotation_matrix, read_progressive_header,
        rotation_matrix_det, spherical_sort_2d_indexed, AtlasOptions, AtlasPredictor, Gaussian3D,
        PlaneCodec, ProgressiveAtlasOptions, ProgressiveStreamDecoder,
        RAW_3DGS_PLY_BYTES_PER_SPLAT, RAW_SH0_BYTES_PER_SPLAT, RAW_SH1_BYTES_PER_SPLAT,
    };
    use sub_windsplat_core::{Result, MAX_RECORDS};

    use super::{arg_str, err, output_file, parse_u32};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PlyFormat {
        BinaryLittleEndian,
        Ascii,
    }

    #[derive(Clone, Copy)]
    enum PlyScalar {
        I8,
        U8,
        I16,
        U16,
        I32,
        U32,
        F32,
        F64,
    }

    impl PlyScalar {
        fn parse(s: &str) -> Result<Self> {
            match s {
                "char" | "int8" => Ok(Self::I8),
                "uchar" | "uint8" => Ok(Self::U8),
                "short" | "int16" => Ok(Self::I16),
                "ushort" | "uint16" => Ok(Self::U16),
                "int" | "int32" => Ok(Self::I32),
                "uint" | "uint32" => Ok(Self::U32),
                "float" | "float32" => Ok(Self::F32),
                "double" | "float64" => Ok(Self::F64),
                _ => Err(err(format!("Unsupported PLY property type: {s}"))),
            }
        }

        fn byte_size(self) -> usize {
            match self {
                Self::I8 | Self::U8 => 1,
                Self::I16 | Self::U16 => 2,
                Self::I32 | Self::U32 | Self::F32 => 4,
                Self::F64 => 8,
            }
        }

        fn read_le_f32(self, bytes: &[u8]) -> f32 {
            match self {
                Self::I8 => (bytes[0] as i8) as f32,
                Self::U8 => bytes[0] as f32,
                Self::I16 => i16::from_le_bytes([bytes[0], bytes[1]]) as f32,
                Self::U16 => u16::from_le_bytes([bytes[0], bytes[1]]) as f32,
                Self::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
                Self::U32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
                Self::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                Self::F64 => f64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ]) as f32,
            }
        }
        fn read_le_usize(self, bytes: &[u8]) -> Result<usize> {
            let val: i64 = match self {
                Self::I8 => i64::from(bytes[0] as i8),
                Self::U8 => i64::from(bytes[0]),
                Self::I16 => i64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
                Self::U16 => i64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                Self::I32 => i64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                Self::U32 => i64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
                Self::F32 | Self::F64 => {
                    return Err(err("PLY list count property must be an integer type"))
                }
            };
            if val < 0 {
                return Err(err("Negative PLY list count"));
            }
            usize::try_from(val).map_err(|_| err("PLY list count overflows usize"))
        }
    }

    #[derive(Clone, Copy)]
    enum PlyPropSpec {
        Scalar(PlyScalar),
        List {
            count_ty: PlyScalar,
            item_ty: PlyScalar,
        },
    }

    struct PlyPreElement {
        count: usize,
        props: Vec<PlyPropSpec>,
    }

    #[derive(Clone, Copy)]
    enum PlyField {
        Pos(usize),
        Scale(usize),
        Rot(usize),
        Opacity,
        ShDc(usize),
        /// `(basis_idx 0..3, rgb_channel 0..3)` mapped from standard channel-major `f_rest_*`.
        ShRest(usize, usize),
        Ignore,
    }

    fn classify_ply_property(name: &str, sh_channel_stride: usize) -> PlyField {
        match name {
            "x" => PlyField::Pos(0),
            "y" => PlyField::Pos(1),
            "z" => PlyField::Pos(2),
            "scale_0" => PlyField::Scale(0),
            "scale_1" => PlyField::Scale(1),
            "scale_2" => PlyField::Scale(2),
            "rot_0" => PlyField::Rot(0),
            "rot_1" => PlyField::Rot(1),
            "rot_2" => PlyField::Rot(2),
            "rot_3" => PlyField::Rot(3),
            "opacity" => PlyField::Opacity,
            "f_dc_0" => PlyField::ShDc(0),
            "f_dc_1" => PlyField::ShDc(1),
            "f_dc_2" => PlyField::ShDc(2),
            _ => {
                if sh_channel_stride >= 3 {
                    if let Some(rest) = name.strip_prefix("f_rest_") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            let ch = idx / sh_channel_stride;
                            let basis = idx % sh_channel_stride;
                            if ch < 3 && basis < 3 {
                                return PlyField::ShRest(basis, ch);
                            }
                        }
                    }
                }
                PlyField::Ignore
            }
        }
    }

    fn parse_ply_gaussians(data: &[u8]) -> Result<Vec<Gaussian3D>> {
        // Find `end_header\n` (or `\r\n`) cleanly in raw bytes so binary payload starts right after.
        let mut pos = 0usize;
        let mut format: Option<PlyFormat> = None;
        let mut vertex_count: Option<usize> = None;
        let mut saw_vertex = false;
        let mut in_vertex = false;
        let mut pre_elements: Vec<PlyPreElement> = Vec::new();
        let mut raw_vertex_props: Vec<(PlyScalar, String)> = Vec::new();
        let mut f_rest_count = 0usize;
        let mut max_f_rest_idx: Option<usize> = None;
        let mut saw_end = false;

        let mut line_idx = 0usize;
        while pos < data.len() {
            let rel_nl = data[pos..].iter().position(|&b| b == b'\n');
            let line_end = match rel_nl {
                Some(off) => pos + off,
                None => data.len(),
            };
            let line_bytes = &data[pos..line_end];
            pos = if rel_nl.is_some() {
                line_end + 1
            } else {
                data.len()
            };
            let line = std::str::from_utf8(line_bytes)
                .map_err(|_| err("Invalid UTF-8 in PLY header"))?
                .trim_end_matches('\r')
                .trim();

            if line_idx == 0 {
                if line != "ply" {
                    return Err(err("Not a PLY file (missing 'ply' magic line)"));
                }
                line_idx += 1;
                continue;
            }
            line_idx += 1;

            if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
                continue;
            }
            if line == "end_header" {
                saw_end = true;
                break;
            }
            let tokens: Vec<&str> = line.split_whitespace().collect();
            match tokens.as_slice() {
                ["format", "binary_little_endian", _] => {
                    format = Some(PlyFormat::BinaryLittleEndian);
                }
                ["format", "ascii", _] => {
                    format = Some(PlyFormat::Ascii);
                }
                ["format", other, ..] => {
                    return Err(err(format!("Unsupported PLY format: {other}")));
                }
                ["element", "vertex", count_str] => {
                    if saw_vertex {
                        return Err(err("Duplicate PLY element vertex"));
                    }
                    let n: usize = count_str
                        .parse()
                        .map_err(|_| err("Invalid PLY vertex count"))?;
                    vertex_count = Some(n);
                    saw_vertex = true;
                    in_vertex = true;
                }
                ["element", _other, count_str] => {
                    in_vertex = false;
                    if !saw_vertex {
                        let cnt: usize = count_str
                            .parse()
                            .map_err(|_| err("Invalid PLY element count"))?;
                        pre_elements.push(PlyPreElement {
                            count: cnt,
                            props: Vec::new(),
                        });
                    }
                }
                ["property", "list", ..] if in_vertex => {
                    return Err(err("PLY list properties on vertex element are unsupported"));
                }
                ["property", "list", count_ty, item_ty, _name] if !saw_vertex => {
                    let elem = pre_elements
                        .last_mut()
                        .ok_or_else(|| err("PLY property before any element declaration"))?;
                    elem.props.push(PlyPropSpec::List {
                        count_ty: PlyScalar::parse(count_ty)?,
                        item_ty: PlyScalar::parse(item_ty)?,
                    });
                }
                ["property", ty, name] if in_vertex => {
                    let scalar = PlyScalar::parse(ty)?;
                    if let Some(rest) = name.strip_prefix("f_rest_") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            f_rest_count += 1;
                            max_f_rest_idx = Some(max_f_rest_idx.map_or(idx, |m| m.max(idx)));
                        }
                    }
                    raw_vertex_props.push((scalar, (*name).to_string()));
                }
                ["property", ty, _name] if !saw_vertex => {
                    let elem = pre_elements
                        .last_mut()
                        .ok_or_else(|| err("PLY property before any element declaration"))?;
                    elem.props.push(PlyPropSpec::Scalar(PlyScalar::parse(ty)?));
                }
                _ => {}
            }
        }

        if !saw_end {
            return Err(err("Truncated PLY header (missing end_header)"));
        }
        let fmt = format.ok_or_else(|| err("Missing PLY format line"))?;
        let n = vertex_count.ok_or_else(|| err("Missing PLY element vertex"))?;
        if n == 0 {
            return Err(err("PLY vertex count is 0"));
        }
        if n > MAX_RECORDS as usize {
            return Err(err(format!(
                "PLY vertex count {n} exceeds MAX_RECORDS ({MAX_RECORDS})"
            )));
        }
        if raw_vertex_props.is_empty() {
            return Err(err("PLY vertex element declares no properties"));
        }

        // Standard 3DGS PLY stores `f_rest_*` in channel-major order:
        // R[0..K], G[0..K], B[0..K] where K = n_rest / 3 (e.g. 45 -> 15, 24 -> 8, 9 -> 3).
        let n_rest = match max_f_rest_idx {
            Some(m) => m
                .checked_add(1)
                .ok_or_else(|| err("PLY f_rest property index overflow"))?
                .max(f_rest_count),
            None => 0,
        };
        let sh_channel_stride = if n_rest >= 9 && n_rest.is_multiple_of(3) {
            n_rest / 3
        } else {
            0
        };

        let mut has_pos = [false; 3];
        let mut has_any_sh1 = false;
        let mut props: Vec<(PlyScalar, PlyField)> = Vec::with_capacity(raw_vertex_props.len());
        for (scalar, name) in &raw_vertex_props {
            let field = classify_ply_property(name, sh_channel_stride);
            match field {
                PlyField::Pos(a) => has_pos[a] = true,
                PlyField::ShRest(_, _) => has_any_sh1 = true,
                _ => {}
            }
            props.push((*scalar, field));
        }
        if !has_pos[0] || !has_pos[1] || !has_pos[2] {
            return Err(err(
                "PLY vertex element is missing required x, y, or z position property",
            ));
        }

        let mut out = Vec::with_capacity(n);
        match fmt {
            PlyFormat::BinaryLittleEndian => {
                // Skip any elements declared before `element vertex`.
                let mut payload = &data[pos..];
                for pre in &pre_elements {
                    if pre.count == 0 {
                        continue;
                    }
                    let all_scalar = pre
                        .props
                        .iter()
                        .all(|p| matches!(p, PlyPropSpec::Scalar(_)));
                    if all_scalar {
                        let elem_stride: usize = pre
                            .props
                            .iter()
                            .map(|p| match p {
                                PlyPropSpec::Scalar(s) => s.byte_size(),
                                PlyPropSpec::List { .. } => 0,
                            })
                            .sum();
                        let skip = pre
                            .count
                            .checked_mul(elem_stride)
                            .ok_or_else(|| err("Pre-vertex PLY element byte size overflow"))?;
                        if payload.len() < skip {
                            return Err(err("Truncated binary PLY before vertex element"));
                        }
                        payload = &payload[skip..];
                    } else {
                        let mut cursor = 0usize;
                        for _ in 0..pre.count {
                            for prop in &pre.props {
                                match *prop {
                                    PlyPropSpec::Scalar(s) => {
                                        let sz = s.byte_size();
                                        cursor = cursor
                                            .checked_add(sz)
                                            .ok_or_else(|| err("PLY offset overflow"))?;
                                        if cursor > payload.len() {
                                            return Err(err(
                                                "Truncated binary PLY before vertex element",
                                            ));
                                        }
                                    }
                                    PlyPropSpec::List { count_ty, item_ty } => {
                                        let csz = count_ty.byte_size();
                                        if cursor + csz > payload.len() {
                                            return Err(err(
                                                "Truncated binary PLY list before vertex element",
                                            ));
                                        }
                                        let list_len =
                                            count_ty.read_le_usize(&payload[cursor..cursor + csz])?;
                                        cursor += csz;
                                        let list_bytes = list_len
                                            .checked_mul(item_ty.byte_size())
                                            .ok_or_else(|| err("PLY list byte length overflow"))?;
                                        cursor = cursor
                                            .checked_add(list_bytes)
                                            .ok_or_else(|| err("PLY offset overflow"))?;
                                        if cursor > payload.len() {
                                            return Err(err(
                                                "Truncated binary PLY list before vertex element",
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        payload = &payload[cursor..];
                    }
                }

                let stride: usize = props.iter().map(|(s, _)| s.byte_size()).sum();
                let needed = n
                    .checked_mul(stride)
                    .ok_or_else(|| err("PLY payload byte length overflow"))?;
                if payload.len() < needed {
                    return Err(err(format!(
                        "Truncated binary PLY payload: expected {needed} bytes, got {}",
                        payload.len()
                    )));
                }
                let all_f32 = props.iter().all(|(s, _)| matches!(s, PlyScalar::F32));
                if all_f32 {
                    // Fast path for standard all-f32 binary 3DGS PLY: precompute fixed byte
                    // offsets so ignored properties (normals, higher SH bands) incur zero work.
                    let mut pos_off = [None; 3];
                    let mut scale_off = [None; 3];
                    let mut rot_off = [None; 4];
                    let mut opacity_off = None;
                    let mut sh_dc_off = [None; 3];
                    let mut sh_rest_off = [[None; 3]; 3];
                    let mut off = 0usize;
                    for &(_, field) in &props {
                        match field {
                            PlyField::Pos(a) => pos_off[a] = Some(off),
                            PlyField::Scale(a) => scale_off[a] = Some(off),
                            PlyField::Rot(a) => rot_off[a] = Some(off),
                            PlyField::Opacity => opacity_off = Some(off),
                            PlyField::ShDc(a) => sh_dc_off[a] = Some(off),
                            PlyField::ShRest(basis, ch) => sh_rest_off[basis][ch] = Some(off),
                            PlyField::Ignore => {}
                        }
                        off += 4;
                    }
                    #[inline]
                    fn read_f32_opt(row: &[u8], off: Option<usize>, default: f32) -> f32 {
                        match off {
                            Some(o) => f32::from_le_bytes([
                                row[o],
                                row[o + 1],
                                row[o + 2],
                                row[o + 3],
                            ]),
                            None => default,
                        }
                    }
                    for row in payload[..needed].chunks_exact(stride) {
                        let sh_rest = if has_any_sh1 {
                            Some([
                                [
                                    read_f32_opt(row, sh_rest_off[0][0], 0.0),
                                    read_f32_opt(row, sh_rest_off[0][1], 0.0),
                                    read_f32_opt(row, sh_rest_off[0][2], 0.0),
                                ],
                                [
                                    read_f32_opt(row, sh_rest_off[1][0], 0.0),
                                    read_f32_opt(row, sh_rest_off[1][1], 0.0),
                                    read_f32_opt(row, sh_rest_off[1][2], 0.0),
                                ],
                                [
                                    read_f32_opt(row, sh_rest_off[2][0], 0.0),
                                    read_f32_opt(row, sh_rest_off[2][1], 0.0),
                                    read_f32_opt(row, sh_rest_off[2][2], 0.0),
                                ],
                            ])
                        } else {
                            None
                        };
                        out.push(Gaussian3D {
                            pos: [
                                read_f32_opt(row, pos_off[0], 0.0),
                                read_f32_opt(row, pos_off[1], 0.0),
                                read_f32_opt(row, pos_off[2], 0.0),
                            ],
                            scale: [
                                read_f32_opt(row, scale_off[0], -4.0),
                                read_f32_opt(row, scale_off[1], -4.0),
                                read_f32_opt(row, scale_off[2], -4.0),
                            ],
                            rot: [
                                read_f32_opt(row, rot_off[0], 1.0),
                                read_f32_opt(row, rot_off[1], 0.0),
                                read_f32_opt(row, rot_off[2], 0.0),
                                read_f32_opt(row, rot_off[3], 0.0),
                            ],
                            opacity: read_f32_opt(row, opacity_off, 0.0),
                            sh_dc: [
                                read_f32_opt(row, sh_dc_off[0], 0.0),
                                read_f32_opt(row, sh_dc_off[1], 0.0),
                                read_f32_opt(row, sh_dc_off[2], 0.0),
                            ],
                            sh_rest,
                        });
                    }
                } else {
                    for row in payload[..needed].chunks_exact(stride) {
                        let mut g = Gaussian3D::default();
                        let mut sh_rest = [[0.0f32; 3]; 3];
                        let mut off = 0usize;
                        for &(scalar, field) in &props {
                            let sz = scalar.byte_size();
                            let val = scalar.read_le_f32(&row[off..off + sz]);
                            off += sz;
                            match field {
                                PlyField::Pos(a) => g.pos[a] = val,
                                PlyField::Scale(a) => g.scale[a] = val,
                                PlyField::Rot(a) => g.rot[a] = val,
                                PlyField::Opacity => g.opacity = val,
                                PlyField::ShDc(a) => g.sh_dc[a] = val,
                                PlyField::ShRest(basis, ch) => sh_rest[basis][ch] = val,
                                PlyField::Ignore => {}
                            }
                        }
                        if has_any_sh1 {
                            g.sh_rest = Some(sh_rest);
                        }
                        out.push(g);
                    }
                }
            }
            PlyFormat::Ascii => {
                let body = std::str::from_utf8(&data[pos..])
                    .map_err(|_| err("Invalid UTF-8 in ASCII PLY body"))?;
                let mut skip_lines: usize = pre_elements
                    .iter()
                    .try_fold(0usize, |acc, e| acc.checked_add(e.count))
                    .ok_or_else(|| err("Pre-vertex PLY element count overflow"))?;
                for line in body.lines() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    if skip_lines > 0 {
                        skip_lines -= 1;
                        continue;
                    }
                    if out.len() >= n {
                        break;
                    }
                    let mut tokens = line.split_whitespace();
                    let mut g = Gaussian3D::default();
                    let mut sh_rest = [[0.0f32; 3]; 3];
                    for &(_, field) in &props {
                        let tok = tokens
                            .next()
                            .ok_or_else(|| err("Truncated ASCII PLY vertex row"))?;
                        let val = tok
                            .parse::<f32>()
                            .map_err(|_| err(format!("Invalid ASCII PLY float: {tok}")))?;
                        match field {
                            PlyField::Pos(a) => g.pos[a] = val,
                            PlyField::Scale(a) => g.scale[a] = val,
                            PlyField::Rot(a) => g.rot[a] = val,
                            PlyField::Opacity => g.opacity = val,
                            PlyField::ShDc(a) => g.sh_dc[a] = val,
                            PlyField::ShRest(basis, ch) => sh_rest[basis][ch] = val,
                            PlyField::Ignore => {}
                        }
                    }
                    if has_any_sh1 {
                        g.sh_rest = Some(sh_rest);
                    }
                    out.push(g);
                }
                if skip_lines > 0 {
                    return Err(err("Truncated ASCII PLY before vertex element"));
                }
                if out.len() != n {
                    return Err(err(format!(
                        "Truncated ASCII PLY: expected {n} vertices, parsed {}",
                        out.len()
                    )));
                }
            }
        }
        Ok(out)
    }

    fn read_ply_gaussians(path: &Path) -> Result<(Vec<Gaussian3D>, usize)> {
        let data = fs::read(path)
            .map_err(|_| err(format!("Cannot read PLY file: {}", path.display())))?;
        let file_len = data.len();
        let splats = parse_ply_gaussians(&data)?;
        Ok((splats, file_len))
    }

    fn write_ply_gaussians_to<W: Write>(
        writer: W,
        splats: &[Gaussian3D],
        has_sh1: bool,
        ascii: bool,
    ) -> Result<()> {
        let mut w = BufWriter::with_capacity(256 * 1024, writer);
        writeln!(w, "ply")?;
        if ascii {
            writeln!(w, "format ascii 1.0")?;
        } else {
            writeln!(w, "format binary_little_endian 1.0")?;
        }
        writeln!(w, "element vertex {}", splats.len())?;
        for name in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] {
            writeln!(w, "property float {name}")?;
        }
        if has_sh1 {
            for k in 0..9 {
                writeln!(w, "property float f_rest_{k}")?;
            }
        }
        for name in [
            "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ] {
            writeln!(w, "property float {name}")?;
        }
        writeln!(w, "end_header")?;

        if ascii {
            for s in splats {
                write!(
                    w,
                    "{} {} {} {} {} {}",
                    s.pos[0], s.pos[1], s.pos[2], s.sh_dc[0], s.sh_dc[1], s.sh_dc[2]
                )?;
                if has_sh1 {
                    // Standard 3DGS PLY channel-major layout: R[0..3], G[0..3], B[0..3].
                    let sh = s.sh_rest.unwrap_or([[0.0; 3]; 3]);
                    for ch in 0..3 {
                        write!(w, " {} {} {}", sh[0][ch], sh[1][ch], sh[2][ch])?;
                    }
                }
                writeln!(
                    w,
                    " {} {} {} {} {} {} {} {}",
                    s.opacity,
                    s.scale[0],
                    s.scale[1],
                    s.scale[2],
                    s.rot[0],
                    s.rot[1],
                    s.rot[2],
                    s.rot[3]
                )?;
            }
        } else {
            const BATCH: usize = 1024;
            let row_bytes = if has_sh1 { 92 } else { 56 };
            let mut buf = Vec::with_capacity(BATCH * row_bytes);
            for chunk in splats.chunks(BATCH) {
                buf.clear();
                for s in chunk {
                    for &v in &s.pos {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &s.sh_dc {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    if has_sh1 {
                        // Standard 3DGS PLY channel-major layout: R[0..3], G[0..3], B[0..3].
                        let sh = s.sh_rest.unwrap_or([[0.0; 3]; 3]);
                        for ch in 0..3 {
                            for row in &sh {
                                buf.extend_from_slice(&row[ch].to_le_bytes());
                            }
                        }
                    }
                    buf.extend_from_slice(&s.opacity.to_le_bytes());
                    for &v in &s.scale {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    for &v in &s.rot {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                w.write_all(&buf)?;
            }
        }
        w.flush()?;
        Ok(())
    }

    fn write_ply_gaussians(
        file: &mut File,
        splats: &[Gaussian3D],
        has_sh1: bool,
        ascii: bool,
    ) -> Result<()> {
        write_ply_gaussians_to(file, splats, has_sh1, ascii)
    }

    fn parse_f32(s: &str, name: &str) -> Result<f32> {
        let v = s
            .parse::<f32>()
            .map_err(|_| err(format!("Invalid float for {name}: {s}")))?;
        if !v.is_finite() {
            return Err(err(format!("Non-finite float for {name}: {s}")));
        }
        Ok(v)
    }

    fn parse_u64(s: &str, name: &str) -> Result<u64> {
        s.parse::<u64>()
            .map_err(|_| err(format!("Invalid unsigned integer for {name}: {s}")))
    }

    fn parse_codec(s: &str) -> Result<PlaneCodec> {
        match s {
            "zstd" => Ok(PlaneCodec::Zstd),
            "rans" => Ok(PlaneCodec::Rans),
            "raw" => Ok(PlaneCodec::Raw),
            _ => Err(err(format!("Unknown atlas plane codec: {s} (use zstd|rans|raw)"))),
        }
    }

    fn parse_predictor(s: &str) -> Result<Option<AtlasPredictor>> {
        match s {
            "auto" => Ok(None),
            "raw" => Ok(Some(AtlasPredictor::Raw)),
            "left" => Ok(Some(AtlasPredictor::LeftDelta)),
            "med" => Ok(Some(AtlasPredictor::Med2d)),
            "paeth" => Ok(Some(AtlasPredictor::Paeth2d)),
            _ => Err(err(format!(
                "Unknown atlas predictor: {s} (use auto|raw|left|med|paeth)"
            ))),
        }
    }

    fn codec_name(c: PlaneCodec) -> &'static str {
        match c {
            PlaneCodec::Raw => "raw",
            PlaneCodec::Zstd => "zstd",
            PlaneCodec::Rans => "rans",
        }
    }

    pub(super) mod merge_bench {
        include!("merge_bench.rs");
    }

    fn pack_merged(
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<(Vec<u8>, sub_windsplat_core::atlas::AtlasInfo)> {
        use sub_windsplat_core::atlas::{
            evaluate_cloud_retention, merge_stage2, prune::target_count, spherical_sort_2d,
        };
        if !(opts.retention_ratio > 0.0 && opts.retention_ratio <= 1.0) {
            return Err(err("Invalid retention ratio"));
        }
        let merged = merge_stage2(splats, target_count(splats.len(), opts))?;
        let layout = spherical_sort_2d(&merged);
        let (bytes, mut info) = pack_indexed_atlas(
            &merged, &layout.order, layout.width, layout.height, opts,
        )?;
        info.input_splat_count = splats.len() as u32;
        (info.boundary_cells_retained, info.boundary_cells_total) =
            evaluate_cloud_retention(splats, &merged, opts.grid_resolution);
        Ok((bytes, info))
    }

    pub fn cmd_atlas_pack(args: &[OsString]) -> Result<()> {
        let mut merge = false;
        let mut opts = AtlasOptions::default();
        let mut synthetic_count: Option<usize> = None;
        let mut seed: u64 = 1;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;

        while i < args.len() {
            match args[i].to_str() {
                Some("--merge-stage2") => merge = true,
                Some("--synthetic") if i + 1 < args.len() => {
                    i += 1;
                    synthetic_count = Some(parse_u32(arg_str(&args[i])?)? as usize);
                }
                Some("--seed") if i + 1 < args.len() => {
                    i += 1;
                    seed = parse_u64(arg_str(&args[i])?, "--seed")?;
                }
                Some("--grid") if i + 1 < args.len() => {
                    i += 1;
                    opts.grid_resolution = parse_u32(arg_str(&args[i])?)?;
                }
                Some("--retention" | "--keep-ratio") if i + 1 < args.len() => {
                    i += 1;
                    opts.retention_ratio = parse_f32(arg_str(&args[i])?, "--retention")?;
                }
                Some("--target") if i + 1 < args.len() => {
                    i += 1;
                    opts.target_splats = Some(parse_u32(arg_str(&args[i])?)?);
                }
                Some("--no-prune") => {
                    opts.retention_ratio = 1.0;
                    opts.target_splats = None;
                }
                Some("--silhouette-weight") if i + 1 < args.len() => {
                    i += 1;
                    opts.silhouette_weight = parse_f32(arg_str(&args[i])?, "--silhouette-weight")?;
                }
                Some("--min-boundary") if i + 1 < args.len() => {
                    i += 1;
                    opts.min_per_boundary_cell = parse_u32(arg_str(&args[i])?)?;
                }
                Some("--pos-bits") if i + 1 < args.len() => {
                    i += 1;
                    let bits = parse_u32(arg_str(&args[i])?)?;
                    if !(12..=16).contains(&bits) {
                        return Err(err("--pos-bits must be in 12..=16"));
                    }
                    opts.pos_bits = bits as u8;
                }
                Some("--compact-rot") => opts.compact_rot = true,
                Some("--sh1") => opts.include_sh1 = true,
                Some("--predictor") if i + 1 < args.len() => {
                    i += 1;
                    opts.predictor = parse_predictor(arg_str(&args[i])?)?;
                }
                Some("--codec") if i + 1 < args.len() => {
                    i += 1;
                    opts.plane_codec = parse_codec(arg_str(&args[i])?)?;
                }
                Some("--level") if i + 1 < args.len() => {
                    i += 1;
                    opts.zstd_level = parse_u32(arg_str(&args[i])?)? as i32;
                }
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-pack option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }

        let (splats, out_path, actual_input_bytes): (Vec<Gaussian3D>, PathBuf, Option<usize>) =
            match synthetic_count {
                Some(n) => {
                    if n == 0 || positional.len() != 1 {
                        return Err(err(
                            "Usage: sub-windsplat atlas-pack --synthetic N OUT.wsa [options]",
                        ));
                    }
                    (
                        generate_synthetic_canopy_asset(n, seed, opts.include_sh1),
                        positional[0].clone(),
                        None,
                    )
                }
                None => {
                    if positional.len() != 2 {
                        return Err(err(
                            "Usage: sub-windsplat atlas-pack IN.ply OUT.wsa [options]",
                        ));
                    }
                    let (loaded, file_len) = read_ply_gaussians(&positional[0])?;
                    (loaded, positional[1].clone(), Some(file_len))
                }
            };

        let t0 = Instant::now();
        let (encoded, info) = if merge {
            pack_merged(&splats, &opts)?
        } else {
            encode_atlas(&splats, &opts)?
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        output_file(&out_path, |f| {
            f.write_all(&encoded)?;
            Ok(())
        })?;

        let raw_ply = splats.len() * RAW_3DGS_PLY_BYTES_PER_SPLAT;
        let ratio_ply = (raw_ply as f64) / (encoded.len().max(1) as f64);
        let b_pct = if info.boundary_cells_total > 0 {
            100.0 * (info.boundary_cells_retained as f64) / (info.boundary_cells_total as f64)
        } else {
            100.0
        };
        println!(
            "WSA1 | {} -> {} splats | atlas {}x{} | codec {} | pos {}b | boundary {:.2}% ({}/{})",
            info.input_splat_count,
            info.kept_splat_count,
            info.header.atlas_width,
            info.header.atlas_height,
            codec_name(info.header.plane_codec()),
            info.header.pos_bits,
            b_pct,
            info.boundary_cells_retained,
            info.boundary_cells_total,
        );
        if let Some(in_bytes) = actual_input_bytes {
            let ratio_in = (in_bytes as f64) / (encoded.len().max(1) as f64);
            println!(
                "input {} bytes -> wsa1 {} bytes ({:.2}x vs input, {:.2}x vs 236B/splat PLY) in {:.2} ms",
                in_bytes,
                encoded.len(),
                ratio_in,
                ratio_ply,
                elapsed_ms
            );
        } else {
            println!(
                "raw_ply {} bytes -> wsa1 {} bytes ({:.2}x) in {:.2} ms",
                raw_ply,
                encoded.len(),
                ratio_ply,
                elapsed_ms
            );
        }
        Ok(())
    }

    pub fn cmd_atlas_unpack(args: &[OsString]) -> Result<()> {
        let mut use_ruzstd = false;
        let mut ascii = false;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;
        while i < args.len() {
            match args[i].to_str() {
                Some("--decoder") if i + 1 < args.len() => {
                    i += 1;
                    match arg_str(&args[i])? {
                        "zstd" => use_ruzstd = false,
                        "ruzstd" => use_ruzstd = true,
                        other => return Err(err(format!("Unknown decoder: {other}"))),
                    }
                }
                Some("--ascii") => ascii = true,
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-unpack option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }
        if positional.len() != 2 {
            return Err(err(
                "Usage: sub-windsplat atlas-unpack [--decoder zstd|ruzstd] [--ascii] IN.wsa OUT.ply",
            ));
        }

        let data = fs::read(&positional[0])
            .map_err(|_| err(format!("Cannot read WSA1 file: {}", positional[0].display())))?;
        let decoded = if use_ruzstd {
            decode_atlas_ruzstd(&data)?
        } else {
            decode_atlas(&data)?
        };
        let has_sh1 = decoded.header.has_sh1();
        output_file(&positional[1], |f| {
            write_ply_gaussians(f, &decoded.splats, has_sh1, ascii)
        })?;
        println!(
            "Unpacked {} splats ({}x{}, sh1={}) to {}",
            decoded.splat_count(),
            decoded.header.atlas_width,
            decoded.header.atlas_height,
            has_sh1,
            positional[1].display()
        );
        Ok(())
    }

    pub fn cmd_atlas_info(args: &[OsString]) -> Result<()> {
        let mut show_planes = false;
        let mut positional: Vec<PathBuf> = Vec::new();
        for arg in &args[2..] {
            match arg.to_str() {
                Some("--planes") => show_planes = true,
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-info option: {flag}")));
                }
                _ => positional.push(PathBuf::from(arg)),
            }
        }
        if positional.len() != 1 {
            return Err(err("Usage: sub-windsplat atlas-info [--planes] IN.wsa"));
        }
        let data = fs::read(&positional[0])
            .map_err(|_| err(format!("Cannot read WSA1 file: {}", positional[0].display())))?;
        let info = inspect_atlas(&data)?;
        let h = info.header;
        let extent = h.extent_xyz_m();
        let raw_active = (h.splat_count as usize)
            * if h.has_sh1() {
                RAW_SH1_BYTES_PER_SPLAT
            } else {
                RAW_SH0_BYTES_PER_SPLAT
            };
        let raw_ply = (h.splat_count as usize) * RAW_3DGS_PLY_BYTES_PER_SPLAT;
        println!(
            "WSA{} | {} splats | atlas {}x{} ({} px) | codec {} | pos {}b | rot {}b | sh1={} | crc32c 0x{:08x}\n\
             bbox min [{:.4}, {:.4}, {:.4}] m  max [{:.4}, {:.4}, {:.4}] m  extent [{:.4}, {:.4}, {:.4}] m\n\
             bounds log_scale [{:.3}, {:.3}]  sh [{:.3}, {:.3}]  opacity [{:.3}, {:.3}]\n\
             planes {} | uncompressed {} B | compressed {} B | file {} B ({:.2}x vs kept SH{}, {:.2}x vs kept PLY)",
            h.version,
            h.splat_count,
            h.atlas_width,
            h.atlas_height,
            h.atlas_pixels(),
            codec_name(h.plane_codec()),
            h.pos_bits,
            if h.compact_rot() { 24 } else { 32 },
            h.has_sh1(),
            h.header_crc32,
            h.pos_min_m[0],
            h.pos_min_m[1],
            h.pos_min_m[2],
            h.pos_max_m[0],
            h.pos_max_m[1],
            h.pos_max_m[2],
            extent[0],
            extent[1],
            extent[2],
            h.scale_log_min,
            h.scale_log_max,
            h.sh_min,
            h.sh_max,
            h.opacity_min,
            h.opacity_max,
            info.planes.len(),
            info.total_uncompressed_plane_bytes,
            info.total_compressed_plane_bytes,
            info.encoded_bytes,
            (raw_active as f64) / (info.encoded_bytes.max(1) as f64),
            if h.has_sh1() { 1 } else { 0 },
            (raw_ply as f64) / (info.encoded_bytes.max(1) as f64),
        );
        if show_planes {
            for p in &info.planes {
                println!(
                    "  plane {:>2} ({:?})  pred={:?}  raw={} B  comp={} B",
                    p.plane_id as u8, p.plane_id, p.predictor, p.uncompressed_len, p.compressed_len
                );
            }
        }
        Ok(())
    }

    pub fn cmd_atlas_verify(args: &[OsString]) -> Result<()> {
        let mut decoder_choice: Option<bool> = None;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;
        while i < args.len() {
            match args[i].to_str() {
                Some("--decoder") if i + 1 < args.len() => {
                    i += 1;
                    match arg_str(&args[i])? {
                        "zstd" => decoder_choice = Some(false),
                        "ruzstd" => decoder_choice = Some(true),
                        other => return Err(err(format!("Unknown decoder: {other}"))),
                    }
                }
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-verify option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }
        if positional.len() != 1 {
            return Err(err(
                "Usage: sub-windsplat atlas-verify [--decoder zstd|ruzstd] IN.wsa",
            ));
        }

        let data = fs::read(&positional[0])
            .map_err(|_| err(format!("Cannot read WSA1 file: {}", positional[0].display())))?;
        let info = inspect_atlas(&data)?;
        let decoded = match decoder_choice {
            Some(true) => {
                let planes = decode_atlas_planes_ruzstd(&data)?;
                let _ = planes.pack_gpu_splats();
                decode_atlas_ruzstd(&data)?
            }
            Some(false) => {
                let planes = decode_atlas_planes(&data)?;
                let _ = planes.pack_gpu_splats();
                decode_atlas(&data)?
            }
            None => {
                let p_z = decode_atlas_planes(&data)?;
                let p_r = decode_atlas_planes_ruzstd(&data)?;
                if p_z != p_r || p_z.pack_gpu_splats_flat() != p_r.pack_gpu_splats_flat() {
                    return Err(err("Decoded planes mismatch between zstd and ruzstd backends"));
                }
                let d_z = decode_atlas(&data)?;
                let d_r = decode_atlas_ruzstd(&data)?;
                if d_z != d_r {
                    return Err(err("Decoded splats mismatch between zstd and ruzstd backends"));
                }
                d_z
            }
        };

        if decoded.splats.len() != info.header.splat_count as usize {
            return Err(err("Decoded splat count does not match header"));
        }

        let mut max_det_err = 0.0f32;
        for (idx, g) in decoded.splats.iter().enumerate() {
            if !g.pos.iter().all(|v| v.is_finite())
                || !g.scale.iter().all(|v| v.is_finite())
                || !g.rot.iter().all(|v| v.is_finite())
                || !g.opacity.is_finite()
                || !g.sh_dc.iter().all(|v| v.is_finite())
            {
                return Err(err(format!("Non-finite attribute at splat {idx}")));
            }
            let qnorm = (g.rot[0] * g.rot[0]
                + g.rot[1] * g.rot[1]
                + g.rot[2] * g.rot[2]
                + g.rot[3] * g.rot[3])
                .sqrt();
            if (qnorm - 1.0).abs() > 1e-3 || g.rot[0] < -1e-6 {
                return Err(err(format!(
                    "Invalid canonical unit quaternion at splat {idx}: norm={qnorm}, w={}",
                    g.rot[0]
                )));
            }
            let det = rotation_matrix_det(&quaternion_to_rotation_matrix(g.rot));
            let det_err = (det - 1.0).abs();
            if det_err > max_det_err {
                max_det_err = det_err;
            }
            if det_err > 1e-3 {
                return Err(err(format!(
                    "Orientation handedness violation at splat {idx}: det(R)={det}"
                )));
            }
        }

        println!(
            "Verified WSA{} ({} splats, {}x{}, {} planes, crc32c 0x{:08x}, max |det(R)-1|={:.2e})",
            info.header.version,
            decoded.splat_count(),
            info.header.atlas_width,
            info.header.atlas_height,
            info.planes.len(),
            info.header.header_crc32,
            max_det_err
        );
        Ok(())
    }

    fn median_ms(samples: &mut [f64]) -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    fn axis_angle_quat(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let half = 0.5 * angle_rad;
        let s = half.sin() / len;
        [half.cos(), axis[0] * s, axis[1] * s, axis[2] * s]
    }

    fn verify_orientation_landmarks(compact_rot: bool, pos_bits: u8) -> Result<(f32, f32, f32)> {
        let landmarks = vec![
            Gaussian3D {
                pos: [2.5, 0.0, 0.0],
                scale: [-3.2, -4.5, -2.8],
                rot: axis_angle_quat([1.0, 0.2, -0.3], 0.65),
                opacity: 2.2,
                sh_dc: [0.9, 0.1, 0.1],
                sh_rest: None,
            },
            Gaussian3D {
                pos: [0.0, 3.1, 0.0],
                scale: [-2.1, -3.9, -4.2],
                rot: axis_angle_quat([0.0, 1.0, 0.0], 2.15),
                opacity: 1.5,
                sh_dc: [0.1, 0.85, 0.2],
                sh_rest: None,
            },
            Gaussian3D {
                pos: [0.0, 0.0, 4.4],
                scale: [-4.0, -2.5, -3.1],
                rot: axis_angle_quat([0.0, 0.0, 1.0], 2.40),
                opacity: -0.4,
                sh_dc: [0.15, 0.25, 0.92],
                sh_rest: None,
            },
            Gaussian3D {
                pos: [-1.7, 2.2, -0.9],
                scale: [-3.0, -3.0, -3.5],
                rot: axis_angle_quat([1.0, 0.0, 0.0], 2.55),
                opacity: 0.75,
                sh_dc: [0.7, 0.6, 0.2],
                sh_rest: None,
            },
        ];

        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits,
            compact_rot,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&landmarks, &opts)?;
        let decoded = decode_atlas(&encoded)?;
        let extent = decoded.header.extent_xyz_m();
        let max_extent = extent[0].max(extent[1]).max(extent[2]);
        let q_steps = ((1u32 << pos_bits) - 1) as f32;
        let pos_bound = max_extent / (q_steps - 1.0).max(1.0);
        let min_dot_req = if compact_rot { 0.99 } else { 0.999 };

        let mut max_pos_err = 0.0f32;
        let mut min_qdot = 1.0f32;
        let mut max_det_err = 0.0f32;

        for orig in &landmarks {
            let matched = decoded
                .splats
                .iter()
                .min_by(|a, b| {
                    let da = (a.pos[0] - orig.pos[0]).powi(2)
                        + (a.pos[1] - orig.pos[1]).powi(2)
                        + (a.pos[2] - orig.pos[2]).powi(2);
                    let db = (b.pos[0] - orig.pos[0]).powi(2)
                        + (b.pos[1] - orig.pos[1]).powi(2)
                        + (b.pos[2] - orig.pos[2]).powi(2);
                    da.total_cmp(&db)
                })
                .ok_or_else(|| err("Empty decoded landmark atlas"))?;

            for a in 0..3 {
                max_pos_err = max_pos_err.max((orig.pos[a] - matched.pos[a]).abs());
            }
            let qdot = quaternion_dot_abs(orig.rot, matched.rot);
            min_qdot = min_qdot.min(qdot);
            let det = rotation_matrix_det(&quaternion_to_rotation_matrix(matched.rot));
            max_det_err = max_det_err.max((det - 1.0).abs());
        }

        if max_pos_err > pos_bound {
            return Err(err(format!(
                "Landmark position error {max_pos_err:.6} m exceeds bound {pos_bound:.6} m"
            )));
        }
        if min_qdot < min_dot_req {
            return Err(err(format!(
                "Landmark quaternion |dot| {min_qdot:.6} below {min_dot_req}"
            )));
        }
        if max_det_err > 1e-3 {
            return Err(err(format!(
                "Landmark rotation det(R) deviation {max_det_err:.6} exceeds 1e-3"
            )));
        }
        Ok((max_pos_err, min_qdot, max_det_err))
    }

    pub fn cmd_atlas_bench(args: &[OsString]) -> Result<()> {
        let mut count: usize = 100_000;
        let mut seed: u64 = 1;
        let mut iters: usize = 3;
        let mut assert_gates = false;
        let mut opts = AtlasOptions::default();

        let mut i = 2usize;
        while i < args.len() {
            match arg_str(&args[i])? {
                "--count" if i + 1 < args.len() => {
                    i += 1;
                    count = parse_u32(arg_str(&args[i])?)? as usize;
                }
                "--seed" if i + 1 < args.len() => {
                    i += 1;
                    seed = parse_u64(arg_str(&args[i])?, "--seed")?;
                }
                "--iters" if i + 1 < args.len() => {
                    i += 1;
                    iters = (parse_u32(arg_str(&args[i])?)? as usize).max(1);
                }
                "--grid" if i + 1 < args.len() => {
                    i += 1;
                    opts.grid_resolution = parse_u32(arg_str(&args[i])?)?;
                }
                "--retention" | "--keep-ratio" if i + 1 < args.len() => {
                    i += 1;
                    opts.retention_ratio = parse_f32(arg_str(&args[i])?, "--retention")?;
                }
                "--target" if i + 1 < args.len() => {
                    i += 1;
                    opts.target_splats = Some(parse_u32(arg_str(&args[i])?)?);
                }
                "--no-prune" => {
                    opts.retention_ratio = 1.0;
                    opts.target_splats = None;
                }
                "--silhouette-weight" if i + 1 < args.len() => {
                    i += 1;
                    opts.silhouette_weight = parse_f32(arg_str(&args[i])?, "--silhouette-weight")?;
                }
                "--min-boundary" if i + 1 < args.len() => {
                    i += 1;
                    opts.min_per_boundary_cell = parse_u32(arg_str(&args[i])?)?;
                }
                "--pos-bits" if i + 1 < args.len() => {
                    i += 1;
                    let bits = parse_u32(arg_str(&args[i])?)?;
                    if !(12..=16).contains(&bits) {
                        return Err(err("--pos-bits must be in 12..=16"));
                    }
                    opts.pos_bits = bits as u8;
                }
                "--compact-rot" => opts.compact_rot = true,
                "--sh1" => opts.include_sh1 = true,
                "--predictor" if i + 1 < args.len() => {
                    i += 1;
                    opts.predictor = parse_predictor(arg_str(&args[i])?)?;
                }
                "--codec" if i + 1 < args.len() => {
                    i += 1;
                    opts.plane_codec = parse_codec(arg_str(&args[i])?)?;
                }
                "--level" if i + 1 < args.len() => {
                    i += 1;
                    opts.zstd_level = parse_u32(arg_str(&args[i])?)? as i32;
                }
                "--assert-gates" => assert_gates = true,
                flag => return Err(err(format!("Unknown atlas-bench option: {flag}"))),
            }
            i += 1;
        }
        if count == 0 {
            return Err(err("--count must be > 0"));
        }

        let cloud = generate_synthetic_canopy_asset(count, seed, opts.include_sh1);
        let raw_ply_bytes = count * RAW_3DGS_PLY_BYTES_PER_SPLAT;
        let raw_active_bytes = count
            * if opts.include_sh1 {
                RAW_SH1_BYTES_PER_SPLAT
            } else {
                RAW_SH0_BYTES_PER_SPLAT
            };

        // Untimed warmup pass so cold allocator, Rayon pool, and thread-local Zstd contexts do not
        // skew median timings on the first measured iteration.
        let rans_opts = AtlasOptions {
            plane_codec: PlaneCodec::Rans,
            ..opts
        };
        {
            let (warm_wsa, _) = encode_atlas(&cloud, &opts)?;
            let _ = decode_atlas(&warm_wsa)?;
            let _ = decode_atlas_ruzstd(&warm_wsa)?;
            let _ = decode_atlas_raw_planes(&warm_wsa)?;
            let _ = decode_atlas_raw_planes_ruzstd(&warm_wsa)?;
            let (warm_rans, _) = encode_atlas_no_zstd(&cloud, &rans_opts)?;
            let _ = decode_atlas_no_zstd(&warm_rans)?;
        }

        // Granular zero-copy indexed Stage 1 (prune), Stage 2 (spherical sort), and Stage 3
        // (pack/predict/compress) timing + collision-free 1-to-1 bijection verification.
        let mut prune_samples = Vec::with_capacity(iters);
        let mut sort_samples = Vec::with_capacity(iters);
        let mut map_prep_samples = Vec::with_capacity(iters);
        let mut stage3_samples = Vec::with_capacity(iters);
        let mut kept_len = 0usize;
        let mut boundary_retained = 0u32;
        let mut boundary_total = 0u32;
        let mut order_ref: Vec<usize> = Vec::new();
        let mut atlas_w = 0u32;
        let mut atlas_h = 0u32;
        for run in 0..iters {
            let t_prep = Instant::now();
            let t_prune = Instant::now();
            let pruned = prune_local_competition(&cloud, &opts);
            prune_samples.push(t_prune.elapsed().as_secs_f64() * 1000.0);

            let t_sort = Instant::now();
            let layout = spherical_sort_2d_indexed(&cloud, &pruned.kept_indices);
            sort_samples.push(t_sort.elapsed().as_secs_f64() * 1000.0);
            map_prep_samples.push(t_prep.elapsed().as_secs_f64() * 1000.0);

            if run == 0 {
                kept_len = pruned.kept_indices.len();
                boundary_retained = pruned.boundary_cells_retained;
                boundary_total = pruned.boundary_cells_total;
                atlas_w = layout.width;
                atlas_h = layout.height;

                if layout.order.len() != kept_len {
                    return Err(err("Spherical sort output length mismatch"));
                }
                let mut expected_mask = vec![false; cloud.len()];
                for &idx in &pruned.kept_indices {
                    if idx >= cloud.len() || expected_mask[idx] {
                        return Err(err("Stage 1 prune produced invalid or duplicate index"));
                    }
                    expected_mask[idx] = true;
                }
                let mut seen = vec![false; cloud.len()];
                for &idx in &layout.order {
                    if idx >= cloud.len() || !expected_mask[idx] || seen[idx] {
                        return Err(err("Spherical sort bijection collision or out-of-set index"));
                    }
                    seen[idx] = true;
                }
                order_ref = layout.order;
            }
        }
        let prune_ms = median_ms(&mut prune_samples);
        let sort_ms = median_ms(&mut sort_samples);
        let map_prep_ms = median_ms(&mut map_prep_samples);

        for _ in 0..iters {
            let t = Instant::now();
            let _ = pack_indexed_atlas(&cloud, &order_ref, atlas_w, atlas_h, &opts)?;
            stage3_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let pack_predict_compress_ms = median_ms(&mut stage3_samples);

        // Compare boundary retention against global top-k opacity baseline.
        let global_kept = prune_global_top_k_opacity(&cloud, kept_len);
        let (gk_retained, gk_total) =
            evaluate_boundary_retention(&cloud, &global_kept, opts.grid_resolution);
        let lc_boundary_pct = if boundary_total > 0 {
            100.0 * (boundary_retained as f64) / (boundary_total as f64)
        } else {
            100.0
        };
        let gk_boundary_pct = if gk_total > 0 {
            100.0 * (gk_retained as f64) / (gk_total as f64)
        } else {
            100.0
        };

        // Measure full end-to-end encode.
        let mut encode_samples = Vec::with_capacity(iters);
        let mut encoded = Vec::new();
        let mut enc_info = None;
        for run in 0..iters {
            let t = Instant::now();
            let (bytes, info) = encode_atlas(&cloud, &opts)?;
            encode_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                encoded = bytes;
                enc_info = Some(info);
            }
        }
        let total_encode_ms = median_ms(&mut encode_samples);
        let info = enc_info.unwrap();

        // Measure native decode.
        let mut native_samples = Vec::with_capacity(iters);
        let mut decoded_native = None;
        for run in 0..iters {
            let t = Instant::now();
            let dec = decode_atlas(&encoded)?;
            native_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                decoded_native = Some(dec);
            }
        }
        let native_decode_ms = median_ms(&mut native_samples);
        let decoded_native = decoded_native.unwrap();

        // Measure pure-Rust ruzstd decode and assert bit-exact parity.
        let mut ruzstd_samples = Vec::with_capacity(iters);
        let mut decoded_ruzstd = None;
        for run in 0..iters {
            let t = Instant::now();
            let dec = decode_atlas_ruzstd(&encoded)?;
            ruzstd_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                decoded_ruzstd = Some(dec);
            }
        }
        let ruzstd_decode_ms = median_ms(&mut ruzstd_samples);
        let decoded_ruzstd = decoded_ruzstd.unwrap();
        if decoded_native != decoded_ruzstd {
            return Err(err("Native vs ruzstd decode parity mismatch"));
        }

        // Measure entropy-only raw plane decode (CPU cost when 2D unpredict + unpack + dequant
        // run on GPU via sub-windsplat-wgpu).
        let mut raw_native_samples = Vec::with_capacity(iters);
        let mut raw_native_ref = None;
        for run in 0..iters {
            let t = Instant::now();
            let raw = decode_atlas_raw_planes(&encoded)?;
            raw_native_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                raw_native_ref = Some(raw);
            }
        }
        let decode_entropy_only_native_ms = median_ms(&mut raw_native_samples);
        let raw_native = raw_native_ref.unwrap();

        let mut raw_ruzstd_samples = Vec::with_capacity(iters);
        let mut raw_ruzstd_ref = None;
        for run in 0..iters {
            let t = Instant::now();
            let raw = decode_atlas_raw_planes_ruzstd(&encoded)?;
            raw_ruzstd_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                raw_ruzstd_ref = Some(raw);
            }
        }
        let decode_entropy_only_ruzstd_ms = median_ms(&mut raw_ruzstd_samples);
        let raw_ruzstd = raw_ruzstd_ref.unwrap();
        if raw_native != raw_ruzstd {
            return Err(err("Entropy-only raw plane decode native vs ruzstd parity mismatch"));
        }

        // Measure CPU GPU-splat packing (`DecodedAtlasPlanes::pack_gpu_splats_flat`).
        let decoded_planes = decode_atlas_planes(&encoded)?;
        if raw_native.unpredict_cpu()? != decoded_planes {
            return Err(err("Raw plane unpredict_cpu() mismatch vs decode_atlas_planes()"));
        }
        let mut gpu_pack_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            let packed = decoded_planes.pack_gpu_splats_flat();
            std::hint::black_box(packed.len());
            gpu_pack_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let gpu_pack_ms = median_ms(&mut gpu_pack_samples);

        // Measure pure-Rust `#![no_std]` rANS plane-codec comparison on identical asset/options.
        let mut rans_enc_samples = Vec::with_capacity(iters);
        let mut rans_encoded = Vec::new();
        for run in 0..iters {
            let t = Instant::now();
            let (bytes, _) = encode_atlas_no_zstd(&cloud, &rans_opts)?;
            rans_enc_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                rans_encoded = bytes;
            }
        }
        let rans_encode_ms = median_ms(&mut rans_enc_samples);
        let mut rans_dec_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            let dec = decode_atlas_no_zstd(&rans_encoded)?;
            if dec.splat_count() != kept_len {
                return Err(err("rANS decoded splat count mismatch"));
            }
            rans_dec_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let rans_decode_ms = median_ms(&mut rans_dec_samples);
        let rans_ratio_ply = (raw_ply_bytes as f64) / (rans_encoded.len().max(1) as f64);

        // Measure 3-layer progressive LOD (WSAP) benchmark on the identical asset.
        let lod_opts = ProgressiveAtlasOptions {
            layer_fractions: vec![0.15, 0.35, 0.50],
            base_options: opts,
        };
        {
            let (warm_wsap, _) = encode_progressive_atlas(&cloud, &lod_opts)?;
            let l0 = extract_progressive_layer(&warm_wsap, 0)?;
            let _ = decode_atlas(l0)?;
        }
        let mut wsap_enc_samples = Vec::with_capacity(iters);
        let mut wsap_bytes = Vec::new();
        let mut wsap_info_opt = None;
        for run in 0..iters {
            let t = Instant::now();
            let (bytes, pinfo) = encode_progressive_atlas(&cloud, &lod_opts)?;
            wsap_enc_samples.push(t.elapsed().as_secs_f64() * 1000.0);
            if run == 0 {
                wsap_bytes = bytes;
                wsap_info_opt = Some(pinfo);
            }
        }
        let wsap_encode_ms = median_ms(&mut wsap_enc_samples);
        let wsap_info = wsap_info_opt.unwrap();

        let mut wsap_l0_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            let l0 = extract_progressive_layer(&wsap_bytes, 0)?;
            let dec = decode_atlas(l0)?;
            std::hint::black_box(dec.splat_count());
            wsap_l0_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let wsap_l0_decode_ms = median_ms(&mut wsap_l0_samples);

        let mut wsap_stream_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            let mut stream = ProgressiveStreamDecoder::new();
            let mut total_dec = 0usize;
            for chunk in wsap_bytes.chunks(4096) {
                stream.push_bytes(chunk)?;
                while let Some((_idx, layer_wsa)) = stream.take_next_layer_bytes() {
                    total_dec += decode_atlas(&layer_wsa)?.splat_count();
                }
            }
            if !stream.is_complete() || total_dec != wsap_info.header.total_splat_count as usize {
                return Err(err("Progressive stream decode did not complete cleanly"));
            }
            wsap_stream_samples.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let wsap_stream_decode_ms = median_ms(&mut wsap_stream_samples);
        let wsap_ratio_ply = (raw_ply_bytes as f64) / (wsap_bytes.len().max(1) as f64);
        let l0_bytes = wsap_info.header.layers[0].byte_len as usize;
        let l0_byte_pct = 100.0 * (l0_bytes as f64) / (wsap_bytes.len().max(1) as f64);
        let l0_boundary_pct = if wsap_info.boundary_cells_total > 0 {
            100.0 * (wsap_info.layer0_boundary_cells_retained as f64)
                / (wsap_info.boundary_cells_total as f64)
        } else {
            100.0
        };

        // Quantization bounds on the full asset + 4-landmark asymmetric orientation check.
        let extent = decoded_native.header.extent_xyz_m();
        let max_extent = extent[0].max(extent[1]).max(extent[2]);
        let q_steps = ((1u32 << opts.pos_bits) - 1) as f32;
        let pos_bound = max_extent / (q_steps - 1.0).max(1.0);
        let mut asset_max_pos_err = 0.0f32;
        let mut asset_min_qdot = 1.0f32;
        let mut asset_max_det_err = 0.0f32;
        for (&orig_idx, dec) in order_ref.iter().zip(decoded_native.splats.iter()) {
            let orig = &cloud[orig_idx];
            for a in 0..3 {
                asset_max_pos_err = asset_max_pos_err.max((orig.pos[a] - dec.pos[a]).abs());
            }
            asset_min_qdot = asset_min_qdot.min(quaternion_dot_abs(orig.rot, dec.rot));
            let det = rotation_matrix_det(&quaternion_to_rotation_matrix(dec.rot));
            asset_max_det_err = asset_max_det_err.max((det - 1.0).abs());
        }

        let (lm_pos_err, lm_qdot, lm_det_err) =
            verify_orientation_landmarks(opts.compact_rot, opts.pos_bits)?;

        let ratio_ply = (raw_ply_bytes as f64) / (encoded.len().max(1) as f64);
        let ratio_active = (raw_active_bytes as f64) / (encoded.len().max(1) as f64);

        println!("AtlasLC WSA1 Benchmark ({count} input -> {kept_len} kept, atlas {}x{}, codec {}, pos {}b, rot {}b, sh1={}, simd_backend={})",
            info.header.atlas_width,
            info.header.atlas_height,
            codec_name(info.header.plane_codec()),
            opts.pos_bits,
            if opts.compact_rot { 24 } else { 32 },
            opts.include_sh1,
            active_simd_backend()
        );
        println!(
            "  raw_bytes              {} ({:.3} MB PLY)  [active SH{}: {} B ({:.3} MB)]",
            raw_ply_bytes,
            (raw_ply_bytes as f64) / 1e6,
            if opts.include_sh1 { 1 } else { 0 },
            raw_active_bytes,
            (raw_active_bytes as f64) / 1e6
        );
        println!(
            "  wsa1_bytes             {} ({:.3} MB)  ratio {:.2}x vs PLY ({:.2}x vs active SH{})",
            encoded.len(),
            (encoded.len() as f64) / 1e6,
            ratio_ply,
            ratio_active,
            if opts.include_sh1 { 1 } else { 0 }
        );
        println!(
            "  stages (median/{iters})      prune_ms {:.2} | sort_ms {:.2} | map_prep_ms {:.2} | pack_predict_compress_ms {:.2} | total_encode_ms {:.2}",
            prune_ms, sort_ms, map_prep_ms, pack_predict_compress_ms, total_encode_ms
        );
        println!(
            "  decode (median/{iters})      decode_native_ms {:.2} | decode_ruzstd_ms {:.2} | gpu_pack_ms {:.2}",
            native_decode_ms, ruzstd_decode_ms, gpu_pack_ms
        );
        println!(
            "  entropy_only (GPU)     decode_entropy_only_native_ms {:.2} | decode_entropy_only_ruzstd_ms {:.2}",
            decode_entropy_only_native_ms, decode_entropy_only_ruzstd_ms
        );
        println!(
            "  rans_codec             {} B ({:.3} MB, {:.2}x vs PLY) | encode_ms {:.2} | decode_no_zstd_ms {:.2}",
            rans_encoded.len(),
            (rans_encoded.len() as f64) / 1e6,
            rans_ratio_ply,
            rans_encode_ms,
            rans_decode_ms
        );
        println!(
            "  progressive_wsap       {} B ({:.3} MB, {:.2}x vs PLY) | layer0 {} B ({:.1}%, silhouette {:.2}% {}/{}) | enc_ms {:.2} | l0_dec_ms {:.2} | stream_dec_ms {:.2}",
            wsap_bytes.len(),
            (wsap_bytes.len() as f64) / 1e6,
            wsap_ratio_ply,
            l0_bytes,
            l0_byte_pct,
            l0_boundary_pct,
            wsap_info.layer0_boundary_cells_retained,
            wsap_info.boundary_cells_total,
            wsap_encode_ms,
            wsap_l0_decode_ms,
            wsap_stream_decode_ms
        );
        println!(
            "  silhouette_retention   {:.2}% ({}/{}) vs global_top_k {:.2}% ({}/{})",
            lc_boundary_pct, boundary_retained, boundary_total, gk_boundary_pct, gk_retained, gk_total
        );
        println!(
            "  quant_orientation      max_pos_err {:.6} m (bound {:.6} m) | min_|qdot| {:.6} | max_|det(R)-1| {:.2e}",
            asset_max_pos_err, pos_bound, asset_min_qdot, asset_max_det_err
        );
        println!(
            "  landmarks_4x_check     PASS (max_pos_err {:.6} m, min_|qdot| {:.6}, max_|det(R)-1| {:.2e}, zstd==ruzstd)",
            lm_pos_err, lm_qdot, lm_det_err
        );

        if assert_gates {
            let mut failures: Vec<String> = Vec::new();
            if ratio_ply < 25.0 {
                failures.push(format!("compression ratio {ratio_ply:.2}x < 25.0x"));
            }
            if count == 100_000 && !opts.include_sh1 && opts.retention_ratio <= 0.51 && encoded.len() > 750_000 {
                failures.push(format!("wsa1_bytes {} > 750000 B", encoded.len()));
            }
            if map_prep_ms > 80.0 {
                failures.push(format!("map_prep {map_prep_ms:.2} ms > 80.0 ms"));
            }
            if native_decode_ms > 60.0 {
                failures.push(format!("decode_native {native_decode_ms:.2} ms > 60.0 ms"));
            }
            if ruzstd_decode_ms > 120.0 {
                failures.push(format!("decode_ruzstd {ruzstd_decode_ms:.2} ms > 120.0 ms"));
            }
            if lc_boundary_pct < 95.0 {
                failures.push(format!("silhouette_retention {lc_boundary_pct:.2}% < 95.0%"));
            }
            if lc_boundary_pct <= gk_boundary_pct {
                failures.push(format!(
                    "silhouette_retention {lc_boundary_pct:.2}% did not exceed global_top_k {gk_boundary_pct:.2}%"
                ));
            }
            if asset_max_pos_err > pos_bound {
                failures.push(format!(
                    "asset max_pos_err {asset_max_pos_err:.6} m > bound {pos_bound:.6} m"
                ));
            }
            let min_dot_req = if opts.compact_rot { 0.99 } else { 0.999 };
            if asset_min_qdot < min_dot_req {
                failures.push(format!(
                    "asset min_|qdot| {asset_min_qdot:.6} < {min_dot_req}"
                ));
            }
            if asset_max_det_err > 1e-3 {
                failures.push(format!(
                    "asset max_|det(R)-1| {asset_max_det_err:.6} > 1e-3"
                ));
            }
            if l0_boundary_pct < 90.0 {
                failures.push(format!(
                    "progressive Layer 0 silhouette_retention {l0_boundary_pct:.2}% < 90.0%"
                ));
            }
            if l0_byte_pct > 25.0 {
                failures.push(format!(
                    "progressive Layer 0 byte share {l0_byte_pct:.2}% > 25.0%"
                ));
            }
            if !failures.is_empty() {
                return Err(err(format!(
                    "AtlasLC benchmark gate failure: {}",
                    failures.join("; ")
                )));
            }
            println!("  gates                  PASS");
        }
        Ok(())
    }

    fn parse_layer_fractions(s: &str) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for tok in s.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                return Err(err("Empty entry in --layers"));
            }
            let v = parse_f32(t, "--layers")?;
            if v <= 0.0 {
                return Err(err("--layers fractions must be > 0"));
            }
            out.push(v);
        }
        if out.is_empty() || out.len() > 8 {
            return Err(err("--layers must specify between 1 and 8 fractions"));
        }
        Ok(out)
    }

    pub fn cmd_atlas_pack_lod(args: &[OsString]) -> Result<()> {
        let mut base_opts = AtlasOptions::default();
        let mut layer_fractions = vec![0.15f32, 0.35, 0.50];
        let mut synthetic_count: Option<usize> = None;
        let mut seed: u64 = 1;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;

        while i < args.len() {
            match args[i].to_str() {
                Some("--layers") if i + 1 < args.len() => {
                    i += 1;
                    layer_fractions = parse_layer_fractions(arg_str(&args[i])?)?;
                }
                Some("--synthetic") if i + 1 < args.len() => {
                    i += 1;
                    synthetic_count = Some(parse_u32(arg_str(&args[i])?)? as usize);
                }
                Some("--seed") if i + 1 < args.len() => {
                    i += 1;
                    seed = parse_u64(arg_str(&args[i])?, "--seed")?;
                }
                Some("--grid") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.grid_resolution = parse_u32(arg_str(&args[i])?)?;
                }
                Some("--retention" | "--keep-ratio") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.retention_ratio = parse_f32(arg_str(&args[i])?, "--retention")?;
                }
                Some("--target") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.target_splats = Some(parse_u32(arg_str(&args[i])?)?);
                }
                Some("--no-prune") => {
                    base_opts.retention_ratio = 1.0;
                    base_opts.target_splats = None;
                }
                Some("--silhouette-weight") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.silhouette_weight =
                        parse_f32(arg_str(&args[i])?, "--silhouette-weight")?;
                }
                Some("--min-boundary") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.min_per_boundary_cell = parse_u32(arg_str(&args[i])?)?;
                }
                Some("--pos-bits") if i + 1 < args.len() => {
                    i += 1;
                    let bits = parse_u32(arg_str(&args[i])?)?;
                    if !(12..=16).contains(&bits) {
                        return Err(err("--pos-bits must be in 12..=16"));
                    }
                    base_opts.pos_bits = bits as u8;
                }
                Some("--compact-rot") => base_opts.compact_rot = true,
                Some("--sh1") => base_opts.include_sh1 = true,
                Some("--predictor") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.predictor = parse_predictor(arg_str(&args[i])?)?;
                }
                Some("--codec") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.plane_codec = parse_codec(arg_str(&args[i])?)?;
                }
                Some("--level") if i + 1 < args.len() => {
                    i += 1;
                    base_opts.zstd_level = parse_u32(arg_str(&args[i])?)? as i32;
                }
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-pack-lod option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }

        let (splats, out_path, actual_input_bytes): (Vec<Gaussian3D>, PathBuf, Option<usize>) =
            match synthetic_count {
                Some(n) => {
                    if n == 0 || positional.len() != 1 {
                        return Err(err(
                            "Usage: sub-windsplat atlas-pack-lod --synthetic N OUT.wsap [--layers F0,F1,...] [options]",
                        ));
                    }
                    (
                        generate_synthetic_canopy_asset(n, seed, base_opts.include_sh1),
                        positional[0].clone(),
                        None,
                    )
                }
                None => {
                    if positional.len() != 2 {
                        return Err(err(
                            "Usage: sub-windsplat atlas-pack-lod IN.ply OUT.wsap [--layers F0,F1,...] [options]",
                        ));
                    }
                    let (loaded, file_len) = read_ply_gaussians(&positional[0])?;
                    (loaded, positional[1].clone(), Some(file_len))
                }
            };

        let prog_opts = ProgressiveAtlasOptions {
            layer_fractions,
            base_options: base_opts,
        };
        let t0 = Instant::now();
        let (encoded, info) = encode_progressive_atlas(&splats, &prog_opts)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        output_file(&out_path, |f| {
            f.write_all(&encoded)?;
            Ok(())
        })?;

        let raw_ply = splats.len() * RAW_3DGS_PLY_BYTES_PER_SPLAT;
        let ratio_ply = (raw_ply as f64) / (encoded.len().max(1) as f64);
        let l0_pct = if info.boundary_cells_total > 0 {
            100.0 * (info.layer0_boundary_cells_retained as f64)
                / (info.boundary_cells_total as f64)
        } else {
            100.0
        };
        let l0_byte_pct = 100.0 * (info.header.layers[0].byte_len as f64)
            / (encoded.len().max(1) as f64);
        println!(
            "WSAP{} | {} -> {} splats | {} layers | layer0 {:.1}% bytes, silhouette {:.2}% ({}/{})",
            info.header.version,
            info.input_splat_count,
            info.header.total_splat_count,
            info.header.layer_count,
            l0_byte_pct,
            l0_pct,
            info.layer0_boundary_cells_retained,
            info.boundary_cells_total,
        );
        if let Some(in_bytes) = actual_input_bytes {
            let ratio_in = (in_bytes as f64) / (encoded.len().max(1) as f64);
            println!(
                "input {} bytes -> wsap {} bytes ({:.2}x vs input, {:.2}x vs 236B/splat PLY) in {:.2} ms",
                in_bytes,
                encoded.len(),
                ratio_in,
                ratio_ply,
                elapsed_ms
            );
        } else {
            println!(
                "raw_ply {} bytes -> wsap {} bytes ({:.2}x) in {:.2} ms",
                raw_ply,
                encoded.len(),
                ratio_ply,
                elapsed_ms
            );
        }
        Ok(())
    }

    pub fn cmd_atlas_unpack_lod(args: &[OsString]) -> Result<()> {
        let mut use_ruzstd = false;
        let mut ascii = false;
        let mut max_layer: Option<usize> = None;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;

        while i < args.len() {
            match args[i].to_str() {
                Some("--decoder") if i + 1 < args.len() => {
                    i += 1;
                    match arg_str(&args[i])? {
                        "zstd" => use_ruzstd = false,
                        "ruzstd" => use_ruzstd = true,
                        other => return Err(err(format!("Unknown decoder: {other}"))),
                    }
                }
                Some("--max-layer") if i + 1 < args.len() => {
                    i += 1;
                    max_layer = Some(parse_u32(arg_str(&args[i])?)? as usize);
                }
                Some("--ascii") => ascii = true,
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-unpack-lod option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }
        if positional.len() != 2 {
            return Err(err(
                "Usage: sub-windsplat atlas-unpack-lod [--decoder zstd|ruzstd] [--max-layer K] [--ascii] IN.wsap OUT.ply",
            ));
        }

        let data = fs::read(&positional[0])
            .map_err(|_| err(format!("Cannot read WSAP file: {}", positional[0].display())))?;
        let header = read_progressive_header(&data)?;
        let last_layer = match max_layer {
            Some(k) => {
                if k >= header.layers.len() {
                    return Err(err(format!(
                        "--max-layer {k} out of range (container has {} layers)",
                        header.layers.len()
                    )));
                }
                k
            }
            None => header.layers.len() - 1,
        };

        let mut splats = Vec::new();
        let mut has_sh1 = false;
        for layer_idx in 0..=last_layer {
            let layer_bytes = extract_progressive_layer(&data, layer_idx)?;
            let dec = if use_ruzstd {
                decode_atlas_ruzstd(layer_bytes)?
            } else {
                decode_atlas(layer_bytes)?
            };
            if layer_idx == 0 {
                has_sh1 = dec.header.has_sh1();
            }
            splats.extend_from_slice(&dec.splats);
        }

        output_file(&positional[1], |f| {
            write_ply_gaussians(f, &splats, has_sh1, ascii)
        })?;
        println!(
            "Unpacked {} splats (layers 0..={}, sh1={}) to {}",
            splats.len(),
            last_layer,
            has_sh1,
            positional[1].display()
        );
        Ok(())
    }

    pub fn cmd_atlas_info_lod(args: &[OsString]) -> Result<()> {
        if args.len() != 3 {
            return Err(err("Usage: sub-windsplat atlas-info-lod IN.wsap"));
        }
        let path = Path::new(&args[2]);
        let data = fs::read(path)
            .map_err(|_| err(format!("Cannot read WSAP file: {}", path.display())))?;
        let h = read_progressive_header(&data)?;
        let raw_ply = (h.total_splat_count as usize) * RAW_3DGS_PLY_BYTES_PER_SPLAT;
        println!(
            "WSAP{} | {} layers | {} total splats | {} B ({:.2}x vs kept PLY) | base_flags 0x{:02x} | pos {}b | crc32c 0x{:08x}",
            h.version,
            h.layer_count,
            h.total_splat_count,
            h.total_bytes,
            (raw_ply as f64) / (h.total_bytes.max(1) as f64),
            h.base_flags,
            h.pos_bits,
            h.header_crc32
        );
        for l in &h.layers {
            let pct = 100.0 * (l.byte_len as f64) / (h.total_bytes.max(1) as f64);
            println!(
                "  layer {} | offset {:>8} | {:>8} B ({:>5.1}%) | {:>7} splats | crc32c 0x{:08x}",
                l.layer_index, l.byte_offset, l.byte_len, pct, l.splat_count, l.layer_crc32
            );
        }
        Ok(())
    }

    pub fn cmd_atlas_verify_lod(args: &[OsString]) -> Result<()> {
        let mut decoder_choice: Option<bool> = None;
        let mut positional: Vec<PathBuf> = Vec::new();
        let mut i = 2usize;

        while i < args.len() {
            match args[i].to_str() {
                Some("--decoder") if i + 1 < args.len() => {
                    i += 1;
                    match arg_str(&args[i])? {
                        "zstd" => decoder_choice = Some(false),
                        "ruzstd" => decoder_choice = Some(true),
                        other => return Err(err(format!("Unknown decoder: {other}"))),
                    }
                }
                Some(flag) if flag.starts_with("--") => {
                    return Err(err(format!("Unknown atlas-verify-lod option: {flag}")));
                }
                _ => positional.push(PathBuf::from(&args[i])),
            }
            i += 1;
        }
        if positional.len() != 1 {
            return Err(err(
                "Usage: sub-windsplat atlas-verify-lod [--decoder zstd|ruzstd] IN.wsap",
            ));
        }

        let data = fs::read(&positional[0])
            .map_err(|_| err(format!("Cannot read WSAP file: {}", positional[0].display())))?;
        let header = read_progressive_header(&data)?;
        if data.len() != header.total_bytes as usize {
            return Err(err(format!(
                "WSAP file length {} != header total_bytes {}",
                data.len(),
                header.total_bytes
            )));
        }

        // Verify incremental streaming in 257-byte chunks matches zero-copy layer extraction.
        let mut stream = ProgressiveStreamDecoder::new();
        let mut streamed_layers: Vec<(usize, Vec<u8>)> = Vec::with_capacity(header.layers.len());
        for chunk in data.chunks(257) {
            stream.push_bytes(chunk)?;
            while let Some(item) = stream.take_next_layer_bytes() {
                streamed_layers.push(item);
            }
        }
        if !stream.is_complete() || streamed_layers.len() != header.layers.len() {
            return Err(err("ProgressiveStreamDecoder did not emit all layers cleanly"));
        }

        let mut total_splats = 0usize;
        let mut max_det_err = 0.0f32;
        for (idx, (emitted_idx, emitted_bytes)) in streamed_layers.iter().enumerate() {
            if *emitted_idx != idx {
                return Err(err("Out-of-order progressive layer emitted by stream decoder"));
            }
            let direct_bytes = extract_progressive_layer(&data, idx)?;
            if emitted_bytes.as_slice() != direct_bytes {
                return Err(err(format!(
                    "Streamed layer {idx} bytes differ from zero-copy extraction"
                )));
            }

            let decoded = match decoder_choice {
                Some(true) => decode_atlas_ruzstd(direct_bytes)?,
                Some(false) => decode_atlas(direct_bytes)?,
                None => {
                    let pz = decode_atlas_planes(direct_bytes)?;
                    let pr = decode_atlas_planes_ruzstd(direct_bytes)?;
                    if pz != pr || pz.pack_gpu_splats_flat() != pr.pack_gpu_splats_flat() {
                        return Err(err(format!(
                            "Layer {idx} planes mismatch between zstd and ruzstd"
                        )));
                    }
                    let dz = decode_atlas(direct_bytes)?;
                    let dr = decode_atlas_ruzstd(direct_bytes)?;
                    if dz != dr {
                        return Err(err(format!(
                            "Layer {idx} splats mismatch between zstd and ruzstd"
                        )));
                    }
                    dz
                }
            };

            if decoded.splat_count() != header.layers[idx].splat_count as usize {
                return Err(err(format!(
                    "Layer {idx} decoded splat count does not match directory"
                )));
            }
            for (s_idx, g) in decoded.splats.iter().enumerate() {
                if !g.pos.iter().all(|v| v.is_finite())
                    || !g.scale.iter().all(|v| v.is_finite())
                    || !g.rot.iter().all(|v| v.is_finite())
                    || !g.opacity.is_finite()
                    || !g.sh_dc.iter().all(|v| v.is_finite())
                {
                    return Err(err(format!("Non-finite attribute in layer {idx} splat {s_idx}")));
                }
                let det = rotation_matrix_det(&quaternion_to_rotation_matrix(g.rot));
                let derr = (det - 1.0).abs();
                if derr > max_det_err {
                    max_det_err = derr;
                }
                if derr > 1e-3 {
                    return Err(err(format!(
                        "Handedness violation in layer {idx} splat {s_idx}: det(R)={det}"
                    )));
                }
            }
            total_splats += decoded.splat_count();
        }

        if total_splats != header.total_splat_count as usize {
            return Err(err("Total decoded splats across layers != header total_splat_count"));
        }

        println!(
            "Verified WSAP{} ({} layers, {} splats, {} B, crc32c 0x{:08x}, 257B stream OK, max |det(R)-1|={:.2e})",
            header.version,
            header.layer_count,
            total_splats,
            header.total_bytes,
            header.header_crc32,
            max_det_err
        );
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ply_sh1_channel_major_roundtrip_9_and_45_coeffs() {
            // Distinct values across all (basis 0..3, channel 0..3) entries so any transpose or
            // degree-3 stride error fails immediately.
            let expected_sh1 = [
                [0.11f32, 0.21, 0.31], // basis 0: R, G, B
                [0.12f32, 0.22, 0.32], // basis 1: R, G, B
                [0.13f32, 0.23, 0.33], // basis 2: R, G, B
            ];
            let g = Gaussian3D {
                pos: [1.5, -2.25, 3.75],
                scale: [-3.1, -3.4, -2.8],
                rot: [1.0, 0.0, 0.0, 0.0],
                opacity: 1.75,
                sh_dc: [0.4, 0.5, 0.6],
                sh_rest: Some(expected_sh1),
            };

            // 1. 9-coeff channel-major roundtrip (binary and ASCII).
            for ascii in [false, true] {
                let mut bytes = Vec::new();
                write_ply_gaussians_to(&mut bytes, &[g], true, ascii).unwrap();
                let parsed = parse_ply_gaussians(&bytes).unwrap();
                assert_eq!(parsed.len(), 1);
                assert_eq!(parsed[0].pos, g.pos);
                assert_eq!(parsed[0].sh_rest, Some(expected_sh1));
            }

            // 2. Standard degree-3 45-coeff channel-major binary PLY (stride 15: R=0..3, G=15..18, B=30..33).
            let mut hdr = String::from(
                "ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
                 property float x\nproperty float y\nproperty float z\n\
                 property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
            );
            for k in 0..45 {
                hdr.push_str(&format!("property float f_rest_{k}\n"));
            }
            hdr.push_str(
                "property float opacity\nproperty float scale_0\nproperty float scale_1\n\
                 property float scale_2\nproperty float rot_0\nproperty float rot_1\n\
                 property float rot_2\nproperty float rot_3\nend_header\n",
            );
            let mut ply45 = hdr.into_bytes();
            for v in g.pos {
                ply45.extend_from_slice(&v.to_le_bytes());
            }
            for v in g.sh_dc {
                ply45.extend_from_slice(&v.to_le_bytes());
            }
            let mut rest45 = [0.0f32; 45];
            for ch in 0..3 {
                for basis in 0..3 {
                    rest45[ch * 15 + basis] = expected_sh1[basis][ch];
                }
                // Fill degree-2/3 entries with sentinels that must NOT bleed into SH1.
                for higher in 3..15 {
                    rest45[ch * 15 + higher] = 99.0 + (ch * 15 + higher) as f32;
                }
            }
            for v in rest45 {
                ply45.extend_from_slice(&v.to_le_bytes());
            }
            ply45.extend_from_slice(&g.opacity.to_le_bytes());
            for v in g.scale {
                ply45.extend_from_slice(&v.to_le_bytes());
            }
            for v in g.rot {
                ply45.extend_from_slice(&v.to_le_bytes());
            }
            let parsed45 = parse_ply_gaussians(&ply45).unwrap();
            assert_eq!(parsed45.len(), 1);
            assert_eq!(parsed45[0].sh_rest, Some(expected_sh1));
        }

        #[test]
        fn ply_skips_pre_vertex_elements_binary_and_ascii() {
            // Binary PLY with both a fixed-size scalar pre-element and a list pre-element.
            let hdr = "ply\nformat binary_little_endian 1.0\n\
                       element camera 1\nproperty float focal\nproperty int width\n\
                       element meta 2\nproperty list uchar ushort indices\n\
                       element vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
                       end_header\n";
            let mut bin = hdr.as_bytes().to_vec();
            bin.extend_from_slice(&50.0f32.to_le_bytes());
            bin.extend_from_slice(&1920i32.to_le_bytes());
            // meta[0]: 2 u16 items; meta[1]: 1 u16 item.
            bin.push(2u8);
            bin.extend_from_slice(&10u16.to_le_bytes());
            bin.extend_from_slice(&20u16.to_le_bytes());
            bin.push(1u8);
            bin.extend_from_slice(&30u16.to_le_bytes());
            // vertex[0]:
            for v in [4.25f32, -1.5, 9.0] {
                bin.extend_from_slice(&v.to_le_bytes());
            }
            let parsed_bin = parse_ply_gaussians(&bin).unwrap();
            assert_eq!(parsed_bin.len(), 1);
            assert_eq!(parsed_bin[0].pos, [4.25, -1.5, 9.0]);

            // ASCII PLY with pre-vertex element lines.
            let ascii = "ply\nformat ascii 1.0\n\
                         element camera 2\nproperty float focal\n\
                         element vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
                         end_header\n\
                         50.0\n60.0\n\
                         7.5 -3.25 2.0\n";
            let parsed_ascii = parse_ply_gaussians(ascii.as_bytes()).unwrap();
            assert_eq!(parsed_ascii.len(), 1);
            assert_eq!(parsed_ascii[0].pos, [7.5, -3.25, 2.0]);
        }

        #[test]
        fn ply_rejects_missing_xyz_position_properties() {
            let missing_z = "ply\nformat ascii 1.0\nelement vertex 1\n\
                             property float x\nproperty float y\nend_header\n1.0 2.0\n";
            let res = parse_ply_gaussians(missing_z.as_bytes());
            assert!(res.is_err(), "PLY missing z property must return Err");
        }

        #[test]
        fn ply_rejects_overflowing_pre_element_counts_and_f_rest_index() {
            let overflow_pre = format!(
                "ply\nformat ascii 1.0\n\
                 element a {}\nproperty float v\n\
                 element b 1\nproperty float v\n\
                 element vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
                 end_header\n1.0 2.0 3.0\n",
                usize::MAX
            );
            assert!(
                parse_ply_gaussians(overflow_pre.as_bytes()).is_err(),
                "overflowing ASCII pre-element count must return Err"
            );

            let overflow_frest = format!(
                "ply\nformat ascii 1.0\nelement vertex 1\n\
                 property float x\nproperty float y\nproperty float z\n\
                 property float f_rest_{}\nend_header\n1.0 2.0 3.0 0.0\n",
                usize::MAX
            );
            assert!(
                parse_ply_gaussians(overflow_frest.as_bytes()).is_err(),
                "f_rest_<usize::MAX> must return Err instead of overflowing"
            );
        }
    }
}
