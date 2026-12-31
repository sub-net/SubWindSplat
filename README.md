# SubWindSplat

**SubWindSplat** is a pure-Rust (`#![no_std]` + `alloc`), MITNC-1.1-licensed, **100% SHA-256 bit-exact** re-implementation of [WindSplat](https://github.com/waltwildwest/wind-splat) (`WSP2`–`WSP6`), a lossless random-seek codec for animated Gaussian splat sequences.

| Metric | Upstream C++17 `v0.6.0` | **SubWindSplat `v0.9.2`** | Speedup |
|---|---:|---:|---:|
| `koi.wsp` decode (`WSP2`, `zstd`) | `2.20 ms` (`210.8 ms` pass) | **`0.20 ms`** (`20.4 ms` pass, `195.7× RT`) | **`10.31×`** |
| `showa.wsp` decode (`WSP6`, `zstd`) | `6.30 ms` (`298.2 ms` pass) | **`2.81 ms`** (`132.8 ms` pass, `45.2× RT`) | **`2.25×`** |
| `registered.wsp` decode (`WSP6`, `zstd`) | `4.59 ms` (`221.7 ms` pass) | **`2.23 ms`** (`107.0 ms` pass, `37.4× RT`) | **`2.07×`** |
| Pure-Rust `#![no_std]` `ruzstd` decode | `210.8–298.2 ms` (`libzstd`) | **`88.5–153.3 ms`** (zero C code) | **`1.83×–2.38×`** |
| 4-stage `showa` encode (`--level 9`, `7,809,602` B) | `5.05 s` (`1T` CLI) | **`3.62 s`** (`1T`) / **`0.58 s`** (`--parallel`) / **`0.43 s`** (in-mem) | **`1.40×` / `8.66×` / `11.7×`** |
| RTX 4080 SUPER WGSL GPU compute (`WSP6`) | — (CPU only) | **`157–229 µs/frame`** (`4,361–6,369 FPS`) | **48/48 SHA-256 exact** |

**Canonical repo:** <https://git.exil.es/algo/SubWindSplat> · **GitHub mirror:** <https://github.com/sub-net/SubWindSplat> · **Upstream:** [waltwildwest/wind-splat](https://github.com/waltwildwest/wind-splat)

## What It Does

- **5×–8× lossless compression:** shrinks animated Gaussian splat sequences (`39.04 MB → 7.81 MB` on `showa.wsp`, `77.56 MB → 9.70 MB` on `koi.wsp`, `30.22 MB → 6.12 MB` on `registered.wsp`) and guarantees byte-for-byte reconstruction in painter order.
- **2-read random seek:** jumps directly to any frame by reading at most one keyframe and one delta. Held poses cost one packet regardless of duration.
- **Training-free AtlasLC 3DGS compression (`WSA1` & progressive `WSAP`):** additive object-centric 3D Gaussian Splatting modes based on AtlasLC (`arxiv:2607.26525`, 2026) and progressive LOD streaming (`WSAP`, inspired by `arxiv:2609.18624`) that shrink static 3DGS object assets by **`40.30×`–`41.18×`** (`23.600 MB → 0.586 MB` `WSA1` Zstd, `0.588 MB` pure-Rust `#![no_std]` rANS, and `0.573 MB` 3-layer `WSAP` where an `88.2 KB` / `15.4%` Layer 0 retains `100%` of the exterior silhouette).
- **Complete workspace:** includes the `#![no_std]` + `alloc` core (`sub-windsplat-core`, runs on bare-metal `x86_64-unknown-none` and `wasm32-unknown-unknown` with zero C code via `ruzstd`). It also ships a fast CLI (`sub-windsplat` / `wsp`), panic-safe C99 FFI (`libsub_windsplat.so` + `pkg-config`), portable baseline WGSL GPU compute (`sub-windsplat-wgpu`), WebAssembly (`sub-windsplat-wasm`), and Debian `.deb` packages.

**Scope:** lossless compression starts at fitted 16-byte or 32-byte splat records. Fitting raw RGB video to splats is an upstream pre-step.

## Where to Use It

- **Game engines (Bevy, Godot, Unreal, custom C/C++/Rust):** play real-time relightable anime, 2.5D, and 3D character cutscenes, weather- and shadow-reactive cinematics, and animated volumetric VFX without multi-GB video files.
- **GPU-resident playback (`sub-windsplat-wgpu`):** reconstruct frames directly into a GPU storage buffer (`array<vec4<u32>>`) with zero CPU readback on Vulkan, Metal, DX12, and WebGPU at `4,300+ FPS` GPU-side.
- **Browser and Web tools (`sub-windsplat-wasm`):** run pure-Rust WebAssembly playback (`#![forbid(unsafe_code)]`, zero C dependencies) in web demos, editors, and asset previews.
- **Bare-metal, embedded, and unikernels (`#![no_std]` + `alloc`):** compile for `x86_64-unknown-none` with zero OS or `libc` dependency.
- **C, C++, Python (`ctypes`), Zig, and asset pipelines (`libsubwindsplat-dev` / `sub-windsplat` `.deb`):** integrate a `pkg-config` C99 library and a multi-core `--parallel` CLI encoder into CI and content pipelines.

## Benchmarks & Why SubWindSplat Is Faster

**Test system:** AMD Ryzen 9 7950X3D (Linux `x86_64`) and NVIDIA GeForce RTX 4080 SUPER (headless Vulkan). CPU figures are medians of 3 runs, with single-thread decode pinned to one core to avoid dual-CCD migration jitter. SubWindSplat builds in Rust Release (`lto = "thin"`, `codegen-units = 1`, `zstd-sys` `2.2.1+zstd.1.6.0` with bundled Zstd 1.6.0). Upstream C++17 `v0.6.0` builds with GCC 14.2.0 (`-DCMAKE_BUILD_TYPE=Release`) and system `libzstd` 1.5.7. `--decoder ruzstd` runs the pure-Rust `#![no_std]` decoder.

**Bit-exact parity:** decoded raw records match upstream C++17 `v0.6.0` by SHA-256 across `zstd`, `ruzstd`, and `sub-windsplat-wgpu` (`device_depth = true` and `false`). The 4-stage `showa` encode (`pack` → `track` → `tree` → `accelerate`, `--level 9`) reproduces upstream `showa.wsp` in `1T` and `--parallel` modes: **`7,809,602` bytes**, SHA-256 `e5ffecdfd92faf9488c13b82e5ce0b8b9b552263ca26cb2599dbbbc8d2b41f8d`.

### Decode Performance

| Stream | Implementation | `verify` (wall / RSS) | Seq med / p95 / max | Seq pass (RT / vs C++17) | Shuffled med |
|---|---|---:|---:|---:|---:|
| **`showa.wsp`** (`WSP6`, 48 drw, `39.04 → 7.81 MB`, `5.00×`) | C++17 (`libzstd`) | `0.31s / 16.8 MB` | `6.30 / 7.16 / 8.21 ms` | `298.2 ms` (`20.12× RT`) | `11.40 ms` |
| | **SubWindSplat (`zstd`)** | **`0.15s / 13.6 MB`** | **`2.81 / 3.16 / 4.05 ms`** | **`132.8 ms` (`45.17× RT`, `2.25×`)** | **`5.19 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.18s / 14.0 MB`** | **`3.22 / 3.62 / 4.51 ms`** | **`153.3 ms` (`39.14× RT`, `1.95×`)** | **`6.01 ms`** |
| **`koi.wsp`** (`WSP2`, 96 drw, `77.56 → 9.70 MB`, `7.99×`) | C++17 (`libzstd`) | `0.21s / 5.5 MB` | `2.20 / 2.26 / 2.88 ms` | `210.8 ms` (`18.98× RT`) | `4.26 ms` |
| | **SubWindSplat (`zstd`)** | **`0.03s / 5.1 MB`** | **`0.20 / 0.26 / 0.49 ms`** | **`20.4 ms` (`195.72× RT`, `10.31×`)** | **`0.46 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.12s / 6.2 MB`** | **`0.91 / 1.06 / 1.97 ms`** | **`88.5 ms` (`45.17× RT`, `2.38×`)** | **`1.93 ms`** |
| **`registered.wsp`** (`WSP6`, 48 drw, `30.22 → 6.12 MB`, `4.94×`) | C++17 (`libzstd`) | `0.22s / 11.8 MB` | `4.59 / 4.97 / 5.85 ms` | `221.7 ms` (`18.04× RT`) | `8.93 ms` |
| | **SubWindSplat (`zstd`)** | **`0.12s / 9.7 MB`** | **`2.23 / 2.35 / 2.81 ms`** | **`107.0 ms` (`37.38× RT`, `2.07×`)** | **`4.35 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.14s / 10.2 MB`** | **`2.51 / 2.65 / 3.11 ms`** | **`120.9 ms` (`33.10× RT`, `1.83×`)** | **`4.90 ms`** |

### 4-Stage `showa` Encode (`--level 9`, Exact `7,809,602` B)

Parallel encode (`parallel::*`, `rayon` feature) streams in bounded GOP windows (up to 16 GOPs / 64 drawings). Working buffers stay `O(GOP)` beside the `O(N)` stream directory (`MAX_DRAWINGS = 1,000,000`).

| Implementation | `pack` | `track` | `tree` | `accelerate` | Total | Peak RSS | vs C++17 `1T` |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++17 `1T` (CLI) | `1.12 s` | `2.51 s` | `0.64 s` | `0.76 s` | `5.05 s` | `33.9 MB` | `1.00×` |
| **SubWindSplat `1T` (CLI)** | **`0.89 s`** | **`1.94 s`** | **`0.40 s`** | **`0.40 s`** | **`3.62 s`** | **`33.3 MB`** | **`1.40×`** |
| **SubWindSplat `rayon --parallel` (CLI)** | **`0.17 s`** | **`0.27 s`** | **`0.07 s`** | **`0.07 s`** | **`0.58 s`** | **`705.8 MB`** | **`8.66×`** |
| **SubWindSplat `rayon` (in-memory API)** | **`0.12 s`** | **`0.22 s`** | **`0.04 s`** | **`0.04 s`** | **`0.43 s`** | — | **`11.7×`** |

### Optimization Progression

| Milestone | `showa.wsp` (`zstd` med / pass) | `koi.wsp` (`zstd` med / pass) | `registered.wsp` (`zstd` med / pass) | 4-stage `showa` (`1T` / `--parallel`) |
|---|---:|---:|---:|---:|
| **C++17 `v0.6.0`** (reference) | `6.30 ms` / `298.2 ms` (`1.00×`) | `2.20 ms` / `210.8 ms` (`1.00×`) | `4.59 ms` / `221.7 ms` (`1.00×`) | `5.05 s` / — |
| **Initial Rust port** *(unpinned)* | `4.82 ms` / `240.7 ms` | `0.61 ms` / `61.2 ms` | `3.41 ms` / `169.3 ms` | `4.82 s` / `1.77 s` (`2.83×`) |
| **SubWindSplat `v0.6.0`** *(lane rANS, `RANGE_RECIP`, AVX2, LSD radix)* | `3.41 ms` / `162.6 ms` (`1.83×`) | `0.33 ms` / `33.9 ms` (`6.22×`) | `2.65 ms` / `127.3 ms` (`1.74×`) | `3.86 s` / `1.37 s` (`3.68×`) |
| **SubWindSplat `v0.6.2`** *(SIMD word-pred, L1 rANS, `DecodeLookup`, Amdahl-free)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.7.0`** *(+ training-free `WSA1` AtlasLC 3DGS mode)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.7.1`** *(zero-copy `WSA1` stages, radix sort, `40.30×` / `5.15 ms` dec, coalesced WGSL)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.8.0`** *(runtime SIMD `AVX2`/`SSE2`/`NEON`/`wasm32+simd128`, `8.91 ms` map prep, `0.73 ms` GPU-feed dec, full WGSL unpredict→dequant)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.9.0`** *(progressive `WSAP` `41.18×` / `88 KB` 100%-silhouette Layer 0, `AtlasDepthSorter` WGSL radix sort, `AtlasGpuEncoder`, `ProgressiveAtlasDecoder`)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.9.1`** *(audit hardening: full-`usize` sort keys, `64 MiB` `WSAP` DoS cap, WebGPU §14.1 non-aliasing depth sort, channel-major PLY SH1, `1.63 ms` L0 / `6.78 ms` stream dec, `MITNC-1.1` packaging)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |
| **SubWindSplat `v0.9.2`** *(Round 2 closure: GPU post-prune AABB + `±80` logit + per-axis NaN parity, `OsString` non-UTF-8 CLI paths, checked PLY skip/index overflow, `MITNC-1.1` header/packaging + upstream MIT attribution)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |

### Portable WGSL GPU Compute (`sub-windsplat-wgpu`, RTX 4080 SUPER Vulkan)

Measured headless on `showa.wsp` (`50,839` sites/f, `249,207` ref sites) and `registered.wsp` (`39,347` sites/f, `196,791` ref sites, `348,271` ink link sites), **48/48 frames SHA-256 bit-exact** against CPU `Decoder`:

| Stream & Mode | GPU compute | GPU throughput | 1-slot sync readback | 2-slot ring readback | `validate_frame_input` (val / trust) |
|---|---:|---:|---:|---:|---:|
| **`showa.wsp` (`device_depth = true`)** | **`229.3 µs/f`** | **`4,361 FPS`** | `579–799 µs/f` | **`284.6 µs/f`** (`2.0–2.8×`) | `18.4 µs` / `0 µs` |
| **`showa.wsp` (`device_depth = false`)** | `306.7 µs/f` | `3,261 FPS` | `781 µs/f` | **`317.9 µs/f`** (`2.5×`) | `13.3 µs` / `0 µs` |
| **`registered.wsp` (`device_depth = true`)** | **`157.0 µs/f`** | **`6,369 FPS`** | `410 µs/f` | — | — |
| **`registered.wsp` (`device_depth = false`)** | `233.0 µs/f` | `4,292 FPS` | `452 µs/f` | — | — |

On `showa.wsp`, the 2-slot `WgpuRingReconstructor` drops CPU submit overhead from `164.2 µs/f` to **`99.2–105.5 µs/f`** validated (**`82.2–96.1 µs/f`** trusted). End-to-end overlapped streaming (`ComputeInput::prepare` + GPU + readback) drops from `4.46 ms/f` to **`3.13 ms/f`** (`1.43×`).

### Why It Is Faster

Every gain keeps 100% SHA-256 bit-exactness with zero format changes:

1. **Fused SIMD 32-bit word-predictor (`ordered.rs`):** In `v0.6.0`, scalar 32-bit word prediction took `120.2 µs/f` (`79%`) of `undo_ordered` on `koi.wsp`. Fusing orders `0..=3` into the 16/32-record transpose spans AVX2 (runtime and compile-time), SSE2, AArch64 NEON, and WASM32 `simd128`. Word lanes skip byte-plane work, disjoint `vpaddb` + `vpaddd` adds run in one pass, and byte carries stay in vectors. `undo_ordered` drops **`157.8 → ~55 µs/f`** (`~2.9×`), pushing `koi.wsp` to **`0.20 ms`** (`195.7× RT`).
2. **L1/L2 3-phase compact context rANS (`rans.rs`):** Context LUTs shrink from `1.64 MB` to `320 KiB` lane-local and `32–80 KiB` packed `DETAIL` tables (`[u16; G*4096]` / `[u32; G*4096]`). Compact `[u32; M*256]` `(width << 16) | cdf` params halve scratch (`320 → 160 KiB`). Splitting the 4-state `prior` loop into 3 register phases and pinning `s0..s3` in GPRs on `x86_64` + `sse4.1` removes `140 → 0` Zen 4 `vpgatherqd` spills (`-602 µs/f`). Pre-sliced `PlanePtrs`, `IN_BASE` split, single-`u64` `refill4`, exact 45-bit `context::refine()`, and `RECIP_U64` encode (`ceil(2^44 / w)`) cut `rans::context::decode` **`1,343.8 → 999.6 µs`** on baseline `x86_64`. On `znver4`, it drops **`1,595.3 → 993.1 µs`** (`1.61×`) on `showa.wsp` and **`1,212.3 → 750.8 µs`** on `registered.wsp`.
3. **Division-free range coding and 8-state `BatchDecoder` (`forest.rs`):** A `32 KiB` `const RANGE_RECIP` table (`ceil(2^64 / d)` `u128` mul-hi, exact for `num < 2^44`) removes 64-bit divisions from `RangeEncoder` and `RangeDecoder`. A 2-row rolling contour buffer cuts 4K scratch `135×` (`1.04 MB → 7.7 KiB`). Deferred refills at `(cursor & 7) == 0` use SSE2 `srli<16> + cmpeq + movemask` and `#[cold]` refill. Monomorphized `Walker<HAS_PAST>`, a hoisted 8-column `contour_layer` base, and empty-ink skip (`split == n && ink_roots_all_zero()`) cut `Walker::decode_batch` **`787.4 → 660.4 µs`** on `showa.wsp` (`1.19×`) and **`617.9 → 550 µs`** on `registered.wsp`.
4. **Split `DecodeLookup`, branchless predictors, and L1 radix scatter (`lattice.rs`, `grid.rs`, `compute.rs`):** Split-plane `DecodeLookup` (`256 B/tile`, `Vec<[u32; 64]>` with a 64-entry zero sentinel tile) avoids ink tables on delta or inkless frames. It fuses into `site_init` with cached 8×8 `TilePrediction`, skips playback Morton `id` work, and retains keyframe `forest::Map`. Branchless `halfway`, `nudge`, and `div3_trunc` (`(171 * |d|) >> 9`) match all `65,536` `(a, b)` pairs. `grid::scatter_with_minmax` replaces the `2 MiB` 524,288-bucket histogram with narrow L1 counting (`(max_b - min_b) < 4096`) or 2-pass 10+9-bit LSD radix (`4 KiB + 2 KiB` L1 histograms).
5. **Breaking all 3 parallel encode Amdahl walls (`encoder.rs`, `tracking.rs`, `lattice.rs`):** At `1,149 ms` in-memory (`v0.6.0`), `78%` (`~900 ms`) sat in serial inter-stage decode (`382 ms`), `Tracking::advance` (`299 ms`), and per-GOP `pack` barriers (`196 ms`). Bounded GOP-window parallel decode (`≤ 16` GOPs / `≤ 64` drawings via thread-local `GopDecoder`) removes stage barriers. Lock-free `AtomicU64` CAS mutual-best-match (`(error << 32) | candidate`) and flattened `track` Stage D (`~222` tasks) remove tracking stalls. Multi-GOP speculative delta batching (`threads.clamp(8, 32)` with exact early-keyframe promotion), monotone `Search::gains_bounded` pruning, L1 `MotionSample[32]`, and duplicate-tree Zstd skipping (`guided_tree == self_tree`) cut 4-stage `showa` encode **`1,149.0 → 432.5 ms`** in-memory (`2.66×` vs `v0.6.0`) and **`5.05 s → 0.58 s`** CLI (`8.66×` vs C++17 `1T`).
6. **Zero-deadlock baseline WGSL GPU compute (`sub-windsplat-wgpu`):** Targets `naga::Capabilities::empty()` (no subgroups, `≤ 6` storage buffers, `≤ 4 KiB` workgroup memory) across Vulkan, Metal, DX12, and WebGPU. Three-level reduce-scan-add scans avoid spin-wait lookback deadlocks. A 3-pass `7 + 7 + 5`-bit shared-memory LSD radix sort on 8-byte `(key, idx)` pairs, deterministic `atomicMax` `ComputePatch` replay, and zero-copy `array<vec4<u32>>` packing fuse into one `ComputePass`. `WgpuRingReconstructor` pipelines double or triple slots with an anchor ring, `AnchorToken`, generation-checked `SlotOutput`, owning-device checks, 4×-unrolled `validate_frame_input`, and a WGSL-bounds-guarded trusted submit path.

## Quick Start, Crates & Debian Packages

| Crate | Purpose |
|---|---|
| **`sub-windsplat-core`** | `#![no_std]` + `alloc` `WSP2`–`WSP6` codec and `atlas` (`WSA1` + progressive `WSAP`) module (`ZstdCodec`, pure-Rust `RuzstdDecoder`, `ComputeInput`, deterministic `parallel::*`). |
| **`sub-windsplat-cli`** (`wsp` / `sub-windsplat`) | CLI (`pack`, `track`, `tree`, `accelerate`, `info`, `verify`, `bench`, `extract`, `unpack`, `compare`, plus `atlas-*` and `atlas-*-lod`). |
| **`sub-windsplat-ffi`** (`libsub_windsplat`) | Panic-safe C99 FFI (`cdylib`/`staticlib`/`rlib`) for `WSP`, `WSA1`, and `WSAP`, `include/sub_windsplat.h`, `SONAME` `.so.0`, `sub-windsplat.pc`. |
| **`sub-windsplat-wgpu`** | Portable baseline WGSL GPU compute (`WgpuRingReconstructor`, `WgpuReconstructor`, `AtlasReconstructor`, `AtlasDepthSorter`, `AtlasGpuEncoder`, 10/10 shaders `naga::Capabilities::empty()`). |
| **`sub-windsplat-wasm`** | Pure-Rust WebAssembly (`wasm-bindgen`) decoders (`WspDecoder`, `AtlasDecoder`, `ProgressiveAtlasDecoder`, `#![forbid(unsafe_code)]`, zero C dependencies). |

| `sub-windsplat-core` profile | Cargo flags | Verified targets / notes |
|---|---|---|
| Minimal `#![no_std]` + `alloc` | `--no-default-features` | Bring your own `FrameDecoder` / `FrameEncoder` (zero C code) |
| Pure-Rust `#![no_std]` decode | `--no-default-features --features ruzstd` | `x86_64-unknown-none`, `wasm32-unknown-unknown`, and native hosts |
| Default native (`std` + `zstd`) | *(default: `std`, `zstd`)* | `std::fs` adapters + native `libzstd` encode and decode |
| Parallel native encoder | `--features zstd,rayon` | Deterministic multi-core `parallel::*`, bit-exact with `1T` |

### Rust (`#![no_std]` + `alloc` or `std`)

```rust
use sub_windsplat_core::Decoder;

let bytes: &[u8] = include_bytes!("showa.wsp");
let mut dec = Decoder::from_slice_ruzstd(bytes)?; // or from_slice_zstd(bytes)? with `zstd`
let frame0: &[u8] = dec.decode(0)?;
```

### CLI (`wsp` / `sub-windsplat`)

```bash
cargo build --release -p sub-windsplat-cli
./target/release/wsp verify showa.wsp
./target/release/wsp bench --decoder ruzstd showa.wsp

# Bit-exact 4-stage WSP3 -> WSP6 pipeline (add --parallel for multi-core)
./target/release/wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --parallel --timeline timeline.tsv
./target/release/wsp track out3.wsp out4.wsp --level 9 --parallel
./target/release/wsp tree out4.wsp out5.wsp --level 9 --parallel
./target/release/wsp accelerate out5.wsp out6.wsp --level 9 --parallel
```

### Portable GPU Compute (`sub-windsplat-wgpu`)

```rust
use sub_windsplat_core::{ComputeInput, ComputePatch, ComputeSite, RuzstdDecoder};
use sub_windsplat_wgpu::{ComputeFrameRef, WgpuRingReconstructor};

let mut ring = WgpuRingReconstructor::new(&device);
let mut ci = ComputeInput::new(wsp6_bytes, RuzstdDecoder::new())?;
let max_n = ci.index().iter().map(|e| e.count as usize).max().unwrap_or(0);
let (mut anchor, mut edits) = (vec![ComputeSite::default(); max_n], vec![ComputePatch::default(); max_n / 2 + 16]);

let cf = ci.prepare(0, &mut anchor, None, &mut edits, true, || {})?;
let out = ring.submit_slot_trusted(&device, &queue, &ComputeFrameRef {
    sites: &anchor[..cf.count as usize], patches: &edits[..cf.patches as usize], frame: cf, device_depth: true,
})?;
let gpu_points_buf: &wgpu::Buffer = ring.output_buffer_for(&out)?; // zero-copy array<vec4<u32>>
```

### C99 FFI (`pkg-config`) & WebAssembly (`sub-windsplat-wasm`)

```c
#include <sub_windsplat.h>

SubWspDecoder *dec = sub_wsp_open_bytes(wsp_buf, wsp_len);
SubWspStreamInfo info;
if (dec && sub_wsp_info(dec, &info) == SUB_WSP_OK) {
    /* decode with sub_wsp_decode(dec, index, out_buf, out_cap, &out_len) */
}
sub_wsp_close(dec);
```

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-windsplat) -o my_app
```

```js
import init, { WspDecoder } from "./pkg/sub_windsplat_wasm.js";
await init();
const dec = new WspDecoder(new Uint8Array(await (await fetch("showa.wsp")).arrayBuffer()));
const frame0 = dec.decode(0); // Uint8Array of packed 16-byte splats
```

### AtlasLC Object-Centric 3DGS Mode (`WSA1` & Progressive `WSAP`)

SubWindSplat (`v0.7.0+`, SIMD + GPU decode pipeline in `v0.8.0`, progressive `WSAP` + GPU depth sort & batch encode in `v0.9.0`) adds a strictly **training-free, source-free** object-centric 3D Gaussian Splatting (3DGS) atlas mode (`sub_windsplat_core::atlas`, container magics `WSA1` and `WSAP`) based on **AtlasLC** (`arxiv:2607.26525`, 2026) and progressive LOD streaming (inspired by `arxiv:2609.18624`). All existing lossless `WSP2`–`WSP6` streams, APIs, and bit-exact SHA-256 parity remain untouched.

1. **Stage 1 — Coarse-cell local-competition pruning:** voxelizes metric object space into a `G × G × G` grid (default `G = 32`) with a zero-padded occupancy grid for branchless 6-neighbor exterior detection, coarse-chunk `rayon` histogramming & per-cell lazy `O(cell_len)` selection, retaining at least `min_per_boundary_cell` splats per occupied boundary cell (`100%` exterior silhouette retention at `50%` splat budget).
2. **Stage 2 — Zero-trig spherical conditional 2D rank ordering:** partitions centered Gaussians across radial shells, polar bands (`-dz / r`), and branchless diamond azimuth via packed `u64` keys, coarse 4-shell `rayon` parallelism, and `O(N)` 2-pass LSD radix sort into a collision-free `W × H` 1-to-1 bijection with zero `atan2`/`acos` calls.
3. **Stage 3 — Zero-copy 2D attribute atlas packing (`WSA1`):** packs quantized positions (`12..=16` bits, `0.033 mm` max error on a `4–5 m` asset), 8-bit log-scales, smallest-three canonical (`w >= 0`, `det(R) = +1`) quaternions (32-bit or compact 24-bit), 8-bit opacity, SH DC, and optional SH1 planes with isolated runtime-dispatched SIMD 2D prediction (`AVX2`, `SSE2`, `NEON`, `wasm32 +simd128` with safe `#![no_std]` scalar fallback in `atlas/simd.rs`) and Zstd (`zstd`/`ruzstd`) or `#![no_std]` 4-state rANS compression inside a 72-byte little-endian CRC-32C container.

**Experimental WSA1 merger.** Use `atlas-pack IN.ply OUT.wsa --merge-stage2 --retention 0.20`
to replace local competition with [SPARSE Stage II](https://arxiv.org/abs/2612.45159).
In Rust, call `atlas::merge_stage2(&cloud, target)` and encode the result with pruning disabled.
Each pass orders the 16-nearest-centre graph by squared distance and input index, then merges
disjoint pairs. We match mass-weighted means, covariances and SH coefficients, combine alpha
by transmittance and recover axes with a 3×3 Jacobi solver. The graph alone can use 256 bytes
per input splat. The merger takes no cameras, has no silhouette guarantee and is separate from
the additive WSAP layers. Local competition remains the default.

Run `atlas-merge-bench IN.ply` for matched 10%, 20% and 50% budgets or dispatch CI with
`merge_bench=true` for two pinned PLY fixtures. Both paths use default SH0 WSA1, Zstd level 6.
We measure decoded centre coverage of the original 32³ exterior cells, container bytes and
RGB PSNR against the uncompressed cloud. We pool squared errors over three 256×256 orthographic
views from +Z, +X and +Y, with the original longest extent spanning 90% of a side, black
background, 0.3 pixel² filter variance and a 3σ cutoff. This measures source reconstruction
in fixed views. It does not estimate PSNR against held-out photographs.

Verified `linux-amd64` release benchmark (`sub-windsplat atlas-bench --assert-gates`, 100,000 Gaussians → 50,000 kept, `224 × 224` atlas, `simd_backend=avx2`, median of 3 runs):

| Metric | `v0.7.0` | `v0.7.1` | **`v0.8.0`** | vs `v0.7.0` |
|---|---:|---:|---:|---:|
| Raw 3DGS PLY → `WSA1` (`zstd` level 6) | `711,946 B` (`33.15×`) | `585,615 B` (`40.30×`) | **`585,615 B` (`40.30×`)** | **`-17.7%` size (`+7.15×`)** |
| Pure-Rust `#![no_std]` `rANS` (`WSA1`) | — | `588,035 B`, `29.78` / `4.98 ms` | **`588,035 B` (`40.13×`), `21.69` enc / `5.27 ms` dec** | Zero C code |
| Stage 1 prune + Stage 2 sort (`map_prep`) | `29.06 ms` | `20.46 ms` (`14.30` + `6.11`) | **`8.91 ms`** (`6.04` prune + `2.87` sort) | **`3.26×` faster** |
| Stage 3 pack + predict + compress | `~36 ms` | `13.88 ms` | **`10.78 ms`** | **`~3.3×` faster** |
| Full `WSA1` encode (`zstd` level 6) | `65.26 ms` | `34.70 ms` | **`20.67 ms`** | **`3.16×` faster** |
| Native `libzstd` full CPU decode | `17.42 ms` | `5.15 ms` | **`5.09 ms`** | **`3.42×` faster** |
| Pure-Rust `#![no_std]` `ruzstd` full decode | `21.50 ms` | `6.19 ms` | **`5.23 ms`** (bit-exact with `libzstd`) | **`4.11×` faster** |
| Entropy-only decode for GPU pipeline (`libzstd` / `ruzstd`) | — | — | **`0.73 ms` / `2.79 ms`** | Sub-ms native CPU feed |
| CPU GPU-splat pack (`pack_gpu_splats_flat`) | — | `1.10 ms` | **`1.03 ms`** | — |
| Exterior silhouette retention (`50%` budget) | `100.00%` | `100.00%` | **`100.00%`** (`4,008 / 4,008`) vs `59.26%` global top-k | Maintained |
| Quantization & handedness | `0.033 mm` | `0.033 mm`, `0.999990` | **`0.033 mm`, `min \|q·q̂\| = 0.999990`, `\|det(R) - 1\| <= 3.50e-5`** | 4-landmark PASS |

**Progressive LOD Streaming (`WSAP`, `v0.9.0+`, verified on `v0.9.1` `linux-amd64` 100k → 50k splats, 3 layers `[0.15, 0.35, 0.50]`):**
- **Total `WSAP` size:** **`573,129 B` (`0.573 MB`, `41.18×` vs PLY)** across 3 concatenated standard `WSA1` v1 layers with CRC-32C framing, bounded `64 MiB` incremental stream decoding (`ProgressiveStreamDecoder`), and `6.78 ms` full 3-layer stream decode.
- **Layer 0 (base silhouette):** **`88,209 B` (`15.4%` of total bytes)** retains **`100.00%` (`4,008 / 4,008`)** of occupied exterior silhouette coarse cells and decodes in **`1.63 ms`** before refinement layers finish downloading.

```bash
# Pack a 3DGS .ply asset (or a deterministic synthetic object cloud) to WSA1
./target/release/sub-windsplat atlas-pack asset.ply asset.wsa --retention 0.5 --level 6
./target/release/sub-windsplat atlas-pack --synthetic 100000 canopy.wsa
./target/release/sub-windsplat atlas-info --planes canopy.wsa
./target/release/sub-windsplat atlas-verify canopy.wsa
./target/release/sub-windsplat atlas-unpack canopy.wsa restored.ply

# Progressive multi-layer LOD streaming (WSAP)
./target/release/sub-windsplat atlas-pack-lod asset.ply asset.wsap --layers 0.15,0.35,0.50
./target/release/sub-windsplat atlas-info-lod asset.wsap
./target/release/sub-windsplat atlas-verify-lod asset.wsap
./target/release/sub-windsplat atlas-unpack-lod --max-layer 0 asset.wsap layer0.ply

# Run the 100,000-Gaussian AtlasLC (WSA1 + WSAP) benchmark & gate check
./target/release/sub-windsplat atlas-bench --assert-gates
```

- **C99 FFI (`sub_windsplat.h`, unchanged `SONAME libsub_windsplat.so.0`):** `sub_wsp_atlas_options_default()`, `sub_wsp_atlas_encode()`, `sub_wsp_atlas_info()`, `sub_wsp_atlas_decode()`, `sub_wsp_atlas_decode_ruzstd()`, `sub_wsp_atlas_free()`, plus progressive `WSAP` entry points `sub_wsp_atlas_lod_encode()`, `sub_wsp_atlas_lod_info()`, and zero-copy `sub_wsp_atlas_lod_extract_layer()`.
- **WebAssembly (`sub-windsplat-wasm`):** `AtlasDecoder` and incremental `ProgressiveAtlasDecoder` (pure-Rust `ruzstd`/`rANS`, `#![forbid(unsafe_code)]`, CI-verified with `wasm32 +simd128`) returning packed `Uint32Array`, flat `Float32Array` attributes, or raw post-entropy plane words + predictors for direct WebGPU upload.
- **WGPU (`sub-windsplat-wgpu`, 10/10 WGSL shaders `naga::Capabilities::empty()`):** `AtlasReconstructor` (`atlas_unpredict.wgsl` → coalesced 4-splat/thread `atlas_unpack.wgsl` → `atlas_dequant.wgsl` with progressive multi-layer append into 64-byte `RenderGaussian` storage buffers), `AtlasDepthSorter` (baseline WGSL radix depth sort for back-to-front 3DGS alpha blending), and `AtlasGpuEncoder` (GPU Stage 1–2 coarse-cell pruning & spherical key generation).

### Debian Packages

Release tags publish three Debian (`amd64`) packages: **`sub-windsplat`** (`/usr/bin/sub-windsplat`), **`libsubwindsplat0`** (`libsub_windsplat.so.0`, `Multi-Arch: same`), and **`libsubwindsplat-dev`** (`/usr/include/sub_windsplat.h`, `libsub_windsplat.a`, symlink, and `sub-windsplat.pc`).

### Reproducing Verification & SHA-256 Parity

```bash
cargo test --locked --workspace --all-features
cargo check --locked --no-default-features --features ruzstd -p sub-windsplat-core --target x86_64-unknown-none
cargo check --locked --no-default-features --features ruzstd -p sub-windsplat-core --target wasm32-unknown-unknown
cargo check --locked -p sub-windsplat-wgpu --target wasm32-unknown-unknown
cargo check --locked -p sub-windsplat-wasm --target wasm32-unknown-unknown

# Pin to one core on multi-CCD CPUs, then verify exact 4-stage encode parity on showa.wsp
taskset -c 0 ./target/release/wsp bench showa.wsp
./target/release/wsp unpack showa.wsp showa_frames
./target/release/wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --parallel --timeline showa_frames/timeline.tsv
./target/release/wsp track out3.wsp out4.wsp --level 9 --parallel
./target/release/wsp tree out4.wsp out5.wsp --level 9 --parallel
./target/release/wsp accelerate out5.wsp out6.wsp --level 9 --parallel
sha256sum showa.wsp out6.wsp && ./target/release/wsp verify out6.wsp
```

## Thanks & License

Huge thanks to [`@afterthewinddev`](https://x.com/afterthewinddev) and the [`waltwildwest/wind-splat`](https://github.com/waltwildwest/wind-splat) contributors for designing and open-sourcing WindSplat (`WSP2`–`WSP6`, reference codec, and sample streams) under MIT.

SubWindSplat is licensed under MITNC-1.1 — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
