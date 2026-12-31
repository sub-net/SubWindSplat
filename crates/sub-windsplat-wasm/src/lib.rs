//! Pure-Rust WebAssembly (`wasm-bindgen`) decoder for WindSplat (`WSP2`–`WSP6`) streams.
//!
//! Uses `sub-windsplat-core` with the `#![no_std]` pure-Rust `ruzstd` backend (zero C code).

#![forbid(unsafe_code)]

use sub_windsplat_core::atlas::{
    decode_atlas_planes_ruzstd, decode_atlas_raw_planes_ruzstd, inspect_atlas, AtlasHeader,
    DecodedAtlasPlanes, PlaneId, ProgressiveStreamDecoder, GPU_PLANE_OPACITY, GPU_PLANE_POS_X_HI,
    GPU_PLANE_POS_X_LO, GPU_PLANE_POS_Y_HI, GPU_PLANE_POS_Y_LO, GPU_PLANE_POS_Z_HI,
    GPU_PLANE_POS_Z_LO, GPU_PLANE_ROT_0, GPU_PLANE_ROT_1, GPU_PLANE_ROT_2, GPU_PLANE_ROT_3,
    GPU_PLANE_SCALE_X, GPU_PLANE_SCALE_Y, GPU_PLANE_SCALE_Z, GPU_PLANE_SH_DC_B, GPU_PLANE_SH_DC_G,
    GPU_PLANE_SH_DC_R,
};
use sub_windsplat_core::{Decoder, Error, RuzstdDecoder};
use wasm_bindgen::prelude::*;

/// Return the `sub-windsplat-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// WebAssembly streaming random-access WindSplat (`WSP2`–`WSP6`) decoder.
#[wasm_bindgen]
pub struct WspDecoder {
    inner: Decoder<Vec<u8>, RuzstdDecoder>,
}

impl WspDecoder {
    fn from_bytes_inner(bytes: Vec<u8>) -> Result<Self, Error> {
        let inner = Decoder::new(bytes, RuzstdDecoder::new())?;
        Ok(Self { inner })
    }

    fn decode_inner(&mut self, index: usize) -> Result<Vec<u8>, Error> {
        let bytes = self.inner.decode(index)?;
        Ok(bytes.to_vec())
    }

    fn verify_inner(&mut self) -> Result<(), Error> {
        let count = self.inner.index().len();
        for i in 0..count {
            let _ = self.inner.decode(i)?;
        }
        Ok(())
    }

    fn find_inner(&self, tick: u32) -> Result<usize, Error> {
        self.inner.find(tick)
    }

    fn entry_inner(&self, index: usize) -> Result<&sub_windsplat_core::Entry, Error> {
        self.inner
            .index()
            .get(index)
            .ok_or(Error::Invalid("Drawing index out of range"))
    }
}

#[inline]
fn to_js_error(err: Error) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[wasm_bindgen]
impl WspDecoder {
    /// Parse and validate a WindSplat (`WSP2`–`WSP6`) container from raw bytes.
    ///
    /// Takes ownership of the transferred `Uint8Array` buffer directly (zero extra clone).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<WspDecoder, JsValue> {
        Self::from_bytes_inner(bytes).map_err(to_js_error)
    }

    /// Number of drawings stored in the stream.
    #[wasm_bindgen]
    pub fn drawing_count(&self) -> usize {
        self.inner.index().len()
    }

    /// Registration grid width in pixels.
    #[wasm_bindgen]
    pub fn width(&self) -> u32 {
        self.inner.options().width
    }

    /// Registration grid height in pixels.
    #[wasm_bindgen]
    pub fn height(&self) -> u32 {
        self.inner.options().height
    }

    /// Record byte stride (`16` for registered splats, `32` for ordered splats).
    #[wasm_bindgen]
    pub fn stride(&self) -> u32 {
        self.inner.options().stride
    }

    /// Container format version (`2..=6`).
    #[wasm_bindgen]
    pub fn format_version(&self) -> u32 {
        self.inner.version()
    }

    /// Timeline ticks per second numerator.
    #[wasm_bindgen]
    pub fn fps_num(&self) -> u32 {
        self.inner.options().fps_num
    }

    /// Timeline ticks per second denominator.
    #[wasm_bindgen]
    pub fn fps_den(&self) -> u32 {
        self.inner.options().fps_den
    }

    /// Locate the drawing index covering timeline `tick`.
    #[wasm_bindgen]
    pub fn find(&self, tick: u32) -> Result<usize, JsValue> {
        self.find_inner(tick).map_err(to_js_error)
    }

    /// Number of splat records in drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_record_count(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index)
            .map(|e| e.count)
            .map_err(to_js_error)
    }

    /// Starting timeline tick of drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_tick(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index)
            .map(|e| e.timing.frame)
            .map_err(to_js_error)
    }

    /// Hold duration in ticks of drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_hold(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index)
            .map(|e| e.timing.hold)
            .map_err(to_js_error)
    }

    /// Decode drawing `index` into raw little-endian splat record bytes.
    #[wasm_bindgen]
    pub fn decode(&mut self, index: usize) -> Result<Vec<u8>, JsValue> {
        self.decode_inner(index).map_err(to_js_error)
    }

    /// Decode and CRC-verify every drawing in the stream.
    #[wasm_bindgen]
    pub fn verify(&mut self) -> Result<(), JsValue> {
        self.verify_inner().map_err(to_js_error)
    }
}

/// WebAssembly decoder for AtlasLC (`WSA1`) object-centric 3D Gaussian Splatting containers.
///
/// Backed by the `#![no_std]` pure-Rust `ruzstd` and `rANS` plane decoders in
/// `sub-windsplat-core::atlas` (zero `unsafe` code, zero C dependencies).
#[wasm_bindgen]
pub struct AtlasDecoder {
    bytes: Vec<u8>,
    header: AtlasHeader,
    gpu_predictors: [u32; 17],
}

fn gpu_plane_slot(id: PlaneId) -> Option<usize> {
    match id {
        PlaneId::PosXHi => Some(GPU_PLANE_POS_X_HI),
        PlaneId::PosXLo => Some(GPU_PLANE_POS_X_LO),
        PlaneId::PosYHi => Some(GPU_PLANE_POS_Y_HI),
        PlaneId::PosYLo => Some(GPU_PLANE_POS_Y_LO),
        PlaneId::PosZHi => Some(GPU_PLANE_POS_Z_HI),
        PlaneId::PosZLo => Some(GPU_PLANE_POS_Z_LO),
        PlaneId::ScaleX => Some(GPU_PLANE_SCALE_X),
        PlaneId::ScaleY => Some(GPU_PLANE_SCALE_Y),
        PlaneId::ScaleZ => Some(GPU_PLANE_SCALE_Z),
        PlaneId::Rot0 => Some(GPU_PLANE_ROT_0),
        PlaneId::Rot1 => Some(GPU_PLANE_ROT_1),
        PlaneId::Rot2 => Some(GPU_PLANE_ROT_2),
        PlaneId::Opacity => Some(GPU_PLANE_OPACITY),
        PlaneId::ShDcR => Some(GPU_PLANE_SH_DC_R),
        PlaneId::ShDcG => Some(GPU_PLANE_SH_DC_G),
        PlaneId::ShDcB => Some(GPU_PLANE_SH_DC_B),
        PlaneId::Rot3 => Some(GPU_PLANE_ROT_3),
        _ => None,
    }
}

impl AtlasDecoder {
    fn from_bytes_inner(bytes: Vec<u8>) -> Result<Self, Error> {
        let info = inspect_atlas(&bytes)?;
        let mut gpu_predictors = [0u32; 17];
        for entry in &info.planes {
            if let Some(slot) = gpu_plane_slot(entry.plane_id) {
                gpu_predictors[slot] = u32::from(entry.predictor as u8);
            }
        }
        Ok(Self {
            bytes,
            header: info.header,
            gpu_predictors,
        })
    }

    fn decode_planes_inner(&self) -> Result<DecodedAtlasPlanes, Error> {
        decode_atlas_planes_ruzstd(&self.bytes)
    }

    fn decode_packed_splats_inner(&self) -> Result<Vec<u32>, Error> {
        let planes = self.decode_planes_inner()?;
        Ok(pack_planes_to_flat_u32(&planes))
    }

    fn decode_gpu_plane_words_inner(&self) -> Result<Vec<u32>, Error> {
        Ok(self.decode_planes_inner()?.to_gpu_plane_words())
    }

    fn decode_raw_gpu_plane_words_inner(&self) -> Result<Vec<u32>, Error> {
        Ok(decode_atlas_raw_planes_ruzstd(&self.bytes)?.to_gpu_raw_plane_words())
    }

    fn decode_positions_inner(&self) -> Result<Vec<f32>, Error> {
        Ok(self.decode_planes_inner()?.unpack_positions_f32())
    }

    fn decode_attributes_inner(&self) -> Result<Vec<f32>, Error> {
        Ok(self.decode_planes_inner()?.unpack_attributes_f32())
    }

    fn verify_inner(&self) -> Result<(), Error> {
        let _ = self.decode_planes_inner()?;
        Ok(())
    }
}

/// Pack decoded quantized planes directly into a flat `4 * splat_count` `Vec<u32>`
/// (bit-identical to `DecodedAtlasPlanes::pack_gpu_splats_flat()` and `atlas_unpack.wgsl`)
/// without allocating an intermediate `Vec<GpuPackedSplat>`.
fn pack_planes_to_flat_u32(planes: &DecodedAtlasPlanes) -> Vec<u32> {
    let n = planes.header.splat_count as usize;
    let pos_bits = u32::from(planes.header.pos_bits);
    let is_pos16 = pos_bits == 16;
    let qmax = (1u32 << pos_bits) - 1;
    let half = qmax >> 1;
    let compact_rot = planes.header.compact_rot();
    let rot3 = planes.rot_3.as_deref();

    let px_hi = &planes.pos_x_hi[..n];
    let px_lo = &planes.pos_x_lo[..n];
    let py_hi = &planes.pos_y_hi[..n];
    let py_lo = &planes.pos_y_lo[..n];
    let pz_hi = &planes.pos_z_hi[..n];
    let pz_lo = &planes.pos_z_lo[..n];
    let sx_p = &planes.scale_x[..n];
    let sy_p = &planes.scale_y[..n];
    let sz_p = &planes.scale_z[..n];
    let r0_p = &planes.rot_0[..n];
    let r1_p = &planes.rot_1[..n];
    let r2_p = &planes.rot_2[..n];
    let op_p = &planes.opacity[..n];
    let dc_r_p = &planes.sh_dc_r[..n];
    let dc_g_p = &planes.sh_dc_g[..n];
    let dc_b_p = &planes.sh_dc_b[..n];

    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let px_raw = (u32::from(px_hi[i]) << 8) | u32::from(px_lo[i]);
        let py_raw = (u32::from(py_hi[i]) << 8) | u32::from(py_lo[i]);
        let pz_raw = (u32::from(pz_hi[i]) << 8) | u32::from(pz_lo[i]);

        let (px16, py16, pz16) = if is_pos16 {
            (px_raw, py_raw, pz_raw)
        } else {
            (
                (px_raw * 65535 + half) / qmax,
                (py_raw * 65535 + half) / qmax,
                (pz_raw * 65535 + half) / qmax,
            )
        };

        let sx = u32::from(sx_p[i]);
        let sy = u32::from(sy_p[i]);
        let sz = u32::from(sz_p[i]);

        let r0 = u32::from(r0_p[i]);
        let r1 = u32::from(r1_p[i]);
        let r2 = u32::from(r2_p[i]);

        let (k, c0, c1, c2) = if compact_rot {
            let k = (r0 & 1) | ((r1 & 1) << 1);
            (k, r0 >> 1, r1 >> 1, r2 & 0x7f)
        } else {
            let r3 = u32::from(rot3.map_or(0, |p| p[i]));
            let k = r3 & 3;
            let u0 = (r0 << 2) | ((r3 >> 2) & 3);
            let u1 = (r1 << 2) | ((r3 >> 4) & 3);
            let u2 = (r2 << 2) | ((r3 >> 6) & 3);
            (
                k,
                (u0 * 127 + 511) / 1023,
                (u1 * 127 + 511) / 1023,
                (u2 * 127 + 511) / 1023,
            )
        };
        let rot24 = k | (c0 << 2) | (c1 << 9) | (c2 << 16);

        let dc_r = u32::from(dc_r_p[i]);
        let dc_g = u32::from(dc_g_p[i]);
        let dc_b = u32::from(dc_b_p[i]);
        let op = u32::from(op_p[i]);

        out.push(px16 | (py16 << 16));
        out.push(pz16 | (sx << 16) | (sy << 24));
        out.push(sz | (rot24 << 8));
        out.push(dc_r | (dc_g << 8) | (dc_b << 16) | (op << 24));
    }
    out
}

#[wasm_bindgen]
impl AtlasDecoder {
    /// Parse and validate a `WSA1` atlas container from raw bytes (header, CRC32C, and plane table).
    ///
    /// Takes ownership of the transferred `Uint8Array` buffer directly.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<AtlasDecoder, JsValue> {
        Self::from_bytes_inner(bytes).map_err(to_js_error)
    }

    /// Number of 3D Gaussians stored in the atlas.
    #[wasm_bindgen]
    pub fn splat_count(&self) -> u32 {
        self.header.splat_count
    }

    /// 2D attribute atlas width in texels.
    #[wasm_bindgen]
    pub fn atlas_width(&self) -> u32 {
        self.header.atlas_width
    }

    /// 2D attribute atlas height in texels.
    #[wasm_bindgen]
    pub fn atlas_height(&self) -> u32 {
        self.header.atlas_height
    }

    /// `WSA1` container format version (`1`).
    #[wasm_bindgen]
    pub fn format_version(&self) -> u8 {
        self.header.version
    }

    /// Container feature/codec flags bitmask (`FLAG_HAS_SH1`, `FLAG_COMPACT_ROT_8BIT`,
    /// `FLAG_ZSTD_PLANES`, `FLAG_RANS_PLANES`).
    #[wasm_bindgen]
    pub fn flags(&self) -> u8 {
        self.header.flags
    }

    /// Position quantization bit depth (`12..=16`).
    #[wasm_bindgen]
    pub fn pos_bits(&self) -> u8 {
        self.header.pos_bits
    }

    /// Whether degree-1 spherical harmonics planes are present (`FLAG_HAS_SH1`).
    #[wasm_bindgen]
    pub fn has_sh1(&self) -> bool {
        self.header.has_sh1()
    }

    /// Whether compact 24-bit rotation planes are used (`FLAG_COMPACT_ROT_8BIT`).
    #[wasm_bindgen]
    pub fn compact_rot(&self) -> bool {
        self.header.compact_rot()
    }

    /// Metric position bounding box `[min_x, min_y, min_z, max_x, max_y, max_z]` (`Float32Array`).
    #[wasm_bindgen]
    pub fn pos_bounds(&self) -> Vec<f32> {
        vec![
            self.header.pos_min_m[0],
            self.header.pos_min_m[1],
            self.header.pos_min_m[2],
            self.header.pos_max_m[0],
            self.header.pos_max_m[1],
            self.header.pos_max_m[2],
        ]
    }

    /// Attribute dequantization bounds `[scale_log_min, scale_log_max, sh_min, sh_max, opacity_min, opacity_max]` (`Float32Array`).
    #[wasm_bindgen]
    pub fn scale_sh_bounds(&self) -> Vec<f32> {
        vec![
            self.header.scale_log_min,
            self.header.scale_log_max,
            self.header.sh_min,
            self.header.sh_max,
            self.header.opacity_min,
            self.header.opacity_max,
        ]
    }

    /// Bounding-box center `[cx, cy, cz]` in metres (`Float32Array`).
    #[wasm_bindgen]
    pub fn center_xyz_m(&self) -> Vec<f32> {
        self.header.center_xyz_m().to_vec()
    }

    /// Bounding sphere radius from the bounding-box center in metres.
    #[wasm_bindgen]
    pub fn radius_m(&self) -> f32 {
        self.header.radius_m()
    }

    /// Decode and pack all splats into a flat `Uint32Array` (`4 * splat_count` `u32` words)
    /// bit-identical to `sub-windsplat-wgpu`'s `atlas_unpack.wgsl` `array<vec4<u32>>` layout.
    #[wasm_bindgen]
    pub fn decode_packed_splats(&self) -> Result<Vec<u32>, JsValue> {
        self.decode_packed_splats_inner().map_err(to_js_error)
    }

    /// Decode quantized 2D attribute planes into contiguous little-endian `u32` words
    /// (`Uint32Array`) ready for direct upload into `atlas_unpack.wgsl`.
    #[wasm_bindgen]
    pub fn decode_gpu_plane_words(&self) -> Result<Vec<u32>, JsValue> {
        self.decode_gpu_plane_words_inner().map_err(to_js_error)
    }

    /// Decode raw post-entropy `W x H` attribute plane residuals into contiguous little-endian
    /// `u32` words (`Uint32Array`) ready for direct GPU 2D inverse prediction via
    /// `atlas_unpredict.wgsl` (zero CPU 2D unpredict).
    #[wasm_bindgen]
    pub fn decode_raw_gpu_plane_words(&self) -> Result<Vec<u32>, JsValue> {
        self.decode_raw_gpu_plane_words_inner().map_err(to_js_error)
    }

    /// Per-plane 2D predictor IDs (`17` entries indexed by `GPU_PLANE_*`:
    /// `0=RAW, 1=LEFT_DELTA, 2=MED_2D, 3=PAETH_2D`) for `atlas_unpredict.wgsl` (`Uint32Array`).
    #[wasm_bindgen]
    pub fn plane_predictors(&self) -> Vec<u32> {
        self.gpu_predictors.to_vec()
    }

    /// Decode Gaussian means into a flat `Float32Array` (`3 * splat_count` floats:
    /// `[x, y, z, ...]`, metres).
    #[wasm_bindgen]
    pub fn decode_positions(&self) -> Result<Vec<f32>, JsValue> {
        self.decode_positions_inner().map_err(to_js_error)
    }

    /// Decode full SH0 Gaussian attributes into a flat `Float32Array` (`14 * splat_count` floats:
    /// `[px, py, pz, sx, sy, sz, rw, rx, ry, rz, opacity, dc_r, dc_g, dc_b]` per splat).
    #[wasm_bindgen]
    pub fn decode_attributes(&self) -> Result<Vec<f32>, JsValue> {
        self.decode_attributes_inner().map_err(to_js_error)
    }

    /// Decompress and verify all planes in the `WSA1` container.
    #[wasm_bindgen]
    pub fn verify(&self) -> Result<(), JsValue> {
        self.verify_inner().map_err(to_js_error)
    }
}

/// Incremental WebAssembly streaming decoder for progressive LOD `WSAP` containers.
///
/// Push arbitrary HTTP / MoQ byte chunks via [`Self::push_chunk`]; as soon as Layer 0
/// arrives and passes CRC-32C validation, callers can decode and render Layer 0 immediately
/// while refinement layers continue downloading. Backed by pure-Rust `ruzstd` + `rANS`
/// with zero `unsafe` code.
#[wasm_bindgen]
pub struct ProgressiveAtlasDecoder {
    inner: ProgressiveStreamDecoder,
}

impl Default for ProgressiveAtlasDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgressiveAtlasDecoder {
    fn push_chunk_inner(&mut self, chunk: &[u8]) -> Result<usize, Error> {
        self.inner.push_bytes(chunk)
    }

    fn header_info_inner(&self) -> Result<Vec<u32>, Error> {
        let h = self
            .inner
            .header()
            .ok_or(Error::Invalid("WSAP header not yet received"))?;
        let mut out = Vec::with_capacity(7 + h.layers.len() * 2);
        out.push(u32::from(h.version));
        out.push(u32::from(h.layer_count));
        out.push(u32::from(h.flags));
        out.push(h.total_splat_count);
        out.push(h.total_bytes);
        out.push(u32::from(h.base_flags));
        out.push(u32::from(h.pos_bits));
        for l in &h.layers {
            out.push(l.splat_count);
            out.push(l.byte_len);
        }
        Ok(out)
    }

    fn layer_slice(&self, layer_idx: usize) -> Result<&[u8], Error> {
        self.inner
            .layer_bytes(layer_idx)
            .ok_or(Error::Invalid("WSAP layer not yet available"))
    }

    fn layer_predictors_inner(&self, layer_idx: usize) -> Result<Vec<u32>, Error> {
        let info = inspect_atlas(self.layer_slice(layer_idx)?)?;
        let mut preds = [0u32; 17];
        for entry in &info.planes {
            if let Some(slot) = gpu_plane_slot(entry.plane_id) {
                preds[slot] = u32::from(entry.predictor as u8);
            }
        }
        Ok(preds.to_vec())
    }

    fn decode_layer_raw_gpu_plane_words_inner(&self, layer_idx: usize) -> Result<Vec<u32>, Error> {
        Ok(decode_atlas_raw_planes_ruzstd(self.layer_slice(layer_idx)?)?.to_gpu_raw_plane_words())
    }

    fn decode_layer_packed_splats_inner(&self, layer_idx: usize) -> Result<Vec<u32>, Error> {
        let planes = decode_atlas_planes_ruzstd(self.layer_slice(layer_idx)?)?;
        Ok(pack_planes_to_flat_u32(&planes))
    }

    fn decode_layer_positions_inner(&self, layer_idx: usize) -> Result<Vec<f32>, Error> {
        let planes = decode_atlas_planes_ruzstd(self.layer_slice(layer_idx)?)?;
        Ok(planes.unpack_positions_f32())
    }

    fn decode_layer_attributes_inner(&self, layer_idx: usize) -> Result<Vec<f32>, Error> {
        let planes = decode_atlas_planes_ruzstd(self.layer_slice(layer_idx)?)?;
        Ok(planes.unpack_attributes_f32())
    }
}

#[wasm_bindgen]
impl ProgressiveAtlasDecoder {
    /// Create a new empty progressive `WSAP` stream decoder.
    #[wasm_bindgen(constructor)]
    pub fn new() -> ProgressiveAtlasDecoder {
        ProgressiveAtlasDecoder {
            inner: ProgressiveStreamDecoder::new(),
        }
    }

    /// Push the next downloaded byte chunk into the stream.
    ///
    /// Returns the number of CRC-verified layers ready to decode.
    #[wasm_bindgen]
    pub fn push_chunk(&mut self, chunk: &[u8]) -> Result<usize, JsValue> {
        self.push_chunk_inner(chunk).map_err(to_js_error)
    }

    /// Whether the `WSAP` header and layer table have been received and verified.
    #[wasm_bindgen]
    pub fn has_header(&self) -> bool {
        self.inner.header().is_some()
    }

    /// Whether all layers of the `WSAP` stream have arrived and passed CRC-32C validation.
    #[wasm_bindgen]
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Number of layers declared in the `WSAP` header (`0` until header arrives).
    #[wasm_bindgen]
    pub fn layer_count(&self) -> u8 {
        self.inner.header().map_or(0, |h| h.layer_count)
    }

    /// Total splat count across all layers (`0` until header arrives).
    #[wasm_bindgen]
    pub fn total_splat_count(&self) -> u32 {
        self.inner.header().map_or(0, |h| h.total_splat_count)
    }

    /// Total stream byte size (`0` until header arrives).
    #[wasm_bindgen]
    pub fn total_bytes(&self) -> u32 {
        self.inner.header().map_or(0, |h| h.total_bytes)
    }

    /// Total number of CRC-verified layers received so far (`0..=layer_count`).
    #[wasm_bindgen]
    pub fn completed_layer_count(&self) -> usize {
        self.inner.completed_layer_count()
    }

    /// Number of unconsumed layers queued for [`Self::take_next_layer_bytes`].
    #[wasm_bindgen]
    pub fn ready_layer_count(&self) -> usize {
        self.inner.ready_layer_count()
    }

    /// Compact `Uint32Array` summary of the parsed `WSAP` header:
    /// `[version, layer_count, flags, total_splat_count, total_bytes, base_flags, pos_bits,
    ///   layer0_splats, layer0_bytes, ...]`.
    #[wasm_bindgen]
    pub fn header_info(&self) -> Result<Vec<u32>, JsValue> {
        self.header_info_inner().map_err(to_js_error)
    }

    /// Splat count in layer `layer_idx`.
    #[wasm_bindgen]
    pub fn layer_splat_count(&self, layer_idx: usize) -> Result<u32, JsValue> {
        let h = self
            .inner
            .header()
            .ok_or_else(|| to_js_error(Error::Invalid("WSAP header not yet received")))?;
        h.layers
            .get(layer_idx)
            .map(|l| l.splat_count)
            .ok_or_else(|| to_js_error(Error::Invalid("WSAP layer index out of range")))
    }

    /// Embedded `WSA1` header geometry `[atlas_width, atlas_height, splat_count, flags, pos_bits]`
    /// for completed layer `layer_idx`.
    #[wasm_bindgen]
    pub fn layer_atlas_dimensions(&self, layer_idx: usize) -> Result<Vec<u32>, JsValue> {
        let info = inspect_atlas(self.layer_slice(layer_idx).map_err(to_js_error)?)
            .map_err(to_js_error)?;
        let h = info.header;
        Ok(vec![
            h.atlas_width,
            h.atlas_height,
            h.splat_count,
            u32::from(h.flags),
            u32::from(h.pos_bits),
        ])
    }

    /// Metric position bounds `[min_x, min_y, min_z, max_x, max_y, max_z]` for completed layer `layer_idx`.
    #[wasm_bindgen]
    pub fn layer_pos_bounds(&self, layer_idx: usize) -> Result<Vec<f32>, JsValue> {
        let info = inspect_atlas(self.layer_slice(layer_idx).map_err(to_js_error)?)
            .map_err(to_js_error)?;
        let h = info.header;
        Ok(vec![
            h.pos_min_m[0],
            h.pos_min_m[1],
            h.pos_min_m[2],
            h.pos_max_m[0],
            h.pos_max_m[1],
            h.pos_max_m[2],
        ])
    }

    /// Attribute dequantization bounds `[scale_log_min, scale_log_max, sh_min, sh_max, opacity_min, opacity_max]`
    /// for completed layer `layer_idx`.
    #[wasm_bindgen]
    pub fn layer_scale_sh_bounds(&self, layer_idx: usize) -> Result<Vec<f32>, JsValue> {
        let info = inspect_atlas(self.layer_slice(layer_idx).map_err(to_js_error)?)
            .map_err(to_js_error)?;
        let h = info.header;
        Ok(vec![
            h.scale_log_min,
            h.scale_log_max,
            h.sh_min,
            h.sh_max,
            h.opacity_min,
            h.opacity_max,
        ])
    }

    /// 17-element `Uint32Array` of 2D predictor IDs for `atlas_unpredict.wgsl` on completed layer `layer_idx`.
    #[wasm_bindgen]
    pub fn layer_predictors(&self, layer_idx: usize) -> Result<Vec<u32>, JsValue> {
        self.layer_predictors_inner(layer_idx).map_err(to_js_error)
    }

    /// Decode raw post-entropy `W x H` plane words (`Uint32Array`) for completed layer `layer_idx`
    /// ready for GPU `atlas_unpredict.wgsl`.
    #[wasm_bindgen]
    pub fn decode_layer_raw_gpu_plane_words(&self, layer_idx: usize) -> Result<Vec<u32>, JsValue> {
        self.decode_layer_raw_gpu_plane_words_inner(layer_idx)
            .map_err(to_js_error)
    }

    /// Decode completed layer `layer_idx` directly into packed `4 * N` `u32` splats (`Uint32Array`).
    #[wasm_bindgen]
    pub fn decode_layer_packed_splats(&self, layer_idx: usize) -> Result<Vec<u32>, JsValue> {
        self.decode_layer_packed_splats_inner(layer_idx)
            .map_err(to_js_error)
    }

    /// Decode completed layer `layer_idx` positions into `3 * N` `f32` (`Float32Array`).
    #[wasm_bindgen]
    pub fn decode_layer_positions(&self, layer_idx: usize) -> Result<Vec<f32>, JsValue> {
        self.decode_layer_positions_inner(layer_idx)
            .map_err(to_js_error)
    }

    /// Decode completed layer `layer_idx` SH0 attributes into `14 * N` `f32` (`Float32Array`).
    #[wasm_bindgen]
    pub fn decode_layer_attributes(&self, layer_idx: usize) -> Result<Vec<f32>, JsValue> {
        self.decode_layer_attributes_inner(layer_idx)
            .map_err(to_js_error)
    }

    /// Pop the next ready embedded `WSA1` layer payload bytes from the streaming queue.
    #[wasm_bindgen]
    pub fn take_next_layer_bytes(&mut self) -> Option<Vec<u8>> {
        self.inner.take_next_layer_bytes().map(|(_, bytes)| bytes)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use sub_windsplat_core::{
        accelerate_with, encode_with, track_with, tree_with, Drawing, Options, Point, Timing,
        TrackOptions, TreeOptions, ZstdCodec,
    };

    fn make_registered_frame(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for y in (0..h.min(32)).step_by(4) {
            for x in (0..w.min(32)).step_by(4) {
                let p = Point {
                    x: (x * 16 + 8) as u16,
                    y: (y * 16 + 8) as u16,
                    z: (50_000u32.saturating_sub(y * 100 + x * 7 + seed * 13)) as u16,
                    dx: 128u8.wrapping_add(((x + seed) % 7) as u8),
                    dy: 128u8.wrapping_sub(((y + seed) % 5) as u8),
                    major: 16,
                    minor: 12,
                    angle: ((x * 5 + y * 3 + seed * 11) & 0xff) as u8,
                    thickness: 8,
                    r: ((x * 9 + seed * 17) & 0xff) as u8,
                    g: ((y * 11 + seed * 23) & 0xff) as u8,
                    b: (((x + y) * 7 + seed * 5) & 0xff) as u8,
                    a: 255,
                };
                let mut rec = [0u8; 16];
                p.write_le_bytes(&mut rec);
                out.extend_from_slice(&rec);
            }
        }
        out
    }

    #[test]
    fn wasm_decoder_roundtrips_wsp6_stream() {
        let opts = Options {
            stride: 16,
            width: 64,
            height: 64,
            group: 4,
            level: 3,
            motion: true,
            lattice: true,
            ..Options::default()
        };
        let frames: Vec<Drawing> = (0..3u32)
            .map(|i| Drawing {
                timing: Timing {
                    frame: i * 2,
                    hold: 2,
                    lens: [24.0, 0.0, 0.0, 1.0],
                },
                records: make_registered_frame(64, 64, i),
                cut: false,
            })
            .collect();

        let mut z = ZstdCodec::new().unwrap();
        let mut wsp3 = Vec::new();
        encode_with(
            &mut wsp3,
            &opts,
            frames.len() as u32,
            |i| Ok(frames[i as usize].clone()),
            &mut z,
        )
        .unwrap();
        let mut wsp4 = Vec::new();
        track_with(
            &mut wsp4,
            wsp3.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TrackOptions {
                level: 3,
                tight: false,
                cuts: Vec::new(),
            },
            None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
        )
        .unwrap();
        let mut wsp5 = Vec::new();
        tree_with(
            &mut wsp5,
            wsp4.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TreeOptions {
                level: 3,
                tight: false,
            },
        )
        .unwrap();
        let mut wsp6 = Vec::new();
        accelerate_with(
            &mut wsp6,
            wsp5.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TreeOptions {
                level: 3,
                tight: false,
            },
        )
        .unwrap();

        let mut dec = WspDecoder::from_bytes_inner(wsp6).unwrap();
        assert_eq!(dec.drawing_count(), 3);
        assert_eq!(dec.width(), 64);
        assert_eq!(dec.height(), 64);
        assert_eq!(dec.stride(), 16);
        assert_eq!(dec.format_version(), 6);
        assert_eq!(dec.find_inner(3).unwrap(), 1);
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        dec.verify_inner().unwrap();
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(dec.decode_inner(i).unwrap(), frame.records);
        }
    }

    #[test]
    fn wasm_atlas_decoder_roundtrips_zstd_and_rans_containers() {
        use sub_windsplat_core::atlas::{
            decode_atlas, decode_atlas_planes, decode_atlas_raw_planes, encode_atlas,
            generate_synthetic_canopy_asset, AtlasOptions, PlaneCodec, FLAG_COMPACT_ROT_8BIT,
            FLAG_RANS_PLANES, FLAG_ZSTD_PLANES,
        };

        let splats = generate_synthetic_canopy_asset(256, 42, false);

        for (codec, compact_rot, pos_bits, expected_flag) in [
            (PlaneCodec::Zstd, false, 16u8, FLAG_ZSTD_PLANES),
            (
                PlaneCodec::Rans,
                true,
                14u8,
                FLAG_RANS_PLANES | FLAG_COMPACT_ROT_8BIT,
            ),
        ] {
            let opts = AtlasOptions {
                plane_codec: codec,
                compact_rot,
                pos_bits,
                retention_ratio: 1.0,
                ..AtlasOptions::default()
            };
            let (encoded, info) = encode_atlas(&splats, &opts).unwrap();
            let ref_planes = decode_atlas_planes(&encoded).unwrap();
            let ref_raw = decode_atlas_raw_planes(&encoded).unwrap();
            let ref_decoded = decode_atlas(&encoded).unwrap();

            let dec = AtlasDecoder::from_bytes_inner(encoded).unwrap();
            assert_eq!(dec.splat_count(), info.header.splat_count);
            assert_eq!(dec.atlas_width(), info.header.atlas_width);
            assert_eq!(dec.atlas_height(), info.header.atlas_height);
            assert_eq!(dec.format_version(), 1);
            assert_eq!(dec.flags(), expected_flag);
            assert_eq!(dec.pos_bits(), pos_bits);
            assert!(!dec.has_sh1());
            assert_eq!(dec.compact_rot(), compact_rot);

            let pos_bounds = dec.pos_bounds();
            assert_eq!(pos_bounds.len(), 6);
            assert_eq!(&pos_bounds[..3], &info.header.pos_min_m);
            assert_eq!(&pos_bounds[3..], &info.header.pos_max_m);

            let scale_sh = dec.scale_sh_bounds();
            assert_eq!(scale_sh.len(), 6);
            assert_eq!(scale_sh[0], info.header.scale_log_min);
            assert_eq!(scale_sh[1], info.header.scale_log_max);
            assert_eq!(scale_sh[2], info.header.sh_min);
            assert_eq!(scale_sh[3], info.header.sh_max);
            assert_eq!(scale_sh[4], info.header.opacity_min);
            assert_eq!(scale_sh[5], info.header.opacity_max);
            assert_eq!(dec.center_xyz_m(), info.header.center_xyz_m().to_vec());
            assert!((dec.radius_m() - info.header.radius_m()).abs() <= 1e-6);

            dec.verify_inner().unwrap();

            let packed = dec.decode_packed_splats_inner().unwrap();
            assert_eq!(packed.len(), dec.splat_count() as usize * 4);
            assert_eq!(packed, ref_planes.pack_gpu_splats_flat());

            let plane_words = dec.decode_gpu_plane_words_inner().unwrap();
            assert_eq!(plane_words, ref_planes.to_gpu_plane_words());

            let raw_words = dec.decode_raw_gpu_plane_words_inner().unwrap();
            assert_eq!(raw_words, ref_raw.to_gpu_raw_plane_words());
            assert_eq!(
                dec.plane_predictors(),
                ref_raw.gpu_plane_predictors().to_vec()
            );

            let positions = dec.decode_positions_inner().unwrap();
            assert_eq!(positions.len(), dec.splat_count() as usize * 3);
            for (i, s) in ref_decoded.splats.iter().enumerate() {
                assert_eq!(&positions[i * 3..i * 3 + 3], &s.pos);
            }

            let attrs = dec.decode_attributes_inner().unwrap();
            assert_eq!(attrs, ref_decoded.to_flat_f32());
        }

        // Reject corrupt header/magic cleanly.
        assert!(AtlasDecoder::from_bytes_inner(b"BAD!1234".to_vec()).is_err());
    }

    #[test]
    fn wasm_progressive_atlas_decoder_streams_chunks_and_decodes_layers() {
        use sub_windsplat_core::atlas::{
            decode_atlas_planes, decode_atlas_raw_planes, encode_progressive_atlas,
            extract_progressive_layer, generate_synthetic_canopy_asset, ProgressiveAtlasOptions,
        };

        let splats = generate_synthetic_canopy_asset(640, 123, false);
        let opts = ProgressiveAtlasOptions::default();
        let (wsap, info) = encode_progressive_atlas(&splats, &opts).unwrap();

        let mut dec = ProgressiveAtlasDecoder::new();
        assert!(!dec.has_header());
        assert!(!dec.is_complete());

        let mut saw_layer0_early = false;
        for chunk in wsap.chunks(257) {
            dec.push_chunk_inner(chunk).unwrap();
            if dec.completed_layer_count() >= 1 && !dec.is_complete() {
                saw_layer0_early = true;
            }
        }
        assert!(
            saw_layer0_early,
            "Layer 0 must become ready before stream completes"
        );
        assert!(dec.has_header());
        assert!(dec.is_complete());
        assert_eq!(dec.layer_count(), 3);
        assert_eq!(dec.total_splat_count(), info.header.total_splat_count);
        assert_eq!(dec.total_bytes(), wsap.len() as u32);
        assert_eq!(dec.completed_layer_count(), 3);

        let hinfo = dec.header_info_inner().unwrap();
        assert_eq!(hinfo[0], 1);
        assert_eq!(hinfo[1], 3);
        assert_eq!(hinfo[3], info.header.total_splat_count);

        for layer_idx in 0..3 {
            let ref_layer = extract_progressive_layer(&wsap, layer_idx).unwrap();
            let ref_raw = decode_atlas_raw_planes(ref_layer).unwrap();
            let ref_planes = decode_atlas_planes(ref_layer).unwrap();

            assert_eq!(
                dec.layer_predictors_inner(layer_idx).unwrap(),
                ref_raw.gpu_plane_predictors().to_vec()
            );
            assert_eq!(
                dec.decode_layer_raw_gpu_plane_words_inner(layer_idx)
                    .unwrap(),
                ref_raw.to_gpu_raw_plane_words()
            );
            assert_eq!(
                dec.decode_layer_packed_splats_inner(layer_idx).unwrap(),
                ref_planes.pack_gpu_splats_flat()
            );
            assert_eq!(
                dec.decode_layer_positions_inner(layer_idx).unwrap(),
                ref_planes.unpack_positions_f32()
            );
            assert_eq!(
                dec.decode_layer_attributes_inner(layer_idx).unwrap(),
                ref_planes.unpack_attributes_f32()
            );
        }
    }
}
