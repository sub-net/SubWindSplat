//! Progressive LOD Streaming (`WSAP` v1, inspired by `arxiv:2609.18624`).
//!
//! Partitions pruned 3DGS splats into `1..=8` disjoint progressive layers where **Layer 0**
//! prioritizes one highest-importance representative from every occupied exterior boundary
//! coarse cell (retaining `>= 90%` of the 3D exterior silhouette in `<= 25%` of total bytes)
//! and **Layers 1..L-1** stream incremental detail refinements.
//!
//! Every layer payload inside `WSAP` is a complete, standard `WSA1` v1 container so all
//! existing SIMD predictors, Zstd/`ruzstd`/rANS decoders, and WGPU `atlas_unpredict ->
//! atlas_unpack -> atlas_dequant` compute shaders work directly on every layer.
//!
//! # Wire Format (`WSAP` v1, little-endian, CRC-32C)
//!
//! ```text
//! Header (32 bytes fixed):
//!   [0..4]   magic:             [u8; 4] = *b"WSAP"
//!   [4]      version:           u8      = 1
//!   [5]      layer_count:       u8      // 1..=8
//!   [6..8]   flags:             u16     // 0 (reserved)
//!   [8..12]  total_splat_count: u32     // sum(layer.splat_count), 1..=MAX_RECORDS
//!   [12..16] total_bytes:       u32     // complete WSAP container length in bytes
//!   [16]     base_flags:        u8      // WSA1 flags of Layer 0
//!   [17]     pos_bits:          u8      // WSA1 pos_bits (12..=16)
//!   [18..20] reserved0:         u16     = 0
//!   [20..24] reserved1:         u32     = 0
//!   [24..28] reserved2:         u32     = 0
//!   [28..32] header_crc32:      u32     // CRC-32C over bytes [0..28]
//!
//! Layer Table (layer_count * 20 bytes, starting at offset 32):
//!   [0]      layer_index:       u8      // 0..layer_count
//!   [1..4]   reserved:          [u8; 3] = [0, 0, 0]
//!   [4..8]   byte_offset:       u32     // contiguous offset from byte 0
//!   [8..12]  byte_len:          u32     // byte length of embedded WSA1 payload
//!   [12..16] splat_count:       u32     // splats in this layer (>= 1)
//!   [16..20] layer_crc32:       u32     // CRC-32C over embedded WSA1 bytes
//!
//! Layer Payloads:
//!   [layer_0 WSA1 bytes][layer_1 WSA1 bytes]...
//! ```

use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Error, Result};
use crate::wire::MAX_RECORDS;

use super::prune::prune_local_competition_detailed;
use super::sort::spherical_sort_2d_indexed;
use super::wire::{crc32c, read_atlas_header, ATLAS_HEADER_SIZE};
use super::{AtlasOptions, Gaussian3D, NoZstdCodec};

/// Container magic for progressive multi-layer `WSAP` streams.
pub const PROGRESSIVE_MAGIC: [u8; 4] = *b"WSAP";
/// Progressive container version.
pub const PROGRESSIVE_VERSION: u8 = 1;
/// Fixed header size in bytes (little-endian).
pub const PROGRESSIVE_HEADER_SIZE: usize = 32;
/// Fixed size in bytes of each layer-table entry.
pub const PROGRESSIVE_LAYER_ENTRY_SIZE: usize = 20;
/// Maximum number of progressive LOD layers per `WSAP` container.
pub const MAX_PROGRESSIVE_LAYERS: usize = 8;
/// Maximum allowed `WSAP` container byte length (`64 MiB`), preventing untrusted OOM DoS from
/// crafted `total_bytes` headers while comfortably exceeding any valid `MAX_RECORDS` container.
pub const MAX_PROGRESSIVE_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum prefix byte length (`32 + MAX_PROGRESSIVE_LAYERS * 20 = 192` bytes).
const MAX_PROGRESSIVE_PREFIX_BYTES: usize =
    PROGRESSIVE_HEADER_SIZE + MAX_PROGRESSIVE_LAYERS * PROGRESSIVE_LAYER_ENTRY_SIZE;

/// Options for progressive silhouette-first multi-layer `WSAP` encoding.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressiveAtlasOptions {
    /// Target fraction weights per layer (`1..=8` positive finite entries; normalized to sum to 1).
    /// Default: `[0.15, 0.35, 0.50]` (Layer 0 = 15% silhouette base, Layer 1 = +35%, Layer 2 = +50%).
    pub layer_fractions: Vec<f32>,
    /// Underlying AtlasLC options (Stage 1 total budget/pruning + Stage 3 codec/quantization).
    pub base_options: AtlasOptions,
}

impl Default for ProgressiveAtlasOptions {
    fn default() -> Self {
        Self {
            layer_fractions: vec![0.15, 0.35, 0.50],
            base_options: AtlasOptions::default(),
        }
    }
}

/// One 20-byte layer directory row inside a `WSAP` container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgressiveLayerEntry {
    pub layer_index: u8,
    pub byte_offset: u32,
    pub byte_len: u32,
    pub splat_count: u32,
    pub layer_crc32: u32,
}

impl ProgressiveLayerEntry {
    fn write_le(&self, out: &mut Vec<u8>) {
        out.push(self.layer_index);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&self.byte_offset.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.extend_from_slice(&self.splat_count.to_le_bytes());
        out.extend_from_slice(&self.layer_crc32.to_le_bytes());
    }
}

/// Parsed and validated `WSAP` header + layer table (readable from just the first
/// `32 + layer_count * 20` bytes of a stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressiveAtlasHeader {
    pub version: u8,
    pub layer_count: u8,
    pub flags: u16,
    pub total_splat_count: u32,
    pub total_bytes: u32,
    pub base_flags: u8,
    pub pos_bits: u8,
    pub header_crc32: u32,
    pub layers: Vec<ProgressiveLayerEntry>,
}

impl ProgressiveAtlasHeader {
    /// Total byte length of the 32-byte header plus layer table (`32 + layer_count * 20`).
    #[inline]
    pub fn prefix_bytes(&self) -> usize {
        PROGRESSIVE_HEADER_SIZE + usize::from(self.layer_count) * PROGRESSIVE_LAYER_ENTRY_SIZE
    }
}

/// Summary statistics returned by progressive `WSAP` encoders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressiveAtlasInfo {
    pub header: ProgressiveAtlasHeader,
    pub input_splat_count: u32,
    pub occupied_cells: u32,
    pub boundary_cells_total: u32,
    pub boundary_cells_retained: u32,
    pub layer0_boundary_cells_retained: u32,
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Parse and validate the 32-byte `WSAP` header AND its `layer_count * 20`-byte layer table.
///
/// Only requires the prefix (`32 + layer_count * 20` bytes), so HTTP Range or streaming clients
/// can inspect all layer offsets and sizes before payloads finish arriving.
pub fn read_progressive_header(data: &[u8]) -> Result<ProgressiveAtlasHeader> {
    check(
        data.len() >= PROGRESSIVE_HEADER_SIZE,
        "Truncated WSAP header",
    )?;
    check(data[0..4] == PROGRESSIVE_MAGIC, "Invalid WSAP magic")?;
    let expected_crc = read_u32_le(data, 28);
    let actual_crc = crc32c(&data[0..28]);
    check(actual_crc == expected_crc, "Invalid WSAP header CRC32C")?;

    let version = data[4];
    check(version == PROGRESSIVE_VERSION, "Unsupported WSAP version")?;
    let layer_count = data[5];
    check(
        layer_count >= 1 && usize::from(layer_count) <= MAX_PROGRESSIVE_LAYERS,
        "Invalid WSAP layer_count (expected 1..=8)",
    )?;
    let flags = read_u16_le(data, 6);
    check(flags == 0, "Unknown WSAP flags")?;
    let total_splat_count = read_u32_le(data, 8);
    check(
        total_splat_count > 0 && total_splat_count <= MAX_RECORDS,
        "Invalid WSAP total_splat_count",
    )?;
    let total_bytes = read_u32_le(data, 12);
    let base_flags = data[16];
    let pos_bits = data[17];
    check(
        (12..=16).contains(&pos_bits),
        "Invalid WSAP pos_bits (expected 12..=16)",
    )?;
    check(
        read_u16_le(data, 18) == 0 && read_u32_le(data, 20) == 0 && read_u32_le(data, 24) == 0,
        "Non-zero WSAP reserved header bytes",
    )?;

    let prefix_len =
        PROGRESSIVE_HEADER_SIZE + usize::from(layer_count) * PROGRESSIVE_LAYER_ENTRY_SIZE;
    check(data.len() >= prefix_len, "Truncated WSAP layer table")?;
    check(
        total_bytes <= MAX_PROGRESSIVE_BYTES
            && usize::try_from(total_bytes).is_ok_and(|tb| tb >= prefix_len),
        "Invalid WSAP total_bytes",
    )?;

    let mut layers = Vec::with_capacity(usize::from(layer_count));
    let mut expected_offset = prefix_len as u64;
    let mut sum_splats = 0u64;

    for i in 0..usize::from(layer_count) {
        let off = PROGRESSIVE_HEADER_SIZE + i * PROGRESSIVE_LAYER_ENTRY_SIZE;
        let layer_index = data[off];
        check(
            usize::from(layer_index) == i,
            "Invalid WSAP layer_index sequence",
        )?;
        check(
            data[off + 1] == 0 && data[off + 2] == 0 && data[off + 3] == 0,
            "Non-zero WSAP layer table reserved bytes",
        )?;
        let byte_offset = read_u32_le(data, off + 4);
        let byte_len = read_u32_le(data, off + 8);
        let splat_count = read_u32_le(data, off + 12);
        let layer_crc32 = read_u32_le(data, off + 16);

        check(
            u64::from(byte_offset) == expected_offset,
            "Non-contiguous WSAP layer byte_offset",
        )?;
        check(
            (byte_len as usize) >= ATLAS_HEADER_SIZE,
            "WSAP layer byte_len smaller than WSA1 header",
        )?;
        check(splat_count > 0, "Empty WSAP layer splat_count")?;

        expected_offset = expected_offset
            .checked_add(u64::from(byte_len))
            .ok_or(Error::Invalid("WSAP layer offset overflow"))?;
        sum_splats = sum_splats
            .checked_add(u64::from(splat_count))
            .ok_or(Error::Invalid("WSAP splat_count overflow"))?;

        layers.push(ProgressiveLayerEntry {
            layer_index,
            byte_offset,
            byte_len,
            splat_count,
            layer_crc32,
        });
    }

    check(
        expected_offset == u64::from(total_bytes),
        "WSAP layer sizes do not match total_bytes",
    )?;
    check(
        sum_splats == u64::from(total_splat_count),
        "WSAP layer splat_counts do not match total_splat_count",
    )?;

    Ok(ProgressiveAtlasHeader {
        version,
        layer_count,
        flags,
        total_splat_count,
        total_bytes,
        base_flags,
        pos_bits,
        header_crc32: expected_crc,
        layers,
    })
}

/// Zero-copy extraction and CRC-32C verification of layer `layer_idx`'s embedded `WSA1` slice.
///
/// Works on partial prefixes as long as all bytes through `layer_idx` have arrived (ideal for
/// HTTP Range / progressive streaming).
pub fn extract_progressive_layer(data: &[u8], layer_idx: usize) -> Result<&[u8]> {
    let header = read_progressive_header(data)?;
    check(
        data.len() <= header.total_bytes as usize,
        "Trailing bytes after WSAP container",
    )?;
    let entry = header
        .layers
        .get(layer_idx)
        .ok_or(Error::Invalid("WSAP layer index out of range"))?;
    let start = entry.byte_offset as usize;
    let end = start
        .checked_add(entry.byte_len as usize)
        .ok_or(Error::Invalid("WSAP layer slice overflow"))?;
    let slice = data
        .get(start..end)
        .ok_or(Error::Invalid("Truncated WSAP layer payload"))?;
    check(
        crc32c(slice) == entry.layer_crc32,
        "Invalid WSAP layer CRC32C",
    )?;
    let wsa_hdr = read_atlas_header(slice)?;
    check(
        wsa_hdr.splat_count == entry.splat_count,
        "WSAP layer splat_count mismatches embedded WSA1 header",
    )?;
    Ok(slice)
}

struct PartitionedLayers {
    layers: Vec<Vec<usize>>,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
    layer0_boundary_cells_retained: u32,
}

/// Partition `kept` into `layer_count` disjoint index lists, putting 1 representative per occupied
/// exterior boundary cell into Layer 0 first, then distributing remaining splats by importance.
fn partition_progressive_layers(
    splats: &[Gaussian3D],
    opts: &ProgressiveAtlasOptions,
) -> Result<PartitionedLayers> {
    let layer_count = opts.layer_fractions.len();
    check(
        (1..=MAX_PROGRESSIVE_LAYERS).contains(&layer_count),
        "Invalid layer_fractions length (expected 1..=8)",
    )?;
    let mut weight_sum = 0.0f64;
    for &f in &opts.layer_fractions {
        check(
            f.is_finite() && f > 0.0,
            "layer_fractions entries must be finite and > 0",
        )?;
        weight_sum += f64::from(f);
    }

    let detailed = prune_local_competition_detailed(splats, &opts.base_options);
    let total_kept = detailed.kept.len();
    check(
        total_kept >= layer_count,
        "Not enough kept splats for requested progressive layer_count",
    )?;

    // Compute exact per-layer integer budgets summing to `total_kept`, each >= 1.
    let mut budgets = vec![1usize; layer_count];
    let distributable = total_kept - layer_count;
    let mut assigned = 0usize;
    let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(layer_count);
    for (i, &w) in opts.layer_fractions.iter().enumerate() {
        let exact = (distributable as f64) * (f64::from(w) / weight_sum);
        let add = (exact as usize).min(distributable - assigned);
        budgets[i] += add;
        assigned += add;
        remainders.push((exact - (add as f64), i));
    }
    let rem = distributable.saturating_sub(assigned);
    if rem > 0 {
        remainders.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, idx) in remainders.iter().take(rem) {
            budgets[idx] += 1;
        }
    }

    let sw = opts.base_options.silhouette_weight.max(0.0);
    let mut boundary_reps: Vec<(f32, usize)> = Vec::new();
    let mut others: Vec<(f32, usize)> = Vec::new();
    for m in &detailed.kept {
        let weighted = m.importance * (1.0 + sw * m.boundary_score);
        if m.is_boundary_rep {
            boundary_reps.push((weighted, m.orig_idx));
        } else {
            others.push((weighted, m.orig_idx));
        }
    }
    boundary_reps.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    others.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Build global priority stream: all exterior boundary representatives FIRST, followed by
    // remaining kept splats ranked by weighted importance.
    let mut ordered_pool: Vec<usize> = Vec::with_capacity(total_kept);
    for &(_, idx) in &boundary_reps {
        ordered_pool.push(idx);
    }
    for &(_, idx) in &others {
        ordered_pool.push(idx);
    }

    let layer0_boundary_retained = boundary_reps.len().min(budgets[0]) as u32;
    let mut layers = Vec::with_capacity(layer_count);
    let mut cursor = 0usize;
    for &b in &budgets {
        layers.push(ordered_pool[cursor..cursor + b].to_vec());
        cursor += b;
    }

    Ok(PartitionedLayers {
        layers,
        occupied_cells: detailed.occupied_cells,
        boundary_cells_total: detailed.boundary_cells_total,
        boundary_cells_retained: detailed.boundary_cells_retained,
        layer0_boundary_cells_retained: layer0_boundary_retained,
    })
}

fn assemble_wsap_stream(
    layer_blobs: Vec<(u32, Vec<u8>)>,
    input_splat_count: u32,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
    layer0_boundary_cells_retained: u32,
) -> Result<(Vec<u8>, ProgressiveAtlasInfo)> {
    let layer_count = layer_blobs.len();
    check(
        (1..=MAX_PROGRESSIVE_LAYERS).contains(&layer_count),
        "Invalid layer_count",
    )?;
    let layer0_hdr = read_atlas_header(&layer_blobs[0].1)?;
    let prefix_len = PROGRESSIVE_HEADER_SIZE + layer_count * PROGRESSIVE_LAYER_ENTRY_SIZE;

    let mut entries = Vec::with_capacity(layer_count);
    let mut offset = prefix_len;
    let mut total_splats = 0u32;
    for (i, (splat_count, blob)) in layer_blobs.iter().enumerate() {
        let byte_offset =
            u32::try_from(offset).map_err(|_| Error::Invalid("WSAP offset overflow"))?;
        let byte_len =
            u32::try_from(blob.len()).map_err(|_| Error::Invalid("WSAP layer length overflow"))?;
        let layer_crc32 = crc32c(blob);
        entries.push(ProgressiveLayerEntry {
            layer_index: i as u8,
            byte_offset,
            byte_len,
            splat_count: *splat_count,
            layer_crc32,
        });
        offset = offset
            .checked_add(blob.len())
            .ok_or(Error::Invalid("WSAP total_bytes overflow"))?;
        total_splats = total_splats
            .checked_add(*splat_count)
            .ok_or(Error::Invalid("WSAP total_splat_count overflow"))?;
    }
    let total_bytes =
        u32::try_from(offset).map_err(|_| Error::Invalid("WSAP total_bytes overflow"))?;

    let mut hdr_buf = [0u8; PROGRESSIVE_HEADER_SIZE];
    hdr_buf[0..4].copy_from_slice(&PROGRESSIVE_MAGIC);
    hdr_buf[4] = PROGRESSIVE_VERSION;
    hdr_buf[5] = layer_count as u8;
    hdr_buf[6..8].copy_from_slice(&0u16.to_le_bytes());
    hdr_buf[8..12].copy_from_slice(&total_splats.to_le_bytes());
    hdr_buf[12..16].copy_from_slice(&total_bytes.to_le_bytes());
    hdr_buf[16] = layer0_hdr.flags;
    hdr_buf[17] = layer0_hdr.pos_bits;
    let header_crc32 = crc32c(&hdr_buf[0..28]);
    hdr_buf[28..32].copy_from_slice(&header_crc32.to_le_bytes());

    let mut out = Vec::with_capacity(offset);
    out.extend_from_slice(&hdr_buf);
    for e in &entries {
        e.write_le(&mut out);
    }
    for (_, blob) in layer_blobs {
        out.extend_from_slice(&blob);
    }

    let header = ProgressiveAtlasHeader {
        version: PROGRESSIVE_VERSION,
        layer_count: layer_count as u8,
        flags: 0,
        total_splat_count: total_splats,
        total_bytes,
        base_flags: layer0_hdr.flags,
        pos_bits: layer0_hdr.pos_bits,
        header_crc32,
        layers: entries,
    };

    Ok((
        out,
        ProgressiveAtlasInfo {
            header,
            input_splat_count,
            occupied_cells,
            boundary_cells_total,
            boundary_cells_retained,
            layer0_boundary_cells_retained,
        },
    ))
}

/// Encode `splats` into a multi-layer progressive `WSAP` container using a caller-supplied
/// [`FrameEncoder`].
pub fn encode_progressive_atlas_with<E: FrameEncoder>(
    splats: &[Gaussian3D],
    opts: &ProgressiveAtlasOptions,
    encoder: &mut E,
) -> Result<(Vec<u8>, ProgressiveAtlasInfo)> {
    check(!splats.is_empty(), "Input splat cloud is empty")?;
    check(
        splats.len() <= MAX_RECORDS as usize,
        "Input splat count exceeds MAX_RECORDS",
    )?;
    check(
        opts.base_options.retention_ratio.is_finite()
            && opts.base_options.retention_ratio > 0.0
            && opts.base_options.retention_ratio <= 1.0,
        "Invalid retention_ratio (expected in (0.0, 1.0])",
    )?;

    let part = partition_progressive_layers(splats, opts)?;
    let mut layer_blobs = Vec::with_capacity(part.layers.len());
    for indices in part.layers {
        let layout = spherical_sort_2d_indexed(splats, &indices);
        let (blob, info) = super::pack_indexed_atlas_with(
            splats,
            &layout.order,
            layout.width,
            layout.height,
            &opts.base_options,
            encoder,
        )?;
        layer_blobs.push((info.kept_splat_count, blob));
    }

    assemble_wsap_stream(
        layer_blobs,
        splats.len() as u32,
        part.occupied_cells,
        part.boundary_cells_total,
        part.boundary_cells_retained,
        part.layer0_boundary_cells_retained,
    )
}

/// Pure `#![no_std]` progressive `WSAP` encoder for `PlaneCodec::Rans` or `PlaneCodec::Raw`.
pub fn encode_progressive_atlas_no_zstd(
    splats: &[Gaussian3D],
    opts: &ProgressiveAtlasOptions,
) -> Result<(Vec<u8>, ProgressiveAtlasInfo)> {
    let mut codec = NoZstdCodec;
    encode_progressive_atlas_with(splats, opts, &mut codec)
}

/// Encode `splats` into a multi-layer progressive `WSAP` container using native `libzstd`
/// (parallelized across planes under `rayon`).
#[cfg(feature = "zstd")]
pub fn encode_progressive_atlas(
    splats: &[Gaussian3D],
    opts: &ProgressiveAtlasOptions,
) -> Result<(Vec<u8>, ProgressiveAtlasInfo)> {
    check(!splats.is_empty(), "Input splat cloud is empty")?;
    check(
        splats.len() <= MAX_RECORDS as usize,
        "Input splat count exceeds MAX_RECORDS",
    )?;
    check(
        opts.base_options.retention_ratio.is_finite()
            && opts.base_options.retention_ratio > 0.0
            && opts.base_options.retention_ratio <= 1.0,
        "Invalid retention_ratio (expected in (0.0, 1.0])",
    )?;

    let part = partition_progressive_layers(splats, opts)?;
    let mut layer_blobs = Vec::with_capacity(part.layers.len());
    for indices in part.layers {
        let layout = spherical_sort_2d_indexed(splats, &indices);
        let (blob, info) = super::pack_indexed_atlas(
            splats,
            &layout.order,
            layout.width,
            layout.height,
            &opts.base_options,
        )?;
        layer_blobs.push((info.kept_splat_count, blob));
    }

    assemble_wsap_stream(
        layer_blobs,
        splats.len() as u32,
        part.occupied_cells,
        part.boundary_cells_total,
        part.boundary_cells_retained,
        part.layer0_boundary_cells_retained,
    )
}

/// Incremental streaming `WSAP` chunk decoder for HTTP/3, MoQ, or browser `ReadableStream`
/// consumers.
///
/// Feed arbitrary byte chunks via [`Self::push_bytes`]. As soon as Layer 0's bytes finish
/// arriving, its CRC-32C and embedded `WSA1` header are validated immediately so callers can
/// decode and render Layer 0 before Layers `1..N` finish downloading.
#[derive(Clone, Debug, Default)]
pub struct ProgressiveStreamDecoder {
    buf: Vec<u8>,
    header: Option<ProgressiveAtlasHeader>,
    completed_layers: usize,
    next_take_idx: usize,
}

impl ProgressiveStreamDecoder {
    /// Create a fresh streaming `WSAP` decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a received byte chunk, validating the header and any newly completed layers.
    ///
    /// Performs bounded prefix validation BEFORE extending the internal buffer and never eagerly
    /// reserves untrusted `total_bytes`, blocking OOM DoS from crafted headers or oversized chunks.
    /// Returns the number of unconsumed ready layers ([`Self::ready_layer_count`]).
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<usize> {
        if chunk.is_empty() {
            return Ok(self.ready_layer_count());
        }
        let new_len = self
            .buf
            .len()
            .checked_add(chunk.len())
            .ok_or(Error::Invalid("WSAP stream buffer overflow"))?;
        check(
            new_len <= MAX_PROGRESSIVE_BYTES as usize,
            "WSAP stream exceeds MAX_PROGRESSIVE_BYTES",
        )?;

        if let Some(ref hdr) = self.header {
            check(
                new_len <= hdr.total_bytes as usize,
                "Trailing bytes after WSAP container",
            )?;
            self.buf.extend_from_slice(chunk);
        } else {
            // Validate the small prefix (`<= 192 B`) BEFORE buffering any large chunk payload.
            let mut prefix = [0u8; MAX_PROGRESSIVE_PREFIX_BYTES];
            let have_before = self.buf.len();
            let prefix_fill = new_len.min(MAX_PROGRESSIVE_PREFIX_BYTES);
            let from_buf = have_before.min(prefix_fill);
            prefix[..from_buf].copy_from_slice(&self.buf[..from_buf]);
            let from_chunk = prefix_fill - from_buf;
            prefix[from_buf..prefix_fill].copy_from_slice(&chunk[..from_chunk]);

            if prefix_fill >= 4 {
                check(prefix[0..4] == PROGRESSIVE_MAGIC, "Invalid WSAP magic")?;
            }
            if prefix_fill >= 6 {
                check(prefix[4] == PROGRESSIVE_VERSION, "Unsupported WSAP version")?;
                let lc = prefix[5];
                check(
                    lc >= 1 && usize::from(lc) <= MAX_PROGRESSIVE_LAYERS,
                    "Invalid WSAP layer_count (expected 1..=8)",
                )?;
                let prefix_len =
                    PROGRESSIVE_HEADER_SIZE + usize::from(lc) * PROGRESSIVE_LAYER_ENTRY_SIZE;
                if prefix_fill >= prefix_len {
                    let hdr = read_progressive_header(&prefix[..prefix_len])?;
                    check(
                        new_len <= hdr.total_bytes as usize,
                        "Trailing bytes after WSAP container",
                    )?;
                    self.header = Some(hdr);
                }
            }
            self.buf.extend_from_slice(chunk);
        }

        if let Some(ref hdr) = self.header {
            while self.completed_layers < hdr.layers.len() {
                let entry = &hdr.layers[self.completed_layers];
                let start = entry.byte_offset as usize;
                let end = start + entry.byte_len as usize;
                if self.buf.len() < end {
                    break;
                }
                let slice = &self.buf[start..end];
                check(
                    crc32c(slice) == entry.layer_crc32,
                    "Invalid WSAP layer CRC32C",
                )?;
                let wsa_hdr = read_atlas_header(slice)?;
                check(
                    wsa_hdr.splat_count == entry.splat_count,
                    "WSAP layer splat_count mismatches embedded WSA1 header",
                )?;
                self.completed_layers += 1;
            }
        }

        Ok(self.ready_layer_count())
    }

    /// Parsed `WSAP` header + layer table once the header prefix has arrived.
    #[inline]
    pub fn header(&self) -> Option<&ProgressiveAtlasHeader> {
        self.header.as_ref()
    }

    /// Total number of layers whose complete `WSA1` bytes have arrived and passed CRC-32C.
    #[inline]
    pub fn completed_layer_count(&self) -> usize {
        self.completed_layers
    }

    /// Number of CRC-verified layers currently waiting to be popped by [`Self::take_next_layer_bytes`].
    #[inline]
    pub fn ready_layer_count(&self) -> usize {
        self.completed_layers.saturating_sub(self.next_take_idx)
    }

    /// Borrow the verified `WSA1` bytes of any completed layer (`layer_idx < completed_layer_count()`).
    pub fn layer_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        if layer_idx >= self.completed_layers {
            return None;
        }
        let entry = self.header.as_ref()?.layers.get(layer_idx)?;
        let start = entry.byte_offset as usize;
        let end = start + entry.byte_len as usize;
        self.buf.get(start..end)
    }

    /// Pop the next newly completed layer `(layer_index, wsa1_bytes)` in strictly ascending order.
    pub fn take_next_layer_bytes(&mut self) -> Option<(usize, Vec<u8>)> {
        if self.next_take_idx >= self.completed_layers {
            return None;
        }
        let idx = self.next_take_idx;
        let slice = self.layer_bytes(idx)?.to_vec();
        self.next_take_idx += 1;
        Some((idx, slice))
    }

    /// Returns `true` once all bytes of all layers have arrived and passed CRC-32C validation.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.header.as_ref().is_some_and(|h| {
            self.completed_layers == h.layers.len() && self.buf.len() == h.total_bytes as usize
        })
    }
}
