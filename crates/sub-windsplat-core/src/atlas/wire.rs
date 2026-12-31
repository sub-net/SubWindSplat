//! `WSA1` little-endian container framing, CRC32C checksum, and strict adversarial bounds checks.

use alloc::vec::Vec;

use crate::codec::zstd_compress_bound;
use crate::error::{check, Error, Result};
use crate::wire::MAX_RECORDS;

/// Container magic for AtlasLC 2D attribute atlas streams.
pub const ATLAS_MAGIC: [u8; 4] = *b"WSA1";
/// Container format version.
pub const ATLAS_VERSION: u8 = 1;
/// Fixed header size in bytes (little-endian).
pub const ATLAS_HEADER_SIZE: usize = 72;
/// Size in bytes of each plane-table entry.
pub const PLANE_ENTRY_SIZE: usize = 12;
/// Maximum allowed 2D atlas width or height.
pub const MAX_ATLAS_DIM: u32 = 4096;
/// Maximum allowed atlas pixel count (`2 * MAX_RECORDS`), allowing power-of-two padding while
/// blocking oversized allocation attacks.
pub const MAX_ATLAS_PIXELS: u64 = (MAX_RECORDS as u64) * 2;

/// Flag bit 0: degree-1 spherical harmonic planes (`Sh1_0..=Sh1_8`) are present.
pub const FLAG_HAS_SH1: u8 = 1 << 0;
/// Flag bit 1: compact 24-bit smallest-three quaternion planes (`Rot0..=Rot2`) instead of 32-bit.
pub const FLAG_COMPACT_ROT_8BIT: u8 = 1 << 1;
/// Flag bit 2: plane payloads are single-frame Zstandard compressed.
pub const FLAG_ZSTD_PLANES: u8 = 1 << 2;
/// Flag bit 3: plane payloads are 4-state 12-bit rANS compressed.
pub const FLAG_RANS_PLANES: u8 = 1 << 3;

const KNOWN_FLAGS_MASK: u8 =
    FLAG_HAS_SH1 | FLAG_COMPACT_ROT_8BIT | FLAG_ZSTD_PLANES | FLAG_RANS_PLANES;

/// Precomputed CRC-32C (Castagnoli, reflected polynomial `0x82F6_3B78`) lookup table.
const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute CRC-32C (Castagnoli, iSCSI / RFC 3720) over `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    super::simd::crc32c_hw(data).unwrap_or_else(|| crc32c_scalar(data))
}

pub(super) fn crc32c_scalar(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Plane entropy codec stored in `WSA1` header flags.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneCodec {
    /// Uncompressed 2D-predicted planes (neither `FLAG_ZSTD_PLANES` nor `FLAG_RANS_PLANES`).
    Raw = 0,
    /// Single-frame Zstandard per plane (`FLAG_ZSTD_PLANES`).
    Zstd = 1,
    /// Pure-Rust `#![no_std]` 4-state 12-bit rANS per plane (`FLAG_RANS_PLANES`).
    Rans = 2,
}

/// 2D spatial predictor applied per atlas plane.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasPredictor {
    /// No spatial prediction.
    Raw = 0,
    /// Left neighbor delta (top neighbor at column 0).
    LeftDelta = 1,
    /// JPEG-LS median edge detector (`MED_2D`).
    Med2d = 2,
    /// PNG Paeth 2D predictor (`PAETH_2D`).
    Paeth2d = 3,
}

impl AtlasPredictor {
    /// Convert a wire `u8` predictor identifier to [`AtlasPredictor`].
    pub const fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Raw),
            1 => Ok(Self::LeftDelta),
            2 => Ok(Self::Med2d),
            3 => Ok(Self::Paeth2d),
            _ => Err(Error::Invalid("Unknown WSA1 predictor id")),
        }
    }
}

/// Attribute plane identifier stored in each 12-byte plane table row.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneId {
    PosXHi = 0,
    PosXLo = 1,
    PosYHi = 2,
    PosYLo = 3,
    PosZHi = 4,
    PosZLo = 5,
    ScaleX = 6,
    ScaleY = 7,
    ScaleZ = 8,
    Rot0 = 9,
    Rot1 = 10,
    Rot2 = 11,
    /// Present iff `(flags & FLAG_COMPACT_ROT_8BIT) == 0`.
    Rot3 = 12,
    Opacity = 13,
    ShDcR = 14,
    ShDcG = 15,
    ShDcB = 16,
    Sh1_0 = 17,
    Sh1_1 = 18,
    Sh1_2 = 19,
    Sh1_3 = 20,
    Sh1_4 = 21,
    Sh1_5 = 22,
    Sh1_6 = 23,
    Sh1_7 = 24,
    Sh1_8 = 25,
}

impl PlaneId {
    pub const COUNT: usize = 26;

    /// Convert a wire `u8` plane identifier to [`PlaneId`].
    pub const fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::PosXHi),
            1 => Ok(Self::PosXLo),
            2 => Ok(Self::PosYHi),
            3 => Ok(Self::PosYLo),
            4 => Ok(Self::PosZHi),
            5 => Ok(Self::PosZLo),
            6 => Ok(Self::ScaleX),
            7 => Ok(Self::ScaleY),
            8 => Ok(Self::ScaleZ),
            9 => Ok(Self::Rot0),
            10 => Ok(Self::Rot1),
            11 => Ok(Self::Rot2),
            12 => Ok(Self::Rot3),
            13 => Ok(Self::Opacity),
            14 => Ok(Self::ShDcR),
            15 => Ok(Self::ShDcG),
            16 => Ok(Self::ShDcB),
            17 => Ok(Self::Sh1_0),
            18 => Ok(Self::Sh1_1),
            19 => Ok(Self::Sh1_2),
            20 => Ok(Self::Sh1_3),
            21 => Ok(Self::Sh1_4),
            22 => Ok(Self::Sh1_5),
            23 => Ok(Self::Sh1_6),
            24 => Ok(Self::Sh1_7),
            25 => Ok(Self::Sh1_8),
            _ => Err(Error::Invalid("Unknown WSA1 plane id")),
        }
    }
}

/// Decoded 72-byte `WSA1` container header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasHeader {
    pub version: u8,
    pub flags: u8,
    pub pos_bits: u8,
    pub splat_count: u32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub pos_min_m: [f32; 3],
    pub pos_max_m: [f32; 3],
    pub scale_log_min: f32,
    pub scale_log_max: f32,
    pub sh_min: f32,
    pub sh_max: f32,
    pub opacity_min: f32,
    pub opacity_max: f32,
    pub header_crc32: u32,
}

impl AtlasHeader {
    /// Returns `true` when degree-1 spherical harmonic planes are present.
    #[inline]
    pub const fn has_sh1(&self) -> bool {
        (self.flags & FLAG_HAS_SH1) != 0
    }

    /// Returns `true` when compact 24-bit smallest-three rotation planes are stored.
    #[inline]
    pub const fn compact_rot(&self) -> bool {
        (self.flags & FLAG_COMPACT_ROT_8BIT) != 0
    }

    /// Returns the plane entropy codec declared in `flags`.
    #[inline]
    pub const fn plane_codec(&self) -> PlaneCodec {
        if (self.flags & FLAG_ZSTD_PLANES) != 0 {
            PlaneCodec::Zstd
        } else if (self.flags & FLAG_RANS_PLANES) != 0 {
            PlaneCodec::Rans
        } else {
            PlaneCodec::Raw
        }
    }

    /// Exact number of planes required by `self.flags`.
    #[inline]
    pub const fn expected_plane_count(&self) -> usize {
        let base = 16; // 6 pos + 3 scale + 3 rot + 1 opacity + 3 sh_dc
        let rot3 = if self.compact_rot() { 0 } else { 1 };
        let sh1 = if self.has_sh1() { 9 } else { 0 };
        base + rot3 + sh1
    }

    /// Total 2D atlas pixels (`atlas_width * atlas_height`).
    #[inline]
    pub const fn atlas_pixels(&self) -> usize {
        (self.atlas_width as usize) * (self.atlas_height as usize)
    }

    /// Bounding-box center `(cx, cy, cz)` in metres.
    #[inline]
    pub fn center_xyz_m(&self) -> [f32; 3] {
        [
            0.5 * (self.pos_min_m[0] + self.pos_max_m[0]),
            0.5 * (self.pos_min_m[1] + self.pos_max_m[1]),
            0.5 * (self.pos_min_m[2] + self.pos_max_m[2]),
        ]
    }

    /// Bounding-box extent `(max - min)` along each axis in metres.
    #[inline]
    pub fn extent_xyz_m(&self) -> [f32; 3] {
        [
            self.pos_max_m[0] - self.pos_min_m[0],
            self.pos_max_m[1] - self.pos_min_m[1],
            self.pos_max_m[2] - self.pos_min_m[2],
        ]
    }

    /// Half-diagonal bounding sphere radius in metres.
    #[inline]
    pub fn radius_m(&self) -> f32 {
        let e = self.extent_xyz_m();
        0.5 * super::math::sqrt_f32(e[0] * e[0] + e[1] * e[1] + e[2] * e[2])
    }

    /// Validate all structural invariants of a parsed or constructed header.
    pub fn validate(&self) -> Result<()> {
        check(self.version == ATLAS_VERSION, "Unsupported WSA1 version")?;
        check((self.flags & !KNOWN_FLAGS_MASK) == 0, "Unknown WSA1 flags")?;
        check(
            (self.flags & (FLAG_ZSTD_PLANES | FLAG_RANS_PLANES))
                != (FLAG_ZSTD_PLANES | FLAG_RANS_PLANES),
            "Conflicting WSA1 plane codec flags",
        )?;
        check(
            (12..=16).contains(&self.pos_bits),
            "Invalid WSA1 pos_bits (expected 12..=16)",
        )?;
        check(
            self.splat_count > 0 && self.splat_count <= MAX_RECORDS,
            "Invalid WSA1 splat_count",
        )?;
        check(
            self.atlas_width > 0
                && self.atlas_height > 0
                && self.atlas_width <= MAX_ATLAS_DIM
                && self.atlas_height <= MAX_ATLAS_DIM,
            "Invalid WSA1 atlas dimensions",
        )?;
        let pixels = u64::from(self.atlas_width) * u64::from(self.atlas_height);
        check(
            pixels >= u64::from(self.splat_count) && pixels <= MAX_ATLAS_PIXELS,
            "Invalid WSA1 atlas pixel capacity",
        )?;

        for a in 0..3 {
            check(
                self.pos_min_m[a].is_finite()
                    && self.pos_max_m[a].is_finite()
                    && self.pos_min_m[a] <= self.pos_max_m[a],
                "Invalid WSA1 position bounds",
            )?;
        }
        check(
            self.scale_log_min.is_finite()
                && self.scale_log_max.is_finite()
                && self.scale_log_min <= self.scale_log_max,
            "Invalid WSA1 scale bounds",
        )?;
        check(
            self.sh_min.is_finite() && self.sh_max.is_finite() && self.sh_min <= self.sh_max,
            "Invalid WSA1 SH bounds",
        )?;
        check(
            self.opacity_min.is_finite()
                && self.opacity_max.is_finite()
                && self.opacity_min <= self.opacity_max,
            "Invalid WSA1 opacity bounds",
        )?;
        Ok(())
    }

    /// Serialize this header into its 72-byte little-endian wire representation (computing CRC32C).
    pub fn to_le_bytes(&mut self) -> [u8; ATLAS_HEADER_SIZE] {
        let mut buf = [0u8; ATLAS_HEADER_SIZE];
        buf[0..4].copy_from_slice(&ATLAS_MAGIC);
        buf[4] = self.version;
        buf[5] = self.flags;
        buf[6] = self.pos_bits;
        buf[7] = 0;
        buf[8..12].copy_from_slice(&self.splat_count.to_le_bytes());
        buf[12..16].copy_from_slice(&self.atlas_width.to_le_bytes());
        buf[16..20].copy_from_slice(&self.atlas_height.to_le_bytes());

        let bounds = [
            self.pos_min_m[0],
            self.pos_min_m[1],
            self.pos_min_m[2],
            self.pos_max_m[0],
            self.pos_max_m[1],
            self.pos_max_m[2],
            self.scale_log_min,
            self.scale_log_max,
            self.sh_min,
            self.sh_max,
            self.opacity_min,
            self.opacity_max,
        ];
        for (i, &val) in bounds.iter().enumerate() {
            let off = 20 + i * 4;
            buf[off..off + 4].copy_from_slice(&val.to_bits().to_le_bytes());
        }

        let crc = crc32c(&buf[0..68]);
        self.header_crc32 = crc;
        buf[68..72].copy_from_slice(&crc.to_le_bytes());
        buf
    }
}

/// One 12-byte plane table entry describing a plane payload in `WSA1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneTableEntry {
    pub plane_id: PlaneId,
    pub predictor: AtlasPredictor,
    pub uncompressed_len: u32,
    pub compressed_len: u32,
}

impl PlaneTableEntry {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.push(self.plane_id as u8);
        out.push(self.predictor as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.uncompressed_len.to_le_bytes());
        out.extend_from_slice(&self.compressed_len.to_le_bytes());
    }
}

/// Parsed `WSA1` header and validated plane table with payload byte ranges.
pub(crate) struct ParsedAtlasContainer<'a> {
    pub header: AtlasHeader,
    pub entries: Vec<(PlaneTableEntry, &'a [u8])>,
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(buf, off))
}

/// Parse and strictly validate the 72-byte `WSA1` header (including CRC32C).
pub fn read_atlas_header(data: &[u8]) -> Result<AtlasHeader> {
    check(data.len() >= ATLAS_HEADER_SIZE, "Truncated WSA1 header")?;
    check(data[0..4] == ATLAS_MAGIC, "Invalid WSA1 magic")?;
    let expected_crc = read_u32_le(data, 68);
    let actual_crc = crc32c(&data[0..68]);
    check(actual_crc == expected_crc, "Invalid WSA1 header CRC32C")?;
    check(data[7] == 0, "Non-zero WSA1 reserved header byte")?;

    let header = AtlasHeader {
        version: data[4],
        flags: data[5],
        pos_bits: data[6],
        splat_count: read_u32_le(data, 8),
        atlas_width: read_u32_le(data, 12),
        atlas_height: read_u32_le(data, 16),
        pos_min_m: [
            read_f32_le(data, 20),
            read_f32_le(data, 24),
            read_f32_le(data, 28),
        ],
        pos_max_m: [
            read_f32_le(data, 32),
            read_f32_le(data, 36),
            read_f32_le(data, 40),
        ],
        scale_log_min: read_f32_le(data, 44),
        scale_log_max: read_f32_le(data, 48),
        sh_min: read_f32_le(data, 52),
        sh_max: read_f32_le(data, 56),
        opacity_min: read_f32_le(data, 60),
        opacity_max: read_f32_le(data, 64),
        header_crc32: expected_crc,
    };
    header.validate()?;
    Ok(header)
}

/// Parse and strictly validate the complete `WSA1` container (header + plane table + payload bounds).
pub(crate) fn parse_atlas_container(data: &[u8]) -> Result<ParsedAtlasContainer<'_>> {
    let header = read_atlas_header(data)?;
    let plane_count = header.expected_plane_count();
    let table_bytes = plane_count * PLANE_ENTRY_SIZE;
    let payload_start = ATLAS_HEADER_SIZE
        .checked_add(table_bytes)
        .ok_or(Error::Invalid("WSA1 plane table overflow"))?;
    check(data.len() >= payload_start, "Truncated WSA1 plane table")?;

    let expected_raw_u32 = u32::try_from(header.atlas_pixels())
        .map_err(|_| Error::Invalid("WSA1 plane size overflow"))?;
    let codec = header.plane_codec();

    let mut seen = [false; PlaneId::COUNT];
    let mut predictors = [AtlasPredictor::Raw; PlaneId::COUNT];
    let mut entries = Vec::with_capacity(plane_count);
    let mut cursor = payload_start;

    for i in 0..plane_count {
        let off = ATLAS_HEADER_SIZE + i * PLANE_ENTRY_SIZE;
        let plane_id = PlaneId::from_u8(data[off])?;
        let predictor = AtlasPredictor::from_u8(data[off + 1])?;
        let reserved = read_u16_le(data, off + 2);
        check(reserved == 0, "Non-zero WSA1 plane table reserved field")?;

        // Enforce plane membership against header flags.
        if plane_id == PlaneId::Rot3 {
            check(
                !header.compact_rot(),
                "Unexpected Rot3 plane with COMPACT_ROT_8BIT flag",
            )?;
        }
        if (plane_id as u8) >= (PlaneId::Sh1_0 as u8) {
            check(
                header.has_sh1(),
                "Unexpected SH1 plane without FLAG_HAS_SH1",
            )?;
        }
        check(!seen[plane_id as usize], "Duplicate WSA1 plane id")?;
        seen[plane_id as usize] = true;
        predictors[plane_id as usize] = predictor;

        let uncompressed_len = read_u32_le(data, off + 4);
        let compressed_len = read_u32_le(data, off + 8);
        check(
            uncompressed_len == expected_raw_u32,
            "WSA1 plane uncompressed_len mismatch",
        )?;
        check(compressed_len > 0, "Empty WSA1 plane payload")?;

        let clen = compressed_len as usize;
        let raw_usize = uncompressed_len as usize;
        match codec {
            PlaneCodec::Raw => {
                check(clen == raw_usize, "WSA1 raw plane length mismatch")?;
            }
            PlaneCodec::Zstd => {
                check(
                    clen <= zstd_compress_bound(raw_usize),
                    "WSA1 Zstd plane exceeds compress bound",
                )?;
            }
            PlaneCodec::Rans => {
                // Header (<= 2 + 3*256 + 16 = 786 bytes) + worst-case expansion <= 2*raw + 1024.
                check(
                    clen <= raw_usize.saturating_mul(2).saturating_add(1024),
                    "WSA1 rANS plane exceeds bound",
                )?;
            }
        }

        let end = cursor
            .checked_add(clen)
            .ok_or(Error::Invalid("WSA1 payload offset overflow"))?;
        check(end <= data.len(), "Truncated WSA1 plane payload")?;
        let slice = &data[cursor..end];
        cursor = end;

        entries.push((
            PlaneTableEntry {
                plane_id,
                predictor,
                uncompressed_len,
                compressed_len,
            },
            slice,
        ));
    }

    check(cursor == data.len(), "Trailing bytes after WSA1 payloads")?;

    // Paired 16-bit position planes must use matching predictors.
    check(
        predictors[PlaneId::PosXHi as usize] == predictors[PlaneId::PosXLo as usize]
            && predictors[PlaneId::PosYHi as usize] == predictors[PlaneId::PosYLo as usize]
            && predictors[PlaneId::PosZHi as usize] == predictors[PlaneId::PosZLo as usize],
        "Mismatched WSA1 position hi/lo predictors",
    )?;

    Ok(ParsedAtlasContainer { header, entries })
}
