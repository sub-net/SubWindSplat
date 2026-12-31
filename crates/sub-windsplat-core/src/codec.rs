use alloc::vec::Vec;

use crate::error::{check, Error, Result};

/// Maximum compressed size for a single Zstandard frame of `src_size` bytes.
///
/// Exact pure-integer equivalent of `ZSTD_COMPRESSBOUND(srcSize)`.
/// Returns `0` for inputs exceeding `ZSTD_MAX_INPUT_SIZE` (matching libzstd).
#[inline]
pub const fn zstd_compress_bound(src_size: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    const MAX_INPUT_SIZE: usize = 0xFF00_FF00_FF00_FF00;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_INPUT_SIZE: usize = 0xFF00_FF00;

    if src_size >= MAX_INPUT_SIZE {
        return 0;
    }
    src_size
        + (src_size >> 8)
        + if src_size < (128 << 10) {
            ((128 << 10) - src_size) >> 11
        } else {
            0
        }
}

/// Pluggable single-frame Zstandard decoder.
///
/// Implementations MUST enforce strict single-frame semantics:
/// - `src` must contain exactly one complete Zstandard frame with no trailing bytes.
/// - The frame header must declare a known `Frame_Content_Size == dst.len()`.
/// - Decompression must produce exactly `dst.len()` bytes.
pub trait FrameDecoder {
    /// Decompress a single Zstandard frame from `src` into `dst` (which is pre-sized to `raw`).
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()>;

    /// Inspect the declared content size of a single Zstandard frame without decompressing.
    fn frame_content_size(&self, src: &[u8]) -> Result<u64>;
}

/// Pluggable single-frame Zstandard encoder.
pub trait FrameEncoder {
    /// Compress `src` at `level` and return the compressed byte count (reusing internal scratch).
    fn price(&mut self, src: &[u8], level: i32) -> Result<usize>;

    /// Compress `src` at `level` into a newly allocated single Zstandard frame.
    fn compress(&mut self, src: &[u8], level: i32) -> Result<Vec<u8>>;

    /// Compress `src` at `level` and replace `best` if `best` is empty or the compressed
    /// output is strictly shorter. Returns `true` if `best` was updated.
    fn compress_into_if_smaller(
        &mut self,
        src: &[u8],
        level: i32,
        best: &mut Vec<u8>,
    ) -> Result<bool> {
        let packed = self.compress(src, level)?;
        if best.is_empty() || packed.len() < best.len() {
            *best = packed;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Maximum supported compression level (typically 22 for libzstd).
    fn max_level(&self) -> i32;
}

/// Maximum Zstandard decompression window size enforced identically by both
/// [`ZstdCodec`] and [`RuzstdDecoder`] (64 MiB = `2^26` bytes).
///
/// Covers the largest legal `WSP2` ordered frame (`1,048,576 * 32 + 12 = 33,554,444` B)
/// while blocking 128 MiB+ window-allocation DoS frames.
pub const MAX_ZSTD_WINDOW_SIZE: u64 = 64 * 1024 * 1024;
#[cfg(feature = "zstd")]
const MAX_ZSTD_WINDOW_LOG: u32 = 26;

/// Parse the Zstandard frame header (RFC 8878 §3.1.1.1) and return
/// `(frame_content_size, window_size, has_content_checksum)`.
fn parse_zstd_frame_header(src: &[u8]) -> Result<(u64, u64, bool)> {
    check(src.len() >= 5, "Zstd frame size")?;
    if src[0..4] != [0x28, 0xB5, 0x2F, 0xFD] {
        return Err(Error::Invalid("Zstd frame size"));
    }
    let desc = src[4];
    // RFC 8878 §3.1.1.1.1: Reserved_Bit (bit 3) must be zero.
    check((desc & 0x08) == 0, "Zstd frame size")?;
    let fcs_flag = desc >> 6;
    let single_segment = (desc & 0x20) != 0;
    let has_checksum = (desc & 0x04) != 0;
    let dict_id_flag = desc & 0x03;
    let dict_id_bytes: usize = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => unreachable!(),
    };
    let window_bytes: usize = usize::from(!single_segment);
    let fcs_bytes: usize = match fcs_flag {
        0 => usize::from(single_segment),
        1 => 2,
        2 => 4,
        3 => 8,
        _ => unreachable!(),
    };
    check(fcs_bytes > 0, "Zstd frame size")?;
    let fcs_off = 5 + window_bytes + dict_id_bytes;
    check(src.len() >= fcs_off + fcs_bytes, "Zstd frame size")?;
    let slice = &src[fcs_off..fcs_off + fcs_bytes];
    let content_size = match fcs_bytes {
        1 => u64::from(slice[0]),
        2 => u64::from(u16::from_le_bytes([slice[0], slice[1]])) + 256,
        4 => u64::from(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        8 => u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
        _ => unreachable!(),
    };
    let window_size = if single_segment {
        content_size
    } else {
        let wd = src[5];
        let exp = u32::from(wd >> 3);
        let mant = u64::from(wd & 7);
        let base = 1u64 << (10 + exp);
        base + (base >> 3) * mant
    };
    Ok((content_size, window_size, has_checksum))
}

/// Parse the Zstandard frame header to verify the magic number and presence of
/// a known `Frame_Content_Size` (RFC 8878 Section 3.1.1.1).
pub fn parse_zstd_frame_content_size(src: &[u8]) -> Result<u64> {
    parse_zstd_frame_header(src).map(|(size, _, _)| size)
}

/// Fast C `libzstd` backend via `zstd-safe`, reusing `CCtx` and `DCtx`.
#[cfg(feature = "zstd")]
pub struct ZstdCodec {
    cctx: zstd_safe::CCtx<'static>,
    dctx: zstd_safe::DCtx<'static>,
    scratch: Vec<u8>,
}

#[cfg(feature = "zstd")]
impl ZstdCodec {
    /// Create a new `ZstdCodec` with reusable compression and decompression contexts.
    pub fn new() -> Result<Self> {
        let cctx =
            zstd_safe::CCtx::try_create().ok_or(Error::Invalid("Missing compression context"))?;
        let mut dctx =
            zstd_safe::DCtx::try_create().ok_or(Error::Invalid("Missing decompression context"))?;
        dctx.set_parameter(zstd_safe::DParameter::WindowLogMax(MAX_ZSTD_WINDOW_LOG))
            .map_err(|_| Error::Invalid("Missing decompression context"))?;
        Ok(Self {
            cctx,
            dctx,
            scratch: Vec::new(),
        })
    }

    /// Return the underlying `libzstd` version string.
    pub fn version_string() -> &'static str {
        zstd_safe::version_string()
    }
}

#[cfg(feature = "zstd")]
impl Default for ZstdCodec {
    fn default() -> Self {
        Self::new().expect("failed to create Zstd contexts")
    }
}

#[cfg(feature = "zstd")]
impl ZstdCodec {
    #[cfg(feature = "rayon")]
    pub(crate) fn decompress_vec(&mut self, src: &[u8], len: usize) -> Result<Vec<u8>> {
        // zstd-safe initializes the Vec directly, avoiding a zero-fill of every plane.
        let mut dst = Vec::with_capacity(len);
        self.decompress_checked(src, &mut dst, len)?;
        Ok(dst)
    }

    fn decompress_checked<B: zstd_safe::WriteBuf + ?Sized>(
        &mut self,
        src: &[u8],
        dst: &mut B,
        len: usize,
    ) -> Result<()> {
        // Reject skippable frames, enforce RFC 8878 header validity and 64 MiB window parity.
        let (expected_size, window_size, _) = parse_zstd_frame_header(src)?;
        check(
            expected_size == len as u64 && window_size <= MAX_ZSTD_WINDOW_SIZE,
            "Zstd frame size",
        )?;
        let content_size = zstd_safe::get_frame_content_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?
            .ok_or(Error::Invalid("Zstd frame size"))?;
        let compressed_size = zstd_safe::find_frame_compressed_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?;
        check(
            content_size == len as u64 && compressed_size == src.len(),
            "Zstd frame size",
        )?;
        let written = self
            .dctx
            .decompress(dst, src)
            .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
        check(written == len, "Invalid Zstd packet")?;
        Ok(())
    }
}

#[cfg(feature = "zstd")]
impl FrameDecoder for ZstdCodec {
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        self.decompress_checked(src, dst, dst.len())
    }

    fn frame_content_size(&self, src: &[u8]) -> Result<u64> {
        check(
            src.len() >= 4 && src[0..4] == [0x28, 0xB5, 0x2F, 0xFD],
            "Zstd frame size",
        )?;
        zstd_safe::get_frame_content_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?
            .ok_or(Error::Invalid("Zstd frame size"))
    }
}

#[cfg(feature = "zstd")]
impl FrameEncoder for ZstdCodec {
    fn price(&mut self, src: &[u8], level: i32) -> Result<usize> {
        let bound = zstd_safe::compress_bound(src.len());
        if self.scratch.len() < bound {
            self.scratch.resize(bound, 0);
        }
        let n = self
            .cctx
            .compress(&mut self.scratch[..bound], src, level)
            .map_err(|_| Error::Invalid("Compression failed"))?;
        Ok(n)
    }

    fn compress(&mut self, src: &[u8], level: i32) -> Result<Vec<u8>> {
        let n = self.price(src, level)?;
        Ok(self.scratch[..n].to_vec())
    }

    fn compress_into_if_smaller(
        &mut self,
        src: &[u8],
        level: i32,
        best: &mut Vec<u8>,
    ) -> Result<bool> {
        let n = self.price(src, level)?;
        if best.is_empty() || n < best.len() {
            best.clear();
            best.extend_from_slice(&self.scratch[..n]);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn max_level(&self) -> i32 {
        zstd_safe::max_c_level()
    }
}

/// Pure-Rust `#![no_std]` + `alloc` Zstandard decoder backed by `ruzstd`.
#[cfg(feature = "ruzstd")]
pub struct RuzstdDecoder {
    decoder: ruzstd::decoding::FrameDecoder,
}

#[cfg(feature = "ruzstd")]
impl RuzstdDecoder {
    /// Create a new reusable `RuzstdDecoder`.
    pub fn new() -> Self {
        Self {
            decoder: ruzstd::decoding::FrameDecoder::new(),
        }
    }
}

#[cfg(feature = "ruzstd")]
impl Default for RuzstdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

// A frame made entirely of stored blocks needs no history buffer or entropy
// decoder. Restrict this path to ordinary, dictionary-free, checksum-free frames
// after header validation. Any other framing falls back to the full decoder.
#[cfg(feature = "ruzstd")]
fn copy_stored_blocks(src: &[u8], dst: &mut [u8], window: u64) -> bool {
    if src.len() <= dst.len() || src[4] & 0x1f != 0 {
        return false;
    }
    let fcs = 1 << (src[4] >> 6);
    let mut input = &src[5 + usize::from(src[4] & 0x20 == 0) + fcs..];
    let mut output = dst;
    while let Some((&[a, b, c], rest)) = input.split_first_chunk::<3>() {
        let header = u32::from_le_bytes([a, b, c, 0]);
        let len = (header >> 3) as usize;
        if header & 6 != 0
            || len > 131072
            || len as u64 > window
            || len > rest.len()
            || len > output.len()
        {
            return false;
        }
        output[..len].copy_from_slice(&rest[..len]);
        output = &mut output[len..];
        input = &rest[len..];
        if header & 1 != 0 {
            return input.is_empty() && output.is_empty();
        }
    }
    false
}

#[cfg(feature = "ruzstd")]
impl FrameDecoder for RuzstdDecoder {
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        use ruzstd::decoding::BlockDecodingStrategy;
        use ruzstd::io::Read;

        let (expected, window_size, has_checksum) = parse_zstd_frame_header(src)?;
        check(
            expected == dst.len() as u64 && window_size <= MAX_ZSTD_WINDOW_SIZE,
            "Zstd frame size",
        )?;

        if copy_stored_blocks(src, dst, window_size) {
            return Ok(());
        }
        self.decoder.set_max_window_size(MAX_ZSTD_WINDOW_SIZE);

        let mut input = src;
        self.decoder
            .reset(&mut input)
            .map_err(|_| Error::Invalid("Zstd frame size"))?;
        check(
            self.decoder.content_size() == dst.len() as u64,
            "Zstd frame size",
        )?;

        // Drain incrementally once the history window fills. Smaller batches
        // limit excess ring capacity and keep the output copy cache-local.
        let mut out_pos = 0usize;
        while !self.decoder.is_finished() {
            let prev_in = input.len();
            let prev_out = out_pos;
            self.decoder
                .decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(256 * 1024))
                .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
            let n = self
                .decoder
                .read(&mut dst[out_pos..])
                .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
            out_pos += n;
            check(self.decoder.can_collect() == 0, "Invalid Zstd packet")?;
            if !self.decoder.is_finished() && input.len() == prev_in && out_pos == prev_out {
                return Err(Error::Invalid("Invalid Zstd packet"));
            }
        }

        // Verify optional content checksum fail-closed whenever declared by the frame header.
        if has_checksum || self.decoder.get_checksum_from_data().is_some() {
            let expected_crc = self
                .decoder
                .get_checksum_from_data()
                .ok_or(Error::Invalid("Invalid Zstd packet"))?;
            let actual_crc = self
                .decoder
                .get_calculated_checksum()
                .ok_or(Error::Invalid("Invalid Zstd packet"))?;
            check(expected_crc == actual_crc, "Invalid Zstd packet")?;
        }

        // Strict single-frame check: no trailing bytes and exact decoded length.
        check(input.is_empty(), "Zstd frame size")?;
        check(out_pos == dst.len(), "Invalid Zstd packet")?;
        Ok(())
    }

    fn frame_content_size(&self, src: &[u8]) -> Result<u64> {
        parse_zstd_frame_content_size(src)
    }
}

#[cfg(all(test, feature = "ruzstd"))]
mod tests {
    use super::*;

    #[test]
    fn stored_blocks_require_exact_input_output_and_checksum() {
        // Single segment, two raw blocks of three and two bytes respectively.
        let frame = [
            0x28, 0xb5, 0x2f, 0xfd, 0x20, 5, 24, 0, 0, 11, 12, 13, 17, 0, 0, 14, 15,
        ];
        let mut dst = [0; 5];
        let mut codec = RuzstdDecoder::new();
        codec.decompress_exact(&frame, &mut dst).unwrap();
        assert_eq!(dst, [11, 12, 13, 14, 15]);
        for len in 0..frame.len() {
            assert!(codec.decompress_exact(&frame[..len], &mut dst).is_err());
        }
        let mut extra = frame.to_vec();
        extra.extend_from_slice(&[0; 4]);
        assert!(codec.decompress_exact(&extra, &mut dst).is_err());
        extra[4] |= 4;
        assert!(codec.decompress_exact(&extra, &mut dst).is_err());
        let mut short = frame;
        short[5] = 6;
        assert!(codec.decompress_exact(&short, &mut [0; 6]).is_err());
    }
}
