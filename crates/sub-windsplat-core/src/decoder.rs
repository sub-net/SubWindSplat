use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::codec::FrameDecoder;
use crate::error::{check, Result};
use crate::forest;
use crate::grid::{Grid, Pose};
use crate::lattice;
use crate::ordered::undo_ordered;
use crate::spatial::undo_spatial_with_scratch;
use crate::wire::{checksum, parse_directory, Entry, Options, StreamSource};

/// Streaming random-access WindSplat (`WSP2`–`WSP6`) decoder.
///
/// Works in `#![no_std]` + `alloc` with any [`StreamSource`] (such as `&[u8]`)
/// and any [`FrameDecoder`] (such as [`crate::RuzstdDecoder`] or [`crate::ZstdCodec`]).
pub struct Decoder<S: StreamSource, D: FrameDecoder> {
    pub(crate) source: S,
    pub(crate) zstd: D,
    pub(crate) version: u32,
    pub(crate) options: Options,
    pub(crate) toc: Vec<Entry>,
    pub(crate) packet: Vec<u8>,
    pub(crate) packet_len: usize,
    pub(crate) raw: Vec<u8>,
    pub(crate) raw_len: usize,
    pub(crate) anchor: Pose,
    pub(crate) working: Pose,
    pub(crate) reference: Option<Box<lattice::DecodeLookup>>,
    pub(crate) scratch: lattice::Workspace,
    pub(crate) key_count: u32,
    pub(crate) delta_count: u32,
    pub(crate) packet_peak: u32,
    pub(crate) raw_peak: u32,
    pub(crate) tree: Option<Box<forest::Map>>,
    pub(crate) cached: u32,
    pub(crate) full_site_ids: bool,
}

impl<S: StreamSource, D: FrameDecoder> Decoder<S, D> {
    /// Open and strictly validate a WindSplat stream from `source` using `decoder`.
    pub fn new(mut source: S, zstd: D) -> Result<Self> {
        let parsed = parse_directory(&mut source)?;
        Ok(Self {
            source,
            zstd,
            version: parsed.version,
            options: parsed.options,
            toc: parsed.toc,
            packet: Vec::new(),
            packet_len: 0,
            raw: Vec::new(),
            raw_len: 0,
            anchor: Pose::default(),
            working: Pose::default(),
            reference: None,
            scratch: lattice::Workspace::default(),
            key_count: parsed.key_count,
            delta_count: parsed.delta_count,
            packet_peak: parsed.packet_peak,
            raw_peak: parsed.raw_peak,
            tree: None,
            cached: u32::MAX,
            full_site_ids: false,
        })
    }

    /// Container version (`2..=6`).
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Parsed stream options.
    #[inline]
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Validated directory entries (one per drawing).
    #[inline]
    pub fn index(&self) -> &[Entry] {
        &self.toc
    }

    /// Locate the drawing index covering absolute timeline `tick` (including holds).
    pub fn find(&self, tick: u32) -> Result<usize> {
        let first = self
            .toc
            .first()
            .ok_or(crate::Error::Invalid("Outside timeline"))?;
        let last = self
            .toc
            .last()
            .ok_or(crate::Error::Invalid("Outside timeline"))?;
        let end_tick = u64::from(last.timing.frame) + u64::from(last.timing.hold);
        check(
            tick >= first.timing.frame && u64::from(tick) < end_tick,
            "Outside timeline",
        )?;
        let pos = self.toc.partition_point(|e| e.timing.frame <= tick);
        Ok(pos - 1)
    }

    /// Active compressed packet bytes from the most recent `inflate`.
    #[inline]
    pub(crate) fn packet(&self) -> &[u8] {
        &self.packet[..self.packet_len]
    }

    /// Active decompressed payload bytes from the most recent `inflate`.
    #[inline]
    pub(crate) fn raw(&self) -> &[u8] {
        &self.raw[..self.raw_len]
    }

    /// Read, verify CRC-32, and decompress packet `i` into `self.raw` (and keep compressed bytes in `self.packet`).
    pub(crate) fn inflate(&mut self, i: usize) -> Result<()> {
        let e = *self
            .toc
            .get(i)
            .ok_or(crate::Error::Invalid("Drawing index out of range"))?;
        if e.lattice {
            let need_pkt = self.packet_peak as usize;
            if self.packet.capacity() < need_pkt {
                self.packet.reserve(need_pkt - self.packet.len());
            }
            let need_raw = self.raw_peak as usize;
            if self.raw.capacity() < need_raw {
                self.raw.reserve(need_raw - self.raw.len());
            }
            let need_res = 13 * self.key_count.max(self.delta_count) as usize;
            if self.scratch.residual.capacity() < need_res {
                self.scratch
                    .residual
                    .reserve(need_res - self.scratch.residual.len());
            }
        }
        let pkt_len = e.bytes as usize;
        if self.packet.len() < pkt_len {
            self.packet.resize(pkt_len, 0);
        }
        self.packet_len = pkt_len;
        self.source
            .read_exact_at(e.offset, &mut self.packet[..pkt_len])?;
        check(
            checksum(&self.packet[..pkt_len]) == e.packet_crc,
            "Corrupt packet",
        )?;
        let raw_len = e.raw as usize;
        if self.raw.len() < raw_len {
            self.raw.resize(raw_len, 0);
        }
        self.raw_len = raw_len;
        self.zstd
            .decompress_exact(&self.packet[..pkt_len], &mut self.raw[..raw_len])?;
        if e.key as usize == i {
            if !e.lattice {
                self.reference = None;
            }
            if let Some(t) = self.tree.take() {
                self.scratch.key_nodes = t.tree;
            }
        }
        Ok(())
    }

    fn read_drawing(&mut self, i: usize, is_anchor: bool, capture_inspect: bool) -> Result<()> {
        let e = *self
            .toc
            .get(i)
            .ok_or(crate::Error::Invalid("Drawing index out of range"))?;
        if e.lattice {
            let cap = if e.key as usize == i {
                self.key_count as usize
            } else {
                self.delta_count as usize
            };
            let target = if is_anchor {
                &mut self.anchor
            } else {
                &mut self.working
            };
            if target.sites.capacity() < cap {
                target.sites.reserve(cap - target.sites.len());
            }
            if target.bytes.capacity() < cap * 16 {
                target.bytes.reserve(cap * 16 - target.bytes.len());
            }
        }
        let mut preserve = false;
        if is_anchor && e.lattice && (e.coding & 4) != 0 {
            let mut j = i + 1;
            while j < self.toc.len() && self.toc[j].key as usize == i {
                preserve |= (self.toc[j].coding & 8) != 0;
                j += 1;
            }
        }
        self.inflate(i)?;
        let grid = Grid::new(&self.options);
        let stride = self.options.stride as usize;
        let raw_slice = &self.raw[..self.raw_len];

        if is_anchor {
            self.anchor.unsorted_guide.clear();
            self.anchor.guide.clear();
            if e.lattice {
                lattice::unpack_decoded(
                    raw_slice,
                    e.count as usize,
                    grid,
                    &[],
                    &mut self.reference,
                    true,
                    &mut self.anchor,
                    e.coding,
                    &mut self.tree,
                    &mut self.scratch,
                    capture_inspect,
                    preserve,
                    self.full_site_ids,
                )?;
            } else if e.spatial {
                let empty = Vec::new();
                undo_spatial_with_scratch(
                    raw_slice,
                    e.count as usize,
                    grid,
                    &empty,
                    &mut self.anchor,
                    Some(&mut self.scratch.depth),
                )?;
            } else {
                undo_ordered(raw_slice, &[], &mut self.anchor.bytes, stride)?;
            }
            check(
                checksum(&self.anchor.bytes) == e.crc,
                "Decoded checksum mismatch",
            )?;
        } else {
            self.working.unsorted_guide.clear();
            self.working.guide.clear();
            if e.lattice {
                lattice::unpack_decoded(
                    raw_slice,
                    e.count as usize,
                    grid,
                    &self.anchor.sites,
                    &mut self.reference,
                    false,
                    &mut self.working,
                    e.coding,
                    &mut self.tree,
                    &mut self.scratch,
                    capture_inspect,
                    false,
                    self.full_site_ids,
                )?;
            } else if e.spatial {
                undo_spatial_with_scratch(
                    raw_slice,
                    e.count as usize,
                    grid,
                    &self.anchor.sites,
                    &mut self.working,
                    Some(&mut self.scratch.depth),
                )?;
            } else {
                undo_ordered(
                    raw_slice,
                    &self.anchor.bytes,
                    &mut self.working.bytes,
                    stride,
                )?;
            }
            check(
                checksum(&self.working.bytes) == e.crc,
                "Decoded checksum mismatch",
            )?;
        }
        Ok(())
    }

    fn decode_inner(&mut self, i: usize, capture_inspect: bool) -> Result<()> {
        let key = self
            .toc
            .get(i)
            .ok_or(crate::Error::Invalid("Drawing index out of range"))?
            .key as usize;
        if self.cached != key as u32 {
            self.cached = u32::MAX;
            self.read_drawing(key, true, capture_inspect && i == key)?;
            self.cached = key as u32;
        } else if capture_inspect && i == key && self.anchor.guide.is_empty() {
            self.read_drawing(key, true, true)?;
        }
        if i != key {
            self.read_drawing(i, false, capture_inspect)?;
        }
        Ok(())
    }

    /// Decode drawing `i` and return its exact raw record bytes.
    pub fn decode(&mut self, i: usize) -> Result<&[u8]> {
        self.decode_inner(i, false)?;
        let key = self.toc[i].key as usize;
        if i == key {
            Ok(&self.anchor.bytes)
        } else {
            Ok(&self.working.bytes)
        }
    }

    /// Decode drawing `i` and return predicted display RGB + color source per site in draw order.
    /// Returns an empty slice for non-lattice packets.
    pub fn inspect(&mut self, i: usize) -> Result<&[u8]> {
        self.decode_inner(i, true)?;
        let key = self.toc[i].key as usize;
        if i == key {
            Ok(&self.anchor.guide)
        } else {
            Ok(&self.working.guide)
        }
    }
}

#[cfg(feature = "zstd")]
impl Decoder<crate::wire::FileSource, crate::codec::ZstdCodec> {
    /// Open a WindSplat file using the native `libzstd` backend.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let source = crate::wire::FileSource::open(path)?;
        let zstd = crate::codec::ZstdCodec::new()?;
        Self::new(source, zstd)
    }
}

#[cfg(all(feature = "std", feature = "ruzstd"))]
impl Decoder<crate::wire::FileSource, crate::codec::RuzstdDecoder> {
    /// Open a WindSplat file using the pure-Rust `ruzstd` backend.
    pub fn open_ruzstd(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let source = crate::wire::FileSource::open(path)?;
        Self::new(source, crate::codec::RuzstdDecoder::new())
    }
}

#[cfg(feature = "ruzstd")]
impl<'a> Decoder<&'a [u8], crate::codec::RuzstdDecoder> {
    /// Open an in-memory WindSplat slice using the pure-Rust `#![no_std]` `ruzstd` backend.
    pub fn from_slice_ruzstd(data: &'a [u8]) -> Result<Self> {
        Self::new(data, crate::codec::RuzstdDecoder::new())
    }
}

#[cfg(feature = "zstd")]
impl<'a> Decoder<&'a [u8], crate::codec::ZstdCodec> {
    /// Open an in-memory WindSplat slice using the native `libzstd` backend.
    pub fn from_slice_zstd(data: &'a [u8]) -> Result<Self> {
        Self::new(data, crate::codec::ZstdCodec::new()?)
    }
}
