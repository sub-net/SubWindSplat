use alloc::vec::Vec;

use crate::codec::zstd_compress_bound;
use crate::error::{check, Error, Result};
use crate::grid::Grid;
use crate::rans;

/// Size in bytes of the fixed WSP file header.
pub const HEADER_SIZE: usize = 40;
/// Size in bytes of each directory entry row.
pub const ENTRY_SIZE: usize = 64;
/// Maximum records allowed in a single drawing.
pub const MAX_RECORDS: u32 = 1_048_576;
/// Maximum drawings allowed in a stream.
pub const MAX_DRAWINGS: u32 = 1_000_000;

/// Stream encoding and container configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Bytes per record: `16` (registered) or `32` (ordered).
    pub stride: u32,
    /// Timeline ticks per second numerator.
    pub fps_num: u32,
    /// Timeline ticks per second denominator.
    pub fps_den: u32,
    /// Registration grid width (1..=4096).
    pub width: u32,
    /// Registration grid height (1..=4096).
    pub height: u32,
    /// Maximum drawings per keyframe group (1..=64).
    pub group: u32,
    /// Zstandard compression effort (1..=19).
    pub level: i32,
    /// Optional 32x32 motion search for registered animation.
    pub motion: bool,
    /// Final offline Zstd sweep at levels 19 and 22 on chosen packets.
    pub tight: bool,
    /// Rate-optimal DP keyframe planner (`lattice` + `group <= 4`).
    pub plan: bool,
    /// Enable WSP3 two-layer lattice transform (16-byte registered input only).
    pub lattice: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            stride: 32,
            fps_num: 24,
            fps_den: 1,
            width: 1920,
            height: 1080,
            group: 4,
            level: 9,
            motion: false,
            tight: false,
            plan: false,
            lattice: false,
        }
    }
}

/// Per-drawing timing and camera lens metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timing {
    pub frame: u32,
    pub hold: u32,
    pub lens: [f32; 4],
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            frame: 0,
            hold: 1,
            lens: [0.0; 4],
        }
    }
}

/// One input drawing supplied to [`crate::encode`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drawing {
    pub timing: Timing,
    pub records: Vec<u8>,
    pub cut: bool,
}

/// Directory entry describing one drawing packet in a WSP container.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Entry {
    pub timing: Timing,
    pub count: u32,
    pub key: u32,
    pub bytes: u32,
    pub offset: u64,
    pub raw: u32,
    pub crc: u32,
    pub packet_crc: u32,
    pub spatial: bool,
    pub lattice: bool,
    pub coding: u32,
}

/// Summary statistics produced by [`crate::encode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub records: u64,
    pub uncompressed: u64,
    pub intra: u64,
    pub encoded: u64,
    pub keys: u32,
    pub spatial: u32,
}

/// Optional trajectory audit point yielded by `track()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrackPoint {
    pub id: u64,
    pub age: u32,
    pub x: u16,
    pub y: u16,
}

/// Options for WSP3 -> WSP4 offline tracking optimization.
#[derive(Clone, Debug)]
pub struct TrackOptions {
    pub level: i32,
    pub tight: bool,
    pub cuts: Vec<u32>,
}

impl Default for TrackOptions {
    fn default() -> Self {
        Self {
            level: 16,
            tight: false,
            cuts: Vec::new(),
        }
    }
}

/// Statistics produced by `track()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrackStats {
    pub input: u64,
    pub control: u64,
    pub unlinked: u64,
    pub pairwise: u64,
    pub output: u64,
    pub links: u64,
    pub continued: u64,
    pub displaced: u64,
    pub longest: u32,
    pub uses: u32,
    pub fine: u32,
    pub compact: u32,
}

/// Options for WSP4 -> WSP5 (`tree`) and WSP5 -> WSP6 (`accelerate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeOptions {
    pub level: i32,
    pub tight: bool,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            level: 16,
            tight: false,
        }
    }
}

/// Statistics produced by `tree()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeStats {
    pub input: u64,
    pub spatial: u64,
    pub temporal: u64,
    pub output: u64,
    pub splits: u64,
    pub merges: u64,
    pub duplicates: u64,
    pub tested: u32,
    pub trees: u32,
    pub referenced: u32,
    pub detail: u32,
}

/// Statistics produced by `accelerate()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastStats {
    pub input: u64,
    pub output: u64,
    pub tested: u32,
    pub accelerated: u32,
}

/// IEEE CRC-32 (ISO-HDLC), hardware-accelerated via `crc32fast`.
#[inline]
pub fn checksum(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[inline]
pub(crate) fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub(crate) fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn set_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// Validate container options against WSP specification bounds.
pub fn validate_options(o: &Options) -> Result<()> {
    check(
        o.stride == 16 || (o.stride == 32 && !o.lattice),
        "Record width",
    )?;
    check(
        !o.plan || (o.lattice && o.group <= 4),
        "Planning requires lattice and group <= 4",
    )?;
    check(
        o.width > 0 && o.width <= 4096 && o.height > 0 && o.height <= 4096,
        "Invalid registration grid",
    )?;
    check(
        o.fps_num != 0
            && o.fps_den != 0
            && (1..=64).contains(&o.group)
            && (1..=19).contains(&o.level),
        "Invalid options",
    )?;
    Ok(())
}

/// Validate drawing timing and timeline contiguity.
pub fn validate_timing(t: &Timing, prev: Option<&Entry>) -> Result<()> {
    check(
        t.hold != 0 && u64::from(t.frame) + u64::from(t.hold) <= u64::from(u32::MAX),
        "Invalid duration",
    )?;
    if let Some(p) = prev {
        check(
            t.frame == p.timing.frame.wrapping_add(p.timing.hold),
            "Non-contiguous timeline",
        )?;
    }
    for &a in &t.lens {
        check(a.is_finite(), "Invalid lens")?;
    }
    Ok(())
}

/// Serialize the 40-byte WSP header and 64-byte/entry directory with CRC-32.
pub fn build_directory(
    o: &Options,
    toc: &[Entry],
    tracked: bool,
    tree: bool,
    fast: bool,
) -> Vec<u8> {
    let ver = if fast {
        b'6'
    } else if tree {
        b'5'
    } else if tracked {
        b'4'
    } else if o.lattice {
        b'3'
    } else {
        b'2'
    };
    let mut b = Vec::with_capacity(HEADER_SIZE + ENTRY_SIZE * toc.len());
    b.extend_from_slice(&[b'W', b'S', b'P', ver]);
    for x in [
        toc.len() as u32,
        o.stride,
        o.fps_num,
        o.fps_den,
        o.width,
        o.height,
        o.group,
        0u32,
        0u32,
    ] {
        put_u32(&mut b, x);
    }
    for e in toc {
        put_u32(&mut b, e.timing.frame);
        put_u32(&mut b, e.timing.hold);
        put_u32(&mut b, e.count);
        put_u32(&mut b, e.key);
        put_u32(&mut b, e.offset as u32);
        put_u32(&mut b, (e.offset >> 32) as u32);
        put_u32(&mut b, e.bytes);
        put_u32(&mut b, e.raw);
        put_u32(&mut b, e.crc);
        put_u32(&mut b, e.packet_crc);
        put_u32(&mut b, if e.lattice { 2 } else { u32::from(e.spatial) });
        put_u32(&mut b, e.coding);
        for f in e.timing.lens {
            put_u32(&mut b, f.to_bits());
        }
    }
    let crc = checksum(&b);
    set_u32(&mut b, 36, crc);
    b
}

/// Random-access byte source for [`crate::Decoder`].
///
/// Enables 2-read random seek on files (`std`) as well as zero-copy slices in `#![no_std]`.
pub trait StreamSource {
    /// Total byte length of the WSP stream.
    fn len(&self) -> u64;

    /// Returns `true` if the stream has zero length.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read exactly `dst.len()` bytes starting at `offset`.
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()>;
}

impl StreamSource for &[u8] {
    #[inline]
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    #[inline]
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let start =
            usize::try_from(offset).map_err(|_| Error::Invalid("Stream read out of bounds"))?;
        let end = start
            .checked_add(dst.len())
            .ok_or(Error::Invalid("Stream read out of bounds"))?;
        let slice = self
            .get(start..end)
            .ok_or(Error::Invalid("Stream read out of bounds"))?;
        dst.copy_from_slice(slice);
        Ok(())
    }
}

impl StreamSource for Vec<u8> {
    #[inline]
    fn len(&self) -> u64 {
        Vec::len(self) as u64
    }

    #[inline]
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let mut s = self.as_slice();
        s.read_exact_at(offset, dst)
    }
}

#[cfg(feature = "std")]
pub struct FileSource {
    file: std::fs::File,
    len: u64,
}

#[cfg(feature = "std")]
impl FileSource {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|_| Error::Invalid("Cannot open stream"))?;
        let len = file
            .metadata()
            .map_err(|_| Error::Invalid("Cannot open stream"))?
            .len();
        Ok(Self { file, len })
    }
}

#[cfg(feature = "std")]
impl StreamSource for FileSource {
    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    #[cfg(unix)]
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        self.file
            .read_exact_at(dst, offset)
            .map_err(|_| Error::Invalid("Corrupt packet"))
    }

    #[cfg(not(unix))]
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|_| Error::Invalid("Corrupt packet"))?;
        self.file
            .read_exact(dst)
            .map_err(|_| Error::Invalid("Corrupt packet"))?;
        Ok(())
    }
}

/// Parsed and strictly validated stream header + directory.
pub(crate) struct ParsedDirectory {
    pub version: u32,
    pub options: Options,
    pub toc: Vec<Entry>,
    pub key_count: u32,
    pub delta_count: u32,
    pub packet_peak: u32,
    pub raw_peak: u32,
}

/// Parse and strictly validate the WSP2-WSP6 header and directory table.
pub(crate) fn parse_directory<S: StreamSource>(source: &mut S) -> Result<ParsedDirectory> {
    let length = source.len();
    check(length >= HEADER_SIZE as u64, "Invalid WSP header")?;
    let mut b = alloc::vec![0u8; HEADER_SIZE];
    source.read_exact_at(0, &mut b)?;
    check(
        &b[0..3] == b"WSP" && (b'2'..=b'6').contains(&b[3]),
        "Invalid WSP header",
    )?;
    let version = u32::from(b[3] - b'0');
    let mut o = Options {
        lattice: version >= 3,
        ..Options::default()
    };
    let n = read_u32(&b, 4);
    let dir_bytes = HEADER_SIZE as u64 + ENTRY_SIZE as u64 * u64::from(n);
    check(
        n > 0 && n <= MAX_DRAWINGS && length >= dir_bytes && read_u32(&b, 32) == 0,
        "Invalid directory size",
    )?;
    o.stride = read_u32(&b, 8);
    o.fps_num = read_u32(&b, 12);
    o.fps_den = read_u32(&b, 16);
    o.width = read_u32(&b, 20);
    o.height = read_u32(&b, 24);
    o.group = read_u32(&b, 28);
    validate_options(&o)?;

    let dir_size = dir_bytes as usize;
    b.resize(dir_size, 0);
    let crc = read_u32(&b, 36);
    set_u32(&mut b, 36, 0);
    source.read_exact_at(HEADER_SIZE as u64, &mut b[HEADER_SIZE..])?;
    check(checksum(&b) == crc, "Invalid directory checksum")?;

    let grid = Grid::new(&o);
    let mut end = dir_bytes;
    let mut toc = Vec::with_capacity(n as usize);
    let mut key_count = 0u32;
    let mut delta_count = 0u32;
    let mut packet_peak = 0u32;
    let mut raw_peak = 0u32;

    for i in 0..n {
        let j = HEADER_SIZE + ENTRY_SIZE * i as usize;
        let transform = read_u32(&b, j + 40);
        let coding = read_u32(&b, j + 44);
        let spatial = transform != 0;
        let lattice = transform == 2;
        let mut lens = [0.0f32; 4];
        for (idx, slot) in lens.iter_mut().enumerate() {
            *slot = f32::from_bits(read_u32(&b, j + 48 + idx * 4));
        }
        let e = Entry {
            timing: Timing {
                frame: read_u32(&b, j),
                hold: read_u32(&b, j + 4),
                lens,
            },
            count: read_u32(&b, j + 8),
            key: read_u32(&b, j + 12),
            offset: u64::from(read_u32(&b, j + 16)) | (u64::from(read_u32(&b, j + 20)) << 32),
            bytes: read_u32(&b, j + 24),
            raw: read_u32(&b, j + 28),
            crc: read_u32(&b, j + 32),
            packet_crc: read_u32(&b, j + 36),
            spatial,
            lattice,
            coding,
        };
        let max_transform = if o.lattice { 2 } else { 1 };
        let coding_ok = e.coding == 0
            || (version >= 4
                && e.lattice
                && (e.coding & 1) != 0
                && (e.key != i || (e.coding & 10) == 0)
                && (e.coding <= 3
                    || (version >= 5
                        && e.coding < if version == 6 { 64 } else { 32 }
                        && (e.coding & 4) != 0)));
        check(transform <= max_transform && coding_ok, "Unknown transform")?;
        validate_timing(&e.timing, toc.last())?;
        check(
            e.count > 0 && e.count <= MAX_RECORDS && e.offset == end && e.bytes > 0,
            "Packet bounds",
        )?;

        if e.coding != 0 {
            let minimum = if (e.coding & 16) != 0 {
                rans::context::EXPANDED
            } else {
                rans::context::MINIMUM
            };
            let prefix = 28u64 + minimum as u64;
            let size = prefix
                + if (e.coding & 4) != 0 {
                    8 + 2 * u64::from(e.count)
                } else {
                    5 * u64::from(e.count)
                };
            let span = if (e.coding & 2) != 0 { 16u64 } else { 32u64 };
            let field = if e.key == i {
                0
            } else {
                3 * u64::from(o.width).div_ceil(span) * u64::from(o.height).div_ceil(span)
            };
            let max_raw = prefix
                + if (e.coding & 4) != 0 { 4 } else { 0 }
                + 5 * 256 * 4
                + 23 * u64::from(e.count)
                + field;
            check(
                u64::from(grid.grid) * 5 <= (1u64 << 24)
                    && u64::from(e.raw) >= size + field
                    && u64::from(e.raw) <= max_raw,
                "Context size",
            )?;
        } else if e.lattice {
            let size = 28u64 + 10 * u64::from(e.count);
            let field_max = 3 * u64::from(o.width).div_ceil(32) * u64::from(o.height).div_ceil(32);
            let max_raw = size
                + 5 * 256 * 4
                + rans::paint::HEADER_BYTES as u64
                + 8 * u64::from(e.count)
                + field_max;
            check(
                u64::from(grid.grid) * 5 <= (1u64 << 24)
                    && u64::from(e.raw) >= size
                    && u64::from(e.raw) <= max_raw,
                "Lattice size",
            )?;
        } else if e.spatial {
            let field_max = 2 * u64::from(o.width).div_ceil(32) * u64::from(o.height).div_ceil(32);
            check(
                o.stride == 16
                    && u64::from(grid.grid) * 5 <= (1u64 << 24)
                    && u64::from(e.raw) >= 4 + 16 * u64::from(e.count)
                    && u64::from(e.raw) <= 4 + 18 * u64::from(e.count) + field_max,
                "Spatial size",
            )?;
        } else {
            let expected = 8 + u64::from(o.stride) * u64::from(e.count);
            check(
                u64::from(e.raw) == expected
                    || (o.stride == 32 && u64::from(e.raw) == 12 + 32 * u64::from(e.count)),
                "Ordered size",
            )?;
        }

        check(
            (e.bytes as usize) <= zstd_compress_bound(e.raw as usize),
            "Packet too large",
        )?;
        if e.lattice {
            if e.key == i {
                key_count = key_count.max(e.count);
            } else {
                delta_count = delta_count.max(e.count);
            }
            packet_peak = packet_peak.max(e.bytes);
            raw_peak = raw_peak.max(e.raw);
        }
        let dep_ok = if e.key == i {
            true
        } else if i > 0 {
            let prev = &toc[i as usize - 1];
            if e.key == prev.key && i - e.key < o.group {
                let anchor = &toc[e.key as usize];
                anchor.spatial == e.spatial && anchor.lattice == e.lattice
            } else {
                false
            }
        } else {
            false
        };
        check(dep_ok, "Illegal dependency")?;
        end = end
            .checked_add(u64::from(e.bytes))
            .ok_or(Error::Invalid("Incorrect file length"))?;
        toc.push(e);
    }
    check(end == length, "Incorrect file length")?;

    Ok(ParsedDirectory {
        version,
        options: o,
        toc,
        key_count,
        delta_count,
        packet_peak,
        raw_peak,
    })
}
