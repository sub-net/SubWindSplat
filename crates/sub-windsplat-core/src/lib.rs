//! Bit-exact `#![no_std]` + `alloc` Rust implementation of the WindSplat (`WSP2`–`WSP6`)
//! lossless animated splat container format and codec.

#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[deny(unsafe_code)]
pub mod atlas;
pub mod codec;
pub mod compute;
pub mod decoder;
pub mod encoder;
pub mod error;
pub mod forest;
pub mod grid;
pub mod lattice;
pub mod ordered;
pub mod rans;
pub mod spatial;
pub mod tracking;
pub mod tree;
pub mod wire;

#[cfg(feature = "ruzstd")]
pub use codec::RuzstdDecoder;
#[cfg(feature = "zstd")]
pub use codec::ZstdCodec;
pub use codec::{parse_zstd_frame_content_size, zstd_compress_bound, FrameDecoder, FrameEncoder};
pub use compute::{ComputeFrame, ComputeInput, ComputePatch, ComputeSite};
pub use decoder::Decoder;
#[cfg(all(feature = "rayon", feature = "zstd"))]
pub use encoder::parallel;
#[cfg(feature = "std")]
pub use encoder::WriteSeekSink;
#[cfg(feature = "zstd")]
pub use encoder::{accelerate, encode, track, tree};
pub use encoder::{accelerate_with, encode_with, track_with, tree_with, StreamSink};
pub use error::{Error, Result};
pub use grid::{Grid, Point, Pose, Site};
#[cfg(feature = "std")]
pub use wire::FileSource;
pub use wire::{
    checksum, Drawing, Entry, FastStats, Options, Stats, StreamSource, Timing, TrackOptions,
    TrackPoint, TrackStats, TreeOptions, TreeStats, ENTRY_SIZE, HEADER_SIZE, MAX_DRAWINGS,
    MAX_RECORDS,
};
