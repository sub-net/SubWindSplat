/*
 * SubWindSplat C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubWindSplat contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 * See LICENSE for full MITNC-1.1 terms.
 */

#ifndef SUB_WINDSPLAT_H
#define SUB_WINDSPLAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_WSP_VERSION_MAJOR 0
#define SUB_WSP_VERSION_MINOR 10
#define SUB_WSP_VERSION_PATCH 1
#define SUB_WSP_VERSION_STRING "0.10.1"

/* Return codes for functions returning int32_t. */
#define SUB_WSP_OK 0
#define SUB_WSP_ERR_NULL_POINTER -1
#define SUB_WSP_ERR_INVALID_ARG -2
#define SUB_WSP_ERR_BUFFER_TOO_SMALL -3
#define SUB_WSP_ERR_CODEC -4
#define SUB_WSP_ERR_UNSUPPORTED -5
#define SUB_WSP_ERR_PANIC -6

/*
 * Opaque WindSplat stream decoder handle.
 *
 * Thread safety: a single SubWspDecoder handle is NOT thread-safe for
 * concurrent mutation; serialize calls taking the same handle (or use one
 * handle per thread). Handles must be released exactly once via sub_wsp_close().
 */
typedef struct SubWspDecoder SubWspDecoder;

/* Container-level stream metadata. */
typedef struct SubWspStreamInfo {
    uint32_t format_version;  /* Container version (2..=6) */
    uint32_t drawing_count;   /* Number of drawings in the stream */
    uint32_t stride;          /* Bytes per splat record (16 or 32) */
    uint32_t width;           /* Registration grid width */
    uint32_t height;          /* Registration grid height */
    uint32_t fps_num;         /* Timeline ticks per second numerator */
    uint32_t fps_den;         /* Timeline ticks per second denominator */
    uint32_t group;           /* Max drawings per keyframe group */
    uint32_t key_count;       /* Number of keyframe drawings */
    uint32_t spatial_count;   /* Number of spatially registered drawings */
    uint64_t total_raw_bytes; /* Sum of decoded bytes across all drawings */
    uint64_t max_frame_bytes; /* Largest single drawing size in bytes */
} SubWspStreamInfo;

/* Directory metadata for a single drawing entry. */
typedef struct SubWspEntryInfo {
    uint32_t frame;         /* Timeline start tick */
    uint32_t hold;          /* Timeline hold duration in ticks */
    float    lens[4];       /* Camera lens metadata */
    uint32_t record_count;  /* Number of splat records in this drawing */
    uint32_t decoded_bytes; /* record_count * stride */
    uint32_t key_index;     /* Index of keyframe drawing for this entry */
    uint32_t packet_bytes;  /* Compressed packet size in bytes */
    uint64_t packet_offset; /* Byte offset of compressed packet in stream */
    uint32_t raw_bytes;     /* Decompressed packet payload size in bytes */
    uint32_t decoded_crc;   /* Expected IEEE CRC-32 of decoded record bytes */
    uint32_t packet_crc;    /* Expected IEEE CRC-32 of compressed packet */
    uint32_t coding;        /* WSP coding flags bitmask */
    uint8_t  spatial;       /* Non-zero if spatially registered */
    uint8_t  lattice;       /* Non-zero if WSP3+ lattice encoded */
    uint8_t  _reserved[6];  /* Reserved zero bytes for 8-byte alignment */
} SubWspEntryInfo;

/*
 * Return the static NUL-terminated library version string (e.g. "0.10.1").
 * Does not modify sub_wsp_last_error().
 */
const char *sub_wsp_version(void);

/*
 * Return a thread-local NUL-terminated error message from the last failed
 * call on the calling thread, or "" if the most recent fallible call succeeded.
 *
 * The returned pointer remains valid until the next fallible sub_wsp_* call on
 * the same thread. sub_wsp_version() and sub_wsp_close() preserve the recorded
 * error so callers may close handles before inspecting sub_wsp_last_error().
 */
const char *sub_wsp_last_error(void);

/*
 * Open a WindSplat stream from an in-memory byte buffer using the default
 * Zstd backend (libzstd when enabled, otherwise pure-Rust ruzstd).
 *
 * Preconditions: `data` must be non-NULL and readable for `len` bytes during
 * the call. The input buffer is copied internally and may be freed by the
 * caller immediately after this function returns.
 * Returns NULL on error (inspect sub_wsp_last_error()).
 */
SubWspDecoder *sub_wsp_open_bytes(const uint8_t *data, size_t len);

/*
 * Open a WindSplat stream from an in-memory byte buffer using the pure-Rust
 * ruzstd decoder backend.
 *
 * Preconditions: `data` must be non-NULL and readable for `len` bytes during
 * the call. The input buffer is copied internally and may be freed by the
 * caller immediately after this function returns.
 * Returns NULL on error or if the library was built without ruzstd support.
 */
SubWspDecoder *sub_wsp_open_bytes_ruzstd(const uint8_t *data, size_t len);

/*
 * Query container-level stream metadata.
 * Preconditions: `decoder` must be a live handle; `out_info` must be a valid
 * writable pointer to SubWspStreamInfo.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_info(const SubWspDecoder *decoder, SubWspStreamInfo *out_info);

/*
 * Query directory metadata for drawing `index` (0 <= index < drawing_count).
 * Preconditions: `decoder` must be a live handle; `out_entry` must be a valid
 * writable pointer to SubWspEntryInfo.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_entry_info(
    const SubWspDecoder *decoder,
    uint32_t index,
    SubWspEntryInfo *out_entry
);

/*
 * Locate the drawing index covering absolute timeline `tick` (including holds).
 * Preconditions: `decoder` must be a live handle; `out_index` must be a valid
 * writable pointer to uint32_t.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_find_tick(
    const SubWspDecoder *decoder,
    uint32_t tick,
    uint32_t *out_index
);

/*
 * Decode drawing `index` into caller-provided `out_buf` of capacity `out_cap`.
 *
 * Preconditions:
 * - `decoder` must be a live, exclusively accessed handle.
 * - If `out_buf` is non-NULL, it must be writable for `out_cap` bytes.
 * - If `out_len` is non-NULL, it must be writable for `size_t` and must NOT
 *   overlap `out_buf[0..out_cap]` (overlap returns SUB_WSP_ERR_INVALID_ARG).
 *
 * If `out_len` is non-NULL, `*out_len` receives the exact byte length of the
 * decoded drawing (even when SUB_WSP_ERR_BUFFER_TOO_SMALL is returned, allowing
 * a size query by passing `out_buf = NULL, out_cap = 0, out_len = &needed`).
 *
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_decode(
    SubWspDecoder *decoder,
    uint32_t index,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

/*
 * Decode and verify CRC-32 checksums for every drawing in the stream.
 * Preconditions: `decoder` must be a live, exclusively accessed handle.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_verify(SubWspDecoder *decoder);

/*
 * Close and free a decoder handle. Passing NULL is a safe no-op.
 * Preconditions: if non-NULL, `decoder` must be a live handle returned by
 * sub_wsp_open_bytes*() and must not be closed twice or accessed afterward.
 * Preserves sub_wsp_last_error().
 */
void sub_wsp_close(SubWspDecoder *decoder);

/* =========================================================================
 * Additive AtlasLC (WSA1) object-centric 3DGS compression API
 * ========================================================================= */

/* WSA1 header flags bitmask. */
#define SUB_WSP_ATLAS_FLAG_HAS_SH1 1u
#define SUB_WSP_ATLAS_FLAG_COMPACT_ROT_8BIT 2u
#define SUB_WSP_ATLAS_FLAG_ZSTD_PLANES 4u
#define SUB_WSP_ATLAS_FLAG_RANS_PLANES 8u

/* WSA1 plane entropy codec values for SubWspAtlasOptions.plane_codec. */
#define SUB_WSP_ATLAS_CODEC_RAW 0u
#define SUB_WSP_ATLAS_CODEC_ZSTD 1u
#define SUB_WSP_ATLAS_CODEC_RANS 2u

/* WSA1 2D spatial predictor values for SubWspAtlasOptions.predictor. */
#define SUB_WSP_ATLAS_PREDICTOR_RAW 0u
#define SUB_WSP_ATLAS_PREDICTOR_LEFT_DELTA 1u
#define SUB_WSP_ATLAS_PREDICTOR_MED_2D 2u
#define SUB_WSP_ATLAS_PREDICTOR_PAETH_2D 3u
#define SUB_WSP_ATLAS_PREDICTOR_AUTO 255u

/*
 * Standard 3D Gaussian Splatting record in right-handed metric object space.
 * Matches sub_windsplat_core::atlas::Gaussian3D.
 */
typedef struct SubWspAtlasGaussian {
    float   pos[3];       /* Gaussian mean (x, y, z) in metres */
    float   scale[3];     /* Log-scale (ln(sx), ln(sy), ln(sz)) */
    float   rot[4];       /* Orientation quaternion (w, x, y, z) */
    float   opacity;      /* Logit opacity */
    float   sh_dc[3];     /* Degree-0 spherical harmonics base RGB */
    float   sh_rest[9];   /* Optional degree-1 SH (3 basis coefficients x RGB) */
    uint8_t has_sh1;      /* Non-zero if sh_rest is populated */
    uint8_t _reserved[3]; /* Reserved zero bytes for 4-byte alignment */
} SubWspAtlasGaussian;

/* Configuration for AtlasLC (WSA1) encoding. Initialize via sub_wsp_atlas_options_default(). */
typedef struct SubWspAtlasOptions {
    uint32_t grid_resolution;       /* Coarse grid resolution G in [4, 64] (default 32) */
    float    retention_ratio;       /* Target retention ratio in (0.0, 1.0] (default 0.5) */
    uint32_t target_splats;         /* Explicit target splat count (0 = use retention_ratio) */
    float    silhouette_weight;     /* Exterior boundary cell importance boost (default 2.0) */
    uint32_t min_per_boundary_cell; /* Min splats per occupied boundary cell (default 1) */
    int32_t  zstd_level;            /* Zstd compression level in [1, 19] (default 6) */
    uint8_t  pos_bits;              /* Position quantization bits in [12, 16] (default 16) */
    uint8_t  compact_rot;           /* Non-zero for compact 24-bit smallest-three rotations */
    uint8_t  include_sh1;           /* Non-zero to emit degree-1 SH planes */
    uint8_t  predictor;             /* SUB_WSP_ATLAS_PREDICTOR_* (default AUTO=255) */
    uint8_t  plane_codec;           /* SUB_WSP_ATLAS_CODEC_* (default ZSTD=1) */
    uint8_t  _reserved[3];          /* Reserved zero bytes for 4-byte alignment */
} SubWspAtlasOptions;

/* Parsed WSA1 container metadata returned by sub_wsp_atlas_info(). */
typedef struct SubWspAtlasInfo {
    uint8_t  version;                  /* Container version (1) */
    uint8_t  flags;                    /* SUB_WSP_ATLAS_FLAG_* bitmask */
    uint8_t  pos_bits;                 /* Position quantization bits (12..=16) */
    uint8_t  plane_count;              /* Number of attribute planes in the table */
    uint32_t splat_count;              /* Number of Gaussians stored in the atlas */
    uint32_t atlas_width;              /* 2D atlas width W */
    uint32_t atlas_height;             /* 2D atlas height H */
    float    pos_min_m[3];             /* Bounding-box min (x, y, z) in metres */
    float    pos_max_m[3];             /* Bounding-box max (x, y, z) in metres */
    float    scale_log_min;            /* Minimum log-scale bound */
    float    scale_log_max;            /* Maximum log-scale bound */
    float    sh_min;                   /* Minimum SH coefficient bound */
    float    sh_max;                   /* Maximum SH coefficient bound */
    float    opacity_min;              /* Minimum logit opacity bound */
    float    opacity_max;              /* Maximum logit opacity bound */
    uint32_t header_crc32;             /* CRC-32C checksum over header bytes [0..68] */
    uint32_t _reserved;                /* Reserved zero bytes for 8-byte alignment */
    uint64_t uncompressed_plane_bytes; /* Sum of uncompressed plane byte lengths */
    uint64_t compressed_plane_bytes;   /* Sum of compressed plane byte lengths */
    uint64_t encoded_bytes;            /* Total WSA1 container byte length */
} SubWspAtlasInfo;

/*
 * Library-owned WSA1 byte buffer populated by sub_wsp_atlas_encode().
 * Must be released exactly once via sub_wsp_atlas_free().
 */
typedef struct SubWspAtlasBuffer {
    uint8_t *data;      /* Pointer to WSA1 container bytes (or NULL) */
    size_t   len;       /* Byte length of valid WSA1 payload */
    size_t   _capacity; /* Internal allocator capacity; do not modify */
} SubWspAtlasBuffer;

/*
 * Populate `*out_options` with default AtlasLC encoding options.
 * Passing NULL is a safe no-op. Does not modify sub_wsp_last_error().
 */
void sub_wsp_atlas_options_default(SubWspAtlasOptions *out_options);

/*
 * Parse and validate a WSA1 container header and plane table without
 * decompressing payloads.
 *
 * Preconditions: `data` must be readable for `len` bytes; `out_info` must be
 * a valid writable pointer to SubWspAtlasInfo.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_info(
    const uint8_t *data,
    size_t len,
    SubWspAtlasInfo *out_info
);

/*
 * Encode `count` 3DGS Gaussians into a WSA1 container stored in `*out_buf`.
 *
 * Preconditions:
 * - `splats` must point to `count` (> 0) readable SubWspAtlasGaussian records.
 * - `options` may be NULL to use default AtlasLC options.
 * - `out_buf` must be a valid writable pointer to SubWspAtlasBuffer and must
 *   not already hold an unfreed buffer.
 *
 * On success, `*out_buf` owns heap memory that must be freed via
 * sub_wsp_atlas_free(out_buf). On error, `*out_buf` is zeroed.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_encode(
    const SubWspAtlasGaussian *splats,
    size_t count,
    const SubWspAtlasOptions *options,
    SubWspAtlasBuffer *out_buf
);

/*
 * Decode a WSA1 container into caller-provided `out_splats` (capacity
 * `out_cap_count` Gaussians) using the default backend (libzstd when enabled,
 * otherwise pure-Rust ruzstd / built-in rANS).
 *
 * If `out_count` is non-NULL, `*out_count` receives the exact splat count
 * (even when SUB_WSP_ERR_BUFFER_TOO_SMALL is returned, allowing a size query
 * via `out_splats = NULL, out_cap_count = 0, out_count = &needed`).
 *
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_decode(
    const uint8_t *data,
    size_t len,
    SubWspAtlasGaussian *out_splats,
    size_t out_cap_count,
    size_t *out_count
);

/*
 * Decode a WSA1 container into caller-provided `out_splats` using the
 * pure-Rust ruzstd backend (and built-in rANS for RANS_PLANES).
 *
 * Follows the same size-query and buffer rules as sub_wsp_atlas_decode().
 * Returns SUB_WSP_ERR_UNSUPPORTED if built without ruzstd support.
 */
int32_t sub_wsp_atlas_decode_ruzstd(
    const uint8_t *data,
    size_t len,
    SubWspAtlasGaussian *out_splats,
    size_t out_cap_count,
    size_t *out_count
);

/*
 * Release a SubWspAtlasBuffer populated by sub_wsp_atlas_encode() or
 * sub_wsp_atlas_lod_encode() and zero its fields. Passing NULL or a zeroed
 * buffer is a safe no-op. Preserves sub_wsp_last_error().
 */
void sub_wsp_atlas_free(SubWspAtlasBuffer *buf);

/* =========================================================================
 * Additive Progressive LOD Streaming (WSAP) API
 * ========================================================================= */

#define SUB_WSP_ATLAS_MAX_LOD_LAYERS 8u

/* Per-layer directory metadata inside a WSAP progressive container. */
typedef struct SubWspAtlasLodLayerInfo {
    uint8_t  layer_index;  /* Zero-based layer index (0 = base silhouette) */
    uint8_t  _reserved[3]; /* Reserved zero bytes for 4-byte alignment */
    uint32_t byte_offset;  /* Byte offset of embedded WSA1 payload in WSAP */
    uint32_t byte_len;     /* Byte length of embedded WSA1 payload */
    uint32_t splat_count;  /* Number of Gaussians stored in this layer */
    uint32_t layer_crc32;  /* CRC-32C checksum over this layer's WSA1 bytes */
} SubWspAtlasLodLayerInfo;

/* Parsed WSAP progressive LOD container header and layer table. */
typedef struct SubWspAtlasLodInfo {
    uint8_t  version;           /* Container version (1) */
    uint8_t  layer_count;       /* Number of progressive layers (1..=8) */
    uint16_t flags;             /* Container flags */
    uint32_t total_splat_count; /* Sum of splats across all layers */
    uint32_t total_bytes;       /* Total WSAP container byte length */
    uint8_t  base_flags;        /* Embedded WSA1 header flags */
    uint8_t  pos_bits;          /* Embedded WSA1 position bits (12..=16) */
    uint8_t  _reserved[2];      /* Reserved zero bytes for 4-byte alignment */
    uint32_t header_crc32;      /* CRC-32C checksum over header bytes [0..28] */
    SubWspAtlasLodLayerInfo layers[SUB_WSP_ATLAS_MAX_LOD_LAYERS];
} SubWspAtlasLodInfo;

/*
 * Encode `count` 3DGS Gaussians into a silhouette-first multi-layer WSAP
 * progressive container stored in `*out_buf`.
 *
 * Preconditions:
 * - `splats` must point to `count` (> 0) readable SubWspAtlasGaussian records.
 * - `base_options` may be NULL for default AtlasLC options.
 * - `layer_fractions` may be NULL when `layer_count == 0` to use default
 *   3-layer fractions `[0.15, 0.35, 0.50]`; otherwise `layer_count` must be
 *   in `1..=SUB_WSP_ATLAS_MAX_LOD_LAYERS` and `layer_fractions` readable for
 *   `layer_count` floats.
 * - `out_buf` must be writable and disjoint from all input buffers.
 *
 * On success, `*out_buf` must be released via sub_wsp_atlas_free(out_buf).
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_lod_encode(
    const SubWspAtlasGaussian *splats,
    size_t count,
    const SubWspAtlasOptions *base_options,
    const float *layer_fractions,
    size_t layer_count,
    SubWspAtlasBuffer *out_buf
);

/*
 * Parse and validate a WSAP progressive container header and layer table
 * from its prefix without decompressing layer payloads.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_lod_info(
    const uint8_t *data,
    size_t len,
    SubWspAtlasLodInfo *out_info
);

/*
 * Validate CRC-32C and return a zero-copy pointer + byte length for embedded
 * WSA1 layer `layer_index` inside `data[0..len]`.
 *
 * The returned `*out_layer_ptr` borrows directly from `data` and remains valid
 * as long as `data` is alive; it may be passed straight to sub_wsp_atlas_info(),
 * sub_wsp_atlas_decode(), or sub_wsp_atlas_decode_ruzstd().
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_atlas_lod_extract_layer(
    const uint8_t *data,
    size_t len,
    uint32_t layer_index,
    const uint8_t **out_layer_ptr,
    size_t *out_layer_len
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_WINDSPLAT_H */
