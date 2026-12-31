#!/usr/bin/env bash
set -euo pipefail

# Build Debian packages for SubWindSplat:
#   - sub-windsplat_<ver>-1_<arch>.deb
#   - libsubwindsplat0_<ver>-1_<arch>.deb
#   - libsubwindsplat-dev_<ver>-1_<arch>.deb
#
# Uses dpkg-deb --root-owner-group, dpkg-shlibdeps, and apparent-size Installed-Size.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR=""
VERSION=""
ARCH=""
MULTIARCH=""
BIN_DIR=""
MAINTAINER="Sub-Net e.U. <info@sub-net.at>"
HOMEPAGE="https://git.exil.es/algo/SubWindSplat"

usage() {
    cat <<'EOF'
Usage: packaging/build-debs.sh --out-dir <DIR> [options]

Options:
  --out-dir <DIR>       Output directory for .deb packages and SHA256SUMS (required)
  --bin-dir <DIR>       Directory containing built sub-windsplat, libsub_windsplat.so, libsub_windsplat.a
                        (defaults to ${CARGO_TARGET_DIR:-target}/release)
  --version <VER>       Package upstream version, e.g. 0.6.0 or v0.6.0 (defaults to Cargo.toml workspace version)
  --arch <ARCH>         Debian architecture (defaults to dpkg-architecture -qDEB_HOST_ARCH)
  --multiarch <TUPLE>   Debian multiarch tuple (defaults to dpkg-architecture -qDEB_HOST_MULTIARCH)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --bin-dir)
            BIN_DIR="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --arch)
            ARCH="$2"
            shift 2
            ;;
        --multiarch)
            MULTIARCH="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${OUT_DIR}" ]]; then
    echo "error: --out-dir is required" >&2
    usage >&2
    exit 2
fi

CARGO_VERSION="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
HEADER_SRC="${REPO_ROOT}/crates/sub-windsplat-ffi/include/sub_windsplat.h"
HEADER_VERSION="$(awk -F'"' '/^#define SUB_WSP_VERSION_STRING[[:space:]]+"/ { print $2; exit }' "${HEADER_SRC}")"

if [[ -z "${VERSION}" ]]; then
    VERSION="${CARGO_VERSION}"
fi
VERSION="${VERSION#v}"
if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([~+-][0-9A-Za-z.+~-]+)?$ ]]; then
    echo "error: invalid version '${VERSION}'" >&2
    exit 2
fi
if [[ "${VERSION}" != "${CARGO_VERSION}" ]]; then
    echo "error: requested version '${VERSION}' does not match Cargo.toml workspace version '${CARGO_VERSION}'" >&2
    exit 1
fi
if [[ "${VERSION}" != "${HEADER_VERSION}" ]]; then
    echo "error: requested version '${VERSION}' does not match SUB_WSP_VERSION_STRING '${HEADER_VERSION}' in ${HEADER_SRC}" >&2
    exit 1
fi

SOVERSION="${VERSION%%.*}"
DEB_VERSION="${VERSION}-1"

if [[ -z "${ARCH}" ]]; then
    ARCH="$(dpkg-architecture -qDEB_HOST_ARCH 2>/dev/null || dpkg --print-architecture)"
fi
if [[ -z "${MULTIARCH}" ]]; then
    MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"
fi
if [[ -z "${BIN_DIR}" ]]; then
    BIN_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"
fi

CLI_BIN="${BIN_DIR}/sub-windsplat"
SO_BIN="${BIN_DIR}/libsub_windsplat.so"
A_BIN="${BIN_DIR}/libsub_windsplat.a"
PC_TEMPLATE="${REPO_ROOT}/crates/sub-windsplat-ffi/sub-windsplat.pc.in"
LICENSE_SRC="${REPO_ROOT}/LICENSE"
README_SRC="${REPO_ROOT}/README.md"
NOTICE_SRC="${REPO_ROOT}/NOTICE.md"

for req in "${CLI_BIN}" "${SO_BIN}" "${A_BIN}" "${HEADER_SRC}" "${PC_TEMPLATE}" "${LICENSE_SRC}" "${README_SRC}" "${NOTICE_SRC}"; do
    if [[ ! -f "${req}" ]]; then
        echo "error: required build artifact or source file missing: ${req}" >&2
        exit 1
    fi
done

# Verify SONAME embedded in shared library matches libsub_windsplat.so.<SOVERSION>.
EXPECTED_SONAME="libsub_windsplat.so.${SOVERSION}"
ACTUAL_SONAME="$(readelf -d "${SO_BIN}" | awk '/\(SONAME\)/ { gsub(/^\[|\]$/, "", $NF); print $NF; exit }')"
if [[ "${ACTUAL_SONAME}" != "${EXPECTED_SONAME}" ]]; then
    echo "error: SONAME mismatch in ${SO_BIN}: got '${ACTUAL_SONAME}', expected '${EXPECTED_SONAME}'" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

write_copyright() {
    local dst="$1"
    cat > "${dst}" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: SubWindSplat
Upstream-Contact: Sub-Net e.U. <info@sub-net.at>
Source: https://git.exil.es/algo/SubWindSplat

Files: *
Copyright: 2026 Sub-Net e.U. and SubWindSplat contributors
License: MITNC-1.1

Files: upstream/wind-splat
Copyright: 2026 WindSplat contributors
License: MIT
Comment:
 SubWindSplat is a bit-exact Rust re-implementation of the WindSplat
 (WSP2-WSP6) container format and codec
 (https://github.com/waltwildwest/wind-splat).

Files: third-party/zstd
Copyright: Meta Platforms, Inc. and affiliates
License: BSD-3-Clause-Zstd
Comment:
 Statically linked via zstd-safe / zstd-sys (https://github.com/facebook/zstd).

Files: third-party/ruzstd
Copyright: KillingSpark and ruzstd contributors
License: MIT
Comment:
 Statically linked pure-Rust Zstandard decoder
 (https://github.com/KillingSpark/zstd-rs).

Files: third-party/crc32fast
Copyright: Sam Rijs and crc32fast contributors
License: MIT
Comment:
 Statically linked IEEE CRC-32 implementation (dual-licensed MIT OR Apache-2.0;
 redistributed under MIT).

License: MITNC-1.1
EOF
    sed 's/^$/./; s/^/ /' "${LICENSE_SRC}" >> "${dst}"
    cat >> "${dst}" <<'EOF'

License: MIT
 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:
 .
 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.
 .
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.

License: BSD-3-Clause-Zstd
 BSD License
 .
 For Zstandard software
 .
 Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 .
 Redistribution and use in source and binary forms, with or without modification,
 are permitted provided that the following conditions are met:
 .
  * Redistributions of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.
 .
  * Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.
 .
  * Neither the name Facebook, nor Meta, nor the names of its contributors may
    be used to endorse or promote products derived from the distribution
    without specific prior written permission.
 .
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE IMPLIED
 WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
 ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
 ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OR
 OTHER DEALINGS IN THE SOFTWARE.
EOF
    chmod 0644 "${dst}"
}

compute_shlib_depends() {
    local elf_path="$1"
    local fallback="libc6 (>= 2.34), libgcc-s1"
    if ! command -v dpkg-shlibdeps >/dev/null 2>&1; then
        printf '%s' "${fallback}"
        return 0
    fi
    local work="${STAGE}/shlibdeps"
    mkdir -p "${work}/debian"
    cat > "${work}/debian/control" <<EOF
Source: sub-windsplat
Maintainer: ${MAINTAINER}

Package: sub-windsplat
Architecture: ${ARCH}
EOF
    local out
    if out="$(cd "${work}" && dpkg-shlibdeps -O "${elf_path}" 2>/dev/null)"; then
        local deps
        deps="$(printf '%s\n' "${out}" | awk -F'^shlibs:Depends=' 'NF == 2 { print $2; exit }')"
        if [[ -n "${deps}" ]]; then
            printf '%s' "${deps}"
            return 0
        fi
    fi
    printf '%s' "${fallback}"
}

installed_size_kb() {
    local root="$1"
    du -sk --apparent-size --exclude=DEBIAN "${root}" | awk '{ print $1 }'
}

# 1. sub-windsplat (CLI)
CLI_ROOT="${STAGE}/sub-windsplat"
install -d -m 0755 \
    "${CLI_ROOT}/DEBIAN" \
    "${CLI_ROOT}/usr/bin" \
    "${CLI_ROOT}/usr/share/doc/sub-windsplat"
install -m 0755 "${CLI_BIN}" "${CLI_ROOT}/usr/bin/sub-windsplat"
write_copyright "${CLI_ROOT}/usr/share/doc/sub-windsplat/copyright"
install -m 0644 "${README_SRC}" "${CLI_ROOT}/usr/share/doc/sub-windsplat/README.md"
install -m 0644 "${NOTICE_SRC}" "${CLI_ROOT}/usr/share/doc/sub-windsplat/NOTICE.md"

CLI_DEPENDS="$(compute_shlib_depends "${CLI_ROOT}/usr/bin/sub-windsplat")"
CLI_SIZE="$(installed_size_kb "${CLI_ROOT}")"
cat > "${CLI_ROOT}/DEBIAN/control" <<EOF
Package: sub-windsplat
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: ${CLI_SIZE}
Section: utils
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${CLI_DEPENDS}
Description: Lossless animated splat stream codec CLI (WSP2-WSP6)
 SubWindSplat is a bit-exact Rust implementation of the WindSplat (WSP2-WSP6)
 lossless seekable animated splat format and codec.
 .
 This package provides the sub-windsplat command-line tool for packing,
 tracking, tree optimization, GPU acceleration, inspection, verification,
 extraction, and benchmarking of WSP streams.
EOF

CLI_DEB="${OUT_DIR}/sub-windsplat_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${CLI_ROOT}" "${CLI_DEB}"

# 2. libsubwindsplat0 (shared library)
LIB_PKG="libsubwindsplat${SOVERSION}"
LIB_ROOT="${STAGE}/${LIB_PKG}"
install -d -m 0755 \
    "${LIB_ROOT}/DEBIAN" \
    "${LIB_ROOT}/usr/lib/${MULTIARCH}" \
    "${LIB_ROOT}/usr/share/doc/${LIB_PKG}"
install -m 0644 "${SO_BIN}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_windsplat.so.${VERSION}"
ln -s "libsub_windsplat.so.${VERSION}" "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_windsplat.so.${SOVERSION}"
write_copyright "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/copyright"
install -m 0644 "${NOTICE_SRC}" "${LIB_ROOT}/usr/share/doc/${LIB_PKG}/NOTICE.md"

printf 'activate-noawait ldconfig\n' > "${LIB_ROOT}/DEBIAN/triggers"
chmod 0644 "${LIB_ROOT}/DEBIAN/triggers"
printf 'libsub_windsplat %s %s (>= %s)\n' "${SOVERSION}" "${LIB_PKG}" "${VERSION}" > "${LIB_ROOT}/DEBIAN/shlibs"
chmod 0644 "${LIB_ROOT}/DEBIAN/shlibs"

LIB_DEPENDS="$(compute_shlib_depends "${LIB_ROOT}/usr/lib/${MULTIARCH}/libsub_windsplat.so.${VERSION}")"
LIB_SIZE="$(installed_size_kb "${LIB_ROOT}")"
cat > "${LIB_ROOT}/DEBIAN/control" <<EOF
Package: ${LIB_PKG}
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: ${LIB_SIZE}
Section: libs
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_DEPENDS}
Description: SubWindSplat C99 lossless animated splat codec (shared library)
 SubWindSplat is a bit-exact Rust implementation of the WindSplat (WSP2-WSP6)
 lossless seekable animated splat format and codec.
 .
 This package provides the shared C99 FFI runtime library (libsub_windsplat).
EOF

LIB_DEB="${OUT_DIR}/${LIB_PKG}_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${LIB_ROOT}" "${LIB_DEB}"

# 3. libsubwindsplat-dev (header, static lib, unversioned .so symlink, pkg-config)
DEV_ROOT="${STAGE}/libsubwindsplat-dev"
install -d -m 0755 \
    "${DEV_ROOT}/DEBIAN" \
    "${DEV_ROOT}/usr/include" \
    "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig" \
    "${DEV_ROOT}/usr/share/doc/libsubwindsplat-dev"
install -m 0644 "${HEADER_SRC}" "${DEV_ROOT}/usr/include/sub_windsplat.h"
ln -s "libsub_windsplat.so.${SOVERSION}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_windsplat.so"
install -m 0644 "${A_BIN}" "${DEV_ROOT}/usr/lib/${MULTIARCH}/libsub_windsplat.a"
sed \
    -e "s|@PREFIX@|/usr|g" \
    -e "s|@LIBDIR@|\${exec_prefix}/lib/${MULTIARCH}|g" \
    -e "s|@INCLUDEDIR@|\${prefix}/include|g" \
    -e "s|@VERSION@|${VERSION}|g" \
    "${PC_TEMPLATE}" > "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-windsplat.pc"
chmod 0644 "${DEV_ROOT}/usr/lib/${MULTIARCH}/pkgconfig/sub-windsplat.pc"
write_copyright "${DEV_ROOT}/usr/share/doc/libsubwindsplat-dev/copyright"
install -m 0644 "${NOTICE_SRC}" "${DEV_ROOT}/usr/share/doc/libsubwindsplat-dev/NOTICE.md"

DEV_SIZE="$(installed_size_kb "${DEV_ROOT}")"
cat > "${DEV_ROOT}/DEBIAN/control" <<EOF
Package: libsubwindsplat-dev
Version: ${DEB_VERSION}
Architecture: ${ARCH}
Multi-Arch: same
Maintainer: ${MAINTAINER}
Installed-Size: ${DEV_SIZE}
Section: libdevel
Priority: optional
Homepage: ${HOMEPAGE}
Depends: ${LIB_PKG} (= ${DEB_VERSION})
Description: SubWindSplat C99 lossless animated splat codec (development files)
 SubWindSplat is a bit-exact Rust implementation of the WindSplat (WSP2-WSP6)
 lossless seekable animated splat format and codec.
 .
 This package provides the C99 header (sub_windsplat.h), static library,
 development symlink, and pkg-config metadata for libsub_windsplat.
EOF

DEV_DEB="${OUT_DIR}/libsubwindsplat-dev_${DEB_VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "${DEV_ROOT}" "${DEV_DEB}"

(
    cd "${OUT_DIR}"
    sha256sum \
        "$(basename "${CLI_DEB}")" \
        "$(basename "${LIB_DEB}")" \
        "$(basename "${DEV_DEB}")" > SHA256SUMS
)

echo "Built packages in ${OUT_DIR}:"
ls -lh "${CLI_DEB}" "${LIB_DEB}" "${DEV_DEB}" "${OUT_DIR}/SHA256SUMS"
