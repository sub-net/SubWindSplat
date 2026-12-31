# Credits and licenses

SubWindSplat is licensed under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`).

SubWindSplat is a bit-exact Rust re-implementation of the **WindSplat** (`WSP2`–`WSP6`, `v0.6.0`) lossless animated splat container format and codec (<https://github.com/waltwildwest/wind-splat>), originally developed by the WindSplat contributors under the MIT license:

> MIT License
>
> Copyright (c) 2026 WindSplat contributors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## SPARSE Stage II

The optional WSA1 merger is an independent Rust implementation of the mathematics in
Luis Denninger, Dominik Muhle and Daniel Cremers, *SPARSE: Training-Free Splat Pruning
And Merging with Ray and Spatial Error Bounds*, §3.4, [arXiv:2612.45159](https://arxiv.org/abs/2612.45159)
(2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We use only the
camera-free merge stage, with deterministic index ties and a cyclic Jacobi solver.
No reference code or model data is included. The implementation uses this repository's MITNC-1.1 licence.

## Third-party components

Depending on enabled Cargo features, builds may incorporate:

| Component | Purpose | License |
|---|---|---|
| [Zstandard](https://github.com/facebook/zstd) via `zstd-safe` / `zstd-sys` | Optional native C Zstandard backend (`zstd` feature) | BSD 3-Clause |
| [ruzstd](https://github.com/KillingSpark/zstd-rs) | Optional pure-Rust `#![no_std]` Zstandard decoder (`ruzstd` feature) | MIT |
| [crc32fast](https://github.com/srijs/rust-crc32fast) | SIMD-accelerated IEEE CRC-32 checksums | MIT OR Apache-2.0 |
| [rayon](https://github.com/rayon-rs/rayon) | Optional data-parallel encoding (`rayon` feature) | MIT OR Apache-2.0 |

### Zstandard BSD 3-Clause License

> BSD License
>
> For Zstandard software
>
> Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification,
> are permitted provided that the following conditions are met:
>
>  * Redistributions of source code must retain the above copyright notice, this
>    list of conditions and the following disclaimer.
>
>  * Redistributions in binary form must reproduce the above copyright notice,
>    this list of conditions and the following disclaimer in the documentation
>    and/or other materials provided with the distribution.
>
>  * Neither the name Facebook, nor Meta, nor the names of its contributors may
>    be used to endorse or promote products derived from this software without
>    specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
> ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
> ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
> (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
> ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
> SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
