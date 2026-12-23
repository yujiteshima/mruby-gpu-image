# Changelog

All notable changes to `mruby-gpu-image` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-24

Minor feature release adding pure-C 8-bit and 16-bit PNG reading,
`uniform_filter`, `median_filter`, geometric transforms (`shift`, `rotate`,
`affine_transform`), and 3-D `[h, w, c]` color image support across filters
and transforms (core, mruby, and Spinel).

### Added

- **Pure-C PNG reader (`GPU::Image.read_png`)**
  ([#20](https://github.com/yujiteshima/mruby-gpu-image/pull/20), `a021f35`):
  - Self-contained RFC 1950/1951 PNG decoder in `src/core/png_read.c` with zero
    zlib or libpng dependency (stored, fixed Huffman, and dynamic Huffman
    DEFLATE inflate with canonical fallback; Adler-32 and per-chunk CRC-32
    verification; consecutive multi-IDAT concatenation, ancillary chunk
    skipping, optional `PLTE` validation, and all five scanline filters).
  - Decodes non-interlaced 8-bit grayscale (`[H, W]`), RGB (`[H, W, 3]`), and
    RGBA (`[H, W, 4]`) PNGs into `GPU::UInt8` with overflow/allocation-bomb
    guards and device `max_storage_buffer_size` validation (`GPU_IMG_API_VERSION`
    `0.2`, mruby and Spinel).
- **Additional filters, geometric transforms, 3-D `[h, w, c]` support, and 16-bit PNG reading**
  ([#21](https://github.com/yujiteshima/mruby-gpu-image/pull/21), `918f91b`):
  - `GPU::Image.uniform_filter` / `GPU::SFloat#uniform_filter` (separable 1-D
    box mean) and `GPU::Image.median_filter` / `GPU::SFloat#median_filter`
    (2-D spatial median with `sy * sx <= 121`, returning sorted index `n / 2`
    to match SciPy).
  - `GPU::Image.shift`, `GPU::Image.rotate`, and `GPU::Image.affine_transform`
    (plus corresponding `GPU::SFloat` methods) supporting `order: 0` (nearest)
    and `order: 1` (bilinear) across all 7 SciPy boundary modes.
  - 3-D color `[h, w, c]` GPU support across `gaussian_filter`, `zoom`, and
    all five new operations without host round-trips (keeping 2-D `[h, w]`
    paths unchanged).
  - 16-bit non-interlaced grayscale (`[h, w]`), RGB (`[h, w, 3]`), and RGBA
    (`[h, w, 4]`) PNG decoding into `GPU::UInt16` in `GPU::Image.read_png`
    (core, mruby, and Spinel; `GPU_IMG_API_VERSION` `0.3`).

### Changed

- **Package version bumped to `0.2.0`** in `mrbgem.rake`, `spin.toml`, and
  `test/spinel/spin.toml` (core API `GPU_IMG_API_VERSION` is `0.3`).

### Known limitations in 0.2.0

- `GPU::SFloat` inputs only for `colormap` (2-D), `correlate` / `convolve`
  (2-D), and filters/transforms (`[h, w]` or `[h, w, c]`); `GPU::UInt8` 8-bit
  grayscale and RGB only for PNG output.
- `read_png` supports non-interlaced 8-bit and 16-bit grayscale, RGB, and RGBA
  PNGs only (indexed, gray+alpha, interlaced, and other bit depths raise
  `ArgumentError`).
- `zoom`, `shift`, `rotate`, and `affine_transform` support `order: 0` and
  `order: 1` only (orders 2–5 raise `ArgumentError`); `affine.comp` evaluates
  coordinates in float32.
- `median_filter` is capped at `sy * sx <= 121`.
- `write_png` overwrites the target file before truncating, so a failed write
  or concurrent reader can observe a corrupted file.
- Single-threaded process-wide core state (not safe for concurrent use from
  multiple threads).
- Storage buffer size limit (`gpu_core_max_storage_buffer_size()`) is checked
  on `read_png`, not yet on all other GPU dispatches.
- Pending V3D filter/zoom improvements for slow 2-D `GPU::SFloat` kernels, mode
  `constant` kernels, and `zoom` `order: 1` occupancy remain in open draft PR
  [#16](https://github.com/yujiteshima/mruby-gpu-image/pull/16) (Raspberry Pi 5
  benchmarking pending) and are not part of `0.2.0`.

## [0.1.0] - 2026-12-20

First release of `mruby-gpu-image` (version `0.1.0` in `mrbgem.rake` and `spin.toml`; tagged `v0.1.0`).

### Added

- **Colormaps** ([#4](https://github.com/yujiteshima/mruby-gpu-image/pull/4), [#8](https://github.com/yujiteshima/mruby-gpu-image/pull/8)):
  - `GPU::Image.colormap(a, name = :viridis, vmin: nil, vmax: nil)`, `GPU::Image.colormaps` (`:gray`, `:viridis`, `:magma`, `:inferno`, `:plasma`), and `GPU::SFloat#colormap`.
  - Exact matplotlib 3.9 / NumPy 2 float32 threshold matching via integer bit comparisons in `shader/colormap.comp` (NaN mapped to black; CC0 tables from matplotlib 3.10.0).
  - GPU-side min/max reduction and integer threshold table generation (`shader/limits.comp`, `shader/limits_table.comp`, `shader/thresholds.glsl`) when both `vmin:` and `vmax:` are omitted, avoiding host readback.
- **PNG output** ([#4](https://github.com/yujiteshima/mruby-gpu-image/pull/4), [#9](https://github.com/yujiteshima/mruby-gpu-image/pull/9), [#11](https://github.com/yujiteshima/mruby-gpu-image/pull/11)):
  - `GPU::Image.write_png(path, img)`, `GPU::Image.encode_png(img)`, `GPU::UInt8#write_png`, and `GPU::UInt8#encode_png` for 8-bit grayscale (`[height, width]`) and RGB (`[height, width, 3]`) images.
  - Built-in deflate encoder (`src/core/png.c`) using fixed Huffman codes, CRC-32, and Adler-32 with no zlib, libpng, or `mruby-io` dependency.
  - Sampled filter selection and 16-position LZ77 matching (`#9`), reducing recorded Raspberry Pi 5 encoding time (`tools/bench_png.c`, median of 201 runs) from 15.0 ms (69,808 bytes) to 4.2 ms (59,599 bytes) on a 256×256 RGB viridis frame, and Example 1 loop encoding from 20.0 ms to 5.6 ms (frame wall time 30.8 ms to 18.5 ms).
  - In-place PNG file writes without `O_TRUNC` (`#11`), truncating regular files only after writing, to avoid ext4 `auto_da_alloc` SD-card stalls on Raspberry Pi 5.
- **Filters and zoom** ([#10](https://github.com/yujiteshima/mruby-gpu-image/pull/10)):
  - `GPU::Image.gaussian_filter`, `GPU::Image.zoom` (`order: 0` and `order: 1`), `GPU::Image.correlate`, and `GPU::Image.convolve`, plus `GPU::SFloat#gaussian_filter` and `GPU::SFloat#zoom`.
  - SciPy 1.13 semantics and boundary modes (`reflect`, `constant`, `nearest`, `mirror`, `wrap`, `grid-mirror`, `grid-constant`, `grid-wrap`), with specialization-constant shaders, unrolled variable accumulators, and cached weights/tables.
  - Recorded Raspberry Pi 5 GPU time (`tools/bench_ndimage.rb`, 640×480 median of 50 calls): `gaussian_filter(frame, 2.0)` 9.9 ms (down from 199 ms in the first shader), `correlate(frame, 3x3)` 4.2 ms, `convolve(frame, 5x5)` 10.1 ms, `zoom(frame, 0.5, order: 1)` 0.91 ms.
  - Verified against 124 committed SciPy 1.13 fixtures (`test/fixtures/ndimage.txt`), plus 1,500 random cases on Apple M6 and 1,000 on Raspberry Pi 5.
- **Plain-C core and Spinel package** ([#13](https://github.com/yujiteshima/mruby-gpu-image/pull/13), [#14](https://github.com/yujiteshima/mruby-gpu-image/pull/14), [#15](https://github.com/yujiteshima/mruby-gpu-image/pull/15), [#17](https://github.com/yujiteshima/mruby-gpu-image/pull/17)):
  - Split colormap, PNG, and filter/zoom logic into plain C in `src/core/` (`gpu_image_core.h`) with no mruby headers; kept PNG host work buffers across calls (up to 32 MiB).
  - Refreshed `src/core/gpu_core.h` from `mruby-gpu-runtime` `c62e7b5` (`#14`).
  - Added `spin.toml`, `gpu_image.rb` (`GPU::ImageNative` FFI binding), and `test/spinel/` (6 programs, 5 also run under mruby and compared byte-for-byte).
  - Pointed `gpu_narray` dependency in `spin.toml` at `main` (`#17`).
- **Release documentation**:
  - Added `CHANGELOG.md` and `docs/mgem-list.md` (draft `mruby/mgem-list` entry and submission checklist).

### Known limitations in 0.1.0

- `GPU::SFloat` two-dimensional inputs only for `colormap`, filters, and `zoom`; `GPU::UInt8` 8-bit grayscale and RGB only for PNG output.
- `zoom` supports `order: 0` and `order: 1` only (default remains SciPy's `order: 3`, which raises `ArgumentError`).
- `write_png` overwrites the target file before truncating, so a failed write or concurrent reader can observe a corrupted file.
- Single-threaded process-wide core state (not safe for concurrent use from multiple threads).
- Storage buffer size limit (`gpu_core_max_storage_buffer_size()`) is not yet checked before dispatch.
- Pending V3D filter/zoom improvements for slow 2-D `GPU::SFloat` kernels, mode `constant` kernels, and `zoom` `order: 1` occupancy remain in open draft PR [#16](https://github.com/yujiteshima/mruby-gpu-image/pull/16) (Raspberry Pi 5 benchmarking pending) and are not part of 0.1.0.
