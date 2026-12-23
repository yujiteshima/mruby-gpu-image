# mruby-gpu-image

[![CI](https://github.com/yujiteshima/mruby-gpu-image/actions/workflows/ci.yml/badge.svg)](https://github.com/yujiteshima/mruby-gpu-image/actions/workflows/ci.yml)

> **Image processing for mruby on the GPU: a small part of scipy.ndimage, plus colormaps and PNG I/O.**

🚧 **Work in progress**, as part of the Ruby Association Grant 2026 project "Expanding GPU computing libraries for mruby" ([selection result](https://www.ruby.or.jp/en/news/20261102)). Colormaps, PNG I/O, `gaussian_filter`, `zoom` and small convolutions work today.

```ruby
f    = GPU::SFloat.new(256).seq
grid = f.reshape(1, 256) * f.reshape(256, 1)     # a GPU::SFloat of shape [256, 256]
rgb  = GPU::Image.colormap(grid, :viridis)       # a GPU::UInt8 of shape [256, 256, 3], made on the GPU
GPU::Image.write_png("grid.png", rgb)            # only now do the pixels reach the host
GPU::Image.write_png("crop.png", rgb[64...192, 64...192, 1])   # two dimensions: a grayscale PNG

grid.colormap.write_png("grid.png")              # the same as the two calls above, as methods
```

[examples/colormap_png.rb](examples/colormap_png.rb) is this, with fixed limits and another colormap.

It builds on [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime) (the Vulkan core) and [mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray) (the arrays). Like the other GPU gems, it links only against the Vulkan loader: the shaders are written for this gem instead of pulling in a large library such as OpenCV, and the PNG encoder and decoder are part of the gem, so there is no zlib or libpng to install.

## What works today

| | |
|---|---|
| `GPU::Image.colormap(a, name = :viridis, vmin: nil, vmax: nil)` | values to colors: a `GPU::SFloat` of shape `[height, width]` becomes a `GPU::UInt8` of shape `[height, width, 3]` |
| `GPU::Image.colormaps` | the names: `[:gray, :viridis, :magma, :inferno, :plasma]` |
| `GPU::Image.write_png(path, img)` | writes a `GPU::UInt8` of shape `[height, width]` (gray) or `[height, width, 3]` (RGB) as a PNG file, and returns the number of bytes written |
| `GPU::Image.encode_png(img)` | the same file as a `String`, for a socket or an HTTP response |
| `GPU::Image.read_png(path)` | reads a non-interlaced 8-bit (`GPU::UInt8`) or 16-bit (`GPU::UInt16`) PNG file of shape `[height, width]` (gray), `[height, width, 3]` (RGB) or `[height, width, 4]` (RGBA) |
| `GPU::Image.gaussian_filter(a, sigma, order: 0, mode: :reflect, cval: 0.0, truncate: 4.0, radius: nil)` | SciPy's `gaussian_filter` of a `GPU::SFloat` of shape `[height, width]` or `[height, width, channels]`: a new `GPU::SFloat` of that shape |
| `GPU::Image.zoom(a, zoom, order: 3, mode: :constant, cval: 0.0, grid_mode: false)` | SciPy's `zoom` on `[h, w]` or `[h, w, c]`, with `order: 0` (nearest) or `order: 1` (linear) for now |
| `GPU::Image.uniform_filter(a, size, mode: :reflect, cval: 0.0, origin: 0)` | SciPy's separable box mean filter on `[h, w]` or `[h, w, c]` |
| `GPU::Image.median_filter(a, size, mode: :reflect, cval: 0.0, origin: 0)` | SciPy's 2-D spatial median filter (`sy * sx <= 121`, sorted rank `n / 2`) on `[h, w]` or `[h, w, c]` |
| `GPU::Image.shift(a, shift, order: 1, mode: :constant, cval: 0.0)` | SciPy's `shift` (`order: 0` or `1`, all 7 modes) on `[h, w]` or `[h, w, c]` |
| `GPU::Image.rotate(a, angle, reshape: true, order: 1, mode: :constant, cval: 0.0)` | SciPy's `rotate` (degrees counterclockwise, `order: 0` or `1`) on `[h, w]` or `[h, w, c]` |
| `GPU::Image.affine_transform(a, matrix, offset: [0.0, 0.0], output_shape: nil, order: 1, mode: :constant, cval: 0.0)` | SciPy's `affine_transform` (`2x2` matrix, `order: 0` or `1`, all 7 modes) on `[h, w]` or `[h, w, c]` |
| `GPU::Image.correlate(a, weights, mode: :reflect, cval: 0.0, origin: 0)` | SciPy's `correlate` with a small kernel: nested Arrays or a `GPU::SFloat` |
| `GPU::Image.convolve(a, weights, mode: :reflect, cval: 0.0, origin: 0)` | SciPy's `convolve` |

The same as methods on the arrays, so that a result can be saved in one chain, `out.colormap.write_png("lowpass.png")`:

| | |
|---|---|
| `GPU::SFloat#colormap(name = :viridis, vmin: nil, vmax: nil)` | `GPU::Image.colormap(self, name, vmin: vmin, vmax: vmax)` |
| `GPU::SFloat#gaussian_filter(sigma, ...)` | `GPU::Image.gaussian_filter(self, sigma, ...)`, with the same keywords |
| `GPU::SFloat#zoom(zoom, ...)` | `GPU::Image.zoom(self, zoom, ...)` |
| `GPU::SFloat#uniform_filter(size, ...)` | `GPU::Image.uniform_filter(self, size, ...)` |
| `GPU::SFloat#median_filter(size, ...)` | `GPU::Image.median_filter(self, size, ...)` |
| `GPU::SFloat#shift(shift, ...)` | `GPU::Image.shift(self, shift, ...)` |
| `GPU::SFloat#rotate(angle, ...)` | `GPU::Image.rotate(self, angle, ...)` |
| `GPU::SFloat#affine_transform(matrix, ...)` | `GPU::Image.affine_transform(self, matrix, ...)` |
| `GPU::UInt8#write_png(path)` | `GPU::Image.write_png(path, self)` |
| `GPU::UInt8#encode_png` | `GPU::Image.encode_png(self)` |

**This gem reopens two classes of mruby-gpu-narray**, `GPU::SFloat` and `GPU::UInt8`, to add these methods ([mrblib/image.rb](mrblib/image.rb), [mrblib/ndimage.rb](mrblib/ndimage.rb)). It changes nothing else in them. Each method only calls the function next to it, so the results and the errors are the function's: `GPU::ShapeError` for an array whose shape is not an image's, for example. The other array classes do not get the methods, and calling one there is a `NoMethodError`. `correlate` and `convolve` are not methods: NumPy has one-dimensional functions of those names, and an array method should not look like them.

[docs/numpy-mapping.md](docs/numpy-mapping.md) maps these to scipy.ndimage, CuPy, matplotlib and Pillow.

### `colormap`

```ruby
GPU::Image.colormap(a)                              # viridis, from the smallest value to the largest
GPU::Image.colormap(a, :gray)
GPU::Image.colormap(a, :magma, vmin: 0, vmax: 1)    # fixed limits, the same for every frame
```

The names, `vmin` and `vmax` are matplotlib's, and the result is what matplotlib gives for `cmap(Normalize(vmin, vmax)(a), bytes=True)`, without the alpha channel:

- A value is scaled to `t = (value - vmin) / (vmax - vmin)` and gets entry `floor(256 t)` of the colormap's 256 colors. `vmax` itself gets the last entry.
- A value below `vmin` gets the first color, and a value above `vmax` the last one. `-Infinity` and `Infinity` are treated the same way.
- **NaN becomes black**, `[0, 0, 0]`. matplotlib's default "bad" color is black with alpha 0, and an RGB image has no alpha.
- A limit that is omitted, or `nil`, is taken from the data: `vmin` is the smallest finite value and `vmax` the largest, as in `imshow`. NaN and infinity are skipped.
- If the array has no finite value, or no value at all, an omitted `vmin` is 0 and an omitted `vmax` is 1. If the limit that was given is on the wrong side of that (`vmin: 2`, or `vmax: -1`), the omitted one takes its value, so this case never raises.
- With `vmin == vmax`, **every** value gets the first color, NaN and infinity too. This is matplotlib's rule: `Normalize` gives 0 for everything then.
- `vmin > vmax` raises `ArgumentError`, also when one of them came from the data. So does a limit that is not a finite float32 value (beyond ±3.4e38): the values are float32.

**The entries are exactly matplotlib's**, also for a value that sits on the boundary between two entries, or one float32 step from it, and on every device. The arithmetic above is done the way matplotlib 3.9 with NumPy 2 does it for a float32 array (each of the two steps of `Normalize` in float64, rounded to float32), once for each entry and not for each value: on the host for limits that were given, and on the GPU, with integers, for limits taken from the data. For the values the GPU only compares; see [Design](#the-colormap-is-one-dispatch). Checked against matplotlib on 148,904 values in 130 cases, most of them on boundaries and next to them: no pixel differs. Two things are not matplotlib's: `:gray`'s bytes (below), and NaN being black instead of transparent.

With both limits given, `colormap` records one dispatch. With neither, it records three for an image of up to 1024 pixels, four up to 1024 × 1024 and five above that (the others find the limits and make the table), and still reads nothing: the GPU finds the limits, in the batch of the dispatches that make the values. See [The limits are found on the GPU](#the-limits-are-found-on-the-gpu). Only with one limit given and one omitted does the host read the values, which waits for the GPU and copies the array: the limit that was given may be on the wrong side of the data, and that error is raised by the call.

An image may have at most `GPU.info[:max_workgroups] * 256` pixels, which is what one dispatch can cover; a larger one raises `ArgumentError`. On the Raspberry Pi 5 (V3D) that is 16,776,960 pixels, just under 4096×4096. mruby-gpu-narray has the same limit for its element-wise operations.

`colormap` takes a `GPU::SFloat`. A complex array (`GPU::SComplex`, the result of `rfft` or `fft2`) is not taken, although its buffer is float32 too: it raises `TypeError`. Color a real array made from it instead, as in `spectrum.real.colormap`. (mruby-gpu-narray's `.magnitude` is another one, for one-dimensional spectra today.)

Errors: `TypeError` for anything but a `GPU::SFloat`, `GPU::ShapeError` unless it has two dimensions, `ArgumentError` for an unknown name.

### `write_png`, `encode_png` and `read_png`

```ruby
GPU::Image.write_png("out.png", rgb)    # => 13175, the bytes written
png = GPU::Image.encode_png(rgb)        # => the same bytes, as a String
img = GPU::Image.read_png("out.png")    # => GPU::UInt8 of shape [height, width, 3]
```

`write_png` and `encode_png` produce an 8-bit grayscale PNG for the shape `[height, width]`, and an 8-bit RGB PNG for `[height, width, 3]`. An existing file is replaced.

`read_png` decodes a non-interlaced 8-bit or 16-bit PNG file directly into a new `GPU::UInt8` (8-bit) or `GPU::UInt16` (16-bit, converted from big-endian to host byte order) array without zlib or libpng:

- Color type 0 (grayscale) → `[height, width]`
- Color type 2 (truecolor RGB) → `[height, width, 3]`
- Color type 6 (truecolor + alpha RGBA) → `[height, width, 4]`

It verifies the PNG signature, every chunk's CRC-32, the zlib header and Adler-32 checksum, and supports stored, fixed Huffman and dynamic Huffman DEFLATE blocks, multiple consecutive `IDAT` chunks, all five PNG scanline filters (None, Sub, Up, Average and Paeth, with `bpp = channels * (bit_depth / 8)`), and skipping ancillary chunks (plus optional `PLTE` on RGB/RGBA). Unsupported formats (interlaced Adam7, bit depths other than 8 or 16, indexed palette or grayscale+alpha color types, unknown critical chunks) and corrupt or truncated files raise `ArgumentError`. A file that cannot be opened or read raises `SystemCallError` (`Errno::ENOENT`, ...) in a build with mruby-errno, and `RuntimeError` otherwise. Non-String paths raise `TypeError`, and paths containing a NUL byte raise `ArgumentError`.

Two limits to know for output:

- **A failed write can leave a damaged file.** `write_png` writes the new bytes over the old file and then cuts the file to their length, so if the write fails (a full disk, say), what is left is the start of the new PNG and perhaps the end of the old one, and the earlier file is gone. A program that reads the file while `write_png` rewrites it can likewise see the new start and the old end. It does not write to a temporary file and rename it, because the path may be something that must not be replaced, such as `/dev/stdout` or a FIFO. A program that needs the old file to survive can write to another name and rename it.
- **Where mruby limits the length of a String, `encode_png` cannot return a large file.** mruby caps a String at 1 MiB by default (`MRB_STR_LENGTH_MAX`) on every platform but Linux, macOS, FreeBSD and OpenBSD. `encode_png` makes one String, as long as the largest file the image can give: its rows with a filter byte each (`raw` bytes), an eighth of that again, and 73 bytes. There it raises `ArgumentError` ("string too long") above about 932,000 bytes of `raw`, which is about 557×557 RGB or 964×964 gray. Build mruby with a larger `MRB_STR_LENGTH_MAX`, or 0 for no cap, to lift it. `write_png` makes no String, so it has no such limit.

Errors: `TypeError` for anything but a `GPU::UInt8`, `GPU::ShapeError` for any other shape or an extent of 0. A file that cannot be written raises the `SystemCallError` for the reason (`Errno::ENOENT`, ...) in a build with mruby-errno, which the `default` gembox has, and a `RuntimeError` otherwise.

### `gaussian_filter`, `zoom`, `correlate` and `convolve`

```ruby
smooth = GPU::Image.gaussian_filter(frame, 2.0)                  # scipy.ndimage.gaussian_filter(frame, 2.0)
dx     = GPU::Image.gaussian_filter(frame, 1.5, order: [0, 1])   # the derivative along the rows
half   = GPU::Image.zoom(frame, 0.5, order: 1)                   # linear: [240, 320] from [480, 640]
edges  = GPU::Image.convolve(frame, [[0, 1, 0], [1, -4, 1], [0, 1, 0]])
frame.gaussian_filter(2.0).zoom(0.5, order: 1).colormap          # as methods, in one chain
```

The names, the arguments, their defaults and the results are SciPy's ([scipy.ndimage](https://docs.scipy.org/doc/scipy/reference/ndimage.html) 1.13), within the [tolerance](#tolerance) below. The image is a `GPU::SFloat` of two dimensions, and the result is a new one.

- `gaussian_filter`'s `sigma`, `order`, `mode` and `radius`, `zoom`'s factor, and the `origin` of `correlate` and `convolve` are one value for both axes or an Array of two, `[axis 0, axis 1]`, as SciPy's sequences are.
- **Modes** are SciPy's names, as a Symbol or a String, also with `_` for `-` (`:grid_wrap`): `reflect` (the filters' default), `constant` (`zoom`'s default), `nearest`, `mirror`, `wrap`, `grid-mirror`, `grid-constant` and `grid-wrap`. As in SciPy, the filters take `grid-mirror` as `reflect`, `grid-constant` as `constant` and `grid-wrap` as `wrap`. For `zoom`, `wrap` repeats the image with a period one pixel shorter than the image, and `constant` makes a pixel that maps outside the image `cval` without interpolating. Those are SciPy's rules; `grid-wrap` and `grid-constant` are the plain ones.
- `gaussian_filter` leaves an axis alone when its sigma is 1e-15 or less, as SciPy does, and with both axes left alone it returns a copy. The radius of a pass is `int(truncate * sigma + 0.5)`, or `radius:` when that is given.
- `zoom`'s output has `round(n * zoom)` pixels on an axis of `n`, rounded half to even as in Python: 5 × 1.5 → 8, 3 × 1.5 → 4. An extent of 0 gives an empty array. **Only `order: 0` and `order: 1` work.** SciPy's default order is 3, a cubic spline, and so is this gem's, so `zoom(a, 2)` raises `ArgumentError`, saying to give `order: 0` or `order: 1`, instead of returning something other than SciPy's result.
- `correlate` and `convolve` take the weights as nested Arrays of numbers (`[[1, 2, 1], [2, 4, 2], [1, 2, 1]]`), or as a `GPU::SFloat` of two dimensions, which the shader reads where it is. As in SciPy they leave out weights whose magnitude is 2⁻⁵² or less, and NaN, so a 0 in the kernel does not spread a NaN of the image. `gaussian_filter` keeps all its weights, as SciPy's does, so a NaN spreads to every pixel its kernel reaches. For both functions, as in SciPy, the weight at index ⌊k / 2⌋ + origin on an axis of extent k lies on the output pixel; `convolve` takes the others in the opposite direction.

Left out, and why:

- `output=`: the result is always a new array, as with the other GPU gems' functions.
- `axes=`: the image has two axes, and a sigma of 0 leaves one alone.
- `zoom`'s `prefilter=`: it matters only for orders 2 and above.
- More dimensions than two, and dtypes other than float32 (below).
- SciPy's warning for `grid_mode: true` with `constant` or `wrap`: mruby has no warnings. The result is SciPy's.

**Dtypes.** Only `GPU::SFloat`. Another array raises `TypeError`, and the message says to convert it first with `GPU::SFloat.cast(image)`, which runs on the GPU; the result is then float32. SciPy would filter a uint8 image into uint8, cutting the fractions off, and zoom it with rounding and clipping. That is a next step.

Where this differs from SciPy:

- A negative or non-finite sigma, an `order` outside 0 to 32 and a radius outside 0 to 32767 raise `ArgumentError`. SciPy skips an axis whose sigma is negative.
- `cval` and the weights, the Gaussian's too, must fit in float32 (±3.4e38); NaN and infinity are fine. SciPy computes with float64 weights.
- An image may have at most 65,535 rows, 16,777,215 columns (and at most `GPU.info[:max_workgroups]` × 64) and 2³¹ − 1 pixels, and a kernel at most 65,535 weights on a side and 16,777,216 in all. More raises `GPU::ShapeError` before anything is recorded.
- An image, the result, `gaussian_filter`'s intermediate image and `zoom`'s table (16 bytes for each output row and column) must each also fit in one storage buffer of the device. Vulkan guarantees 128 MiB, 33,554,432 float32 pixels, and MoltenVK on an Apple M6 allows 2³² − 1 bytes. `mruby-gpu-image` does not call `gpu_core_max_storage_buffer_size()` yet, so nothing checks it, and past it the result is undefined.

`gaussian_filter` records two dispatches, one for each axis (one when an axis is left alone, and a copy when both are), and `zoom`, `correlate` and `convolve` record one. None of them reads anything back: the result waits in the batch, as mruby-gpu-narray's results do. The weights of the last kernels and the tables of the last zooms stay on the GPU, so a call with the same arguments as a recent one, as for each frame of a video, uploads nothing.

Errors: `TypeError` for an image that is not a `GPU::SFloat` and for an argument of the wrong class, `GPU::ShapeError` for an image or a kernel that does not have two dimensions, a kernel whose rows differ in length, and the sizes above, and `ArgumentError` for a value out of range, an unknown mode or an invalid origin.

#### Tolerance

The GPU adds in float32, and SciPy in float64, rounding once at the end. For each output value, the difference from SciPy's is at most

- (taps + 2 × passes) × 2⁻²⁴ × W × M for `gaussian_filter`, `correlate` and `convolve`. Taps is the number of weights used (both passes' for `gaussian_filter`), passes is 1, or 2 for `gaussian_filter` with both axes, W is the sum of the weights' magnitudes (the product of both passes' sums for `gaussian_filter`), and M is the largest magnitude among the values the filter reads (and `cval` in `constant` mode);
- 16 × 2⁻²⁴ × M for `zoom` with `order: 1`;
- 0 for `zoom` with `order: 0`: the values are SciPy's, bit for bit, with -0.0 becoming +0.0 as it does there.

Where SciPy gives NaN the result is NaN, and where it gives an infinity, the same infinity. [tools/ndimage_fixtures.py](tools/ndimage_fixtures.py) writes SciPy's results, with these tolerances, for the tests. The committed file has 124 cases. 1,500 random ones had images of 1 to 200 pixels on a side, kernels of up to 9 × 9 and Gaussians of up to 73 taps, with NaN, infinities and -0.0 among the values. On an Apple M6 the largest difference in all of them was 36 % of the bound for `gaussian_filter`, 13 % for `zoom` and 2 % for `correlate` and `convolve`. On a Raspberry Pi 5, in 1,000 of them, it was 36 %, 19 % and 2 %.

Not within the bound:

- A sum that passes ±3.4e38 on the way, which SciPy's float64 sum can come back from and the GPU's float32 one cannot.
- The sign of a zero that `gaussian_filter` returns. SciPy's sum starts with the middle tap, and the GPU's with +0 or the first tap, as the compiler folds it.
- Denormals, magnitudes below 2⁻¹²⁶, on a GPU that flushes them to zero: an input, a product or a sum that small becomes 0 there, where SciPy keeps it. MoltenVK on an Apple M6 keeps them; V3D and lavapipe have not been tried.

Three places where SciPy 1.13 does not do what it means to, and this gem does not follow it (none is in the fixtures; the random cases leave the first out and cannot reach the third):

- `correlate` and `convolve` in `reflect` mode, on an axis of n pixels: a tap that falls at index −4n, −6n, −8n, ... reads outside the row, because `NI_InitFilterOffsets` maps it to −1 instead of 0. It takes a kernel that reaches that far, such as 1 × 17 on an image 2 pixels wide, whose first output pixel then gets the last pixel of the row before. The code is the same in SciPy's main branch today. `gaussian_filter` uses `correlate1d`, which does not have this mistake.
- The Gaussian's weights for a derivative compute the powers of x in int64, which wrap around once the radius to the power `order` passes 2⁶³: sigma 30 with `order: 10`, for one, gives weights that are silently wrong. This gem computes the powers in float64.
- `correlate1d`, which `gaussian_filter` runs for each axis, takes a kernel of odd length as symmetric when the weights on either side of the middle differ by at most 2⁻⁵², an absolute threshold, and tests for anti-symmetry only after that (`NI_Correlate1D`). An anti-symmetric kernel whose weights are all at most 2⁻⁵³ is then summed as a symmetric one: `gaussian_filter([[1, 2, 4, 8, 16, 32, 64]], [0, 1e8], order: [0, 1], mode: :nearest, radius: [0, 3])` gives -5.7e-16, -1.06e-15, ... in SciPy, with the wrong sign, where this gem and a direct sum give 4.0e-16, 8.9e-16, ....

## The Spinel form

[Spinel](https://github.com/matz/spinel) compiles a Ruby program ahead of time into one executable. This repository is a spin package as well as an mrbgem: `spin.toml` makes it the package `gpu_image`, and `require "gpu_image"` loads [`gpu_image.rb`](gpu_image.rb), the binding for Spinel. It declares the core's functions with `ffi_func`, in `GPU::ImageNative`, and defines `GPU::Image` over them in Ruby, with the methods, the checks and the messages of the binding for mruby. Then it loads `mrblib/image.rb` and `mrblib/ndimage.rb`, the Ruby that both forms share. spin compiles the core, `src/core/`, and never the binding for mruby. The design is mruby-gpu-runtime's [docs/spinel.md](https://github.com/yujiteshima/mruby-gpu-runtime/blob/main/docs/spinel.md), and the arrays are mruby-gpu-narray's binding for Spinel.

```toml
# spin.toml of an application: mruby-gpu-runtime and mruby-gpu-narray come with it
[dependencies]
gpu_image = { git = "https://github.com/yujiteshima/mruby-gpu-image" }
```

```ruby
require "gpu_image"                        # the one line that mruby does not need
out.colormap.write_png("lowpass.png")
```

What each form has:

| | mruby | Spinel |
|---|---|---|
| The functions and methods of [What works today](#what-works-today) | Yes | Yes: the same results, errors and messages, but for the one message below |
| `write_png`'s error for a file it cannot write | `Errno::ENOENT` and the like with mruby-errno (the default gembox), `RuntimeError` without | `Errno::ENOENT` and the like |
| `GPU::Image::NOT_GIVEN` | No | The default of the keywords, which tells a keyword that was not given from one given as `nil`, as `mrb_get_args` does in C |

The `ArgumentError` for `vmin` above `vmax` prints the two limits with the form's `Float#to_s`. mruby prints 15 significant digits and Spinel the shortest that reads back, so a limit that comes from the data, a float32 value, may print with other digits. Each binding makes that check itself because of it, and the limits that it checks are the same.

The two bindings give the same answers because the core decides everything but the Ruby objects: the operations, their checks and their messages are the core's. What each binding does itself, reading Ruby's arguments, choosing the class of a result, and the messages about Ruby values, is written the same way in both. The results are arrays of mruby-gpu-narray, made with `GPU::NArray.wrap`. Spinel runs no final functions of gems, so the core gives its pipelines and its kept buffers back in `at_exit`, before mruby-gpu-narray's and the runtime's bindings shut the device down.

[`test/spinel/`](test/spinel/README.md) holds the programs that `spin test` runs, each with the output it must print. CI runs them on lavapipe, x86-64 and arm64, with Spinel built at a pinned commit (`SPINEL_COMMIT`), and once more with the runtime's stress switch, `GPU_CORE_GC_STRESS=1`. Five of the six use only what both forms have, and run under mruby too, with and without the switch, where they must print the same bytes. They cover Example 1's calls: the colormap with the limits from the data, and `write_png` of a frame and of its colors, at Example 1's sizes. The PNG files that they write are compared with `cmp`.

## Design

### The colormap is one dispatch

[shader/colormap.comp](shader/colormap.comp) finds a value's entry in a table of 256 colors and writes three bytes. It does no arithmetic on the value. Before the dispatch, the host works out for each entry the smallest float32 that gets it: matplotlib's arithmetic, done 255 × 32 times instead of once for each pixel. The shader then finds the entry with eight comparisons. It compares the bits of the floats as integers, in an order that is the order of the floats.

That has three effects:

- The result does not depend on how a device rounds a division. Every device gives the same entry, and it is matplotlib's.
- No value can lead outside the table: not NaN, not infinity, and not limits at the ends of the float32 range. NaN is found from its bits, not with `isnan()`, which a driver that compiles with fast math may drop.
- One pipeline serves every colormap and every pair of limits. The colors and the thresholds are one 2 kB buffer.

The buffer for the last colormap and limits is kept, so frames colored with fixed limits share it. Other limits make a new one, which costs about 0.1 ms on an Apple M-series machine.

### The limits are found on the GPU

Without `vmin:` and `vmax:`, the limits are the smallest and the largest finite value of the array. The host does not look for them: reading the array would end the batch in the middle of a frame, and scanning the 256×256 values of a frame of Example 1 takes 1.6 ms on a Raspberry Pi 5. Two to four more dispatches go into the batch, before the colormap's:

1. [shader/limits.comp](shader/limits.comp) reduces every 1024 values to one pair, the smallest and the largest. It compares the same integer keys as the colormap, and leaves NaN and infinity out.
2. The same shader reduces the pairs, until one is left. An image of up to 1024 pixels is done after step 1, one of up to 1024 × 1024 pixels needs this once, and a larger one twice.
3. [shader/limits_table.comp](shader/limits_table.comp) writes the thresholds of the 255 entries, and the color of NaN, into the table, from that pair.

The third step is the arithmetic that the host does for limits that were given, and it has to give the same thresholds, bit for bit. The host uses float64, which a GPU may not have (the Raspberry Pi 5's does not), and GLSL does not promise IEEE 754 rounding for a division. So [shader/thresholds.glsl](shader/thresholds.glsl) does it on 32-bit integers: it finds the smallest float32 difference `d` that reaches an entry from a 128-bit product, rounded up, and then the smallest value whose difference from `vmin` is `d` by bisection, with the float64 subtraction and its rounding done on integers. The file's first comment has the argument.

The buffers of the reduction and one table for each colormap are kept between calls. Each call's dispatches write them again, and dispatches run in the order they were recorded, so a colormap that still waits in the batch reads its own limits.

The output is a uint8 array, and not every device has 8-bit storage access (`storage_8bit` in `GPU.info[:features]`). The shader therefore writes the output as 32-bit words, which works everywhere: one invocation handles four pixels, which are exactly three words, so no two invocations write the same word.

The tables of viridis, magma, inferno and plasma are matplotlib's ([`_cm_listed.py`](https://github.com/matplotlib/matplotlib/blob/v3.10.0/lib/matplotlib/_cm_listed.py), version 3.10.0). Their authors, Nathaniel J. Smith, Stefan van der Walt and Eric Firing, released them under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). [tools/gen_colormaps.rb](tools/gen_colormaps.rb) writes [src/core/colormap_data.h](src/core/colormap_data.h) from that file. A byte is `floor(255 v)`, as in matplotlib. `gray` is not a table: entry `i` is `[i, i, i]`. matplotlib's own gray is one less for some entries, because it computes `i / 255 * 255` in floating point and cuts the result off.

### The PNG encoder is part of the gem

PNG needs zlib's format, and the gem should not need a system library. A PNG whose data is only stored, not compressed, is valid, but a 256×256 RGB frame is then 197 kB every time. So [src/core/png.c](src/core/png.c) compresses, with the simplest method that helps:

- the image gets one PNG filter, None, Sub, Up or Paeth: the one with which a sample of its rows compresses best;
- an LZ77 matcher finds repeats of four bytes or more in the 32 kB window, trying 16 earlier positions for each;
- the result is written with deflate's **fixed Huffman codes**, which need no code tables to be built or sent;
- if that comes out larger than the data, as it does for noise, the data is stored instead. A file is then its pixels, one filter byte for each row, 5 bytes for each 65535 bytes of those, and 63 bytes more.

That is about 600 lines of C, with CRC-32 and Adler-32. zlib's dynamic Huffman codes would be smaller still; that can be added later without changing the API.

**The filter.** The usual rule gives each row the filter whose result has the smallest sum of absolute values. It suits an encoder that builds Huffman codes, where small values get short codes. With the fixed codes a byte costs 8 or 9 bits whatever its value, and only matches make a file smaller, so the right filter is the one after which the rows repeat most. That depends on the picture: None for most pictures out of a colormap, whose few colours come again as they are; Sub for a photograph; Up or Paeth for gradients and fine patterns. And the wrong one costs much: a gradient is 100 times larger with None than with Paeth. So the encoder measures it, by compressing a sample with each of the four filters:

- An image of less than 32 kB of pixels is its own sample.
- Of a larger one, the sample is a sixteenth of the rows (and at least 8 kB), in 8 bands spread over the picture, so that one part that is unlike the rest, a black bar across a gradient, does not decide. The matcher is first given 8 kB of the rows above each band, which are not counted, because the matches of a row come from the rows before it. The first rows of the image are counted once on their own: they have nothing above to match.
- Paeth is taken unless another filter is smaller by more than one part in 64, and None is tried last, because it is the one that can be many times worse on the rows the sample did not see.
- Where the filter is Up, the first row gets Sub: it has no row above.

The sample takes about a third of the encoding's time for a picture of 256×256 or more. A picture of less than 32 kB is compressed five times in all, and takes about as long as with the encoder before.

A sample can miss. On 482 pictures (the 41 named in the measurements and 441 made from random formulas, 4 kB to 3 MB), the file was within 1 % of the best of the four filters for 437, within 5 % for 470, and at most 1.6 times its size (rings with a flat bar across them). Against the encoder before, which tried five filters for every row, 363 files are smaller or the same, 11 are more than 10 % larger, and none is more than 1.65 times as large: that one is a gradient 16 pixels wide and 65536 high, where the 16 positions tried are the limit, not the filter. A smooth picture with a flat bar is 1.36 times as large, because the rows where the bar begins and ends cost most and are not in the sample; the other nine are at most 1.25 times as large.

**Time against size.** The time grows with the number of earlier positions tried for a match, and the file shrinks. The encoder alone (`tools/bench_png.c`, the median of 201 encodings), on a Raspberry Pi 5:

| Positions tried | Example 1's frame (256×256 RGB, viridis) | A photograph (640×480 RGB) |
|---|---|---|
| 4 | 3.0 ms, 64,549 bytes | 12.9 ms, 297,089 bytes |
| 8 | 3.6 ms, 61,384 bytes | 17.3 ms, 282,734 bytes |
| **16** | **4.2 ms, 59,599 bytes** | **23.2 ms, 270,682 bytes** |
| 32 | 5.1 ms, 58,553 bytes | 33.0 ms, 261,440 bytes |
| 48 | 5.6 ms, 58,142 bytes | 41.7 ms, 257,195 bytes |

The encoder before (five filters tried for every row, a hash of three bytes, 48 positions) took 15.0 ms and 69,808 bytes for the frame, and 70.0 ms and 291,168 bytes for the photograph. Inside Example 1's loop, where the GPU's work has run between two encodings, `encode_png` took 20.0 ms before and takes 5.6 ms, and a frame went from 30.8 ms to 18.5 ms. The settings are constants of `src/core/png.c`, not arguments: `tools/bench_png.c` says how to compile the encoder with others and time it on a picture.

**The memory it works in.** Encoding a file takes three buffers of host memory: the pixels, copied out of the device buffer, the encoder's work area (its tables and the filtered rows), and, for `write_png`, the file. The core keeps them from one call to the next, grown to the largest image so far while the three take at most 32 MiB; a larger image gets buffers of its own, which are freed when the call returns. Example 1's loop, which writes a file in every frame, then allocates nothing for PNG after its first frame. Before the core, the binding made the three as new Strings in every call, and the GC freed them later. A first version of the core allocated and freed them in every call, which cost 0.14 ms a frame on a Raspberry Pi 5: glibc gave the freed memory back to the system after each frame (it trimmed the heap), and the next frame faulted the pages in again. With the buffers kept, a frame of Example 1 takes 16.11 ms where it took 16.22 ms before the core (the medians of 3588 frames each).

The buffers are process-wide state, as the runtime core's context is: the core is not for use from several threads at once, and two `mrb_state`s in one process share them. Closing either state frees them, and the next call makes them again. Closing it also shuts the runtime's device down for both states, so arrays that the other state holds then point at the old device; that is the runtime's behaviour, older than the core. If the buffers cannot grow, the call raises NoMemoryError and they stay as they were. The core allocates them with `malloc`, so mruby's GC does not run first to make room, as it does before `mrb_malloc` gives up: under host memory pressure, `encode_png` and `write_png` can raise where they used to recover. `gpu_img_shutdown()`, which the gem's final function calls, frees them.

The encoder's output depends only on the pixels and is the same on every platform, so the tests compare whole files with [test/reference](test/reference).

### Files are written over, not truncated

`write_png` uses `open`, `write` and `ftruncate` (POSIX), and `fopen` and `fwrite` on Windows. mruby-io would add a dependency for one call, and a build for a small device may leave it out. `encode_png` returns the bytes for a program that wants to send them somewhere else.

It opens the file without `O_TRUNC`, writes the PNG over the old bytes, and cuts a regular file to the new length if it was longer. On ext4, which mounts with `auto_da_alloc` by default, closing a file that was truncated to 0 starts writing it to the disk, and the next truncation of the same file waits until that write has ended. A program that wrote the same PNG in every frame on a Raspberry Pi 5 with an SD card waited 0.1 to 1.5 s in some frames, whenever the card was slow, and the card received every frame's file, 84 MB in 1200 frames; written over, no frame took more than 80 ms, and the card received about 1 MB ([mruby-gpu-examples#11](https://github.com/yujiteshima/mruby-gpu-examples/issues/11)). A rename over the old file waits in the same way, so writing to a temporary file would not help.

### The filters are one dispatch for each pass

Two shaders make the filters. [shader/filter_y.comp](shader/filter_y.comp) takes a kernel of more than one row: `gaussian_filter`'s pass down the columns, `correlate` and `convolve`, and the copy. [shader/filter_x.comp](shader/filter_x.comp) takes a kernel of one row: the pass along the rows. Each invocation makes several output pixels:

- filter_y makes 4 pixels of a column with a kernel of one column, 2 with a kernel of more columns and at most 9 weights, 1 with a larger one, and 8 for the copy.
- filter_x makes 4 pixels of a row.
- With a `GPU::SFloat` kernel, whose weights the shader tests as it runs, an invocation makes 2 pixels for a kernel of one row or one column, and 1 for a larger one.
- A pass that is a loop (below) makes 1.

The pixels of an invocation share their input: 4 pixels of a pass of k taps read k + 3 values between them instead of 4k. The 64 invocations of a workgroup are neighbouring columns. Each read of filter_y is therefore 64 neighbouring floats. filter_x's reads are 4 floats apart, in the same cache lines.

What a shader computes is decided before it runs. The mode, the flags, the kernel's extents and where the kernel sits are specialization constants. The flags are `correlate`'s leaving out of weights, `convolve`'s flip, the copy and the loop. With weights given as an Array, the host knows which weights SciPy leaves out, and two more constants, a bit for each of up to 64 weights, say which: the shader then has no code for those taps. The runtime's core API takes no specialization (`gpu_core_pipeline_create`). So the core writes the values into a copy of the shader's SPIR-V, as the defaults of its `OpSpecConstant` instructions, and keeps the pipeline for the next call with the same values, up to 32 pipelines. The driver then compiles the case at hand:

- The loops over the taps have a known count, and are unrolled.
- A mode is a few selects.
- Nothing branches for each pixel or tap.

A tap past an edge has its index folded back once, with selects (V3D has no integer division). Only a kernel larger than the image can reach more than a period past an edge. Such a kernel gets a variant of the shader that takes the index modulo the period, and a 33-tap Gaussian on an image of 4 pixels gives SciPy's result. The invocations past the last column or row compute the last one and store nothing, instead of returning early, so every branch stays uniform.

Three kinds of pass are a loop instead, over chunks of 8 unrolled taps whose reads overlap: a kernel of more than 64 weights, a kernel larger than the image, and mode `constant` with 8 taps or more in one row or one column. Unrolled, they would need more registers than the Raspberry Pi 5's GPU has for 4 threads ([below](#what-the-raspberry-pi-5-needed)).

`gaussian_filter` is separable, so it is two dispatches: axis 0 into an intermediate float32 image, then axis 1 of that. Each pixel then reads 2 × (2r + 1) taps instead of (2r + 1)². SciPy works the same way and rounds its intermediate image to float32 too, which keeps the two results close. The intermediate image is one buffer kept from call to call. Each call's first dispatch writes it and its second reads it, and the runtime runs the dispatches of a batch in the order they were recorded, each after the one before has finished, so a later call does not disturb one still waiting in the batch.

The host decides what the GPU computes, in float64 and SciPy's way: the Gaussian's weights (`_gaussian_kernel1d`, with NumPy's pairwise sum for the normalization), where the kernel sits (`convolve`'s flip and origin), and which weights are left out. Besides the specialization constants, a dispatch gets 16 bytes of push constants: the width, the height and `cval`. 16 bytes keeps a batch at its full 256 dispatches. The runtime counts every dispatch of a batch at the largest block's size, within 4096 bytes, so 32 would halve it. A `GPU::SFloat` kernel is bound as the weights buffer as it is, with no copy and no read; the shader flips it for `convolve` and finds the weights to leave out from their bits.

The weights and the tables are kept in eight buffers, by their content. A buffer that dispatches may still read is never written again: one that falls out is released, and the runtime frees it once they have run.

### `zoom` reads a table

Zooming is separable as well: which input rows an output row reads, and with which weights, does not depend on the column. The host works out, for each output row and each output column, the two input indices and their weights, the way SciPy's `NI_ZoomShift` does in float64: the coordinate `k (n − 1) / (m − 1)`, or `(k + ½) n / m − ½` with `grid_mode`, `map_coordinate` for the mode, and the indices the spline takes at the edges. [shader/zoom.comp](shader/zoom.comp) reads two entries of that table and one or four pixels. The pixels chosen are SciPy's on every device, however it rounds float32, and `order: 0` copies SciPy's values exactly. The order is a specialization constant, and each invocation makes 4 pixels of a column, with one entry of the columns' table between them. The table of a 640 × 480 output is 4,480 words, 18 kB.

### What the Raspberry Pi 5 needed

The Raspberry Pi 5's GPU, V3D 7.1 with Mesa's V3DV driver, is the device these functions have to be fast on. The first version had one shader for every case, which read its case from push constants and made one pixel per invocation, and `gaussian_filter(frame, 2.0)` took 199 ms there. It takes 9.9 ms now. The driver's own reports showed what to change: with `MESA_SHADER_CACHE_DISABLE=true`, `V3D_DEBUG=shaderdb` prints the instructions, threads, loops and registers of each shader the driver compiles, and `V3D_DEBUG=qpu` its code.

1. **Both sides of a branch run.** V3D runs both sides of a branch whose lanes disagree. In the first version, after the early return of the lanes past the edge, every branch counted as one. The case is now in specialization constants, and nothing branches for each pixel.
2. **Fewer registers, more threads.** The first version's shader had 953 instructions and 54 temporaries, so the driver ran 2 threads on each QPU instead of 4, with fewer reads in flight to hide each other's wait.
3. **A local array is memory.** The next version kept the sums of an invocation's pixels in `float acc[8]`. The driver moves an array that a loop indexes into scratch memory before it unrolls the loop (`nir_lower_vars_to_scratch` runs before `nir_opt_loop_unroll`), so after unrolling every `acc[r] +=` was still a read, a write and a wait for the write through the texture unit: a 17-tap pass had 92 reads where 20 are needed, 80 writes and 73 waits. The sums are now eight variables, which took `gaussian_filter(frame, 2.0)` from 38 ms to 9.9 ms.
4. **Unrolled code has to fit in 4 threads.** When it needs more registers than 4 threads have, about 32 temporaries, the driver does not drop to 2 threads: it compiles the shader again with the loops rolled up, and keeps 4. The rolled loop waits for each tap's read before the next, at about 45 instructions a tap. Without the scratch memory's writes in the way, the scheduler started all 25 reads of `convolve` 5 × 5 together, which then no longer fit, and it went from 37 to 69 ms; `correlate` 3 × 3 took 23 ms. Leaving the weights out at compile time, instead of testing each, made both fit again: 10.1 and 4.2 ms. The passes that still did not fit are loops of 8 unrolled taps, which took a 73-tap Gaussian from 200 to 89 ms and the 17 taps of mode `constant` from 56 to 23 ms.
5. **The weights come through the uniform stream.** Once the taps are unrolled, each weight's offset is a constant, and the driver reads the weights with `ldunifa`, not through the texture unit.

On a 640 × 480 frame ([tools/bench_ndimage.rb](tools/bench_ndimage.rb): the median of 50 calls, GPU time from `GPU.profile`'s timestamps), version by version:

| Raspberry Pi 5, GPU time | one shader | sums in an array | sums in variables | now |
|---|---|---|---|---|
| `gaussian_filter(frame, 1.0)`, two dispatches | 113 ms | 19.8 ms | 6.3 ms | 6.9 ms |
| `gaussian_filter(frame, 2.0)` | 199 ms | 38.2 ms | 9.9 ms | 9.9 ms |
| `gaussian_filter(frame, 4.0)` | 351 ms | 70.1 ms | 17.9 ms | 17.9 ms |
| `zoom(frame, 0.5, order: 1)` | 2.7 ms | 1.4 ms | 0.91 ms | 0.91 ms |
| `zoom(frame, 2, order: 1)`, 1280 × 960 | 34.7 ms | 18.3 ms | 12.6 ms | 11.9 ms |
| `zoom(frame, 2, order: 0)` | 22.1 ms | 13.2 ms | 9.4 ms | 9.3 ms |
| `correlate(frame, 3x3)` | 57.4 ms | 34.7 ms | 23.0 ms | 4.2 ms |
| `convolve(frame, 5x5)` | 136 ms | 36.9 ms | 68.9 ms | 10.1 ms |
| `convolve(frame, 5x5)`, a `GPU::SFloat` kernel | 135 ms | 36.0 ms | 68.7 ms | 68.8 ms |

The last two columns run the same shaders for `gaussian_filter` and `zoom`: 6.3 and 6.9 ms are two runs of them. Calls of less than 3 ms vary by up to 40 % from run to run.

What the driver made of four passes: instructions, threads and the loops left after unrolling, then the texture unit's reads, writes and waits for a write in the code (a loop's counted once):

| | one shader | sums in an array | sums in variables | now |
|---|---|---|---|---|
| `gaussian_filter` 2.0, axis 0 | 953, 2 threads, 4 loops; 5, 2, 2 | 633, 4, 0; 92, 80, 73, scratch | 320, 4, 0; 20, 4, 4 | the same |
| `correlate` 3 × 3 | the same shader | 157, 4, 5; 3, 4, 3, scratch | 152, 4, 2; 1, 2, 2 | 140, 4, 0; 12, 2, 2 |
| `convolve` 5 × 5 | the same shader | 556, 4, 0; 51, 34, 27, scratch | 104, 4, 2; 1, 1, 1 | 176, 4, 0; 21, 1, 1 |
| `zoom`, order 1 | 232, 4, 0; 13, 3, 3 | 283, 4, 0; 40, 8, 8, scratch | 254, 2, 0; 36, 4, 4 | the same |

### Speed

On a 640 × 480 frame, the median of 50 calls ([tools/bench_ndimage.rb](tools/bench_ndimage.rb)): GPU time from `GPU.profile`'s timestamps, and the wall time of the call and its `GPU.sync`. On the M6, after a second of warm-up.

| | GPU, Raspberry Pi 5 | wall, Raspberry Pi 5 | GPU, Apple M6 | wall, Apple M6 |
|---|---|---|---|---|
| `gaussian_filter(frame, 1.0)`, two dispatches | 6.9 ms | 7.0 ms | 32 µs | 0.16 ms |
| `gaussian_filter(frame, 2.0)` | 9.9 ms | 10.0 ms | 45 µs | 0.15 ms |
| `gaussian_filter(frame, 4.0)` | 17.9 ms | 18.1 ms | 72 µs | 0.20 ms |
| `zoom(frame, 0.5, order: 1)` | 0.91 ms | 1.2 ms | 11 µs | 0.14 ms |
| `zoom(frame, 2, order: 1)`, 1280 × 960 | 11.9 ms | 13.0 ms | 31 µs | 0.19 ms |
| `zoom(frame, 2, order: 0)` | 9.3 ms | 9.5 ms | 28 µs | 0.19 ms |
| `correlate(frame, 3x3)` | 4.2 ms | 4.8 ms | 12 µs | 0.13 ms |
| `convolve(frame, 5x5)` | 10.1 ms | 11.1 ms | 35 µs | 0.16 ms |
| `convolve(frame, 5x5)`, a `GPU::SFloat` kernel | 68.8 ms | 68.6 ms | 44 µs | 0.16 ms |

The Pi takes about 90 times as long as the M6 to copy a frame, and about 220 times as long for `gaussian_filter`. Three cases take 7 to 12 times that on the Pi: a `GPU::SFloat` kernel of more than one row and one column (above), and `correlate` 3 × 3 and `convolve` 5 × 5 in mode `constant`, 23.7 and 69 ms. Their unrolled code, with a test of each weight or of each tap against the edge, does not fit in 4 threads either, and as a loop a tap of such a kernel divides to find its row and column. See [What is fixed, and what is open](#what-is-fixed-and-what-is-open).

On the M6, `gaussian_filter` takes about 16 µs plus 0.9 µs per tap of its two passes on such a frame. The first version took 4 µs per tap, at 74, 126 and 233 µs for the three sigmas. Without the warm-up the first calls took three times as long: the GPU runs slowly until it has been busy for a while. The first call with new constants also compiles a pipeline.

### The C is a core and a binding

The C is in two layers, as mruby-gpu-runtime's [docs/spinel.md](https://github.com/yujiteshima/mruby-gpu-runtime/blob/main/docs/spinel.md) describes them, so that the same code can serve the binding for Spinel too.

- **The core**, [src/core/](src/core/) and its header [gpu_image_core.h](src/core/gpu_image_core.h): plain C with no mruby header, on the runtime's core ([gpu_core.h](src/core/gpu_core.h), a copy of the runtime's). It has the colormap (the names, the limits, the tables and the dispatches), PNG (the bytes a file needs at most, encoding to memory or a path, and decoding from memory or a path), and `gaussian_filter`, `correlate`, `convolve` and `zoom` (SciPy's rules, the plan of each pass, the kept pipelines and buffers, and the dispatches). It takes plain types and buffers, and reports a failure as a value, with the reason in the runtime's last-error record. The messages are the ones the gem has always raised. The core turns off the contraction of floating-point expressions, so that its float64 arithmetic is the same in every build.
- **The binding for mruby**, the C files in [src/](src/): it reads the Ruby arguments, calls the core's checks in the order it reads them, raises what the core reports with `gpu_mrb_raise_last()`, and wraps the buffers the core makes in `GPU::SFloat` and `GPU::UInt8`.

What stays in the binding is what needs Ruby: a Symbol or a String for a name, Integers and Floats and their `TypeError`s, keywords, one value or an Array of two for the two axes, nested Arrays of weights, the class of a wrong argument in a message (and the hint to `GPU::SFloat.cast`), the class of the result, and the String of `encode_png`. Two checks of the colormap are made by the binding as well, because their messages print a Float as mruby prints one: a limit that no float32 holds, and `vmin` above `vmax`. So is the `ArgumentError` for a negative `radius:` of `gaussian_filter`, which prints the Integer as it was given, and the `RuntimeError` of `write_png` in a build without mruby-errno.

[src/core/gpu_core.h](src/core/gpu_core.h) is a copy of the runtime's, because a Spinel package's C has no path to another package's headers. `.github/workflows/header-copies.yml` compares it with the runtime's main branch, and checks that `GPU_IMG_TAG_COMPLEX`, the bit of a complex array, is still mruby-gpu-narray's `GPU_NA_TAG_COMPLEX`. When mruby opens, the core checks that the runtime has the core API of the copy.

### What is fixed, and what is open

- The input of `colormap` is float32 with two dimensions. Other dtypes and shapes can be allowed later.
- Reversed colormaps (`viridis_r`), a `bad:` color for NaN, writing RGBA or 16-bit PNGs, and reading indexed or interlaced PNGs are not there.
- `correlate` and `convolve` take float32 with two dimensions; `gaussian_filter`, `zoom`, `uniform_filter`, `median_filter`, `shift`, `rotate` and `affine_transform` take float32 `[h, w]` or `[h, w, c]`. `GPU::UInt8` in and out, as SciPy does it, can come later.
- `zoom`, `shift`, `rotate` and `affine_transform` support `order: 0` (nearest) and `order: 1` (bilinear); orders 2 to 5 (B-splines, with SciPy's prefilter) raise `ArgumentError`.
- `median_filter` matches `scipy.ndimage.median_filter` (returning sorted index `n / 2`, including upper-middle for even windows) for window sizes up to 121 elements (`sy * sx <= 121`).
- `shift`, `rotate` and `affine_transform` evaluate output-to-input coordinates in float32 inside `shader/affine.comp` (Vulkan 1.1 devices need not support `shaderFloat64`). Multiples of 90° and exact representable shifts are exact; arbitrary rotations/affines can differ slightly near half-integer rounding boundaries for `order: 0`.
- On the Raspberry Pi 5, a kernel of more than one row and one column is slow in two cases, because its unrolled code does not fit in 4 threads and V3D's compiler rolls the loops up again. With a `GPU::SFloat` kernel the shader tests each weight as it runs, and `convolve(frame, 5x5)` takes 69 ms with one, against 10 ms with an Array; the host could make the mask from the kernel only by reading it back, which would end the batch. In mode `constant` each tap is tested against the edge, and `correlate` 3 × 3 takes 23.7 ms and `convolve` 5 × 5 69 ms. Splitting such a kernel into rows, each a pass of one row, may fit.
- `zoom` with `order: 1` runs 2 threads on V3D (51 temporaries), and a kernel larger than the image, which loops with the general fold, also 2.
- The loop over a kernel of more than one row and one column (more than 64 weights, or larger than the image) divides each tap's index to find its row and column.
- Draft PR [#16](https://github.com/yujiteshima/mruby-gpu-image/pull/16) addresses those three V3D shader cases (not part of 0.1.0; Raspberry Pi 5 benchmarking is still pending).
- The core holds process-wide state and is single-threaded: it is not for use from several threads at once.

## Requirements

- A Vulkan 1.1+ loader and a compute-capable device, as for [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime).
- mruby 3.4 or 4.0.
- mruby-gpu-runtime and mruby-gpu-narray. The build fetches them from GitHub unless `build_config.rb` already lists them.

Building needs no shader compiler: the shaders' SPIR-V is committed as headers. `glslangValidator` is needed only to change a shader.

## Build

Add the gem to your `build_config.rb`:

```ruby
MRuby::Build.new do |conf|
  conf.toolchain :gcc          # use :clang on macOS
  conf.gembox 'default'
  conf.gem github: 'yujiteshima/mruby-gpu-image', branch: 'main'
  # On macOS, point at Homebrew's Vulkan (skip on Linux and the Raspberry Pi):
  # conf.cc.include_paths     << '/opt/homebrew/include'
  # conf.linker.library_paths << '/opt/homebrew/lib'
end
```

Name the branch: mruby clones `master` when none is given, and the repository has only `main`.

## Tests

```sh
# in an mruby built with this gem
/path/to/mruby/build/host/bin/mruby test/image_test.rb
```

The script ends with `ALL TESTS PASSED`. CI runs it once more with `GPU_CORE_GC_STRESS=1`, which makes the runtime's core run a full GC before every buffer it creates, so that a buffer that the binding or the core leaves unreachable while it uses it is freed at once.

The binding for Spinel has its own programs, in [test/spinel](test/spinel/README.md), which `spin test` runs; mruby runs five of them too, and must print the same bytes.

The tests compare the encoder's output with the files in [test/reference](test/reference), byte for byte. Those files are checked with decoders the gem did not write:

```sh
python3 tools/check_png.py           # Python's zlib: inflates, undoes the filters, compares every pixel
python3 tools/check_png.py --sips    # also decodes each file with macOS's Image I/O (sips)
```

[tools/check_png.py](tools/check_png.py) makes each image's pixels from the same formula as the test script. With `--matplotlib` (in a virtual environment that has matplotlib) it takes viridis from matplotlib instead of from this gem's table. After a change to the encoder, `mruby test/image_test.rb --write-references` writes the files again; check them with the script before committing them.

`gaussian_filter`, `zoom`, `correlate` and `convolve` are compared with SciPy's results in [test/fixtures/ndimage.txt](test/fixtures/ndimage.txt): 124 cases. They have images of 1 × 1 up to wider than a workgroup, every mode, kernels larger than the image and kernels of more than 64 weights, and NaN, infinities and -0.0 among the values. [tools/ndimage_fixtures.py](tools/ndimage_fixtures.py) writes that file in a virtual environment with SciPy. It also writes random cases, which are not committed, for a longer run on a device:

```sh
python3 -m venv .venv && .venv/bin/pip install scipy
.venv/bin/python tools/ndimage_fixtures.py                          # test/fixtures/ndimage.txt
.venv/bin/python tools/ndimage_fixtures.py --random 500 /tmp/r.txt   # 500 random cases
/path/to/mruby test/image_test.rb --ndimage /tmp/r.txt
```

Run the random cases with mruby 4.0.0. mruby 3.4.0 reads some decimal numbers a little off: `2.7` becomes 2.6999999999999993. A zoom of 65 pixels by 2.7 then gives 175 pixels where SciPy gives 176.

### Changing a shader

Edit the file in `shader/`, run `make -C shader` with glslang 16.6.0, and commit the source and its header in `src/core/shader/` together. CI makes the headers again and fails if they differ from the commit.

[shader/thresholds.glsl](shader/thresholds.glsl), which `limits_table.comp` includes, is written in the part of GLSL that is also C. After a change to it, compare its tables with the host's arithmetic:

```sh
cc -O2 -o /tmp/check_thresholds tools/check_thresholds.c -lm
/tmp/check_thresholds            # 50000 random pairs of limits and the hard ones; give a count for more
```

It prints the number of pairs it compared and exits with 1 if a table differs. CI runs it with 20000 pairs. The test script compares the same tables on the device, through `colormap`, for fewer limits.

## Verified on

- **macOS**, Apple M-series GPU through MoltenVK: the tests pass on mruby 3.4.0 and 4.0.0; 1,500 random cases against SciPy and `tools/bench_ndimage.rb` were measured on an Apple M6.
- **Raspberry Pi 5**, V3D 7.1.10.2 through Mesa's V3DV, Ubuntu with Linux 6.8: the tests pass on mruby 4.0.0, and so do 1,000 random cases against SciPy; PNG and filter timings above were measured here.
- **Linux x86-64 and arm64** (Ubuntu 24.04) with Mesa lavapipe (CI): mruby 3.4.0 and 4.0.0, `spin test`, core-alone builds (`gcc` and `clang`), and `GPU_CORE_GC_STRESS=1`.

Not yet verified on NVIDIA Jetson or GTX 1080 Ti.

Changes are recorded in [CHANGELOG.md](CHANGELOG.md), and the draft `mruby/mgem-list` entry and release steps are in [docs/mgem-list.md](docs/mgem-list.md).

Progress is tracked in the [GitHub Project](https://github.com/users/yujiteshima/projects/3).

## License

MIT. The colormap tables are CC0; see [src/core/colormap_data.h](src/core/colormap_data.h).
