# mruby-gpu-image

[![CI](https://github.com/yujiteshima/mruby-gpu-image/actions/workflows/ci.yml/badge.svg)](https://github.com/yujiteshima/mruby-gpu-image/actions/workflows/ci.yml)

> **Image processing for mruby on the GPU: a small part of scipy.ndimage, plus colormaps and PNG output.**

🚧 **Work in progress**, as part of the Ruby Association Grant 2026 project "Expanding GPU computing libraries for mruby" ([selection result](https://www.ruby.or.jp/en/news/20261102)). Colormaps and PNG output work today; the filters are planned.

```ruby
f    = GPU::SFloat.new(256).seq
grid = f.reshape(1, 256) * f.reshape(256, 1)     # a GPU::SFloat of shape [256, 256]
rgb  = GPU::Image.colormap(grid, :viridis)       # a GPU::UInt8 of shape [256, 256, 3], made on the GPU
GPU::Image.write_png("grid.png", rgb)            # only now do the pixels reach the host
GPU::Image.write_png("crop.png", rgb[64...192, 64...192, 1])   # two dimensions: a grayscale PNG

grid.colormap.write_png("grid.png")              # the same as the two calls above, as methods
```

[examples/colormap_png.rb](examples/colormap_png.rb) is this, with fixed limits and another colormap.

It builds on [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime) (the Vulkan core) and [mruby-gpu-narray](https://github.com/yujiteshima/mruby-gpu-narray) (the arrays). Like the other GPU gems, it links only against the Vulkan loader: the shaders are written for this gem instead of pulling in a large library such as OpenCV, and the PNG encoder is part of the gem, so there is no zlib or libpng to install.

## What works today

| | |
|---|---|
| `GPU::Image.colormap(a, name = :viridis, vmin: nil, vmax: nil)` | values to colors: a `GPU::SFloat` of shape `[height, width]` becomes a `GPU::UInt8` of shape `[height, width, 3]` |
| `GPU::Image.colormaps` | the names: `[:gray, :viridis, :magma, :inferno, :plasma]` |
| `GPU::Image.write_png(path, img)` | writes a `GPU::UInt8` of shape `[height, width]` (gray) or `[height, width, 3]` (RGB) as a PNG file, and returns the number of bytes written |
| `GPU::Image.encode_png(img)` | the same file as a `String`, for a socket or an HTTP response |

The same as methods on the arrays, so that a result can be saved in one chain, `out.colormap.write_png("lowpass.png")`:

| | |
|---|---|
| `GPU::SFloat#colormap(name = :viridis, vmin: nil, vmax: nil)` | `GPU::Image.colormap(self, name, vmin: vmin, vmax: vmax)` |
| `GPU::UInt8#write_png(path)` | `GPU::Image.write_png(path, self)` |
| `GPU::UInt8#encode_png` | `GPU::Image.encode_png(self)` |

**This gem reopens two classes of mruby-gpu-narray**, `GPU::SFloat` and `GPU::UInt8`, to add these three methods ([mrblib/image.rb](mrblib/image.rb)). It changes nothing else in them. Each method only calls the function next to it, so the results and the errors are the function's: `GPU::ShapeError` for an array whose shape is not an image's, for example. The other array classes do not get the methods, and calling one there is a `NoMethodError`.

Planned: `gaussian_filter`, `zoom`, and small convolutions.

[docs/numpy-mapping.md](docs/numpy-mapping.md) maps these to matplotlib and Pillow.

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

### `write_png` and `encode_png`

```ruby
GPU::Image.write_png("out.png", rgb)    # => 13175, the bytes written
png = GPU::Image.encode_png(rgb)        # => the same bytes, as a String
```

The file is an 8-bit grayscale PNG for the shape `[height, width]`, and an 8-bit RGB PNG for `[height, width, 3]`. An existing file is replaced.

Two limits to know:

- **A failed write can leave a damaged file.** `write_png` writes the new bytes over the old file and then cuts the file to their length, so if the write fails (a full disk, say), what is left is the start of the new PNG and perhaps the end of the old one, and the earlier file is gone. A program that reads the file while `write_png` rewrites it can likewise see the new start and the old end. It does not write to a temporary file and rename it, because the path may be something that must not be replaced, such as `/dev/stdout` or a FIFO. A program that needs the old file to survive can write to another name and rename it.
- **Where mruby limits the length of a String, large images cannot be encoded.** The encoder's memory is three Strings, so that the garbage collector frees them whatever happens. mruby caps a String at 1 MiB by default (`MRB_STR_LENGTH_MAX`) on every platform but Linux, macOS, FreeBSD and OpenBSD. There, `encode_png` and `write_png` raise `ArgumentError` ("string too long") for an image of more than about 780 kB of pixels, which is about 510×510 RGB or 880×880 gray. Build mruby with a larger `MRB_STR_LENGTH_MAX`, or 0 for no cap, to lift it.

Errors: `TypeError` for anything but a `GPU::UInt8`, `GPU::ShapeError` for any other shape or an extent of 0. A file that cannot be written raises the `SystemCallError` for the reason (`Errno::ENOENT`, ...) in a build with mruby-errno, which the `default` gembox has, and a `RuntimeError` otherwise.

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

The tables of viridis, magma, inferno and plasma are matplotlib's ([`_cm_listed.py`](https://github.com/matplotlib/matplotlib/blob/v3.10.0/lib/matplotlib/_cm_listed.py), version 3.10.0). Their authors, Nathaniel J. Smith, Stefan van der Walt and Eric Firing, released them under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). [tools/gen_colormaps.rb](tools/gen_colormaps.rb) writes [src/colormap_data.h](src/colormap_data.h) from that file. A byte is `floor(255 v)`, as in matplotlib. `gray` is not a table: entry `i` is `[i, i, i]`. matplotlib's own gray is one less for some entries, because it computes `i / 255 * 255` in floating point and cuts the result off.

### The PNG encoder is part of the gem

PNG needs zlib's format, and the gem should not need a system library. A PNG whose data is only stored, not compressed, is valid, but a 256×256 RGB frame is then 197 kB every time. So [src/png.c](src/png.c) compresses, with the simplest method that helps:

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

The encoder before (five filters tried for every row, a hash of three bytes, 48 positions) took 15.0 ms and 69,808 bytes for the frame, and 70.0 ms and 291,168 bytes for the photograph. Inside Example 1's loop, where the GPU's work has run between two encodings, `encode_png` took 20.0 ms before and takes 5.6 ms, and a frame went from 30.8 ms to 18.5 ms. The settings are constants of `src/png.c`, not arguments: `tools/bench_png.c` says how to compile the encoder with others and time it on a picture.

The encoder's output depends only on the pixels and is the same on every platform, so the tests compare whole files with [test/reference](test/reference).

### Files are written over, not truncated

`write_png` uses `open`, `write` and `ftruncate` (POSIX), and `fopen` and `fwrite` on Windows. mruby-io would add a dependency for one call, and a build for a small device may leave it out. `encode_png` returns the bytes for a program that wants to send them somewhere else.

It opens the file without `O_TRUNC`, writes the PNG over the old bytes, and cuts a regular file to the new length if it was longer. On ext4, which mounts with `auto_da_alloc` by default, closing a file that was truncated to 0 starts writing it to the disk, and the next truncation of the same file waits until that write has ended. A program that wrote the same PNG in every frame on a Raspberry Pi 5 with an SD card waited 0.1 to 1.5 s in some frames, whenever the card was slow, and the card received every frame's file, 84 MB in 1200 frames; written over, no frame took more than 80 ms, and the card received about 1 MB ([mruby-gpu-examples#11](https://github.com/yujiteshima/mruby-gpu-examples/issues/11)). A rename over the old file waits in the same way, so writing to a temporary file would not help.

### What is fixed, and what is open

- The input of `colormap` is float32 with two dimensions. Other dtypes and shapes can be allowed later.
- Reversed colormaps (`viridis_r`), a `bad:` color for NaN, RGBA and 16-bit PNGs, and reading PNG files are not there.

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

The script ends with `ALL TESTS PASSED`.

The tests compare the encoder's output with the files in [test/reference](test/reference), byte for byte. Those files are checked with decoders the gem did not write:

```sh
python3 tools/check_png.py           # Python's zlib: inflates, undoes the filters, compares every pixel
python3 tools/check_png.py --sips    # also decodes each file with macOS's Image I/O (sips)
```

[tools/check_png.py](tools/check_png.py) makes each image's pixels from the same formula as the test script. With `--matplotlib` (in a virtual environment that has matplotlib) it takes viridis from matplotlib instead of from this gem's table. After a change to the encoder, `mruby test/image_test.rb --write-references` writes the files again; check them with the script before committing them.

### Changing a shader

Edit the file in `shader/`, run `make -C shader` with glslang 16.6.0, and commit the source and its header in `src/shader/` together. CI makes the headers again and fails if they differ from the commit.

[shader/thresholds.glsl](shader/thresholds.glsl), which `limits_table.comp` includes, is written in the part of GLSL that is also C. After a change to it, compare its tables with the host's arithmetic:

```sh
cc -O2 -o /tmp/check_thresholds tools/check_thresholds.c -lm
/tmp/check_thresholds            # 50000 random pairs of limits and the hard ones; give a count for more
```

It prints the number of pairs it compared and exits with 1 if a table differs. CI runs it with 20000 pairs. The test script compares the same tables on the device, through `colormap`, for fewer limits.

## Verified on

- **macOS**, Apple M-series GPU through MoltenVK: the tests pass on mruby 3.4.0 and 4.0.0.

Progress is tracked in the [GitHub Project](https://github.com/users/yujiteshima/projects/3).

## License

MIT. The colormap tables are CC0; see [src/colormap_data.h](src/colormap_data.h).
