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
- A limit that is omitted, or `nil`, is taken from the data: `vmin` is the smallest finite value and `vmax` the largest, as in `imshow`. NaN and infinity are skipped. If no value is finite, the limits are 0 and 1.
- With `vmin == vmax`, every finite value gets the first color.
- `vmin > vmax` raises `ArgumentError`, also when one of them came from the data.

Give both limits when you can. Finding them reads the values on the host, which waits for the GPU and copies the array; with both given, `colormap` only records one dispatch.

Errors: `TypeError` for anything but a float32 array, `GPU::ShapeError` unless it has two dimensions, `ArgumentError` for an unknown name.

### `write_png` and `encode_png`

```ruby
GPU::Image.write_png("out.png", rgb)    # => 57660, the bytes written
png = GPU::Image.encode_png(rgb)        # => the same bytes, as a String
```

The file is an 8-bit grayscale PNG for the shape `[height, width]`, and an 8-bit RGB PNG for `[height, width, 3]`. An existing file is replaced.

Errors: `TypeError` for anything but a uint8 array, `GPU::ShapeError` for any other shape or an extent of 0. A file that cannot be written raises the `SystemCallError` for the reason (`Errno::ENOENT`, ...) in a build with mruby-errno, which the `default` gembox has, and a `RuntimeError` otherwise.

## Design

### The colormap is one dispatch

[shader/colormap.comp](shader/colormap.comp) normalizes a value, looks it up, and writes three bytes. The colormap is a table of 256 colors in a small GPU buffer, one per colormap, created when the colormap is first used. So one pipeline serves every colormap, and a new one is only a table.

The output is a uint8 array, and not every device has 8-bit storage access (`storage_8bit` in `GPU.info[:features]`). The shader therefore writes the output as 32-bit words, which works everywhere: one invocation handles four pixels, which are exactly three words, so no two invocations write the same word.

NaN and infinity are found from the bits of the float, not with `isnan()`: a driver that compiles with fast math may drop that test.

The tables of viridis, magma, inferno and plasma are matplotlib's ([`_cm_listed.py`](https://github.com/matplotlib/matplotlib/blob/v3.10.0/lib/matplotlib/_cm_listed.py), version 3.10.0). Their authors, Nathaniel J. Smith, Stefan van der Walt and Eric Firing, released them under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). [tools/gen_colormaps.rb](tools/gen_colormaps.rb) writes [src/colormap_data.h](src/colormap_data.h) from that file. A byte is `floor(255 v)`, as in matplotlib. `gray` is not a table: entry `i` is `[i, i, i]`. matplotlib's own gray is one less for some entries, because it computes `i / 255 * 255` in floating point and cuts the result off.

### The PNG encoder is part of the gem

PNG needs zlib's format, and the gem should not need a system library. A PNG whose data is only stored, not compressed, is valid, but a 256×256 RGB frame is then 197 kB every time. So [src/png.c](src/png.c) compresses, with the simplest method that helps:

- each row gets the PNG filter (None, Sub, Up, Average or Paeth) whose result has the smallest sum of absolute values, the heuristic the PNG specification recommends;
- an LZ77 matcher finds repeats in the 32 kB window;
- the result is written with deflate's **fixed Huffman codes**, which need no code tables to be built or sent;
- if that comes out larger than the data, as it does for noise, the data is stored instead. A file is then its pixels, one filter byte for each row, and under 100 bytes more.

That is about 400 lines of C, with CRC-32 and Adler-32. On a 256×256 viridis image of a smooth function it writes 58 kB, 29% of the pixels, in 6 ms on an Apple M-series CPU. zlib's dynamic Huffman codes would be smaller still; that can be added later without changing the API.

The encoder's output depends only on the pixels and is the same on every platform, so the tests compare whole files with [test/reference](test/reference).

### Files are written with C stdio

`write_png` uses `fopen` and `fwrite`. mruby-io would add a dependency for one call, and a build for a small device may leave it out. `encode_png` returns the bytes for a program that wants to send them somewhere else.

### What is fixed, and what is open

- The input of `colormap` is float32 with two dimensions. Other dtypes and shapes can be allowed later.
- Reversed colormaps (`viridis_r`), a `bad:` color for NaN, RGBA and 16-bit PNGs, and reading PNG files are not there.

## Requirements

- A Vulkan 1.1+ loader and a compute-capable device, as for [mruby-gpu-runtime](https://github.com/yujiteshima/mruby-gpu-runtime).
- mruby 3.4 or 4.0.
- mruby-gpu-runtime and mruby-gpu-narray. The build fetches them from GitHub unless `build_config.rb` already lists them.

Building needs no shader compiler: the shader's SPIR-V is committed as a header. `glslangValidator` is needed only to change the shader.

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

### Changing the shader

Edit `shader/colormap.comp`, run `make -C shader` with glslang 16.6.0, and commit the `.comp` and `src/shader/colormap_spv.h` together. CI makes the header again and fails if it differs from the commit.

## Verified on

- **macOS**, Apple M-series GPU through MoltenVK: the tests pass on mruby 3.4.0 and 4.0.0.

Progress is tracked in the [GitHub Project](https://github.com/users/yujiteshima/projects/3).

## License

MIT. The colormap tables are CC0; see [src/colormap_data.h](src/colormap_data.h).
