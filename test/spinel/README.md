# test/spinel: the binding for Spinel

Programs that run the binding for Spinel (`gpu_image.rb` at the root of the
repository) over the core, with `spin test`. Each `test/*.rb` is one program.
Its output must equal its `test/*.rb.expected`, byte for byte.

| Program | What it runs | mruby too |
|---|---|---|
| `colormap_test.rb` | `GPU::Image.colormaps`; `colormap` with the limits given, with the limits that the GPU finds in the data, and with one of them given; NaN and the infinities; the class and shape of the result; `GPU::SFloat#colormap`; Example 1's call at its size, 256 × 256 with the limits from the data, as the CRC-32 of the bytes | Yes |
| `png_test.rb` | `encode_png`, `write_png` and `read_png` of the ten reference images, each compared byte for byte with its `test/reference` file and written to `out/<form>/`; a file written over in place by a smaller one; Example 1's two calls at its sizes (`frame.write_png` of a 640 × 480 grey frame and `out.colormap.write_png` of a 256 × 256 image) and their `read_png` round-trips; dynamic-Huffman RGBA (all 5 filters, multi-IDAT, ancillary chunks) and multi-block RGB with Average filter | Yes |
| `ndimage_test.rb` | `correlate` and `convolve` with weights as Arrays and as a `GPU::SFloat`, in every mode, with `cval` and `origin`; `zoom` with `order` 0 and 1 and `grid_mode`; `gaussian_filter` against the same filter in float64 on the host, and against the arguments that must give the same; the methods of `GPU::SFloat` | Yes |
| `errors_test.rb` | Every error that the bindings raise, and those of the core that they pass on: class and message. Arrays without a buffer (`dup`), arguments read as mruby reads an Integer or a Float, a keyword given as `nil` | Yes |
| `memory_test.rb` | 300 rounds of the image functions with a collection every 64 arrays, temporaries as the arguments, every result checked against the first round's | Yes |
| `binding_test.rb` | What only the binding for Spinel has: `GPU::ImageNative`, the error record that `GPU.raise_last` raises, the PNG encoded into an `IO::Buffer`, the results as arrays with buffers of their own, `GPU::Image::NOT_GIVEN`, and the finalizers that release the results | No |

This directory is a spin application, because `spin test` runs the programs
in `test/` of the directory it runs in. Its `spin.toml` names the repository
root as the package `gpu_image`, so the programs run the core and the binding
of this checkout, and spin takes mruby-gpu-runtime and mruby-gpu-narray as
the root's `spin.toml` names them. `spin test` writes no `spin.lock` here,
and none is committed: a library leaves the commits of its dependencies to
the application.

## Running them

Build Spinel at the commit that CI uses (`SPINEL_COMMIT` in
`.github/workflows/ci.yml`). Building it needs a Ruby with Prism (3.4 or
later):

```sh
git clone https://github.com/matz/spinel.git
cd spinel && git checkout <SPINEL_COMMIT> && make deps && make && make install PREFIX=$HOME/spinel
```

Then, from this directory:

```sh
export PATH=$HOME/spinel/bin:$PATH
export XDG_CACHE_HOME=$PWD/.cache    # spin's caches, kept apart from other checkouts
spin test                            # 6/6 passed
```

On macOS with Homebrew's Vulkan loader, add
`CPATH=/opt/homebrew/include LIBRARY_PATH=/opt/homebrew/lib`. On Linux, the
Vulkan loader's development files (`libvulkan-dev`).

spin keeps the core it compiled, and the packages it fetched, under
`XDG_CACHE_HOME`, by package and version. Another checkout of this gem at
version 0.1.0 shares them unless it sets its own `XDG_CACHE_HOME`, as above
and in CI.

A program that changes what it prints needs its `.expected` written again.
`spin test --regen` cannot do it, because it runs the programs under CRuby,
which has no binding. Run the built program instead, and read the difference
before you commit it:

```sh
spin test colormap_test.rb; ./build/test/colormap_test > test/colormap_test.rb.expected 2>&1
```

## With the stress switch

CI runs the programs once more with `GPU_CORE_GC_STRESS=1`.
mruby-gpu-runtime's core then also collects before every creation of a
buffer, so a binding that leaves an array in use unreachable fails at once:

```sh
GPU_CORE_GC_STRESS=1 spin test    # 6/6 passed
```

Every program prints the same with it, and none skips itself.

## Both forms

The programs marked "mruby too" use only what both forms have, and start
with `require "gpu_image" if RUBY_ENGINE == "spinel"`, so mruby runs them as
they are and must print the same bytes. Use an mruby built with this gem, as
CI builds it, with the default gembox (`errors_test.rb` needs mruby-errno),
and run them from the root of the repository:

```sh
for t in colormap_test png_test ndimage_test errors_test memory_test; do
  <mruby build>/bin/mruby test/spinel/test/$t.rb | diff test/spinel/test/$t.rb.expected -
done
```

CI does this in this gem's own suite (`TWIN_TESTS`), with mruby 3.4.0 and
4.0.0, and once more with `GPU_CORE_GC_STRESS=1`. It fails if mruby ends a
program with a status other than 0.

## The PNG files, with cmp

`png_test.rb` writes every file it makes to `out/mruby/` or `out/spinel/`
here, as the form that runs it, and git ignores `out/`. `cmp_png.sh`
compares them with `cmp`: each reference image with its `test/reference`
file, in each form that ran, and, where both forms ran on the same machine,
each file of one form with the other's, Example 1's two included:

```sh
sh test/spinel/cmp_png.sh    # cmp_png.sh: 33 pairs of files, all the same bytes
```

CI runs it after `spin test` and after the programs under mruby. The two
forms run on different machines there, so CI compares each with
`test/reference`, and the sizes and CRC-32s in `png_test.rb.expected` hold
Example 1's files to the same bytes.

`png_test.rb` finds the root of the repository from its own path, where that
is there (`spin test`, and mruby run from the root), and else from the
directory it runs in: the root or this directory. A pack's `__FILE__` is the
path on the machine that made the pack, so run a packed `png_test` from a
checkout of this repository.

## Without spin, on a machine without Spinel

`spin pack` writes a directory that builds a program from C alone, with a C
compiler and `make`. Run the `spin` of Spinel's build tree, `bin/spin` in the
clone: the tree that `make install` writes has no C sources of Spinel's
runtime, and `spin pack` stops there with "no runtime sources". It packs
`bin/*.rb`, not tests, so copy the program first. Give it a directory
outside this repository with `--out`: a pack gets a copy of every header
under the package root, which is the repository, so a pack written into
`build/pack/` would go into each pack made after it.

```sh
mkdir -p bin && cp test/png_test.rb bin/
<the clone of spinel>/bin/spin pack png_test --out ~/packs/png_test
cd ~/packs/png_test && make && cd - && ~/packs/png_test/png_test
```

Git ignores `bin/`, `build/` and `.cache/` here. Never commit a pack: it
holds the paths of the machine that made it.

## With AddressSanitizer

Build a pack with the sanitizer added to the flags of its Makefile. Spinel's
runtime reads the byte before every String, where a String it made has a
header and a C literal has none (`sp_str_has_hdr` in `lib/sp_alloc.h`), and
ASan stops at that read at the first exception. So leave the runtime's files
out of the instrumentation, and keep the program, the core and the cores of
mruby-gpu-runtime and mruby-gpu-narray in it:

```sh
printf 'src:lib/*\n' > ~/packs/asan-ignore.txt
make -C ~/packs/errors_test \
  CFLAGS="<CFLAGS of its Makefile> -g -fsanitize=address -mllvm -asan-stack=0 -fsanitize-ignorelist=$HOME/packs/asan-ignore.txt" \
  LIBS="<LIBS of its Makefile> -fsanitize=address"
```

All six programs print their `.expected` under it, with and without
`GPU_CORE_GC_STRESS=1`, on macOS with Apple's clang.

## Rules for the programs

- Print nothing that depends on the machine: device names, memory in bytes,
  counts that a collector decides. `memory_test.rb` prints whether a count
  stays under a bound, not the count.
- Print no Float: `Float#to_s` differs between Spinel and mruby. A float32
  result is printed as Integers, each value times a scale and rounded, from
  inputs whose exact results are whole at that scale, so that no rounding
  falls near .5 on any device. Or it is compared with `==`, or within a
  tolerance, and the answer is printed. The colormaps need neither: the GPU
  compares each value with thresholds that the host computed (README.md,
  "Design"), so the bytes are the same on every device.
- Leave out the messages that print a Float that float32 data gives, such as
  a limit of the data in `vmin (...) must not be greater than vmax (...)`:
  mruby prints 15 digits and Spinel the shortest that reads back.
  `errors_test.rb` has that error only with limits that print alike, such as
  2.0. The core's own messages print with `%g`, the same in both, and a
  NaN without its sign: `0.0 / 0.0` has the sign bit set on x86-64 in
  Spinel, and not in mruby.
- Leave out a wrong number of arguments and an unknown keyword (Spinel
  refuses them when it compiles), and an errno whose text differs between
  systems: writing to a directory is EISDIR on Linux and EEXIST on macOS.
- Print through `puts`, not `p`: mruby 3.4 buffers `p` apart from `puts`, and
  in a file their lines come out of order. The programs that print values
  define `show`, which prints `inspect` through `puts`.
- Make no Array of more than 131072 elements: mruby's Arrays stop there
  (`MRB_ARY_LENGTH_MAX`). A large result is read row by row from `to_a`, and
  a large String byte by byte with `getbyte`, as the CRC-32s do.
- `GPU::Native`, `GPU::NANative` and `GPU::ImageNative` are spelled out.
  Spinel does not follow a constant that names a module to its functions or
  its constants.
- A program prints the same with `GPU_CORE_GC_STRESS=1`. A program that only
  Spinel runs may skip itself then, with exit status 77 and a reason that
  names `GPU_CORE_GC_STRESS`; a program that mruby runs too cannot ("Both
  forms"). None skips today.
- Before counting buffers after a GC, call `GPU.sync`. A colormap or a
  filter is recorded and not waited for, and a freed buffer that the pending
  batch uses is let go only when the batch has run.
- mruby-gpu-narray's rules for its programs hold here too
  (its test/spinel/README.md): no Range that the two forms treat apart, no
  subclass with an `initialize` of its own, no `-(2**63)` made from `2**63`.
