# mruby-gpu-image -- tests of GPU::Image.colormap and the PNG output.
#
# Run from the repository root, in an mruby built with this gem and test/capi:
#
#   mruby test/image_test.rb
#
# To write test/reference/*.png again after a change to the encoder (then
# check them with tools/check_png.py before committing):
#
#   mruby test/image_test.rb --write-references

$pass = 0
$fail = 0

def ok(label)
  $pass += 1
  puts "PASS #{label}"
end

def ng(label, detail)
  $fail += 1
  puts "FAIL #{label}: #{detail}"
end

def assert_true(label, cond, detail = "")
  cond ? ok(label) : ng(label, detail)
end

def assert_equal(label, expected, actual)
  if expected == actual
    ok(label)
  else
    e = expected.inspect
    a = actual.inspect
    e = e[0, 200] + "..." if e.size > 200
    a = a[0, 200] + "..." if a.size > 200
    ng(label, "expected #{e}, got #{a}")
  end
end

def assert_raise(label, klass)
  begin
    yield
  rescue => e
    if e.is_a?(klass)
      return ok(label)
    else
      return ng(label, "expected #{klass}, got #{e.class}: #{e.message}")
    end
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

unless Object.const_defined?(:ImageTest)
  puts "SKIP everything: this mruby was built without test/capi"
  puts "0 tests, 0 passed, 0 failed"
  puts "SOME TESTS FAILED"
  raise "build mruby with test/capi to run these tests"
end

# TEMPORARY, until mruby-gpu-narray has GPU::UInt8 (narray#12): stand in for
# the class, so that the rest can be tested. Remove with that pull request.
unless GPU.const_defined?(:UInt8)
  puts "NOTE: this mruby-gpu-narray has no GPU::UInt8; the test defines a stand-in"
  class GPU::UInt8 < GPU::NArray; end
end

puts "device: #{GPU.info[:device]} (#{GPU.info[:backend]})"
puts

HERE = File.dirname(__FILE__)
REFERENCE = "#{HERE}/reference"
WRITE_REFERENCES = ARGV.include?("--write-references")

def read_file(path)
  File.open(path, "rb") { |f| f.read }
end

# ---- The reference images ----
#
# Each is a formula, so tools/check_png.py can make the same pixels on its
# own and compare them with what an independent decoder reads from the file.

# 16x16 gray: every value once.
GRAY16 = (0...256).to_a

# 16x16 RGB: red grows with x, green with y, blue with both.
RGB16 = []
16.times { |y| 16.times { |x| RGB16.push(x * 17, y * 17, (x ^ y) * 17) } }

# 32x32 gray noise, which the matcher finds nothing in: stored blocks.
NOISE32 = []
state = 1
1024.times do
  state = (state * 1103515245 + 12345) & 0x7fffffff
  NOISE32.push((state >> 16) & 0xff)
end

# 512x64 gray, one value: long matches.
FLAT = Array.new(512 * 64, 7)

# 256x16 values 0..255 along x, for the viridis ramp.
RAMP = []
16.times { 256.times { |x| RAMP.push(x.to_f) } }

references = {
  "gray16"  => ImageTest.uint8([16, 16], GRAY16),
  "rgb16"   => ImageTest.uint8([16, 16, 3], RGB16),
  "noise32" => ImageTest.uint8([32, 32], NOISE32),
  "flat"    => ImageTest.uint8([64, 512], FLAT),
  "gray1"   => ImageTest.uint8([1, 1], [200]),
  "rgb1"    => ImageTest.uint8([1, 1, 3], [10, 20, 30]),
  # Each value sits in the middle of its table entry: x + 0.5 of 256 steps.
  "viridis_ramp" => GPU::Image.colormap(ImageTest.sfloat([16, 256], RAMP), :viridis,
                                        vmin: -0.5, vmax: 255.5),
}

if WRITE_REFERENCES
  references.each do |name, img|
    bytes = GPU::Image.write_png("#{REFERENCE}/#{name}.png", img)
    puts "wrote #{REFERENCE}/#{name}.png (#{bytes} bytes)"
  end
  puts "Check them with tools/check_png.py before committing."
else
  # ---- encode_png: the file, byte for byte ----
  references.each do |name, img|
    png = GPU::Image.encode_png(img)
    assert_true("encode_png(#{name}) is the reference file",
                png == read_file("#{REFERENCE}/#{name}.png"),
                "#{png.size} bytes differ from #{REFERENCE}/#{name}.png")
  end

  png = GPU::Image.encode_png(references["rgb16"])
  assert_equal("a PNG starts with the signature",
               [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A], png.bytes[0, 8])
  assert_equal("IHDR: 16x16, 8 bits, truecolor",
               [0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0], png.bytes[16, 13])
  assert_equal("IHDR: grayscale is color type 0", 0,
               GPU::Image.encode_png(references["gray16"]).bytes[25])
  assert_equal("a PNG ends with IEND",
               [0, 0, 0, 0, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82], png.bytes[-12, 12])
  assert_true("the flat image compresses to under 2% of its pixels",
              GPU::Image.encode_png(references["flat"]).size < 512 * 64 / 50)
  # 57 bytes of PNG around the zlib stream, which adds 11 to 32 rows of 33 bytes.
  assert_equal("noise is stored, not made larger", 57 + 11 + 32 * 33,
               GPU::Image.encode_png(references["noise32"]).size)

  # ---- write_png ----
  out = "#{HERE}/out_test.png"
  bytes = GPU::Image.write_png(out, references["rgb16"])
  written = read_file(out)
  assert_true("write_png writes the reference file", written == read_file("#{REFERENCE}/rgb16.png"))
  assert_equal("write_png returns the bytes written", written.size, bytes)
  GPU::Image.write_png(out, references["gray1"])
  assert_true("write_png replaces an existing file", read_file(out) == read_file("#{REFERENCE}/gray1.png"))
  File.delete(out)
  assert_raise("write_png into a missing directory raises",
               Object.const_defined?(:SystemCallError) ? SystemCallError : RuntimeError) do
    GPU::Image.write_png("#{HERE}/no-such-directory/out.png", references["gray1"])
  end

  # ---- write_png and encode_png: wrong arguments ----
  f22 = ImageTest.sfloat([2, 2], [0.0, 1.0, 2.0, 3.0])
  assert_raise("encode_png(float32) -> TypeError", TypeError) { GPU::Image.encode_png(f22) }
  assert_raise("encode_png(Array) -> TypeError", TypeError) { GPU::Image.encode_png([[1, 2], [3, 4]]) }
  assert_raise("encode_png(nil) -> TypeError", TypeError) { GPU::Image.encode_png(nil) }
  assert_raise("encode_png(1-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([4], [1, 2, 3, 4]))
  end
  assert_raise("encode_png([h, w, 4]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([1, 1, 4], [1, 2, 3, 4]))
  end
  assert_raise("encode_png([h, w, 1]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([2, 2, 1], [1, 2, 3, 4]))
  end
  assert_raise("encode_png(4-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([1, 1, 1, 3], [1, 2, 3]))
  end
  assert_raise("encode_png([0, w]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([0, 4], []))
  end
  assert_raise("encode_png([h, 0, 3]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(ImageTest.uint8([4, 0, 3], []))
  end
  assert_raise("a shape error is an ArgumentError", ArgumentError) do
    GPU::Image.encode_png(ImageTest.uint8([4], [1, 2, 3, 4]))
  end
  assert_raise("write_png(float32) -> TypeError", TypeError) { GPU::Image.write_png(out, f22) }
  assert_raise("write_png(path that is not a String) -> TypeError", TypeError) do
    GPU::Image.write_png(:out, references["gray1"])
  end
  assert_raise("write_png without an image -> ArgumentError", ArgumentError) { GPU::Image.write_png(out) }
  assert_true("a rejected write_png writes no file", !File.exist?(out))

  # ---- colormap: the result ----
  VIRIDIS_0   = [68, 1, 84]
  VIRIDIS_64  = [58, 82, 139]
  VIRIDIS_85  = [48, 103, 141]
  VIRIDIS_128 = [32, 144, 140]
  VIRIDIS_170 = [53, 183, 120]
  VIRIDIS_255 = [253, 231, 36]

  rgb = GPU::Image.colormap(f22)
  assert_true("colormap returns a GPU::UInt8", rgb.class == GPU::UInt8, rgb.class.to_s)
  assert_equal("colormap([h, w]) has the shape [h, w, 3]", [2, 2, 3], ImageTest.shape(rgb))
  # 0, 1, 2 and 3 between 0 and 3: entries 0, 85, 170 and 255.
  assert_equal("the default colormap is viridis, from the smallest value to the largest",
               VIRIDIS_0 + VIRIDIS_85 + VIRIDIS_170 + VIRIDIS_255, ImageTest.bytes(rgb))
  assert_equal("colormaps lists the names", [:gray, :viridis, :magma, :inferno, :plasma],
               GPU::Image.colormaps)

  # ---- colormap: values at known points ----
  points = ImageTest.sfloat([1, 8], [0.0, 0.25, 0.5, 1.0, -3.0, 7.0, 0.999, 0.004])
  assert_equal("gray, vmin 0 and vmax 1: entry floor(256 t), and vmax is the last entry",
               [0, 64, 128, 255, 0, 255, 255, 1].flat_map { |v| [v, v, v] },
               ImageTest.bytes(GPU::Image.colormap(points, :gray, vmin: 0, vmax: 1)))
  assert_equal("viridis, vmin 0 and vmax 1",
               VIRIDIS_0 + VIRIDIS_64 + VIRIDIS_128 + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_255 +
               VIRIDIS_255 + [68, 2, 85],
               ImageTest.bytes(GPU::Image.colormap(points, :viridis, vmin: 0.0, vmax: 1.0)))
  ends = ImageTest.sfloat([1, 2], [0.0, 1.0])
  assert_equal("magma's ends", [0, 0, 3, 251, 252, 191],
               ImageTest.bytes(GPU::Image.colormap(ends, :magma)))
  assert_equal("inferno's ends", [0, 0, 3, 252, 254, 164],
               ImageTest.bytes(GPU::Image.colormap(ends, :inferno)))
  assert_equal("plasma's ends", [12, 7, 134, 239, 248, 33],
               ImageTest.bytes(GPU::Image.colormap(ends, :plasma)))
  assert_equal("the name may be a String", [0, 0, 3, 251, 252, 191],
               ImageTest.bytes(GPU::Image.colormap(ends, "magma")))
  assert_equal("a name of nil is the default", VIRIDIS_0 + VIRIDIS_255,
               ImageTest.bytes(GPU::Image.colormap(ends, nil)))

  # ---- colormap: vmin and vmax ----
  data = ImageTest.sfloat([2, 2], [10.0, 20.0, 30.0, 50.0])
  assert_equal("no limits: the smallest and the largest value",
               [0, 64, 128, 255].flat_map { |v| [v, v, v] },
               ImageTest.bytes(GPU::Image.colormap(data, :gray)))
  assert_equal("vmin: nil and vmax: nil are the same",
               ImageTest.bytes(GPU::Image.colormap(data, :gray)),
               ImageTest.bytes(GPU::Image.colormap(data, :gray, vmin: nil, vmax: nil)))
  assert_equal("only vmin: vmax is the largest value",
               [0, 0, 85, 255].flat_map { |v| [v, v, v] },
               ImageTest.bytes(GPU::Image.colormap(data, :gray, vmin: 20)))
  assert_equal("only vmax: vmin is the smallest value",
               [0, 128, 255, 255].flat_map { |v| [v, v, v] },
               ImageTest.bytes(GPU::Image.colormap(data, :gray, vmax: 30)))
  assert_equal("vmin == vmax: every value gets the first entry",
               VIRIDIS_0 * 4,
               ImageTest.bytes(GPU::Image.colormap(data, :viridis, vmin: 20, vmax: 20)))
  same = ImageTest.sfloat([1, 3], [5.0, 5.0, 5.0])
  assert_equal("no limits and one value everywhere: the first entry", VIRIDIS_0 * 3,
               ImageTest.bytes(GPU::Image.colormap(same)))

  # ---- colormap: NaN and infinity ----
  nan = 0.0 / 0.0
  inf = 1.0 / 0.0
  odd = ImageTest.sfloat([1, 5], [nan, inf, -inf, 2.0, 4.0])
  assert_equal("NaN is black, +inf the last entry, -inf the first",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_0 + VIRIDIS_255,
               ImageTest.bytes(GPU::Image.colormap(odd, :viridis, vmin: 2, vmax: 4)))
  assert_equal("the limits taken from the data skip NaN and infinity",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_0 + VIRIDIS_255,
               ImageTest.bytes(GPU::Image.colormap(odd)))
  assert_equal("NaN is black in gray too", [0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 255],
               ImageTest.bytes(GPU::Image.colormap(odd, :gray)))
  none = ImageTest.sfloat([1, 3], [nan, inf, -inf])
  assert_equal("no finite value at all: the limits are 0 and 1",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0,
               ImageTest.bytes(GPU::Image.colormap(none)))

  # ---- colormap: every pixel count, across the output's 32-bit words ----
  # Pixel i gets entry 0, 128 or 255 by i % 3, so a byte in the wrong place shows.
  three = [VIRIDIS_0, VIRIDIS_128, VIRIDIS_255]
  bad = []
  (1..17).each do |n|
    values = (0...n).map { |i| [0.0, 0.5, 1.0][i % 3] }
    got = ImageTest.bytes(GPU::Image.colormap(ImageTest.sfloat([1, n], values), :viridis, vmin: 0, vmax: 1))
    bad.push(n) unless got == (0...n).flat_map { |i| three[i % 3] }
  end
  assert_equal("1 to 17 pixels: three bytes each, in order", [], bad)

  # More than one workgroup, and a pixel count that is not a multiple of 4.
  h = 37
  w = 41
  values = (0...h * w).map { |i| (i * 7 % 256).to_f }
  got = ImageTest.bytes(GPU::Image.colormap(ImageTest.sfloat([h, w], values), :gray, vmin: -0.5, vmax: 255.5))
  assert_equal("37x41 gray: every byte", (0...h * w).flat_map { |i| [i * 7 % 256] * 3 }, got)

  empty = GPU::Image.colormap(ImageTest.sfloat([0, 5], []))
  assert_equal("colormap([0, 5]) has the shape [0, 5, 3]", [0, 5, 3], ImageTest.shape(empty))
  assert_equal("and no bytes", [], ImageTest.bytes(empty))

  # ---- colormap: wrong arguments ----
  assert_raise("colormap(uint8) -> TypeError", TypeError) { GPU::Image.colormap(references["gray16"]) }
  assert_raise("colormap(Array) -> TypeError", TypeError) { GPU::Image.colormap([[1.0]]) }
  assert_raise("colormap(1-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.colormap(ImageTest.sfloat([4], [1.0, 2.0, 3.0, 4.0]))
  end
  assert_raise("colormap(3-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.colormap(ImageTest.sfloat([1, 2, 2], [1.0, 2.0, 3.0, 4.0]))
  end
  assert_raise("an unknown colormap -> ArgumentError", ArgumentError) { GPU::Image.colormap(f22, :jet) }
  assert_raise("a colormap name that is a number -> TypeError", TypeError) { GPU::Image.colormap(f22, 3) }
  assert_raise("vmin > vmax -> ArgumentError", ArgumentError) { GPU::Image.colormap(f22, :gray, vmin: 2, vmax: 1) }
  assert_raise("vmax below the smallest value -> ArgumentError", ArgumentError) do
    GPU::Image.colormap(data, :gray, vmax: 5)
  end
  assert_raise("vmin: a String -> TypeError", TypeError) { GPU::Image.colormap(f22, :gray, vmin: "0") }
  assert_raise("vmax: NaN -> ArgumentError", ArgumentError) { GPU::Image.colormap(f22, :gray, vmax: nan) }
  assert_raise("vmin: infinity -> ArgumentError", ArgumentError) { GPU::Image.colormap(f22, :gray, vmin: -inf) }
  assert_raise("an unknown keyword -> ArgumentError", ArgumentError) { GPU::Image.colormap(f22, :gray, clip: true) }
  assert_raise("colormap without an array -> ArgumentError", ArgumentError) { GPU::Image.colormap }

  # ---- colormap, then write_png ----
  # The dispatch is only recorded until the file needs the bytes.
  GPU.sync
  ramp = GPU::Image.colormap(ImageTest.sfloat([16, 256], RAMP), :viridis, vmin: -0.5, vmax: 255.5)
  assert_true("colormap records one dispatch and does not run it", GPU.pending == 1, "pending = #{GPU.pending}")
  GPU::Image.write_png(out, ramp)
  assert_true("write_png waits for it", GPU.pending == 0, "pending = #{GPU.pending}")
  assert_true("colormap then write_png writes the viridis reference",
              read_file(out) == read_file("#{REFERENCE}/viridis_ramp.png"))
  File.delete(out)

  # ---- summary ----
  puts
  puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
  puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
end
