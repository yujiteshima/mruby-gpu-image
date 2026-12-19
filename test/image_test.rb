# mruby-gpu-image -- tests of GPU::Image: colormap, the PNG output, and
# gaussian_filter, zoom, correlate and convolve against SciPy's results.
#
# Run from the repository root, in an mruby built with this gem:
#
#   mruby test/image_test.rb
#   mruby test/image_test.rb --ndimage FILE   # SciPy's results from FILE instead of
#                                             # test/fixtures/ndimage.txt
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

# Any exception, so that one of the wrong kind that is not a StandardError,
# such as NoMemoryError, fails the test instead of ending the script.
def assert_raise(label, klass)
  begin
    yield
  rescue Exception => e
    if e.is_a?(klass)
      return ok(label)
    else
      return ng(label, "expected #{klass}, got #{e.class}: #{e.message}")
    end
  end
  ng(label, "expected #{klass}, but nothing was raised")
end

# Arrays from host values, in row-major order, and an array's elements the
# same way.
def sfloat(shape, values)
  shape.include?(0) ? GPU::SFloat.new(*shape) : GPU::SFloat.cast(values).reshape(*shape)
end

def uint8(shape, values)
  shape.include?(0) ? GPU::UInt8.new(*shape) : GPU::UInt8.cast(values).reshape(*shape)
end

def bytes(array)
  array.to_a.flatten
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

# 200x200 gray: rings around the top left corner. Its 40200 bytes of rows are
# more than deflate's window of 32768.
RINGS = []
200.times { |y| 200.times { |x| RINGS.push(((x * x + y * y) >> 5) & 255) } }

# 160x120 gray: columns of unlike values that change slowly down the picture.
WAVE = []
120.times { |y| 160.times { |x| WAVE.push((x * 37 + y * 2) & 255) } }

# 160x160 values 0..255 in rings around the middle, for viridis: a picture as
# a colormap makes them, of few colours that come again far away.
VIRIDIS_RINGS = []
160.times { |y| 160.times { |x| VIRIDIS_RINGS.push(((((x - 80) * (x - 80) + (y - 80) * (y - 80)) >> 5) & 255).to_f) } }

references = {
  "gray16"  => uint8([16, 16], GRAY16),
  "rgb16"   => uint8([16, 16, 3], RGB16),
  "noise32" => uint8([32, 32], NOISE32),
  "flat"    => uint8([64, 512], FLAT),
  "gray1"   => uint8([1, 1], [200]),
  "rgb1"    => uint8([1, 1, 3], [10, 20, 30]),
  # Each value sits in the middle of its table entry: x + 0.5 of 256 steps.
  "viridis_ramp" => GPU::Image.colormap(sfloat([16, 256], RAMP), :viridis,
                                        vmin: -0.5, vmax: 255.5),
  "rings"   => uint8([200, 200], RINGS),
  "wave"    => uint8([120, 160], WAVE),
  "viridis_rings" => GPU::Image.colormap(sfloat([160, 160], VIRIDIS_RINGS), :viridis,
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
  # ---- encode_png: pictures whose filter a sample of the rows could get wrong ----
  # Each must stay near the size that the encoder before gave it, which tried
  # five filters for every row (image 6539cbe). A filter taken from one band
  # of rows made the first of these 100 times larger.
  def rgb_rows(height, width)
    rows = []
    height.times do |y|
      row = []
      width.times { |x| row.concat(yield(x, y)) }
      rows.push(row)
    end
    GPU::UInt8.cast(rows).reshape(height, width, 3)
  end

  # A gradient with black rows across the middle: 1689 bytes before.
  bar = rgb_rows(256, 256) { |x, y| y >= 112 && y < 144 ? [0, 0, 0] : [x, y, 128] }
  bar_size = GPU::Image.encode_png(bar).size
  assert_true("a gradient with a black bar across it is not written unfiltered",
              bar_size <= 1689 * 11 / 10, "#{bar_size} bytes")
  # A smooth picture with a flat bar 48 rows high: 8272 bytes before, and
  # 461,444 with the filter None.
  smooth = rgb_rows(480, 640) do |x, y|
    (0...3).map { |k| (y - 240).abs < 24 ? 0 : (x * (k + 1) / 3 + y * y / 600 + k * 50) & 255 }
  end
  smooth_size = GPU::Image.encode_png(smooth).size
  assert_true("a smooth picture with a flat bar stays within one and a half times its size before",
              smooth_size <= 8272 * 3 / 2, "#{smooth_size} bytes")
  # Every row the same ramp: 155 bytes before. The first row has no row above.
  ramp_rows = rgb_rows(19, 118) { |x, y| (0...3).map { |k| (3 * x + 40 * k) & 255 } }
  ramp_size = GPU::Image.encode_png(ramp_rows).size
  assert_true("rows that are all the same ramp are written as before",
              ramp_size <= 155 * 11 / 10, "#{ramp_size} bytes")

  # 57 bytes of PNG around the zlib stream, which adds 11 to 32 rows of 33 bytes.
  assert_equal("noise is stored, not made larger", 57 + 11 + 32 * 33,
               GPU::Image.encode_png(references["noise32"]).size)

  # ---- write_png ----
  out_path = "#{HERE}/out_test.png"
  bytes = GPU::Image.write_png(out_path, references["rgb16"])
  written = read_file(out_path)
  assert_true("write_png writes the reference file", written == read_file("#{REFERENCE}/rgb16.png"))
  assert_equal("write_png returns the bytes written", written.size, bytes)
  GPU::Image.write_png(out_path, references["gray1"])
  assert_true("write_png replaces an existing file", read_file(out_path) == read_file("#{REFERENCE}/gray1.png"))
  File.delete(out_path)
  if File.exist?("/dev/null")
    assert_equal("write_png writes to a file that is not regular, and cuts nothing",
                 read_file("#{REFERENCE}/gray1.png").size, GPU::Image.write_png("/dev/null", references["gray1"]))
  end
  assert_raise("write_png into a missing directory raises",
               Object.const_defined?(:SystemCallError) ? SystemCallError : RuntimeError) do
    GPU::Image.write_png("#{HERE}/no-such-directory/out.png", references["gray1"])
  end

  # ---- write_png and encode_png: wrong arguments ----
  f22 = sfloat([2, 2], [0.0, 1.0, 2.0, 3.0])
  assert_raise("encode_png(float32) -> TypeError", TypeError) { GPU::Image.encode_png(f22) }
  assert_raise("encode_png(Array) -> TypeError", TypeError) { GPU::Image.encode_png([[1, 2], [3, 4]]) }
  assert_raise("encode_png(nil) -> TypeError", TypeError) { GPU::Image.encode_png(nil) }
  assert_raise("encode_png(1-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([4], [1, 2, 3, 4]))
  end
  assert_raise("encode_png([h, w, 4]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([1, 1, 4], [1, 2, 3, 4]))
  end
  assert_raise("encode_png([h, w, 1]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([2, 2, 1], [1, 2, 3, 4]))
  end
  assert_raise("encode_png(4-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([1, 1, 1, 3], [1, 2, 3]))
  end
  assert_raise("encode_png([0, w]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([0, 4], []))
  end
  assert_raise("encode_png([h, 0, 3]) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.encode_png(uint8([4, 0, 3], []))
  end
  assert_raise("a shape error is an ArgumentError", ArgumentError) do
    GPU::Image.encode_png(uint8([4], [1, 2, 3, 4]))
  end
  assert_raise("write_png(float32) -> TypeError", TypeError) { GPU::Image.write_png(out_path, f22) }
  assert_raise("write_png(path that is not a String) -> TypeError", TypeError) do
    GPU::Image.write_png(:out_path, references["gray1"])
  end
  assert_raise("write_png without an image -> ArgumentError", ArgumentError) { GPU::Image.write_png(out_path) }
  assert_true("a rejected write_png writes no file", !File.exist?(out_path))

  # ---- colormap: the result ----
  VIRIDIS_0   = [68, 1, 84]
  VIRIDIS_64  = [58, 82, 139]
  VIRIDIS_85  = [48, 103, 141]
  VIRIDIS_128 = [32, 144, 140]
  VIRIDIS_170 = [53, 183, 120]
  VIRIDIS_255 = [253, 231, 36]

  rgb = GPU::Image.colormap(f22)
  assert_true("colormap returns a GPU::UInt8", rgb.class == GPU::UInt8, rgb.class.to_s)
  assert_equal("colormap([h, w]) has the shape [h, w, 3]", [2, 2, 3], rgb.shape)
  # 0, 1, 2 and 3 between 0 and 3: entries 0, 85, 170 and 255.
  assert_equal("the default colormap is viridis, from the smallest value to the largest",
               VIRIDIS_0 + VIRIDIS_85 + VIRIDIS_170 + VIRIDIS_255, bytes(rgb))
  assert_equal("colormaps lists the names", [:gray, :viridis, :magma, :inferno, :plasma],
               GPU::Image.colormaps)

  # ---- colormap: values at known points ----
  points = sfloat([1, 8], [0.0, 0.25, 0.5, 1.0, -3.0, 7.0, 0.999, 0.004])
  assert_equal("gray, vmin 0 and vmax 1: entry floor(256 t), and vmax is the last entry",
               [0, 64, 128, 255, 0, 255, 255, 1].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(points, :gray, vmin: 0, vmax: 1)))
  assert_equal("viridis, vmin 0 and vmax 1",
               VIRIDIS_0 + VIRIDIS_64 + VIRIDIS_128 + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_255 +
               VIRIDIS_255 + [68, 2, 85],
               bytes(GPU::Image.colormap(points, :viridis, vmin: 0.0, vmax: 1.0)))
  ends = sfloat([1, 2], [0.0, 1.0])
  assert_equal("magma's ends", [0, 0, 3, 251, 252, 191],
               bytes(GPU::Image.colormap(ends, :magma)))
  assert_equal("inferno's ends", [0, 0, 3, 252, 254, 164],
               bytes(GPU::Image.colormap(ends, :inferno)))
  assert_equal("plasma's ends", [12, 7, 134, 239, 248, 33],
               bytes(GPU::Image.colormap(ends, :plasma)))
  assert_equal("the name may be a String", [0, 0, 3, 251, 252, 191],
               bytes(GPU::Image.colormap(ends, "magma")))
  assert_equal("a name of nil is the default", VIRIDIS_0 + VIRIDIS_255,
               bytes(GPU::Image.colormap(ends, nil)))

  # ---- colormap: vmin and vmax ----
  data = sfloat([2, 2], [10.0, 20.0, 30.0, 50.0])
  assert_equal("no limits: the smallest and the largest value",
               [0, 64, 128, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(data, :gray)))
  assert_equal("vmin: nil and vmax: nil are the same",
               bytes(GPU::Image.colormap(data, :gray)),
               bytes(GPU::Image.colormap(data, :gray, vmin: nil, vmax: nil)))
  assert_equal("only vmin: vmax is the largest value",
               [0, 0, 85, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(data, :gray, vmin: 20)))
  assert_equal("only vmax: vmin is the smallest value",
               [0, 128, 255, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(data, :gray, vmax: 30)))
  assert_equal("vmin == vmax: every value gets the first entry",
               VIRIDIS_0 * 4,
               bytes(GPU::Image.colormap(data, :viridis, vmin: 20, vmax: 20)))
  same = sfloat([1, 3], [5.0, 5.0, 5.0])
  assert_equal("no limits and one value everywhere: the first entry", VIRIDIS_0 * 3,
               bytes(GPU::Image.colormap(same)))

  # ---- colormap: NaN and infinity ----
  nan = 0.0 / 0.0
  inf = 1.0 / 0.0
  odd = sfloat([1, 5], [nan, inf, -inf, 2.0, 4.0])
  assert_equal("NaN is black, +inf the last entry, -inf the first",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_0 + VIRIDIS_255,
               bytes(GPU::Image.colormap(odd, :viridis, vmin: 2, vmax: 4)))
  assert_equal("the limits taken from the data skip NaN and infinity",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0 + VIRIDIS_0 + VIRIDIS_255,
               bytes(GPU::Image.colormap(odd)))
  assert_equal("NaN is black in gray too", [0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 255],
               bytes(GPU::Image.colormap(odd, :gray)))
  none = sfloat([1, 3], [nan, inf, -inf])
  assert_equal("no finite value at all: the limits are 0 and 1",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0,
               bytes(GPU::Image.colormap(none)))

  # ---- colormap: limits no float32 can hold, and ranges at the ends of float32 ----
  quarter = sfloat([1, 4], [0.0, 0.25, 0.5, 1.0])
  assert_raise("vmin beyond float32 -> ArgumentError", ArgumentError) { GPU::Image.colormap(quarter, :gray, vmin: -1.0e39, vmax: 1) }
  assert_raise("vmax beyond float32 -> ArgumentError", ArgumentError) { GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 1.0e39) }
  assert_equal("a range smaller than any float32: above vmin is the last entry",
               [0, 255, 255, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 1.0e-50)))
  wide = sfloat([1, 5], [-3.0e38, -1.0e38, 0.0, 1.0e38, 3.0e38])
  assert_equal("values more than the largest float32 apart, limits from the data",
               [0, 85, 128, 255, 255].flat_map { |v| [v, v, v] }, bytes(GPU::Image.colormap(wide, :gray)))
  assert_equal("and with the same limits given",
               [0, 85, 128, 255, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(wide, :gray, vmin: -3.0e38, vmax: 3.0e38)))

  # ---- colormap: values on and next to the boundaries between entries ----
  # 0.1 to 0.7 is a range that is not a power of two. The entries are what
  # matplotlib gives; the device does not compute them, it only compares.
  edges = sfloat([1, 6], [0.1, 0.10234375, 0.24765626, 0.4, 0.69765627, 0.7])
  assert_equal("values at boundaries of [0.1, 0.7] get matplotlib's entries",
               [0, 1, 63, 128, 255, 255].flat_map { |v| [v, v, v] },
               bytes(GPU::Image.colormap(edges, :gray, vmin: 0.1, vmax: 0.7)))

  # ---- colormap: nothing to take a limit from ----
  assert_equal("an empty array with only vmin", [0, 5, 3], GPU::Image.colormap(sfloat([0, 5], []), vmin: 0.5).shape)
  assert_equal("an empty array with vmin above 1", [0, 5, 3], GPU::Image.colormap(sfloat([0, 5], []), vmin: 5).shape)
  assert_equal("an empty array with vmax below 0", [0, 5, 3], GPU::Image.colormap(sfloat([0, 5], []), vmax: -1).shape)
  assert_equal("no finite value and vmin: 0.5: the limits are 0.5 and 1",
               [0, 0, 0] + VIRIDIS_255 + VIRIDIS_0, bytes(GPU::Image.colormap(none, vmin: 0.5)))
  assert_equal("no finite value and vmin: 2: the limits are both 2, so everything is the first entry",
               VIRIDIS_0 * 3, bytes(GPU::Image.colormap(none, vmin: 2)))

  # ---- colormap: vmin == vmax, as matplotlib ----
  assert_equal("vmin == vmax: NaN and infinity get the first entry too", VIRIDIS_0 * 4,
               bytes(GPU::Image.colormap(sfloat([1, 4], [nan, inf, -inf, 3.0]), :viridis, vmin: 3, vmax: 3)))

  # ---- colormap: the table follows the limits and the colormap ----
  # One table is kept between calls; these calls change what it is for, with
  # dispatches that use the earlier tables still waiting.
  GPU.sync
  kept = [GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 1),
          GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 2),
          GPU::Image.colormap(quarter, :magma, vmin: 0, vmax: 2),
          GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 1),
          GPU::Image.colormap(quarter, :gray, vmin: 0, vmax: 1)]
  assert_true("five colormaps wait, none has run", GPU.pending == 5, "pending = #{GPU.pending}")
  assert_equal("each result has its own limits and colormap",
               [[0, 64, 128, 255], [0, 32, 64, 128], [0, 28, 80, 182], [0, 64, 128, 255], [0, 64, 128, 255]],
               kept.map { |rgb| rgb[0, true, 0].to_a })   # the red channel

  # ---- colormap: every pixel count, across the output's 32-bit words ----
  # Pixel i gets entry 0, 128 or 255 by i % 3, so a byte in the wrong place shows.
  three = [VIRIDIS_0, VIRIDIS_128, VIRIDIS_255]
  bad = []
  (1..17).each do |n|
    values = (0...n).map { |i| [0.0, 0.5, 1.0][i % 3] }
    got = bytes(GPU::Image.colormap(sfloat([1, n], values), :viridis, vmin: 0, vmax: 1))
    bad.push(n) unless got == (0...n).flat_map { |i| three[i % 3] }
  end
  assert_equal("1 to 17 pixels: three bytes each, in order", [], bad)

  # More than one workgroup, and a pixel count that is not a multiple of 4.
  h = 37
  w = 41
  values = (0...h * w).map { |i| (i * 7 % 256).to_f }
  got = bytes(GPU::Image.colormap(sfloat([h, w], values), :gray, vmin: -0.5, vmax: 255.5))
  assert_equal("37x41 gray: every byte", (0...h * w).flat_map { |i| [i * 7 % 256] * 3 }, got)

  empty = GPU::Image.colormap(sfloat([0, 5], []))
  assert_equal("colormap([0, 5]) has the shape [0, 5, 3]", [0, 5, 3], empty.shape)
  assert_equal("and no bytes", [], bytes(empty))

  # ---- colormap: limits that the GPU finds ----
  # Without vmin: and vmax: the GPU finds the smallest and the largest finite
  # value and makes the table from them (shader/limits.comp,
  # shader/limits_table.comp), and the host reads nothing. The bytes must be
  # the ones the host's table gives for the same limits. Gray shows the entry
  # of every value, and viridis tells NaN from the first entry.
  same_as_host = lambda do |a|
    lo = nil
    hi = nil
    a.to_a.each do |row|   # the float32 values
      row.each do |x|
        next unless x.finite?
        lo = x if lo.nil? || x < lo
        hi = x if hi.nil? || x > hi
      end
    end
    lo, hi = 0.0, 1.0 if lo.nil?
    [:gray, :viridis].all? do |name|
      GPU::Image.colormap(a, name).to_a == GPU::Image.colormap(a, name, vmin: lo, vmax: hi).to_a
    end
  end

  # For each pair of limits: the limits, and seven values on and next to each
  # of the 255 boundaries between entries, where a table that is one float
  # off shows.
  limit_pairs = [[0.0, 1.0], [0.0, 255.0], [-1.0, 1.0], [0.1, 0.7], [-5.5, 1.0e10],
                 [1.0, 1.0000001], [16777215.0, 16777216.0], [-3.0e38, 3.0e38],
                 [3.0e38, 3.4e38], [1.0e-40, 3.0e-40], [-1.0e-45, 1.0e-45], [1.0e-45, 1.0],
                 [-0.0, 2.0e-38], [-1024.0, -1023.0], [0.3, 123456.7],
                 # Here the float64 rounding of the division decides a threshold
                 # (tools/check_thresholds.c, `rounding`).
                 [-11785831.0, 4608322741207040.0], [-1821692.0, 6319884925403136.0]]
  bad = []
  limit_pairs.each do |lo, hi|
    values = [lo, hi]
    (1..255).each do |e|
      x = lo + (hi - lo) * e / 256.0
      (-3..3).each { |k| values.push(x * (1.0 + k * 1.1920929e-07)) }
    end
    bad.push([lo, hi]) unless same_as_host.call(sfloat([1, values.size], values))
  end
  assert_equal("limits from the GPU: the host's table, on and next to every boundary", [], bad)

  odd_arrays = {
    "one value"                    => [5.0],
    "-0 and +0 are one limit"      => [-0.0, 0.0, nan, inf],
    "+0 and -0 are one limit"      => [0.0, -0.0, 1.0],
    "NaN and infinity are skipped" => [nan, inf, -inf, 2.0, 4.0, 3.0],
    "no finite value"              => [nan, inf, -inf],
    "only NaN"                     => [nan, nan],
    "the ends of float32"          => [-3.4028234e38, 0.0, 3.4028234e38, 1.0e38],
    "subnormals"                   => [1.0e-45, 3.0e-45, 2.0e-45, -1.0e-45],
  }
  bad = odd_arrays.keys.reject { |label| same_as_host.call(sfloat([1, odd_arrays[label].size], odd_arrays[label])) }
  assert_equal("limits from the GPU: zeros, NaN, infinity, the ends of float32", [], bad)
  assert_equal("-0 and +0 only: every value gets the first entry, NaN too", VIRIDIS_0 * 3,
               bytes(GPU::Image.colormap(sfloat([1, 3], [-0.0, 0.0, nan]))))

  # One, two and three dispatches of the reduction (1024 elements each), with
  # the smallest and the largest value at either end and in the middle.
  bad = []
  [[1, 1024], [1, 1025], [37, 41], [1025, 1024]].each do |h, w|
    ramp = GPU::SFloat.new(h, w).seq
    centered = ramp - (h * w / 2).to_f
    [ramp, ramp * -1.0, centered * centered, centered * centered * -1.0].each_with_index do |a, i|
      bad.push([h, w, i]) unless same_as_host.call(a)
    end
  end
  assert_equal("limits from the GPU: 1024 to 1049600 values", [], bad)

  # The buffers of the reduction and the table are kept between calls and
  # written again by each call, with the earlier calls' dispatches waiting.
  first  = sfloat([1, 4], [0.0, 1.0, 2.0, 4.0])
  second = sfloat([1, 4], [10.0, 20.0, 30.0, 50.0])
  third  = sfloat([2, 1100], (0...2200).map { |i| i.to_f })
  GPU.sync
  kept = [GPU::Image.colormap(first, :gray), GPU::Image.colormap(second, :gray),
          GPU::Image.colormap(third, :gray), GPU::Image.colormap(first, :magma),
          GPU::Image.colormap(second, :gray)]
  assert_true("five colormaps with limits from the GPU wait, none has run",
              GPU.pending == 3 + 3 + 4 + 3 + 3, "pending = #{GPU.pending}")
  assert_equal("each result has its own limits and colormap",
               [GPU::Image.colormap(first, :gray, vmin: 0, vmax: 4).to_a,
                GPU::Image.colormap(second, :gray, vmin: 10, vmax: 50).to_a,
                GPU::Image.colormap(third, :gray, vmin: 0, vmax: 2199).to_a,
                GPU::Image.colormap(first, :magma, vmin: 0, vmax: 4).to_a,
                GPU::Image.colormap(second, :gray, vmin: 10, vmax: 50).to_a],
               kept.map { |rgb| rgb.to_a })

  # With every dispatch run at once, each still reads what the one before wrote.
  GPU.sync_mode = :eager
  eager = GPU::Image.colormap(third, :gray)
  GPU.sync_mode = :deferred
  assert_true("limits from the GPU with GPU.sync_mode = :eager",
              eager.to_a == GPU::Image.colormap(third, :gray, vmin: 0, vmax: 2199).to_a)

  # An image too large for the colormap's one dispatch raises before anything
  # is recorded. Only where the device's limit is small enough to reach: on
  # the Raspberry Pi 5 and on lavapipe it is 16,776,960 pixels.
  most = GPU.info[:max_workgroups] * 256
  if most < 4096 * 4096
    huge = GPU::SFloat.new(most / 4096 + 1, 4096)
    GPU.sync
    assert_raise("colormap of more pixels than one dispatch covers -> ArgumentError", ArgumentError) do
      GPU::Image.colormap(huge)
    end
    assert_equal("and nothing is left in the batch", 0, GPU.pending)
    huge = nil
  else
    puts "(not run: this device covers #{most} pixels in one dispatch)"
  end

  # Nothing is read back: the colormap goes into the batch of the dispatches
  # that make its values. Only a limit that was given makes the host read.
  field = GPU::SFloat.new(48, 64).seq
  GPU::Image.colormap(field)   # the pipelines and the table exist from here
  GPU.sync
  prof = GPU.profile { GPU::Image.colormap(field * 2.0) }
  assert_equal("colormap without limits: one batch, which the end of the profile runs",
               [:profile], prof.waits.map { |w| w[:reason] })
  assert_equal("colormap without limits: no transfer to the host", 0, prof.transfers.size)
  assert_equal("colormap without limits: the values, the reduction, the table and the colors",
               ["colormap_limits", "colormap_limits", "colormap_table", "colormap"],
               prof.dispatches.map { |d| d[:label] }[1, 4])
  assert_equal("all of them in that one batch", 5, prof.waits[0][:dispatches])
  prof = GPU.profile { GPU::Image.colormap(field * 2.0, vmin: 0) }
  assert_equal("colormap with one limit reads the values: two batches",
               [:buffer, :profile], prof.waits.map { |w| w[:reason] })

  # ---- colormap: wrong arguments ----
  assert_raise("colormap(uint8) -> TypeError", TypeError) { GPU::Image.colormap(references["gray16"]) }
  assert_raise("colormap(Array) -> TypeError", TypeError) { GPU::Image.colormap([[1.0]]) }
  assert_raise("colormap(1-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.colormap(sfloat([4], [1.0, 2.0, 3.0, 4.0]))
  end
  assert_raise("colormap(3-D) -> GPU::ShapeError", GPU::ShapeError) do
    GPU::Image.colormap(sfloat([1, 2, 2], [1.0, 2.0, 3.0, 4.0]))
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
  ramp_values = sfloat([16, 256], RAMP)
  GPU.sync
  ramp = GPU::Image.colormap(ramp_values, :viridis, vmin: -0.5, vmax: 255.5)
  assert_true("colormap records one dispatch and does not run it", GPU.pending == 1, "pending = #{GPU.pending}")
  GPU::Image.write_png(out_path, ramp)
  assert_true("write_png waits for it", GPU.pending == 0, "pending = #{GPU.pending}")
  assert_true("colormap then write_png writes the viridis reference",
              read_file(out_path) == read_file("#{REFERENCE}/viridis_ramp.png"))
  File.delete(out_path)

  # ---- with mruby-gpu-narray's own arrays ----
  nested = GPU::Image.colormap(GPU::SFloat[[0, 1], [2, 3]])
  assert_equal("colormap of GPU::SFloat[[..], [..]]", [[VIRIDIS_0, VIRIDIS_85], [VIRIDIS_170, VIRIDIS_255]],
               nested.to_a)
  assert_equal("the result is a full array: sum", (VIRIDIS_0 + VIRIDIS_85 + VIRIDIS_170 + VIRIDIS_255).sum,
               nested.sum)

  # A computed array is colormapped without coming to the host.
  GPU.sync
  doubled = GPU::SFloat.new(4, 4).seq * 2
  shades = GPU::Image.colormap(doubled, :gray, vmin: 0, vmax: 32)
  assert_true("colormap of a computed array: both dispatches wait", GPU.pending == 2, "pending = #{GPU.pending}")
  assert_equal("and give 0, 16, 32, ... as gray", (0...16).flat_map { |i| [i * 16] * 3 }, bytes(shades))

  # Broadcasting makes a [256, 256] grid, the size of Example 1's frames.
  f = GPU::SFloat.new(256).seq
  grid = f.reshape(1, 256) + f.reshape(256, 1)
  grid_rgb = GPU::Image.colormap(grid, :gray, vmin: -1, vmax: 511)
  assert_equal("colormap of a broadcast [256, 256] grid", [256, 256, 3], grid_rgb.shape)
  assert_equal("its corners and its middle", [[0, 0, 0], [128, 128, 128], [128, 128, 128], [255, 255, 255], [64, 64, 64]],
               [grid_rgb[0, 0, true], grid_rgb[0, 255, true], grid_rgb[255, 0, true], grid_rgb[255, 255, true],
                grid_rgb[64, 64, true]].map { |px| px.to_a })
  assert_true("a 256x256 RGB PNG is written", GPU::Image.write_png(out_path, grid_rgb) > 100)
  File.delete(out_path)

  # A crop: slicing before the colormap and after it give the same pixels.
  crop_first = GPU::Image.colormap(grid[100...104, 50...58], :viridis, vmin: 0, vmax: 510)
  crop_last = GPU::Image.colormap(grid, :viridis, vmin: 0, vmax: 510)[100...104, 50...58, true]
  assert_equal("slice then colormap has the shape [4, 8, 3]", [4, 8, 3], crop_first.shape)
  assert_equal("slice then colormap == colormap then slice", crop_last.to_a, crop_first.to_a)
  assert_true("a slice of an RGB image is written as a PNG",
              GPU::Image.encode_png(crop_last) == GPU::Image.encode_png(crop_first))

  # uint8 -> float32 -> gray colormap -> one channel is the image again.
  gray16 = references["gray16"]
  back = GPU::Image.colormap(GPU::SFloat.cast(gray16), :gray, vmin: -0.5, vmax: 255.5)
  assert_equal("cast to float32, gray colormap, one channel: the uint8 image again",
               gray16.to_a, back[true, true, 1].to_a)
  assert_true("and the channel is written as the gray reference",
              GPU::Image.encode_png(back[true, true, 2]) == read_file("#{REFERENCE}/gray16.png"))
  assert_true("a [256] array reshaped to [16, 16] is written as the gray reference",
              GPU::Image.encode_png(GPU::UInt8.new(256).seq.reshape(16, 16)) == read_file("#{REFERENCE}/gray16.png"))

  # The other dtypes are not taken.
  assert_raise("colormap(int32) -> TypeError", TypeError) { GPU::Image.colormap(GPU::Int32.zeros(2, 2)) }
  assert_raise("colormap(uint16) -> TypeError", TypeError) { GPU::Image.colormap(GPU::UInt16.zeros(2, 2)) }
  # A complex array is a float32 buffer with one more dimension, [n, 2] or
  # [h, w, 2], so it is told apart by its class.
  spectrum = GPU::SFloat.new(8).seq.rfft
  assert_raise("colormap(the complex result of rfft) -> TypeError", TypeError) { GPU::Image.colormap(spectrum) }
  spectrum2 = GPU::SFloat.new(4, 4).seq.fft2
  assert_raise("colormap(the complex result of fft2) -> TypeError", TypeError) { GPU::Image.colormap(spectrum2) }
  begin
    GPU::Image.colormap(spectrum2)
  rescue TypeError => e
    assert_true("the message points to .real and .magnitude",
                e.message.include?(".real") && e.message.include?(".magnitude"), e.message)
  end
  assert_true("a complex array has no colormap method", !spectrum2.respond_to?(:colormap))
  assert_equal("colormap of the real part of fft2's result", [4, 4, 3], spectrum2.real.colormap.shape)
  assert_equal("fft2, ifft2, real, colormap: the image again",
               GPU::Image.colormap(GPU::SFloat.new(4, 4).seq, :gray, vmin: -0.5, vmax: 15.5).to_a,
               GPU::SFloat.new(4, 4).seq.fft2.ifft2.real.colormap(:gray, vmin: -0.5, vmax: 15.5).to_a)
  assert_raise("encode_png(a complex array) -> TypeError", TypeError) { GPU::Image.encode_png(spectrum2) }
  assert_raise("encode_png(uint16) -> TypeError", TypeError) { GPU::Image.encode_png(GPU::UInt16.zeros(2, 2)) }
  assert_raise("encode_png(int32) -> TypeError", TypeError) { GPU::Image.encode_png(GPU::Int32.zeros(2, 2, 3)) }

  # ---- the methods on the arrays ----
  # An SFloat [256, 256] made on the host: a bump in the middle.
  out_values = []
  256.times { |y| 256.times { |x| out_values.push(1.0 / (1.0 + ((x - 128) * (x - 128) + (y - 128) * (y - 128)) / 400.0)) } }
  out = GPU::SFloat.cast(out_values).reshape(256, 256)
  Dir.chdir(HERE) do
    bytes_written = out.colormap.write_png("lowpass.png")
    assert_true('out.colormap.write_png("lowpass.png") writes what the functions write',
                read_file("lowpass.png") == GPU::Image.encode_png(GPU::Image.colormap(out)))
    assert_equal("and returns the bytes written", File.size("lowpass.png"), bytes_written)
    File.delete("lowpass.png")
  end
  picture = out.colormap
  assert_true("SFloat#colormap returns a GPU::UInt8", picture.class == GPU::UInt8, picture.class.to_s)
  assert_equal("of the shape [256, 256, 3]", [256, 256, 3], picture.shape)
  assert_equal("the middle is viridis's last color and a corner its first",
               [VIRIDIS_255, VIRIDIS_0], [picture[128, 128, true].to_a, picture[0, 0, true].to_a])
  assert_equal("SFloat#colormap(name, vmin:, vmax:) is GPU::Image.colormap",
               GPU::Image.colormap(out, :magma, vmin: 0.25, vmax: 0.75).to_a,
               out.colormap(:magma, vmin: 0.25, vmax: 0.75).to_a)
  assert_equal("SFloat#colormap(vmax:) keeps the default colormap",
               GPU::Image.colormap(out, :viridis, vmax: 0.5).to_a, out.colormap(vmax: 0.5).to_a)
  assert_true("UInt8#encode_png is GPU::Image.encode_png",
              picture.encode_png == GPU::Image.encode_png(picture))
  assert_true("UInt8#encode_png of a gray image is the reference",
              references["gray16"].encode_png == read_file("#{REFERENCE}/gray16.png"))
  assert_raise("SFloat#colormap on one dimension -> GPU::ShapeError", GPU::ShapeError) do
    GPU::SFloat.new(4).seq.colormap
  end
  assert_raise("SFloat#colormap with an unknown name -> ArgumentError", ArgumentError) { out.colormap(:jet) }
  assert_raise("SFloat#colormap with vmin > vmax -> ArgumentError", ArgumentError) { out.colormap(vmin: 1, vmax: 0) }
  assert_raise("UInt8#write_png on one dimension -> GPU::ShapeError", GPU::ShapeError) do
    GPU::UInt8.new(4).seq.write_png(out_path)
  end
  assert_raise("UInt8#encode_png on [h, w, 4] -> GPU::ShapeError", GPU::ShapeError) do
    GPU::UInt8.zeros(2, 2, 4).encode_png
  end
  assert_true("only float32 arrays have colormap",
              !GPU::UInt8.zeros(2, 2).respond_to?(:colormap) && !GPU::Int32.zeros(2, 2).respond_to?(:colormap))
  assert_true("only uint8 arrays have write_png and encode_png",
              !out.respond_to?(:write_png) && !out.respond_to?(:encode_png) &&
              !GPU::UInt16.zeros(2, 2).respond_to?(:write_png))

  # ---- gaussian_filter, zoom, correlate and convolve against SciPy ----
  #
  # test/fixtures/ndimage.txt holds SciPy's results; tools/ndimage_fixtures.py
  # made it and says what its lines mean. `--ndimage FILE` reads another file
  # that the tool made, such as its random cases:
  #
  #   python3 tools/ndimage_fixtures.py --random 400 /tmp/ndimage.txt
  #   mruby test/image_test.rb --ndimage /tmp/ndimage.txt
  def ndimage_value(i, seed)
    ((i * 7919 + seed * 104729) % 4093 - 2046) / 128.0
  end

  def ndimage_float(s)
    return 0.0 / 0.0 if s == "nan"
    return 1.0 / 0.0 if s == "inf"
    return -1.0 / 0.0 if s == "-inf"
    s.to_f
  end

  # One value for both axes when they are the same, as most callers write it.
  def ndimage_pair(a, b)
    a == b ? a : [a, b]
  end

  def ndimage_call(image, w)
    if w[0] == "gaussian_filter"
      radius = w[9, 2].map { |s| s == "-" ? nil : s.to_i }
      GPU::Image.gaussian_filter(image, ndimage_pair(w[1].to_f, w[2].to_f),
                                 order: ndimage_pair(w[3].to_i, w[4].to_i),
                                 mode: ndimage_pair(w[5].to_sym, w[6].to_sym),
                                 cval: w[7].to_f, truncate: w[8].to_f,
                                 radius: ndimage_pair(radius[0], radius[1]))
    elsif w[0] == "zoom"
      GPU::Image.zoom(image, ndimage_pair(w[1].to_f, w[2].to_f), order: w[3].to_i,
                      mode: w[4].to_sym, cval: w[5].to_f, grid_mode: w[6] == "1")
    else
      kh = w[1].to_i
      kw = w[2].to_i
      values = w[8, kh * kw].map { |s| ndimage_float(s) }
      weights = w[7] == "gpu" ? sfloat([kh, kw], values) : Array.new(kh) { |y| values[y * kw, kw] }
      origin = ndimage_pair(w[3].to_i, w[4].to_i)
      if w[0] == "convolve"
        GPU::Image.convolve(image, weights, mode: w[5].to_sym, cval: w[6].to_f, origin: origin)
      else
        GPU::Image.correlate(image, weights, mode: w[5].to_sym, cval: w[6].to_f, origin: origin)
      end
    end
  end

  # NaN where SciPy has NaN, the same infinity, and a finite value within
  # the tolerance. With `zero_sign` (zoom with order 0, whose values are
  # SciPy's bit for bit) the sign of a zero is SciPy's too; elsewhere
  # README.md ("Tolerance") does not promise it, even when the tolerance is
  # 0. The file's decimals carry 9 digits: 1e-8 of the value is the text's
  # rounding, not a difference.
  def ndimage_check(label, got, shape, tol, want, zero_sign)
    return ng(label, "shape #{got.shape.inspect}, SciPy's is #{shape.inspect}") if got.shape != shape
    values = got.to_a.flatten
    worst = 0.0
    bad = nil
    values.each_with_index do |g, i|
      e = want[i]
      if e.nan?
        bad = i unless g.nan?
      elsif e.infinite?
        bad = i unless g == e
      elsif g.nan? || g.infinite?
        bad = i
      else
        d = (g - e).abs
        worst = d if d > worst
        bad = i if d > tol + 1e-8 * e.abs
        bad = i if zero_sign && e == 0.0 && 1.0 / g != 1.0 / e
      end
      break if bad
    end
    if bad
      ng(label, "element #{bad} is #{values[bad]}, SciPy's is #{want[bad]} (tolerance #{tol})")
    else
      ok("#{label}: largest difference #{worst}, tolerance #{tol}")
    end
  end

  ndimage_file = "#{HERE}/fixtures/ndimage.txt"
  ARGV.each_with_index { |arg, i| ndimage_file = ARGV[i + 1] if arg == "--ndimage" }
  ndimage_lines = read_file(ndimage_file).split("\n")
  assert_equal("#{ndimage_file} is a file of tools/ndimage_fixtures.py", "ndimage-fixtures 1", ndimage_lines[0])
  ndimage_cases = 0
  ndimage_lines.each_with_index do |line, n|
    next unless line.start_with?("input ")
    input = line.split(" ")
    call = ndimage_lines[n + 1].split(" ")
    expect = ndimage_lines[n + 2].split(" ")
    h = input[1].to_i
    w = input[2].to_i
    values = Array.new(h * w) { |i| ndimage_value(i, input[3].to_i) }
    if input[4] != "-"
      input[4].split(",").each do |item|
        at, kind = item.split(":")
        values[at.to_i] = ndimage_float(kind)
      end
    end
    text = call.join(" ")
    text = text[0, 72] + "..." if text.size > 75
    label = "#{text} on [#{h}, #{w}]"
    begin
      got = ndimage_call(sfloat([h, w], values), call)
      ndimage_check(label, got, [expect[1].to_i, expect[2].to_i], expect[3].to_f,
                    expect[4..-1].map { |s| ndimage_float(s) }, call[0] == "zoom" && call[3] == "0")
    rescue => e
      ng(label, "#{e.class}: #{e.message}")
    end
    ndimage_cases += 1
  end
  assert_true("#{ndimage_cases} cases of SciPy's", ndimage_cases > 0)

  # ---- gaussian_filter, zoom, correlate and convolve: the batch ----
  # Nothing is read back, and a second call with the same arguments uploads
  # nothing: its weights or its table are kept on the GPU.
  field = GPU::SFloat.new(48, 70).seq
  k33 = [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]
  GPU::Image.gaussian_filter(field, 2.0)
  GPU::Image.zoom(field, 0.5, order: 1)
  GPU::Image.correlate(field, k33)
  GPU.sync
  prof = GPU.profile { GPU::Image.gaussian_filter(field, 2.0) }
  assert_equal("gaussian_filter: one dispatch for each axis", ["gaussian_axis0", "gaussian_axis1"],
               prof.dispatches.map { |d| d[:label] })
  assert_equal("gaussian_filter: no wait but the end of the profile", [:profile], prof.waits.map { |w| w[:reason] })
  assert_equal("gaussian_filter again: nothing uploaded", 0, prof.transfers.size)
  prof = GPU.profile { GPU::Image.gaussian_filter(field, [0, 2.0]) }
  assert_equal("gaussian_filter with sigma 0 on axis 0: one dispatch", ["gaussian_axis1"], prof.dispatches.map { |d| d[:label] })
  prof = GPU.profile { GPU::Image.gaussian_filter(field, 0) }
  assert_equal("gaussian_filter with sigma 0: a copy", ["gaussian_copy"], prof.dispatches.map { |d| d[:label] })
  prof = GPU.profile { GPU::Image.zoom(field, 0.5, order: 1) }
  assert_equal("zoom: one dispatch, no wait but the profile's, nothing uploaded",
               [["zoom"], [:profile], 0], [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.correlate(field, k33) }
  assert_equal("correlate: one dispatch, no wait but the profile's, nothing uploaded",
               [["correlate"], [:profile], 0], [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  kernel = GPU::SFloat.cast(k33)
  GPU.sync
  prof = GPU.profile { GPU::Image.convolve(field, kernel) }
  assert_equal("convolve with a GPU::SFloat kernel: it is read where it is",
               [["convolve"], [:profile], 0], [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  k55 = Array.new(5) { |y| Array.new(5) { |x| 1.0 / (1 + (y - 2) * (y - 2) + (x - 2) * (x - 2)) } }
  k55_gpu = GPU::SFloat.cast(k55)
  GPU.sync
  prof = GPU.profile { GPU::Image.convolve(field, k55_gpu) }
  assert_equal("convolve 5x5 with a GPU::SFloat kernel: one dispatch, no wait, no upload",
               [["convolve"], [:profile], 0], [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])

  # ---- 2-D filters across interior and edge workgroups (width > 192) ----
  # Exercises SPLIT_CONSTANT (unrolled interior + row-looped edges), the
  # division-free row loop for 2-D GPU::SFloat kernels (> 9 taps) and > 64-tap
  # kernels, KW > 5 chunking, and GENERAL fold on a 2-D kernel larger than the
  # image.
  def ref_filter_2d(img, h, w, weights, kh, kw, convolve, mode, cval)
    oy = kh / 2 + (convolve && kh.even? ? -1 : 0)
    ox = kw / 2 + (convolve && kw.even? ? -1 : 0)
    out = Array.new(h * w, 0.0)
    h.times do |y|
      w.times do |x|
        sum = 0.0
        kh.times do |ky|
          kw.times do |kx|
            wi = convolve ? (kh * kw - 1 - (ky * kw + kx)) : (ky * kw + kx)
            wt = weights[wi]
            next if wt.nan? || wt.abs <= 2.220446049250313e-16
            sy = y + ky - oy
            sx = x + kx - ox
            if mode == :constant
              if sy < 0 || sy >= h || sx < 0 || sx >= w
                v = cval
              else
                v = img[sy * w + sx]
              end
            else # :reflect
              sy = sy < 0 ? -1 - sy : sy
              sy = sy % (2 * h)
              sy = 2 * h - 1 - sy if sy >= h
              sx = sx < 0 ? -1 - sx : sx
              sx = sx % (2 * w)
              sx = 2 * w - 1 - sx if sx >= w
              v = img[sy * w + sx]
            end
            sum += wt * v
          end
        end
        sum = 0.0 if sum == 0.0
        out[y * w + x] = sum
      end
    end
    out
  end

  def filter_tol(weights, img, cval, mode)
    used_w = weights.select { |wt| !wt.nan? && wt.abs > 2.220446049250313e-16 }
    wsum = used_w.map(&:abs).sum
    m = img.reject(&:nan?).map(&:abs).max || 0.0
    m = [m, cval.abs].max if mode == :constant && !cval.nan?
    (used_w.size + 2) * (2.0 ** -24) * wsum * m
  end

  wh = 16
  ww = 200
  wvals = Array.new(wh * ww) { |i| ((i * 7919) % 257 - 128) / 32.0 }
  # Put a NaN in both an edge workgroup (col 1) and an interior workgroup (col 100)
  # to confirm skipped weights (0.0, 2^-52, NaN) never leak NaN on either path.
  wvals[0 * ww + 1] = 0.0 / 0.0
  wvals[7 * ww + 100] = 0.0 / 0.0
  wimg = sfloat([wh, ww], wvals)

  k3_skip = [[0.0, 1.0, 0.0], [1.0, -4.0, 2.0 ** -52], [0.0 / 0.0, 1.0, 0.0]]
  k5_skip = Array.new(5) do |y|
    Array.new(5) do |x|
      if (y == 0 && x == 0) || (y == 2 && x == 4)
        0.0
      elsif y == 4 && x == 0
        2.0 ** -52
      elsif y == 0 && x == 4
        0.0 / 0.0
      else
        1.0 / (1 + (y - 2) * (y - 2) + (x - 2) * (x - 2))
      end
    end
  end
  k5_skip_gpu = sfloat([5, 5], k5_skip.flatten)
  k37 = Array.new(3) { |y| Array.new(7) { |x| ((y * 7 + x) % 5 - 2) * 0.25 } }
  k99 = Array.new(9) { |y| Array.new(9) { |x| (((y * 9 + x) * 13) % 7 - 3) * 0.125 } }
  k99_gpu = sfloat([9, 9], k99.flatten)

  [
    ["correlate 3x3 constant (Array, wide)", false, k3_skip, k3_skip, :constant, 2.5,
     GPU::Image.correlate(wimg, k3_skip, mode: :constant, cval: 2.5)],
    ["convolve 5x5 constant (Array, wide)", true, k5_skip, k5_skip, :constant, -1.5,
     GPU::Image.convolve(wimg, k5_skip, mode: :constant, cval: -1.5)],
    ["convolve 5x5 reflect (GPU::SFloat, wide)", true, k5_skip, k5_skip_gpu, :reflect, 0.0,
     GPU::Image.convolve(wimg, k5_skip_gpu, mode: :reflect)],
    ["convolve 5x5 constant (GPU::SFloat, wide)", true, k5_skip, k5_skip_gpu, :constant, -1.5,
     GPU::Image.convolve(wimg, k5_skip_gpu, mode: :constant, cval: -1.5)],
    ["convolve 3x7 constant (KW>5 chunked edges, wide)", true, k37, k37, :constant, 0.75,
     GPU::Image.convolve(wimg, k37, mode: :constant, cval: 0.75)],
    ["correlate 9x9 reflect (>64 taps, Array, wide)", false, k99, k99, :reflect, 0.0,
     GPU::Image.correlate(wimg, k99, mode: :reflect)],
    ["correlate 9x9 constant (>64 taps, GPU::SFloat, wide)", false, k99, k99_gpu, :constant, 1.25,
     GPU::Image.correlate(wimg, k99_gpu, mode: :constant, cval: 1.25)],
  ].each do |label, conv, karr, _kobj, mode, cval, got|
    flat_k = karr.flatten
    # Compare finite entries cleanly (NaN where reference is NaN, matching float32 rounding).
    want = ref_filter_2d(wvals, wh, ww, flat_k, karr.size, karr[0].size, conv, mode, cval)
    tol = filter_tol(flat_k, wvals, cval, mode)
    ndimage_check(label, got, [wh, ww], tol, want, false)
  end

  # Verify small image with 5x5 GPU::SFloat kernel (GENERAL fold + 2-D row loop)
  tiny_vals = Array.new(3 * 4) { |i| (i + 1) * 0.5 }
  tiny_img = sfloat([3, 4], tiny_vals)
  [[:reflect, 0.0], [:constant, 3.0]].each do |mode, cval|
    want = ref_filter_2d(tiny_vals, 3, 4, k55.flatten, 5, 5, true, mode, cval)
    tol = filter_tol(k55.flatten, tiny_vals, cval, mode)
    got = GPU::Image.convolve(tiny_img, k55_gpu, mode: mode, cval: cval)
    ndimage_check("convolve 5x5 GPU::SFloat on [3, 4] #{mode}", got, [3, 4], tol, want, false)
  end

  # zoom order 1 across odd/even output heights (GPU_IMG_ZOOM_ORDER1_ROWS = 2)
  z_vals = Array.new(15 * 200) { |i| ((i * 31) % 101 - 50) / 8.0 }
  z_img = sfloat([15, 200], z_vals)
  [[29, 101, :nearest], [30, 199, :constant]].each do |oh, ow, mode|
    zy = oh.to_f / 15.0
    zx = ow.to_f / 200.0
    got = GPU::Image.zoom(z_img, [zy, zx], order: 1, mode: mode, cval: 1.5)
    want = Array.new(oh * ow) do |idx|
      y = idx / ow
      x = idx % ow
      cy = y * 14.0 / (oh - 1)
      cx = x * 199.0 / (ow - 1)
      y0 = cy.floor
      x0 = cx.floor
      y1 = y0 + 1 < 15 ? y0 + 1 : 14
      x1 = x0 + 1 < 200 ? x0 + 1 : 199
      wy1 = cy - y0
      wy0 = 1.0 - wy1
      wx1 = cx - x0
      wx0 = 1.0 - wx1
      z_vals[y0 * 200 + x0] * wy0 * wx0 +
        z_vals[y0 * 200 + x1] * wy0 * wx1 +
        z_vals[y1 * 200 + x0] * wy1 * wx0 +
        z_vals[y1 * 200 + x1] * wy1 * wx1
    end
    ndimage_check("zoom order 1 [15, 200] -> [#{oh}, #{ow}] #{mode}",
                  got, [oh, ow], 16 * (2.0 ** -24) * 6.25, want, false)
  end
  GPU.sync
  chained = GPU::Image.colormap(GPU::Image.zoom(GPU::Image.gaussian_filter(field * 2.0, 1.5), 0.5, order: 1))
  assert_true("multiply, gaussian_filter, zoom and colormap wait in one batch", GPU.pending >= 5, "pending = #{GPU.pending}")
  assert_equal("and make [24, 35, 3] colors", [24, 35, 3], chained.shape)

  # Calls waiting in one batch share gaussian_filter's intermediate image and
  # the kept buffers, and get what they get one at a time.
  small = GPU::SFloat.new(5, 7).seq
  large = GPU::SFloat.new(90, 80).seq
  alone = [GPU::Image.gaussian_filter(small, 1.0).to_a, GPU::Image.gaussian_filter(large, 2.5).to_a,
           GPU::Image.gaussian_filter(small, [3.0, 0.7], mode: :wrap).to_a]
  GPU.sync
  together = [GPU::Image.gaussian_filter(small, 1.0), GPU::Image.gaussian_filter(large, 2.5),
              GPU::Image.gaussian_filter(small, [3.0, 0.7], mode: :wrap)]
  assert_true("three gaussian_filter calls wait together", GPU.pending == 6, "pending = #{GPU.pending}")
  assert_equal("and give what they give one at a time", alone, together.map { |t| t.to_a })
  sigmas = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.6]
  first = sigmas.map { |s| GPU::Image.gaussian_filter(small, s, radius: 2).to_a }
  again = sigmas.map { |s| GPU::Image.gaussian_filter(small, s, radius: 2) }
  assert_equal("ten kernels, more than are kept, in one batch", first, again.map { |t| t.to_a })

  # ---- the methods on the arrays ----
  assert_equal("SFloat#gaussian_filter is GPU::Image.gaussian_filter",
               GPU::Image.gaussian_filter(field, [1.0, 2.0], order: [0, 1], mode: :mirror).to_a,
               field.gaussian_filter([1.0, 2.0], order: [0, 1], mode: :mirror).to_a)
  assert_equal("SFloat#zoom is GPU::Image.zoom",
               GPU::Image.zoom(field, [0.5, 1.5], order: 0, mode: :nearest).to_a,
               field.zoom([0.5, 1.5], order: 0, mode: :nearest).to_a)
  assert_equal("SFloat#zoom(z, order: 1, grid_mode: true)",
               GPU::Image.zoom(field, 2, order: 1, mode: "grid-constant", cval: 3, grid_mode: true).to_a,
               field.zoom(2, order: 1, mode: "grid-constant", cval: 3, grid_mode: true).to_a)
  assert_true("only float32 arrays have gaussian_filter and zoom",
              !GPU::UInt8.zeros(2, 2).respond_to?(:gaussian_filter) && !GPU::Int32.zeros(2, 2).respond_to?(:zoom))
  assert_equal("modes are Symbols or Strings, with - or _",
               GPU::Image.correlate(small, k33, mode: :grid_wrap).to_a,
               GPU::Image.correlate(small, k33, mode: "grid-wrap").to_a)

  # ---- gaussian_filter, zoom, correlate and convolve: wrong arguments ----
  u8 = GPU::UInt8.zeros(4, 4)
  begin
    GPU::Image.gaussian_filter(u8, 1.0)
    ng("gaussian_filter(uint8) -> TypeError", "nothing was raised")
  rescue TypeError => e
    assert_true("gaussian_filter(uint8) -> TypeError that says how to cast", e.message.include?("GPU::SFloat.cast"), e.message)
  end
  assert_raise("zoom(uint8) -> TypeError", TypeError) { GPU::Image.zoom(u8, 2, order: 0) }
  assert_raise("correlate(Array) -> TypeError", TypeError) { GPU::Image.correlate([[1.0]], k33) }
  assert_raise("gaussian_filter(1-D) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.gaussian_filter(GPU::SFloat.new(5), 1) }
  assert_raise("zoom(3-D) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.zoom(GPU::SFloat.new(2, 2, 2), 2, order: 0) }
  assert_raise("gaussian_filter(complex) -> TypeError", TypeError) { GPU::Image.gaussian_filter(GPU::SFloat.new(4, 4).seq.fft2, 1) }
  assert_raise("sigma < 0 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, -1) }
  assert_raise("sigma NaN -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 0.0 / 0.0) }
  assert_raise("sigma of three axes -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, [1, 1, 1]) }
  assert_raise("sigma a String -> TypeError", TypeError) { GPU::Image.gaussian_filter(small, "1") }
  assert_raise("order -1 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, order: -1) }
  assert_raise("order 33 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, order: 33) }
  assert_raise("order 1.0 -> TypeError", TypeError) { GPU::Image.gaussian_filter(small, 1, order: 1.0) }
  assert_raise("truncate infinite -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, truncate: 1.0 / 0.0) }
  assert_raise("radius -1 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, radius: -1) }
  assert_raise("radius 40000 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, radius: 40000) }
  assert_raise("truncate * sigma too large -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1e5) }
  assert_raise("a negative radius from truncate -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 2, truncate: -1) }
  assert_raise("weights beyond float32 -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1e-10, order: 4) }
  # A weight that comes out NaN prints as nan. The core computes it, and on
  # x86-64 the NaN of 0 * inf has its sign bit set, which %g prints as -nan
  # with glibc.
  begin
    GPU::Image.gaussian_filter(small, 1.0e-10, order: 32, radius: 1)
    ng("a NaN weight -> ArgumentError", "nothing was raised")
  rescue ArgumentError => e
    assert_true("a NaN weight -> ArgumentError that prints it as nan",
                e.message.end_with?("give a weight of nan, which does not fit in float32"), e.message)
  end
  assert_raise("an unknown mode -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, mode: :clamp) }
  assert_raise("a mode that is a number -> TypeError", TypeError) { GPU::Image.correlate(small, k33, mode: 2) }
  assert_raise("cval beyond float32 -> ArgumentError", ArgumentError) { GPU::Image.correlate(small, k33, mode: :constant, cval: 1e39) }
  assert_raise("an unknown keyword -> ArgumentError", ArgumentError) { GPU::Image.gaussian_filter(small, 1, axes: [0]) }
  assert_raise("zoom's default order (3) -> ArgumentError until it is there", ArgumentError) { GPU::Image.zoom(small, 2) }
  assert_raise("zoom order 2 -> ArgumentError", ArgumentError) { GPU::Image.zoom(small, 2, order: 2) }
  assert_raise("zoom order 6 -> ArgumentError", ArgumentError) { GPU::Image.zoom(small, 2, order: 6) }
  assert_raise("zoom < 0 -> ArgumentError", ArgumentError) { GPU::Image.zoom(small, -1, order: 0) }
  assert_raise("zoom infinite -> ArgumentError", ArgumentError) { GPU::Image.zoom(small, 1.0 / 0.0, order: 1) }
  assert_raise("zoom: a sequence of modes -> TypeError", TypeError) { GPU::Image.zoom(small, 2, order: 1, mode: [:wrap, :wrap]) }
  assert_raise("weights of one dimension -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.correlate(small, [1.0, 2.0]) }
  assert_raise("weights with rows of two lengths -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.correlate(small, [[1.0, 2.0], [3.0]]) }
  assert_raise("no weights -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.correlate(small, []) }
  assert_raise("weights [[]] -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.convolve(small, [[]]) }
  assert_raise("a weight that is a String -> TypeError", TypeError) { GPU::Image.correlate(small, [["1"]]) }
  assert_raise("weights that are a String -> TypeError", TypeError) { GPU::Image.correlate(small, "k") }
  assert_raise("weights GPU::UInt8 -> TypeError", TypeError) { GPU::Image.correlate(small, GPU::UInt8.ones(3, 3)) }
  assert_raise("weights GPU::SFloat of one dimension -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.correlate(small, GPU::SFloat.ones(3)) }
  assert_raise("a weight beyond float32 -> ArgumentError", ArgumentError) { GPU::Image.correlate(small, [[1e39]]) }
  assert_raise("origin 2 for 3 weights -> ArgumentError", ArgumentError) { GPU::Image.correlate(small, k33, origin: 2) }
  assert_raise("origin [0, -2] for 3 weights -> ArgumentError", ArgumentError) { GPU::Image.convolve(small, k33, origin: [0, -2]) }
  assert_raise("origin 1 for 2 weights -> ArgumentError", ArgumentError) { GPU::Image.convolve(small, [[1.0, 2.0]], origin: [0, 1]) }
  assert_raise("origin 1.0 -> TypeError", TypeError) { GPU::Image.correlate(small, k33, origin: 1.0) }
  tall = GPU::SFloat.new(65536, 1)
  frame = GPU::SFloat.new(480, 640)
  GPU.sync
  assert_raise("an image of 65536 rows -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.gaussian_filter(tall, 1.0) }
  assert_raise("zoom to 65536 rows -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.zoom(small, [13108, 1], order: 0) }
  # zoom checks the output's size before it makes the output's table, which
  # here would take 54 GB: Linux refuses that much, with NoMemoryError.
  assert_raise("zoom [480, 640] by 3e6 -> GPU::ShapeError, before a table of 54 GB", GPU::ShapeError) do
    GPU::Image.zoom(frame, 3e6, order: 0)
  end
  assert_equal("and nothing is left in the batch", 0, GPU.pending)
  tall = nil
  frame = nil

  # ---- summary ----
  puts
  puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
  puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
end
