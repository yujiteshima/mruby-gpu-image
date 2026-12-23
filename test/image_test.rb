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

  # ---- read_png: round-trip all reference images ----
  references.each do |name, img|
    got = GPU::Image.read_png("#{REFERENCE}/#{name}.png")
    assert_true("read_png(#{name}) returns a GPU::UInt8", got.class == GPU::UInt8, got.class.to_s)
    assert_equal("read_png(#{name}) shape", img.shape, got.shape)
    assert_true("read_png(#{name}) pixels match", got.to_a == img.to_a)
    assert_true("read_png(#{name}).encode_png matches reference",
                got.encode_png == read_file("#{REFERENCE}/#{name}.png"))
  end

  # ---- read_png: write_png round-trip on odd dimensions ----
  [[1, 1], [1, 7], [7, 1], [13, 17]].each do |h, w|
    g_vals = Array.new(h * w) { |i| (i * 37 + 13) & 255 }
    g_img = uint8([h, w], g_vals)
    GPU::Image.write_png(out_path, g_img)
    g_got = GPU::Image.read_png(out_path)
    assert_equal("read_png gray [#{h}, #{w}] shape", [h, w], g_got.shape)
    assert_true("read_png gray [#{h}, #{w}] pixels", bytes(g_got) == g_vals)

    c_vals = Array.new(h * w * 3) { |i| (i * 53 + 7) & 255 }
    c_img = uint8([h, w, 3], c_vals)
    GPU::Image.write_png(out_path, c_img)
    c_got = GPU::Image.read_png(out_path)
    assert_equal("read_png RGB [#{h}, #{w}, 3] shape", [h, w, 3], c_got.shape)
    assert_true("read_png RGB [#{h}, #{w}, 3] pixels", bytes(c_got) == c_vals)
  end
  File.delete(out_path)

  # ---- read_png: pure-Ruby PNG fixture helpers for all 5 filters & errors ----
  png_crc_table = Array.new(256) do |n|
    c = n
    8.times { c = (c & 1) == 1 ? (0xEDB88320 ^ (c >> 1)) : (c >> 1) }
    c
  end
  png_crc32 = lambda do |str|
    crc = 0xFFFFFFFF
    str.bytes.each { |b| crc = png_crc_table[(crc ^ b) & 0xFF] ^ (crc >> 8) }
    crc ^ 0xFFFFFFFF
  end
  png_adler32 = lambda do |str|
    s1 = 1
    s2 = 0
    str.bytes.each do |b|
      s1 = (s1 + b) % 65521
      s2 = (s2 + s1) % 65521
    end
    (s2 << 16) | s1
  end
  png_chunk = lambda do |kind, body|
    [body.bytesize].pack("N") + kind + body + [png_crc32.call(kind + body)].pack("N")
  end
  png_stored_zlib = lambda do |raw|
    out = "\x78\x01"
    pos = 0
    while pos < raw.bytesize
      n = raw.bytesize - pos
      n = 65535 if n > 65535
      bfinal = (pos + n == raw.bytesize) ? 1 : 0
      out += [bfinal, n, (~n) & 0xFFFF].pack("Cvv") + raw[pos, n]
      pos += n
    end
    out + [png_adler32.call(raw)].pack("N")
  end
  png_paeth = lambda do |a, b, c|
    p = a + b - c
    pa = (p - a).abs
    pb = (p - b).abs
    pc = (p - c).abs
    pa <= pb && pa <= pc ? a : (pb <= pc ? b : c)
  end
  png_filter_rows = lambda do |pixels, w, h, ch, ftype|
    stride = w * ch
    raw = []
    prev = Array.new(stride, 0)
    h.times do |y|
      row = pixels[y * stride, stride]
      raw.push(ftype)
      stride.times do |i|
        a = i >= ch ? row[i - ch] : 0
        b = prev[i]
        c = i >= ch ? prev[i - ch] : 0
        pred = case ftype
               when 0 then 0
               when 1 then a
               when 2 then b
               when 3 then (a + b) >> 1
               when 4 then png_paeth.call(a, b, c)
               end
        raw.push((row[i] - pred) & 0xFF)
      end
      prev = row
    end
    raw.pack("C*")
  end
  make_raw_png = lambda do |w, h, color_type, zdata, opts = {}|
    depth = opts[:depth] || 8
    comp = opts[:comp] || 0
    fmethod = opts[:fmethod] || 0
    interlace = opts[:interlace] || 0
    ihdr = [w, h, depth, color_type, comp, fmethod, interlace].pack("NNCCCCC")
    chunks = ["\x89PNG\r\n\x1a\n", png_chunk.call("IHDR", ihdr)]
    (opts[:before] || []).each { |k, b| chunks.push(png_chunk.call(k, b)) }
    chunks.push(png_chunk.call("IDAT", zdata)) unless opts[:no_idat]
    (opts[:after] || []).each { |k, b| chunks.push(png_chunk.call(k, b)) }
    chunks.push(png_chunk.call("IEND", opts[:iend_body] || "")) unless opts[:no_iend]
    chunks.join
  end
  write_bin = lambda do |path, data|
    File.open(path, "wb") { |f| f.write(data) }
  end

  # ---- read_png: all 5 scanline filters (0..4) across Gray, RGB and RGBA ----
  [[0, 1], [2, 3], [6, 4]].each do |ct, ch|
    h = 5
    w = 7
    px = Array.new(h * w * ch) { |i| (i * 41 + 19) & 255 }
    shape = ch == 1 ? [h, w] : [h, w, ch]
    5.times do |ftype|
      raw = png_filter_rows.call(px, w, h, ch, ftype)
      write_bin.call(out_path, make_raw_png.call(w, h, ct, png_stored_zlib.call(raw)))
      got = GPU::Image.read_png(out_path)
      assert_equal("read_png color=#{ct} filter=#{ftype} shape", shape, got.shape)
      assert_true("read_png color=#{ct} filter=#{ftype} pixels", bytes(got) == px)
    end
  end

  # ---- read_png: dynamic Huffman (btype=2, 10-bit codes), RGBA, multi-IDAT, ancillary + PLTE ----
  rgba16_dyn_png =
    "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x10\x00\x00\x00\x10" \
    "\x08\x06\x00\x00\x00\x1f\xf3\xff\x61\x00\x00\x00\x01\x73\x52\x47\x42\x00\xae\xce\x1c\xe9\x00\x00" \
    "\x00\x18\x74\x45\x58\x74\x53\x6f\x66\x74\x77\x61\x72\x65\x00\x6d\x72\x75\x62\x79\x2d\x67\x70\x75" \
    "\x2d\x69\x6d\x61\x67\x65\x20\xb3\xee\xdd\x00\x00\x00\x09\x50\x4c\x54\x45\xff\x00\x00\x00\xff\x00" \
    "\x00\x00\xff\x2d\x4a\xcd\x8a\x00\x00\x00\x00\x49\x44\x41\x54\x35\xaf\x06\x1e\x00\x00\x00\x01\x49" \
    "\x44\x41\x54\x78\x76\xe6\x84\xe6\x00\x00\x00\x01\x49\x44\x41\x54\xda\x4e\x3e\x46\x22\x00\x00\x00" \
    "\x11\x49\x44\x41\x54\x45\xd2\x6d\x4c\xd5\x55\x1c\x07\xf0\xff\x7d\x38\xfe\xc6\xb9\x3b\x70\x9f\x32" \
    "\x32\x5d\x00\x00\x00\x00\x49\x44\x41\x54\x35\xaf\x06\x1e\x00\x00\x03\x1c\x49\x44\x41\x54\xb9\x24" \
    "\x49\x66\x17\x03\x25\x10\x0a\xd4\x11\x6d\x35\xa4\xb6\x14\x66\x45\xf6\xa2\x1a\xe6\xdc\xa2\xad\x36" \
    "\x75\xd6\x96\x8a\x2f\xae\xf7\xd6\x8b\xa6\xb9\x79\x7d\x78\xd1\x03\x2d\x8d\xf1\x02\xe6\xec\xc1\x29" \
    "\x6c\xb4\xb2\x69\xc3\xcc\x31\xb4\x19\x11\xe9\xd4\x52\x16\x08\xf7\x82\xe1\x81\x71\xee\xf9\xf9\xfd" \
    "\xff\x65\xf6\xe2\xb3\xf3\x3d\x67\xf7\xc5\xff\x7e\xf7\x75\x1c\x87\x1d\xe5\xbb\xc3\x0f\x05\xc7\xb8" \
    "\x24\xeb\x1f\x5e\x19\x1e\xe2\xba\x82\x8b\xfb\x5f\x2c\xfe\x85\x9b\xaa\x4e\xf1\xdb\xab\xba\xf8\xfd" \
    "\x97\x8f\xf1\x07\xcd\xed\x8f\xee\x6b\x69\xe5\xd6\xe4\x41\xee\xe8\xd8\xc3\x27\xcf\x24\xf8\xf4\xb5" \
    "\x1d\xc7\x7d\x14\x0e\xb2\x22\xed\xa8\x0c\x84\xe0\x9a\x8e\xab\x1c\x58\x82\x7c\x1b\x4a\x41\xeb\x5c" \
    "\x55\xa1\x53\x6a\x16\x39\x17\x6a\x61\xbe\xfe\x4a\x15\xe9\x0d\x7e\x0a\x0b\x87\x24\x2c\xf0\xce\x2d" \
    "\x54\x29\xe2\x54\x86\xfc\x07\x8c\x40\x58\x30\xee\xa9\xfb\xf7\x4a\x38\x27\x92\xf8\xfd\x06\x9c\x4e" \
    "\x20\xbb\x50\xc6\x65\xc8\x3a\x52\xc4\xd6\xcb\x8c\xfd\x5c\xde\x46\x4e\x81\x0f\x26\xec\x98\xac\xb5" \
    "\xd2\x7b\xcb\xc0\x5b\x30\x6a\x63\x52\xdb\x16\xf9\x14\xf2\x8c\x75\x82\xde\x17\xf8\x4c\x03\x2d\x14" \
    "\x27\x09\x7f\x83\xb4\x71\xa8\x00\xf2\xcc\x10\x4d\x99\x25\xb4\x0f\x39\x17\x96\x41\xb6\xd9\x44\xf3" \
    "\xcd\x21\x2a\x45\x6e\x03\x61\x1c\xa7\xa8\x71\xc1\x93\x95\x2f\xe5\xf0\x33\x6b\xe7\x71\xc3\xea\x0c" \
    "\xbf\xba\xea\x3f\x6e\xde\x3e\x7a\xf6\xdd\x4d\xd7\x39\x16\x1d\xe4\x8f\xc3\xfd\xfc\x49\x6d\x2f\xb7" \
    "\x97\xff\xf0\xfa\x77\x03\x27\xf8\xc7\x53\x47\xf9\xfc\x70\x1b\x0f\xee\xfd\x8c\x6f\x7e\xbd\x7f\xc4" \
    "\x57\xb6\x71\x11\x2b\x1f\x4a\x09\x80\x80\x61\xdd\xa5\xb2\x74\xbd\x1a\x45\x1e\x83\x14\x4c\xe8\x35" \
    "\x28\xb4\x5b\x4d\x21\x0f\xc0\x0c\x0c\xe9\x41\x75\x59\x97\xf8\xbd\x52\x96\x43\x8d\x77\xb6\x53\xa3" \
    "\xa8\xa7\x75\xc8\x3b\xe0\x00\x7c\x23\xaa\xe9\xa2\xe8\xa6\x69\xe4\x08\x34\xc2\x7b\xa2\x97\xba\x45" \
    "\x09\x4d\xa2\xc4\xc2\x9a\xfc\xb8\x9c\x46\x21\x77\xec\x41\x59\x66\x9b\x65\x30\xe6\x48\x03\x93\x78" \
    "\x7b\xc4\x16\xcb\xb4\xfd\x4d\x16\x22\x8f\xc3\x01\x78\xd8\x9e\x90\xc5\xf6\x59\x39\x82\x3c\xcf\x2d" \
    "\xd1\xfd\x02\x32\x09\xca\x98\x5d\xf4\x3b\x8a\x99\x80\x28\xde\xa6\x4c\x84\xf2\xcd\x38\x45\x71\x77" \
    "\xdf\x15\x54\x9b\x36\xfa\xc9\xbc\x41\xb5\xc8\x0b\xe1\x6f\x94\xf8\xfc\xe1\xaa\x2d\xaf\x1c\x79\x8c" \
    "\x37\xb6\x46\x79\xf3\xa7\xf9\xbc\x33\xa9\xf8\xa3\xdd\x41\x3e\x64\x66\xf9\xc8\xc4\x24\x1f\xbb\xfa" \
    "\x2f\xf7\x5c\xb8\xca\x67\x9f\x1e\x48\x5e\x2a\xed\xe3\xeb\xe1\x9f\x39\xd5\xf2\x3d\x9b\xf5\xc7\x39" \
    "\xab\xae\x73\xb1\xef\x85\x74\x35\x7b\x05\xba\x45\xba\x8b\xbc\xa1\xc7\xb1\xc8\x88\xea\x98\x2b\xb0" \
    "\xc2\x5b\xe4\x2e\xf5\xad\x4e\x60\x91\xee\x02\x1d\xd5\x03\x05\x3a\xac\xbe\xd4\x69\x3f\xf5\xe3\x73" \
    "\xfb\xe6\x96\xd7\x27\xfe\xa2\xb4\x88\xd0\xf8\xdc\x32\x1f\x87\x7e\xb1\x19\xf7\xc4\xfd\x7b\x1a\xb2" \
    "\x85\xc5\xef\xd3\x38\x9d\x40\xd5\xd6\xa2\xb8\x7c\x10\x85\x90\x3d\x27\xa7\x6c\x05\xb8\x6b\x73\xbc" \
    "\x75\xce\xc4\x9a\xa0\x55\x32\xb2\xeb\x32\x8c\xd9\x5b\x58\x66\x48\x06\x90\x13\x6e\x89\x8d\xde\x12" \
    "\xbb\x29\x60\xd6\x60\x65\xff\x2f\x71\xd6\xd4\xa3\xb8\x2e\xca\x11\xf7\x96\x98\x07\xeb\xcc\x9f\x28" \
    "\x7c\xa9\xb7\xc4\x10\xf8\x51\xe2\x3b\x95\x0d\xed\xdb\x56\xd4\xf1\x87\xe5\x35\x9c\x5c\xf6\x04\x7f" \
    "\x51\xb8\x94\x3b\x9b\x16\x55\x77\xad\x7d\x80\xcf\x3c\x17\xe2\x0b\x5b\xfd\x7c\xe5\xcd\x19\x1e\xdd" \
    "\x9b\xee\x9d\xee\x19\x66\x71\xf8\x0a\x47\x7e\xbd\xc4\xd1\x5b\xe7\xb9\x3c\xef\xf4\x6b\x77\x01\x02" \
    "\x27\xa5\x38\xc3\x84\x9c\x00\x00\x00\x01\x49\x44\x41\x54\xdd\xd0\x5a\xd3\x81\x00\x00\x00\x05\x66" \
    "\x4f\x4f\x6f\x61\x66\x74\x65\x72\x3d\x4a\x3d\x82\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82"
  rgba16_expected = []
  16.times do |y|
    16.times do |x|
      rgba16_expected.push((x * 13 + y * 7) & 255, ((x * x + y * 3) ^ (y * 19)) & 255,
                           (255 - x * 9 + y * 5) & 255,
                           ((x + y) % 5 != 0) ? 255 : ((x * 29 + y * 11) & 255))
    end
  end
  write_bin.call(out_path, rgba16_dyn_png)
  rgba16_got = GPU::Image.read_png(out_path)
  assert_true("read_png dynamic Huffman RGBA returns GPU::UInt8", rgba16_got.class == GPU::UInt8)
  assert_equal("read_png dynamic Huffman RGBA shape", [16, 16, 4], rgba16_got.shape)
  assert_true("read_png dynamic Huffman RGBA (10-bit codes, 5 filters, multi-IDAT, ancillary+PLTE) pixels",
              bytes(rgba16_got) == rgba16_expected)

  # Multi-block DEFLATE (Z_SYNC_FLUSH + Z_FULL_FLUSH) 16x8 RGB with Average filter (type 3).
  rgb16x8_mb_png =
    "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x10\x00\x00\x00\x08" \
    "\x08\x02\x00\x00\x00\x7f\x14\xe8\xc0\x00\x00\x00\x8a\x49\x44\x41\x54\x78\xda\x62\x66\xf0\x9c\x24" \
    "\xef\x92\xa1\x1f\x5c\x61\x97\xdc\xee\x57\x34\x3d\xb6\x49\x2d\x77\xa2\x59\x8d\xa2\x6b\x8f\x41\xe8" \
    "\x6c\x87\x14\x6d\xff\x12\xab\xf8\x66\xaf\xbc\xc9\x91\x75\x4a\x99\xbd\x46\x15\x73\x1d\x99\x05\xcd" \
    "\xa2\x24\xd0\xc0\x0c\x09\x09\xdc\x42\xcc\x52\x76\xc9\x98\xa2\x00\x00\x00\x00\xff\xff\xc2\xa3\x8b" \
    "\x59\xc9\x3d\x9b\x78\xe3\x41\x1a\x80\xae\x24\xca\x78\x98\x38\xb3\x71\x44\x0d\x92\x00\x00\x00\x00" \
    "\xff\xff\x93\x90\x40\x07\x33\xe0\x04\x04\x30\xdb\x24\xb4\xa2\x08\xe0\x06\x10\x45\xcc\x2e\x99\xbd" \
    "\x38\xcc\x42\x55\x08\x03\x00\xb3\x14\x3e\x77\x0b\x94\x0f\xdf\x00\x00\x00\x00\x49\x45\x4e\x44\xae" \
    "\x42\x60\x82"
  rgb16x8_expected = []
  8.times { |y| 16.times { |x| 3.times { |c| rgb16x8_expected.push((x * 31 + y * 17 + c * 73) & 255) } } }
  write_bin.call(out_path, rgb16x8_mb_png)
  rgb16x8_got = GPU::Image.read_png(out_path)
  assert_equal("read_png multi-block RGB Average shape", [8, 16, 3], rgb16x8_got.shape)
  assert_true("read_png multi-block RGB Average pixels", bytes(rgb16x8_got) == rgb16x8_expected)

  # Dynamic Huffman with empty distance tree (HDIST=0, len=0) and 1-symbol distance tree (count[1]=1).
  empty_dist_png =
    "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x02\x00\x00\x00\x01" \
    "\x08\x00\x00\x00\x00\xd1\x49\x20\x56\x00\x00\x00\x15\x49\x44\x41\x54\x78\x01\x05\xe0\x81\x08\x00" \
    "\x00\x00\x80\x00\xac\xf6\xfe\x50\x87\x0d\x00\xc7\x00\x84\x1e\x39\x78\x70\x00\x00\x00\x00\x49\x45" \
    "\x4e\x44\xae\x42\x60\x82"
  write_bin.call(out_path, empty_dist_png)
  assert_equal("read_png dynamic Huffman with empty distance tree", [[0x41, 0x42]],
               GPU::Image.read_png(out_path).to_a)

  single_dist_png =
    "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x08\x00\x00\x00\x01" \
    "\x08\x00\x00\x00\x00\xc6\x6b\xb0\x9f\x00\x00\x00\x16\x49\x44\x41\x54\x78\x01\x2d\xe0\xb1\x00\x00" \
    "\x00\x00\x80\x30\x24\x99\xbf\x4a\x4f\xc3\x05\x0b\xfd\x02\xa9\x12\x1a\xb9\xa6\x00\x00\x00\x00\x49" \
    "\x45\x4e\x44\xae\x42\x60\x82"
  write_bin.call(out_path, single_dist_png)
  assert_equal("read_png dynamic Huffman with 1-symbol distance tree", [Array.new(8, 0x55)],
               GPU::Image.read_png(out_path).to_a)

  # GPU pipeline integration: read_png -> cast -> gaussian_filter -> colormap -> write_png -> read_png.
  loaded_gray = GPU::Image.read_png("#{REFERENCE}/gray16.png")
  piped_rgb = GPU::SFloat.cast(loaded_gray).gaussian_filter(1.0).colormap(:viridis)
  GPU::Image.write_png(out_path, piped_rgb)
  assert_equal("read_png integrates with GPU::SFloat.cast/gaussian_filter/colormap",
               piped_rgb.to_a, GPU::Image.read_png(out_path).to_a)

  # Repeated read_png (GC stress / leak check).
  gc_ok = true
  25.times do
    r = GPU::Image.read_png("#{REFERENCE}/rgb16.png")
    gc_ok = false unless r.shape == [16, 16, 3]
  end
  assert_true("25 repeated read_png calls succeed", gc_ok)

  # ---- read_png: 16-bit grayscale, RGB and RGBA -> GPU::UInt16 ----
  g16b = GPU::Image.read_png("#{HERE}/fixtures/gray16bit.png")
  assert_true("read_png 16-bit gray returns GPU::UInt16", g16b.class == GPU::UInt16, g16b.class.to_s)
  assert_equal("read_png 16-bit gray shape", [10, 12], g16b.shape)
  g16b_a = g16b.to_a
  assert_equal("read_png 16-bit gray endianness edge row",
               [0x0000, 0x0001, 0x00FF, 0x0100, 0x1234, 0x7FFF, 0x8000, 0xABCD, 0xFE01, 0xFF00, 0xFFFE, 0xFFFF],
               g16b_a[0])
  assert_equal("read_png 16-bit gray sum matches Pillow", 4455162, g16b_a.flatten.reduce(0, :+))
  g16b_exp = Array.new(10) do |y|
    Array.new(12) { |x| y == 0 ? g16b_a[0][x] : (((y * 6553 + x * 4321) ^ (y * x * 997)) & 0xffff) }
  end
  assert_equal("read_png 16-bit gray all pixels (5 filters, multi-IDAT)", g16b_exp, g16b_a)

  rgb16b = GPU::Image.read_png("#{HERE}/fixtures/rgb16bit.png")
  assert_true("read_png 16-bit RGB returns GPU::UInt16", rgb16b.class == GPU::UInt16, rgb16b.class.to_s)
  assert_equal("read_png 16-bit RGB shape", [10, 8, 3], rgb16b.shape)
  rgb16b_a = rgb16b.to_a
  assert_equal("read_png 16-bit RGB corner pixels",
               [[0x0000, 0x00ff, 0xff00], [0x1234, 0x5678, 0x9abc], [0xffff, 0x8000, 0x0001]],
               [rgb16b_a[0][0], rgb16b_a[0][1], rgb16b_a[9][7]])
  assert_equal("read_png 16-bit RGB sum (bpp=6, 5 filters)", 6616405, rgb16b_a.flatten.reduce(0, :+))

  rgba16b = GPU::Image.read_png("#{HERE}/fixtures/rgba16bit.png")
  assert_true("read_png 16-bit RGBA returns GPU::UInt16", rgba16b.class == GPU::UInt16, rgba16b.class.to_s)
  assert_equal("read_png 16-bit RGBA shape", [10, 8, 4], rgba16b.shape)
  rgba16b_a = rgba16b.to_a
  assert_equal("read_png 16-bit RGBA sum (bpp=8, 5 filters)", 11152943, rgba16b_a.flatten.reduce(0, :+))

  # 16-bit PNG works with encode/cast GPU pipeline.
  assert_equal("read_png 16-bit gray -> SFloat.cast -> gaussian_filter shape",
               [10, 12], GPU::SFloat.cast(g16b).gaussian_filter(1.0).shape)

  # ---- read_png: errors ----
  io_err_class = Object.const_defined?(:SystemCallError) ? SystemCallError : RuntimeError
  assert_raise("read_png(nil) -> TypeError", TypeError) { GPU::Image.read_png(nil) }
  assert_raise("read_png(Integer) -> TypeError", TypeError) { GPU::Image.read_png(42) }
  assert_raise("read_png(Symbol) -> TypeError", TypeError) { GPU::Image.read_png(:file) }
  assert_raise("read_png with NUL byte -> ArgumentError", ArgumentError) { GPU::Image.read_png("a\0b.png") }
  assert_raise("read_png without args -> ArgumentError", ArgumentError) { GPU::Image.read_png }
  assert_raise("read_png missing file -> SystemCallError", io_err_class) do
    GPU::Image.read_png("#{HERE}/no-such-file.png")
  end
  assert_raise("read_png directory -> SystemCallError", io_err_class) do
    GPU::Image.read_png(HERE)
  end

  valid_1x1_z = png_stored_zlib.call("\x00\x7f")
  valid_1x1_png = make_raw_png.call(1, 1, 0, valid_1x1_z)
  bad_crc_png = valid_1x1_png.dup
  bad_crc_png[-13] = ((bad_crc_png.getbyte(-13) ^ 1) & 0xFF).chr
  bad_adler_z = valid_1x1_z[0, valid_1x1_z.bytesize - 1] + ((valid_1x1_z.getbyte(-1) ^ 1) & 0xFF).chr

  read_err_cases = {
    "empty file"                 => "",
    "bad signature"              => "not a png file at all",
    "truncated header"           => valid_1x1_png[0, 18],
    "truncated mid-IDAT"         => valid_1x1_png[0, valid_1x1_png.bytesize - 16],
    "missing IEND"               => valid_1x1_png[0, valid_1x1_png.bytesize - 12],
    "bad CRC"                    => bad_crc_png,
    "non-IHDR first chunk"       => "\x89PNG\r\n\x1a\n" + png_chunk.call("tEXt", "hi") + png_chunk.call("IEND", ""),
    "duplicate IHDR"             => make_raw_png.call(1, 1, 0, valid_1x1_z,
                                                      before: [["IHDR", [1, 1, 8, 0, 0, 0, 0].pack("NNCCCCC")]]),
    "invalid IHDR length"        => "\x89PNG\r\n\x1a\n" + png_chunk.call("IHDR", "\x00" * 12) + png_chunk.call("IEND", ""),
    "zero width"                 => make_raw_png.call(0, 1, 0, valid_1x1_z),
    "zero height"                => make_raw_png.call(1, 0, 0, valid_1x1_z),
    "allocation bomb dimensions" => make_raw_png.call(100000, 100000, 6, valid_1x1_z),
    "1-bit depth"                => make_raw_png.call(1, 1, 0, valid_1x1_z, depth: 1),
    "4-bit depth"                => make_raw_png.call(1, 1, 0, valid_1x1_z, depth: 4),
    "indexed color type 3"       => make_raw_png.call(1, 1, 3, valid_1x1_z, before: [["PLTE", "\x00\x00\x00"]]),
    "gray+alpha color type 4"    => make_raw_png.call(1, 1, 4, png_stored_zlib.call("\x00\x7f\xff")),
    "interlaced Adam7"           => make_raw_png.call(1, 1, 0, valid_1x1_z, interlace: 1),
    "unsupported compression"    => make_raw_png.call(1, 1, 0, valid_1x1_z, comp: 1),
    "unsupported filter method"  => make_raw_png.call(1, 1, 0, valid_1x1_z, fmethod: 1),
    "unknown critical chunk"     => make_raw_png.call(1, 1, 0, valid_1x1_z, before: [["FOOB", "\x01"]]),
    "PLTE in grayscale"          => make_raw_png.call(1, 1, 0, valid_1x1_z, before: [["PLTE", "\x00\x00\x00"]]),
    "non-consecutive IDAT"       => "\x89PNG\r\n\x1a\n" +
                                    png_chunk.call("IHDR", [1, 1, 8, 0, 0, 0, 0].pack("NNCCCCC")) +
                                    png_chunk.call("IDAT", valid_1x1_z[0, 4]) +
                                    png_chunk.call("tEXt", "gap") +
                                    png_chunk.call("IDAT", valid_1x1_z[4..-1]) +
                                    png_chunk.call("IEND", ""),
    "missing IDAT"               => make_raw_png.call(1, 1, 0, valid_1x1_z, no_idat: true),
    "non-zero IEND length"       => make_raw_png.call(1, 1, 0, valid_1x1_z, iend_body: "\x00"),
    "truncated zlib stream"      => make_raw_png.call(1, 1, 0, "\x78\x01\x01"),
    "bad zlib compression"       => make_raw_png.call(1, 1, 0, "\x79\x19" + valid_1x1_z[2..-1]),
    "bad zlib FCHECK"            => make_raw_png.call(1, 1, 0, "\x78\x02" + valid_1x1_z[2..-1]),
    "zlib FDICT"                 => make_raw_png.call(1, 1, 0, "\x78\x20" + valid_1x1_z[2..-1]),
    "bad Adler-32"               => make_raw_png.call(1, 1, 0, bad_adler_z),
    "invalid deflate btype 3"    => make_raw_png.call(1, 1, 0, "\x78\x01\x07\x00\x00\x00\x00\x00"),
    "bad stored block nlen"      => make_raw_png.call(1, 1, 0, "\x78\x01\x01\x02\x00\x00\x00\x00\x7f\x00\x81\x00\x80"),
    "decompressed too short"     => make_raw_png.call(2, 2, 0, png_stored_zlib.call("\x00\x01")),
    "decompressed too long"      => make_raw_png.call(1, 1, 0, png_stored_zlib.call("\x00\x01\x02\x03")),
    "invalid filter byte 5"      => make_raw_png.call(1, 1, 0, png_stored_zlib.call("\x05\x7f")),
  }
  read_err_cases.each do |label, data|
    write_bin.call(out_path, data)
    assert_raise("read_png(#{label}) -> ArgumentError", ArgumentError) { GPU::Image.read_png(out_path) }
  end
  File.delete(out_path) if File.exist?(out_path)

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
  assert_raise("zoom(4-D) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.zoom(GPU::SFloat.new(1, 2, 2, 2), 2, order: 0) }
  assert_raise("gaussian_filter(4-D) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.gaussian_filter(GPU::SFloat.new(1, 2, 2, 2), 1) }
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

  # ---- extended filters, geometric transforms, and 3-D [h, w, c] against SciPy ----
  def ext_make_arr(shape)
    n = shape.reduce(1, :*)
    vals = Array.new(n) { |i| ((i * 37 + 13) % 97) / 8.0 - 5.0 }
    sfloat(shape, vals)
  end

  def ext_shape(s)
    s.split("x").map { |d| d.to_i }
  end

  def ext_call(image, w)
    case w[0]
    when "uniform_filter"
      GPU::Image.uniform_filter(image, ndimage_pair(w[1].to_i, w[2].to_i),
                                mode: w[3].to_sym, cval: w[4].to_f,
                                origin: ndimage_pair(w[5].to_i, w[6].to_i))
    when "median_filter"
      GPU::Image.median_filter(image, ndimage_pair(w[1].to_i, w[2].to_i),
                               mode: w[3].to_sym, cval: w[4].to_f,
                               origin: ndimage_pair(w[5].to_i, w[6].to_i))
    when "shift"
      GPU::Image.shift(image, ndimage_pair(w[1].to_f, w[2].to_f),
                       order: w[3].to_i, mode: w[4].to_sym, cval: w[5].to_f)
    when "rotate"
      GPU::Image.rotate(image, w[1].to_f, reshape: w[2] == "1",
                        order: w[3].to_i, mode: w[4].to_sym, cval: w[5].to_f)
    when "affine_transform"
      mat = [[w[1].to_f, w[2].to_f], [w[3].to_f, w[4].to_f]]
      off = [w[5].to_f, w[6].to_f]
      osh = (w[7].to_i < 0) ? nil : [w[7].to_i, w[8].to_i]
      GPU::Image.affine_transform(image, mat, offset: off, output_shape: osh,
                                  order: w[9].to_i, mode: w[10].to_sym, cval: w[11].to_f)
    when "gaussian_filter"
      radius = w[9, 2].map { |s| s == "-" ? nil : s.to_i }
      GPU::Image.gaussian_filter(image, ndimage_pair(w[1].to_f, w[2].to_f),
                                 order: ndimage_pair(w[3].to_i, w[4].to_i),
                                 mode: ndimage_pair(w[5].to_sym, w[6].to_sym),
                                 cval: w[7].to_f, truncate: w[8].to_f,
                                 radius: ndimage_pair(radius[0], radius[1]))
    when "zoom"
      GPU::Image.zoom(image, ndimage_pair(w[1].to_f, w[2].to_f), order: w[3].to_i,
                      mode: w[4].to_sym, cval: w[5].to_f, grid_mode: w[6] == "1")
    else
      raise "unknown ext op #{w[0]}"
    end
  end

  ext_lines = read_file("#{HERE}/fixtures/ndimage_ext.txt").split("\n")
  assert_equal("ndimage_ext.txt header", "ndimage-ext-fixtures 1", ext_lines[0])
  ext_cases = 0
  ext_lines.each_with_index do |line, n|
    next unless line.start_with?("input ")
    in_shape = ext_shape(line.split(" ")[1])
    call = ext_lines[n + 1].split(" ")[1..-1]
    expect = ext_lines[n + 2].split(" ")
    exp_shape = ext_shape(expect[1])
    tol = expect[2].to_f
    want = expect[3..-1].map { |s| ndimage_float(s) }
    label = "ext #{call.join(' ')} on #{in_shape.inspect}"
    begin
      got = ext_call(ext_make_arr(in_shape), call)
      zero_sign = (call[0] == "zoom" && call[3] == "0")
      ndimage_check(label, got, exp_shape, tol, want, zero_sign)
    rescue => e
      ng(label, "#{e.class}: #{e.message}")
    end
    ext_cases += 1
  end
  assert_true("#{ext_cases} extended SciPy cases", ext_cases > 0)

  # ---- extended ops: deferred batch, 0 host readback, cache reuse ----
  rgb_field = GPU::SFloat.new(24, 32, 3).seq
  GPU::Image.uniform_filter(rgb_field, 3)
  GPU::Image.median_filter(rgb_field, 3)
  GPU::Image.shift(rgb_field, [1.5, -0.5])
  GPU::Image.rotate(rgb_field, 30)
  GPU::Image.affine_transform(rgb_field, [[0.9, 0.1], [-0.1, 0.9]], offset: [0.5, 0.5])
  GPU::Image.gaussian_filter(rgb_field, 1.5)
  GPU::Image.zoom(rgb_field, 0.5, order: 1)
  GPU.sync

  prof = GPU.profile { GPU::Image.uniform_filter(rgb_field, 3) }
  assert_equal("uniform_filter 3-D: 2 dispatches, 0 uploads, only profile wait",
               [["uniform_axis0", "uniform_axis1"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.uniform_filter(rgb_field, [1, 3]) }
  assert_equal("uniform_filter [1, 3]: 1 dispatch", ["uniform_axis1"],
               prof.dispatches.map { |d| d[:label] })
  prof = GPU.profile { GPU::Image.uniform_filter(rgb_field, 1) }
  assert_equal("uniform_filter 1: copy dispatch", ["uniform_copy"],
               prof.dispatches.map { |d| d[:label] })
  prof = GPU.profile { GPU::Image.median_filter(rgb_field, 3) }
  assert_equal("median_filter 3-D: 1 dispatch, 0 uploads, only profile wait",
               [["median_filter"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.shift(rgb_field, [1.5, -0.5]) }
  assert_equal("shift 3-D: 1 dispatch, 0 uploads, only profile wait",
               [["shift"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.rotate(rgb_field, 30) }
  assert_equal("rotate 3-D: 1 dispatch, 0 uploads, only profile wait",
               [["rotate"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.affine_transform(rgb_field, [[0.9, 0.1], [-0.1, 0.9]], offset: [0.5, 0.5]) }
  assert_equal("affine_transform 3-D: 1 dispatch, 0 uploads, only profile wait",
               [["affine_transform"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.gaussian_filter(rgb_field, 1.5) }
  assert_equal("gaussian_filter 3-D: 2 dispatches, 0 uploads, only profile wait",
               [["gaussian_axis0", "gaussian_axis1"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  prof = GPU.profile { GPU::Image.zoom(rgb_field, 0.5, order: 1) }
  assert_equal("zoom 3-D: 1 dispatch, 0 uploads, only profile wait",
               [["zoom"], [:profile], 0],
               [prof.dispatches.map { |d| d[:label] }, prof.waits.map { |w| w[:reason] }, prof.transfers.size])
  GPU.sync

  # Deferred batch chaining without host sync.
  c_chain = rgb_field.uniform_filter(3).median_filter(3).shift([1.0, -1.0]).rotate(90, order: 0)
  assert_true("chained extended ops stay pending in one batch", GPU.pending >= 5, "pending = #{GPU.pending}")
  assert_equal("chained extended ops shape", [32, 24, 3], c_chain.shape)
  GPU.sync

  # ---- extended ops: SFloat instance methods & empty images ----
  assert_equal("SFloat#uniform_filter", GPU::Image.uniform_filter(small, 3).to_a, small.uniform_filter(3).to_a)
  assert_equal("SFloat#median_filter", GPU::Image.median_filter(small, 3).to_a, small.median_filter(3).to_a)
  assert_equal("SFloat#shift", GPU::Image.shift(small, [1.0, -0.5]).to_a, small.shift([1.0, -0.5]).to_a)
  assert_equal("SFloat#rotate", GPU::Image.rotate(small, 90, order: 0).to_a, small.rotate(90, order: 0).to_a)
  assert_equal("SFloat#affine_transform",
               GPU::Image.affine_transform(small, [[1, 0], [0, 1]], offset: [0.5, -0.5]).to_a,
               small.affine_transform([[1, 0], [0, 1]], offset: [0.5, -0.5]).to_a)
  assert_true("UInt8 does not respond to extended methods",
              !u8.respond_to?(:uniform_filter) && !u8.respond_to?(:median_filter) &&
              !u8.respond_to?(:shift) && !u8.respond_to?(:rotate) && !u8.respond_to?(:affine_transform))
  assert_equal("empty [0, 4, 3] gaussian_filter", [0, 4, 3], GPU::SFloat.new(0, 4, 3).gaussian_filter(1.0).shape)
  assert_equal("empty [0, 4, 3] zoom", [0, 2, 3], GPU::SFloat.new(0, 4, 3).zoom(0.5, order: 0).shape)
  assert_equal("empty [0, 4, 3] uniform_filter", [0, 4, 3], GPU::SFloat.new(0, 4, 3).uniform_filter(3).shape)
  assert_equal("empty [0, 4, 3] median_filter", [0, 4, 3], GPU::SFloat.new(0, 4, 3).median_filter(3).shape)
  assert_equal("empty [0, 4, 3] shift", [0, 4, 3], GPU::SFloat.new(0, 4, 3).shift([1, 2]).shape)
  assert_equal("empty [0, 4, 3] rotate", [0, 4, 3], GPU::SFloat.new(0, 4, 3).rotate(45).shape)

  # ---- extended ops: error checks ----
  assert_raise("uniform_filter(4-D) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.uniform_filter(GPU::SFloat.new(1, 2, 2, 2), 3) }
  assert_raise("uniform_filter(size 0) -> ArgumentError", ArgumentError) { GPU::Image.uniform_filter(small, 0) }
  assert_raise("uniform_filter(origin out of range) -> ArgumentError", ArgumentError) { GPU::Image.uniform_filter(small, 3, origin: 2) }
  assert_raise("uniform_filter(uint8) -> TypeError", TypeError) { GPU::Image.uniform_filter(u8, 3) }
  assert_raise("median_filter(12x11 = 132 > 121) -> ArgumentError", ArgumentError) { GPU::Image.median_filter(small, [12, 11]) }
  assert_raise("median_filter(13x10 = 130 > 121) -> ArgumentError", ArgumentError) { GPU::Image.median_filter(small, [13, 10]) }
  assert_raise("median_filter(size 0) -> ArgumentError", ArgumentError) { GPU::Image.median_filter(small, 0) }
  assert_raise("median_filter(origin out of range) -> ArgumentError", ArgumentError) { GPU::Image.median_filter(small, 2, origin: 1) }
  assert_raise("shift(order 2) -> ArgumentError", ArgumentError) { GPU::Image.shift(small, [1, 1], order: 2) }
  assert_raise("shift(order 3) -> ArgumentError", ArgumentError) { GPU::Image.shift(small, [1, 1], order: 3) }
  assert_raise("shift(order 6) -> ArgumentError", ArgumentError) { GPU::Image.shift(small, [1, 1], order: 6) }
  assert_raise("shift(NaN) -> ArgumentError", ArgumentError) { GPU::Image.shift(small, [0.0 / 0.0, 0]) }
  assert_raise("rotate(order 2) -> ArgumentError", ArgumentError) { GPU::Image.rotate(small, 45, order: 2) }
  assert_raise("rotate(inf angle) -> ArgumentError", ArgumentError) { GPU::Image.rotate(small, 1.0 / 0.0) }
  assert_raise("affine_transform(order 4) -> ArgumentError", ArgumentError) { GPU::Image.affine_transform(small, [[1, 0], [0, 1]], order: 4) }
  assert_raise("affine_transform(bad matrix rows) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.affine_transform(small, [[1, 0]]) }
  assert_raise("affine_transform(bad matrix cols) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.affine_transform(small, [[1, 0, 0], [0, 1, 0]]) }
  assert_raise("affine_transform(non-array matrix) -> TypeError", TypeError) { GPU::Image.affine_transform(small, 1) }
  assert_raise("affine_transform(output_shape len 3) -> ArgumentError", ArgumentError) { GPU::Image.affine_transform(small, [[1, 0], [0, 1]], output_shape: [2, 2, 1]) }
  assert_raise("affine_transform(negative output_shape) -> ArgumentError", ArgumentError) { GPU::Image.affine_transform(small, [[1, 0], [0, 1]], output_shape: [-1, 2]) }
  assert_raise("affine_transform(empty->non-empty) -> GPU::ShapeError", GPU::ShapeError) { GPU::Image.affine_transform(GPU::SFloat.new(0, 4), [[1, 0], [0, 1]], output_shape: [2, 2]) }

  # ---- summary ----
  puts
  puts "#{$pass + $fail} tests, #{$pass} passed, #{$fail} failed"
  puts($fail > 0 ? "SOME TESTS FAILED" : "ALL TESTS PASSED")
end
