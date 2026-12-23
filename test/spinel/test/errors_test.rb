# Every error that the bindings raise, and those of the core that they pass
# on: the class and the message, which must be the same in both forms. Left
# out, because the two forms cannot print them alike: a message that prints a
# Float with more digits than float32 data has (mruby prints 15 digits, Spinel
# the shortest that reads back), a wrong number of arguments or an unknown
# keyword (Spinel refuses those when it compiles), and an errno whose text
# differs between systems (writing to a directory is EISDIR on Linux and
# EEXIST on macOS). README.md, "The Spinel form", lists them.
require "gpu_image" if RUBY_ENGINE == "spinel"

def try(label)
  yield
  puts "#{label}: no error"
rescue => e
  puts "#{label}: #{e.class}: #{e.message}"
end

img = GPU::SFloat.new(4, 5).seq(1)
u8 = GPU::UInt8.new(2, 2).fill(7)
i32 = GPU::Int32.new(2, 2)
cube = GPU::SFloat.new(2, 2, 2)
spectrum = GPU::SFloat.new(4, 4).seq.fft2
copy = img.dup
big = 2**64

puts "== colormap"
try("nil") { GPU::Image.colormap(nil) }
try("GPU::UInt8") { GPU::Image.colormap(u8) }
try("a complex array") { GPU::Image.colormap(spectrum) }
try("an array without a buffer (dup)") { GPU::Image.colormap(copy) }
try("three dimensions") { GPU::Image.colormap(cube) }
try("one dimension") { GPU::Image.colormap(GPU::SFloat.new(3)) }
try("name 1") { GPU::Image.colormap(img, 1) }
try("name :jet") { GPU::Image.colormap(img, :jet) }
try("name \"jet\"") { GPU::Image.colormap(img, "jet") }
try("a bad name before a bad limit") { GPU::Image.colormap(img, :jet, vmin: "0") }
try("vmin \"0\"") { GPU::Image.colormap(img, vmin: "0") }
try("vmax :one") { GPU::Image.colormap(img, vmax: :one) }
try("vmin 2**64") { GPU::Image.colormap(img, vmin: big) }
try("vmin Infinity") { GPU::Image.colormap(img, vmin: 1.0 / 0.0) }
try("vmin -Infinity") { GPU::Image.colormap(img, vmin: -1.0 / 0.0) }
try("vmax NaN") { GPU::Image.colormap(img, vmax: 0.0 / 0.0) }
try("vmin 1e39") { GPU::Image.colormap(img, vmin: 1.0e39) }
try("vmin 2, vmax 1") { GPU::Image.colormap(img, vmin: 2, vmax: 1) }
try("vmin 100 above the data") { GPU::Image.colormap(img, vmin: 100) }
try("vmax -10 below the data") { GPU::Image.colormap(img, vmax: -10) }
try("GPU::SFloat#colormap(:jet)") { img.colormap(:jet) }

puts "== encode_png and write_png"
try("encode_png(nil)") { GPU::Image.encode_png(nil) }
try("encode_png(GPU::SFloat)") { GPU::Image.encode_png(img) }
try("encode_png(GPU::Int32)") { GPU::Image.encode_png(i32) }
try("encode_png(an array without a buffer)") { GPU::Image.encode_png(u8.dup) }
try("encode_png([2, 2, 4])") { GPU::Image.encode_png(GPU::UInt8.new(2, 2, 4)) }
try("encode_png([0, 2])") { GPU::Image.encode_png(GPU::UInt8.new(0, 2)) }
try("encode_png([2, 0, 3])") { GPU::Image.encode_png(GPU::UInt8.new(2, 0, 3)) }
try("encode_png([2])") { GPU::Image.encode_png(GPU::UInt8.new(2)) }
try("encode_png([1, 2, 3, 1])") { GPU::Image.encode_png(GPU::UInt8.new(1, 2, 3, 1)) }
try("write_png to a missing directory") { GPU::Image.write_png("/nonexistent-dir/x.png", u8) }
try("write_png(1, ...)") { GPU::Image.write_png(1, u8) }
try("write_png(nil, ...)") { GPU::Image.write_png(nil, u8) }
try("write_png(:x, ...)") { GPU::Image.write_png(:x, u8) }
try("write_png with a NUL in the path") { GPU::Image.write_png("x\0.png", u8) }
try("write_png(path, GPU::SFloat)") { GPU::Image.write_png("/nonexistent-dir/x.png", img) }
try("write_png(path, [2, 2, 2])") { GPU::Image.write_png("/nonexistent-dir/x.png", GPU::UInt8.new(2, 2, 2)) }
try("GPU::UInt8#write_png to a missing directory") { u8.write_png("/nonexistent-dir/x.png") }

puts "== read_png"
try("read_png missing file") { GPU::Image.read_png("/nonexistent-dir/x.png") }
try("read_png(1)") { GPU::Image.read_png(1) }
try("read_png(nil)") { GPU::Image.read_png(nil) }
try("read_png(:x)") { GPU::Image.read_png(:x) }
try("read_png with a NUL in the path") { GPU::Image.read_png("x\0.png") }

def find_err_root
  candidates = [File.join(File.dirname(__FILE__), "..", "..", ".."), ".", File.join("..", "..")]
  candidates.each do |dir|
    return dir if File.exist?(File.join(dir, "test", "reference", "gray16.png"))
  end
  raise "test/reference/ is not there"
end

err_out = File.join(find_err_root, "test", "spinel", "out")
Dir.mkdir(err_out) unless Dir.exist?(err_out)
err_file = File.join(err_out, "err_" + RUBY_ENGINE + ".bin")

def try_png(label, path, bytes)
  File.open(path, "wb") { |f| f.write(bytes) }
  try(label) { GPU::Image.read_png(path) }
end

begin
  try_png("read_png empty file", err_file, "")
  try_png("read_png bad signature", err_file, "not a png")
  try_png("read_png truncated header", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00")
  try_png("read_png missing IEND", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\xd3\x94\x53\x4a")
  try_png("read_png bad CRC", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\xd3\x94\x53\x4b\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png bad Adler-32", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00" \
          "\x81\x00\x81\xa4\x93\x63\xdc\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png bad zlib header", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x02\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\xd1\xc3\xca\xe6\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png zlib FDICT", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x20\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\x7d\xc4\x60\xc3\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png bad filter byte", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xad\x07\x00\x00" \
          "\x8b\x00\x85\xfc\x51\x0d\xb4\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png 4-bit depth", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x04\x00\x00\x00\x00\xff\x8e\x76\x54\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\x08\x00\x00\x00" \
          "\x52\x00\x51\xf7\x21\xd9\xb7\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png interlaced", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x01\x4d\x79\xab\xc3\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\xd3\x94\x53\x4a\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png indexed color type", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x03\x00\x00\x00\x28\xcb\x34\xbb\x00\x00\x00\x03\x50\x4c\x54\x45\x00\x00\x00\xa7\x7a\x3d\xda" \
          "\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00\x81\x00\x80\xd3\x94\x53\x4a\x00\x00" \
          "\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png gray+alpha color type", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02\x00\x00\x00\x0b\x49\x44\x41\x54\x78\x9c\x63\xa8\xff\x0f\x00" \
          "\x02\x00\x01\x7f\xff\xd1\xc9\x49\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png unknown critical chunk", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01" \
          "\x08\x00\x00\x00\x00\x3a\x7e\x9b\x55\x00\x00\x00\x01\x46\x4f\x4f\x42\x01\x1c\x68\xc5\x73\x00\x00" \
          "\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00\x81\x00\x80\xd3\x94\x53\x4a\x00\x00\x00\x00" \
          "\x49\x45\x4e\x44\xae\x42\x60\x82")
  try_png("read_png huge dimensions", err_file,
          "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x01\x86\xa0\x00\x01\x86\xa0" \
          "\x08\x06\x00\x00\x00\xa8\x52\x0b\xc8\x00\x00\x00\x0a\x49\x44\x41\x54\x78\x9c\x63\xa8\x07\x00\x00" \
          "\x81\x00\x80\xd3\x94\x53\x4a\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
ensure
  File.delete(err_file) if File.exist?(err_file)
end

puts "== gaussian_filter"
try("nil") { GPU::Image.gaussian_filter(nil, 1.0) }
try("GPU::UInt8") { GPU::Image.gaussian_filter(u8, 1.0) }
try("a complex array") { GPU::Image.gaussian_filter(spectrum, 1.0) }
try("an array without a buffer (dup)") { GPU::Image.gaussian_filter(copy, 1.0) }
try("four dimensions") { GPU::Image.gaussian_filter(GPU::SFloat.new(1, 2, 2, 2), 1.0) }
try("sigma \"1\"") { GPU::Image.gaussian_filter(img, "1") }
try("sigma 2**64") { GPU::Image.gaussian_filter(img, big) }
try("sigma of three") { GPU::Image.gaussian_filter(img, [1, 2, 3]) }
try("sigma -1") { GPU::Image.gaussian_filter(img, -1) }
try("sigma NaN") { GPU::Image.gaussian_filter(img, 0.0 / 0.0) }
# A NaN may have its sign bit set, which %g prints as -nan with glibc; the
# core prints every NaN as nan. Spinel's 0.0 / 0.0 has the bit on x86-64.
# mruby makes both of these the positive NaN: 4.0.0's word boxing makes
# every NaN positive, and 3.4.0's -@ is 0 - self.
try("sigma -NaN") { GPU::Image.gaussian_filter(img, -(0.0 / 0.0)) }
# A weight that the core computes as NaN, from 0 * inf: on x86-64 it has
# the bit, in both forms.
try("weight NaN") { GPU::Image.gaussian_filter(img, 1.0e-10, order: 32, radius: 1) }
try("order 1.5") { GPU::Image.gaussian_filter(img, 1.0, order: 1.5) }
try("order nil") { GPU::Image.gaussian_filter(img, 1.0, order: nil) }
try("order 2**64") { GPU::Image.gaussian_filter(img, 1.0, order: big) }
try("order 40") { GPU::Image.gaussian_filter(img, 1.0, order: 40) }
try("order 10**12") { GPU::Image.gaussian_filter(img, 1.0, order: 1000000000000) }
try("order -10**12") { GPU::Image.gaussian_filter(img, 1.0, order: -1000000000000) }
try("order [0, -1]") { GPU::Image.gaussian_filter(img, 1.0, order: [0, -1]) }
try("mode :foo") { GPU::Image.gaussian_filter(img, 1.0, mode: :foo) }
try("mode of 50 letters") { GPU::Image.gaussian_filter(img, 1.0, mode: "y" * 50) }
try("mode 1") { GPU::Image.gaussian_filter(img, 1.0, mode: 1) }
try("mode nil") { GPU::Image.gaussian_filter(img, 1.0, mode: nil) }
try("mode [:wrap, :bad]") { GPU::Image.gaussian_filter(img, 1.0, mode: [:wrap, :bad]) }
try("radius -2") { GPU::Image.gaussian_filter(img, 1.0, radius: -2) }
try("radius -10**15") { GPU::Image.gaussian_filter(img, 1.0, radius: -1000000000000000) }
try("radius 40000") { GPU::Image.gaussian_filter(img, 1.0, radius: 40000) }
try("radius 10**12") { GPU::Image.gaussian_filter(img, 1.0, radius: 1000000000000) }
try("radius \"2\"") { GPU::Image.gaussian_filter(img, 1.0, radius: "2") }
try("radius [1, -1]") { GPU::Image.gaussian_filter(img, 1.0, radius: [1, -1]) }
try("radius of three") { GPU::Image.gaussian_filter(img, 1.0, radius: [1, 2, 3]) }
try("cval 1e39") { GPU::Image.gaussian_filter(img, 1.0, cval: 1.0e39) }
try("cval \"0\"") { GPU::Image.gaussian_filter(img, 1.0, cval: "0") }
try("cval nil") { GPU::Image.gaussian_filter(img, 1.0, cval: nil) }
try("truncate Infinity") { GPU::Image.gaussian_filter(img, 1.0, truncate: 1.0 / 0.0) }
try("truncate :x") { GPU::Image.gaussian_filter(img, 1.0, truncate: :x) }
try("sigma 1e9") { GPU::Image.gaussian_filter(img, 1.0e9) }
try("truncate -10") { GPU::Image.gaussian_filter(img, 1.0, truncate: -10) }
try("sigma 0.01, order 32") { GPU::Image.gaussian_filter(img, 0.01, order: 32) }
try("GPU::SFloat#gaussian_filter(-1)") { img.gaussian_filter(-1) }

puts "== correlate and convolve"
[:correlate, :convolve].each do |fn|
  run = lambda do |image, weights, origin|
    if fn == :correlate
      origin.nil? ? GPU::Image.correlate(image, weights) : GPU::Image.correlate(image, weights, origin: origin)
    else
      origin.nil? ? GPU::Image.convolve(image, weights) : GPU::Image.convolve(image, weights, origin: origin)
    end
  end
  try("#{fn}: nil image") { run.call(nil, [[1]], nil) }
  try("#{fn}: GPU::UInt8 image") { run.call(u8, [[1]], nil) }
  try("#{fn}: nil weights") { run.call(img, nil, nil) }
  try("#{fn}: [] weights") { run.call(img, [], nil) }
  try("#{fn}: flat weights") { run.call(img, [1, 2], nil) }
  try("#{fn}: ragged weights") { run.call(img, [[1, 2], [3]], nil) }
  try("#{fn}: a row that is no Array") { run.call(img, [[1, 2], 3], nil) }
  try("#{fn}: a Symbol weight") { run.call(img, [[1, :x]], nil) }
  try("#{fn}: a weight of 2**64") { run.call(img, [[1, big]], nil) }
  try("#{fn}: a weight of 1e39") { run.call(img, [[1, 1.0e39]], nil) }
  try("#{fn}: origin 5") { run.call(img, [[1]], 5) }
  try("#{fn}: origin 10**12") { run.call(img, [[1]], 1000000000000) }
  try("#{fn}: origin 1, two weights") { run.call(img, [[1, 2]], 1) }
  try("#{fn}: origin of three") { run.call(img, [[1]], [0, 0, 0]) }
  try("#{fn}: origin 0.5") { run.call(img, [[1]], 0.5) }
  try("#{fn}: 70000 columns") { run.call(img, [Array.new(70000, 1)], nil) }
  row = Array.new(5000, 1)
  try("#{fn}: 5000 x 5000 weights") { run.call(img, Array.new(5000, row), nil) }
  try("#{fn}: GPU::SFloat weights of one dimension") { run.call(img, GPU::SFloat.new(3), nil) }
  try("#{fn}: GPU::SFloat weights of three dimensions") { run.call(img, GPU::SFloat.new(1, 1, 3), nil) }
  try("#{fn}: GPU::UInt8 weights") { run.call(img, u8, nil) }
  try("#{fn}: complex weights") { run.call(img, spectrum, nil) }
  try("#{fn}: weights without a buffer (dup)") { run.call(img, GPU::SFloat.new(1, 2).dup, nil) }
  try("#{fn}: GPU::SFloat weights, origin 5") { run.call(img, GPU::SFloat.new(2, 2).fill(1), 5) }
  try("#{fn}: GPU::SFloat weights of 70000 columns") { run.call(img, GPU::SFloat.new(1, 70000), nil) }
end
try("correlate: origin nil") { GPU::Image.correlate(img, [[1]], origin: nil) }
try("correlate: origin [0, nil]") { GPU::Image.correlate(img, [[1]], origin: [0, nil]) }
try("correlate: mode nil") { GPU::Image.correlate(img, [[1]], mode: nil) }
try("correlate: mode :nope") { GPU::Image.correlate(img, [[1]], mode: :nope) }
try("correlate: mode 3") { GPU::Image.correlate(img, [[1]], mode: 3) }
try("convolve: cval \"0\"") { GPU::Image.convolve(img, [[1]], cval: "0") }
try("convolve: cval -1e39") { GPU::Image.convolve(img, [[1]], mode: :constant, cval: -1.0e39) }
try("correlate: a [0, 3] image, a weight of 1e39") { GPU::Image.correlate(GPU::SFloat.new(0, 3), [[1.0e39]]) }

puts "== zoom"
try("nil") { GPU::Image.zoom(nil, 2) }
try("GPU::UInt8") { GPU::Image.zoom(u8, 2, order: 0) }
try("four dimensions") { GPU::Image.zoom(GPU::SFloat.new(1, 2, 2, 2), 2, order: 0) }
try("no order: 3, the default") { GPU::Image.zoom(img, 2) }
try("order nil") { GPU::Image.zoom(img, 2, order: nil) }
try("order 3") { GPU::Image.zoom(img, 2, order: 3) }
try("order 7") { GPU::Image.zoom(img, 2, order: 7) }
try("order -1") { GPU::Image.zoom(img, 2, order: -1) }
try("order 10**12") { GPU::Image.zoom(img, 2, order: 1000000000000) }
try("order 1.0") { GPU::Image.zoom(img, 2, order: 1.0) }
try("order 2**64") { GPU::Image.zoom(img, 2, order: big) }
try("mode :bogus") { GPU::Image.zoom(img, 2, order: 0, mode: :bogus) }
try("mode :bogus, order 9") { GPU::Image.zoom(img, 2, order: 9, mode: :bogus) }
try("cval 1e39") { GPU::Image.zoom(img, 2, order: 0, cval: 1.0e39) }
try("cval \"0\"") { GPU::Image.zoom(img, 2, order: 0, cval: "0") }
try("cval nil") { GPU::Image.zoom(img, 2, order: 0, cval: nil) }
try("mode nil") { GPU::Image.zoom(img, 2, order: 0, mode: nil) }
try("zoom nil") { GPU::Image.zoom(img, nil, order: 0) }
try("zoom -1") { GPU::Image.zoom(img, -1, order: 0) }
try("zoom NaN") { GPU::Image.zoom(img, 0.0 / 0.0, order: 0) }
try("zoom \"2\"") { GPU::Image.zoom(img, "2", order: 0) }
try("zoom [2, :x]") { GPU::Image.zoom(img, [2, :x], order: 0) }
try("zoom of three") { GPU::Image.zoom(img, [1, 2, 3], order: 0) }
try("zoom 3e6") { GPU::Image.zoom(GPU::SFloat.new(4, 5), 3.0e6, order: 0) }
try("zoom [1, 4e6]") { GPU::Image.zoom(img, [1, 4000000], order: 0) }
try("GPU::SFloat#zoom(2): order 3 given") { img.zoom(2) }

puts "== extended filters and geometric transforms"
try("uniform_filter(4-D)") { GPU::Image.uniform_filter(GPU::SFloat.new(1, 2, 2, 2), 3) }
try("uniform_filter(size 0)") { GPU::Image.uniform_filter(img, 0) }
try("uniform_filter(origin 2 for size 3)") { GPU::Image.uniform_filter(img, 3, origin: 2) }
try("median_filter(12x11 > 121)") { GPU::Image.median_filter(img, [12, 11]) }
try("median_filter(size 0)") { GPU::Image.median_filter(img, 0) }
try("median_filter(origin 1 for size 2)") { GPU::Image.median_filter(img, 2, origin: 1) }
try("shift(order 2)") { GPU::Image.shift(img, [1, 1], order: 2) }
try("shift(order 7)") { GPU::Image.shift(img, [1, 1], order: 7) }
try("shift(NaN)") { GPU::Image.shift(img, [0.0 / 0.0, 0]) }
try("rotate(order 3)") { GPU::Image.rotate(img, 45, order: 3) }
try("rotate(Infinity)") { GPU::Image.rotate(img, 1.0 / 0.0) }
try("affine_transform(order 4)") { GPU::Image.affine_transform(img, [[1, 0], [0, 1]], order: 4) }
try("affine_transform(1 row)") { GPU::Image.affine_transform(img, [[1, 0]]) }
try("affine_transform(3 cols)") { GPU::Image.affine_transform(img, [[1, 0, 0], [0, 1, 0]]) }
try("affine_transform(non-array matrix)") { GPU::Image.affine_transform(img, 1) }
try("affine_transform(output_shape 3 elems)") { GPU::Image.affine_transform(img, [[1, 0], [0, 1]], output_shape: [2, 2, 1]) }
try("affine_transform(negative output_shape)") { GPU::Image.affine_transform(img, [[1, 0], [0, 1]], output_shape: [-1, 2]) }
