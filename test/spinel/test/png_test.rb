# PNG: GPU::Image.encode_png and write_png, and GPU::UInt8#encode_png and
# #write_png. The images are test/image_test.rb's reference images, made from
# the same formulas. Each is encoded and compared byte for byte with its
# test/reference/*.png, which tools/check_png.py checks with decoders that
# this gem did not write, and written with write_png to out/<form>/ of
# test/spinel (git ignores out/), where cmp_png.sh compares the files with
# cmp. Then Example 1's two calls at its sizes: frame.write_png of a 640 x 480
# grey frame, and out.colormap.write_png of a 256 x 256 image with the limits
# from the data. Those two files are printed as their size and their CRC-32,
# and cmp_png.sh compares the files of the two forms where both ran.
require "gpu_image" if RUBY_ENGINE == "spinel"

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

# The root of the repository: from this file's path where that is there
# (spin test, and mruby in CI), else from the directory that the program
# runs in, the root or test/spinel. A pack's __FILE__ is the path on the
# machine that made the pack.
def find_root
  candidates = [File.join(File.dirname(__FILE__), "..", "..", ".."), ".", File.join("..", "..")]
  candidates.each do |dir|
    return dir if File.exist?(File.join(dir, "test", "reference", "gray16.png"))
  end
  raise "test/reference/ is not there: run this from the root of the repository or from test/spinel"
end

ROOT = find_root
REFERENCE = File.join(ROOT, "test", "reference")
OUT = File.join(ROOT, "test", "spinel", "out")
Dir.mkdir(OUT) unless Dir.exist?(OUT)
FORM_OUT = File.join(OUT, RUBY_ENGINE)
Dir.mkdir(FORM_OUT) unless Dir.exist?(FORM_OUT)

def read_file(path)
  File.open(path, "rb") { |f| f.read }
end

def reference(name)
  read_file(File.join(REFERENCE, name + ".png"))
end

# CRC-32 (as in PNG), of a String's bytes. They are read one at a time: an
# mruby Array holds at most 131072 elements (MRB_ARY_LENGTH_MAX).
CRC_TABLE = []
n = 0
while n < 256
  c = n
  k = 0
  while k < 8
    c = (c & 1) == 1 ? (0xedb88320 ^ (c >> 1)) : (c >> 1)
    k += 1
  end
  CRC_TABLE << c
  n += 1
end

def crc32(s)
  crc = 0xffffffff
  n = s.bytesize
  i = 0
  while i < n
    crc = CRC_TABLE[(crc ^ s.getbyte(i)) & 0xff] ^ (crc >> 8)
    i += 1
  end
  crc ^ 0xffffffff
end

# encode_png of an image, against its reference file, and the file that
# write_png writes, for cmp_png.sh.
def check(name, img)
  png = GPU::Image.encode_png(img)
  show "#{name}: #{png.bytesize} bytes, the reference file", png == reference(name)
  path = File.join(FORM_OUT, name + ".png")
  show "#{name}: write_png returns", GPU::Image.write_png(path, img)
end

puts "== encode_png: the reference images"
values = []
i = 0
while i < 256
  values << i
  i += 1
end
gray16 = GPU::UInt8.cast(values).reshape(16, 16)
check "gray16", gray16

values = []
y = 0
while y < 16
  x = 0
  while x < 16
    values << x * 17 << y * 17 << (x ^ y) * 17
    x += 1
  end
  y += 1
end
rgb16 = GPU::UInt8.cast(values).reshape(16, 16, 3)
check "rgb16", rgb16

values = []
state = 1
i = 0
while i < 1024
  state = (state * 1103515245 + 12345) & 0x7fffffff
  values << ((state >> 16) & 0xff)
  i += 1
end
check "noise32", GPU::UInt8.cast(values).reshape(32, 32)

check "flat", GPU::UInt8.new(64, 512).fill(7)
gray1 = GPU::UInt8.cast([[200]])
check "gray1", gray1
check "rgb1", GPU::UInt8.cast([[[10, 20, 30]]])

# Each value sits in the middle of its table entry: x + 0.5 of 256 steps.
values = []
y = 0
while y < 16
  x = 0
  while x < 256
    values << x
    x += 1
  end
  y += 1
end
check "viridis_ramp", GPU::Image.colormap(GPU::SFloat.cast(values).reshape(16, 256), :viridis,
                                          vmin: -0.5, vmax: 255.5)

values = []
y = 0
while y < 200
  x = 0
  while x < 200
    values << (((x * x + y * y) >> 5) & 255)
    x += 1
  end
  y += 1
end
check "rings", GPU::UInt8.cast(values).reshape(200, 200)

values = []
y = 0
while y < 120
  x = 0
  while x < 160
    values << ((x * 37 + y * 2) & 255)
    x += 1
  end
  y += 1
end
check "wave", GPU::UInt8.cast(values).reshape(120, 160)

values = []
y = 0
while y < 160
  x = 0
  while x < 160
    values << ((((x - 80) * (x - 80) + (y - 80) * (y - 80)) >> 5) & 255)
    x += 1
  end
  y += 1
end
check "viridis_rings", GPU::Image.colormap(GPU::SFloat.cast(values).reshape(160, 160), :viridis,
                                           vmin: -0.5, vmax: 255.5)

puts "== GPU::UInt8#encode_png"
show "gray16.encode_png is the reference", gray16.encode_png == reference("gray16")

puts "== write_png"
path = File.join(FORM_OUT, "in_place.png")
show "write_png(rgb16) returns", GPU::Image.write_png(path, rgb16)
show "the file is the reference", read_file(path) == reference("rgb16")
# Written over in place: a smaller file cuts the old one to its length.
show "write_png(gray1) over it returns", GPU::Image.write_png(path, gray1)
show "the file's size", File.size(path)
show "the file is the reference", read_file(path) == reference("gray1")
show "rgb16.write_png returns", rgb16.write_png(path)
show "the file is the reference", read_file(path) == reference("rgb16")

puts "== Example 1: frame.write_png, a grey frame of 640 x 480"
# The luma of make_frames.rb's frame 0, with integer arithmetic only.
def noise(x, y)
  h = (x * 374761393 + y * 668265263) & 0xffffffff
  h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
  h ^ (h >> 16)
end

def disc(x, y, cx, cy, radius, peak)
  d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
  r2 = radius * radius
  d2 < r2 ? peak * (r2 - d2) / r2 : 0
end

def luma(x, y)
  v = 50 + x * 50 / 640 + y * 30 / 480
  v += disc(x, y, 260, 200, 70, 90)
  v += disc(x, y, 390, 290, 45, 70)
  v += 60 if x >= 330 && x < 400 && y >= 140 && y < 190
  v += ((x + y) & 3) < 2 ? 14 : -14
  v += noise(x, y) % 25 - 12
  v < 0 ? 0 : (v > 255 ? 255 : v)
end

rows = []
y = 0
while y < 480
  row = []
  x = 0
  while x < 640
    row << luma(x, y)
    x += 1
  end
  rows << row
  y += 1
end
frame = GPU::UInt8.cast(rows)
path = File.join(FORM_OUT, "example1_frame.png")
written = frame.write_png(path)
file = read_file(path)
show "bytes written", written
show "the file's size", file.bytesize
show "CRC-32 of the file", crc32(file)
show "the file is encode_png's", file == frame.encode_png

puts "== Example 1: out.colormap.write_png, 256 x 256 with the limits from the data"
values = []
y = 0
while y < 256
  x = 0
  while x < 256
    values << (x * x + 3 * y) % 251
    x += 1
  end
  y += 1
end
out = GPU::SFloat.cast(values).reshape(256, 256)
path = File.join(FORM_OUT, "example1_lowpass.png")
written = out.colormap.write_png(path)
file = read_file(path)
show "bytes written", written
show "the file's size", file.bytesize
show "CRC-32 of the file", crc32(file)
show "the same file as with vmin 0 and vmax 250",
     file == out.colormap(:viridis, vmin: 0, vmax: 250).encode_png
