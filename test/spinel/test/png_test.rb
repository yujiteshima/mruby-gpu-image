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

puts "== read_png: the reference images"
["gray16", "rgb16", "noise32", "flat", "gray1", "rgb1",
 "viridis_ramp", "rings", "wave", "viridis_rings"].each do |name|
  got = GPU::Image.read_png(File.join(REFERENCE, name + ".png"))
  show "#{name}: #{got.class} #{got.shape.inspect}, round-trip",
       got.encode_png == reference(name)
end

puts "== read_png: Example 1 round-trip"
frame_read = GPU::Image.read_png(File.join(FORM_OUT, "example1_frame.png"))
show "example1_frame shape", frame_read.shape
show "example1_frame round-trip", frame_read.encode_png == read_file(File.join(FORM_OUT, "example1_frame.png"))
lowpass_read = GPU::Image.read_png(File.join(FORM_OUT, "example1_lowpass.png"))
show "example1_lowpass shape", lowpass_read.shape
show "example1_lowpass round-trip", lowpass_read.encode_png == read_file(File.join(FORM_OUT, "example1_lowpass.png"))

puts "== read_png: dynamic Huffman RGBA (5 filters, multi-IDAT, ancillary + PLTE)"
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
rgba_path = File.join(FORM_OUT, "rgba16_dyn.png")
File.open(rgba_path, "wb") { |f| f.write(rgba16_dyn_png) }
rgba_got = GPU::Image.read_png(rgba_path)
rgba_want = []
y = 0
while y < 16
  row = []
  x = 0
  while x < 16
    row << [(x * 13 + y * 7) & 255, ((x * x + y * 3) ^ (y * 19)) & 255,
            (255 - x * 9 + y * 5) & 255, ((x + y) % 5 != 0) ? 255 : ((x * 29 + y * 11) & 255)]
    x += 1
  end
  rgba_want << row
  y += 1
end
show "rgba16_dyn class", rgba_got.class
show "rgba16_dyn shape", rgba_got.shape
show "rgba16_dyn pixels match", rgba_got.to_a == rgba_want

puts "== read_png: multi-block DEFLATE RGB with Average filter"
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
mb_path = File.join(FORM_OUT, "rgb16x8_avg.png")
File.open(mb_path, "wb") { |f| f.write(rgb16x8_mb_png) }
mb_got = GPU::Image.read_png(mb_path)
mb_want = []
y = 0
while y < 8
  row = []
  x = 0
  while x < 16
    row << [(x * 31 + y * 17) & 255, (x * 31 + y * 17 + 73) & 255, (x * 31 + y * 17 + 146) & 255]
    x += 1
  end
  mb_want << row
  y += 1
end
show "rgb16x8_avg shape", mb_got.shape
show "rgb16x8_avg pixels match", mb_got.to_a == mb_want

puts "== read_png: GPU pipeline integration"
g_loaded = GPU::Image.read_png(File.join(REFERENCE, "gray16.png"))
show "cast and colormap shape", GPU::SFloat.cast(g_loaded).colormap(:viridis).shape

puts "== read_png: 16-bit PNG (GPU::UInt16)"
g16_path = File.join(FORM_OUT, "gray16bit_2x2.png")
File.open(g16_path, "wb") do |f|
  f.write("\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x02\x00\x00\x00\x02" \
          "\x10\x00\x00\x00\x00\x07\x4d\x8e\xbb\x00\x00\x00\x12\x49\x44\x41\x54\x78\xda\x63\x10\x32\x59\x7d" \
          "\x96\x91\xe1\xff\x7f\x06\x00\x10\xc7\x03\xbe\xe0\x37\x83\xa2\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82")
end
g16_got = GPU::Image.read_png(g16_path)
show "16-bit 2x2 class", g16_got.class
show "16-bit 2x2 shape", g16_got.shape
show "16-bit 2x2 pixels", g16_got.to_a
fixtures_dir = File.join(ROOT, "test", "fixtures")
g16_full = GPU::Image.read_png(File.join(fixtures_dir, "gray16bit.png"))
rgb16_full = GPU::Image.read_png(File.join(fixtures_dir, "rgb16bit.png"))
rgba16_full = GPU::Image.read_png(File.join(fixtures_dir, "rgba16bit.png"))
show "gray16bit class/shape", [g16_full.class.to_s, g16_full.shape]
show "rgb16bit class/shape", [rgb16_full.class.to_s, rgb16_full.shape]
show "rgba16bit class/shape", [rgba16_full.class.to_s, rgba16_full.shape]
def sum_all(a)
  list = a.to_a.flatten
  total = 0
  i = 0
  while i < list.size
    total += list[i]
    i += 1
  end
  total
end
show "gray16bit sum", sum_all(g16_full)
show "rgb16bit sum", sum_all(rgb16_full)
show "rgba16bit sum", sum_all(rgba16_full)
