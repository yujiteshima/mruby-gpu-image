# The colormap: GPU::Image.colormaps, GPU::Image.colormap and
# GPU::SFloat#colormap, with the limits given and with the limits that the GPU
# finds in the data, as Example 1's out.colormap does. A result is printed as
# its bytes, which are Integers, and a large one as the CRC-32 of its bytes,
# row by row: an mruby Array holds at most 131072 elements
# (MRB_ARY_LENGTH_MAX), fewer than a 256 x 256 RGB image has bytes.
require "gpu_image" if RUBY_ENGINE == "spinel"

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

def bytes(a)
  a.to_a.flatten
end

# CRC-32 (as in PNG), of a list of bytes.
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

# CRC-32 (as in PNG) of the bytes of a [height, width, 3] GPU::UInt8.
def crc32(img)
  crc = 0xffffffff
  img.to_a.each do |row|
    row.each do |pixel|
      pixel.each { |b| crc = CRC_TABLE[(crc ^ b) & 0xff] ^ (crc >> 8) }
    end
  end
  crc ^ 0xffffffff
end

puts "== The colormaps"
show "GPU::Image.colormaps", GPU::Image.colormaps

puts "== Limits given"
# Eight values in the middles of eight equal parts of [0, 8]: entries 16,
# 48, ..., 240 of each table.
ramp = GPU::SFloat.cast([[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]])
GPU::Image.colormaps.each do |name|
  show "#{name}, vmin 0 and vmax 8", bytes(GPU::Image.colormap(ramp, name, vmin: 0, vmax: 8))
end
show "a String names a colormap too", bytes(GPU::Image.colormap(ramp, "magma", vmin: 0, vmax: 8))
show "vmin == vmax: the first entry", bytes(GPU::Image.colormap(ramp, :gray, vmin: 3, vmax: 3))
show "values beyond the limits: the two ends", bytes(GPU::Image.colormap(ramp, :gray, vmin: 2, vmax: 5))

puts "== Limits from the data"
data = GPU::Image.colormap(ramp)
show "viridis, the GPU finds 0.5 and 7.5", bytes(data)
show "the same as with vmin 0.5 and vmax 7.5",
     bytes(data) == bytes(GPU::Image.colormap(ramp, :viridis, vmin: 0.5, vmax: 7.5))
show "a name of nil is viridis", bytes(GPU::Image.colormap(ramp, nil)) == bytes(data)
show "vmin 2.5 only: vmax is the largest value", bytes(GPU::Image.colormap(ramp, :gray, vmin: 2.5))
show "vmax 4.5 only: vmin is the smallest value", bytes(GPU::Image.colormap(ramp, :gray, vmax: 4.5))
# NaN is black, and the infinities are the two ends; the limits come from
# the finite values.
nan = 0.0 / 0.0
inf = 1.0 / 0.0
special = GPU::SFloat.cast([[nan, 1.0, inf, -inf, 2.0]])
show "NaN, 1, Infinity, -Infinity, 2", bytes(GPU::Image.colormap(special, :gray))
show "no finite value, vmax 1", bytes(GPU::Image.colormap(GPU::SFloat.cast([[nan, inf]]), :gray, vmax: 1))
show "no finite value at all", bytes(GPU::Image.colormap(GPU::SFloat.cast([[nan, nan]]), :gray))

puts "== The result"
show "class", data.class
show "shape", data.shape
empty = GPU::Image.colormap(GPU::SFloat.new(0, 4))
show "of a [0, 4] image: class", empty.class
show "of a [0, 4] image: shape", empty.shape

puts "== GPU::SFloat#colormap"
show "ramp.colormap", bytes(ramp.colormap) == bytes(data)
show "ramp.colormap(:plasma, vmin: 0, vmax: 8)", bytes(ramp.colormap(:plasma, vmin: 0, vmax: 8))

puts "== Example 1's size: 256 x 256, limits from the data"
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
frame = GPU::SFloat.cast(values).reshape(256, 256)
lut = frame.colormap
show "shape", lut.shape
show "CRC-32 of the bytes", crc32(lut)
show "the same as with vmin 0 and vmax 250", lut.to_a == frame.colormap(:viridis, vmin: 0, vmax: 250).to_a
