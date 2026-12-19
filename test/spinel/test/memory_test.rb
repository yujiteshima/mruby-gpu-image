# The arrays that the image functions return, and their temporaries, give
# their device memory back when nothing holds them: the runtime's core calls
# the collect hook when the buffers have grown by GPU.gc_threshold, and the
# finalizer of each array releases its buffer (mruby-gpu-runtime's
# docs/spinel.md, section 5). Every result is checked while the collections
# run: each round must give the bytes of the first. mruby runs this program
# too and must print the same, so it prints what both forms must agree on,
# not the counts that their collectors decide (README.md in test/spinel).
require "gpu_image" if RUBY_ENGINE == "spinel"

GPU.pool_limit = 0      # a freed buffer goes back to the device at once
GC.start

# The device memory of one 64 x 64 GPU::SFloat. The device decides it, so the
# threshold is counted in it.
def unit
  before = GPU.memory[:bytes]
  a = GPU::SFloat.new(64, 64)
  GPU.memory[:bytes] - before
end

one = unit
GPU.gc_threshold = 64 * one
start = GPU.memory[:buffers]
img = GPU::SFloat.new(64, 64).seq      # 0 .. 4095
sobel = GPU::SFloat.cast([[1, 0, -1], [2, 0, -2], [1, 0, -1]])

# The results of the first round. Each is a String or an Array, which no
# collection frees.
colors = img.colormap.encode_png
blurred = img.gaussian_filter(1.5).colormap(:gray, vmin: 0, vmax: 4095).encode_png
edges = GPU::Image.correlate(img, sobel, mode: :nearest).zoom(2, order: 0).to_a
sums = GPU::Image.convolve(img, [[1, 1], [1, 1]]).zoom(0.5, order: 1).colormap(:magma).encode_png

puts "== 300 rounds of the image functions, a collection every 64 arrays"
most = 0
wrong = 0
round = 0
while round < 300
  # Example 1's call: the colormap with the limits from the data, on the GPU.
  wrong += 1 if img.colormap.encode_png != colors
  # Three temporaries each: the filtered image, its colors and their PNG.
  wrong += 1 if img.gaussian_filter(1.5).colormap(:gray, vmin: 0, vmax: 4095).encode_png != blurred
  wrong += 1 if GPU::Image.correlate(img, sobel, mode: :nearest).zoom(2, order: 0).to_a != edges
  wrong += 1 if GPU::Image.convolve(img, [[1, 1], [1, 1]]).zoom(0.5, order: 1).colormap(:magma).encode_png != sums
  n = GPU.memory[:buffers]
  most = n if n > most
  round += 1
end
puts "wrong results: #{wrong}"
puts "most arrays alive, beyond those before: under 200: #{most - start < 200}"

puts "== temporaries as the arguments"
# The image that a function reads is a temporary that only the call holds:
# the binding must keep it while the core runs the collect hook.
wrong = 0
round = 0
while round < 100
  wrong += 1 if GPU::SFloat.new(64, 64).seq.colormap.encode_png != colors
  wrong += 1 if GPU::Image.correlate(GPU::SFloat.new(64, 64).seq, GPU::SFloat.cast([[1, 0, -1], [2, 0, -2], [1, 0, -1]]),
                                     mode: :nearest).zoom(2, order: 0).to_a != edges
  wrong += 1 if GPU::Image.encode_png(GPU::UInt8.new(8, 8).fill(round % 2)) !=
                GPU::Image.encode_png(GPU::UInt8.new(8, 8).fill(round % 2))
  round += 1
end
puts "wrong results: #{wrong}"

puts "== what is left"
img = nil
sobel = nil
GC.start
# The core keeps a few buffers of its own for the filters (src/core/ndimage_gpu.c).
puts "arrays alive, beyond those before: under 16: #{GPU.memory[:buffers] - start < 16}"
