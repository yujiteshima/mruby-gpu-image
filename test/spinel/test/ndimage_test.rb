# gaussian_filter, correlate, convolve and zoom, and GPU::SFloat's
# gaussian_filter and zoom. A result that float32 holds exactly (integer
# weights on integer pixels, zoom with order 0, linear zoom at quarter steps)
# is printed as Integers. gaussian_filter's results are not whole, so they are
# compared with the same filter in float64 on the host, and with the results
# of arguments that must give the same, and only the answers are printed.
require "gpu_image" if RUBY_ENGINE == "spinel"

def show(label, value)
  puts "#{label}: #{value.inspect}"
end

# The elements times `scale`, which makes them whole, as Integers.
def ints(a, scale)
  list = a.to_a.flatten
  out = []
  i = 0
  while i < list.size
    out << (list[i] * scale).round
    i += 1
  end
  out
end

def same(a, b)
  a.to_a.flatten == b.to_a.flatten
end

img = GPU::SFloat.new(4, 5).seq(1)    # 1 .. 20, row after row

puts "== correlate and convolve, weights given as numbers"
w3 = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
show "correlate 3x3, mode reflect", ints(GPU::Image.correlate(img, w3), 1)
show "convolve 3x3, mode reflect", ints(GPU::Image.convolve(img, w3), 1)
[:reflect, :nearest, :mirror, :wrap, :constant].each do |mode|
  show "correlate 3x3, mode #{mode}", ints(GPU::Image.correlate(img, w3, mode: mode), 1)
end
show "correlate 3x3, mode constant, cval 2", ints(GPU::Image.correlate(img, w3, mode: :constant, cval: 2), 1)
show "correlate 3x3, mode \"grid-wrap\" is wrap",
     same(GPU::Image.correlate(img, w3, mode: "grid-wrap"), GPU::Image.correlate(img, w3, mode: :wrap))
show "correlate 3x3, origin [-1, 1]", ints(GPU::Image.correlate(img, w3, origin: [-1, 1]), 1)
show "convolve 3x3, origin 1", ints(GPU::Image.convolve(img, w3, origin: 1), 1)
show "correlate 2x2", ints(GPU::Image.correlate(img, [[1, 2], [3, 4]]), 1)
show "convolve 1x3 of Floats", ints(GPU::Image.convolve(img, [[0.5, 1.0, -0.25]]), 4)
show "correlate 1x1", ints(GPU::Image.correlate(img, [[2]]), 1)
show "correlate 5x7, larger than the image", ints(GPU::Image.correlate(img, [[1, 0, 0, 0, 0, 0, 1]] * 5), 1)
show "convolve [0, 3] image", GPU::Image.convolve(GPU::SFloat.new(0, 3), [[1, 2]]).shape

puts "== correlate and convolve, weights given as a GPU::SFloat"
ws = GPU::SFloat.cast([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
show "correlate with a GPU::SFloat", ints(GPU::Image.correlate(img, ws), 1)
show "convolve with a GPU::SFloat", ints(GPU::Image.convolve(img, ws, mode: :nearest), 1)
show "the same as with the numbers",
     same(GPU::Image.correlate(img, ws), GPU::Image.correlate(img, [[1, 0, -1], [2, 0, -2], [1, 0, -1]]))

puts "== zoom"
show "zoom 2, order 0", ints(GPU::Image.zoom(img, 2, order: 0), 1)
show "zoom 0.5, order 0", ints(GPU::Image.zoom(img, 0.5, order: 0), 1)
show "zoom [2, 1], order 0, shape", GPU::Image.zoom(img, [2, 1], order: 0).shape
show "zoom 2, order 1, grid_mode, mode nearest", ints(GPU::Image.zoom(img, 2, order: 1, grid_mode: true, mode: :nearest), 4)
show "zoom 2, order 1, grid_mode, mode grid-constant, cval 4",
     ints(GPU::Image.zoom(img, 2, order: 1, grid_mode: true, mode: "grid-constant", cval: 4), 4)
show "zoom 1.5, order 0, mode wrap", ints(GPU::Image.zoom(img, 1.5, order: 0, mode: :wrap), 1)
show "zoom 0, order 0, shape", GPU::Image.zoom(img, 0, order: 0).shape
show "grid_mode: nil is false",
     same(GPU::Image.zoom(img, 2, order: 1, grid_mode: nil), GPU::Image.zoom(img, 2, order: 1))
show "img.zoom(2, order: 0)", same(img.zoom(2, order: 0), GPU::Image.zoom(img, 2, order: 0))

puts "== gaussian_filter"
show "sigma 0 copies", ints(GPU::Image.gaussian_filter(img, 0), 1)

# SciPy's Gaussian of order 0 (_gaussian_kernel1d) and gaussian_filter with
# mode reflect, in float64: axis 0, then axis 1.
def kernel(sigma, radius)
  w = []
  sum = 0.0
  x = -radius
  while x <= radius
    v = Math.exp(-0.5 / (sigma * sigma) * x * x)
    w << v
    sum += v
    x += 1
  end
  i = 0
  while i < w.size
    w[i] = w[i] / sum
    i += 1
  end
  w
end

def reflect(i, n)
  m = i % (2 * n)
  m < n ? m : 2 * n - m - 1
end

def host_gaussian(rows, sigma)
  radius = (4.0 * sigma + 0.5).to_i
  w = kernel(sigma, radius)
  h = rows.size
  wd = rows[0].size
  mid = []
  y = 0
  while y < h
    row = []
    x = 0
    while x < wd
      s = 0.0
      k = -radius
      while k <= radius
        s += w[k + radius] * rows[reflect(y + k, h)][x]
        k += 1
      end
      row << s
      x += 1
    end
    mid << row
    y += 1
  end
  out = []
  y = 0
  while y < h
    row = []
    x = 0
    while x < wd
      s = 0.0
      k = -radius
      while k <= radius
        s += w[k + radius] * mid[y][reflect(x + k, wd)]
        k += 1
      end
      row << s
      x += 1
    end
    out << row
    y += 1
  end
  out
end

def close_to(a, rows, tolerance)
  got = a.to_a
  far = 0
  y = 0
  while y < rows.size
    x = 0
    while x < rows[0].size
      far += 1 if (got[y][x] - rows[y][x]).abs > tolerance
      x += 1
    end
    y += 1
  end
  far
end

rows = img.to_a
g = GPU::Image.gaussian_filter(img, 1.0)
show "sigma 1: pixels farther than 1e-4 from float64", close_to(g, host_gaussian(rows, 1.0), 1.0e-4)
g2 = GPU::Image.gaussian_filter(img, 2)
show "sigma 2: pixels farther than 1e-4 from float64", close_to(g2, host_gaussian(rows, 2.0), 1.0e-4)
show "sigma [1, 1] is sigma 1", same(GPU::Image.gaussian_filter(img, [1.0, 1.0]), g)
show "the defaults given", same(GPU::Image.gaussian_filter(img, 1.0, order: 0, mode: :reflect, cval: 0.0,
                                                           truncate: 4.0, radius: nil), g)
show "radius 4 is truncate 4", same(GPU::Image.gaussian_filter(img, 1.0, radius: 4), g)
show "radius [nil, 4] is truncate 4", same(GPU::Image.gaussian_filter(img, 1.0, radius: [nil, 4]), g)
show "truncate 2 is radius 2",
     same(GPU::Image.gaussian_filter(img, 1.0, truncate: 2), GPU::Image.gaussian_filter(img, 1.0, radius: 2))
show "mode grid_wrap is wrap",
     same(GPU::Image.gaussian_filter(img, 1.0, mode: :grid_wrap), GPU::Image.gaussian_filter(img, 1.0, mode: :wrap))
show "img.gaussian_filter(1.0)", same(img.gaussian_filter(1.0), g)
flat = GPU::SFloat.new(6, 7).fill(3)
show "a flat image stays within 1e-5 of 3, every mode",
     [:reflect, :nearest, :mirror, :wrap].map { |m| close_to(GPU::Image.gaussian_filter(flat, 1.5, mode: m), flat.to_a, 1.0e-5) }
show "order [0, 1] of a flat image is within 1e-5 of 0",
     close_to(GPU::Image.gaussian_filter(flat, 1.0, order: [0, 1], mode: :nearest), GPU::SFloat.new(6, 7).fill(0).to_a, 1.0e-5)
show "radius [0, 2]: axis 0 untouched",
     close_to(GPU::Image.gaussian_filter(GPU::SFloat.new(3, 1).seq(1), 1.0, radius: [0, 2]), [[1.0], [2.0], [3.0]], 1.0e-6)
show "[0, 4] image: shape", GPU::Image.gaussian_filter(GPU::SFloat.new(0, 4), 1.0).shape
show "result class", g.class

puts "== uniform_filter, median_filter, shift, rotate, affine_transform and 3-D"
rgb = GPU::SFloat.new(3, 4, 3).seq(1)
show "uniform_filter size 2, constant, x4", ints(GPU::Image.uniform_filter(img, 2, mode: :constant), 4)
show "uniform_filter 3-D shape", GPU::Image.uniform_filter(rgb, 3).shape
show "median_filter 2x2 nearest", ints(GPU::Image.median_filter(GPU::SFloat.cast([[1, 4], [2, 3]]), 2, mode: :nearest), 1)
show "median_filter 1x4 nearest", ints(GPU::Image.median_filter(GPU::SFloat.cast([[1, 2, 3, 4]]), [1, 4], mode: :nearest), 1)
show "median_filter 3-D shape", GPU::Image.median_filter(rgb, 3).shape
show "shift [1, -1] order 0 constant", ints(GPU::Image.shift(img, [1, -1], order: 0, mode: :constant, cval: 0), 1)
show "shift 3-D shape", GPU::Image.shift(rgb, [0.5, -0.5]).shape
show "rotate 90 order 0 shape", GPU::Image.rotate(img, 90, order: 0).shape
show "rotate 90 order 0", ints(GPU::Image.rotate(img, 90, order: 0), 1)
show "rotate 90 reshape false", ints(GPU::Image.rotate(img, 90, reshape: false, order: 0), 1)
show "rotate 3-D 90 shape", GPU::Image.rotate(rgb, 90, order: 0).shape
show "affine_transform identity+offset order 0",
     ints(GPU::Image.affine_transform(img, [[1, 0], [0, 1]], offset: [-1, 1], order: 0, mode: :constant, cval: 0), 1)
show "affine_transform output_shape", GPU::Image.affine_transform(rgb, [[1, 0], [0, 1]], output_shape: [2, 3]).shape
show "gaussian_filter 3-D shape", GPU::Image.gaussian_filter(rgb, 1.0).shape
show "zoom 3-D shape", GPU::Image.zoom(rgb, [2, 1], order: 0).shape
m1 = same(img.uniform_filter(3), GPU::Image.uniform_filter(img, 3))
m2 = same(img.median_filter(3), GPU::Image.median_filter(img, 3))
m3 = same(img.shift([1, 0], order: 1), GPU::Image.shift(img, [1, 0]))
m4 = same(img.rotate(90, order: 0), GPU::Image.rotate(img, 90, order: 0))
mat = [[1, 0], [0, 1]]
off = [0.5, -0.5]
m5 = same(img.affine_transform(mat, offset: off),
          GPU::Image.affine_transform(img, mat, offset: off))
show "methods match module", m1 && m2 && m3 && m4 && m5
