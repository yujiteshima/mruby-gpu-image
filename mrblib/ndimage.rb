# gaussian_filter and zoom on mruby-gpu-narray's float32 arrays, so that a
# frame can be filtered, zoomed and colored in one chain:
#
#   frame.gaussian_filter(2.0).zoom(0.5, order: 1).colormap
#
# Each is a thin layer over a function of GPU::Image, which does the work and
# raises the errors. correlate and convolve stay functions of GPU::Image only:
# NumPy's correlate and convolve are one-dimensional and different.
module GPU
  class SFloat
    # GPU::Image.gaussian_filter(self, sigma, ...): a new array.
    def gaussian_filter(sigma, order: 0, mode: :reflect, cval: 0.0, truncate: 4.0, radius: nil)
      GPU::Image.gaussian_filter(self, sigma, order: order, mode: mode, cval: cval,
                                              truncate: truncate, radius: radius)
    end

    # GPU::Image.zoom(self, zoom, ...): a new array. order: 0 and 1 work
    # today; 3 is the default, as in SciPy, and raises until it works.
    def zoom(zoom, order: 3, mode: :constant, cval: 0.0, grid_mode: false)
      GPU::Image.zoom(self, zoom, order: order, mode: mode, cval: cval, grid_mode: grid_mode)
    end
  end
end
