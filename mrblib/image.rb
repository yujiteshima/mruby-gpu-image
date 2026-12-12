# Methods on mruby-gpu-narray's arrays, so that an image can be made and
# written in one chain:
#
#   out.colormap.write_png("lowpass.png")
#
# Each is a thin layer over a function of GPU::Image, which does the work and
# raises the errors.
module GPU
  class SFloat
    # GPU::Image.colormap(self, name, vmin: vmin, vmax: vmax): the colors of a
    # two-dimensional array, as a GPU::UInt8 of shape [height, width, 3].
    def colormap(name = :viridis, vmin: nil, vmax: nil)
      GPU::Image.colormap(self, name, vmin: vmin, vmax: vmax)
    end
  end

  class UInt8
    # GPU::Image.write_png(path, self): write a [height, width] (gray) or
    # [height, width, 3] (RGB) image as a PNG file. Returns the bytes written.
    def write_png(path)
      GPU::Image.write_png(path, self)
    end

    # GPU::Image.encode_png(self): the PNG file as a String.
    def encode_png
      GPU::Image.encode_png(self)
    end
  end
end
