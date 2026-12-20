# What only the binding for Spinel has: the core's functions in
# GPU::ImageNative, called as gpu_image.rb calls them, the error record of the
# runtime's core that GPU.raise_last raises, the PNG encoded into an
# IO::Buffer, and the results: arrays of mruby-gpu-narray, made with
# GPU::NArray.wrap, whose finalizers release their buffers (README.md, "The
# Spinel form"). Spinel only: mruby has no handles, so this program is not a
# twin.
require "gpu_image"

def error_of
  yield
  "nothing raised"
rescue StandardError => e
  "#{e.class}: #{e.message}"
end

# 100 colormaps that nothing holds.
def drop_colormaps(values, count)
  i = 0
  while i < count
    GPU::Image.colormap(values, :gray, vmin: 0, vmax: 15)
    i += 1
  end
  nil
end

puts "== the version of gpu_image_core.h"
puts GPU::ImageNative.gpu_img_api_version == GPU::ImageNative::GPU_IMG_API_VERSION
puts GPU::ImageNative.gpu_img_check_core
puts GPU::ImageNative::GPU_IMG_TAG_COMPLEX == GPU::NANative::GPU_NA_TAG_COMPLEX

puts "== the colormaps"
puts GPU::ImageNative.gpu_img_colormap_count
puts GPU::ImageNative.gpu_img_colormap_name(GPU::ImageNative.gpu_img_colormap_default)
puts GPU::ImageNative.gpu_img_colormap_name(0)

puts "== the modes"
puts GPU::ImageNative.gpu_img_mode_parse("zoom", "grid-wrap", 9, 0) == GPU::ImageNative::GPU_IMG_MODE_GRID_WRAP
puts GPU::ImageNative.gpu_img_mode_parse("correlate", "grid-wrap", 9, 1) == GPU::ImageNative::GPU_IMG_MODE_WRAP
puts GPU::ImageNative.gpu_img_mode_parse("zoom", "reflect", 7, 0) == GPU::ImageNative::GPU_IMG_MODE_REFLECT
# The length is passed, so the name needs no NUL where it ends.
puts GPU::ImageNative.gpu_img_mode_parse("zoom", "wrapper", 4, 0) == GPU::ImageNative::GPU_IMG_MODE_WRAP

puts "== a failure is recorded, and GPU.raise_last raises it"
cube = GPU::SFloat.new(2, 2, 2)
puts GPU::ImageNative.gpu_img_image_check(cube.handle)
puts GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_SHAPE
puts error_of { GPU.raise_last }
puts GPU::ImageNative.gpu_img_mode_parse("zoom", "sideways", 8, 0)
puts error_of { GPU.raise_last }

puts "== PNG into an IO::Buffer"
img = GPU::UInt8.new(3, 5).seq
bound = GPU::ImageNative.gpu_img_png_bound(img.handle)
buf = IO::Buffer.new(bound)
len = GPU::ImageNative.gpu_img_png_encode(img.handle, buf, bound)
puts len > 0 && len <= bound
puts buf.get_string(0, len) == img.encode_png
puts buf.get_string(0, len).bytesize == len
decoded_h = GPU::ImageNative.gpu_img_png_decode(buf, len)
decoded = GPU::NArray.wrap(GPU::UInt8, decoded_h)
puts decoded.shape == img.shape && decoded.to_a == img.to_a
bad_h = GPU::ImageNative.gpu_img_png_decode(buf, 4)
puts bad_h == nil
puts GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_ARGUMENT
puts GPU::ImageNative.gpu_img_png_encode(img.handle, buf, 10)
puts GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_ARGUMENT

puts "== a result is an array with its own buffer, and a copy has none"
values = GPU::SFloat.new(4, 4).seq
colors = values.colormap(:gray)
puts colors.class
puts colors.shape.inspect
puts GPU::Native.gpu_core_buffer_dtype(colors.handle) == GPU::Native::GPU_CORE_DTYPE_UINT8
puts error_of { colors.adopt(colors.handle) }
puts error_of { colors.dup.handle }
puts error_of { colors.dup.encode_png }
puts GPU::Image.zoom(values, 2, order: 0).class

puts "== a keyword that is not given is not nil"
puts GPU::Image::NOT_GIVEN.equal?(nil)
puts error_of { GPU::Image.zoom(values, 2, order: nil) }
puts error_of { GPU::Image.gaussian_filter(values, 1.0, order: nil) }

puts "== the finalizer releases the results"
# A colormap is recorded and not waited for, and a freed buffer that the
# pending batch uses is let go when the batch has run: GPU.sync runs it.
drop_colormaps(values, 1)    # the core's own buffers, made once
GC.start
GPU.sync
start = GPU.memory[:buffers]
drop_colormaps(values, 100)
GC.start
GPU.sync
puts "arrays alive after 100 were dropped, beyond those before: #{GPU.memory[:buffers] - start}"
