# gpu_image.rb -- the binding for Spinel of mruby-gpu-image (mruby-gpu-runtime's
# docs/spinel.md, section 8).
#
# This file is to Spinel what src/*.c are to mruby. It declares the core's
# functions (src/core/gpu_image_core.h) with ffi_func, defines GPU::Image over
# them with the methods, the checks and the messages of the binding for mruby,
# and then loads the shared Ruby (mrblib/image.rb and mrblib/ndimage.rb), the
# same files that mruby compiles. spin compiles the core (spin.toml), and never
# the binding for mruby.
#
#   require "gpu_image"
#
# What the Spinel form has, and what it does not have yet, is in README.md,
# "The Spinel form". The programs in test/spinel/ run this file, and mruby
# runs most of them too.
#
# The rules that the bindings for Spinel follow (mruby-gpu-runtime's
# docs/spinel.md, sections 5 and 8):
#
# - A handle is a :ptr. It lives in a local, never in an Array or a Hash of
#   mixed values.
# - An array whose handle is passed to a core function is held in a local, in
#   self or in an argument until the call returns: the runtime's core may run
#   the collect hook inside the call, and a finalizer must not free a buffer
#   that the call is using. Here the arrays are the methods' arguments.
# - An ffi_func is called through its module, spelled out:
#   GPU::ImageNative.gpu_img_colormap, GPU::Native.gpu_core_buffer_dtype.
#   Spinel does not follow a constant that names a module to the module's
#   functions.
# - GPU::Image makes no class of its own: what it returns is an array of
#   mruby-gpu-narray, made with GPU::NArray.wrap.
require "gpu_narray"

module GPU
  # The core's functions and constants (src/core/gpu_image_core.h). The C
  # types are those of the header; a handle is a gpu_core_buffer *.
  module ImageNative
    # The version of gpu_image_core.h that this file was written against.
    ffi_const :GPU_IMG_API_VERSION, 3    # (0 << 16) | 3
    ffi_func :gpu_img_api_version, [], :long
    ffi_func :gpu_img_check_core,  [], :long
    ffi_func :gpu_img_shutdown,    [], :void

    # Images
    ffi_const :GPU_IMG_TAG_COMPLEX, 1
    ffi_func :gpu_img_image_check,    [:ptr], :long
    ffi_func :gpu_img_image_nd_check, [:ptr], :long

    # Colormaps. gpu_img_colormap_limits writes the limits to its last
    # argument, an IO::Buffer of two doubles.
    ffi_func :gpu_img_colormap_count,   [], :long
    ffi_func :gpu_img_colormap_name,    [:long], :str
    ffi_func :gpu_img_colormap_default, [], :long
    ffi_func :gpu_img_colormap_check,   [:ptr], :long
    ffi_func :gpu_img_colormap_limits,  [:ptr, :long, :double, :long, :double, :ptr], :long
    ffi_func :gpu_img_colormap,         [:ptr, :long, :long, :double, :double], :ptr

    # PNG. The file is encoded into an IO::Buffer.
    ffi_func :gpu_img_png_bound,  [:ptr], :int64
    ffi_func :gpu_img_png_encode, [:ptr, :ptr, :int64], :int64
    ffi_func :gpu_img_png_write,  [:ptr, :str], :int64
    ffi_func :gpu_img_png_decode, [:ptr, :int64], :ptr
    ffi_func :gpu_img_png_read,   [:str], :ptr

    # gaussian_filter, correlate, convolve and zoom. Two values, one for each
    # axis, are an Array of two.
    ffi_const :GPU_IMG_MODE_NEAREST,       0
    ffi_const :GPU_IMG_MODE_WRAP,          1
    ffi_const :GPU_IMG_MODE_REFLECT,       2
    ffi_const :GPU_IMG_MODE_MIRROR,        3
    ffi_const :GPU_IMG_MODE_CONSTANT,      4
    ffi_const :GPU_IMG_MODE_GRID_WRAP,     5
    ffi_const :GPU_IMG_MODE_GRID_CONSTANT, 6
    ffi_func :gpu_img_mode_parse,       [:str, :str, :int64, :long], :long
    ffi_func :gpu_img_gaussian_filter,
             [:ptr, :float_array, :int_array, :int_array, :double, :double, :int_array], :ptr
    ffi_func :gpu_img_correlate_check,  [:long, :int64, :int64, :int64, :int64, :long, :double], :long
    ffi_func :gpu_img_correlate,
             [:ptr, :long, :float_array, :int64, :int64, :int64, :int64, :long, :double], :ptr
    ffi_func :gpu_img_correlate_buffer, [:ptr, :long, :ptr, :int64, :int64, :long, :double], :ptr
    ffi_func :gpu_img_zoom_order_check, [:int64, :long], :long
    ffi_func :gpu_img_zoom_check,       [:ptr], :long
    ffi_func :gpu_img_zoom_length,      [:ptr, :long, :double], :int64
    ffi_func :gpu_img_zoom,             [:ptr, :int64, :int64, :long, :long, :long, :double], :ptr

    # Extended filters and geometric transforms (2-D [h, w] and 3-D [h, w, c]).
    ffi_func :gpu_img_interp_order_check, [:str, :int64], :long
    ffi_func :gpu_img_uniform_filter,
             [:ptr, :int_array, :long, :double, :int_array], :ptr
    ffi_func :gpu_img_median_filter,
             [:ptr, :int_array, :long, :double, :int_array], :ptr
    ffi_func :gpu_img_shift,
             [:ptr, :float_array, :long, :long, :double], :ptr
    ffi_func :gpu_img_rotate,
             [:ptr, :double, :long, :long, :long, :double], :ptr
    ffi_func :gpu_img_affine_transform,
             [:ptr, :float_array, :float_array, :int64, :int64, :long, :long, :double], :ptr
  end

  # The core checks that the runtime's core is the version of its copy of
  # gpu_core.h (src/core/), as mrb_mruby_gpu_image_gem_init does in mruby.
  GPU.raise_last if GPU::ImageNative.gpu_img_check_core != 0

  # Image processing on mruby-gpu-narray's arrays (src/*.c have the same
  # functions for mruby): colormaps, PNG files, and gaussian_filter, zoom,
  # correlate and convolve as SciPy's scipy.ndimage has them.
  module Image
    # A keyword that was not given, which the binding for mruby tells from nil
    # (mrb_get_args gives it undef): order: nil raises where no order: takes
    # the default.
    NOT_GIVEN = Object.new

    # GPU::Image.colormaps -> [:gray, :viridis, ...]
    def self.colormaps
      names = []
      count = GPU::ImageNative.gpu_img_colormap_count
      i = 0
      while i < count
        names << GPU::ImageNative.gpu_img_colormap_name(i).to_sym
        i += 1
      end
      names
    end

    # GPU::Image.colormap(values, name = :viridis, vmin: nil, vmax: nil): the
    # colors of a two-dimensional GPU::SFloat, as a GPU::UInt8 of shape
    # [height, width, 3]. A limit that is nil is the smallest or the largest
    # finite value of the data; with neither, the GPU finds both.
    def self.colormap(values, name = nil, vmin: nil, vmax: nil)
      src = array_arg(values, GPU::Native::GPU_CORE_DTYPE_FLOAT32, "SFloat", "the values")
      GPU.raise_last if GPU::ImageNative.gpu_img_colormap_check(src) != 0
      index = name.nil? ? GPU::ImageNative.gpu_img_colormap_default : colormap_index(name)
      lo = limit_arg(vmin, "vmin")
      hi = limit_arg(vmax, "vmax")
      limits = IO::Buffer.new(16)
      from_data = GPU::ImageNative.gpu_img_colormap_limits(src, lo.nil? ? 0 : 1, lo.nil? ? 0.0 : lo,
                                                           hi.nil? ? 0 : 1, hi.nil? ? 0.0 : hi, limits)
      GPU.raise_last if from_data < 0
      low = 0.0
      high = 0.0
      if from_data == 0
        low = limits.get_value(:f64, 0)
        high = limits.get_value(:f64, 8)
        # The binding for mruby prints the two with mruby's Float#to_s, and
        # this one with Spinel's: a limit of the data, a float32 value, may
        # read with other digits (README.md, "The Spinel form").
        raise ArgumentError, "vmin (#{low}) must not be greater than vmax (#{high})" if low > high
      end
      GPU::NArray.wrap(GPU::UInt8, GPU::ImageNative.gpu_img_colormap(src, index, from_data, low, high))
    end

    # GPU::Image.encode_png(img) -> String: a [height, width] (gray) or
    # [height, width, 3] (RGB) GPU::UInt8 as a PNG file. The core encodes it
    # into an IO::Buffer, and the String is read from that.
    def self.encode_png(img)
      src = array_arg(img, GPU::Native::GPU_CORE_DTYPE_UINT8, "UInt8", "the image")
      bound = GPU::ImageNative.gpu_img_png_bound(src)
      GPU.raise_last if bound < 0
      out = IO::Buffer.new(bound)
      len = GPU::ImageNative.gpu_img_png_encode(src, out, bound)
      GPU.raise_last if len < 0
      out.get_string(0, len)
    end

    # GPU::Image.write_png(path, img) -> Integer: the PNG file written at
    # path, over a file that is there; the bytes written.
    def self.write_png(path, img)
      # mrb_get_args "z": a String without NUL, read before the image.
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        src = array_arg(img, GPU::Native::GPU_CORE_DTYPE_UINT8, "UInt8", "the image")
        len = GPU::ImageNative.gpu_img_png_write(src, path)
        return len if len >= 0
        if GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_IO
          # Errno::ENOENT and the like, with this path, as the binding for
          # mruby raises them: the core's record may have cut the path.
          raise SystemCallError.new(path, GPU::Native.gpu_core_last_error_errno)
        end
        GPU.raise_last
      else
        raise TypeError, "#{value_name(path)} cannot be converted to String"
      end
    end

    # GPU::Image.read_png(path) -> GPU::UInt8 or GPU::UInt16: decode an 8-bit
    # or 16-bit grayscale ([height, width]), RGB ([height, width, 3]), or RGBA
    # ([height, width, 4]) PNG file.
    def self.read_png(path)
      if path.is_a?(String)
        raise ArgumentError, "string contains null byte" if path.include?("\0")
        handle = GPU::ImageNative.gpu_img_png_read(path)
        if handle == nil
          if GPU::Native.gpu_core_last_error_kind == GPU::Native::GPU_CORE_IO
            raise SystemCallError.new(path, GPU::Native.gpu_core_last_error_errno)
          end
          GPU.raise_last
        end
        if GPU::Native.gpu_core_buffer_dtype(handle) == GPU::Native::GPU_CORE_DTYPE_UINT16
          GPU::NArray.wrap(GPU::UInt16, handle)
        else
          GPU::NArray.wrap(GPU::UInt8, handle)
        end
      else
        raise TypeError, "#{value_name(path)} cannot be converted to String"
      end
    end

    # GPU::Image.gaussian_filter(image, sigma, order: 0, mode: :reflect,
    #                            cval: 0.0, truncate: 4.0, radius: nil)
    def self.gaussian_filter(image, sigma, order: NOT_GIVEN, mode: NOT_GIVEN, cval: NOT_GIVEN,
                             truncate: NOT_GIVEN, radius: NOT_GIVEN)
      fn = "gaussian_filter"
      src = image_nd_arg(image, fn)
      sigmas = []
      orders = []
      modes = []
      radii = []
      ax = 0
      while ax < 2
        sigmas << num_arg(axis_value(sigma, ax, fn, "sigma"), fn, "sigma")
        orders << (order.equal?(NOT_GIVEN) ? 0 : int_arg(axis_value(order, ax, fn, "order"), fn, "order"))
        modes << (mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_REFLECT :
                                           mode_arg(axis_value(mode, ax, fn, "mode"), 1, fn))
        r = -1    # not given: from truncate
        if !radius.equal?(NOT_GIVEN) && !radius.nil?
          given = axis_value(radius, ax, fn, "radius")
          unless given.nil?
            r = int_arg(given, fn, "radius")
            raise ArgumentError, "#{fn}: radius must be 0 or more, got #{given}" if r < 0
          end
        end
        radii << r
        ax += 1
      end
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      t = truncate.equal?(NOT_GIVEN) ? 4.0 : num_arg(truncate, fn, "truncate")
      GPU::NArray.wrap(GPU::SFloat,
                       GPU::ImageNative.gpu_img_gaussian_filter(src, sigmas, orders, modes, c, t, radii))
    end

    # GPU::Image.correlate(image, weights, mode: :reflect, cval: 0.0, origin: 0)
    def self.correlate(image, weights, mode: NOT_GIVEN, cval: NOT_GIVEN, origin: NOT_GIVEN)
      filter(image, weights, 0, mode, cval, origin)
    end

    # GPU::Image.convolve(image, weights, mode: :reflect, cval: 0.0, origin: 0)
    def self.convolve(image, weights, mode: NOT_GIVEN, cval: NOT_GIVEN, origin: NOT_GIVEN)
      filter(image, weights, 1, mode, cval, origin)
    end

    # GPU::Image.zoom(image, zoom, order: 3, mode: :constant, cval: 0.0,
    #                 grid_mode: false)
    def self.zoom(image, factor, order: NOT_GIVEN, mode: NOT_GIVEN, cval: NOT_GIVEN,
                  grid_mode: NOT_GIVEN)
      fn = "zoom"
      src = image_nd_arg(image, fn)
      given = order.equal?(NOT_GIVEN) ? 0 : 1
      o = given == 0 ? 3 : int_arg(order, fn, "order")
      GPU.raise_last if GPU::ImageNative.gpu_img_zoom_order_check(o, given) != 0
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_CONSTANT : mode_arg(mode, 0, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      grid = 0
      grid = 1 if !grid_mode.equal?(NOT_GIVEN) && grid_mode    # mrb_test: anything but nil and false
      GPU.raise_last if GPU::ImageNative.gpu_img_zoom_check(src) != 0
      height = GPU::ImageNative.gpu_img_zoom_length(src, 0, num_arg(axis_value(factor, 0, fn, "zoom"), fn, "zoom"))
      GPU.raise_last if height < 0
      width = GPU::ImageNative.gpu_img_zoom_length(src, 1, num_arg(axis_value(factor, 1, fn, "zoom"), fn, "zoom"))
      GPU.raise_last if width < 0
      GPU::NArray.wrap(GPU::SFloat, GPU::ImageNative.gpu_img_zoom(src, height, width, o, m, grid, c))
    end

    # GPU::Image.uniform_filter(image, size, mode: :reflect, cval: 0.0, origin: 0)
    def self.uniform_filter(image, size, mode: NOT_GIVEN, cval: NOT_GIVEN, origin: NOT_GIVEN)
      rank_or_uniform(image, size, 0, mode, cval, origin)
    end

    # GPU::Image.median_filter(image, size, mode: :reflect, cval: 0.0, origin: 0)
    def self.median_filter(image, size, mode: NOT_GIVEN, cval: NOT_GIVEN, origin: NOT_GIVEN)
      rank_or_uniform(image, size, 1, mode, cval, origin)
    end

    # GPU::Image.shift(image, shift, order: 1, mode: :constant, cval: 0.0)
    def self.shift(image, shift_val, order: NOT_GIVEN, mode: NOT_GIVEN, cval: NOT_GIVEN)
      fn = "shift"
      src = image_nd_arg(image, fn)
      shifts = [
        num_arg(axis_value(shift_val, 0, fn, "shift"), fn, "shift"),
        num_arg(axis_value(shift_val, 1, fn, "shift"), fn, "shift"),
      ]
      o = order.equal?(NOT_GIVEN) ? 1 : int_arg(order, fn, "order")
      GPU.raise_last if GPU::ImageNative.gpu_img_interp_order_check(fn, o) != 0
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_CONSTANT : mode_arg(mode, 0, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      GPU::NArray.wrap(GPU::SFloat, GPU::ImageNative.gpu_img_shift(src, shifts, o, m, c))
    end

    # GPU::Image.rotate(image, angle, reshape: true, order: 1, mode: :constant, cval: 0.0)
    def self.rotate(image, angle, reshape: NOT_GIVEN, order: NOT_GIVEN, mode: NOT_GIVEN,
                    cval: NOT_GIVEN)
      fn = "rotate"
      src = image_nd_arg(image, fn)
      ang = num_arg(angle, fn, "angle")
      resh = 1
      if !reshape.equal?(NOT_GIVEN)
        resh = reshape ? 1 : 0
      end
      o = order.equal?(NOT_GIVEN) ? 1 : int_arg(order, fn, "order")
      GPU.raise_last if GPU::ImageNative.gpu_img_interp_order_check(fn, o) != 0
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_CONSTANT : mode_arg(mode, 0, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      GPU::NArray.wrap(GPU::SFloat, GPU::ImageNative.gpu_img_rotate(src, ang, resh, o, m, c))
    end

    # GPU::Image.affine_transform(image, matrix, offset: [0.0, 0.0], output_shape: nil,
    #                             order: 1, mode: :constant, cval: 0.0)
    def self.affine_transform(image, matrix, offset: NOT_GIVEN, output_shape: NOT_GIVEN,
                              order: NOT_GIVEN, mode: NOT_GIVEN, cval: NOT_GIVEN)
      fn = "affine_transform"
      src = image_nd_arg(image, fn)
      unless matrix.is_a?(Array)
        raise TypeError, "#{fn}: matrix must be a 2x2 Array of numbers, got #{matrix.class}"
      end
      if matrix.size != 2
        raise GPU::ShapeError, "#{fn}: matrix must be a 2x2 Array, got #{matrix.size} rows"
      end
      mat = []
      r = 0
      while r < 2
        row = matrix[r]
        unless row.is_a?(Array) && row.size == 2
          raise GPU::ShapeError, "#{fn}: matrix must be a 2x2 Array of numbers"
        end
        mat << num_arg(row[0], fn, "a matrix element")
        mat << num_arg(row[1], fn, "a matrix element")
        r += 1
      end
      off = [0.0, 0.0]
      unless offset.equal?(NOT_GIVEN)
        off = [
          num_arg(axis_value(offset, 0, fn, "offset"), fn, "offset"),
          num_arg(axis_value(offset, 1, fn, "offset"), fn, "offset"),
        ]
      end
      out_h = -1
      out_w = -1
      if !output_shape.equal?(NOT_GIVEN) && !output_shape.nil?
        unless output_shape.is_a?(Array)
          raise TypeError,
                "#{fn}: output_shape must be an Array of two Integers or nil, got #{output_shape.class}"
        end
        if output_shape.size != 2
          raise ArgumentError,
                "#{fn}: output_shape must be an Array of two Integers, got #{output_shape.size}"
        end
        out_h = int_arg(output_shape[0], fn, "output_shape")
        out_w = int_arg(output_shape[1], fn, "output_shape")
        if out_h < 0 || out_w < 0
          raise ArgumentError,
                "#{fn}: output_shape dimensions must be 0 or more, got [#{out_h}, #{out_w}]"
        end
      end
      o = order.equal?(NOT_GIVEN) ? 1 : int_arg(order, fn, "order")
      GPU.raise_last if GPU::ImageNative.gpu_img_interp_order_check(fn, o) != 0
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_CONSTANT : mode_arg(mode, 0, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      GPU::NArray.wrap(GPU::SFloat,
                       GPU::ImageNative.gpu_img_affine_transform(src, mat, off, out_h, out_w, o, m, c))
    end

    # --- What the functions above share: the reading of the arguments, with
    # --- the classes and the messages of the binding for mruby.

    # correlate (convolve 0) and convolve (1).
    def self.filter(image, weights, convolve, mode, cval, origin)
      fn = convolve == 0 ? "correlate" : "convolve"
      src = image_arg(image, fn)
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_REFLECT : mode_arg(mode, 1, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      oy = 0
      ox = 0
      unless origin.equal?(NOT_GIVEN)
        oy = int_arg(axis_value(origin, 0, fn, "origin"), fn, "origin")
        ox = int_arg(axis_value(origin, 1, fn, "origin"), fn, "origin")
      end
      # The weights: a GPU::SFloat that the shader reads as it is, or nested
      # Arrays of numbers that the core keeps in a buffer.
      if GPU::NArray.buffer?(weights)
        w = array_arg(weights, GPU::Native::GPU_CORE_DTYPE_FLOAT32, "SFloat", "the weights")
        return GPU::NArray.wrap(GPU::SFloat,
                                GPU::ImageNative.gpu_img_correlate_buffer(src, convolve, w, oy, ox, m, c))
      end
      unless weights.is_a?(Array)
        raise TypeError,
              "#{fn}: the weights must be an Array of Arrays of numbers or a GPU::SFloat, got #{weights.class}"
      end
      rows = weights.size
      first = rows > 0 ? weights[0] : nil
      unless first.is_a?(Array)
        raise GPU::ShapeError,
              "#{fn}: the weights must be two-dimensional: an Array of rows, each an Array of numbers"
      end
      columns = first.size
      # The extents and the origins, before the numbers are read.
      GPU.raise_last if GPU::ImageNative.gpu_img_correlate_check(convolve, rows, columns, oy, ox, m, c) != 0
      values = []
      y = 0
      while y < rows
        row = weights[y]
        unless row.is_a?(Array) && row.size == columns
          raise GPU::ShapeError, "#{fn}: the rows of the weights must all be Arrays of #{columns} numbers"
        end
        x = 0
        while x < columns
          values << num_arg(row[x], fn, "a weight")
          x += 1
        end
        y += 1
      end
      GPU::NArray.wrap(GPU::SFloat,
                       GPU::ImageNative.gpu_img_correlate(src, convolve, values, rows, columns, oy, ox, m, c))
    end

    # The buffer of `obj`, which must be an array of the class GPU::<class_name>
    # with elements of `dtype` (image_array_arg in src/image.c). `what` names
    # the argument in the message.
    def self.array_arg(obj, dtype, class_name, what)
      raise TypeError, "#{what} must be a GPU::#{class_name}, got #{obj.class}" unless GPU::NArray.buffer?(obj)
      # The class says what the elements mean, and the buffer's dtype does
      # not: a GPU::SComplex of shape S is a float32 buffer of shape S + [2].
      if obj.is_a?(GPU::SComplex)
        raise TypeError,
              "#{what} must be a GPU::#{class_name}, got a complex array (#{obj.class}); " \
              "take its .real or its .magnitude first"
      end
      klass = class_name == "SFloat" ? GPU::SFloat : GPU::UInt8
      handle = obj.handle
      d = GPU::Native.gpu_core_buffer_dtype(handle)
      if !obj.is_a?(klass) || d != dtype
        raise TypeError,
              "#{what} must be a GPU::#{class_name}, got #{obj.class} (#{GPU::Native.gpu_core_dtype_name(d)})"
      end
      handle
    end

    # uniform_filter (is_median 0) and median_filter (1).
    def self.rank_or_uniform(image, size, is_median, mode, cval, origin)
      fn = is_median == 1 ? "median_filter" : "uniform_filter"
      src = image_nd_arg(image, fn)
      sizes = [
        int_arg(axis_value(size, 0, fn, "size"), fn, "size"),
        int_arg(axis_value(size, 1, fn, "size"), fn, "size"),
      ]
      m = mode.equal?(NOT_GIVEN) ? GPU::ImageNative::GPU_IMG_MODE_REFLECT : mode_arg(mode, 1, fn)
      c = cval.equal?(NOT_GIVEN) ? 0.0 : num_arg(cval, fn, "cval")
      origins = [0, 0]
      unless origin.equal?(NOT_GIVEN)
        origins = [
          int_arg(axis_value(origin, 0, fn, "origin"), fn, "origin"),
          int_arg(axis_value(origin, 1, fn, "origin"), fn, "origin"),
        ]
      end
      handle = is_median == 1 ?
                 GPU::ImageNative.gpu_img_median_filter(src, sizes, m, c, origins) :
                 GPU::ImageNative.gpu_img_uniform_filter(src, sizes, m, c, origins)
      GPU::NArray.wrap(GPU::SFloat, handle)
    end

    # The image of correlate and convolve: a two-dimensional GPU::SFloat.
    def self.image_arg(obj, fn)
      if GPU::NArray.buffer?(obj)
        d = GPU::Native.gpu_core_buffer_dtype(obj.handle)
        if d != GPU::Native::GPU_CORE_DTYPE_FLOAT32
          raise TypeError,
                "#{fn}: the image must be a GPU::SFloat, got #{obj.class} " \
                "(#{GPU::Native.gpu_core_dtype_name(d)}); GPU::SFloat.cast(image) converts it on the GPU"
        end
      end
      handle = array_arg(obj, GPU::Native::GPU_CORE_DTYPE_FLOAT32, "SFloat", "the image")
      GPU.raise_last if GPU::ImageNative.gpu_img_image_check(handle) != 0
      handle
    end

    # The image of gaussian_filter, zoom, uniform_filter, median_filter, shift,
    # rotate and affine_transform: a 2-D [h, w] or 3-D [h, w, c] GPU::SFloat.
    def self.image_nd_arg(obj, fn)
      if GPU::NArray.buffer?(obj)
        d = GPU::Native.gpu_core_buffer_dtype(obj.handle)
        if d != GPU::Native::GPU_CORE_DTYPE_FLOAT32
          raise TypeError,
                "#{fn}: the image must be a GPU::SFloat, got #{obj.class} " \
                "(#{GPU::Native.gpu_core_dtype_name(d)}); GPU::SFloat.cast(image) converts it on the GPU"
        end
      end
      handle = array_arg(obj, GPU::Native::GPU_CORE_DTYPE_FLOAT32, "SFloat", "the image")
      GPU.raise_last if GPU::ImageNative.gpu_img_image_nd_check(handle) != 0
      handle
    end

    # The index of a colormap named by a Symbol or a String.
    def self.colormap_index(name)
      text = ""
      if name.is_a?(Symbol)
        text = name.to_s
      elsif name.is_a?(String)
        text = name
      else
        raise TypeError, "the colormap's name must be a Symbol or a String, got #{name.class}"
      end
      count = GPU::ImageNative.gpu_img_colormap_count
      i = 0
      while i < count
        return i if text == GPU::ImageNative.gpu_img_colormap_name(i)
        i += 1
      end
      raise ArgumentError, "unknown colormap #{text} (GPU::Image.colormaps lists the names)"
    end

    # vmin: or vmax: as a Float, or nil for nil, which means "take it from
    # the data". A limit that no float32 holds is a mistake: the values are
    # float32.
    def self.limit_arg(v, name)
      return nil if v.nil?
      x = 0.0
      if v.is_a?(Integer) && int64?(v)
        x = v.to_f
      elsif v.is_a?(Float)
        x = v
      else
        raise TypeError, "#{name} must be a number or nil, got #{v.class}"
      end
      if x.nan? || x.infinite? || x.abs > 3.4028234663852886e+38
        raise ArgumentError, "#{name} must be a finite float32 value, got #{x}"
      end
      x
    end

    # A number: an Integer or a Float, as a Float.
    def self.num_arg(v, fn, name)
      return v.to_f if v.is_a?(Integer) && int64?(v)
      return v if v.is_a?(Float)
      raise TypeError, "#{fn}: #{name} must be a number, got #{v.class}"
    end

    # An Integer, held to a range that the core then checks with a better
    # message.
    def self.int_arg(v, fn, name)
      raise TypeError, "#{fn}: #{name} must be an Integer, got #{v.class}" unless v.is_a?(Integer) && int64?(v)
      return 1000000000 if v > 1000000000
      return -1000000000 if v < -1000000000
      v
    end

    # The value for `axis` of an argument that is one value for both axes or
    # an Array of two, as SciPy's sequences.
    def self.axis_value(v, axis, fn, name)
      return v unless v.is_a?(Array)
      if v.size != 2
        raise ArgumentError,
              "#{fn}: #{name} must be one value, or an Array of two (one for each axis); got an Array of #{v.size}"
      end
      v[axis]
    end

    # A mode named by a Symbol or a String; `for_filter` 1 for the filters, 0
    # for zoom.
    def self.mode_arg(v, for_filter, fn)
      text = ""
      if v.is_a?(Symbol)
        text = v.to_s
      elsif v.is_a?(String)
        text = v
      else
        raise TypeError, "#{fn}: mode must be a Symbol or a String, got #{v.class}"
      end
      m = GPU::ImageNative.gpu_img_mode_parse(fn, text, text.bytesize, for_filter)
      GPU.raise_last if m < 0
      m
    end

    # Whether an Integer fits the int64_t of the core's functions. A larger
    # one is a bigint, which the binding for mruby does not take as an
    # Integer (mrb_integer_p): it raises the TypeError that any other class
    # gets, and so does this binding.
    def self.int64?(n)
      n >= -9223372036854775807 - 1 && n <= 9223372036854775807
    end

    # A value as mruby's messages name it (%Y): nil, true and false as
    # themselves, anything else by its class.
    def self.value_name(v)
      return v.inspect if v.nil? || v == true || v == false
      v.class.to_s
    end

    private_class_method :filter, :rank_or_uniform, :array_arg, :image_arg, :image_nd_arg,
                         :colormap_index, :limit_arg, :num_arg, :int_arg, :axis_value, :mode_arg,
                         :int64?, :value_name
  end

  # Spinel runs no final functions of gems, as mruby does. The core gives its
  # pipelines and its kept buffers back here, while there is a device:
  # at_exit runs the blocks in the reverse order of their registration, so
  # this runs before gpu_narray.rb's and gpu_runtime.rb's, and the device is
  # shut down after it.
  at_exit { GPU::ImageNative.gpu_img_shutdown }
end

require_relative "mrblib/image"      # the shared Ruby, the same files that mruby compiles
require_relative "mrblib/ndimage"
