/* ndimage.c -- GPU::Image.gaussian_filter, zoom, correlate and convolve:
 * the binding for mruby.
 *
 * What these compute, SciPy's rules for it, the pipelines and the buffers
 * kept from call to call, and the dispatches are the core's (src/core/,
 * gpu_image_core.h). This file reads the Ruby arguments, calls the core's
 * checks in the order it reads them, raises what the core reports with
 * gpu_mrb_raise_last(), and wraps the result in a GPU::SFloat.
 *
 * The core may create buffers, and the runtime's core may then run a GC to
 * make room. gpu_mrb_collect_for() names the state it runs on, before each
 * call of the core that may create one. The arrays passed to the core are
 * the method's arguments, which the GC sees.
 */
#include "image_internal.h"
#include <string.h>

/* Room for `bytes` bytes until the method returns: a String's, which the GC
 * keeps while the method runs (the arena) and frees later. Never embedded in
 * the object, so its bytes are aligned for a double. */
static void *scratch(mrb_state *mrb, size_t bytes) {
  mrb_value s;
  if (bytes > (size_t)MRB_INT_MAX / 2) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "the image functions' scratch would be too large");
  }
  s = mrb_str_new_capa(mrb, (mrb_int)(bytes < 64 ? 64 : bytes));
  return RSTRING_PTR(s);
}

/* The result of the core, a new image, as a GPU::SFloat. The class is looked
 * up first, so that nothing raises while the buffer is the caller's. */
static mrb_value sfloat_result(mrb_state *mrb, struct RClass *sfloat, gpu_rt_buffer *buf) {
  if (!buf) gpu_mrb_raise_last(mrb);
  return gpu_rt_buffer_wrap(mrb, sfloat, buf);
}

static struct RClass *sfloat_class(mrb_state *mrb) {
  return mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "SFloat");
}

/* ---- Arguments ---- */

/* The image: a two-dimensional [h, w] GPU::SFloat (correlate/convolve). */
static gpu_rt_buffer *image_arg(mrb_state *mrb, mrb_value obj, const char *fn) {
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);
  if (buf && gpu_rt_buffer_dtype(mrb, buf) != GPU_RT_DTYPE_FLOAT32) {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "%s: the image must be a GPU::SFloat, got %C (%s); GPU::SFloat.cast(image) converts it on the GPU",
               fn, mrb_obj_class(mrb, obj), gpu_rt_dtype_name(mrb, gpu_rt_buffer_dtype(mrb, buf)));
  }
  buf = image_array_arg(mrb, obj, GPU_RT_DTYPE_FLOAT32, "SFloat", "the image");
  if (gpu_img_image_check(buf) < 0) gpu_mrb_raise_last(mrb);
  return buf;
}

/* The image: a 2-D [h, w] or 3-D [h, w, c] GPU::SFloat. */
static gpu_rt_buffer *image_nd_arg(mrb_state *mrb, mrb_value obj, const char *fn) {
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);
  if (buf && gpu_rt_buffer_dtype(mrb, buf) != GPU_RT_DTYPE_FLOAT32) {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "%s: the image must be a GPU::SFloat, got %C (%s); GPU::SFloat.cast(image) converts it on the GPU",
               fn, mrb_obj_class(mrb, obj), gpu_rt_dtype_name(mrb, gpu_rt_buffer_dtype(mrb, buf)));
  }
  buf = image_array_arg(mrb, obj, GPU_RT_DTYPE_FLOAT32, "SFloat", "the image");
  if (gpu_img_image_nd_check(buf) < 0) gpu_mrb_raise_last(mrb);
  return buf;
}

static double num_arg(mrb_state *mrb, mrb_value v, const char *fn, const char *name) {
  if (mrb_integer_p(v)) return (double)mrb_integer(v);
  if (mrb_float_p(v)) return (double)mrb_float(v);
  mrb_raisef(mrb, E_TYPE_ERROR, "%s: %s must be a number, got %C", fn, name, mrb_obj_class(mrb, v));
  return 0.0;   /* not reached */
}

/* An Integer, held to a range the core then checks with a better message. */
static long int_arg(mrb_state *mrb, mrb_value v, const char *fn, const char *name) {
  mrb_int i;
  if (!mrb_integer_p(v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s: %s must be an Integer, got %C", fn, name, mrb_obj_class(mrb, v));
  }
  i = mrb_integer(v);
  if (i > 1000000000) i = 1000000000;
  if (i < -1000000000) i = -1000000000;
  return (long)i;
}

/* The value for `axis` of an argument that is one value for both axes or
 * an Array of two, as SciPy's sequences. */
static mrb_value axis_value(mrb_state *mrb, mrb_value v, int axis, const char *fn, const char *name) {
  if (!mrb_array_p(v)) return v;
  if (RARRAY_LEN(v) != 2) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
               "%s: %s must be one value, or an Array of two (one for each axis); got an Array of %i",
               fn, name, (mrb_int)RARRAY_LEN(v));
  }
  return mrb_ary_ref(mrb, v, axis);
}

static long mode_arg(mrb_state *mrb, mrb_value v, long for_filter, const char *fn) {
  const char *s;
  mrb_int len;
  long mode;
  if (mrb_symbol_p(v)) {
    s = mrb_sym_name_len(mrb, mrb_symbol(v), &len);
  }
  else if (mrb_string_p(v)) {
    s = RSTRING_PTR(v);
    len = RSTRING_LEN(v);
  }
  else {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s: mode must be a Symbol or a String, got %C", fn, mrb_obj_class(mrb, v));
    return 0;   /* not reached */
  }
  mode = gpu_img_mode_parse(fn, s, (int64_t)len, for_filter);
  if (mode < 0) gpu_mrb_raise_last(mrb);
  return mode;
}

/* ---- gaussian_filter ---- */

/* GPU::Image.gaussian_filter(image, sigma, order: 0, mode: :reflect,
 *                            cval: 0.0, truncate: 4.0, radius: nil) */
mrb_value image_gaussian_filter(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "gaussian_filter";
  mrb_value a, sigma_v;
  mrb_sym kw_names[5] = {
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
    mrb_intern_lit(mrb, "truncate"), mrb_intern_lit(mrb, "radius"),
  };
  mrb_value kw_values[5];
  const mrb_kwargs kw = { 5, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double sigma[2], cval = 0.0, truncate = 4.0;
  int64_t order[2], mode[2], radius[2];

  mrb_get_args(mrb, "oo:", &a, &sigma_v, &kw);
  src = image_nd_arg(mrb, a, fn);

  for (int ax = 0; ax < 2; ax++) {
    sigma[ax] = num_arg(mrb, axis_value(mrb, sigma_v, ax, fn, "sigma"), fn, "sigma");
    order[ax] = mrb_undef_p(kw_values[0])
                  ? 0 : int_arg(mrb, axis_value(mrb, kw_values[0], ax, fn, "order"), fn, "order");
    mode[ax] = mrb_undef_p(kw_values[1])
                 ? GPU_IMG_MODE_REFLECT : mode_arg(mrb, axis_value(mrb, kw_values[1], ax, fn, "mode"), 1, fn);
    radius[ax] = -1;   /* not given: from truncate */
    if (!mrb_undef_p(kw_values[4]) && !mrb_nil_p(kw_values[4])) {
      mrb_value r = axis_value(mrb, kw_values[4], ax, fn, "radius");
      if (!mrb_nil_p(r)) {
        radius[ax] = int_arg(mrb, r, fn, "radius");
        if (radius[ax] < 0) {
          mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s: radius must be 0 or more, got %v", fn, r);
        }
      }
    }
  }
  if (!mrb_undef_p(kw_values[2])) cval = num_arg(mrb, kw_values[2], fn, "cval");
  if (!mrb_undef_p(kw_values[3])) truncate = num_arg(mrb, kw_values[3], fn, "truncate");

  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat, gpu_img_gaussian_filter(src, sigma, order, mode, cval, truncate, radius));
}

/* ---- correlate and convolve ---- */

static mrb_value correlate_or_convolve(mrb_state *mrb, long convolve) {
  const char *fn = convolve ? "convolve" : "correlate";
  mrb_value a, weights_v;
  mrb_sym kw_names[3] = {
    mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"), mrb_intern_lit(mrb, "origin"),
  };
  mrb_value kw_values[3];
  const mrb_kwargs kw = { 3, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double cval = 0.0;
  long mode = GPU_IMG_MODE_REFLECT;
  int64_t origin[2] = { 0, 0 };

  mrb_get_args(mrb, "oo:", &a, &weights_v, &kw);
  src = image_arg(mrb, a, fn);
  if (!mrb_undef_p(kw_values[0])) mode = mode_arg(mrb, kw_values[0], 1, fn);
  if (!mrb_undef_p(kw_values[1])) cval = num_arg(mrb, kw_values[1], fn, "cval");
  if (!mrb_undef_p(kw_values[2])) {
    for (int ax = 0; ax < 2; ax++) {
      origin[ax] = int_arg(mrb, axis_value(mrb, kw_values[2], ax, fn, "origin"), fn, "origin");
    }
  }
  sfloat = sfloat_class(mrb);

  /* The weights: a GPU::SFloat that the shader reads as it is, or nested
   * Arrays of numbers that the core keeps in a buffer. */
  if (gpu_rt_buffer_check(mrb, weights_v)) {
    gpu_rt_buffer *wbuf = image_array_arg(mrb, weights_v, GPU_RT_DTYPE_FLOAT32, "SFloat", "the weights");
    gpu_mrb_collect_for(mrb);
    return sfloat_result(mrb, sfloat,
                         gpu_img_correlate_buffer(src, convolve, wbuf, origin[0], origin[1], mode, cval));
  }
  if (mrb_array_p(weights_v)) {
    double *w;
    mrb_value row0;
    const mrb_int kh = RARRAY_LEN(weights_v);
    mrb_int kw_;
    row0 = kh > 0 ? mrb_ary_ref(mrb, weights_v, 0) : mrb_nil_value();
    if (!mrb_array_p(row0)) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                 "%s: the weights must be two-dimensional: an Array of rows, each an Array of numbers", fn);
    }
    kw_ = RARRAY_LEN(row0);
    /* The extents and the origins, before the numbers are read. */
    if (gpu_img_correlate_check(convolve, kh, kw_, origin[0], origin[1], mode, cval) < 0) {
      gpu_mrb_raise_last(mrb);
    }
    w = (double *)scratch(mrb, (size_t)kh * (size_t)kw_ * sizeof(double));
    for (mrb_int y = 0; y < kh; y++) {
      mrb_value row = mrb_ary_ref(mrb, weights_v, y);
      if (!mrb_array_p(row) || RARRAY_LEN(row) != kw_) {
        mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                   "%s: the rows of the weights must all be Arrays of %i numbers", fn, kw_);
      }
      for (mrb_int x = 0; x < kw_; x++) {
        w[y * kw_ + x] = num_arg(mrb, mrb_ary_ref(mrb, row, x), fn, "a weight");
      }
    }
    gpu_mrb_collect_for(mrb);
    return sfloat_result(mrb, sfloat,
                         gpu_img_correlate(src, convolve, w, kh, kw_, origin[0], origin[1], mode, cval));
  }
  mrb_raisef(mrb, E_TYPE_ERROR, "%s: the weights must be an Array of Arrays of numbers or a GPU::SFloat, got %C",
             fn, mrb_obj_class(mrb, weights_v));
  return mrb_nil_value();   /* not reached */
}

/* GPU::Image.correlate(image, weights, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_correlate(mrb_state *mrb, mrb_value self) {
  return correlate_or_convolve(mrb, 0);
}

/* GPU::Image.convolve(image, weights, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_convolve(mrb_state *mrb, mrb_value self) {
  return correlate_or_convolve(mrb, 1);
}

/* ---- zoom ---- */

/* GPU::Image.zoom(image, zoom, order: 3, mode: :constant, cval: 0.0,
 *                 grid_mode: false) */
mrb_value image_zoom(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "zoom";
  mrb_value a, zoom_v;
  mrb_sym kw_names[4] = {
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
    mrb_intern_lit(mrb, "grid_mode"),
  };
  mrb_value kw_values[4];
  const mrb_kwargs kw = { 4, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double cval = 0.0;
  long order = 3, mode = GPU_IMG_MODE_CONSTANT, grid_mode = 0;
  int64_t out[2];

  mrb_get_args(mrb, "oo:", &a, &zoom_v, &kw);
  src = image_nd_arg(mrb, a, fn);
  if (!mrb_undef_p(kw_values[0])) order = int_arg(mrb, kw_values[0], fn, "order");
  if (gpu_img_zoom_order_check(order, !mrb_undef_p(kw_values[0])) < 0) gpu_mrb_raise_last(mrb);
  if (!mrb_undef_p(kw_values[1])) mode = mode_arg(mrb, kw_values[1], 0, fn);
  if (!mrb_undef_p(kw_values[2])) cval = num_arg(mrb, kw_values[2], fn, "cval");
  if (!mrb_undef_p(kw_values[3])) grid_mode = mrb_test(kw_values[3]) ? 1 : 0;

  if (gpu_img_zoom_check(src) < 0) gpu_mrb_raise_last(mrb);
  for (int ax = 0; ax < 2; ax++) {
    double z = num_arg(mrb, axis_value(mrb, zoom_v, ax, fn, "zoom"), fn, "zoom");
    out[ax] = gpu_img_zoom_length(src, ax, z);
    if (out[ax] < 0) gpu_mrb_raise_last(mrb);
  }

  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat, gpu_img_zoom(src, out[0], out[1], order, mode, grid_mode, cval));
}

/* ---- uniform_filter and median_filter ---- */

static mrb_value rank_or_uniform(mrb_state *mrb, int is_median) {
  const char *fn = is_median ? "median_filter" : "uniform_filter";
  mrb_value a, size_v;
  mrb_sym kw_names[3] = {
    mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"), mrb_intern_lit(mrb, "origin"),
  };
  mrb_value kw_values[3];
  const mrb_kwargs kw = { 3, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  int64_t size[2], origin[2] = { 0, 0 };
  long mode = GPU_IMG_MODE_REFLECT;
  double cval = 0.0;

  mrb_get_args(mrb, "oo:", &a, &size_v, &kw);
  src = image_nd_arg(mrb, a, fn);
  for (int ax = 0; ax < 2; ax++) {
    size[ax] = int_arg(mrb, axis_value(mrb, size_v, ax, fn, "size"), fn, "size");
  }
  if (!mrb_undef_p(kw_values[0])) mode = mode_arg(mrb, kw_values[0], 1, fn);
  if (!mrb_undef_p(kw_values[1])) cval = num_arg(mrb, kw_values[1], fn, "cval");
  if (!mrb_undef_p(kw_values[2])) {
    for (int ax = 0; ax < 2; ax++) {
      origin[ax] = int_arg(mrb, axis_value(mrb, kw_values[2], ax, fn, "origin"), fn, "origin");
    }
  }
  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat,
                       is_median ? gpu_img_median_filter(src, size, mode, cval, origin)
                                 : gpu_img_uniform_filter(src, size, mode, cval, origin));
}

mrb_value image_uniform_filter(mrb_state *mrb, mrb_value self) {
  (void)self;
  return rank_or_uniform(mrb, 0);
}

mrb_value image_median_filter(mrb_state *mrb, mrb_value self) {
  (void)self;
  return rank_or_uniform(mrb, 1);
}

/* ---- shift, rotate and affine_transform ---- */

/* GPU::Image.shift(image, shift, order: 1, mode: :constant, cval: 0.0) */
mrb_value image_shift(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "shift";
  mrb_value a, shift_v;
  mrb_sym kw_names[3] = {
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
  };
  mrb_value kw_values[3];
  const mrb_kwargs kw = { 3, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double shift[2], cval = 0.0;
  long order = 1, mode = GPU_IMG_MODE_CONSTANT;

  (void)self;
  mrb_get_args(mrb, "oo:", &a, &shift_v, &kw);
  src = image_nd_arg(mrb, a, fn);
  for (int ax = 0; ax < 2; ax++) {
    shift[ax] = num_arg(mrb, axis_value(mrb, shift_v, ax, fn, "shift"), fn, "shift");
  }
  if (!mrb_undef_p(kw_values[0])) order = int_arg(mrb, kw_values[0], fn, "order");
  if (gpu_img_interp_order_check(fn, order) < 0) gpu_mrb_raise_last(mrb);
  if (!mrb_undef_p(kw_values[1])) mode = mode_arg(mrb, kw_values[1], 0, fn);
  if (!mrb_undef_p(kw_values[2])) cval = num_arg(mrb, kw_values[2], fn, "cval");

  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat, gpu_img_shift(src, shift, order, mode, cval));
}

/* GPU::Image.rotate(image, angle, reshape: true, order: 1, mode: :constant, cval: 0.0) */
mrb_value image_rotate(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "rotate";
  mrb_value a, angle_v;
  mrb_sym kw_names[4] = {
    mrb_intern_lit(mrb, "reshape"), mrb_intern_lit(mrb, "order"),
    mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
  };
  mrb_value kw_values[4];
  const mrb_kwargs kw = { 4, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double angle, cval = 0.0;
  long reshape = 1, order = 1, mode = GPU_IMG_MODE_CONSTANT;

  (void)self;
  mrb_get_args(mrb, "oo:", &a, &angle_v, &kw);
  src = image_nd_arg(mrb, a, fn);
  angle = num_arg(mrb, angle_v, fn, "angle");
  if (!mrb_undef_p(kw_values[0])) reshape = mrb_test(kw_values[0]) ? 1 : 0;
  if (!mrb_undef_p(kw_values[1])) order = int_arg(mrb, kw_values[1], fn, "order");
  if (gpu_img_interp_order_check(fn, order) < 0) gpu_mrb_raise_last(mrb);
  if (!mrb_undef_p(kw_values[2])) mode = mode_arg(mrb, kw_values[2], 0, fn);
  if (!mrb_undef_p(kw_values[3])) cval = num_arg(mrb, kw_values[3], fn, "cval");

  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat, gpu_img_rotate(src, angle, reshape, order, mode, cval));
}

/* GPU::Image.affine_transform(image, matrix, offset: [0.0, 0.0], output_shape: nil,
 *                             order: 1, mode: :constant, cval: 0.0) */
mrb_value image_affine_transform(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "affine_transform";
  mrb_value a, matrix_v;
  mrb_sym kw_names[5] = {
    mrb_intern_lit(mrb, "offset"), mrb_intern_lit(mrb, "output_shape"),
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
  };
  mrb_value kw_values[5];
  const mrb_kwargs kw = { 5, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src;
  struct RClass *sfloat;
  double matrix[4], offset[2] = { 0.0, 0.0 }, cval = 0.0;
  int64_t out_h = -1, out_w = -1;
  long order = 1, mode = GPU_IMG_MODE_CONSTANT;

  (void)self;
  mrb_get_args(mrb, "oo:", &a, &matrix_v, &kw);
  src = image_nd_arg(mrb, a, fn);
  if (!mrb_array_p(matrix_v)) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s: matrix must be a 2x2 Array of numbers, got %C",
               fn, mrb_obj_class(mrb, matrix_v));
  }
  if (RARRAY_LEN(matrix_v) != 2) {
    mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
               "%s: matrix must be a 2x2 Array, got %i rows", fn, (mrb_int)RARRAY_LEN(matrix_v));
  }
  for (int r = 0; r < 2; r++) {
    mrb_value row = mrb_ary_ref(mrb, matrix_v, r);
    if (!mrb_array_p(row) || RARRAY_LEN(row) != 2) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                 "%s: matrix must be a 2x2 Array of numbers", fn);
    }
    for (int col = 0; col < 2; col++) {
      matrix[r * 2 + col] = num_arg(mrb, mrb_ary_ref(mrb, row, col), fn, "a matrix element");
    }
  }
  if (!mrb_undef_p(kw_values[0])) {
    for (int ax = 0; ax < 2; ax++) {
      offset[ax] = num_arg(mrb, axis_value(mrb, kw_values[0], ax, fn, "offset"), fn, "offset");
    }
  }
  if (!mrb_undef_p(kw_values[1]) && !mrb_nil_p(kw_values[1])) {
    mrb_value sh = kw_values[1];
    if (!mrb_array_p(sh)) {
      mrb_raisef(mrb, E_TYPE_ERROR, "%s: output_shape must be an Array of two Integers or nil, got %C",
                 fn, mrb_obj_class(mrb, sh));
    }
    if (RARRAY_LEN(sh) != 2) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
                 "%s: output_shape must be an Array of two Integers, got %i",
                 fn, (mrb_int)RARRAY_LEN(sh));
    }
    out_h = int_arg(mrb, mrb_ary_ref(mrb, sh, 0), fn, "output_shape");
    out_w = int_arg(mrb, mrb_ary_ref(mrb, sh, 1), fn, "output_shape");
    if (out_h < 0 || out_w < 0) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
                 "%s: output_shape dimensions must be 0 or more, got [%i, %i]",
                 fn, (mrb_int)out_h, (mrb_int)out_w);
    }
  }
  if (!mrb_undef_p(kw_values[2])) order = int_arg(mrb, kw_values[2], fn, "order");
  if (gpu_img_interp_order_check(fn, order) < 0) gpu_mrb_raise_last(mrb);
  if (!mrb_undef_p(kw_values[3])) mode = mode_arg(mrb, kw_values[3], 0, fn);
  if (!mrb_undef_p(kw_values[4])) cval = num_arg(mrb, kw_values[4], fn, "cval");

  sfloat = sfloat_class(mrb);
  gpu_mrb_collect_for(mrb);
  return sfloat_result(mrb, sfloat,
                       gpu_img_affine_transform(src, matrix, offset, out_h, out_w, order, mode, cval));
}
