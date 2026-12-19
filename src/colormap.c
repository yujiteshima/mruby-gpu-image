/* colormap.c -- GPU::Image.colormap and GPU::Image.colormaps: the binding for
 * mruby of the core's colormap (src/core/colormap.c).
 *
 * What is here reads the Ruby arguments: the colormap's name, a Symbol or a
 * String, and the limits, Integers or Floats. A limit no float32 holds, and
 * limits in the wrong order, raise here too, because the message prints the
 * numbers as mruby prints a Float; the core checks them as well, for a
 * caller in C.
 */
#include "image_internal.h"
#include <float.h>
#include <math.h>
#include <string.h>

static long colormap_index(mrb_state *mrb, mrb_value name) {
  const char *s;
  mrb_int len;
  const long count = gpu_img_colormap_count();

  if (mrb_symbol_p(name)) {
    s = mrb_sym_name_len(mrb, mrb_symbol(name), &len);
  }
  else if (mrb_string_p(name)) {
    s = RSTRING_PTR(name);
    len = RSTRING_LEN(name);
  }
  else {
    mrb_raisef(mrb, E_TYPE_ERROR, "the colormap's name must be a Symbol or a String, got %C",
               mrb_obj_class(mrb, name));
  }
  for (long i = 0; i < count; i++) {
    const char *known = gpu_img_colormap_name(i);
    if ((size_t)len == strlen(known) && memcmp(s, known, (size_t)len) == 0) return i;
  }
  mrb_raisef(mrb, E_ARGUMENT_ERROR,
             "unknown colormap %v (GPU::Image.colormaps lists the names)", name);
  return 0;   /* not reached */
}

/* vmin: or vmax: as a number. Returns FALSE for nil or a keyword that was not
 * given, which means "take it from the data". */
static mrb_bool limit_arg(mrb_state *mrb, mrb_value v, const char *name, double *out) {
  if (mrb_undef_p(v) || mrb_nil_p(v)) return FALSE;
  if (mrb_integer_p(v)) {
    *out = (double)mrb_integer(v);
  }
  else if (mrb_float_p(v)) {
    *out = (double)mrb_float(v);
  }
  else {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s must be a number or nil, got %C", name,
               mrb_obj_class(mrb, v));
  }
  /* The values are float32, so a limit no float32 can hold is a mistake. */
  if (!isfinite(*out) || fabs(*out) > (double)FLT_MAX) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s must be a finite float32 value, got %f", name, *out);
  }
  return TRUE;
}

mrb_value image_colormaps(mrb_state *mrb, mrb_value self) {
  const long count = gpu_img_colormap_count();
  mrb_value names = mrb_ary_new_capa(mrb, (mrb_int)count);
  for (long i = 0; i < count; i++) {
    mrb_ary_push(mrb, names, mrb_symbol_value(mrb_intern_cstr(mrb, gpu_img_colormap_name(i))));
  }
  return names;
}

mrb_value image_colormap(mrb_state *mrb, mrb_value self) {
  mrb_value a, name = mrb_nil_value();
  mrb_sym kw_names[2] = { mrb_intern_lit(mrb, "vmin"), mrb_intern_lit(mrb, "vmax") };
  mrb_value kw_values[2];
  const mrb_kwargs kw = { 2, 0, kw_names, kw_values, NULL };
  gpu_rt_buffer *src, *dst;
  struct RClass *uint8;
  long index, from_data;
  double vmin = 0.0, vmax = 0.0, limits[2];
  mrb_bool has_vmin, has_vmax;

  mrb_get_args(mrb, "o|o:", &a, &name, &kw);

  src = image_array_arg(mrb, a, GPU_RT_DTYPE_FLOAT32, "SFloat", "the values");
  if (gpu_img_colormap_check(src) < 0) gpu_mrb_raise_last(mrb);
  index = mrb_nil_p(name) ? gpu_img_colormap_default() : colormap_index(mrb, name);
  has_vmin = limit_arg(mrb, kw_values[0], "vmin", &vmin);
  has_vmax = limit_arg(mrb, kw_values[1], "vmax", &vmax);

  from_data = gpu_img_colormap_limits(src, has_vmin, vmin, has_vmax, vmax, limits);
  if (from_data < 0) gpu_mrb_raise_last(mrb);
  if (!from_data) {
    vmin = limits[0];
    vmax = limits[1];
    if (vmin > vmax) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR, "vmin (%f) must not be greater than vmax (%f)",
                 vmin, vmax);
    }
  }

  /* The class of the result comes from mruby-gpu-narray. */
  uint8 = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "UInt8");
  gpu_mrb_collect_for(mrb);
  dst = gpu_img_colormap(src, index, from_data, vmin, vmax);
  if (!dst) gpu_mrb_raise_last(mrb);
  return gpu_rt_buffer_wrap(mrb, uint8, dst);
}
