/* colormap.c -- GPU::Image.colormap: values to RGB bytes, on the GPU.
 *
 * One dispatch of shader/colormap.comp normalizes each value, looks it up in
 * a table of 256 colors and writes three bytes. The table is a small GPU
 * buffer, one per colormap, created the first time the colormap is used.
 *
 * The rules follow matplotlib's Normalize and Colormap; README.md, "Design",
 * lists them.
 */
#include "image_internal.h"
#include "colormap_data.h"
#include "shader/colormap_spv.h"
#include <math.h>
#include <string.h>

/* The shader's local_size_x, and the pixels one invocation handles. */
#define GROUP_SIZE 64u
#define PIXELS_PER_INVOCATION 4u

/* The table has one more entry than the colormap: the color of NaN. */
#define LUT_ENTRIES 257
#define LUT_NAN 256

/* What NaN becomes: black. matplotlib's default "bad" color is (0, 0, 0)
 * with alpha 0, and an RGB image has no alpha. */
#define NAN_COLOR 0x000000u

typedef struct {
  const char *name;
  const uint8_t (*rgb)[3];   /* NULL: the gray ramp, entry i is (i, i, i) */
} colormap_def;

/* The names are matplotlib's. */
static const colormap_def colormap_defs[] = {
  { "gray",    NULL },
  { "viridis", image_cmap_viridis },
  { "magma",   image_cmap_magma },
  { "inferno", image_cmap_inferno },
  { "plasma",  image_cmap_plasma },
};
#define COLORMAP_COUNT ((int)(sizeof(colormap_defs) / sizeof(colormap_defs[0])))
#define DEFAULT_COLORMAP 1   /* viridis, as in matplotlib */

/* Like mruby-gpu-narray's pipelines, these belong to the one device of the
 * process. The gem's final gives them back. */
static gpu_rt_pipeline *colormap_pipe;
static gpu_rt_buffer   *colormap_luts[sizeof(colormap_defs) / sizeof(colormap_defs[0])];

void image_colormap_final(mrb_state *mrb) {
  for (int i = 0; i < COLORMAP_COUNT; i++) {
    if (colormap_luts[i]) gpu_rt_buffer_release(mrb, colormap_luts[i]);
    colormap_luts[i] = NULL;
  }
  gpu_rt_pipeline_release(mrb, colormap_pipe);   /* NULL is ignored */
  colormap_pipe = NULL;
}

static gpu_rt_buffer *colormap_lut(mrb_state *mrb, gpu_rt_context *ctx, int index) {
  const colormap_def *def = &colormap_defs[index];
  gpu_rt_buffer *buf;
  uint32_t words[LUT_ENTRIES];
  void *mem;

  if (colormap_luts[index]) return colormap_luts[index];

  for (uint32_t i = 0; i < 256; i++) {
    if (def->rgb) {
      words[i] = (uint32_t)def->rgb[i][0] | ((uint32_t)def->rgb[i][1] << 8) |
                 ((uint32_t)def->rgb[i][2] << 16);
    }
    else {
      words[i] = i * 0x010101u;
    }
  }
  words[LUT_NAN] = NAN_COLOR;

  {
    gpu_rt_buffer_desc desc = {
      .usage = GPU_RT_BUFFER_STORAGE,
      .dtype = GPU_RT_DTYPE_INT32,
      .ndim = 1, .shape = { LUT_ENTRIES },
    };
    buf = gpu_rt_buffer_create(mrb, ctx, &desc);
  }
  /* Keep it before mapping: if the mapping raises, the final still frees it. */
  colormap_luts[index] = buf;
  mem = gpu_rt_buffer_map(mrb, buf);
  memcpy(mem, words, sizeof(words));
  gpu_rt_buffer_unmap(mrb, buf);
  return buf;
}

static int colormap_index(mrb_state *mrb, mrb_value name) {
  const char *s;
  mrb_int len;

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
  for (int i = 0; i < COLORMAP_COUNT; i++) {
    if ((size_t)len == strlen(colormap_defs[i].name) &&
        memcmp(s, colormap_defs[i].name, (size_t)len) == 0) {
      return i;
    }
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
  if (!isfinite(*out)) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s must be finite, got %f", name, *out);
  }
  return TRUE;
}

mrb_value image_colormaps(mrb_state *mrb, mrb_value self) {
  mrb_value names = mrb_ary_new_capa(mrb, COLORMAP_COUNT);
  for (int i = 0; i < COLORMAP_COUNT; i++) {
    mrb_ary_push(mrb, names, mrb_symbol_value(mrb_intern_cstr(mrb, colormap_defs[i].name)));
  }
  return names;
}

mrb_value image_colormap(mrb_state *mrb, mrb_value self) {
  mrb_value a, name = mrb_nil_value(), result;
  mrb_sym kw_names[2] = { mrb_intern_lit(mrb, "vmin"), mrb_intern_lit(mrb, "vmax") };
  mrb_value kw_values[2];
  const mrb_kwargs kw = { 2, 0, kw_names, kw_values, NULL };
  gpu_rt_context *ctx;
  gpu_rt_buffer *src, *dst, *lut;
  struct RClass *uint8;
  uint32_t shape[GPU_RT_MAX_DIMS];
  size_t n;
  int index;
  double vmin = 0.0, vmax = 0.0;
  mrb_bool has_vmin, has_vmax;

  mrb_get_args(mrb, "o|o:", &a, &name, &kw);

  src = image_array_arg(mrb, a, GPU_RT_DTYPE_FLOAT32, "the values");
  if (gpu_rt_buffer_ndim(mrb, src) != 2) {
    image_shape_error(mrb, src, "the values", "two-dimensional, [height, width]");
  }
  index = mrb_nil_p(name) ? DEFAULT_COLORMAP : colormap_index(mrb, name);
  has_vmin = limit_arg(mrb, kw_values[0], "vmin", &vmin);
  has_vmax = limit_arg(mrb, kw_values[1], "vmax", &vmax);

  gpu_rt_buffer_shape(mrb, src, shape);
  n = gpu_rt_buffer_count(mrb, src);
  /* The shader counts bytes of output in 32 bits. */
  if (n > (UINT32_MAX - 3u) / 3u) {
    image_shape_error(mrb, src, "the values", "at most 1431655764 elements");
  }

  /* A limit that was not given is the smallest or the largest finite value,
   * as in matplotlib's imshow. This reads the values on the host, so it
   * waits for the dispatches that write them. */
  if ((!has_vmin || !has_vmax) && n > 0) {
    const float *values = (const float *)gpu_rt_buffer_map(mrb, src);
    float lo = INFINITY, hi = -INFINITY;
    for (size_t i = 0; i < n; i++) {
      float x = values[i];
      if (!isfinite(x)) continue;
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
    gpu_rt_buffer_unmap(mrb, src);
    if (lo > hi) { lo = 0.0f; hi = 1.0f; }   /* no finite value at all */
    if (!has_vmin) vmin = (double)lo;
    if (!has_vmax) vmax = (double)hi;
  }
  if (vmin > vmax) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "vmin (%f) must not be greater than vmax (%f)",
               vmin, vmax);
  }

  ctx = gpu_rt_context_get(mrb);
  /* The class of the result comes from mruby-gpu-narray. */
  uint8 = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "UInt8");

  {
    gpu_rt_buffer_desc desc = {
      .usage = GPU_RT_BUFFER_STORAGE,
      .dtype = GPU_RT_DTYPE_UINT8,
      .ndim = 3, .shape = { shape[0], shape[1], 3 },
    };
    dst = gpu_rt_buffer_create(mrb, ctx, &desc);
  }
  /* Wrap at once: from here the GC frees `dst`, whatever raises. */
  result = gpu_rt_buffer_wrap(mrb, uint8, dst);
  if (n == 0) return result;

  lut = colormap_lut(mrb, ctx, index);
  if (!colormap_pipe) {
    gpu_rt_layout layout = { .storage_buffers = 3, .push_constant_size = 12 };
    colormap_pipe = gpu_rt_pipeline_create(mrb, ctx, image_colormap_spv,
                                           sizeof(image_colormap_spv), &layout,
                                           "colormap", NULL);
  }

  {
    struct { uint32_t n; float vmin; float range; } pc = {
      (uint32_t)n, (float)vmin, (float)(vmax - vmin)
    };
    size_t invocations = (n + PIXELS_PER_INVOCATION - 1) / PIXELS_PER_INVOCATION;
    gpu_rt_buffer *bufs[3] = { src, dst, lut };
    gpu_rt_dispatch_desc d = {
      .pipeline = colormap_pipe,
      .buffers = bufs, .buffer_count = 3,
      .push_constants = &pc, .push_constant_size = sizeof(pc),
      .groups = { (uint32_t)((invocations + GROUP_SIZE - 1) / GROUP_SIZE) },
      .label = "colormap",
    };
    gpu_rt_dispatch(mrb, &d);
  }
  return result;
}
