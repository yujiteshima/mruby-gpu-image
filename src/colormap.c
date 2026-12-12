/* colormap.c -- GPU::Image.colormap: values to RGB bytes, on the GPU.
 *
 * One dispatch of shader/colormap.comp finds each value's entry in a table of
 * 256 colors and writes three bytes. The arithmetic that decides the entry,
 * matplotlib's Normalize and Colormap, is done once for each entry instead
 * of once for each value: the table has the smallest float that gets each
 * entry, and the shader only compares. So the result does not depend on how
 * a device rounds, and it is matplotlib's.
 *
 * Who makes the table depends on the limits:
 *
 *  - Limits the caller gave: the host, in float64 (table_fill).
 *  - No limit given: the GPU, in the same batch. shader/limits.comp finds
 *    the smallest and the largest finite value, and shader/limits_table.comp
 *    makes the table from them with integer arithmetic that gives the host's
 *    words bit for bit (shader/thresholds.glsl). The host never reads the
 *    values, so the colormap does not wait for the dispatches before it.
 *  - One limit given: the host reads the values and scans them for the
 *    other, because the limit that was given may be on the wrong side of the
 *    data, and that is an error the call itself raises.
 *
 * README.md, "Design", lists the rules.
 */
#include "image_internal.h"
#include "colormap_data.h"
#include "limits_plan.h"
#include "shader/colormap_spv.h"
#include "shader/limits_spv.h"
#include "shader/limits_table_spv.h"
#include <float.h>
#include <math.h>
#include <string.h>

/* The shader's local_size_x, and the pixels one invocation handles. */
#define GROUP_SIZE 64u
#define PIXELS_PER_INVOCATION 4u

/* The table the shader reads: the 256 colors, the color of NaN, and the
 * thresholds of entries 1 to 255. */
#define TABLE_NAN 256
#define TABLE_THRESHOLDS 256   /* the threshold of entry k is at TABLE_THRESHOLDS + k */
#define TABLE_WORDS 512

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

/* What a table is made for. */
typedef struct {
  int    colormap;
  double vmin, vmax;
} table_key;

/* Like mruby-gpu-narray's pipelines, these belong to the one device of the
 * process. The gem's final gives them back.
 *
 * One table is kept, for the colormap and the limits of the last call, so
 * that frames colored with fixed limits share it. `table_ready` is set only
 * after the table is filled: a buffer whose filling failed is never used. */
static gpu_rt_pipeline *colormap_pipe;
static gpu_rt_buffer   *table_buf;
static mrb_bool         table_ready;
static table_key        table_for;

/* For limits taken from the data on the GPU. These buffers are kept from one
 * call to the next and written again by each call's dispatches, never by the
 * host after they are made: dispatches run in the order they were recorded,
 * so a colormap that still waits in the batch reads what its own call wrote.
 *
 *  - limits_bufs: what each level of the reduction writes, for an array of
 *    `limits_count` elements (0: none yet). The last one holds one pair, the
 *    limits.
 *  - data_tables: one table for each colormap. The host writes the colors
 *    once, and shader/limits_table.comp the rest in every call.
 *    `data_table_ready` is set only after the colors are written. */
static gpu_rt_pipeline *limits_pipe;
static gpu_rt_pipeline *limits_table_pipe;
static gpu_rt_buffer   *limits_bufs[IMAGE_LIMITS_MAX_LEVELS];
static size_t           limits_count;
static gpu_rt_buffer   *data_tables[COLORMAP_COUNT];
static mrb_bool         data_table_ready[COLORMAP_COUNT];

static void limits_bufs_release(mrb_state *mrb) {
  limits_count = 0;
  for (int i = 0; i < IMAGE_LIMITS_MAX_LEVELS; i++) {
    if (limits_bufs[i]) gpu_rt_buffer_release(mrb, limits_bufs[i]);
    limits_bufs[i] = NULL;
  }
}

void image_colormap_final(mrb_state *mrb) {
  if (table_buf) gpu_rt_buffer_release(mrb, table_buf);
  table_buf = NULL;
  table_ready = FALSE;
  limits_bufs_release(mrb);
  for (int i = 0; i < COLORMAP_COUNT; i++) {
    if (data_tables[i]) gpu_rt_buffer_release(mrb, data_tables[i]);
    data_tables[i] = NULL;
    data_table_ready[i] = FALSE;
  }
  gpu_rt_pipeline_release(mrb, colormap_pipe);   /* NULL is ignored */
  gpu_rt_pipeline_release(mrb, limits_pipe);
  gpu_rt_pipeline_release(mrb, limits_table_pipe);
  colormap_pipe = NULL;
  limits_pipe = NULL;
  limits_table_pipe = NULL;
}

/* The key of a float: an integer that orders as the floats do, from
 * -infinity to +infinity. shader/colormap.comp makes the same key. */
static uint32_t key_of(float x) {
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

static float float_of(uint32_t key) {
  uint32_t bits = (key & 0x80000000u) ? key & 0x7fffffffu : ~key;
  float x;
  memcpy(&x, &bits, sizeof(x));
  return x;
}

/* The table entry of `x`, which is not NaN, for vmin < vmax: what matplotlib
 * 3.9 with NumPy 2 computes for a float32 array, step by step.
 *
 *   Normalize:  result -= vmin;  result /= (vmax - vmin)
 *   Colormap:   xa *= 256;  xa == 256 becomes 255;  below 0 is the first
 *               entry, 256 and above the last;  the rest is cut off
 *
 * The array is float32 and matplotlib makes the limits float64, also when
 * they are values of the array. So NumPy computes each of the two steps of
 * Normalize in float64 and rounds its result to float32, and the last step
 * is float32. The volatile variables keep each rounding where NumPy has it. */
static uint32_t entry_of(float x, const table_key *k) {
  volatile float d = (float)((double)x - k->vmin);
  volatile float t = (float)((double)d / (k->vmax - k->vmin));
  volatile float s = t * 256.0f;

  if (s == 256.0f) return 255;
  if (s < 0.0f) return 0;
  if (s >= 256.0f) return 255;
  return (uint32_t)s;   /* 0 <= s < 256, and never NaN: the range is finite and not 0 */
}

/* Fill words[0..255] with the colors of a colormap. */
static void table_colors(uint32_t words[256], int colormap) {
  const colormap_def *def = &colormap_defs[colormap];

  for (uint32_t i = 0; i < 256; i++) {
    if (def->rgb) {
      words[i] = (uint32_t)def->rgb[i][0] | ((uint32_t)def->rgb[i][1] << 8) |
                 ((uint32_t)def->rgb[i][2] << 16);
    }
    else {
      words[i] = i * 0x010101u;
    }
  }
}

/* Fill `words` with the table for `k`. */
static void table_fill(uint32_t words[TABLE_WORDS], const table_key *k) {
  table_colors(words, k->colormap);

  if (k->vmin == k->vmax) {
    /* matplotlib's Normalize gives 0 for every value then, NaN and infinity
     * too: all get the first entry. No key reaches these thresholds. */
    words[TABLE_NAN] = words[0];
    for (uint32_t e = 1; e < 256; e++) words[TABLE_THRESHOLDS + e] = 0xFFFFFFFFu;
    return;
  }

  words[TABLE_NAN] = NAN_COLOR;
  /* The entry never decreases as the value grows, -infinity gets entry 0 and
   * +infinity entry 255, so each entry's threshold is found by bisection
   * over the keys. `lo` only moves up from one entry to the next. */
  {
    uint32_t lo = key_of(-INFINITY);
    const uint32_t top = key_of(INFINITY);
    for (uint32_t e = 1; e < 256; e++) {
      uint32_t below = lo, at = top;   /* entry_of(below) < e <= entry_of(at) */
      while (at - below > 1) {
        uint32_t mid = below + (at - below) / 2;
        if (entry_of(float_of(mid), k) >= e) at = mid; else below = mid;
      }
      words[TABLE_THRESHOLDS + e] = at;
      lo = below;
    }
  }
}

/* The table for `k` as a GPU buffer: the one kept from the last call if it
 * was made for the same colormap and limits, or a new one. */
static gpu_rt_buffer *colormap_table(mrb_state *mrb, gpu_rt_context *ctx, const table_key *k) {
  uint32_t words[TABLE_WORDS];
  void *mem;

  if (table_ready && table_for.colormap == k->colormap && table_for.vmin == k->vmin &&
      table_for.vmax == k->vmax) {
    return table_buf;
  }

  /* Dispatches already recorded may still read the old table, so it is not
   * written again: it is released, which frees it once they have run, and a
   * new one is made. */
  table_ready = FALSE;
  if (table_buf) gpu_rt_buffer_release(mrb, table_buf);
  table_buf = NULL;

  table_fill(words, k);
  {
    gpu_rt_buffer_desc desc = {
      .usage = GPU_RT_BUFFER_STORAGE,
      .dtype = GPU_RT_DTYPE_INT32,
      .ndim = 1, .shape = { TABLE_WORDS },
    };
    table_buf = gpu_rt_buffer_create(mrb, ctx, &desc);
  }
  /* If the mapping raises, table_ready stays FALSE, and the next call
   * releases this buffer and starts again. */
  mem = gpu_rt_buffer_map(mrb, table_buf);
  memcpy(mem, words, sizeof(words));
  gpu_rt_buffer_unmap(mrb, table_buf);
  table_for = *k;
  table_ready = TRUE;
  return table_buf;
}

/* A buffer of `words` 32-bit words. */
static gpu_rt_buffer *words_buffer(mrb_state *mrb, gpu_rt_context *ctx, uint32_t words) {
  gpu_rt_buffer_desc desc = {
    .usage = GPU_RT_BUFFER_STORAGE,
    .dtype = GPU_RT_DTYPE_INT32,
    .ndim = 1, .shape = { words },
  };
  return gpu_rt_buffer_create(mrb, ctx, &desc);
}

/* The table of `colormap` for the limits of `src` itself, its smallest and
 * its largest finite value: record the dispatches that find the limits and
 * fill the table, and return the table. Nothing is read on the host. `src`
 * has `n` elements, and n is not 0. */
static gpu_rt_buffer *colormap_data_table(mrb_state *mrb, gpu_rt_context *ctx, gpu_rt_buffer *src,
                                          size_t n, int colormap) {
  image_limits_plan plan;
  image_limits_status status = image_limits_plan_make(n, &plan);
  gpu_rt_buffer *in = src, *table;

  if (status != IMAGE_LIMITS_OK) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "colormap: %s", image_limits_status_message(status));
  }

  if (!limits_pipe) {
    gpu_rt_layout layout = { .storage_buffers = 2, .push_constant_size = 8 };
    limits_pipe = gpu_rt_pipeline_create(mrb, ctx, image_limits_spv, sizeof(image_limits_spv),
                                         &layout, "colormap_limits", NULL);
  }
  if (!limits_table_pipe) {
    gpu_rt_layout layout = { .storage_buffers = 2 };
    limits_table_pipe = gpu_rt_pipeline_create(mrb, ctx, image_limits_table_spv,
                                               sizeof(image_limits_table_spv), &layout,
                                               "colormap_table", NULL);
  }

  /* The buffers of the reduction, for this many elements. If a creation
   * raises, limits_count stays 0 and the next call starts again. */
  if (limits_count != n) {
    limits_bufs_release(mrb);
    for (uint32_t i = 0; i < plan.levels; i++) {
      limits_bufs[i] = words_buffer(mrb, ctx, 2u * plan.level[i].groups);
    }
    limits_count = n;
  }

  /* The table, with its colors. If the mapping raises, the flag stays FALSE
   * and the next call releases this buffer and starts again. */
  if (!data_table_ready[colormap]) {
    uint32_t colors[256];
    void *mem;

    if (data_tables[colormap]) gpu_rt_buffer_release(mrb, data_tables[colormap]);
    data_tables[colormap] = NULL;
    table_colors(colors, colormap);
    data_tables[colormap] = words_buffer(mrb, ctx, TABLE_WORDS);
    mem = gpu_rt_buffer_map(mrb, data_tables[colormap]);
    memcpy(mem, colors, sizeof(colors));
    gpu_rt_buffer_unmap(mrb, data_tables[colormap]);
    data_table_ready[colormap] = TRUE;
  }
  table = data_tables[colormap];

  for (uint32_t i = 0; i < plan.levels; i++) {
    uint32_t pc[2] = { plan.level[i].count, i > 0 };   /* elements, and whether they are pairs */
    gpu_rt_buffer *bufs[2] = { in, limits_bufs[i] };
    gpu_rt_dispatch_desc d = {
      .pipeline = limits_pipe,
      .buffers = bufs, .buffer_count = 2,
      .push_constants = pc, .push_constant_size = sizeof(pc),
      .groups = { plan.level[i].groups },
      .label = "colormap_limits",
    };
    gpu_rt_dispatch(mrb, &d);
    in = limits_bufs[i];
  }
  {
    gpu_rt_buffer *bufs[2] = { in, table };   /* `in` is the one pair that is left */
    gpu_rt_dispatch_desc d = {
      .pipeline = limits_table_pipe,
      .buffers = bufs, .buffer_count = 2,
      .groups = { 256u / GROUP_SIZE },   /* one invocation for each word */
      .label = "colormap_table",
    };
    gpu_rt_dispatch(mrb, &d);
  }
  return table;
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
  /* The values are float32, so a limit no float32 can hold is a mistake. */
  if (!isfinite(*out) || fabs(*out) > (double)FLT_MAX) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s must be a finite float32 value, got %f", name, *out);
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
  gpu_rt_buffer *src, *dst, *table;
  table_key key;
  struct RClass *uint8;
  uint32_t shape[GPU_RT_MAX_DIMS];
  size_t n;
  int index;
  double vmin = 0.0, vmax = 0.0;
  mrb_bool has_vmin, has_vmax, from_data;

  mrb_get_args(mrb, "o|o:", &a, &name, &kw);

  src = image_array_arg(mrb, a, GPU_RT_DTYPE_FLOAT32, "SFloat", "the values");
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
   * as in matplotlib's imshow. When neither was given, the GPU finds both
   * (colormap_data_table) and nothing is read here. When one was given, the
   * values are read on the host, which waits for the dispatches that write
   * them: only so can a limit on the wrong side of the data be an error. */
  from_data = !has_vmin && !has_vmax && n > 0;
  if (!from_data && (!has_vmin || !has_vmax)) {
    float lo = INFINITY, hi = -INFINITY;
    if (n > 0) {
      const float *values = (const float *)gpu_rt_buffer_map(mrb, src);
      for (size_t i = 0; i < n; i++) {
        float x = values[i];
        if (!isfinite(x)) continue;
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      gpu_rt_buffer_unmap(mrb, src);
    }
    if (lo > hi) {
      /* No finite value, or no value at all: 0 and 1, moved if the limit that
       * was given is on the wrong side, so that this is never an error. */
      if (!has_vmin) vmin = has_vmax && vmax < 0.0 ? vmax : 0.0;
      if (!has_vmax) vmax = has_vmin && vmin > 1.0 ? vmin : 1.0;
    }
    else {
      if (!has_vmin) vmin = (double)lo;
      if (!has_vmax) vmax = (double)hi;
    }
  }
  if (vmin > vmax) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "vmin (%f) must not be greater than vmax (%f)",
               vmin, vmax);
  }
  key.colormap = index;
  key.vmin = vmin;
  key.vmax = vmax;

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

  if (from_data) {
    /* An image too large for the colormap's one dispatch must leave nothing
     * in the batch: gpu_rt_dispatch() would raise for it below, but only
     * after the limits' dispatches, which are smaller, were recorded. The
     * message is the runtime's. */
    size_t groups = ((n + PIXELS_PER_INVOCATION - 1) / PIXELS_PER_INVOCATION + GROUP_SIZE - 1) / GROUP_SIZE;
    gpu_rt_device_info info;

    gpu_rt_context_info(mrb, ctx, &info);
    if (groups > info.max_workgroups) {
      mrb_raisef(mrb, E_ARGUMENT_ERROR,
                 "colormap: array too large for one dispatch: %i workgroups needed, device allows %i "
                 "(about %i elements)",
                 (mrb_int)groups, (mrb_int)info.max_workgroups,
                 (mrb_int)info.max_workgroups * (mrb_int)(GROUP_SIZE * PIXELS_PER_INVOCATION));
    }
    table = colormap_data_table(mrb, ctx, src, n, index);
  }
  else {
    table = colormap_table(mrb, ctx, &key);
  }
  if (!colormap_pipe) {
    gpu_rt_layout layout = { .storage_buffers = 3, .push_constant_size = 4 };
    colormap_pipe = gpu_rt_pipeline_create(mrb, ctx, image_colormap_spv,
                                           sizeof(image_colormap_spv), &layout,
                                           "colormap", NULL);
  }

  {
    uint32_t pc = (uint32_t)n;
    size_t invocations = (n + PIXELS_PER_INVOCATION - 1) / PIXELS_PER_INVOCATION;
    gpu_rt_buffer *bufs[3] = { src, dst, table };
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
