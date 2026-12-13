/* colormap.c -- the colormap of the core: values to RGB bytes, on the GPU.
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
 *    data, and that is an error the call itself reports.
 *
 * README.md, "Design", lists the rules.
 */

/* The table's thresholds come from float64 and float32 arithmetic on the
 * host (entry_of), and both forms must get the same bits on every machine:
 * no contraction into fused multiply-adds, which compilers may do by default
 * where the target has them. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include "gpu_image_core_internal.h"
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

/* The shader counts bytes of output in 32 bits. */
#define MAX_VALUES ((UINT32_MAX - 3u) / 3u)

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

/* Like the pipelines of mruby-gpu-narray's core, these belong to the one
 * device of the process. gpu_img_shutdown() gives them back.
 *
 * One table is kept, for the colormap and the limits of the last call, so
 * that frames colored with fixed limits share it. `table_ready` is set only
 * after the table is filled: a buffer whose filling failed is never used. */
static gpu_core_pipeline *colormap_pipe;
static gpu_core_buffer   *table_buf;
static int                table_ready;
static table_key          table_for;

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
static gpu_core_pipeline *limits_pipe;
static gpu_core_pipeline *limits_table_pipe;
static gpu_core_buffer   *limits_bufs[IMAGE_LIMITS_MAX_LEVELS];
static size_t             limits_count;
static gpu_core_buffer   *data_tables[COLORMAP_COUNT];
static int                data_table_ready[COLORMAP_COUNT];

static void limits_bufs_release(void) {
  limits_count = 0;
  for (int i = 0; i < IMAGE_LIMITS_MAX_LEVELS; i++) {
    gpu_core_buffer_release(limits_bufs[i]);   /* NULL is ignored */
    limits_bufs[i] = NULL;
  }
}

void img_colormap_release(void) {
  gpu_core_buffer_release(table_buf);
  table_buf = NULL;
  table_ready = 0;
  limits_bufs_release();
  for (int i = 0; i < COLORMAP_COUNT; i++) {
    gpu_core_buffer_release(data_tables[i]);
    data_tables[i] = NULL;
    data_table_ready[i] = 0;
  }
  gpu_core_pipeline_release(colormap_pipe);   /* NULL is ignored */
  gpu_core_pipeline_release(limits_pipe);
  gpu_core_pipeline_release(limits_table_pipe);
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

/* A buffer of `words` 32-bit words. */
static gpu_core_buffer *words_buffer(uint32_t words) {
  return gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_INT32, 1, words, 0, 0, 0);
}

/* The table for `k` as a GPU buffer: the one kept from the last call if it
 * was made for the same colormap and limits, or a new one. NULL on
 * failure. */
static gpu_core_buffer *colormap_table(const table_key *k) {
  uint32_t words[TABLE_WORDS];
  void *mem;

  if (table_ready && table_for.colormap == k->colormap && table_for.vmin == k->vmin &&
      table_for.vmax == k->vmax) {
    return table_buf;
  }

  /* Dispatches already recorded may still read the old table, so it is not
   * written again: it is released, which frees it once they have run, and a
   * new one is made. */
  table_ready = 0;
  gpu_core_buffer_release(table_buf);
  table_buf = NULL;

  table_fill(words, k);
  table_buf = words_buffer(TABLE_WORDS);
  if (!table_buf) return NULL;
  /* If the mapping fails, table_ready stays 0, and the next call releases
   * this buffer and starts again. */
  mem = gpu_core_buffer_map(table_buf);
  if (!mem) return NULL;
  memcpy(mem, words, sizeof(words));
  gpu_core_buffer_unmap(table_buf);
  table_for = *k;
  table_ready = 1;
  return table_buf;
}

/* The table of `colormap` for the limits of `src` itself, its smallest and
 * its largest finite value: record the dispatches that find the limits and
 * fill the table, and return the table. Nothing is read on the host. `src`
 * has `n` elements, and n is not 0. NULL on failure. */
static gpu_core_buffer *colormap_data_table(gpu_core_buffer *src, size_t n, int colormap) {
  image_limits_plan plan;
  image_limits_status status = image_limits_plan_make(n, &plan);
  gpu_core_buffer *in = src, *table;

  if (status != IMAGE_LIMITS_OK) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "colormap: %s", image_limits_status_message(status));
    return NULL;
  }

  if (!limits_pipe) {
    limits_pipe = gpu_core_pipeline_create(image_limits_spv, sizeof(image_limits_spv), 2, 8, 0,
                                           "colormap_limits");
    if (!limits_pipe) return NULL;
  }
  if (!limits_table_pipe) {
    limits_table_pipe = gpu_core_pipeline_create(image_limits_table_spv,
                                                 sizeof(image_limits_table_spv), 2, 0, 0,
                                                 "colormap_table");
    if (!limits_table_pipe) return NULL;
  }

  /* The buffers of the reduction, for this many elements. If a creation
   * fails, limits_count stays 0 and the next call starts again. */
  if (limits_count != n) {
    limits_bufs_release();
    for (uint32_t i = 0; i < plan.levels; i++) {
      limits_bufs[i] = words_buffer(2u * plan.level[i].groups);
      if (!limits_bufs[i]) return NULL;
    }
    limits_count = n;
  }

  /* The table, with its colors. If the mapping fails, the flag stays 0 and
   * the next call releases this buffer and starts again. */
  if (!data_table_ready[colormap]) {
    uint32_t colors[256];
    void *mem;

    gpu_core_buffer_release(data_tables[colormap]);
    data_tables[colormap] = NULL;
    table_colors(colors, colormap);
    data_tables[colormap] = words_buffer(TABLE_WORDS);
    if (!data_tables[colormap]) return NULL;
    mem = gpu_core_buffer_map(data_tables[colormap]);
    if (!mem) return NULL;
    memcpy(mem, colors, sizeof(colors));
    gpu_core_buffer_unmap(data_tables[colormap]);
    data_table_ready[colormap] = 1;
  }
  table = data_tables[colormap];

  for (uint32_t i = 0; i < plan.levels; i++) {
    uint32_t pc[2] = { plan.level[i].count, i > 0 };   /* elements, and whether they are pairs */
    gpu_core_buffer *bufs[2] = { in, limits_bufs[i] };
    gpu_core_dispatch_desc d = {
      .pipeline = limits_pipe,
      .buffers = bufs, .buffer_count = 2,
      .push_constants = pc, .push_constant_size = sizeof(pc),
      .groups = { plan.level[i].groups },
      .label = "colormap_limits",
    };
    if (gpu_core_dispatch(&d) != 0) return NULL;
    in = limits_bufs[i];
  }
  {
    gpu_core_buffer *bufs[2] = { in, table };   /* `in` is the one pair that is left */
    gpu_core_dispatch_desc d = {
      .pipeline = limits_table_pipe,
      .buffers = bufs, .buffer_count = 2,
      .groups = { 256u / GROUP_SIZE },   /* one invocation for each word */
      .label = "colormap_table",
    };
    if (gpu_core_dispatch(&d) != 0) return NULL;
  }
  return table;
}

/* ---- The functions of gpu_image_core.h ---- */

long gpu_img_colormap_count(void) {
  return COLORMAP_COUNT;
}

const char *gpu_img_colormap_name(long index) {
  return index >= 0 && index < COLORMAP_COUNT ? colormap_defs[index].name : NULL;
}

long gpu_img_colormap_default(void) {
  return DEFAULT_COLORMAP;
}

long gpu_img_colormap_check(const gpu_core_buffer *values) {
  if (img_array_check(values, GPU_CORE_DTYPE_FLOAT32, "the values") < 0) return -1;
  if (gpu_core_buffer_ndim(values) != 2) {
    return img_shape_fail(values, "the values", "two-dimensional, [height, width]");
  }
  return 0;
}

/* The checks that come after the name and the limits are read. */
static long count_check(const gpu_core_buffer *values) {
  if (gpu_core_buffer_count(values) > MAX_VALUES) {
    return img_shape_fail(values, "the values", "at most 1431655764 elements");
  }
  return 0;
}

/* v as a message prints it: a NaN without its sign bit, which %g shows with
 * glibc ("-nan") and Ruby never shows. As in ndimage.c. */
static double shown(double v) {
  return isnan(v) ? fabs(v) : v;
}

/* The values are float32, so a limit no float32 can hold is a mistake. The
 * binding checks this first, to print the number its own way. */
static long limit_check(const char *name, double v) {
  if (!isfinite(v) || fabs(v) > (double)FLT_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s must be a finite float32 value, got %g", name, shown(v));
  }
  return 0;
}

long gpu_img_colormap_limits(gpu_core_buffer *values, long has_vmin, double vmin, long has_vmax,
                             double vmax, double *limits) {
  size_t n;

  if (gpu_img_colormap_check(values) < 0) return -1;
  if ((has_vmin && limit_check("vmin", vmin) < 0) || (has_vmax && limit_check("vmax", vmax) < 0)) {
    return -1;
  }
  if (count_check(values) < 0) return -1;
  if (!limits) return gpu_core_fail(GPU_CORE_ARGUMENT, "colormap: no room for the limits (NULL)");
  n = gpu_core_buffer_count(values);

  /* A limit that was not given is the smallest or the largest finite value,
   * as in matplotlib's imshow. When neither was given, the GPU finds both
   * (colormap_data_table) and nothing is read here. When one was given, the
   * values are read on the host, which waits for the dispatches that write
   * them: only so can a limit on the wrong side of the data be an error. */
  if (!has_vmin && !has_vmax && n > 0) return 1;
  if (!has_vmin || !has_vmax) {
    float lo = INFINITY, hi = -INFINITY;
    if (n > 0) {
      const float *v = (const float *)gpu_core_buffer_map(values);
      if (!v) return -1;
      for (size_t i = 0; i < n; i++) {
        float x = v[i];
        if (!isfinite(x)) continue;
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      gpu_core_buffer_unmap(values);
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
  limits[0] = vmin;
  limits[1] = vmax;
  return 0;
}

gpu_core_buffer *gpu_img_colormap(gpu_core_buffer *values, long colormap, long from_data,
                                  double vmin, double vmax) {
  gpu_core_buffer *dst, *table;
  size_t n;
  uint32_t height, width;

  if (gpu_img_colormap_check(values) < 0) return NULL;
  if (colormap < 0 || colormap >= COLORMAP_COUNT) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "colormap: no colormap %ld; they are 0 to %d", colormap,
                  COLORMAP_COUNT - 1);
    return NULL;
  }
  if (!from_data) {
    if (limit_check("vmin", vmin) < 0 || limit_check("vmax", vmax) < 0) return NULL;
    if (vmin > vmax) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "vmin (%g) must not be greater than vmax (%g)", vmin, vmax);
      return NULL;
    }
  }
  if (count_check(values) < 0) return NULL;
  n = gpu_core_buffer_count(values);
  height = (uint32_t)gpu_core_buffer_dim(values, 0);
  width = (uint32_t)gpu_core_buffer_dim(values, 1);

  if (gpu_core_start() != 0) return NULL;
  dst = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_UINT8, 3, height, width, 3, 0);
  if (!dst) return NULL;
  if (n == 0) return dst;

  if (from_data) {
    /* An image too large for the colormap's one dispatch must leave nothing
     * in the batch: gpu_core_dispatch() would refuse it below, but only
     * after the limits' dispatches, which are smaller, were recorded. The
     * message is the runtime's. */
    const uint64_t groups =
      (((uint64_t)n + PIXELS_PER_INVOCATION - 1) / PIXELS_PER_INVOCATION + GROUP_SIZE - 1) / GROUP_SIZE;
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    if (groups > max_groups) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "colormap: array too large for one dispatch: %llu workgroups needed, device "
                    "allows %llu (about %llu elements)",
                    (unsigned long long)groups, (unsigned long long)max_groups,
                    (unsigned long long)max_groups * (GROUP_SIZE * PIXELS_PER_INVOCATION));
      goto fail;
    }
    table = colormap_data_table(values, n, (int)colormap);
  }
  else {
    table_key key;
    key.colormap = (int)colormap;
    key.vmin = vmin;
    key.vmax = vmax;
    table = colormap_table(&key);
  }
  if (!table) goto fail;
  if (!colormap_pipe) {
    colormap_pipe = gpu_core_pipeline_create(image_colormap_spv, sizeof(image_colormap_spv), 3, 4, 0,
                                             "colormap");
    if (!colormap_pipe) goto fail;
  }

  {
    uint32_t pc = (uint32_t)n;
    uint64_t invocations = ((uint64_t)n + PIXELS_PER_INVOCATION - 1) / PIXELS_PER_INVOCATION;
    gpu_core_buffer *bufs[3] = { values, dst, table };
    gpu_core_dispatch_desc d = {
      .pipeline = colormap_pipe,
      .buffers = bufs, .buffer_count = 3,
      .push_constants = &pc, .push_constant_size = sizeof(pc),
      .groups = { (uint32_t)((invocations + GROUP_SIZE - 1) / GROUP_SIZE) },
      .label = "colormap",
    };
    if (gpu_core_dispatch(&d) != 0) goto fail;
  }
  return dst;

fail:
  gpu_core_buffer_release(dst);
  return NULL;
}
