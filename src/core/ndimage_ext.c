/* ndimage_ext.c -- 3-D [h, w, c] paths for gaussian_filter and zoom, plus
 * uniform_filter, median_filter, shift, rotate and affine_transform on both
 * 2-D [h, w] and 3-D [h, w, c] float32 images.
 *
 * Kept in its own file (with its own shaders in src/core/shader/) so overlap
 * with existing 2-D filter code in ndimage.c / filter_y.comp is minimal.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "gpu_image_core_internal.h"
#include "shader/filter_c_spv.h"
#include "shader/zoom_c_spv.h"
#include "shader/uniform_filter_spv.h"
#include "shader/median_filter_spv.h"
#include "shader/affine_spv.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define EXT_CONST_SLOTS 8
#define EXT_PIPE_SLOTS  32
#define EXT_MAX_SPEC    4

enum {
  EXT_SHADER_FILTER_C       = 0,
  EXT_SHADER_ZOOM_C         = 1,
  EXT_SHADER_UNIFORM_FILTER = 2,
  EXT_SHADER_MEDIAN_FILTER  = 3,
  EXT_SHADER_AFFINE         = 4,
};

static const struct {
  const uint32_t *spv;
  size_t          size;
  const char     *label;
} ext_shaders[] = {
  { image_filter_c_spv,       sizeof(image_filter_c_spv),       "filter_c" },
  { image_zoom_c_spv,         sizeof(image_zoom_c_spv),         "zoom_c" },
  { image_uniform_filter_spv, sizeof(image_uniform_filter_spv), "uniform_filter" },
  { image_median_filter_spv,  sizeof(image_median_filter_spv),  "median_filter" },
  { image_affine_spv,         sizeof(image_affine_spv),         "affine" },
};

typedef struct {
  uint32_t shader;
  uint32_t spec_count;
  uint32_t spec[EXT_MAX_SPEC];
  uint32_t push[4];
  uint32_t groups[3];
} ext_pass;

typedef struct {
  gpu_core_pipeline *pipe;
  uint32_t           shader;
  uint32_t           spec[EXT_MAX_SPEC];
  uint64_t           used;
} ext_pipe_slot;

typedef struct {
  gpu_core_buffer *buf;
  uint32_t        *words;
  size_t           count;
  uint64_t         hash;
  uint64_t         used;
  int              ready;
} ext_const_slot;

static ext_pipe_slot    ext_pipes[EXT_PIPE_SLOTS];
static uint64_t         ext_pipe_clock;
static ext_const_slot   ext_consts[EXT_CONST_SLOTS];
static uint64_t         ext_const_clock;
static gpu_core_buffer *ext_temp_buf;
static size_t           ext_temp_count;

static void ext_slot_release(ext_const_slot *s) {
  gpu_core_buffer_release(s->buf);
  free(s->words);
  memset(s, 0, sizeof(*s));
}

void img_ndimage_ext_release(void) {
  for (int i = 0; i < EXT_CONST_SLOTS; i++) ext_slot_release(&ext_consts[i]);
  gpu_core_buffer_release(ext_temp_buf);
  ext_temp_buf = NULL;
  ext_temp_count = 0;
  for (int i = 0; i < EXT_PIPE_SLOTS; i++) {
    gpu_core_pipeline_release(ext_pipes[i].pipe);
  }
  memset(ext_pipes, 0, sizeof(ext_pipes));
}

/* ---- Helpers ---- */

static long ext_no_memory(size_t bytes) {
  return gpu_core_fail(GPU_CORE_NO_MEMORY, "no host memory for %llu bytes",
                       (unsigned long long)bytes);
}

static uint32_t ext_bits_of(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

static float ext_to_float(double v) {
  if (v >= 0x1.ffffffp+127) return INFINITY;
  if (v <= -0x1.ffffffp+127) return -INFINITY;
  if (v > FLT_MAX) return FLT_MAX;
  if (v < -FLT_MAX) return -FLT_MAX;
  return (float)v;
}

static long ext_cval_bits(const char *fn, double cval, uint32_t *out) {
  *out = 0;
  if (isfinite(cval) && fabs(cval) > (double)FLT_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: cval must be a float32 value, got %g",
                         fn, img_shown(cval));
  }
  *out = ext_bits_of(ext_to_float(cval));
  return 0;
}

static long ext_f32_arg(const char *fn, const char *name, double v, uint32_t *out) {
  *out = 0;
  if (!isfinite(v) || fabs(v) > (double)FLT_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: %s must be a finite float32 value, got %g",
                         fn, name, img_shown(v));
  }
  *out = ext_bits_of(ext_to_float(v));
  return 0;
}

static long ext_int_arg(int64_t v) {
  if (v > 1000000000) return 1000000000L;
  if (v < -1000000000) return -1000000000L;
  return (long)v;
}

static long ext_filter_mode_check(const char *fn, long mode) {
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_CONSTANT) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: mode %ld is not a filter's mode", fn, mode);
  }
  return 0;
}

static long ext_interp_mode_check(const char *fn, long mode) {
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_GRID_CONSTANT) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: mode %ld is not a valid mode", fn, mode);
  }
  return 0;
}

static int ext_needs_general(long n, long k, long left, long mode) {
  const long before = left, after = k - 1 - left;
  switch (mode) {
  case GPU_IMG_MODE_NEAREST:
  case GPU_IMG_MODE_CONSTANT:
    return 0;
  case GPU_IMG_MODE_MIRROR:
    return before > n - 1 || after > n - 1;
  default:
    return before > n || after > n;
  }
}

static uint32_t ext_group_count(long n) {
  return (uint32_t)(((uint64_t)n + GPU_IMG_GROUP_WIDTH - 1) / GPU_IMG_GROUP_WIDTH);
}

static long ext_size_check(const char *fn, long h, long w, long c, uint32_t max_groups_x) {
  if (h <= 0 || w <= 0 || c <= 0) {
    return gpu_core_fail(GPU_CORE_SHAPE, "%s: no dispatch for an empty image [%ld, %ld, %ld]",
                         fn, h, w, c);
  }
  if (h > GPU_IMG_MAX_HEIGHT) {
    return gpu_core_fail(GPU_CORE_SHAPE, "%s: an image may have at most %ld rows, got [%ld, %ld, %ld]",
                         fn, GPU_IMG_MAX_HEIGHT, h, w, c);
  }
  if (c > GPU_IMG_MAX_HEIGHT) {
    return gpu_core_fail(GPU_CORE_SHAPE,
                         "%s: an image may have at most %ld channels, got [%ld, %ld, %ld]",
                         fn, GPU_IMG_MAX_HEIGHT, h, w, c);
  }
  if (w >= GPU_IMG_MAX_WIDTH) {
    return gpu_core_fail(GPU_CORE_SHAPE, "%s: an image may be at most %ld pixels wide, got %ld",
                         fn, GPU_IMG_MAX_WIDTH - 1, w);
  }
  if ((uint64_t)ext_group_count(w) > (uint64_t)max_groups_x) {
    return gpu_core_fail(GPU_CORE_SHAPE,
                         "%s: an image may be at most %llu pixels wide on this device, got [%ld, %ld, %ld]",
                         fn, (unsigned long long)max_groups_x * GPU_IMG_GROUP_WIDTH, h, w, c);
  }
  if ((uint64_t)h * (uint64_t)w > (uint64_t)INT32_MAX ||
      (uint64_t)h * (uint64_t)w > (uint64_t)INT32_MAX / (uint64_t)c) {
    return gpu_core_fail(GPU_CORE_SHAPE,
                         "%s: an image may have at most %ld elements, got [%ld, %ld, %ld]",
                         fn, (long)INT32_MAX, h, w, c);
  }
  return 0;
}

static gpu_core_buffer *ext_new_image(long ndim, int64_t h, int64_t w, int64_t c) {
  return gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32,
                                (uint32_t)ndim, (uint32_t)h, (uint32_t)w,
                                ndim == 3 ? (uint32_t)c : 0u, 0u);
}

static void ext_image_dims(const gpu_core_buffer *img, long *ndim, int64_t *h, int64_t *w,
                           int64_t *c) {
  *ndim = gpu_core_buffer_ndim(img);
  *h = gpu_core_buffer_dim(img, 0);
  *w = gpu_core_buffer_dim(img, 1);
  *c = (*ndim == 3) ? gpu_core_buffer_dim(img, 2) : 1;
}

/* ---- Constant buffers, temp buffer, pipelines ---- */

static uint64_t ext_words_hash(const uint32_t *w, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++) {
    h ^= w[i];
    h *= 0x100000001b3ull;
  }
  return h ^ (uint64_t)n;
}

static gpu_core_buffer *ext_const_buffer(const uint32_t *words, size_t count) {
  const uint64_t h = ext_words_hash(words, count);
  const size_t bytes = count * sizeof(uint32_t);
  ext_const_slot *slot = NULL;
  void *mem;

  for (int i = 0; i < EXT_CONST_SLOTS; i++) {
    ext_const_slot *s = &ext_consts[i];
    if (s->ready && s->count == count && s->hash == h && memcmp(s->words, words, bytes) == 0) {
      s->used = ++ext_const_clock;
      return s->buf;
    }
  }
  for (int i = 0; i < EXT_CONST_SLOTS && !slot; i++) {
    if (!ext_consts[i].ready) slot = &ext_consts[i];
  }
  if (!slot) {
    slot = &ext_consts[0];
    for (int i = 1; i < EXT_CONST_SLOTS; i++) {
      if (ext_consts[i].used < slot->used) slot = &ext_consts[i];
    }
  }
  ext_slot_release(slot);

  slot->words = (uint32_t *)malloc(bytes);
  if (!slot->words) {
    ext_no_memory(bytes);
    return NULL;
  }
  memcpy(slot->words, words, bytes);
  slot->count = count;
  slot->hash = h;
  slot->buf = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_INT32, 1,
                                     (uint32_t)count, 0, 0, 0);
  if (!slot->buf) return NULL;
  mem = gpu_core_buffer_map(slot->buf);
  if (!mem) return NULL;
  memcpy(mem, words, bytes);
  gpu_core_buffer_unmap(slot->buf);
  slot->ready = 1;
  slot->used = ++ext_const_clock;
  return slot->buf;
}

static gpu_core_buffer *ext_temp_buffer(size_t count) {
  if (ext_temp_buf && ext_temp_count >= count) return ext_temp_buf;
  gpu_core_buffer_release(ext_temp_buf);
  ext_temp_buf = NULL;
  ext_temp_count = 0;
  ext_temp_buf = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32, 1,
                                        (uint32_t)count, 0, 0, 0);
  if (!ext_temp_buf) return NULL;
  ext_temp_count = count;
  return ext_temp_buf;
}

static gpu_core_pipeline *ext_pass_pipeline(const ext_pass *pass, const char *fn) {
  ext_pipe_slot *slot = NULL;

  for (int i = 0; i < EXT_PIPE_SLOTS; i++) {
    ext_pipe_slot *s = &ext_pipes[i];
    if (s->pipe && s->shader == pass->shader && memcmp(s->spec, pass->spec, sizeof(s->spec)) == 0) {
      s->used = ++ext_pipe_clock;
      return s->pipe;
    }
  }
  for (int i = 0; i < EXT_PIPE_SLOTS && !slot; i++) {
    if (!ext_pipes[i].pipe) slot = &ext_pipes[i];
  }
  if (!slot) {
    slot = &ext_pipes[0];
    for (int i = 1; i < EXT_PIPE_SLOTS; i++) {
      if (ext_pipes[i].used < slot->used) slot = &ext_pipes[i];
    }
    gpu_core_pipeline_release(slot->pipe);
    slot->pipe = NULL;
  }

  {
    const size_t size = ext_shaders[pass->shader].size;
    uint32_t *words = (uint32_t *)malloc(size);
    if (!words) {
      ext_no_memory(size);
      return NULL;
    }
    memcpy(words, ext_shaders[pass->shader].spv, size);
    if (gpu_img_spirv_specialize(words, size / sizeof(uint32_t), pass->spec, pass->spec_count) < 0) {
      free(words);
      img_named_fail(fn);
      return NULL;
    }
    slot->pipe = gpu_core_pipeline_create(words, size, 3, sizeof(pass->push), 0,
                                          ext_shaders[pass->shader].label);
    free(words);
    if (!slot->pipe) return NULL;
  }
  slot->shader = pass->shader;
  memcpy(slot->spec, pass->spec, sizeof(slot->spec));
  slot->used = ++ext_pipe_clock;
  return slot->pipe;
}

static long ext_pass_dispatch(const ext_pass *pass, gpu_core_buffer *src, gpu_core_buffer *dst,
                              gpu_core_buffer *third, const char *label, const char *fn) {
  gpu_core_buffer *bufs[3] = { src, dst, third };
  gpu_core_dispatch_desc d = {
    .pipeline = ext_pass_pipeline(pass, fn),
    .buffers = bufs,
    .buffer_count = 3,
    .push_constants = pass->push,
    .push_constant_size = sizeof(pass->push),
    .groups = { pass->groups[0], pass->groups[1], pass->groups[2] },
    .label = label,
  };
  if (!d.pipeline) return -1;
  return gpu_core_dispatch(&d);
}

/* ---- Public checks ---- */

long gpu_img_image_nd_check(const gpu_core_buffer *image) {
  long ndim;
  if (img_array_check(image, GPU_CORE_DTYPE_FLOAT32, "the image") < 0) return -1;
  ndim = gpu_core_buffer_ndim(image);
  if (ndim != 2 && ndim != 3) {
    return img_shape_fail(image, "the image",
                          "two-dimensional, [height, width], or three-dimensional, [height, width, channels]");
  }
  return 0;
}

long gpu_img_interp_order_check(const char *fn, int64_t order) {
  if (order < 0 || order > 5) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: order must be 0 to 5, got %lld",
                         fn, (long long)order);
  }
  if (order > 1) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "%s: order %lld (spline interpolation) is not available yet: give order: 0 "
                         "(nearest) or order: 1 (linear)",
                         fn, (long long)order);
  }
  return 0;
}

/* ---- 3-D gaussian_filter ---- */

gpu_core_buffer *img_gaussian_filter_3d(gpu_core_buffer *image, const double *sigma,
                                        const int64_t *order_arg, const int64_t *mode_arg,
                                        double cval, double truncate, const int64_t *radius_arg) {
  static const char fn[] = "gaussian_filter";
  static const char *const labels[2] = { "gaussian_axis0", "gaussian_axis1" };
  gpu_core_buffer *dst = NULL, *wbuf[2] = { NULL, NULL };
  uint32_t *words[2] = { NULL, NULL };
  long count[2] = { 0, 0 }, order[2], mode[2], radius[2] = { 0, 0 }, filtered[2];
  ext_pass pass[2];
  long ndim;
  int64_t h, w, c;
  size_t n;
  uint32_t cbits = 0;

  if (!sigma || !order_arg || !mode_arg || !radius_arg) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: an argument of two values is missing (NULL)", fn);
    return NULL;
  }
  for (int ax = 0; ax < 2; ax++) {
    order[ax] = ext_int_arg(order_arg[ax]);
    mode[ax] = ext_int_arg(mode_arg[ax]);
    filtered[ax] = gpu_img_gaussian_axis(sigma[ax], order[ax], truncate,
                                         ext_int_arg(radius_arg[ax]), &radius[ax]);
    if (filtered[ax] < 0) {
      img_named_fail(fn);
      return NULL;
    }
    if (ext_filter_mode_check(fn, mode[ax]) < 0) return NULL;
  }
  if (ext_cval_bits(fn, cval, &cbits) < 0) return NULL;

  ext_image_dims(image, &ndim, &h, &w, &c);
  n = (size_t)h * (size_t)w * (size_t)c;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    if (ext_size_check(fn, (long)h, (long)w, (long)c, max_groups) < 0) return NULL;

    if (!filtered[0] && !filtered[1]) {
      words[0] = (uint32_t *)malloc(4 * sizeof(uint32_t));
      if (!words[0]) {
        ext_no_memory(4 * sizeof(uint32_t));
        goto fail;
      }
      words[0][0] = 1u;
      words[0][1] = 0u;
      words[0][2] = ext_bits_of(1.0f);
      words[0][3] = 0u;
      count[0] = 4;
      memset(&pass[0], 0, sizeof(pass[0]));
      pass[0].shader = EXT_SHADER_FILTER_C;
      pass[0].spec_count = 4;
      pass[0].spec[0] = GPU_IMG_MODE_NEAREST;
      pass[0].spec[1] = 0u;
      pass[0].spec[2] = 1u; /* COPY_ONLY */
      pass[0].spec[3] = 0u;
      pass[0].push[0] = (uint32_t)w;
      pass[0].push[1] = (uint32_t)h;
      pass[0].push[2] = (uint32_t)c;
      pass[0].push[3] = cbits;
      pass[0].groups[0] = ext_group_count((long)w);
      pass[0].groups[1] = (uint32_t)h;
      pass[0].groups[2] = (uint32_t)c;
    }

    for (int ax = 0; ax < 2; ax++) {
      const size_t taps = 2 * (size_t)radius[ax] + 1;
      gpu_img_pass plan_pass;
      double *tmp;
      long got;
      if (!filtered[ax]) continue;
      tmp = (double *)malloc(taps * sizeof(double));
      words[ax] = (uint32_t *)malloc((taps + 2) * sizeof(uint32_t));
      if (!tmp || !words[ax]) {
        free(tmp);
        ext_no_memory(taps * sizeof(double) + (taps + 2) * sizeof(uint32_t));
        goto fail;
      }
      got = gpu_img_gaussian_pass((long)h, (long)w, ax, sigma[ax], order[ax], radius[ax],
                                  mode[ax], cval, max_groups, &plan_pass, tmp, words[ax] + 2);
      free(tmp);
      if (got < 0) {
        img_named_fail(fn);
        goto fail;
      }
      words[ax][0] = (uint32_t)taps;
      words[ax][1] = (uint32_t)radius[ax];
      count[ax] = (long)(taps + 2);
      memset(&pass[ax], 0, sizeof(pass[ax]));
      pass[ax].shader = EXT_SHADER_FILTER_C;
      pass[ax].spec_count = 4;
      pass[ax].spec[0] = (uint32_t)mode[ax];
      pass[ax].spec[1] = (uint32_t)ax;
      pass[ax].spec[2] = 0u;
      pass[ax].spec[3] = (uint32_t)ext_needs_general(ax == 0 ? (long)h : (long)w,
                                                      (long)taps, radius[ax], mode[ax]);
      pass[ax].push[0] = (uint32_t)w;
      pass[ax].push[1] = (uint32_t)h;
      pass[ax].push[2] = (uint32_t)c;
      pass[ax].push[3] = cbits;
      pass[ax].groups[0] = ext_group_count((long)w);
      pass[ax].groups[1] = (uint32_t)h;
      pass[ax].groups[2] = (uint32_t)c;
    }
  }

  dst = ext_new_image(ndim, h, w, c);
  if (!dst || n == 0) goto done;
  for (int ax = 0; ax < 2; ax++) {
    if (!words[ax]) continue;
    wbuf[ax] = ext_const_buffer(words[ax], (size_t)count[ax]);
    if (!wbuf[ax]) goto fail;
  }
  if (filtered[0] && filtered[1]) {
    gpu_core_buffer *mid = ext_temp_buffer(n);
    if (!mid || ext_pass_dispatch(&pass[0], image, mid, wbuf[0], labels[0], fn) != 0 ||
        ext_pass_dispatch(&pass[1], mid, dst, wbuf[1], labels[1], fn) != 0) {
      goto fail;
    }
  }
  else if (filtered[0] || filtered[1]) {
    const int ax = filtered[0] ? 0 : 1;
    if (ext_pass_dispatch(&pass[ax], image, dst, wbuf[ax], labels[ax], fn) != 0) goto fail;
  }
  else if (ext_pass_dispatch(&pass[0], image, dst, wbuf[0], "gaussian_copy", fn) != 0) {
    goto fail;
  }

done:
  free(words[0]);
  free(words[1]);
  return dst;

fail:
  free(words[0]);
  free(words[1]);
  gpu_core_buffer_release(dst);
  return NULL;
}

/* ---- 3-D zoom ---- */

gpu_core_buffer *img_zoom_3d(gpu_core_buffer *image, int64_t height, int64_t width, long order,
                             long mode, long grid_mode, double cval) {
  static const char fn[] = "zoom";
  gpu_core_buffer *dst = NULL, *table;
  uint32_t *words = NULL;
  ext_pass pass;
  long ndim, count = 0;
  int64_t in_h, in_w, c;
  size_t n;

  if (height < 0 || width < 0 || height > INT32_MAX || width > INT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: no output of [%lld, %lld]",
                  fn, (long long)height, (long long)width);
    return NULL;
  }
  ext_image_dims(image, &ndim, &in_h, &in_w, &c);
  n = (size_t)height * (size_t)width * (size_t)c;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    const size_t total_words = 4u + 4u * ((size_t)height + (size_t)width);
    const size_t bytes = total_words * sizeof(uint32_t);
    gpu_img_pass plan_pass;
    long got;

    if (ext_size_check(fn, (long)height, (long)width, (long)c, max_groups) < 0) return NULL;
    if (in_h <= 0 || in_w <= 0) {
      gpu_core_fail(GPU_CORE_SHAPE, "%s: cannot zoom an empty image [%lld, %lld, %lld]",
                    fn, (long long)in_h, (long long)in_w, (long long)c);
      return NULL;
    }
    words = (uint32_t *)malloc(bytes);
    if (!words) {
      ext_no_memory(bytes);
      return NULL;
    }
    words[0] = (uint32_t)c;
    words[1] = 0u;
    words[2] = 0u;
    words[3] = 0u;
    got = gpu_img_zoom_pass((long)in_h, (long)in_w, (long)height, (long)width, order, mode,
                            grid_mode ? 1 : 0, cval, max_groups, &plan_pass, words + 4);
    if (got < 0) {
      free(words);
      img_named_fail(fn);
      return NULL;
    }
    count = 4 + got;
    memset(&pass, 0, sizeof(pass));
    pass.shader = EXT_SHADER_ZOOM_C;
    pass.spec_count = 1;
    pass.spec[0] = (uint32_t)order;
    pass.push[0] = (uint32_t)in_w;
    pass.push[1] = (uint32_t)width;
    pass.push[2] = (uint32_t)height;
    pass.push[3] = plan_pass.push[3];
    pass.groups[0] = ext_group_count((long)width);
    pass.groups[1] = (uint32_t)height;
    pass.groups[2] = (uint32_t)c;
  }

  dst = ext_new_image(ndim, height, width, c);
  if (!dst || n == 0) goto done;
  table = ext_const_buffer(words, (size_t)count);
  if (!table || ext_pass_dispatch(&pass, image, dst, table, fn, fn) != 0) {
    gpu_core_buffer_release(dst);
    dst = NULL;
  }
done:
  free(words);
  return dst;
}

/* ---- uniform_filter ---- */

gpu_core_buffer *gpu_img_uniform_filter(gpu_core_buffer *image, const int64_t *size_arg, long mode,
                                        double cval, const int64_t *origin_arg) {
  static const char fn[] = "uniform_filter";
  static const char *const labels[2] = { "uniform_axis0", "uniform_axis1" };
  gpu_core_buffer *dst = NULL, *pbuf[2] = { NULL, NULL };
  uint32_t params[2][4];
  long sz[2], orig[2], left[2], filtered[2];
  uint32_t cbits = 0;
  ext_pass pass[2];
  long ndim;
  int64_t h, w, c;
  size_t n;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (!size_arg || !origin_arg) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: an argument of two values is missing (NULL)", fn);
    return NULL;
  }
  if (ext_filter_mode_check(fn, mode) < 0 || ext_cval_bits(fn, cval, &cbits) < 0) return NULL;

  for (int ax = 0; ax < 2; ax++) {
    sz[ax] = ext_int_arg(size_arg[ax]);
    orig[ax] = ext_int_arg(origin_arg[ax]);
    if (sz[ax] < 1 || sz[ax] > GPU_IMG_MAX_KERNEL) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "%s: size must be 1 to %ld, got %ld",
                    fn, GPU_IMG_MAX_KERNEL, sz[ax]);
      return NULL;
    }
    if (orig[ax] < -(sz[ax] / 2) || orig[ax] > (sz[ax] - 1) / 2) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "%s: origin %ld is out of range for size %ld: it must be %ld to %ld",
                    fn, orig[ax], sz[ax], -(sz[ax] / 2), (sz[ax] - 1) / 2);
      return NULL;
    }
    left[ax] = sz[ax] / 2 + orig[ax];
    filtered[ax] = (sz[ax] > 1);
  }

  ext_image_dims(image, &ndim, &h, &w, &c);
  n = (size_t)h * (size_t)w * (size_t)c;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    if (ext_size_check(fn, (long)h, (long)w, (long)c, max_groups) < 0) return NULL;

    for (int ax = 0; ax < 2; ax++) {
      params[ax][0] = (uint32_t)sz[ax];
      params[ax][1] = (uint32_t)left[ax];
      params[ax][2] = 0u;
      params[ax][3] = 0u;
      memset(&pass[ax], 0, sizeof(pass[ax]));
      pass[ax].shader = EXT_SHADER_UNIFORM_FILTER;
      pass[ax].spec_count = 4;
      pass[ax].spec[0] = (uint32_t)mode;
      pass[ax].spec[1] = (uint32_t)ax;
      pass[ax].spec[2] = (!filtered[0] && !filtered[1]) ? 1u : 0u;
      pass[ax].spec[3] = (uint32_t)ext_needs_general(ax == 0 ? (long)h : (long)w,
                                                      sz[ax], left[ax], mode);
      pass[ax].push[0] = (uint32_t)w;
      pass[ax].push[1] = (uint32_t)h;
      pass[ax].push[2] = (uint32_t)c;
      pass[ax].push[3] = cbits;
      pass[ax].groups[0] = ext_group_count((long)w);
      pass[ax].groups[1] = (uint32_t)h;
      pass[ax].groups[2] = (uint32_t)c;
    }
  }

  dst = ext_new_image(ndim, h, w, c);
  if (!dst || n == 0) return dst;

  if (filtered[0] && filtered[1]) {
    gpu_core_buffer *mid;
    pbuf[0] = ext_const_buffer(params[0], 4);
    pbuf[1] = ext_const_buffer(params[1], 4);
    mid = ext_temp_buffer(n);
    if (!pbuf[0] || !pbuf[1] || !mid ||
        ext_pass_dispatch(&pass[0], image, mid, pbuf[0], labels[0], fn) != 0 ||
        ext_pass_dispatch(&pass[1], mid, dst, pbuf[1], labels[1], fn) != 0) {
      gpu_core_buffer_release(dst);
      return NULL;
    }
  }
  else if (filtered[0] || filtered[1]) {
    const int ax = filtered[0] ? 0 : 1;
    pbuf[ax] = ext_const_buffer(params[ax], 4);
    if (!pbuf[ax] || ext_pass_dispatch(&pass[ax], image, dst, pbuf[ax], labels[ax], fn) != 0) {
      gpu_core_buffer_release(dst);
      return NULL;
    }
  }
  else {
    pbuf[0] = ext_const_buffer(params[0], 4);
    if (!pbuf[0] || ext_pass_dispatch(&pass[0], image, dst, pbuf[0], "uniform_copy", fn) != 0) {
      gpu_core_buffer_release(dst);
      return NULL;
    }
  }
  return dst;
}

/* ---- median_filter ---- */

gpu_core_buffer *gpu_img_median_filter(gpu_core_buffer *image, const int64_t *size_arg, long mode,
                                       double cval, const int64_t *origin_arg) {
  static const char fn[] = "median_filter";
  gpu_core_buffer *dst = NULL, *pbuf;
  uint32_t params[4];
  long sz[2], orig[2], left[2], total;
  uint32_t cbits = 0, cap;
  ext_pass pass;
  long ndim;
  int64_t h, w, c;
  size_t n;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (!size_arg || !origin_arg) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: an argument of two values is missing (NULL)", fn);
    return NULL;
  }
  if (ext_filter_mode_check(fn, mode) < 0 || ext_cval_bits(fn, cval, &cbits) < 0) return NULL;

  for (int ax = 0; ax < 2; ax++) {
    sz[ax] = ext_int_arg(size_arg[ax]);
    orig[ax] = ext_int_arg(origin_arg[ax]);
    if (sz[ax] < 1) {
      gpu_core_fail(GPU_CORE_ARGUMENT, "%s: size must be at least 1, got %ld", fn, sz[ax]);
      return NULL;
    }
  }
  if (sz[0] > GPU_IMG_MAX_MEDIAN_WINDOW || sz[1] > GPU_IMG_MAX_MEDIAN_WINDOW ||
      sz[0] * sz[1] > GPU_IMG_MAX_MEDIAN_WINDOW) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
                  "%s: window size [%ld, %ld] exceeds maximum of %ld elements",
                  fn, sz[0], sz[1], GPU_IMG_MAX_MEDIAN_WINDOW);
    return NULL;
  }
  total = sz[0] * sz[1];
  for (int ax = 0; ax < 2; ax++) {
    if (orig[ax] < -(sz[ax] / 2) || orig[ax] > (sz[ax] - 1) / 2) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
                    "%s: origin %ld is out of range for size %ld: it must be %ld to %ld",
                    fn, orig[ax], sz[ax], -(sz[ax] / 2), (sz[ax] - 1) / 2);
      return NULL;
    }
    left[ax] = sz[ax] / 2 + orig[ax];
  }

  ext_image_dims(image, &ndim, &h, &w, &c);
  n = (size_t)h * (size_t)w * (size_t)c;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    if (ext_size_check(fn, (long)h, (long)w, (long)c, max_groups) < 0) return NULL;
    cap = (total <= 9) ? 9u : ((total <= 25) ? 25u : (uint32_t)GPU_IMG_MAX_MEDIAN_WINDOW);
    params[0] = (uint32_t)sz[0];
    params[1] = (uint32_t)sz[1];
    params[2] = (uint32_t)left[0];
    params[3] = (uint32_t)left[1];
    memset(&pass, 0, sizeof(pass));
    pass.shader = EXT_SHADER_MEDIAN_FILTER;
    pass.spec_count = 3;
    pass.spec[0] = (uint32_t)mode;
    pass.spec[1] = (uint32_t)(ext_needs_general((long)h, sz[0], left[0], mode) ||
                              ext_needs_general((long)w, sz[1], left[1], mode));
    pass.spec[2] = cap;
    pass.push[0] = (uint32_t)w;
    pass.push[1] = (uint32_t)h;
    pass.push[2] = (uint32_t)c;
    pass.push[3] = cbits;
    pass.groups[0] = ext_group_count((long)w);
    pass.groups[1] = (uint32_t)h;
    pass.groups[2] = (uint32_t)c;
  }

  dst = ext_new_image(ndim, h, w, c);
  if (!dst || n == 0) return dst;
  pbuf = ext_const_buffer(params, 4);
  if (!pbuf || ext_pass_dispatch(&pass, image, dst, pbuf, fn, fn) != 0) {
    gpu_core_buffer_release(dst);
    return NULL;
  }
  return dst;
}

/* ---- affine_transform, shift, rotate ---- */

static gpu_core_buffer *affine_impl(const char *fn, gpu_core_buffer *image, const double *matrix,
                                    const double *offset, int64_t out_h, int64_t out_w,
                                    long order, long mode, double cval) {
  gpu_core_buffer *dst = NULL, *pbuf;
  uint32_t params[8];
  uint32_t cbits = 0;
  ext_pass pass;
  long ndim;
  int64_t in_h, in_w, c;
  size_t out_n, in_n;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (!matrix || !offset) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: matrix or offset is missing (NULL)", fn);
    return NULL;
  }
  if (gpu_img_interp_order_check(fn, order) < 0 ||
      ext_interp_mode_check(fn, mode) < 0 ||
      ext_cval_bits(fn, cval, &cbits) < 0) {
    return NULL;
  }
  for (int i = 0; i < 4; i++) {
    if (ext_f32_arg(fn, "matrix element", matrix[i], &params[i]) < 0) return NULL;
  }
  for (int i = 0; i < 2; i++) {
    if (ext_f32_arg(fn, "offset", offset[i], &params[4 + i]) < 0) return NULL;
  }

  ext_image_dims(image, &ndim, &in_h, &in_w, &c);
  if (out_h < 0) out_h = in_h;
  if (out_w < 0) out_w = in_w;
  if (out_h > INT32_MAX || out_w > INT32_MAX) {
    gpu_core_fail(GPU_CORE_SHAPE, "%s: output shape [%lld, %lld] is too large",
                  fn, (long long)out_h, (long long)out_w);
    return NULL;
  }
  in_n = (size_t)in_h * (size_t)in_w * (size_t)c;
  out_n = (size_t)out_h * (size_t)out_w * (size_t)c;
  if (gpu_core_start() != 0) return NULL;
  if (out_n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    if (ext_size_check(fn, (long)out_h, (long)out_w, (long)c, max_groups) < 0) return NULL;
    if (in_n == 0) {
      gpu_core_fail(GPU_CORE_SHAPE, "%s: cannot transform an empty image [%lld, %lld, %lld]",
                    fn, (long long)in_h, (long long)in_w, (long long)c);
      return NULL;
    }
    if ((uint64_t)in_h * (uint64_t)in_w > (uint64_t)INT32_MAX ||
        (uint64_t)in_h * (uint64_t)in_w > (uint64_t)INT32_MAX / (uint64_t)c) {
      gpu_core_fail(GPU_CORE_SHAPE, "%s: input image exceeds %ld elements", fn, (long)INT32_MAX);
      return NULL;
    }
    params[6] = (uint32_t)in_w;
    params[7] = (uint32_t)in_h;
    memset(&pass, 0, sizeof(pass));
    pass.shader = EXT_SHADER_AFFINE;
    pass.spec_count = 2;
    pass.spec[0] = (uint32_t)order;
    pass.spec[1] = (uint32_t)mode;
    pass.push[0] = (uint32_t)out_w;
    pass.push[1] = (uint32_t)out_h;
    pass.push[2] = (uint32_t)c;
    pass.push[3] = cbits;
    pass.groups[0] = ext_group_count((long)out_w);
    pass.groups[1] = (uint32_t)out_h;
    pass.groups[2] = (uint32_t)c;
  }

  dst = ext_new_image(ndim, out_h, out_w, c);
  if (!dst || out_n == 0) return dst;
  pbuf = ext_const_buffer(params, 8);
  if (!pbuf || ext_pass_dispatch(&pass, image, dst, pbuf, fn, fn) != 0) {
    gpu_core_buffer_release(dst);
    return NULL;
  }
  return dst;
}

gpu_core_buffer *gpu_img_affine_transform(gpu_core_buffer *image, const double *matrix,
                                          const double *offset, int64_t out_h, int64_t out_w,
                                          long order, long mode, double cval) {
  return affine_impl("affine_transform", image, matrix, offset, out_h, out_w, order, mode, cval);
}

gpu_core_buffer *gpu_img_shift(gpu_core_buffer *image, const double *shift, long order, long mode,
                               double cval) {
  static const char fn[] = "shift";
  double matrix[4] = { 1.0, 0.0, 0.0, 1.0 };
  double offset[2];
  uint32_t dummy;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (!shift) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: shift is missing (NULL)", fn);
    return NULL;
  }
  if (gpu_img_interp_order_check(fn, order) < 0 ||
      ext_interp_mode_check(fn, mode) < 0 ||
      ext_cval_bits(fn, cval, &dummy) < 0) {
    return NULL;
  }
  for (int i = 0; i < 2; i++) {
    if (ext_f32_arg(fn, "shift", shift[i], &dummy) < 0) return NULL;
    offset[i] = -shift[i];
  }
  return affine_impl(fn, image, matrix, offset, -1, -1, order, mode, cval);
}

static void ext_sincosdg(double deg, double *s_out, double *c_out) {
  static const double PI_180 = 0.01745329251994329576923690768489;
  double r = fmod(deg, 360.0);
  int quad;
  double x, sx, cx;
  if (r < 0.0) r += 360.0;
  if (r >= 360.0) r -= 360.0;
  if (r == 0.0)   { *s_out =  0.0; *c_out =  1.0; return; }
  if (r == 90.0)  { *s_out =  1.0; *c_out =  0.0; return; }
  if (r == 180.0) { *s_out =  0.0; *c_out = -1.0; return; }
  if (r == 270.0) { *s_out = -1.0; *c_out =  0.0; return; }
  quad = (int)floor((r + 45.0) / 90.0);
  x = (r - 90.0 * (double)quad) * PI_180;
  sx = sin(x);
  cx = cos(x);
  switch (quad & 3) {
  case 0: *s_out =  sx; *c_out =  cx; break;
  case 1: *s_out =  cx; *c_out = -sx; break;
  case 2: *s_out = -sx; *c_out = -cx; break;
  case 3: *s_out = -cx; *c_out =  sx; break;
  }
}

gpu_core_buffer *gpu_img_rotate(gpu_core_buffer *image, double angle, long reshape, long order,
                                long mode, double cval) {
  static const char fn[] = "rotate";
  long ndim;
  int64_t in_h, in_w, c, out_h, out_w;
  double s, c_val, matrix[4], offset[2], oc_y, oc_x, ic_y, ic_x;
  uint32_t dummy;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (!isfinite(angle)) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: angle must be a finite number, got %g",
                  fn, img_shown(angle));
    return NULL;
  }
  if (gpu_img_interp_order_check(fn, order) < 0 ||
      ext_interp_mode_check(fn, mode) < 0 ||
      ext_cval_bits(fn, cval, &dummy) < 0) {
    return NULL;
  }

  ext_image_dims(image, &ndim, &in_h, &in_w, &c);
  if (in_h == 0 || in_w == 0 || c == 0) {
    if (gpu_core_start() != 0) return NULL;
    return ext_new_image(ndim, in_h, in_w, c);
  }

  ext_sincosdg(angle, &s, &c_val);
  matrix[0] =  c_val;
  matrix[1] =  s;
  matrix[2] = -s;
  matrix[3] =  c_val;

  if (reshape) {
    double iy = (double)in_h;
    double ix = (double)in_w;
    double ty0 = 0.0, ty1 = s * ix, ty2 = c_val * iy, ty3 = c_val * iy + s * ix;
    double tx0 = 0.0, tx1 = c_val * ix, tx2 = -s * iy, tx3 = -s * iy + c_val * ix;
    double min_y = fmin(fmin(ty0, ty1), fmin(ty2, ty3));
    double max_y = fmax(fmax(ty0, ty1), fmax(ty2, ty3));
    double min_x = fmin(fmin(tx0, tx1), fmin(tx2, tx3));
    double max_x = fmax(fmax(tx0, tx1), fmax(tx2, tx3));
    double oh_d = (max_y - min_y) + 0.5;
    double ow_d = (max_x - min_x) + 0.5;
    if (oh_d > (double)INT32_MAX || ow_d > (double)INT32_MAX) {
      gpu_core_fail(GPU_CORE_SHAPE, "%s: rotated output shape [%.0f, %.0f] is too large",
                    fn, img_shown(floor(oh_d)), img_shown(floor(ow_d)));
      return NULL;
    }
    out_h = (int64_t)oh_d;
    out_w = (int64_t)ow_d;
  }
  else {
    out_h = in_h;
    out_w = in_w;
  }

  oc_y = 0.5 * (double)(out_h - 1);
  oc_x = 0.5 * (double)(out_w - 1);
  ic_y = 0.5 * (double)(in_h - 1);
  ic_x = 0.5 * (double)(in_w - 1);
  offset[0] = ic_y - (matrix[0] * oc_y + matrix[1] * oc_x);
  offset[1] = ic_x - (matrix[2] * oc_y + matrix[3] * oc_x);
  return affine_impl(fn, image, matrix, offset, out_h, out_w, order, mode, cval);
}
