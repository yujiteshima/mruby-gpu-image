/* ndimage_gpu.c -- gaussian_filter, correlate, convolve and zoom on the GPU:
 * the operations of gpu_image_core.h, which dispatch what ndimage.c plans
 * through the runtime's core.
 *
 * Repeated calls stay cheap (README.md, "Design"):
 *
 *  - Each pass runs a shader specialized for it: its mode, its flags and
 *    its kernel's extents are written into a copy of the shader's SPIR-V
 *    (gpu_img_spirv_specialize), and the pipeline is kept, in PIPE_SLOTS,
 *    for the next call with the same constants. One that falls out is
 *    released, which destroys it after the dispatches that use it.
 *  - The weights and the tables are kept by content, in CONST_SLOTS buffers:
 *    a call with the arguments of a recent one uploads nothing. A kept
 *    buffer is never written again, because dispatches still waiting in the
 *    batch may read it; one that falls out is released, which frees it
 *    after they have run.
 *  - gaussian_filter's intermediate image is one buffer kept from call to
 *    call. Each call's first pass writes it and its second pass reads it.
 *    The runtime runs the dispatches of a batch in the order they were
 *    recorded, each after the one before has finished, so a later call does
 *    not disturb an earlier one that is still waiting.
 *  - Nothing is read back: the calls record dispatches into the runtime's
 *    batch, and the results stay on the GPU.
 *
 * Each operation makes every check and every plan that can fail before it
 * makes its result, in the order the binding for mruby has always made
 * them, and a failure afterwards releases the result.
 */
#include "gpu_image_core_internal.h"
#include "shader/filter_y_spv.h"
#include "shader/filter_x_spv.h"
#include "shader/zoom_spv.h"
#include <stdlib.h>
#include <string.h>

#define CONST_SLOTS 8
#define PIPE_SLOTS 32

/* The shaders, by gpu_img_shader. Each has the source, the destination and
 * a third storage buffer (the weights or the table), and 16 bytes of push
 * constants. */
static const struct {
  const uint32_t *spv;
  size_t          size;    /* bytes */
  const char     *label;
} shaders[] = {
  { image_filter_y_spv, sizeof(image_filter_y_spv), "filter_y" },
  { image_filter_x_spv, sizeof(image_filter_x_spv), "filter_x" },
  { image_zoom_spv, sizeof(image_zoom_spv), "zoom" },
};

typedef struct {
  gpu_core_pipeline *pipe;
  uint32_t           shader;
  uint32_t           spec[GPU_IMG_MAX_SPEC];
  uint64_t           used;   /* when a call last took it */
} pipe_slot;

typedef struct {
  gpu_core_buffer *buf;
  uint32_t        *words;   /* the host's copy, to compare with */
  size_t           count;
  uint64_t         hash;
  uint64_t         used;    /* when a call last took it */
  int              ready;   /* set once filled: a buffer whose filling failed is never used */
} const_slot;

/* Like the colormap's tables, these belong to the one device of the
 * process. gpu_img_shutdown() gives them back. */
static pipe_slot        pipes[PIPE_SLOTS];
static uint64_t         pipe_clock;
static const_slot       consts[CONST_SLOTS];
static uint64_t         const_clock;
static gpu_core_buffer *temp_buf;     /* gaussian_filter's intermediate image */
static size_t           temp_count;   /* its elements */

static void slot_release(const_slot *s) {
  gpu_core_buffer_release(s->buf);   /* NULL is ignored */
  free(s->words);
  memset(s, 0, sizeof(*s));
}

void img_ndimage_release(void) {
  for (int i = 0; i < CONST_SLOTS; i++) slot_release(&consts[i]);
  gpu_core_buffer_release(temp_buf);
  temp_buf = NULL;
  temp_count = 0;
  for (int i = 0; i < PIPE_SLOTS; i++) {
    gpu_core_pipeline_release(pipes[i].pipe);   /* NULL is ignored */
  }
  memset(pipes, 0, sizeof(pipes));
}

static long no_memory(size_t bytes) {
  return gpu_core_fail(GPU_CORE_NO_MEMORY, "no host memory for %llu bytes", (unsigned long long)bytes);
}

/* ---- Buffers ---- */

static uint64_t words_hash(const uint32_t *w, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;   /* FNV-1a */
  for (size_t i = 0; i < n; i++) {
    h ^= w[i];
    h *= 0x100000001b3ull;
  }
  return h ^ (uint64_t)n;
}

/* A GPU buffer that holds `count` words: a kept one with the same words, or
 * a new one in the slot used longest ago. NULL on failure. */
static gpu_core_buffer *const_buffer(const uint32_t *words, size_t count) {
  const uint64_t h = words_hash(words, count);
  const size_t bytes = count * sizeof(uint32_t);
  const_slot *slot = NULL;
  void *mem;

  for (int i = 0; i < CONST_SLOTS; i++) {
    const_slot *s = &consts[i];
    if (s->ready && s->count == count && s->hash == h && memcmp(s->words, words, bytes) == 0) {
      s->used = ++const_clock;
      return s->buf;
    }
  }
  /* A free slot or one whose filling failed, else the one used longest ago.
   * A call takes at most two, so it never takes back one it just took. */
  for (int i = 0; i < CONST_SLOTS && !slot; i++) {
    if (!consts[i].ready) slot = &consts[i];
  }
  if (!slot) {
    slot = &consts[0];
    for (int i = 1; i < CONST_SLOTS; i++) {
      if (consts[i].used < slot->used) slot = &consts[i];
    }
  }
  slot_release(slot);

  /* If anything below fails, `ready` stays 0, and the next call releases
   * what the slot holds and starts again. */
  slot->words = (uint32_t *)malloc(bytes);
  if (!slot->words) {
    no_memory(bytes);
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
  slot->used = ++const_clock;
  return slot->buf;
}

/* gaussian_filter's intermediate image: at least `count` floats. NULL on
 * failure. */
static gpu_core_buffer *temp_buffer(size_t count) {
  if (temp_buf && temp_count >= count) return temp_buf;
  /* Released, the smaller one is freed after the dispatches that use it. */
  gpu_core_buffer_release(temp_buf);
  temp_buf = NULL;
  temp_count = 0;
  temp_buf = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32, 1,
                                    (uint32_t)count, 0, 0, 0);
  if (!temp_buf) return NULL;
  temp_count = count;
  return temp_buf;
}

/* The result: a new float32 image of [height, width]. */
static gpu_core_buffer *new_image(int64_t height, int64_t width) {
  return gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, GPU_CORE_DTYPE_FLOAT32, 2,
                                (uint32_t)height, (uint32_t)width, 0, 0);
}

/* ---- Dispatches ---- */

/* The pipeline of a pass: a kept one of the same shader with the same
 * constants, or a new one in the slot used longest ago. A call takes at
 * most two, one after the other, and records the dispatch of each before
 * it takes the next, so taking the second never loses the first. NULL on
 * failure, with the message of a failed specialization named `fn`. */
static gpu_core_pipeline *pass_pipeline(const gpu_img_pass *pass, const char *fn) {
  pipe_slot *slot = NULL;

  for (int i = 0; i < PIPE_SLOTS; i++) {
    pipe_slot *s = &pipes[i];
    if (s->pipe && s->shader == pass->shader && memcmp(s->spec, pass->spec, sizeof(s->spec)) == 0) {
      s->used = ++pipe_clock;
      return s->pipe;
    }
  }
  for (int i = 0; i < PIPE_SLOTS && !slot; i++) {
    if (!pipes[i].pipe) slot = &pipes[i];
  }
  if (!slot) {
    slot = &pipes[0];
    for (int i = 1; i < PIPE_SLOTS; i++) {
      if (pipes[i].used < slot->used) slot = &pipes[i];
    }
    gpu_core_pipeline_release(slot->pipe);
    slot->pipe = NULL;
  }

  /* The SPIR-V with the pass's constants as their defaults: the runtime's
   * core takes no specialization, and a driver reads the defaults as the
   * values. If anything fails, the slot stays empty. */
  {
    const size_t size = shaders[pass->shader].size;
    uint32_t *words = (uint32_t *)malloc(size);
    if (!words) {
      no_memory(size);
      return NULL;
    }
    memcpy(words, shaders[pass->shader].spv, size);
    if (gpu_img_spirv_specialize(words, size / sizeof(uint32_t), pass->spec, pass->spec_count) < 0) {
      free(words);
      img_named_fail(fn);
      return NULL;
    }
    slot->pipe = gpu_core_pipeline_create(words, size, 3, sizeof(pass->push), 0,
                                          shaders[pass->shader].label);
    free(words);
    if (!slot->pipe) return NULL;
  }
  slot->shader = pass->shader;
  memcpy(slot->spec, pass->spec, sizeof(slot->spec));
  slot->used = ++pipe_clock;
  return slot->pipe;
}

/* Record a pass: from `src` into `dst`, with `third` (the weights or the
 * table) as the third buffer. 0 or -1. */
static long pass_dispatch(const gpu_img_pass *pass, gpu_core_buffer *src, gpu_core_buffer *dst,
                          gpu_core_buffer *third, const char *label, const char *fn) {
  gpu_core_buffer *bufs[3] = { src, dst, third };
  gpu_core_dispatch_desc d = {
    .pipeline = pass_pipeline(pass, fn),
    .buffers = bufs, .buffer_count = 3,
    .push_constants = pass->push, .push_constant_size = sizeof(pass->push),
    .groups = { pass->groups[0], pass->groups[1] },
    .label = label,
  };
  if (!d.pipeline) return -1;
  return gpu_core_dispatch(&d);
}

/* An integer argument as the binding for mruby reads one: held to -10^9 to
 * 10^9, which the checks of the plan then refuse with a better message. */
static long int_arg(int64_t v) {
  if (v > 1000000000) return 1000000000L;
  if (v < -1000000000) return -1000000000L;
  return (long)v;
}

/* ---- gaussian_filter ---- */

gpu_core_buffer *gpu_img_gaussian_filter(gpu_core_buffer *image, const double *sigma,
                                         const int64_t *order_arg, const int64_t *mode_arg,
                                         double cval, double truncate, const int64_t *radius_arg) {
  static const char fn[] = "gaussian_filter";
  static const char *const labels[2] = { "gaussian_axis0", "gaussian_axis1" };
  gpu_core_buffer *dst = NULL, *weights[2] = { NULL, NULL };
  uint32_t *words[2] = { NULL, NULL };
  long count[2] = { 0, 0 }, order[2], mode[2], radius[2] = { 0, 0 }, filtered[2];
  gpu_img_pass pass[2];
  int64_t height, width;
  size_t n;

  if (gpu_img_image_nd_check(image) < 0) return NULL;
  if (gpu_core_buffer_ndim(image) == 3) {
    return img_gaussian_filter_3d(image, sigma, order_arg, mode_arg, cval, truncate, radius_arg);
  }
  if (!sigma || !order_arg || !mode_arg || !radius_arg) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: an argument of two values is missing (NULL)", fn);
    return NULL;
  }
  for (int ax = 0; ax < 2; ax++) {
    order[ax] = int_arg(order_arg[ax]);
    mode[ax] = int_arg(mode_arg[ax]);
    filtered[ax] = gpu_img_gaussian_axis(sigma[ax], order[ax], truncate, int_arg(radius_arg[ax]),
                                         &radius[ax]);
    if (filtered[ax] < 0) {
      img_named_fail(fn);
      return NULL;
    }
  }

  height = gpu_core_buffer_dim(image, 0);
  width = gpu_core_buffer_dim(image, 1);
  n = (size_t)height * (size_t)width;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();

    /* Everything that can fail on the host, before anything is made. */
    if (!filtered[0] && !filtered[1]) {
      words[0] = (uint32_t *)malloc(sizeof(uint32_t));
      if (!words[0]) {
        no_memory(sizeof(uint32_t));
        goto fail;
      }
      count[0] = gpu_img_copy_pass((long)height, (long)width, max_groups, &pass[0], words[0]);
      if (count[0] < 0) goto failed_plan;
    }
    for (int ax = 0; ax < 2; ax++) {
      const size_t taps = 2 * (size_t)radius[ax] + 1;
      double *tmp;
      if (!filtered[ax]) continue;
      tmp = (double *)malloc(taps * sizeof(double));
      words[ax] = (uint32_t *)malloc(taps * sizeof(uint32_t));
      if (!tmp || !words[ax]) {
        free(tmp);
        no_memory(taps * (sizeof(double) + sizeof(uint32_t)));
        goto fail;
      }
      count[ax] = gpu_img_gaussian_pass((long)height, (long)width, ax, sigma[ax], order[ax],
                                        radius[ax], mode[ax], cval, max_groups, &pass[ax], tmp,
                                        words[ax]);
      free(tmp);
      if (count[ax] < 0) goto failed_plan;
    }
  }

  dst = new_image(height, width);
  if (!dst || n == 0) goto done;
  for (int ax = 0; ax < 2; ax++) {
    if (!words[ax]) continue;
    weights[ax] = const_buffer(words[ax], (size_t)count[ax]);
    if (!weights[ax]) goto fail;
  }
  if (filtered[0] && filtered[1]) {
    gpu_core_buffer *mid = temp_buffer(n);
    /* As SciPy: axis 0 into a float32 image, then axis 1 of that. */
    if (!mid || pass_dispatch(&pass[0], image, mid, weights[0], labels[0], fn) != 0 ||
        pass_dispatch(&pass[1], mid, dst, weights[1], labels[1], fn) != 0) {
      goto fail;
    }
  }
  else if (filtered[0] || filtered[1]) {
    const int ax = filtered[0] ? 0 : 1;
    if (pass_dispatch(&pass[ax], image, dst, weights[ax], labels[ax], fn) != 0) goto fail;
  }
  else if (pass_dispatch(&pass[0], image, dst, weights[0], "gaussian_copy", fn) != 0) {
    goto fail;
  }

done:
  free(words[0]);
  free(words[1]);
  return dst;

failed_plan:
  img_named_fail(fn);
fail:
  free(words[0]);
  free(words[1]);
  gpu_core_buffer_release(dst);
  return NULL;
}

/* ---- correlate and convolve ---- */

long gpu_img_correlate_check(long convolve, int64_t kh, int64_t kw, int64_t origin_y,
                             int64_t origin_x, long mode, double cval) {
  gpu_img_pass pass;
  /* With a 1 x 1 image the plan checks the kernel and the arguments alone. */
  if (gpu_img_correlate_pass(1, 1, (long)kh, (long)kw, int_arg(origin_y), int_arg(origin_x),
                             convolve ? 1 : 0, mode, cval, 1, NULL, &pass) < 0) {
    return img_named_fail(convolve ? "convolve" : "correlate");
  }
  return 0;
}

/* The rest of correlate or convolve, after the checks of the kernel: the
 * plan for the image, the result and the dispatch. `words` are the weights
 * as the host has them (float32 bits), or NULL for `wbuf`, a buffer of
 * weights. */
static gpu_core_buffer *correlate(gpu_core_buffer *image, long convolve, const uint32_t *words,
                                  gpu_core_buffer *wbuf, long kh, long kw, long origin_y,
                                  long origin_x, long mode, double cval) {
  const char *fn = convolve ? "convolve" : "correlate";
  const int64_t height = gpu_core_buffer_dim(image, 0), width = gpu_core_buffer_dim(image, 1);
  const size_t n = (size_t)height * (size_t)width;
  gpu_core_buffer *dst;
  gpu_img_pass pass;

  if (gpu_core_start() != 0) return NULL;
  if (n > 0 && gpu_img_correlate_pass((long)height, (long)width, kh, kw, origin_y, origin_x,
                                      convolve, mode, cval, (uint32_t)gpu_core_max_workgroups(),
                                      words, &pass) < 0) {
    img_named_fail(fn);
    return NULL;
  }
  dst = new_image(height, width);
  if (!dst || n == 0) return dst;
  if (words) wbuf = const_buffer(words, (size_t)kh * (size_t)kw);
  if (!wbuf || pass_dispatch(&pass, image, dst, wbuf, fn, fn) != 0) {
    gpu_core_buffer_release(dst);
    return NULL;
  }
  return dst;
}

gpu_core_buffer *gpu_img_correlate(gpu_core_buffer *image, long convolve, const double *weights,
                                   int64_t kh, int64_t kw, int64_t origin_y, int64_t origin_x,
                                   long mode, double cval) {
  const char *fn = convolve ? "convolve" : "correlate";
  gpu_core_buffer *dst;
  uint32_t *words;
  size_t count;

  convolve = convolve ? 1 : 0;
  if (gpu_img_image_check(image) < 0 ||
      gpu_img_correlate_check(convolve, kh, kw, origin_y, origin_x, mode, cval) < 0) {
    return NULL;
  }
  if (!weights) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: no weights (NULL)", fn);
    return NULL;
  }
  count = (size_t)kh * (size_t)kw;
  words = (uint32_t *)malloc(count * sizeof(uint32_t));
  if (!words) {
    no_memory(count * sizeof(uint32_t));
    return NULL;
  }
  if (gpu_img_correlate_weights(weights, (long)count, words) < 0) {
    free(words);
    img_named_fail(fn);
    return NULL;
  }
  dst = correlate(image, convolve, words, NULL, (long)kh, (long)kw, int_arg(origin_y),
                  int_arg(origin_x), mode, cval);
  free(words);
  return dst;
}

gpu_core_buffer *gpu_img_correlate_buffer(gpu_core_buffer *image, long convolve,
                                          gpu_core_buffer *weights, int64_t origin_y,
                                          int64_t origin_x, long mode, double cval) {
  int64_t kh, kw;

  convolve = convolve ? 1 : 0;
  if (gpu_img_image_check(image) < 0 ||
      img_array_check(weights, GPU_CORE_DTYPE_FLOAT32, "the weights") < 0) {
    return NULL;
  }
  if (gpu_core_buffer_ndim(weights) != 2) {
    img_shape_fail(weights, "the weights", "two-dimensional, [rows, columns]");
    return NULL;
  }
  kh = gpu_core_buffer_dim(weights, 0);
  kw = gpu_core_buffer_dim(weights, 1);
  if (gpu_img_correlate_check(convolve, kh, kw, origin_y, origin_x, mode, cval) < 0) return NULL;
  return correlate(image, convolve, NULL, weights, (long)kh, (long)kw, int_arg(origin_y),
                   int_arg(origin_x), mode, cval);
}

/* ---- zoom ---- */

long gpu_img_zoom_order_check(int64_t order, long given) {
  if (order < 0 || order > 5) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "zoom: order must be 0 to 5, got %lld", (long long)order);
  }
  if (order > 1) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "zoom: order %lld (spline interpolation) is not available yet: give order: 0 "
                         "(nearest) or order: 1 (linear)%s",
                         (long long)order, given ? "" : "; 3 is the default, as in SciPy");
  }
  return 0;
}

long gpu_img_zoom_check(const gpu_core_buffer *image) {
  uint64_t pixels;
  if (gpu_img_image_nd_check(image) < 0) return -1;
  pixels = (uint64_t)gpu_core_buffer_dim(image, 0) * (uint64_t)gpu_core_buffer_dim(image, 1);
  if (pixels > (uint64_t)INT32_MAX) {
    return img_shape_fail(image, "the image", "at most 2147483647 pixels");
  }
  if (gpu_core_buffer_ndim(image) == 3) {
    uint64_t c = (uint64_t)gpu_core_buffer_dim(image, 2);
    if (c > 0 && pixels > (uint64_t)INT32_MAX / c) {
      return img_shape_fail(image, "the image", "at most 2147483647 elements");
    }
  }
  return 0;
}

int64_t gpu_img_zoom_length(const gpu_core_buffer *image, long axis, double zoom) {
  long out;
  if (gpu_img_image_nd_check(image) < 0) return -1;
  if (axis != 0 && axis != 1) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "zoom: no axis %ld of an image", axis);
  }
  if (gpu_img_zoom_extent((long)gpu_core_buffer_dim(image, axis), zoom, &out) < 0) {
    return img_named_fail("zoom");
  }
  return out;
}

gpu_core_buffer *gpu_img_zoom(gpu_core_buffer *image, int64_t height, int64_t width, long order,
                              long mode, long grid_mode, double cval) {
  static const char fn[] = "zoom";
  gpu_core_buffer *dst = NULL, *table;
  uint32_t *words = NULL;
  gpu_img_pass pass;
  long count = 0;
  size_t n;

  if (gpu_img_zoom_check(image) < 0 || gpu_img_zoom_order_check(order, 1) < 0) return NULL;
  if (gpu_core_buffer_ndim(image) == 3) {
    return img_zoom_3d(image, height, width, order, mode, grid_mode, cval);
  }
  if (height < 0 || width < 0 || height > INT32_MAX || width > INT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "%s: no output of [%lld, %lld]", fn, (long long)height,
                  (long long)width);
    return NULL;
  }
  n = (size_t)height * (size_t)width;
  if (gpu_core_start() != 0) return NULL;
  if (n > 0) {
    const uint32_t max_groups = (uint32_t)gpu_core_max_workgroups();
    const size_t bytes = 4 * ((size_t)height + (size_t)width) * sizeof(uint32_t);
    /* The output's size before its table, which has 4 words for each output
     * row and column: zooming [480, 640] by 3e6 would ask for 54 GB first,
     * and Linux would refuse it with no memory instead of this
     * GPU_CORE_SHAPE. */
    if (gpu_img_size_check((long)height, (long)width, max_groups) < 0) {
      img_named_fail(fn);
      return NULL;
    }
    words = (uint32_t *)malloc(bytes);
    if (!words) {
      no_memory(bytes);
      return NULL;
    }
    count = gpu_img_zoom_pass((long)gpu_core_buffer_dim(image, 0), (long)gpu_core_buffer_dim(image, 1),
                              (long)height, (long)width, order, mode, grid_mode ? 1 : 0, cval,
                              max_groups, &pass, words);
    if (count < 0) {
      free(words);
      img_named_fail(fn);
      return NULL;
    }
  }

  dst = new_image(height, width);
  if (!dst || n == 0) goto done;
  table = const_buffer(words, (size_t)count);
  if (!table || pass_dispatch(&pass, image, dst, table, fn, fn) != 0) {
    gpu_core_buffer_release(dst);
    dst = NULL;
  }
done:
  free(words);
  return dst;
}
