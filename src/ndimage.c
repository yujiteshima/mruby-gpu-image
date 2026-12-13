/* ndimage.c -- GPU::Image.gaussian_filter, zoom, correlate and convolve:
 * the binding for mruby.
 *
 * What these compute, and SciPy's rules for it, is in the core
 * (src/core/ndimage.c, plain C). This file reads the Ruby arguments, turns
 * the core's errors into exceptions, keeps the GPU buffers that hold the
 * weights and the tables, and records the dispatches through
 * mruby-gpu-runtime's C API 0.1.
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
 */
#include "image_internal.h"
#include "gpu_image_core.h"
#include "shader/filter_y_spv.h"
#include "shader/filter_x_spv.h"
#include "shader/zoom_spv.h"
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
  gpu_rt_pipeline *pipe;
  uint32_t         shader;
  uint32_t         spec[GPU_IMG_MAX_SPEC];
  uint64_t         used;   /* when a call last took it */
} pipe_slot;

typedef struct {
  gpu_rt_buffer *buf;
  uint32_t      *words;   /* the host's copy, to compare with */
  size_t         count;
  uint64_t       hash;
  uint64_t       used;    /* when a call last took it */
  mrb_bool       ready;   /* set once filled: a buffer whose filling failed is never used */
} const_slot;

/* Like mruby-gpu-narray's pipelines, these belong to the one device of the
 * process. The gem's final gives them back. */
static pipe_slot        pipes[PIPE_SLOTS];
static uint64_t         pipe_clock;
static const_slot       consts[CONST_SLOTS];
static uint64_t         const_clock;
static gpu_rt_buffer   *temp_buf;     /* gaussian_filter's intermediate image */
static size_t           temp_count;   /* its elements */

static void slot_release(mrb_state *mrb, const_slot *s) {
  if (s->buf) gpu_rt_buffer_release(mrb, s->buf);
  if (s->words) mrb_free(mrb, s->words);
  memset(s, 0, sizeof(*s));
}

void image_ndimage_final(mrb_state *mrb) {
  for (int i = 0; i < CONST_SLOTS; i++) slot_release(mrb, &consts[i]);
  if (temp_buf) gpu_rt_buffer_release(mrb, temp_buf);
  temp_buf = NULL;
  temp_count = 0;
  for (int i = 0; i < PIPE_SLOTS; i++) {
    gpu_rt_pipeline_release(mrb, pipes[i].pipe);   /* NULL is ignored */
  }
  memset(pipes, 0, sizeof(pipes));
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
 * a new one in the slot used longest ago. */
static gpu_rt_buffer *const_buffer(mrb_state *mrb, gpu_rt_context *ctx, const uint32_t *words,
                                   size_t count) {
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
  slot_release(mrb, slot);

  /* If anything below raises, `ready` stays FALSE, and the next call
   * releases what the slot holds and starts again. */
  slot->words = (uint32_t *)mrb_malloc(mrb, bytes);
  memcpy(slot->words, words, bytes);
  slot->count = count;
  slot->hash = h;
  {
    gpu_rt_buffer_desc desc = {
      .usage = GPU_RT_BUFFER_STORAGE,
      .dtype = GPU_RT_DTYPE_INT32,
      .ndim = 1, .shape = { (uint32_t)count },
    };
    slot->buf = gpu_rt_buffer_create(mrb, ctx, &desc);
  }
  mem = gpu_rt_buffer_map(mrb, slot->buf);
  memcpy(mem, words, bytes);
  gpu_rt_buffer_unmap(mrb, slot->buf);
  slot->ready = TRUE;
  slot->used = ++const_clock;
  return slot->buf;
}

/* gaussian_filter's intermediate image: at least `count` floats. */
static gpu_rt_buffer *temp_buffer(mrb_state *mrb, gpu_rt_context *ctx, size_t count) {
  if (temp_buf && temp_count >= count) return temp_buf;
  /* Released, the smaller one is freed after the dispatches that use it. */
  if (temp_buf) gpu_rt_buffer_release(mrb, temp_buf);
  temp_buf = NULL;
  temp_count = 0;
  {
    gpu_rt_buffer_desc desc = {
      .usage = GPU_RT_BUFFER_STORAGE,
      .dtype = GPU_RT_DTYPE_FLOAT32,
      .ndim = 1, .shape = { (uint32_t)count },
    };
    temp_buf = gpu_rt_buffer_create(mrb, ctx, &desc);
  }
  temp_count = count;
  return temp_buf;
}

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

/* The result: a new GPU::SFloat of [height, width], wrapped at once so that
 * the GC frees it whatever raises later. */
static mrb_value new_image(mrb_state *mrb, gpu_rt_context *ctx, uint32_t height, uint32_t width,
                           gpu_rt_buffer **out) {
  struct RClass *sfloat = mrb_class_get_under(mrb, mrb_module_get(mrb, "GPU"), "SFloat");
  gpu_rt_buffer_desc desc = {
    .usage = GPU_RT_BUFFER_STORAGE,
    .dtype = GPU_RT_DTYPE_FLOAT32,
    .ndim = 2, .shape = { height, width },
  };
  *out = gpu_rt_buffer_create(mrb, ctx, &desc);
  return gpu_rt_buffer_wrap(mrb, sfloat, *out);
}

/* Raise the core's last error, as the exception of its kind. */
static mrb_noreturn void core_raise(mrb_state *mrb, const char *fn) {
  struct RClass *cls = gpu_img_last_error_kind() == GPU_IMG_SHAPE
                         ? gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE)
                         : E_ARGUMENT_ERROR;
  mrb_raisef(mrb, cls, "%s: %s", fn, gpu_img_last_error_message());
}

/* ---- Dispatches ---- */

/* The pipeline of a pass: a kept one of the same shader with the same
 * constants, or a new one in the slot used longest ago. A call takes at
 * most two, one after the other, and records the dispatch of each before
 * it takes the next, so taking the second never loses the first. */
static gpu_rt_pipeline *pass_pipeline(mrb_state *mrb, gpu_rt_context *ctx, const gpu_img_pass *pass,
                                      const char *fn) {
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
    gpu_rt_pipeline_release(mrb, slot->pipe);
    slot->pipe = NULL;
  }

  /* The SPIR-V with the pass's constants as their defaults: C API 0.1 takes
   * no specialization, and a driver reads the defaults as the values. If
   * anything raises, the slot stays empty. */
  {
    const size_t size = shaders[pass->shader].size;
    uint32_t *words = (uint32_t *)scratch(mrb, size);
    const gpu_rt_layout layout = { .storage_buffers = 3, .push_constant_size = sizeof(pass->push) };
    memcpy(words, shaders[pass->shader].spv, size);
    if (gpu_img_spirv_specialize(words, size / sizeof(uint32_t), pass->spec, pass->spec_count) < 0) {
      core_raise(mrb, fn);
    }
    slot->pipe = gpu_rt_pipeline_create(mrb, ctx, words, size, &layout, shaders[pass->shader].label, NULL);
  }
  slot->shader = pass->shader;
  memcpy(slot->spec, pass->spec, sizeof(slot->spec));
  slot->used = ++pipe_clock;
  return slot->pipe;
}

/* Record a pass: from `src` into `dst`, with `third` (the weights or the
 * table) as the third buffer. */
static void pass_dispatch(mrb_state *mrb, gpu_rt_context *ctx, const gpu_img_pass *pass,
                          gpu_rt_buffer *src, gpu_rt_buffer *dst, gpu_rt_buffer *third,
                          const char *label, const char *fn) {
  gpu_rt_buffer *bufs[3] = { src, dst, third };
  gpu_rt_dispatch_desc d = {
    .pipeline = pass_pipeline(mrb, ctx, pass, fn),
    .buffers = bufs, .buffer_count = 3,
    .push_constants = pass->push, .push_constant_size = sizeof(pass->push),
    .groups = { pass->groups[0], pass->groups[1] },
    .label = label,
  };
  gpu_rt_dispatch(mrb, &d);
}

/* ---- Arguments ---- */

/* The image: a two-dimensional GPU::SFloat. Another dtype gets a hint. */
static gpu_rt_buffer *image_arg(mrb_state *mrb, mrb_value obj, const char *fn) {
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);
  if (buf && gpu_rt_buffer_dtype(mrb, buf) != GPU_RT_DTYPE_FLOAT32) {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "%s: the image must be a GPU::SFloat, got %C (%s); GPU::SFloat.cast(image) converts it on the GPU",
               fn, mrb_obj_class(mrb, obj), gpu_rt_dtype_name(mrb, gpu_rt_buffer_dtype(mrb, buf)));
  }
  buf = image_array_arg(mrb, obj, GPU_RT_DTYPE_FLOAT32, "SFloat", "the image");
  if (gpu_rt_buffer_ndim(mrb, buf) != 2) {
    image_shape_error(mrb, buf, "the image", "two-dimensional, [height, width]");
  }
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
  mode = gpu_img_mode_parse(s, (long)len, for_filter);
  if (mode < 0) core_raise(mrb, fn);
  return mode;
}

/* ---- gaussian_filter ---- */

/* GPU::Image.gaussian_filter(image, sigma, order: 0, mode: :reflect,
 *                            cval: 0.0, truncate: 4.0, radius: nil) */
mrb_value image_gaussian_filter(mrb_state *mrb, mrb_value self) {
  static const char fn[] = "gaussian_filter";
  static const char *const labels[2] = { "gaussian_axis0", "gaussian_axis1" };
  mrb_value a, sigma_v, result;
  mrb_sym kw_names[5] = {
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
    mrb_intern_lit(mrb, "truncate"), mrb_intern_lit(mrb, "radius"),
  };
  mrb_value kw_values[5];
  const mrb_kwargs kw = { 5, 0, kw_names, kw_values, NULL };
  gpu_rt_context *ctx;
  gpu_rt_buffer *src, *dst, *weights[2] = { NULL, NULL };
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t *words[2] = { NULL, NULL };
  long count[2] = { 0, 0 };
  gpu_img_pass pass[2];
  double sigma[2], cval = 0.0, truncate = 4.0;
  long order[2], mode[2], radius_arg[2], radius[2], filtered[2];
  size_t n;

  mrb_get_args(mrb, "oo:", &a, &sigma_v, &kw);
  src = image_arg(mrb, a, fn);

  for (int ax = 0; ax < 2; ax++) {
    sigma[ax] = num_arg(mrb, axis_value(mrb, sigma_v, ax, fn, "sigma"), fn, "sigma");
    order[ax] = mrb_undef_p(kw_values[0])
                  ? 0 : int_arg(mrb, axis_value(mrb, kw_values[0], ax, fn, "order"), fn, "order");
    mode[ax] = mrb_undef_p(kw_values[1])
                 ? GPU_IMG_MODE_REFLECT : mode_arg(mrb, axis_value(mrb, kw_values[1], ax, fn, "mode"), 1, fn);
    radius_arg[ax] = -1;   /* not given: from truncate */
    if (!mrb_undef_p(kw_values[4]) && !mrb_nil_p(kw_values[4])) {
      mrb_value r = axis_value(mrb, kw_values[4], ax, fn, "radius");
      if (!mrb_nil_p(r)) {
        radius_arg[ax] = int_arg(mrb, r, fn, "radius");
        if (radius_arg[ax] < 0) {
          mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s: radius must be 0 or more, got %v", fn, r);
        }
      }
    }
  }
  if (!mrb_undef_p(kw_values[2])) cval = num_arg(mrb, kw_values[2], fn, "cval");
  if (!mrb_undef_p(kw_values[3])) truncate = num_arg(mrb, kw_values[3], fn, "truncate");
  for (int ax = 0; ax < 2; ax++) {
    filtered[ax] = gpu_img_gaussian_axis(sigma[ax], order[ax], truncate, radius_arg[ax], &radius[ax]);
    if (filtered[ax] < 0) core_raise(mrb, fn);
  }

  gpu_rt_buffer_shape(mrb, src, shape);
  n = (size_t)shape[0] * shape[1];
  ctx = gpu_rt_context_get(mrb);
  if (n > 0) {
    gpu_rt_device_info info;
    gpu_rt_context_info(mrb, ctx, &info);

    /* Everything that can fail on the host, before anything is made. */
    if (!filtered[0] && !filtered[1]) {
      words[0] = (uint32_t *)scratch(mrb, sizeof(uint32_t));
      count[0] = gpu_img_copy_pass(shape[0], shape[1], info.max_workgroups, &pass[0], words[0]);
      if (count[0] < 0) core_raise(mrb, fn);
    }
    for (int ax = 0; ax < 2; ax++) {
      size_t taps = 2 * (size_t)radius[ax] + 1;
      double *tmp;
      if (!filtered[ax]) continue;
      tmp = (double *)scratch(mrb, taps * sizeof(double));
      words[ax] = (uint32_t *)scratch(mrb, taps * sizeof(uint32_t));
      count[ax] = gpu_img_gaussian_pass(shape[0], shape[1], ax, sigma[ax], order[ax], radius[ax],
                                        mode[ax], cval, info.max_workgroups, &pass[ax], tmp, words[ax]);
      if (count[ax] < 0) core_raise(mrb, fn);
    }
  }

  result = new_image(mrb, ctx, shape[0], shape[1], &dst);
  if (n == 0) return result;

  for (int ax = 0; ax < 2; ax++) {
    if (words[ax]) weights[ax] = const_buffer(mrb, ctx, words[ax], (size_t)count[ax]);
  }
  if (filtered[0] && filtered[1]) {
    gpu_rt_buffer *mid = temp_buffer(mrb, ctx, n);
    /* As SciPy: axis 0 into a float32 image, then axis 1 of that. */
    pass_dispatch(mrb, ctx, &pass[0], src, mid, weights[0], labels[0], fn);
    pass_dispatch(mrb, ctx, &pass[1], mid, dst, weights[1], labels[1], fn);
  }
  else if (filtered[0] || filtered[1]) {
    int ax = filtered[0] ? 0 : 1;
    pass_dispatch(mrb, ctx, &pass[ax], src, dst, weights[ax], labels[ax], fn);
  }
  else {
    pass_dispatch(mrb, ctx, &pass[0], src, dst, weights[0], "gaussian_copy", fn);
  }
  return result;
}

/* ---- correlate and convolve ---- */

static mrb_value correlate_or_convolve(mrb_state *mrb, long convolve) {
  const char *fn = convolve ? "convolve" : "correlate";
  mrb_value a, weights_v, result;
  mrb_sym kw_names[3] = {
    mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"), mrb_intern_lit(mrb, "origin"),
  };
  mrb_value kw_values[3];
  const mrb_kwargs kw = { 3, 0, kw_names, kw_values, NULL };
  gpu_rt_context *ctx;
  gpu_rt_buffer *src, *dst, *wbuf = NULL;
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t *words = NULL;
  gpu_img_pass pass;
  double cval = 0.0;
  long mode = GPU_IMG_MODE_REFLECT, origin[2] = { 0, 0 }, kh, kw_;
  size_t n;

  mrb_get_args(mrb, "oo:", &a, &weights_v, &kw);
  src = image_arg(mrb, a, fn);
  if (!mrb_undef_p(kw_values[0])) mode = mode_arg(mrb, kw_values[0], 1, fn);
  if (!mrb_undef_p(kw_values[1])) cval = num_arg(mrb, kw_values[1], fn, "cval");
  if (!mrb_undef_p(kw_values[2])) {
    for (int ax = 0; ax < 2; ax++) {
      origin[ax] = int_arg(mrb, axis_value(mrb, kw_values[2], ax, fn, "origin"), fn, "origin");
    }
  }

  /* The weights: a GPU::SFloat that the shader reads as it is, or nested
   * Arrays of numbers that become a kept buffer. */
  if (gpu_rt_buffer_check(mrb, weights_v)) {
    uint32_t wshape[GPU_RT_MAX_DIMS];
    wbuf = image_array_arg(mrb, weights_v, GPU_RT_DTYPE_FLOAT32, "SFloat", "the weights");
    if (gpu_rt_buffer_ndim(mrb, wbuf) != 2) {
      image_shape_error(mrb, wbuf, "the weights", "two-dimensional, [rows, columns]");
    }
    gpu_rt_buffer_shape(mrb, wbuf, wshape);
    kh = (long)wshape[0];
    kw_ = (long)wshape[1];
    if (gpu_img_correlate_pass(1, 1, kh, kw_, origin[0], origin[1], convolve, mode, cval, 1, NULL, &pass) < 0) {
      core_raise(mrb, fn);
    }
  }
  else if (mrb_array_p(weights_v)) {
    double *w;
    mrb_value row0;
    kh = (long)RARRAY_LEN(weights_v);
    row0 = kh > 0 ? mrb_ary_ref(mrb, weights_v, 0) : mrb_nil_value();
    if (!mrb_array_p(row0)) {
      mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                 "%s: the weights must be two-dimensional: an Array of rows, each an Array of numbers", fn);
    }
    kw_ = (long)RARRAY_LEN(row0);
    /* The extents and the origins, before the numbers are read. */
    if (gpu_img_correlate_pass(1, 1, kh, kw_, origin[0], origin[1], convolve, mode, cval, 1, NULL, &pass) < 0) {
      core_raise(mrb, fn);
    }
    w = (double *)scratch(mrb, (size_t)kh * (size_t)kw_ * sizeof(double));
    for (long y = 0; y < kh; y++) {
      mrb_value row = mrb_ary_ref(mrb, weights_v, (mrb_int)y);
      if (!mrb_array_p(row) || RARRAY_LEN(row) != kw_) {
        mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
                   "%s: the rows of the weights must all be Arrays of %i numbers", fn, (mrb_int)kw_);
      }
      for (long x = 0; x < kw_; x++) {
        w[y * kw_ + x] = num_arg(mrb, mrb_ary_ref(mrb, row, (mrb_int)x), fn, "a weight");
      }
    }
    words = (uint32_t *)scratch(mrb, (size_t)kh * (size_t)kw_ * sizeof(uint32_t));
    if (gpu_img_correlate_weights(w, kh * kw_, words) < 0) core_raise(mrb, fn);
  }
  else {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s: the weights must be an Array of Arrays of numbers or a GPU::SFloat, got %C",
               fn, mrb_obj_class(mrb, weights_v));
    return mrb_nil_value();   /* not reached */
  }

  gpu_rt_buffer_shape(mrb, src, shape);
  n = (size_t)shape[0] * shape[1];
  ctx = gpu_rt_context_get(mrb);
  if (n > 0) {
    gpu_rt_device_info info;
    gpu_rt_context_info(mrb, ctx, &info);
    if (gpu_img_correlate_pass(shape[0], shape[1], kh, kw_, origin[0], origin[1], convolve, mode, cval,
                               info.max_workgroups, words, &pass) < 0) {
      core_raise(mrb, fn);
    }
  }

  result = new_image(mrb, ctx, shape[0], shape[1], &dst);
  if (n == 0) return result;
  if (words) wbuf = const_buffer(mrb, ctx, words, (size_t)kh * (size_t)kw_);
  pass_dispatch(mrb, ctx, &pass, src, dst, wbuf, fn, fn);
  return result;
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
  mrb_value a, zoom_v, result;
  mrb_sym kw_names[4] = {
    mrb_intern_lit(mrb, "order"), mrb_intern_lit(mrb, "mode"), mrb_intern_lit(mrb, "cval"),
    mrb_intern_lit(mrb, "grid_mode"),
  };
  mrb_value kw_values[4];
  const mrb_kwargs kw = { 4, 0, kw_names, kw_values, NULL };
  gpu_rt_context *ctx;
  gpu_rt_buffer *src, *dst;
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t *words = NULL;
  gpu_img_pass pass;
  double cval = 0.0;
  long order = 3, mode = GPU_IMG_MODE_CONSTANT, grid_mode = 0, out[2], count = 0;
  size_t n;

  mrb_get_args(mrb, "oo:", &a, &zoom_v, &kw);
  src = image_arg(mrb, a, fn);
  if (!mrb_undef_p(kw_values[0])) order = int_arg(mrb, kw_values[0], fn, "order");
  if (order < 0 || order > 5) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR, "%s: order must be 0 to 5, got %i", fn, (mrb_int)order);
  }
  if (order > 1) {
    mrb_raisef(mrb, E_ARGUMENT_ERROR,
               "%s: order %i (spline interpolation) is not available yet: give order: 0 (nearest) "
               "or order: 1 (linear)%s",
               fn, (mrb_int)order, mrb_undef_p(kw_values[0]) ? "; 3 is the default, as in SciPy" : "");
  }
  if (!mrb_undef_p(kw_values[1])) mode = mode_arg(mrb, kw_values[1], 0, fn);
  if (!mrb_undef_p(kw_values[2])) cval = num_arg(mrb, kw_values[2], fn, "cval");
  if (!mrb_undef_p(kw_values[3])) grid_mode = mrb_test(kw_values[3]) ? 1 : 0;

  gpu_rt_buffer_shape(mrb, src, shape);
  if ((uint64_t)shape[0] * shape[1] > (uint64_t)INT32_MAX) {
    image_shape_error(mrb, src, "the image", "at most 2147483647 pixels");
  }
  for (int ax = 0; ax < 2; ax++) {
    double z = num_arg(mrb, axis_value(mrb, zoom_v, ax, fn, "zoom"), fn, "zoom");
    if (gpu_img_zoom_extent(shape[ax], z, &out[ax]) < 0) core_raise(mrb, fn);
  }
  n = (size_t)out[0] * (size_t)out[1];
  ctx = gpu_rt_context_get(mrb);
  if (n > 0) {
    gpu_rt_device_info info;
    gpu_rt_context_info(mrb, ctx, &info);
    /* The output's size before its table, which has 4 words for each output
     * row and column: zooming [480, 640] by 3e6 would ask for 54 GB first,
     * and Linux would refuse it with NoMemoryError instead of this
     * GPU::ShapeError. */
    if (gpu_img_size_check(out[0], out[1], info.max_workgroups) < 0) core_raise(mrb, fn);
    words = (uint32_t *)scratch(mrb, 4 * ((size_t)out[0] + (size_t)out[1]) * sizeof(uint32_t));
    count = gpu_img_zoom_pass(shape[0], shape[1], out[0], out[1], order, mode, grid_mode, cval,
                              info.max_workgroups, &pass, words);
    if (count < 0) core_raise(mrb, fn);
  }

  result = new_image(mrb, ctx, (uint32_t)out[0], (uint32_t)out[1], &dst);
  if (n == 0) return result;
  pass_dispatch(mrb, ctx, &pass, src, dst, const_buffer(mrb, ctx, words, (size_t)count), fn, fn);
  return result;
}
