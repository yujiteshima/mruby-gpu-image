/* ndimage.c -- the plan of gaussian_filter, correlate, convolve and zoom
 * (gpu_image_core.h, "The plan"). Plain C, and nothing here touches the
 * GPU: ndimage_gpu.c dispatches what this file plans.
 *
 * The arithmetic below decides which pixels the GPU reads and with which
 * weights, and it is SciPy's, step by step, in double precision. It must
 * come out the same in every build: mruby compiles this file with its own
 * flags, and other builds will use theirs, so a multiplication followed by
 * an addition must not become one fused multiply-add here.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "gpu_image_core_internal.h"

/* The shaders keep the sums of at most 8 pixels. */
#if GPU_IMG_FILTER_Y_ROWS < 1 || GPU_IMG_FILTER_Y_ROWS > 8 || GPU_IMG_FILTER_2D_ROWS < 1 || \
    GPU_IMG_FILTER_2D_ROWS > 8 || GPU_IMG_FILTER_X_COLS < 1 || GPU_IMG_FILTER_X_COLS > 8 || \
    GPU_IMG_FILTER_SKIP_ROWS < 1 || GPU_IMG_FILTER_SKIP_ROWS > 8 || \
    GPU_IMG_ZOOM_Y_ROWS < 1 || GPU_IMG_ZOOM_Y_ROWS > 8 || \
    GPU_IMG_ZOOM_ORDER1_ROWS < 1 || GPU_IMG_ZOOM_ORDER1_ROWS > 8 || \
    GPU_IMG_COPY_ROWS < 1 || GPU_IMG_COPY_ROWS > 8
#error "an invocation makes 1 to 8 pixels"
#endif
#if GPU_IMG_CONSTANT_LOOP != 0 && GPU_IMG_CONSTANT_LOOP != 1
#error "GPU_IMG_CONSTANT_LOOP is 0 or 1"
#endif
#if GPU_IMG_SKIP_2D_LOOP != 0 && GPU_IMG_SKIP_2D_LOOP != 1
#error "GPU_IMG_SKIP_2D_LOOP is 0 or 1"
#endif

#include <float.h>
#include <math.h>
#include <string.h>

/* ---- Small helpers ---- */

static uint32_t bits_of(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

/* v rounded to float32 as an IEEE conversion rounds: to the nearest, and to
 * infinity only from halfway past FLT_MAX. (In C, converting a value beyond
 * FLT_MAX is undefined.) */
static float to_float(double v) {
  if (v >= 0x1.ffffffp+127) return INFINITY;
  if (v <= -0x1.ffffffp+127) return -INFINITY;
  if (v > FLT_MAX) return FLT_MAX;
  if (v < -FLT_MAX) return -FLT_MAX;
  return (float)v;   /* NaN stays NaN */
}

/* cval as float32 bits. NaN and the infinities are fine; a finite value
 * that no float32 holds is a mistake, as in GPU::Image.colormap. */
static long cval_bits(double cval, uint32_t *out) {
  *out = 0; /* GCC cannot see that gpu_core_fail() returns -1 */
  if (isfinite(cval) && fabs(cval) > (double)FLT_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "cval must be a float32 value, got %g", img_shown(cval));
  }
  *out = bits_of(to_float(cval));
  return 0;
}

static long filter_mode_check(long mode) {
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_CONSTANT) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "mode %ld is not a filter's mode", mode);
  }
  return 0;
}

static long width_check(long width) {
  if (width < 0 || width >= GPU_IMG_MAX_WIDTH) {
    return gpu_core_fail(GPU_CORE_SHAPE, "an image may be at most %ld pixels wide, got %ld",
                         GPU_IMG_MAX_WIDTH - 1, width);
  }
  return 0;
}

/* NumPy's sum of a float64 array (pairwise_sum in loops_utils.h.src):
 * eight running sums up to 128 values, and halves above that. */
static double pairwise_sum(const double *a, long n) {
  if (n < 8) {
    double res = 0.0;
    for (long i = 0; i < n; i++) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8], res;
    long i;
    for (int j = 0; j < 8; j++) r[j] = a[j];
    for (i = 8; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; j++) r[j] += a[i + j];
    }
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
  }
  {
    long n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
  }
}

/* Python's round(x) for a float: to the nearest integer, ties to even. */
static double round_half_even(double x) {
  double f = floor(x), d = x - f;   /* exact */
  if (d > 0.5) return f + 1.0;
  if (d < 0.5) return f;
  return fmod(f, 2.0) == 0.0 ? f : f + 1.0;
}

/* ---- Modes ---- */

static const struct {
  const char *name;
  long mode;          /* for zoom */
  long filter_mode;   /* for a filter */
} mode_names[] = {
  { "reflect",       GPU_IMG_MODE_REFLECT,       GPU_IMG_MODE_REFLECT },
  { "constant",      GPU_IMG_MODE_CONSTANT,      GPU_IMG_MODE_CONSTANT },
  { "nearest",       GPU_IMG_MODE_NEAREST,       GPU_IMG_MODE_NEAREST },
  { "mirror",        GPU_IMG_MODE_MIRROR,        GPU_IMG_MODE_MIRROR },
  { "wrap",          GPU_IMG_MODE_WRAP,          GPU_IMG_MODE_WRAP },
  { "grid-mirror",   GPU_IMG_MODE_REFLECT,       GPU_IMG_MODE_REFLECT },
  { "grid-constant", GPU_IMG_MODE_GRID_CONSTANT, GPU_IMG_MODE_CONSTANT },
  { "grid-wrap",     GPU_IMG_MODE_GRID_WRAP,     GPU_IMG_MODE_WRAP },
};
#define MODE_NAME_COUNT ((long)(sizeof(mode_names) / sizeof(mode_names[0])))

long gpu_img_mode_parse(const char *fn, const char *name, int64_t len, long for_filter) {
  if (!name || len < 0) return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: no name of a mode", fn);
  for (long i = 0; i < MODE_NAME_COUNT; i++) {
    const char *m = mode_names[i].name;
    int64_t j = 0;
    if ((int64_t)strlen(m) != len) continue;
    while (j < len && (name[j] == m[j] || (name[j] == '_' && m[j] == '-'))) j++;
    if (j == len) return for_filter ? mode_names[i].filter_mode : mode_names[i].mode;
  }
  return gpu_core_fail(GPU_CORE_ARGUMENT,
                       "%s: unknown mode \"%.*s\" (the modes are reflect, constant, nearest, mirror, "
                       "wrap, grid-mirror, grid-constant and grid-wrap)",
                       fn, (int)(len > 40 ? 40 : len), name);
}

const char *gpu_img_mode_name(long mode) {
  static const char *const names[] = {
    "nearest", "wrap", "reflect", "mirror", "constant", "grid-wrap", "grid-constant"
  };
  return mode >= 0 && mode <= GPU_IMG_MODE_GRID_CONSTANT ? names[mode] : "unknown";
}

/* ---- SPIR-V ---- */

#define SPV_MAGIC 0x07230203u
#define SPV_HEADER_WORDS 5
#define SPV_OP_SPEC_CONSTANT_TRUE 48
#define SPV_OP_SPEC_CONSTANT_OP 52
#define SPV_OP_SPEC_CONSTANT 50
#define SPV_OP_DECORATE 71
#define SPV_DECORATION_SPEC_ID 1

long gpu_img_spirv_specialize(uint32_t *words, size_t size, const uint32_t *values, uint32_t count) {
  uint32_t target[GPU_IMG_MAX_SPEC] = { 0 };   /* the result id of each constant */
  uint32_t done = 0;

  if (count > GPU_IMG_MAX_SPEC) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "at most %d specialization constants, got %u", GPU_IMG_MAX_SPEC,
                         (unsigned)count);
  }
  if (size < SPV_HEADER_WORDS || words[0] != SPV_MAGIC) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "not a SPIR-V module");
  }
  /* OpDecorate %target SpecId <id> names the constants; the OpSpecConstant
   * that defines %target holds the default value, in its fourth word. */
  for (int pass = 0; pass < 2; pass++) {
    for (size_t i = SPV_HEADER_WORDS; i < size;) {
      const uint32_t len = words[i] >> 16, op = words[i] & 0xffffu;
      if (len == 0 || len > size - i) return gpu_core_fail(GPU_CORE_ARGUMENT, "a malformed SPIR-V module");
      if (pass == 0 && op == SPV_OP_DECORATE && len == 4 && words[i + 2] == SPV_DECORATION_SPEC_ID &&
          words[i + 3] < count) {
        target[words[i + 3]] = words[i + 1];
      }
      if (pass == 1 && op >= SPV_OP_SPEC_CONSTANT_TRUE && op < SPV_OP_SPEC_CONSTANT_OP && len >= 3) {
        for (uint32_t c = 0; c < count; c++) {
          if (target[c] == 0 || words[i + 2] != target[c]) continue;
          /* A 32-bit integer only: no boolean, and nothing wider. */
          if (op != SPV_OP_SPEC_CONSTANT || len != 4) {
            return gpu_core_fail(GPU_CORE_ARGUMENT, "specialization constant %u is not a 32-bit integer",
                                 (unsigned)c);
          }
          words[i + 3] = values[c];
          done |= 1u << c;
        }
      }
      i += len;
    }
  }
  for (uint32_t c = 0; c < count; c++) {
    if (!(done & (1u << c))) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "the shader has no specialization constant %u", (unsigned)c);
    }
  }
  return 0;
}

/* ---- The limits of an image ---- */

long gpu_img_size_check(long height, long width, uint32_t max_groups_x) {
  uint64_t gx;
  if (height <= 0 || width <= 0) {
    return gpu_core_fail(GPU_CORE_SHAPE, "no dispatch for an empty image [%ld, %ld]", height, width);
  }
  if ((uint64_t)height * (uint64_t)width > (uint64_t)INT32_MAX) {
    return gpu_core_fail(GPU_CORE_SHAPE, "an image may have at most %ld pixels, got [%ld, %ld]",
                         (long)INT32_MAX, height, width);
  }
  if (height > GPU_IMG_MAX_HEIGHT) {
    return gpu_core_fail(GPU_CORE_SHAPE, "an image may have at most %ld rows, got [%ld, %ld]",
                         GPU_IMG_MAX_HEIGHT, height, width);
  }
  if (width_check(width) < 0) return -1;
  gx = ((uint64_t)width + GPU_IMG_GROUP_WIDTH - 1) / GPU_IMG_GROUP_WIDTH;
  if (gx > max_groups_x) {
    return gpu_core_fail(GPU_CORE_SHAPE,
                         "an image may be at most %llu pixels wide on this device, got [%ld, %ld]",
                         (unsigned long long)max_groups_x * GPU_IMG_GROUP_WIDTH, height, width);
  }
  return 0;
}

/* Workgroups of GPU_IMG_GROUP_WIDTH invocations, for n invocations. */
static uint32_t group_count(long n) {
  return (uint32_t)(((uint64_t)n + GPU_IMG_GROUP_WIDTH - 1) / GPU_IMG_GROUP_WIDTH);
}

static uint32_t ceil_div(long n, long d) {
  return (uint32_t)((n + d - 1) / d);
}

/* ---- gaussian_filter ---- */

long gpu_img_gaussian_axis(double sigma, long order, double truncate, long radius,
                           long *radius_out) {
  double lw;
  if (!isfinite(sigma) || sigma < 0.0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "sigma must be a finite number, 0 or more, got %g", img_shown(sigma));
  }
  if (order < 0 || order > GPU_IMG_MAX_ORDER) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "order must be 0 to %ld, got %ld", GPU_IMG_MAX_ORDER, order);
  }
  if (!isfinite(truncate)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "truncate must be a finite number, got %g", img_shown(truncate));
  }
  if (radius < -1 || radius > GPU_IMG_MAX_RADIUS) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "radius must be 0 to %ld, got %ld", GPU_IMG_MAX_RADIUS, radius);
  }
  /* SciPy leaves an axis alone when its sigma is this small. */
  if (sigma <= 1e-15) return 0;
  if (radius >= 0) {
    *radius_out = radius;
    return 1;
  }
  /* int(truncate * sigma + 0.5): Python's int() cuts toward zero, so
   * anything above -1 is 0, and a negative truncate can still give 0. */
  lw = truncate * sigma + 0.5;
  if (lw >= (double)(GPU_IMG_MAX_RADIUS + 1)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "truncate * sigma gives a radius of %.0f, more than %ld; give radius: instead",
                         img_shown(floor(lw)), GPU_IMG_MAX_RADIUS);
  }
  if (lw <= -1.0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "the radius must be 0 or more, and int(truncate * sigma + 0.5) is %.0f",
                         img_shown(ceil(lw)));
  }
  *radius_out = (long)lw;
  return 1;
}

/* x^k as SciPy has it, as a double: NumPy computes the power in int64,
 * which is exact while it fits, and so is this. Beyond int64 NumPy wraps
 * around (README.md, "Tolerance"); this goes on in double. */
static double int_power(long x, long k) {
  const int64_t ax = x < 0 ? -(int64_t)x : (int64_t)x;
  int64_t p = 1;
  for (long i = 0; i < k; i++) {
    if (ax > 1 && (p > INT64_MAX / ax || p < -(INT64_MAX / ax))) {
      double d = (double)p;
      for (; i < k; i++) d *= (double)x;
      return d;
    }
    p *= x;
  }
  return (double)p;
}

long gpu_img_gaussian_weights(double sigma, long order, long radius, double *out) {
  const long n = 2 * radius + 1;
  double sigma2, c, sum;

  if (radius < 0 || radius > GPU_IMG_MAX_RADIUS || order < 0 || order > GPU_IMG_MAX_ORDER ||
      !(sigma > 0.0) || !isfinite(sigma)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "no Gaussian of sigma %g, order %ld and radius %ld",
                         img_shown(sigma), order, radius);
  }
  sigma2 = sigma * sigma;
  c = -0.5 / sigma2;

  /* phi_x = numpy.exp(-0.5 / sigma2 * x ** 2); phi_x = phi_x / phi_x.sum().
   * phi_x reads the same forward and backward, so out[] holds it reversed
   * as well, and the sum adds the same values in the same order. */
  for (long i = 0; i < n; i++) {
    long x = i - radius;
    out[i] = exp(c * (double)(x * x));
  }
  sum = pairwise_sum(out, n);
  for (long i = 0; i < n; i++) out[i] = out[i] / sum;

  if (order > 0) {
    /* f(x) = q(x) * phi(x). Each derivative applies q'(x) + q(x) * p'(x),
     * p'(x) = -x / sigma^2: SciPy's matrix D + P, row by row. */
    double q[GPU_IMG_MAX_ORDER + 1] = { 1.0 }, qn[GPU_IMG_MAX_ORDER + 1];
    const double p = 1.0 / -sigma2;
    for (long step = 0; step < order; step++) {
      for (long i = 0; i <= order; i++) {
        double v = 0.0;
        if (i >= 1) v += p * q[i - 1];
        if (i < order) v += (double)(i + 1) * q[i + 1];
        qn[i] = v;
      }
      memcpy(q, qn, ((size_t)order + 1) * sizeof(double));
    }
    /* q(x) * phi(x), reversed: out[i] is the weight at x = radius - i. */
    for (long i = 0; i < n; i++) {
      long x = radius - i;
      double poly = 0.0;
      for (long k = 0; k <= order; k++) poly += int_power(x, k) * q[k];
      out[i] = poly * out[i];
    }
  }
  return 0;
}

/* ---- Weights as float32 ---- */

/* A weight SciPy uses, as the float32 the shader reads. `skip` is set for
 * correlate and convolve, which leave out |w| <= DBL_EPSILON. */
static long weight_bits(double w, long skip, uint32_t *out) {
  float f;
  if (isfinite(w) && fabs(w) > (double)FLT_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "the weight %g does not fit in float32", img_shown(w));
  }
  if (skip && !(fabs(w) > DBL_EPSILON)) {   /* NaN too */
    *out = 0;
    return 0;
  }
  f = to_float(w);
  if (skip) {
    /* Kept by SciPy, so kept by the shader: above 2^-52 as float32 too. */
    if (fabsf(f) <= (float)DBL_EPSILON) f = copysignf(nextafterf((float)DBL_EPSILON, 1.0f), f);
  }
  else if (w != 0.0 && fabsf(f) < FLT_MIN) {
    /* A weight too small for a normal float32 would be 0 on a GPU that
     * flushes denormals, and 0 times infinity is NaN where SciPy's
     * w * infinity is infinity. The smallest normal float32 keeps that,
     * and changes a finite result by less than the tolerance. */
    f = copysignf(FLT_MIN, (float)w);
  }
  *out = bits_of(f);
  return 0;
}

/* ---- Filter passes ---- */

/* Whether the taps of a kernel of extent k, whose tap `left` sits on the
 * pixel, reach so far past an edge of an axis of n pixels that one fold
 * does not bring them back (fold() in shader/filter_common.glsl). */
static int needs_general(long n, long k, long left, long mode) {
  const long before = left, after = k - 1 - left;
  switch (mode) {
  case GPU_IMG_MODE_NEAREST:
  case GPU_IMG_MODE_CONSTANT:
    return 0;   /* read the nearest pixel, however far */
  case GPU_IMG_MODE_MIRROR:
    return before > n - 1 || after > n - 1;   /* period 2n - 2 */
  default:
    return before > n || after > n;           /* wrap, period n; reflect, period 2n */
  }
}

static void pass_push(gpu_img_pass *pass, long height, long width, uint32_t cval) {
  pass->push[0] = (uint32_t)width;
  pass->push[1] = (uint32_t)height;
  pass->push[2] = cval;
  pass->push[3] = 0;
}

/* Whether the shader tests each weight as it runs: SKIP without MASK. */
static int tests_weights(uint32_t flags) {
  return (flags & GPU_IMG_FILTER_SKIP) && !(flags & GPU_IMG_FILTER_MASK);
}

/* The flags with GPU_IMG_FILTER_LOOP when a pass of `taps` weights, in one
 * row or one column (`line`) or not, is a loop rather than unrolled (see
 * gpu_image_core.h). The loop takes each tap through tap(), which tests the
 * weight itself, so it drops the mask. */
static uint32_t loop_flags(uint32_t flags, long taps, int line, long mode) {
  if (flags & GPU_IMG_FILTER_COPY) return flags;
  if (taps > GPU_IMG_UNROLL_TAPS ||
      (flags & (GPU_IMG_FILTER_GENERAL_Y | GPU_IMG_FILTER_GENERAL_X)) != 0 ||
      (mode == GPU_IMG_MODE_CONSTANT && line && taps >= GPU_IMG_LOOP_CHUNK && GPU_IMG_CONSTANT_LOOP) ||
      (tests_weights(flags) && !line && taps > 9 && GPU_IMG_SKIP_2D_LOOP)) {
    flags = (flags | GPU_IMG_FILTER_LOOP) & ~GPU_IMG_FILTER_MASK;
  }
  return flags;
}

/* filter_y.comp: a kernel of kh x kw, or the copy. `mask` is two words of
 * GPU_IMG_FILTER_MASK. */
static void filter_y_pass(gpu_img_pass *pass, long height, long width, long kh, long kw,
                          long left_y, long left_x, long mode, uint32_t flags, uint32_t cval,
                          const uint32_t *mask) {
  long rows;
  if (needs_general(height, kh, left_y, mode)) flags |= GPU_IMG_FILTER_GENERAL_Y;
  if (needs_general(width, kw, left_x, mode)) flags |= GPU_IMG_FILTER_GENERAL_X;
  flags = loop_flags(flags, kh * kw, kw == 1, mode);
  if (flags & GPU_IMG_FILTER_COPY) rows = GPU_IMG_COPY_ROWS;
  else if (flags & GPU_IMG_FILTER_LOOP) rows = 1;
  else if (kw == 1) rows = tests_weights(flags) ? GPU_IMG_FILTER_SKIP_ROWS : GPU_IMG_FILTER_Y_ROWS;
  else if (kh * kw <= 9 && !tests_weights(flags)) rows = GPU_IMG_FILTER_2D_ROWS;
  else rows = 1;

  memset(pass, 0, sizeof(*pass));
  pass->shader = GPU_IMG_SHADER_FILTER_Y;
  pass->spec_count = GPU_IMG_SPEC_Y_COUNT;
  pass->spec[GPU_IMG_SPEC_MODE] = (uint32_t)mode;
  pass->spec[GPU_IMG_SPEC_FLAGS] = flags;
  pass->spec[GPU_IMG_SPEC_KH] = (uint32_t)kh;
  pass->spec[GPU_IMG_SPEC_KW] = (uint32_t)kw;
  pass->spec[GPU_IMG_SPEC_LEFT_Y] = (uint32_t)left_y;
  pass->spec[GPU_IMG_SPEC_LEFT_X] = (uint32_t)left_x;
  pass->spec[GPU_IMG_SPEC_ROWS] = (uint32_t)rows;
  if (flags & GPU_IMG_FILTER_MASK) {
    pass->spec[GPU_IMG_SPEC_Y_MASK_LO] = mask[0];
    pass->spec[GPU_IMG_SPEC_Y_MASK_HI] = mask[1];
  }
  pass_push(pass, height, width, cval);
  pass->groups[0] = group_count(width);
  pass->groups[1] = ceil_div(height, rows);
}

/* filter_x.comp: a kernel of one row of k. */
static void filter_x_pass(gpu_img_pass *pass, long height, long width, long k, long left,
                          long mode, uint32_t flags, uint32_t cval, const uint32_t *mask) {
  long cols;
  if (needs_general(width, k, left, mode)) flags |= GPU_IMG_FILTER_GENERAL_X;
  flags = loop_flags(flags, k, 1, mode);
  if (flags & GPU_IMG_FILTER_LOOP) cols = 1;
  else cols = tests_weights(flags) ? GPU_IMG_FILTER_SKIP_ROWS : GPU_IMG_FILTER_X_COLS;

  memset(pass, 0, sizeof(*pass));
  pass->shader = GPU_IMG_SHADER_FILTER_X;
  pass->spec_count = GPU_IMG_SPEC_X_COUNT;
  pass->spec[GPU_IMG_SPEC_MODE] = (uint32_t)mode;
  pass->spec[GPU_IMG_SPEC_FLAGS] = flags;
  pass->spec[GPU_IMG_SPEC_K] = (uint32_t)k;
  pass->spec[GPU_IMG_SPEC_LEFT] = (uint32_t)left;
  pass->spec[GPU_IMG_SPEC_COLS] = (uint32_t)cols;
  if (flags & GPU_IMG_FILTER_MASK) {
    pass->spec[GPU_IMG_SPEC_X_MASK_LO] = mask[0];
    pass->spec[GPU_IMG_SPEC_X_MASK_HI] = mask[1];
  }
  pass_push(pass, height, width, cval);
  pass->groups[0] = group_count(ceil_div(width, cols));
  pass->groups[1] = (uint32_t)height;
}

long gpu_img_correlate_weights(const double *w, long count, uint32_t *out) {
  for (long i = 0; i < count; i++) {
    if (weight_bits(w[i], 1, &out[i]) < 0) return -1;
  }
  return 0;
}

long gpu_img_gaussian_pass(long height, long width, long axis, double sigma, long order,
                           long radius, long mode, double cval, uint32_t max_groups_x,
                           gpu_img_pass *pass, double *scratch, uint32_t *weights) {
  const long n = 2 * radius + 1;
  uint32_t cbits;

  if (axis != 0 && axis != 1) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "axis %ld of a two-dimensional image", axis);
  }
  if (gpu_img_size_check(height, width, max_groups_x) < 0 || filter_mode_check(mode) < 0 ||
      cval_bits(cval, &cbits) < 0 || gpu_img_gaussian_weights(sigma, order, radius, scratch) < 0) {
    return -1;
  }
  for (long i = 0; i < n; i++) {
    if (!isfinite(scratch[i]) || weight_bits(scratch[i], 0, &weights[i]) < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
                           "sigma %g and order %ld give a weight of %g, which does not fit in float32",
                           img_shown(sigma), order, img_shown(scratch[i]));
    }
  }
  /* correlate1d with origin 0: tap k of n reads index i + k - n / 2. */
  if (axis == 0) filter_y_pass(pass, height, width, n, 1, radius, 0, mode, 0, cbits, NULL);
  else filter_x_pass(pass, height, width, n, radius, mode, 0, cbits, NULL);
  return n;
}

long gpu_img_copy_pass(long height, long width, uint32_t max_groups_x, gpu_img_pass *pass,
                       uint32_t *weights) {
  if (gpu_img_size_check(height, width, max_groups_x) < 0) return -1;
  filter_y_pass(pass, height, width, 1, 1, 0, 0, GPU_IMG_MODE_NEAREST, GPU_IMG_FILTER_COPY, 0, NULL);
  weights[0] = bits_of(1.0f);
  return 1;
}

/* ---- correlate and convolve ---- */

long gpu_img_correlate_pass(long height, long width, long kh, long kw, long origin_y,
                            long origin_x, long convolve, long mode, double cval,
                            uint32_t max_groups_x, const uint32_t *weights, gpu_img_pass *pass) {
  const long extent[2] = { kh, kw };
  const long origin[2] = { origin_y, origin_x };
  long left[2];
  uint32_t cbits, flags, mask[2] = { 0, 0 };

  if (gpu_img_size_check(height, width, max_groups_x) < 0 || filter_mode_check(mode) < 0 ||
      cval_bits(cval, &cbits) < 0) {
    return -1;
  }
  for (int a = 0; a < 2; a++) {
    const long k = extent[a];
    long o = origin[a];
    if (k < 1 || k > GPU_IMG_MAX_KERNEL) {
      return gpu_core_fail(GPU_CORE_SHAPE, "a kernel may have 1 to %ld rows and columns, got [%ld, %ld]",
                           GPU_IMG_MAX_KERNEL, kh, kw);
    }
    /* SciPy checks the origin after convolve has changed it. Either way the
     * origins it accepts are those from -(k / 2) to (k - 1) / 2. */
    if (o < -(k / 2) || o > (k - 1) / 2) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
                           "origin %ld is out of range for an axis of %ld weights: it must be %ld to %ld",
                           o, k, -(k / 2), (k - 1) / 2);
    }
    if (convolve) {
      o = -o;
      if (k % 2 == 0) o -= 1;
    }
    left[a] = k / 2 + o;   /* 0 .. k - 1 */
  }
  if ((int64_t)kh * (int64_t)kw > (int64_t)GPU_IMG_MAX_TAPS) {
    return gpu_core_fail(GPU_CORE_SHAPE, "a kernel may have at most %ld weights, got [%ld, %ld]",
                         GPU_IMG_MAX_TAPS, kh, kw);
  }
  flags = GPU_IMG_FILTER_SKIP | (convolve ? GPU_IMG_FILTER_FLIP : 0u);
  /* The weights the shader leaves out, as filter_common.glsl's used() finds
   * them: magnitude above 2^-52 and at most infinity's. */
  if (weights && kh * kw <= GPU_IMG_UNROLL_TAPS) {
    flags |= GPU_IMG_FILTER_MASK;
    for (long i = 0; i < kh * kw; i++) {
      const uint32_t m = weights[i] & 0x7fffffffu;
      if (m > 0x25800000u && m <= 0x7f800000u) mask[i / 32] |= 1u << (i % 32);
    }
  }
  if (kh == 1 && kw > 1) filter_x_pass(pass, height, width, kw, left[1], mode, flags, cbits, mask);
  else filter_y_pass(pass, height, width, kh, kw, left[0], left[1], mode, flags, cbits, mask);
  return 0;
}

/* ---- zoom ---- */

long gpu_img_zoom_extent(long n, double zoom, long *out) {
  double r;
  if (!isfinite(zoom) || zoom < 0.0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "zoom must be a finite number, 0 or more, got %g", img_shown(zoom));
  }
  r = round_half_even((double)n * zoom);
  if (r > (double)INT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "zoom %g makes an axis of %ld pixels %.0f pixels long, more than %ld",
                         img_shown(zoom), n, img_shown(r), (long)INT32_MAX);
  }
  *out = (long)r;
  return 0;
}

/* SciPy's map_coordinate (ni_interpolation.c): a coordinate outside
 * [0, len - 1] mapped by the mode. The types are SciPy's: npy_intp for the
 * integers, double for the coordinate. */
static double map_coordinate(double in, int64_t len, long mode) {
  if (in < 0) {
    switch (mode) {
    case GPU_IMG_MODE_MIRROR:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz2 = 2 * len - 2;
        in = (double)(sz2 * (int64_t)(-in / (double)sz2)) + in;
        in = in <= (double)(1 - len) ? in + (double)sz2 : -in;
      }
      break;
    case GPU_IMG_MODE_REFLECT:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz2 = 2 * len;
        if (in < (double)-sz2) in = (double)(sz2 * (int64_t)(-in / (double)sz2)) + in;
        /* SciPy's -1e-15 check: -in - 1 must not be -1 */
        in = in < (double)-len ? in + (double)sz2 : (in > -1e-15 ? 1e-15 : -in) - 1;
      }
      break;
    case GPU_IMG_MODE_WRAP:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz = len - 1;
        in += (double)(sz * ((int64_t)(-in / (double)sz) + 1));
      }
      break;
    case GPU_IMG_MODE_GRID_WRAP:
      if (len <= 1) {
        in = 0;
      } else {
        in += (double)(len * ((int64_t)((-1 - in) / (double)len) + 1));
      }
      break;
    case GPU_IMG_MODE_NEAREST:
      in = 0;
      break;
    case GPU_IMG_MODE_CONSTANT:
      in = -1;
      break;
    }
  } else if (in > (double)(len - 1)) {
    switch (mode) {
    case GPU_IMG_MODE_MIRROR:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz2 = 2 * len - 2;
        in -= (double)(sz2 * (int64_t)(in / (double)sz2));
        if (in >= (double)len) in = (double)sz2 - in;
      }
      break;
    case GPU_IMG_MODE_REFLECT:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz2 = 2 * len;
        in -= (double)(sz2 * (int64_t)(in / (double)sz2));
        if (in >= (double)len) in = (double)sz2 - in - 1;
      }
      break;
    case GPU_IMG_MODE_WRAP:
      if (len <= 1) {
        in = 0;
      } else {
        int64_t sz = len - 1;
        in -= (double)(sz * (int64_t)(in / (double)sz));
      }
      break;
    case GPU_IMG_MODE_GRID_WRAP:
      if (len <= 1) {
        in = 0;
      } else {
        in -= (double)(len * (int64_t)(in / (double)len));
      }
      break;
    case GPU_IMG_MODE_NEAREST:
      in = (double)(len - 1);
      break;
    case GPU_IMG_MODE_CONSTANT:
      in = -1;
      break;
    }
  }
  return in;
}

long gpu_img_zoom_axis(long in_len, long out_len, long order, long mode, long grid_mode,
                       uint32_t *words) {
  /* The modes with no exact boundary for the spline's taps use mirror
   * (_get_spline_boundary_mode). */
  const long spline_mode =
    (mode == GPU_IMG_MODE_CONSTANT || mode == GPU_IMG_MODE_WRAP) ? GPU_IMG_MODE_MIRROR : mode;
  int64_t num, div;
  double zoom;

  if (order != 0 && order != 1) return gpu_core_fail(GPU_CORE_ARGUMENT, "zoom of order %ld", order);
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_GRID_CONSTANT) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "zoom with mode %ld", mode);
  }
  if (out_len <= 0) return 0;
  if (in_len <= 0 || in_len > INT32_MAX || out_len > INT32_MAX) {
    return gpu_core_fail(GPU_CORE_SHAPE, "no zoom of an axis of %ld pixels to %ld", in_len, out_len);
  }
  /* zoom = numpy.divide(nominator, div, where=div != 0), and 1 elsewhere */
  num = grid_mode ? in_len : in_len - 1;
  div = grid_mode ? out_len : out_len - 1;
  zoom = div != 0 ? (double)num / (double)div : 1.0;

  for (long k = 0; k < out_len; k++) {
    uint32_t *e = words + 4 * k;
    double cc = (double)k;
    if (grid_mode) {
      cc += 0.5;
      cc *= zoom;
      cc -= 0.5;
    } else {
      cc *= zoom;
    }
    if (mode != GPU_IMG_MODE_GRID_CONSTANT && mode != GPU_IMG_MODE_NEAREST) {
      cc = map_coordinate(cc, in_len, mode);
    }
    if (cc > -1.0 || mode == GPU_IMG_MODE_GRID_CONSTANT || mode == GPU_IMG_MODE_NEAREST) {
      const int64_t start = order == 1 ? (int64_t)floor(cc) : (int64_t)floor(cc + 0.5);
      int64_t idx[2];
      double w0 = 1.0, w1 = 0.0;
      for (long h = 0; h <= order; h++) {
        int64_t t = start + h;
        if (start < 0 || start + order >= in_len) {
          if (mode == GPU_IMG_MODE_GRID_CONSTANT) {
            idx[h] = (t < 0 || t >= in_len) ? GPU_IMG_ZOOM_TAP_CVAL : t;
          } else {
            idx[h] = (int64_t)map_coordinate((double)t, in_len, spline_mode);
          }
        } else {
          idx[h] = t;
        }
      }
      if (order == 0) {
        idx[1] = idx[0];
      } else {
        /* get_spline_interpolation_weights: x is the distance past the
         * first tap, and the last weight is 1 minus the others. */
        double x = cc - floor(cc);
        w0 = 1.0 - x;
        w1 = 1.0 - w0;
      }
      e[0] = (uint32_t)(int32_t)idx[0];
      e[1] = (uint32_t)(int32_t)idx[1];
      e[2] = bits_of((float)w0);   /* in [0, 1]: no rounding beyond float32's own */
      e[3] = bits_of((float)w1);
    } else {
      /* constant: beyond the input, the whole output row or column is
       * cval, with no interpolation */
      e[0] = e[1] = (uint32_t)(int32_t)GPU_IMG_ZOOM_TAP_OUTSIDE;
      e[2] = e[3] = 0;
    }
  }
  return 0;
}

long gpu_img_zoom_pass(long in_h, long in_w, long out_h, long out_w, long order, long mode,
                       long grid_mode, double cval, uint32_t max_groups_x, gpu_img_pass *pass,
                       uint32_t *words) {
  const long rows = order == 1 ? GPU_IMG_ZOOM_ORDER1_ROWS : GPU_IMG_ZOOM_Y_ROWS;
  uint32_t cbits;
  if (cval_bits(cval, &cbits) < 0) return -1;
  if (in_h <= 0 || in_w <= 0 || (uint64_t)in_h * (uint64_t)in_w > (uint64_t)INT32_MAX) {
    return gpu_core_fail(GPU_CORE_SHAPE, "no zoom of [%ld, %ld] to [%ld, %ld]", in_h, in_w, out_h, out_w);
  }
  if (gpu_img_size_check(out_h, out_w, max_groups_x) < 0 ||
      gpu_img_zoom_axis(in_h, out_h, order, mode, grid_mode, words) < 0 ||
      gpu_img_zoom_axis(in_w, out_w, order, mode, grid_mode, words + 4 * out_h) < 0) {
    return -1;
  }
  memset(pass, 0, sizeof(*pass));
  pass->shader = GPU_IMG_SHADER_ZOOM;
  pass->spec_count = GPU_IMG_SPEC_ZOOM_COUNT;
  pass->spec[GPU_IMG_SPEC_ORDER] = (uint32_t)order;
  pass->spec[GPU_IMG_SPEC_ZOOM_ROWS] = (uint32_t)rows;
  pass->push[0] = (uint32_t)in_w;
  pass->push[1] = (uint32_t)out_w;
  pass->push[2] = (uint32_t)out_h;
  pass->push[3] = cbits;
  pass->groups[0] = group_count(out_w);
  pass->groups[1] = ceil_div(out_h, rows);
  return 4 * (out_h + out_w);
}
