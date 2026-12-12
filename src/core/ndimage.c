/* ndimage.c -- see gpu_image_core.h. Plain C: no mruby and no GPU here.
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

#include "gpu_image_core.h"
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* ---- Errors ---- */

static long last_kind;
static char last_message[512];

long gpu_img_fail(long kind, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  vsnprintf(last_message, sizeof(last_message), format, ap);
  va_end(ap);
  last_kind = kind;
  return -1;
}

long gpu_img_last_error_kind(void) { return last_kind; }
const char *gpu_img_last_error_message(void) { return last_message; }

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
  *out = 0; /* GCC cannot see that gpu_img_fail() returns -1 */
  if (isfinite(cval) && fabs(cval) > (double)FLT_MAX) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "cval must be a float32 value, got %g", cval);
  }
  *out = bits_of(to_float(cval));
  return 0;
}

static long filter_mode_check(long mode) {
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_CONSTANT) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "mode %ld is not a filter's mode", mode);
  }
  return 0;
}

static long width_check(long width) {
  if (width < 0 || width >= GPU_IMG_MAX_WIDTH) {
    return gpu_img_fail(GPU_IMG_SHAPE, "an image may be at most %ld pixels wide, got %ld",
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

long gpu_img_mode_parse(const char *name, long len, long for_filter) {
  for (long i = 0; i < MODE_NAME_COUNT; i++) {
    const char *m = mode_names[i].name;
    long j = 0;
    if ((long)strlen(m) != len) continue;
    while (j < len && (name[j] == m[j] || (name[j] == '_' && m[j] == '-'))) j++;
    if (j == len) return for_filter ? mode_names[i].filter_mode : mode_names[i].mode;
  }
  return gpu_img_fail(GPU_IMG_ARGUMENT,
                      "unknown mode \"%.*s\" (the modes are reflect, constant, nearest, mirror, "
                      "wrap, grid-mirror, grid-constant and grid-wrap)",
                      (int)(len > 40 ? 40 : len), name);
}

const char *gpu_img_mode_name(long mode) {
  static const char *const names[] = {
    "nearest", "wrap", "reflect", "mirror", "constant", "grid-wrap", "grid-constant"
  };
  return mode >= 0 && mode <= GPU_IMG_MODE_GRID_CONSTANT ? names[mode] : "unknown";
}

/* ---- The grid ---- */

long gpu_img_grid(long height, long width, uint32_t max_groups_x, uint32_t groups[2]) {
  uint64_t gx;
  if (height <= 0 || width <= 0) {
    return gpu_img_fail(GPU_IMG_SHAPE, "no dispatch for an empty image [%ld, %ld]", height, width);
  }
  if ((uint64_t)height * (uint64_t)width > (uint64_t)INT32_MAX) {
    return gpu_img_fail(GPU_IMG_SHAPE, "an image may have at most %ld pixels, got [%ld, %ld]",
                        (long)INT32_MAX, height, width);
  }
  if (height > GPU_IMG_MAX_HEIGHT) {
    return gpu_img_fail(GPU_IMG_SHAPE, "an image may have at most %ld rows, got [%ld, %ld]",
                        GPU_IMG_MAX_HEIGHT, height, width);
  }
  if (width_check(width) < 0) return -1;
  gx = ((uint64_t)width + GPU_IMG_GROUP_WIDTH - 1) / GPU_IMG_GROUP_WIDTH;
  if (gx > max_groups_x) {
    return gpu_img_fail(GPU_IMG_SHAPE,
                        "an image may be at most %llu pixels wide on this device, got [%ld, %ld]",
                        (unsigned long long)max_groups_x * GPU_IMG_GROUP_WIDTH, height, width);
  }
  groups[0] = (uint32_t)gx;
  groups[1] = (uint32_t)height;
  return 0;
}

/* ---- gaussian_filter ---- */

long gpu_img_gaussian_axis(double sigma, long order, double truncate, long radius,
                           long *radius_out) {
  double lw;
  if (!isfinite(sigma) || sigma < 0.0) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "sigma must be a finite number, 0 or more, got %g", sigma);
  }
  if (order < 0 || order > GPU_IMG_MAX_ORDER) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "order must be 0 to %ld, got %ld", GPU_IMG_MAX_ORDER, order);
  }
  if (!isfinite(truncate)) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "truncate must be a finite number, got %g", truncate);
  }
  if (radius < -1 || radius > GPU_IMG_MAX_RADIUS) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "radius must be 0 to %ld, got %ld", GPU_IMG_MAX_RADIUS, radius);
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
    return gpu_img_fail(GPU_IMG_ARGUMENT,
                        "truncate * sigma gives a radius of %.0f, more than %ld; give radius: instead",
                        floor(lw), GPU_IMG_MAX_RADIUS);
  }
  if (lw <= -1.0) {
    return gpu_img_fail(GPU_IMG_ARGUMENT,
                        "the radius must be 0 or more, and int(truncate * sigma + 0.5) is %.0f", ceil(lw));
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
    return gpu_img_fail(GPU_IMG_ARGUMENT, "no Gaussian of sigma %g, order %ld and radius %ld",
                        sigma, order, radius);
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
    return gpu_img_fail(GPU_IMG_ARGUMENT, "the weight %g does not fit in float32", w);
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

/* The words of the filter's push constants. */
static void filter_pc(gpu_img_filter *pc, long width, long kh, long kw, long left_y,
                      long left_x, uint32_t flags, uint32_t cval) {
  pc->width_flags = (uint32_t)width | flags << 24;
  pc->kernel = (uint32_t)kh | (uint32_t)kw << 16;
  pc->left = (uint32_t)left_y | (uint32_t)left_x << 16;
  pc->cval = cval;
}

long gpu_img_correlate_weights(const double *w, long count, uint32_t *out) {
  for (long i = 0; i < count; i++) {
    if (weight_bits(w[i], 1, &out[i]) < 0) return -1;
  }
  return 0;
}

long gpu_img_gaussian_pass(long width, long axis, double sigma, long order, long radius,
                           long mode, double cval, gpu_img_filter *pc, double *scratch,
                           uint32_t *weights) {
  const long n = 2 * radius + 1;
  uint32_t cbits;

  if (axis != 0 && axis != 1) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "axis %ld of a two-dimensional image", axis);
  }
  if (width_check(width) < 0 || filter_mode_check(mode) < 0 || cval_bits(cval, &cbits) < 0 ||
      gpu_img_gaussian_weights(sigma, order, radius, scratch) < 0) {
    return -1;
  }
  for (long i = 0; i < n; i++) {
    if (!isfinite(scratch[i]) || weight_bits(scratch[i], 0, &weights[i]) < 0) {
      return gpu_img_fail(GPU_IMG_ARGUMENT,
                          "sigma %g and order %ld give a weight of %g, which does not fit in float32",
                          sigma, order, scratch[i]);
    }
  }
  /* correlate1d with origin 0: tap k of n reads index i + k - n / 2. */
  if (axis == 0) filter_pc(pc, width, n, 1, radius, 0, (uint32_t)mode, cbits);
  else filter_pc(pc, width, 1, n, 0, radius, (uint32_t)mode, cbits);
  return n;
}

long gpu_img_copy_pass(long width, gpu_img_filter *pc, uint32_t *weights) {
  if (width_check(width) < 0) return -1;
  filter_pc(pc, width, 1, 1, 0, 0, GPU_IMG_MODE_NEAREST | GPU_IMG_FILTER_COPY, 0);
  weights[0] = bits_of(1.0f);
  return 1;
}

/* ---- correlate and convolve ---- */

long gpu_img_correlate_pass(long width, long kh, long kw, long origin_y, long origin_x,
                            long convolve, long mode, double cval, gpu_img_filter *pc) {
  const long extent[2] = { kh, kw };
  const long origin[2] = { origin_y, origin_x };
  long left[2];
  uint32_t cbits, flags;

  if (width_check(width) < 0 || filter_mode_check(mode) < 0 || cval_bits(cval, &cbits) < 0) return -1;
  for (int a = 0; a < 2; a++) {
    const long k = extent[a];
    long o = origin[a];
    if (k < 1 || k > GPU_IMG_MAX_KERNEL) {
      return gpu_img_fail(GPU_IMG_SHAPE, "a kernel may have 1 to %ld rows and columns, got [%ld, %ld]",
                          GPU_IMG_MAX_KERNEL, kh, kw);
    }
    /* SciPy checks the origin after convolve has changed it. Either way the
     * origins it accepts are those from -(k / 2) to (k - 1) / 2. */
    if (o < -(k / 2) || o > (k - 1) / 2) {
      return gpu_img_fail(GPU_IMG_ARGUMENT,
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
    return gpu_img_fail(GPU_IMG_SHAPE, "a kernel may have at most %ld weights, got [%ld, %ld]",
                        GPU_IMG_MAX_TAPS, kh, kw);
  }
  flags = (uint32_t)mode | GPU_IMG_FILTER_SKIP | (convolve ? GPU_IMG_FILTER_FLIP : 0u);
  filter_pc(pc, width, kh, kw, left[0], left[1], flags, cbits);
  return 0;
}

/* ---- zoom ---- */

long gpu_img_zoom_extent(long n, double zoom, long *out) {
  double r;
  if (!isfinite(zoom) || zoom < 0.0) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "zoom must be a finite number, 0 or more, got %g", zoom);
  }
  r = round_half_even((double)n * zoom);
  if (r > (double)INT32_MAX) {
    return gpu_img_fail(GPU_IMG_ARGUMENT,
                        "zoom %g makes an axis of %ld pixels %.0f pixels long, more than %ld",
                        zoom, n, r, (long)INT32_MAX);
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

  if (order != 0 && order != 1) return gpu_img_fail(GPU_IMG_ARGUMENT, "zoom of order %ld", order);
  if (mode < GPU_IMG_MODE_NEAREST || mode > GPU_IMG_MODE_GRID_CONSTANT) {
    return gpu_img_fail(GPU_IMG_ARGUMENT, "zoom with mode %ld", mode);
  }
  if (out_len <= 0) return 0;
  if (in_len <= 0 || in_len > INT32_MAX || out_len > INT32_MAX) {
    return gpu_img_fail(GPU_IMG_SHAPE, "no zoom of an axis of %ld pixels to %ld", in_len, out_len);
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

long gpu_img_zoom_table(long in_h, long in_w, long out_h, long out_w, long order, long mode,
                        long grid_mode, double cval, uint32_t *words) {
  uint32_t cbits;
  if (cval_bits(cval, &cbits) < 0) return -1;
  if (in_h < 0 || in_w < 0 || out_h < 0 || out_w < 0 ||
      in_w > INT32_MAX || out_w > INT32_MAX || out_h > INT32_MAX) {
    return gpu_img_fail(GPU_IMG_SHAPE, "no zoom of [%ld, %ld] to [%ld, %ld]", in_h, in_w, out_h, out_w);
  }
  memset(words, 0, GPU_IMG_ZOOM_ROWS * sizeof(uint32_t));
  words[GPU_IMG_ZOOM_IN_WIDTH] = (uint32_t)in_w;
  words[GPU_IMG_ZOOM_OUT_WIDTH] = (uint32_t)out_w;
  words[GPU_IMG_ZOOM_OUT_HEIGHT] = (uint32_t)out_h;
  words[GPU_IMG_ZOOM_ORDER] = (uint32_t)order;
  words[GPU_IMG_ZOOM_CVAL] = cbits;
  if (gpu_img_zoom_axis(in_h, out_h, order, mode, grid_mode, words + GPU_IMG_ZOOM_ROWS) < 0 ||
      gpu_img_zoom_axis(in_w, out_w, order, mode, grid_mode, words + GPU_IMG_ZOOM_ROWS + 4 * out_h) < 0) {
    return -1;
  }
  return GPU_IMG_ZOOM_ROWS + 4 * (out_h + out_w);
}
