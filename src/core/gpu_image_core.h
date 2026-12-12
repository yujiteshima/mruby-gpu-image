/* gpu_image_core.h -- the core of mruby-gpu-image: plain C.
 *
 * This header and the C files next to it include no mruby header and no
 * Vulkan header (mruby-gpu-runtime's docs/spinel.md, "Rules for a core"):
 * they take and return plain C types and arrays, and report a failure as a
 * value, with the reason in one record that the caller reads
 * (gpu_img_last_error_kind and gpu_img_last_error_message). The binding for
 * mruby (src/ndimage.c) turns that record into an exception.
 *
 * What is here today is the part of gaussian_filter, zoom, correlate and
 * convolve that decides what the GPU computes: SciPy's arguments and their
 * checks, the Gaussian weights, zoom's output shape and the source pixels
 * and weights of each output row and column, and where a kernel sits. The
 * dispatches themselves are recorded by src/ndimage.c through
 * mruby-gpu-runtime's C API 0.1, which takes an mrb_state; they move here
 * when the runtime has a core API of its own (mruby-gpu-runtime#26).
 *
 * The functions follow SciPy 1.13 (scipy/ndimage/_filters.py,
 * _interpolation.py, src/ni_filters.c, ni_interpolation.c and ni_support.c),
 * and repeat its arithmetic in double precision. None of them allocates.
 */
#ifndef GPU_IMAGE_CORE_H
#define GPU_IMAGE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Errors ----
 *
 * A function that can fail returns -1 and records why. The record holds
 * from that failure until the next one. The values of the kinds are those
 * of gpu_core_error_kind in mruby-gpu-runtime's docs/spinel.md, so that the
 * record can become the runtime's without a change of meaning. */
typedef enum gpu_img_error_kind {
  GPU_IMG_OK       = 0,
  GPU_IMG_SHAPE    = 6,   /* GPU::ShapeError */
  GPU_IMG_ARGUMENT = 7    /* ArgumentError */
} gpu_img_error_kind;

/* Record a failure of `kind` with a printf-style message, and return -1. */
long gpu_img_fail(long kind, const char *format, ...)
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((format(printf, 2, 3)))
#endif
  ;
long        gpu_img_last_error_kind(void);
const char *gpu_img_last_error_message(void);

/* ---- Boundary modes ----
 *
 * How a filter reads past the edge of the image, and how zoom maps a
 * coordinate that falls outside it. The values are SciPy's NI_ExtendMode.
 *
 *   nearest        a a a a | a b c d | d d d d
 *   wrap           a b c d | a b c d | a b c d   (zoom: see below)
 *   reflect        d c b a | a b c d | d c b a   also called grid-mirror
 *   mirror           d c b | a b c d | c b a
 *   constant       k k k k | a b c d | k k k k   k is cval
 *   grid-wrap      zoom only; a filter's grid-wrap is wrap
 *   grid-constant  zoom only; a filter's grid-constant is constant
 *
 * For zoom, SciPy's wrap has a period of n - 1 pixels instead of n, and its
 * constant gives cval for a coordinate beyond the first or the last pixel,
 * without interpolating; grid-wrap and grid-constant are the plain ones. */
typedef enum gpu_img_mode {
  GPU_IMG_MODE_NEAREST       = 0,
  GPU_IMG_MODE_WRAP          = 1,
  GPU_IMG_MODE_REFLECT       = 2,
  GPU_IMG_MODE_MIRROR        = 3,
  GPU_IMG_MODE_CONSTANT      = 4,
  GPU_IMG_MODE_GRID_WRAP     = 5,
  GPU_IMG_MODE_GRID_CONSTANT = 6
} gpu_img_mode;

/* The mode named `name` (`len` bytes, not necessarily NUL-terminated):
 * SciPy's names, and the same with '_' for '-' ("grid_wrap"). With
 * `for_filter` not 0, grid-wrap is wrap and grid-constant is constant, as
 * SciPy's filters have it. Returns the mode, or -1 with an ArgumentError
 * recorded. */
long gpu_img_mode_parse(const char *name, long len, long for_filter);

/* SciPy's name of a mode, for messages ("unknown" for another value). */
const char *gpu_img_mode_name(long mode);

/* ---- The grid of a dispatch ----
 *
 * The shaders make one output pixel per invocation, in workgroups of
 * GPU_IMG_GROUP_WIDTH x 1, and a dispatch has ceil(width / 64) x height
 * groups. Vulkan lets every device have at least 65535 groups in y, so the
 * height may be at most that; the width may be at most `max_groups_x` (the
 * device's limit in x) times 64, and less than GPU_IMG_MAX_WIDTH. */
#define GPU_IMG_GROUP_WIDTH 64u
#define GPU_IMG_MAX_HEIGHT 65535L
#define GPU_IMG_MAX_WIDTH 16777216L   /* 2^24: the filter's push constants keep the width in 24 bits */

/* Fill groups[0..1] for an output of `height` x `width` pixels, which is not
 * empty. Returns 0, or -1 with a ShapeError recorded. */
long gpu_img_grid(long height, long width, uint32_t max_groups_x, uint32_t groups[2]);

/* ---- shader/correlate.comp ----
 *
 * One dispatch makes output pixel (y, x) the sum, over the taps (ky, kx) of
 * a kernel of kh x kw weights, of weight (ky, kx) times input pixel
 * (y + ky - left_y, x + kx - left_x), which the mode gives past the edges.
 * The weights are a buffer of kh * kw float32 values in row-major order.
 * The dispatch's push constants are these 16 bytes; the image's height is
 * the dispatch's height in groups (gl_NumWorkGroups.y). */
typedef struct gpu_img_filter {
  uint32_t width_flags;   /* the image's width | flags << 24 */
  uint32_t kernel;        /* kh | kw << 16 */
  uint32_t left;          /* left_y | left_x << 16 */
  uint32_t cval;          /* float32 bits */
} gpu_img_filter;

/* The flags: the mode, and */
#define GPU_IMG_FILTER_SKIP 8u    /* leave out the taps whose weight's magnitude is
                                   * 2^-52 (DBL_EPSILON) or less, or NaN, as SciPy's
                                   * correlate and convolve do */
#define GPU_IMG_FILTER_FLIP 16u   /* take the weights in reverse order: convolve */
#define GPU_IMG_FILTER_COPY 32u   /* copy the input */

/* The largest extent of a kernel, and the most weights it may have: each
 * pixel reads them all, so a kernel of millions of weights is a mistake. */
#define GPU_IMG_MAX_KERNEL 65535L
#define GPU_IMG_MAX_TAPS 16777216L

/* ---- gaussian_filter ---- */

/* The largest radius of one pass: 2 * 32767 + 1 taps. */
#define GPU_IMG_MAX_RADIUS 32767L
/* The highest order of derivative. */
#define GPU_IMG_MAX_ORDER 32L

/* Check one axis of gaussian_filter, and find its radius.
 *
 * `sigma` is the standard deviation in pixels, `order` the derivative (0 is
 * the Gaussian itself), and the radius is `radius` when it is 0 or more,
 * else int(truncate * sigma + 0.5), as in SciPy. Returns 1 when the axis is
 * filtered, with the radius in `*radius_out`; 0 when SciPy leaves the axis
 * as it is, because sigma is 1e-15 or less; -1 with an ArgumentError
 * recorded for a sigma that is negative or not finite, an order outside 0 to
 * GPU_IMG_MAX_ORDER, a truncate that is not finite, or a radius outside 0 to
 * GPU_IMG_MAX_RADIUS. `radius` is -1 when it was not given. */
long gpu_img_gaussian_axis(double sigma, long order, double truncate, long radius,
                           long *radius_out);

/* The 2 * radius + 1 weights of one pass, in the order a correlation takes
 * them: SciPy's _gaussian_kernel1d(sigma, order, radius)[::-1]. `out` has
 * room for them. Returns 0, or -1 with an ArgumentError recorded. */
long gpu_img_gaussian_weights(double sigma, long order, long radius, double *out);

/* The push constants and the weights (float32 bits) of one pass of
 * gaussian_filter along `axis` (0: down the columns, 1: along the rows) of
 * an image `width` pixels wide, with a filter's `mode`. `scratch` and
 * `weights` have room for 2 * radius + 1 values each. Returns the number of
 * weights, or -1 with an ArgumentError recorded, also when a weight does not
 * fit in float32. */
long gpu_img_gaussian_pass(long width, long axis, double sigma, long order, long radius,
                           long mode, double cval, gpu_img_filter *pc, double *scratch,
                           uint32_t *weights);

/* The push constants and the one weight of a dispatch that copies an image
 * `width` pixels wide: what gaussian_filter does when no axis is filtered.
 * Returns 1. */
long gpu_img_copy_pass(long width, gpu_img_filter *pc, uint32_t *weights);

/* ---- correlate and convolve ---- */

/* The push constants of correlate (`convolve` 0) or convolve (1) of an image
 * `width` pixels wide with a kernel of kh x kw weights, the origins of the
 * two axes, and a filter's `mode`. As in SciPy, an origin must be between
 * -(k / 2) and (k - 1) / 2 for a kernel of extent k, and convolve flips the
 * kernel in both axes, negates the origins and moves the origin of an axis
 * of even extent one more pixel. Returns 0, or -1 with an ArgumentError
 * (origin, cval) or a ShapeError (extents) recorded. */
long gpu_img_correlate_pass(long width, long kh, long kw, long origin_y, long origin_x,
                            long convolve, long mode, double cval, gpu_img_filter *pc);

/* `count` weights, given as double, as the float32 bits the shader reads
 * with GPU_IMG_FILTER_SKIP: a weight SciPy leaves out (|w| <= DBL_EPSILON,
 * or NaN) becomes 0, and one it keeps stays above DBL_EPSILON. Returns 0, or
 * -1 with an ArgumentError recorded for a finite weight that no float32
 * holds. */
long gpu_img_correlate_weights(const double *w, long count, uint32_t *out);

/* ---- zoom ---- */

/* The extent of an axis of `n` pixels zoomed by `zoom`: round(n * zoom),
 * with ties to even, as Python's round. Returns 0 with the extent in
 * `*out`, or -1 with an ArgumentError recorded for a zoom that is negative
 * or not finite, or an extent above INT32_MAX. */
long gpu_img_zoom_extent(long n, double zoom, long *out);

/* What shader/zoom.comp reads: a header, then four words for each output
 * row and then for each output column: the two source indices along that
 * axis, and their two weights as float32 bits. With order 0 only the first
 * index is read. */
enum {
  GPU_IMG_ZOOM_IN_WIDTH = 0,   /* the input's width */
  GPU_IMG_ZOOM_OUT_WIDTH,
  GPU_IMG_ZOOM_OUT_HEIGHT,
  GPU_IMG_ZOOM_ORDER,          /* 0 or 1 */
  GPU_IMG_ZOOM_CVAL,           /* float32 bits */
  GPU_IMG_ZOOM_ROWS = 8        /* the first row's four words; words 5 to 7 are 0 */
};
/* An index can also be: */
#define GPU_IMG_ZOOM_TAP_CVAL    (-1)   /* this tap reads cval (grid-constant) */
#define GPU_IMG_ZOOM_TAP_OUTSIDE (-2)   /* the whole row or column is cval (constant) */

/* The four words of each of the `out_len` output indices of one axis of
 * `in_len` input pixels, into `words` (4 * out_len of them), the way SciPy's
 * NI_ZoomShift works them out in double precision: the coordinate
 * k * (in_len - 1) / (out_len - 1), or (k + 0.5) * in_len / out_len - 0.5
 * with grid_mode, mapped by the mode, and the indices and weights of the
 * spline of `order` (0 or 1) there. Returns 0, or -1 with an error
 * recorded. */
long gpu_img_zoom_axis(long in_len, long out_len, long order, long mode, long grid_mode,
                       uint32_t *words);

/* The whole buffer for zoom.comp: the header, then the rows' and the
 * columns' words. `words` has room for GPU_IMG_ZOOM_ROWS + 4 * (out_h +
 * out_w). Returns the number of words written, or -1 with an error
 * recorded. */
long gpu_img_zoom_table(long in_h, long in_w, long out_h, long out_w, long order, long mode,
                        long grid_mode, double cval, uint32_t *words);

#ifdef __cplusplus
}
#endif

#endif
