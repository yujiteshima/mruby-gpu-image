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
 * and weights of each output row and column, where a kernel sits, and which
 * shader each dispatch runs, specialized how. The dispatches themselves are
 * recorded by src/ndimage.c through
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

/* ---- Passes ----
 *
 * A pass is one dispatch of one of the shaders below, as the core plans it:
 * the shader, the values of its specialization constants, its 16 bytes of
 * push constants and its grid. The binding makes one pipeline for each
 * shader and set of values, from a copy of the shader's SPIR-V with those
 * values written in (gpu_img_spirv_specialize), and records the dispatch.
 *
 * The values are constants of the compiled code, so that it holds no test
 * of the mode, the flags or the kernel's extents. On V3D, the Raspberry Pi
 * 5's GPU, a shader that tested them for each pixel took 20 ns for each tap
 * of a pixel's kernel (README.md, "Design").
 *
 *  - shader/filter_y.comp makes output pixel (y, x) the sum, over the taps
 *    (ky, kx) of a kernel of KH x KW weights, of weight (ky, kx) times input
 *    pixel (y + ky - LEFT_Y, x + kx - LEFT_X), which the mode gives past the
 *    edges. Each invocation makes ROWS pixels of a column, one below the
 *    other. It also copies an image (GPU_IMG_FILTER_COPY).
 *  - shader/filter_x.comp does the same for a kernel of one row, K weights
 *    with tap k reading pixel (y, x + k - LEFT); each invocation makes COLS
 *    pixels of a row, side by side.
 *  - shader/zoom.comp makes each output pixel from the table of
 *    gpu_img_zoom_pass; each invocation makes ROWS pixels of a column.
 *
 * The weights of a filter are a buffer of float32 values in the kernel's
 * row-major order. */
typedef enum gpu_img_shader {
  GPU_IMG_SHADER_FILTER_Y = 0,
  GPU_IMG_SHADER_FILTER_X = 1,
  GPU_IMG_SHADER_ZOOM     = 2
} gpu_img_shader;

#define GPU_IMG_MAX_SPEC 9

typedef struct gpu_img_pass {
  uint32_t shader;                   /* gpu_img_shader */
  uint32_t spec_count;               /* the constants with constant_id 0 .. spec_count - 1 */
  uint32_t spec[GPU_IMG_MAX_SPEC];
  uint32_t push[4];                  /* filters: width, height, cval's float32 bits, 0;
                                      * zoom: the input's width, the output's width and
                                      * height, cval's float32 bits */
  uint32_t groups[2];                /* workgroups of 64 x 1 in x and y */
} gpu_img_pass;

/* The specialization constants (their constant_id). filter_y: */
enum {
  GPU_IMG_SPEC_MODE   = 0,   /* the mode, 0 to 4 (filter_x too) */
  GPU_IMG_SPEC_FLAGS  = 1,   /* GPU_IMG_FILTER_* (filter_x too) */
  GPU_IMG_SPEC_KH     = 2,
  GPU_IMG_SPEC_KW     = 3,
  GPU_IMG_SPEC_LEFT_Y = 4,
  GPU_IMG_SPEC_LEFT_X = 5,
  GPU_IMG_SPEC_ROWS   = 6,
  GPU_IMG_SPEC_Y_MASK_LO = 7,   /* with GPU_IMG_FILTER_MASK: bit i of the 64 is set */
  GPU_IMG_SPEC_Y_MASK_HI = 8,   /* when weight i is in the sum */
  GPU_IMG_SPEC_Y_COUNT
};
/* filter_x: MODE and FLAGS as above, then */
enum {
  GPU_IMG_SPEC_K    = 2,
  GPU_IMG_SPEC_LEFT = 3,
  GPU_IMG_SPEC_COLS = 4,
  GPU_IMG_SPEC_X_MASK_LO = 5,
  GPU_IMG_SPEC_X_MASK_HI = 6,
  GPU_IMG_SPEC_X_COUNT
};
/* zoom: */
enum {
  GPU_IMG_SPEC_ORDER     = 0,   /* 0 or 1 */
  GPU_IMG_SPEC_ZOOM_ROWS = 1,
  GPU_IMG_SPEC_ZOOM_COUNT
};

/* The flags of a filter: */
#define GPU_IMG_FILTER_SKIP      1u    /* leave out the taps whose weight's magnitude is
                                        * 2^-52 (DBL_EPSILON) or less, or NaN, as SciPy's
                                        * correlate and convolve do */
#define GPU_IMG_FILTER_FLIP      2u    /* take the weights in reverse order: convolve */
#define GPU_IMG_FILTER_COPY      4u    /* copy the input (filter_y) */
#define GPU_IMG_FILTER_GENERAL_Y 8u    /* a tap reaches more than one period past the top
                                        * or the bottom, so a row's index needs a division */
#define GPU_IMG_FILTER_GENERAL_X 16u   /* the same for the columns */
#define GPU_IMG_FILTER_LOOP      32u   /* the taps are a loop of 8 unrolled taps, and an
                                        * invocation makes one pixel (see below) */
#define GPU_IMG_FILTER_MASK      64u   /* with SKIP: the spec constants MASK_LO and MASK_HI
                                        * give the weights left out, so that the shader
                                        * need not test them */

/* The most weights of a kernel whose taps the shader unrolls all. */
#define GPU_IMG_UNROLL_TAPS 64L

/* The taps that LOOP unrolls at a time: CHUNK in filter_common.glsl. */
#define GPU_IMG_LOOP_CHUNK 8L

/* A pass is LOOP, rather than unrolled, when its kernel has more than
 * GPU_IMG_UNROLL_TAPS weights, or when unrolled it would need more
 * registers than 4 threads of V3D have: a kernel larger than the image
 * (GENERAL), and mode constant with GPU_IMG_LOOP_CHUNK taps or more in one
 * row or one column, unless GPU_IMG_CONSTANT_LOOP is 0. V3D's compiler
 * rolls up the loops of a shader that does not fit, and then each tap
 * waits for its read (README.md, "Design"). A kernel of more rows and
 * columns stays unrolled in mode constant: in a loop, each tap divides to
 * find its row and column. So does a kernel whose weights the shader must
 * test (SKIP without MASK: a GPU::SFloat kernel), with fewer pixels an
 * invocation: as a loop, the 8 taps of a chunk of a kernel of more than one
 * column did not fit either. */
#ifndef GPU_IMG_CONSTANT_LOOP
#define GPU_IMG_CONSTANT_LOOP 1
#endif

/* How many pixels an invocation makes, 1 to 8: filter_y with a kernel of
 * one column, and with one of more columns and at most 9 weights (one
 * pixel with more); filter_x; a pass of one row or one column whose
 * weights the shader tests (SKIP_ROWS; with more columns, one pixel);
 * zoom; the copy. LOOP makes one. A build may set other values
 * (-DGPU_IMG_FILTER_Y_ROWS=8) to measure them. */
#ifndef GPU_IMG_FILTER_Y_ROWS
#define GPU_IMG_FILTER_Y_ROWS 4L
#endif
#ifndef GPU_IMG_FILTER_2D_ROWS
#define GPU_IMG_FILTER_2D_ROWS 2L
#endif
#ifndef GPU_IMG_FILTER_SKIP_ROWS
#define GPU_IMG_FILTER_SKIP_ROWS 2L
#endif
#ifndef GPU_IMG_FILTER_X_COLS
#define GPU_IMG_FILTER_X_COLS 4L
#endif
#ifndef GPU_IMG_ZOOM_Y_ROWS
#define GPU_IMG_ZOOM_Y_ROWS 4L
#endif
#ifndef GPU_IMG_COPY_ROWS
#define GPU_IMG_COPY_ROWS 8L
#endif

/* Write `count` values into the specialization constants with constant_id 0
 * to count - 1 of the SPIR-V module `words` (`size` words), as their default
 * values: what a specialization gives the driver, for an API that takes
 * none. Each must be a 32-bit integer (OpSpecConstant). Returns 0, or -1
 * with an ArgumentError recorded. */
long gpu_img_spirv_specialize(uint32_t *words, size_t size, const uint32_t *values, uint32_t count);

/* ---- The limits of an image ----
 *
 * Vulkan lets every device have at least 65535 workgroups in y, so the
 * height may be at most that; the width may be at most `max_groups_x` (the
 * device's limit in x) times 64, and less than GPU_IMG_MAX_WIDTH. */
#define GPU_IMG_GROUP_WIDTH 64u
#define GPU_IMG_MAX_HEIGHT 65535L
#define GPU_IMG_MAX_WIDTH 16777216L

/* Check that a dispatch can make an output of `height` x `width` pixels, which
 * is not empty. Returns 0, or -1 with a ShapeError recorded. */
long gpu_img_size_check(long height, long width, uint32_t max_groups_x);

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

/* The pass and the weights (float32 bits) of gaussian_filter along `axis`
 * (0: down the columns, 1: along the rows) of an image of `height` x
 * `width` pixels, with a filter's `mode`. `scratch` and `weights` have room
 * for 2 * radius + 1 values each. Returns the number of weights, or -1 with
 * an error recorded, also when a weight does not fit in float32. */
long gpu_img_gaussian_pass(long height, long width, long axis, double sigma, long order,
                           long radius, long mode, double cval, uint32_t max_groups_x,
                           gpu_img_pass *pass, double *scratch, uint32_t *weights);

/* The pass that copies an image of `height` x `width` pixels, what
 * gaussian_filter does when no axis is filtered, and its one weight (the
 * shader binds a weights buffer either way). Returns 1, or -1 with an error
 * recorded. */
long gpu_img_copy_pass(long height, long width, uint32_t max_groups_x, gpu_img_pass *pass,
                       uint32_t *weights);

/* ---- correlate and convolve ---- */

/* The pass of correlate (`convolve` 0) or convolve (1) of an image of
 * `height` x `width` pixels with a kernel of kh x kw weights, the origins of
 * the two axes, and a filter's `mode`. As in SciPy, an origin must be
 * between -(k / 2) and (k - 1) / 2 for a kernel of extent k, and convolve
 * flips the kernel in both axes, negates the origins and moves the origin of
 * an axis of even extent one more pixel. `weights` are the kernel's float32
 * bits from gpu_img_correlate_weights, for the pass to leave out the taps
 * of the weights left out (GPU_IMG_FILTER_MASK); NULL when the host does not
 * have them (a GPU::SFloat kernel), and the shader tests each weight. Returns
 * 0, or -1 with an ArgumentError (origin, cval) or a ShapeError (extents,
 * the image) recorded. With a 1 x 1 image it checks the kernel and the
 * arguments alone. */
long gpu_img_correlate_pass(long height, long width, long kh, long kw, long origin_y,
                            long origin_x, long convolve, long mode, double cval,
                            uint32_t max_groups_x, const uint32_t *weights, gpu_img_pass *pass);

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

/* An index of the table can also be: */
#define GPU_IMG_ZOOM_TAP_CVAL    (-1)   /* this tap reads cval (grid-constant) */
#define GPU_IMG_ZOOM_TAP_OUTSIDE (-2)   /* the whole row or column is cval (constant) */

/* The four words of each of the `out_len` output indices of one axis of
 * `in_len` input pixels, into `words` (4 * out_len of them), the way SciPy's
 * NI_ZoomShift works them out in double precision: the coordinate
 * k * (in_len - 1) / (out_len - 1), or (k + 0.5) * in_len / out_len - 0.5
 * with grid_mode, mapped by the mode, and the indices and weights of the
 * spline of `order` (0 or 1) there. The words are the two source indices
 * and their two weights as float32 bits; with order 0 only the first index
 * is read. Returns 0, or -1 with an error recorded. */
long gpu_img_zoom_axis(long in_len, long out_len, long order, long mode, long grid_mode,
                       uint32_t *words);

/* The pass of zoom from in_h x in_w pixels to out_h x out_w (not empty), and
 * its table: the words of the output rows, then those of the output
 * columns. `words` has room for 4 * (out_h + out_w). Returns the number of
 * words, or -1 with an error recorded. */
long gpu_img_zoom_pass(long in_h, long in_w, long out_h, long out_w, long order, long mode,
                       long grid_mode, double cval, uint32_t max_groups_x, gpu_img_pass *pass,
                       uint32_t *words);

#ifdef __cplusplus
}
#endif

#endif
