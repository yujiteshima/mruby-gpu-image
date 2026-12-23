/* gpu_image_core.h -- the core of mruby-gpu-image: images on the runtime's
 * core, in plain C.
 *
 * Both forms of image are built on it (mruby-gpu-runtime's docs/spinel.md,
 * section 6): the binding for mruby (the C files in src/) and the binding for
 * Spinel. The core includes no mruby header, no Spinel header and no Vulkan
 * header, and it never raises. It follows the conventions of the runtime's
 * gpu_core.h:
 *
 *  - An image is a gpu_core_buffer of the runtime's core, and its dtype and
 *    its shape are the buffer's: float32 of [height, width] for the colormap,
 *    gaussian_filter, correlate, convolve and zoom; uint8 of [height, width]
 *    or [height, width, 3] for PNG. A complex array of mruby-gpu-narray is a
 *    float32 buffer with GPU_IMG_TAG_COMPLEX in its tag, and none of these
 *    takes one.
 *  - A function that makes an image returns a new buffer, which the caller
 *    owns, or NULL. Another returns 0 or a count, or -1. The reason for a
 *    failure is in the runtime's last-error record
 *    (gpu_core_last_error_kind(), _message()), and the binding raises what it
 *    stands for. The messages are the ones mruby-gpu-image has always raised.
 *  - Arguments and results are integers, doubles, C strings, plain pointers
 *    and handles, so that Spinel's ffi_func can call every function in the
 *    first part of this header. Two values, one for each axis, are an array
 *    of two, the first for axis 0 (the rows).
 *  - A function that makes a buffer may start a collection (the runtime's
 *    collect hook) before it returns. A buffer the caller passes in must stay
 *    reachable until the call returns: an object that holds one is kept in a
 *    local variable, in `self` or in an argument.
 *  - The pipelines, and the buffers kept from one call to the next (the
 *    colormap's tables, the weights, gaussian_filter's intermediate image),
 *    belong to the one device of the process. They are made the first time
 *    a call needs them, and gpu_img_shutdown() gives them back.
 *  - Host code that computes in floating point does not contract (no fused
 *    multiply-add), so that it gives the same bits in every build.
 *  - Everything runs on one thread.
 *
 * A binding calls the checks below in the order in which it reads its
 * arguments, so that a call with two mistakes raises for the same one in
 * both forms. What a binding does on its own: reading Ruby values (a Symbol
 * or a String for a name, Integers and Floats, keywords, one value or an
 * Array of two for the two axes, nested Arrays of weights), the TypeError
 * that names the class of a wrong argument, the class of the result, and
 * the String of a PNG. A message that prints a Float is the binding's too,
 * so that the number reads as its Ruby prints a Float: a finite float32
 * limit of the colormap, and vmin not above vmax. The core checks those as
 * well, with messages of its own, for a caller in C.
 *
 * This file includes "gpu_core.h", a copy of the runtime's
 * src/core/gpu_core.h kept next to it, because spin gives a package's C no
 * path to another package's headers. CI fails when the copy differs from
 * the runtime's, and gpu_img_check_core() fails when the runtime it runs
 * with has another API.
 *
 * The second part of this header, from "Boundary modes" on, is how the core
 * plans the passes of gaussian_filter, correlate, convolve and zoom: what
 * the shaders compute, with which constants. The bindings do not call it.
 */
#ifndef GPU_IMAGE_CORE_H
#define GPU_IMAGE_CORE_H

#include <stddef.h>
#include <stdint.h>
#include "gpu_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- API version ----
 *
 * The version of this header. The rules are those of GPU_CORE_API_VERSION.
 *
 *   0.1  initial core: colormap, PNG encode/write, gaussian_filter, correlate,
 *        convolve and zoom
 *   0.2  PNG decode/read: gpu_img_png_decode, gpu_img_png_read
 *   0.3  16-bit PNG read, 3-D [h, w, c] gaussian_filter/zoom, uniform_filter,
 *        median_filter, shift, rotate, affine_transform */
#define GPU_IMG_API_VERSION_MAJOR 0
#define GPU_IMG_API_VERSION_MINOR 3
#define GPU_IMG_API_VERSION ((GPU_IMG_API_VERSION_MAJOR << 16) | GPU_IMG_API_VERSION_MINOR)

long gpu_img_api_version(void);

/* ---- Start and stop ---- */

/* Check that the runtime's core is the API version of the copy of gpu_core.h
 * that this core was compiled with: the same major number, and while it is
 * 0 the same minor number. 0, or -1 (GPU_CORE_RUNTIME) with a message that
 * names both versions. Needs no device. A binding calls it once, when it
 * loads. */
long gpu_img_check_core(void);

/* Give back what the core holds: on the device, the pipelines and the kept
 * buffers, and on the host, the memory that PNG keeps between calls ("PNG"
 * below). Call it before the runtime's core shuts the device down. The next
 * call that needs them makes them again. */
void gpu_img_shutdown(void);

/* ---- Images ---- */

/* The bit of a buffer's tag (gpu_core_buffer_tag) that marks a complex
 * array: GPU_NA_TAG_COMPLEX of mruby-gpu-narray's gpu_narray_core.h, which
 * sets it. CI fails when narray's header gives it another value. */
#define GPU_IMG_TAG_COMPLEX 1u

/* The image of correlate or convolve: float32, not complex, and of two
 * dimensions (GPU_CORE_SHAPE when not). 0 or -1. A binding calls it after
 * it has checked the class of the argument. */
long gpu_img_image_check(const gpu_core_buffer *image);

/* The image of gaussian_filter, zoom, uniform_filter, median_filter, shift,
 * rotate or affine_transform: float32, not complex, and of two ([h, w]) or
 * three ([h, w, c]) dimensions (GPU_CORE_SHAPE when not). 0 or -1. */
long gpu_img_image_nd_check(const gpu_core_buffer *image);

/* ---- Colormaps ----
 *
 * Values to RGB bytes, as matplotlib's Normalize and Colormap make them
 * (README.md, "Design"). A limit that is not given is the smallest or the
 * largest finite value of the data. */

/* The colormaps: their number, the name of each (matplotlib's), and the one
 * a call without a name takes (viridis, as in matplotlib).
 * gpu_img_colormap_name() returns NULL for an index that is not one. */
long        gpu_img_colormap_count(void);
const char *gpu_img_colormap_name(long index);
long        gpu_img_colormap_default(void);

/* The values: float32, not complex, and of two dimensions (GPU_CORE_SHAPE
 * when not). 0 or -1. */
long gpu_img_colormap_check(const gpu_core_buffer *values);

/* The limits of a colormap of `values`, from those given (a flag and a
 * number for each): 1 when neither is given and the values are not empty,
 * for the GPU then finds both, in the same batch as the colormap, and
 * nothing is read here; 0 with the limits in limits[0] (vmin) and limits[1]
 * (vmax) otherwise; -1 on failure. A limit must be a finite float32 value.
 * When one limit is given the values are read here, which waits for the
 * dispatches that write them, and the other is their smallest or largest
 * finite value: only so can a limit on the wrong side of the data be an
 * error. With no finite value it is 0 or 1, moved to the limit given if
 * that is on the wrong side, so that this is never an error. The limits
 * that come back may be in the wrong order: the binding checks
 * limits[0] <= limits[1] before it calls gpu_img_colormap(). */
long gpu_img_colormap_limits(gpu_core_buffer *values, long has_vmin, double vmin, long has_vmax,
                             double vmax, double *limits);

/* A new uint8 image of [height, width, 3]: the colors of `values` in
 * colormap `colormap`, with the limits vmin and vmax, or, when `from_data`
 * is not 0 (gpu_img_colormap_limits() returned 1), with the limits the GPU
 * finds. The dispatches are recorded, and nothing waits for them. NULL on
 * failure. */
gpu_core_buffer *gpu_img_colormap(gpu_core_buffer *values, long colormap, long from_data,
                                  double vmin, double vmax);

/* ---- PNG ----
 *
 * A uint8 image of [height, width] (gray) or [height, width, 3] (RGB), with
 * no extent of 0 and at most 1 GiB of pixels, as an 8-bit PNG file. The
 * pixels are read, which waits for the dispatches that write them. Each
 * function checks the image first.
 *
 * gpu_img_png_encode() and gpu_img_png_write() work in host memory that the
 * core keeps from one call to the next: the pixels, the encoder's work area
 * and, for gpu_img_png_write(), the file. It grows to the largest image so
 * far while the three take at most 32 MiB in all; a larger image gets
 * memory of its own, freed when the call returns. gpu_img_shutdown() frees
 * the kept memory. When it cannot grow, the call fails with
 * GPU_CORE_NO_MEMORY and what was kept stays as it was. The kept memory is
 * process-wide state, as the runtime core's context is: call these
 * functions from one thread at a time, as the rest of the core. */

/* The most bytes the file of `image` can take, or -1. */
int64_t gpu_img_png_bound(const gpu_core_buffer *image);

/* Encode `image` into `out`, which has room for `size` bytes, at least
 * gpu_img_png_bound(): the bytes written, or -1. */
int64_t gpu_img_png_encode(gpu_core_buffer *image, void *out, int64_t size);

/* Encode `image` and write the file at `path`: the bytes written, or -1. A
 * file that is there is written over in place and then cut to its new
 * length, not truncated first (README.md, "Design"). A failure of the file
 * is GPU_CORE_IO, with the errno of the call that failed
 * (gpu_core_last_error_errno()) and the path as its message. */
int64_t gpu_img_png_write(gpu_core_buffer *image, const char *path);

/* Decode a PNG image from `size` bytes at `data` into a new buffer:
 * uint8 for 8-bit PNGs or uint16 (host byte order) for 16-bit PNGs;
 * [height, width] for grayscale (color type 0), [height, width, 3] for RGB
 * (color type 2), or [height, width, 4] for RGBA (color type 6).
 * Non-interlaced only. NULL on failure (GPU_CORE_ARGUMENT for corrupt,
 * truncated or unsupported PNG data, GPU_CORE_NO_MEMORY when host memory
 * cannot be allocated, or a device error). */
gpu_core_buffer *gpu_img_png_decode(const void *data, int64_t size);

/* Read and decode the PNG file at `path` into a new uint8 or uint16 buffer,
 * as gpu_img_png_decode(). A failure opening or reading the file is
 * GPU_CORE_IO, with the errno of the call that failed
 * (gpu_core_last_error_errno()) and the path as its message. NULL on
 * failure. */
gpu_core_buffer *gpu_img_png_read(const char *path);

/* ---- gaussian_filter, correlate, convolve and zoom ----
 *
 * SciPy 1.13's scipy.ndimage, on a float32 image of [height, width]
 * (README.md, "Tolerance"). Each makes a new float32 image and records its
 * dispatches, and nothing waits for them. A message names the function
 * ("gaussian_filter: ..."), as the binding for mruby has always raised
 * them. */

/* The mode named `name` (`len` bytes, not necessarily NUL-terminated), for
 * the function `fn` that the message names: SciPy's names, and the same
 * with '_' for '-' ("grid_wrap"). With `for_filter` not 0, grid-wrap is wrap
 * and grid-constant is constant, as SciPy's filters have it. Returns the
 * mode, or -1. */
long gpu_img_mode_parse(const char *fn, const char *name, int64_t len, long for_filter);

/* gaussian_filter(image, sigma, order, mode, cval, truncate, radius): for
 * each axis a sigma, an order of derivative, a filter's mode and a radius,
 * -1 for one that was not given (int(truncate * sigma + 0.5) then). An
 * integer outside -10^9 to 10^9 is taken as the nearer of the two, as the
 * binding for mruby reads an Integer. NULL on failure. */
gpu_core_buffer *gpu_img_gaussian_filter(gpu_core_buffer *image, const double *sigma,
                                         const int64_t *order, const int64_t *mode, double cval,
                                         double truncate, const int64_t *radius);

/* The checks of correlate (`convolve` 0) or convolve (1) that come before
 * the weights are read: a kernel of kh x kw weights, the origins of the two
 * axes, a filter's mode and cval. 0 or -1. */
long gpu_img_correlate_check(long convolve, int64_t kh, int64_t kw, int64_t origin_y,
                             int64_t origin_x, long mode, double cval);

/* correlate or convolve with kh x kw weights given as numbers, in row-major
 * order, which the core keeps in a buffer of its own (by content: a call
 * with the weights of a recent one uploads nothing). NULL on failure. */
gpu_core_buffer *gpu_img_correlate(gpu_core_buffer *image, long convolve, const double *weights,
                                   int64_t kh, int64_t kw, int64_t origin_y, int64_t origin_x,
                                   long mode, double cval);

/* correlate or convolve with weights that are a float32 image of
 * [rows, columns], which the shader reads as they are. NULL on failure. */
gpu_core_buffer *gpu_img_correlate_buffer(gpu_core_buffer *image, long convolve,
                                          gpu_core_buffer *weights, int64_t origin_y,
                                          int64_t origin_x, long mode, double cval);

/* zoom's order: 0 to 5, as SciPy, and of those 0 and 1 for now. `given` is
 * 0 when the caller took the default, 3, which the message then says. */
long gpu_img_zoom_order_check(int64_t order, long given);

/* The image of zoom: gpu_img_image_check(), and at most 2147483647 pixels.
 * 0 or -1. */
long gpu_img_zoom_check(const gpu_core_buffer *image);

/* The extent of `axis` of zoom's output: the image's extent times `zoom`,
 * rounded as Python's round(). The extent, or -1. */
int64_t gpu_img_zoom_length(const gpu_core_buffer *image, long axis, double zoom);

/* zoom(image) to `height` x `width` pixels (gpu_img_zoom_length() of each
 * axis), with `order`, a mode of zoom, `grid_mode` (0 or 1) and cval. Works
 * on 2-D [h, w] and 3-D [h, w, c] float32 images. NULL on failure. */
gpu_core_buffer *gpu_img_zoom(gpu_core_buffer *image, int64_t height, int64_t width, long order,
                              long mode, long grid_mode, double cval);

/* ---- uniform_filter, median_filter, shift, rotate, affine_transform ----
 *
 * Extended SciPy-compatible filters and geometric transforms in
 * src/core/ndimage_ext.c. Each works on 2-D [h, w] and 3-D [h, w, c] float32
 * images, records its dispatches without host readback, and returns a new
 * buffer of the same dtype and rank (NULL on failure). */

/* Maximum window element count (sy * sx) supported by median_filter. */
#define GPU_IMG_MAX_MEDIAN_WINDOW 121L

/* Check interpolation `order` (0 or 1 allowed; 2..5 and out-of-range raise
 * GPU_CORE_ARGUMENT) for shift, rotate or affine_transform named `fn`. */
long gpu_img_interp_order_check(const char *fn, int64_t order);

/* Separable box mean filter with size [sy, sx] (each >= 1), filter `mode`
 * (0..4), `cval`, and `origin` [oy, ox]. */
gpu_core_buffer *gpu_img_uniform_filter(gpu_core_buffer *image, const int64_t *size, long mode,
                                        double cval, const int64_t *origin);

/* 2-D spatial median filter with window size [sy, sx] (sy * sx <= 121),
 * matching scipy.ndimage.median_filter (sorted index n / 2). */
gpu_core_buffer *gpu_img_median_filter(gpu_core_buffer *image, const int64_t *size, long mode,
                                       double cval, const int64_t *origin);

/* Shift by [dy, dx] with interpolation `order` (0 or 1), `mode` (0..6) and
 * `cval`. */
gpu_core_buffer *gpu_img_shift(gpu_core_buffer *image, const double *shift, long order, long mode,
                               double cval);

/* Rotate counterclockwise by `angle` degrees with optional `reshape` (0 or 1),
 * interpolation `order` (0 or 1), `mode` (0..6) and `cval`. */
gpu_core_buffer *gpu_img_rotate(gpu_core_buffer *image, double angle, long reshape, long order,
                                long mode, double cval);

/* Affine transform with 2x2 row-major `matrix`, 2-element `offset`, optional
 * output dimensions (`out_h < 0` or `out_w < 0` uses input shape), `order`
 * (0 or 1), `mode` (0..6) and `cval`. */
gpu_core_buffer *gpu_img_affine_transform(gpu_core_buffer *image, const double *matrix,
                                          const double *offset, int64_t out_h, int64_t out_w,
                                          long order, long mode, double cval);

/* =========================================================================
 * The plan
 *
 * What the core decides before it dispatches gaussian_filter, correlate,
 * convolve and zoom (src/core/ndimage.c), and what src/core/ndimage_gpu.c
 * dispatches: SciPy's arguments and their checks, the Gaussian weights,
 * zoom's output shape and the source pixels and weights of each output row
 * and column, where a kernel sits, and which shader each dispatch runs,
 * specialized how. The functions follow SciPy 1.13
 * (scipy/ndimage/_filters.py, _interpolation.py, src/ni_filters.c,
 * ni_interpolation.c and ni_support.c), and repeat its arithmetic in double
 * precision. None of them allocates, and their messages do not name the
 * function yet: the operations above put the name in front.
 * ========================================================================= */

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

/* SciPy's name of a mode, for messages ("unknown" for another value). */
const char *gpu_img_mode_name(long mode);

/* ---- Passes ----
 *
 * A pass is one dispatch of one of the shaders below, as the core plans it:
 * the shader, the values of its specialization constants, its 16 bytes of
 * push constants and its grid. The core makes one pipeline for each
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
 * (GPU_CORE_ARGUMENT). */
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
 * is not empty. Returns 0, or -1 (GPU_CORE_SHAPE). */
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
 * as it is, because sigma is 1e-15 or less; -1 (GPU_CORE_ARGUMENT) for a
 * sigma that is negative or not finite, an order outside 0 to
 * GPU_IMG_MAX_ORDER, a truncate that is not finite, or a radius outside 0 to
 * GPU_IMG_MAX_RADIUS. `radius` is -1 when it was not given. */
long gpu_img_gaussian_axis(double sigma, long order, double truncate, long radius,
                           long *radius_out);

/* The 2 * radius + 1 weights of one pass, in the order a correlation takes
 * them: SciPy's _gaussian_kernel1d(sigma, order, radius)[::-1]. `out` has
 * room for them. Returns 0, or -1 (GPU_CORE_ARGUMENT). */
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
 * 0, or -1: GPU_CORE_ARGUMENT for an origin or cval, GPU_CORE_SHAPE for the
 * extents or the image. With a 1 x 1 image it checks the kernel and the
 * arguments alone. */
long gpu_img_correlate_pass(long height, long width, long kh, long kw, long origin_y,
                            long origin_x, long convolve, long mode, double cval,
                            uint32_t max_groups_x, const uint32_t *weights, gpu_img_pass *pass);

/* `count` weights, given as double, as the float32 bits the shader reads
 * with GPU_IMG_FILTER_SKIP: a weight SciPy leaves out (|w| <= DBL_EPSILON,
 * or NaN) becomes 0, and one it keeps stays above DBL_EPSILON. Returns 0, or
 * -1 (GPU_CORE_ARGUMENT) for a finite weight that no float32
 * holds. */
long gpu_img_correlate_weights(const double *w, long count, uint32_t *out);

/* ---- zoom ---- */

/* The extent of an axis of `n` pixels zoomed by `zoom`: round(n * zoom),
 * with ties to even, as Python's round. Returns 0 with the extent in
 * `*out`, or -1 (GPU_CORE_ARGUMENT) for a zoom that is negative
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
