/* gpu_image_core_internal.h -- what the files of the core share, and no
 * binding calls. */
#ifndef GPU_IMAGE_CORE_INTERNAL_H
#define GPU_IMAGE_CORE_INTERNAL_H

#include "gpu_image_core.h"

#include <math.h>

/* `v` as the core's messages print it: a NaN without its sign bit, so that
 * every NaN prints as "nan", as Ruby prints NaN without a sign. %g shows the
 * bit with glibc ("-nan"), and a NaN can have it: 0 * inf and 0.0 / 0.0 do
 * in C on x86-64, in the core's own arithmetic and in the form for Spinel.
 * Every double that a message of the core prints goes through this. */
static inline double img_shown(double v) {
  return isnan(v) ? fabs(v) : v;
}

/* `buf` is an array of `dtype` (a GPU_CORE_DTYPE_ value) that is not
 * complex; `what` names it in the message (GPU_CORE_TYPE). 0 or -1. A
 * binding has checked the class of the object before, with a message that
 * names it, so only a caller in C gets these. */
long img_array_check(const gpu_core_buffer *buf, long dtype, const char *what);

/* Record GPU_CORE_SHAPE: "<what> must be <expected>, got shape [..]", the
 * message of every check of a shape. Returns -1. */
long img_shape_fail(const gpu_core_buffer *buf, const char *what, const char *expected);

/* Put "<fn>: " in front of the message of the failure just recorded, as the
 * bindings have always raised the checks of the plan. Returns -1. */
long img_named_fail(const char *fn);

/* Give the kept pipelines and buffers back (gpu_img_shutdown). */
void img_colormap_release(void);
void img_ndimage_release(void);
void img_ndimage_ext_release(void);
void img_png_release(void);    /* the host buffers of PNG (png.c) */

/* 3-D [h, w, c] paths implemented in ndimage_ext.c. */
gpu_core_buffer *img_gaussian_filter_3d(gpu_core_buffer *image, const double *sigma,
                                        const int64_t *order_arg, const int64_t *mode_arg,
                                        double cval, double truncate, const int64_t *radius_arg);
gpu_core_buffer *img_zoom_3d(gpu_core_buffer *image, int64_t height, int64_t width, long order,
                             long mode, long grid_mode, double cval);

#endif
