/* gpu_image_core_internal.h -- what the files of the core share, and no
 * binding calls. */
#ifndef GPU_IMAGE_CORE_INTERNAL_H
#define GPU_IMAGE_CORE_INTERNAL_H

#include "gpu_image_core.h"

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
void img_png_release(void);    /* the host buffers of PNG (png.c) */

#endif
