/* image_internal.h -- declarations shared by the binding for mruby of
 * mruby-gpu-image (the C files in src/).
 *
 * What the gem computes is its core's (src/core/, gpu_image_core.h), which
 * works on the runtime's core. The binding reads the Ruby arguments, calls
 * the core, raises what it reports with gpu_mrb_raise_last(), and wraps the
 * buffers it makes with mruby-gpu-runtime's C API (gpu_runtime.h). An array
 * is a runtime buffer wrapped in a Ruby object; its dtype and shape are the
 * buffer's.
 *
 * This header is not for other gems.
 */
#ifndef GPU_IMAGE_INTERNAL_H
#define GPU_IMAGE_INTERNAL_H

#include <gpu_runtime.h>
#include "gpu_image_core.h"
#include <mruby/array.h>
#include <mruby/class.h>
#include <mruby/string.h>
#include <stdint.h>
#include <stddef.h>

/* ---- image.c ---- */

/* The buffer behind `obj`, which must be an array of the class GPU::<class_name>
 * with elements of `dtype`. Raises TypeError otherwise; `what` names the
 * argument in the message. The class is checked as well as the dtype: a
 * GPU::SComplex is a float32 buffer too, with one more dimension. */
gpu_rt_buffer *image_array_arg(mrb_state *mrb, mrb_value obj, gpu_rt_dtype dtype,
                               const char *class_name, const char *what);

/* ---- colormap.c ---- */

/* GPU::Image.colormap(a, name = :viridis, vmin: nil, vmax: nil) */
mrb_value image_colormap(mrb_state *mrb, mrb_value self);
/* GPU::Image.colormaps */
mrb_value image_colormaps(mrb_state *mrb, mrb_value self);

/* ---- ndimage.c ---- */

/* GPU::Image.gaussian_filter(image, sigma, order: 0, mode: :reflect,
 *                            cval: 0.0, truncate: 4.0, radius: nil) */
mrb_value image_gaussian_filter(mrb_state *mrb, mrb_value self);
/* GPU::Image.zoom(image, zoom, order: 3, mode: :constant, cval: 0.0,
 *                 grid_mode: false) */
mrb_value image_zoom(mrb_state *mrb, mrb_value self);
/* GPU::Image.correlate(image, weights, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_correlate(mrb_state *mrb, mrb_value self);
/* GPU::Image.convolve(image, weights, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_convolve(mrb_state *mrb, mrb_value self);
/* GPU::Image.uniform_filter(image, size, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_uniform_filter(mrb_state *mrb, mrb_value self);
/* GPU::Image.median_filter(image, size, mode: :reflect, cval: 0.0, origin: 0) */
mrb_value image_median_filter(mrb_state *mrb, mrb_value self);
/* GPU::Image.shift(image, shift, order: 1, mode: :constant, cval: 0.0) */
mrb_value image_shift(mrb_state *mrb, mrb_value self);
/* GPU::Image.rotate(image, angle, reshape: true, order: 1, mode: :constant, cval: 0.0) */
mrb_value image_rotate(mrb_state *mrb, mrb_value self);
/* GPU::Image.affine_transform(image, matrix, offset: [0.0, 0.0], output_shape: nil,
 *                             order: 1, mode: :constant, cval: 0.0) */
mrb_value image_affine_transform(mrb_state *mrb, mrb_value self);

/* ---- png.c ---- */

/* GPU::Image.encode_png(img) */
mrb_value image_encode_png(mrb_state *mrb, mrb_value self);
/* GPU::Image.write_png(path, img) */
mrb_value image_write_png(mrb_state *mrb, mrb_value self);
/* GPU::Image.read_png(path) */
mrb_value image_read_png(mrb_state *mrb, mrb_value self);

#endif
