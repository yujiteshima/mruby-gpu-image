/* image_internal.h -- declarations shared by mruby-gpu-image's sources.
 *
 * The gem reaches the GPU only through mruby-gpu-runtime's C API
 * (gpu_runtime.h). An array is a runtime buffer wrapped in a Ruby object; its
 * dtype and shape are the buffer's.
 *
 * This header is not for other gems.
 */
#ifndef GPU_IMAGE_INTERNAL_H
#define GPU_IMAGE_INTERNAL_H

#include <gpu_runtime.h>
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

/* Raise GPU::ShapeError: "<what> must be <expected>, got shape [..]". */
mrb_noreturn void image_shape_error(mrb_state *mrb, gpu_rt_buffer *buf,
                                    const char *what, const char *expected);

/* ---- colormap.c ---- */

/* GPU::Image.colormap(a, name = :viridis, vmin: nil, vmax: nil) */
mrb_value image_colormap(mrb_state *mrb, mrb_value self);
/* GPU::Image.colormaps */
mrb_value image_colormaps(mrb_state *mrb, mrb_value self);
/* Give the pipeline and the tables back to the runtime. */
void image_colormap_final(mrb_state *mrb);

/* ---- ndimage.c (and its core, core/ndimage.c) ---- */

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
/* Give the pipelines and the kept buffers back to the runtime. */
void image_ndimage_final(mrb_state *mrb);

/* ---- png.c ---- */

/* GPU::Image.encode_png(img) */
mrb_value image_encode_png(mrb_state *mrb, mrb_value self);
/* GPU::Image.write_png(path, img) */
mrb_value image_write_png(mrb_state *mrb, mrb_value self);

/* The most bytes png_encode() writes for an image of `height` rows of
 * `row_bytes` bytes. */
size_t png_encode_bound(size_t height, size_t row_bytes);

/* The size of the work area png_encode() needs. */
size_t png_work_size(size_t height, size_t row_bytes);

/* Encode `height` rows of `width` pixels of `channels` bytes (1: gray,
 * 3: RGB) as a PNG file into `out`, which has room for png_encode_bound()
 * bytes, and return the bytes written. `work` has png_work_size() bytes.
 * Pure host code: it allocates nothing and cannot fail. */
size_t png_encode(const uint8_t *pixels, uint32_t width, uint32_t height,
                  uint32_t channels, uint8_t *work, uint8_t *out);

#endif
