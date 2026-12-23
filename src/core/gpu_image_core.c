/* gpu_image_core.c -- the core's versions, its start and stop, and the
 * checks that its parts share. The colormap is in colormap.c, PNG in png.c,
 * and gaussian_filter, correlate, convolve and zoom in ndimage.c (their
 * plan) and ndimage_gpu.c (their dispatches).
 */
#include "gpu_image_core_internal.h"
#include <stdio.h>

/* ---- Versions, start and stop ---- */

long gpu_img_api_version(void) {
  return GPU_IMG_API_VERSION;
}

long gpu_img_check_core(void) {
  const long have = gpu_core_api_version();
  const long major = have >> 16, minor = have & 0xffff;
  const int ok = major == GPU_CORE_API_VERSION_MAJOR &&
                 (major == 0 ? minor == GPU_CORE_API_VERSION_MINOR
                             : minor >= GPU_CORE_API_VERSION_MINOR);
  if (ok) return 0;
  const int runtime_is_older = GPU_CORE_API_VERSION_MAJOR > major ||
    (GPU_CORE_API_VERSION_MAJOR == major && GPU_CORE_API_VERSION_MINOR > minor);
  return gpu_core_fail(GPU_CORE_RUNTIME,
    "mruby-gpu-image was built with the core API %d.%d of mruby-gpu-runtime "
    "(its copy of gpu_core.h), but the runtime provides %ld.%ld. %s",
    GPU_CORE_API_VERSION_MAJOR, GPU_CORE_API_VERSION_MINOR, major, minor,
    runtime_is_older ? "Update mruby-gpu-runtime."
                     : "Update mruby-gpu-image, or build with an older mruby-gpu-runtime.");
}

void gpu_img_shutdown(void) {
  img_colormap_release();
  img_ndimage_release();
  img_ndimage_ext_release();
  img_png_release();
}

/* ---- Checks ---- */

long img_array_check(const gpu_core_buffer *buf, long dtype, const char *what) {
  if (!buf) return gpu_core_fail(GPU_CORE_TYPE, "%s must be an array, got none (NULL)", what);
  if (gpu_core_buffer_tag(buf) & GPU_IMG_TAG_COMPLEX) {
    return gpu_core_fail(GPU_CORE_TYPE,
                         "%s must be %s, got a complex array; take its real part or its magnitude first",
                         what, gpu_core_dtype_name(dtype));
  }
  if (gpu_core_buffer_dtype(buf) != dtype) {
    return gpu_core_fail(GPU_CORE_TYPE, "%s must be %s, got %s", what, gpu_core_dtype_name(dtype),
                         gpu_core_dtype_name(gpu_core_buffer_dtype(buf)));
  }
  return 0;
}

long img_shape_fail(const gpu_core_buffer *buf, const char *what, const char *expected) {
  const long ndim = gpu_core_buffer_ndim(buf);
  char text[64];
  int at = 0;

  for (long i = 0; i < ndim && at < (int)sizeof(text) - 12; i++) {
    at += snprintf(text + at, sizeof(text) - (size_t)at, "%s%llu", i ? ", " : "",
                   (unsigned long long)gpu_core_buffer_dim(buf, i));
  }
  text[at] = '\0';
  return gpu_core_fail(GPU_CORE_SHAPE, "%s must be %s, got shape [%s]", what, expected, text);
}

long img_named_fail(const char *fn) {
  /* The runtime formats a message aside before it keeps it, so the message
   * before may be an argument. */
  return gpu_core_fail(gpu_core_last_error_kind(), "%s: %s", fn, gpu_core_last_error_message());
}

long gpu_img_image_check(const gpu_core_buffer *image) {
  if (img_array_check(image, GPU_CORE_DTYPE_FLOAT32, "the image") < 0) return -1;
  if (gpu_core_buffer_ndim(image) != 2) {
    return img_shape_fail(image, "the image", "two-dimensional, [height, width]");
  }
  return 0;
}
