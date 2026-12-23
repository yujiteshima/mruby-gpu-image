/* png.c -- GPU::Image.encode_png, GPU::Image.write_png and GPU::Image.read_png:
 * the binding for mruby of the core's PNG (src/core/png.c, src/core/png_read.c).
 *
 * The file of encode_png is a String, made with room for the most bytes the
 * file can take and cut to its length.
 */
#include "image_internal.h"
#include <mruby/error.h>
#include <errno.h>
#include <string.h>

static void raise_png_io_or_last(mrb_state *mrb, const char *path) {
  if (gpu_core_last_error_kind() == GPU_CORE_IO) {
    /* Errno::ENOENT and the like where the build has them (mruby-errno);
     * a RuntimeError with the same words otherwise, as write_png has always
     * raised. The path is this one, which the core's record may have cut. */
    int err = (int)gpu_core_last_error_errno();
    if (mrb_class_defined(mrb, "SystemCallError")) {
      errno = err;
      mrb_sys_fail(mrb, path);
    }
    mrb_raisef(mrb, E_RUNTIME_ERROR, "%s - %s", strerror(err), path);
  }
  gpu_mrb_raise_last(mrb);
}

mrb_value image_encode_png(mrb_state *mrb, mrb_value self) {
  mrb_value img, out;
  gpu_rt_buffer *buf;
  int64_t bound, len;

  mrb_get_args(mrb, "o", &img);
  buf = image_array_arg(mrb, img, GPU_RT_DTYPE_UINT8, "UInt8", "the image");
  bound = gpu_img_png_bound(buf);
  if (bound < 0) gpu_mrb_raise_last(mrb);
  /* A String, so the GC frees it whatever raises below. */
  out = mrb_str_new_capa(mrb, (mrb_int)bound);
  len = gpu_img_png_encode(buf, RSTRING_PTR(out), bound);
  if (len < 0) gpu_mrb_raise_last(mrb);
  mrb_str_resize(mrb, out, (mrb_int)len);
  return out;
}

mrb_value image_write_png(mrb_state *mrb, mrb_value self) {
  const char *path;
  mrb_value img;
  gpu_rt_buffer *buf;
  int64_t len;

  mrb_get_args(mrb, "zo", &path, &img);
  buf = image_array_arg(mrb, img, GPU_RT_DTYPE_UINT8, "UInt8", "the image");
  len = gpu_img_png_write(buf, path);
  if (len >= 0) return mrb_int_value(mrb, (mrb_int)len);

  raise_png_io_or_last(mrb, path);
  return mrb_nil_value();   /* not reached */
}

mrb_value image_read_png(mrb_state *mrb, mrb_value self) {
  const char *path;
  struct RClass *gpu, *uint8, *uint16;
  gpu_rt_buffer *dst;

  (void)self;
  mrb_get_args(mrb, "z", &path);
  gpu = mrb_module_get(mrb, "GPU");
  uint8 = mrb_class_get_under(mrb, gpu, "UInt8");
  uint16 = mrb_class_get_under(mrb, gpu, "UInt16");
  gpu_mrb_collect_for(mrb);
  dst = gpu_img_png_read(path);
  if (dst) {
    return gpu_rt_buffer_wrap(mrb,
                              gpu_rt_buffer_dtype(mrb, dst) == GPU_RT_DTYPE_UINT16 ? uint16 : uint8,
                              dst);
  }

  raise_png_io_or_last(mrb, path);
  return mrb_nil_value();   /* not reached */
}
