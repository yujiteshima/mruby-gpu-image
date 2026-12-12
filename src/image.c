/* image.c -- the GPU::Image module of mruby-gpu-image. */
#include "image_internal.h"
#include <stdio.h>
#include <string.h>

gpu_rt_buffer *image_array_arg(mrb_state *mrb, mrb_value obj, gpu_rt_dtype dtype,
                               const char *what) {
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);
  if (!buf) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s must be a GPU array of %s, got %C",
               what, gpu_rt_dtype_name(mrb, dtype), mrb_obj_class(mrb, obj));
  }
  if (gpu_rt_buffer_dtype(mrb, buf) != dtype) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s must be a GPU array of %s, got %s (%C)",
               what, gpu_rt_dtype_name(mrb, dtype),
               gpu_rt_dtype_name(mrb, gpu_rt_buffer_dtype(mrb, buf)),
               mrb_obj_class(mrb, obj));
  }
  return buf;
}

mrb_noreturn void image_shape_error(mrb_state *mrb, gpu_rt_buffer *buf,
                                    const char *what, const char *expected) {
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t ndim = gpu_rt_buffer_ndim(mrb, buf);
  char text[64];
  int at = 0;

  gpu_rt_buffer_shape(mrb, buf, shape);
  for (uint32_t i = 0; i < ndim && at < (int)sizeof(text) - 12; i++) {
    at += snprintf(text + at, sizeof(text) - (size_t)at, "%s%u", i ? ", " : "", (unsigned)shape[i]);
  }
  text[at] = '\0';
  mrb_raisef(mrb, gpu_rt_error_class(mrb, GPU_RT_ERROR_SHAPE),
             "%s must be %s, got shape [%s]", what, expected, text);
}

void mrb_mruby_gpu_image_gem_init(mrb_state *mrb) {
  struct RClass *gpu, *image;

  gpu_rt_require(mrb, 0, 1);

  gpu = mrb_module_get(mrb, "GPU");
  image = mrb_define_module_under(mrb, gpu, "Image");

  mrb_define_module_function(mrb, image, "colormap", image_colormap,
                             MRB_ARGS_ARG(1, 1) | MRB_ARGS_KEY(2, 0));
  mrb_define_module_function(mrb, image, "colormaps", image_colormaps, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, image, "encode_png", image_encode_png, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, image, "write_png", image_write_png, MRB_ARGS_REQ(2));
}

void mrb_mruby_gpu_image_gem_final(mrb_state *mrb) {
  /* Before the runtime's final, which tears the device down. */
  image_colormap_final(mrb);
}
