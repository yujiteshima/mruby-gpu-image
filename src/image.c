/* image.c -- the GPU::Image module of mruby-gpu-image: the binding for
 * mruby of its core (src/core/, gpu_image_core.h). */
#include "image_internal.h"
#include <stdio.h>

gpu_rt_buffer *image_array_arg(mrb_state *mrb, mrb_value obj, gpu_rt_dtype dtype,
                               const char *class_name, const char *what) {
  struct RClass *gpu = mrb_module_get(mrb, "GPU");
  gpu_rt_buffer *buf = gpu_rt_buffer_check(mrb, obj);

  if (!buf) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s must be a GPU::%s, got %C",
               what, class_name, mrb_obj_class(mrb, obj));
  }
  /* The class says what the elements mean, and the buffer's dtype does not:
   * a GPU::SComplex of shape S is a float32 buffer of shape S + [2]. */
  if (mrb_class_defined_under(mrb, gpu, "SComplex") &&
      mrb_obj_is_kind_of(mrb, obj, mrb_class_get_under(mrb, gpu, "SComplex"))) {
    mrb_raisef(mrb, E_TYPE_ERROR,
               "%s must be a GPU::%s, got a complex array (%C); take its .real or its .magnitude first",
               what, class_name, mrb_obj_class(mrb, obj));
  }
  if (!mrb_obj_is_kind_of(mrb, obj, mrb_class_get_under(mrb, gpu, class_name)) ||
      gpu_rt_buffer_dtype(mrb, buf) != dtype) {
    mrb_raisef(mrb, E_TYPE_ERROR, "%s must be a GPU::%s, got %C (%s)",
               what, class_name, mrb_obj_class(mrb, obj),
               gpu_rt_dtype_name(mrb, gpu_rt_buffer_dtype(mrb, buf)));
  }
  return buf;
}

void mrb_mruby_gpu_image_gem_init(mrb_state *mrb) {
  struct RClass *gpu, *image;

  /* Written against version 0.1 of the runtime's C API, and against the
   * runtime's core whose copy is src/core/gpu_core.h. A failure here is
   * printed too: mruby may not show an exception raised while it opens. */
  gpu_rt_require(mrb, 0, 1);
  if (gpu_img_check_core() != 0) {
    fprintf(stderr, "mruby-gpu-image: %s\n", gpu_core_last_error_message());
    gpu_mrb_raise_last(mrb);
  }

  gpu = mrb_module_get(mrb, "GPU");
  image = mrb_define_module_under(mrb, gpu, "Image");

  mrb_define_module_function(mrb, image, "colormap", image_colormap,
                             MRB_ARGS_ARG(1, 1) | MRB_ARGS_KEY(2, 0));
  mrb_define_module_function(mrb, image, "colormaps", image_colormaps, MRB_ARGS_NONE());
  mrb_define_module_function(mrb, image, "encode_png", image_encode_png, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, image, "write_png", image_write_png, MRB_ARGS_REQ(2));
  mrb_define_module_function(mrb, image, "read_png", image_read_png, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, image, "gaussian_filter", image_gaussian_filter,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(5, 0));
  mrb_define_module_function(mrb, image, "zoom", image_zoom, MRB_ARGS_REQ(2) | MRB_ARGS_KEY(4, 0));
  mrb_define_module_function(mrb, image, "correlate", image_correlate,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, image, "convolve", image_convolve,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, image, "uniform_filter", image_uniform_filter,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, image, "median_filter", image_median_filter,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, image, "shift", image_shift,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(3, 0));
  mrb_define_module_function(mrb, image, "rotate", image_rotate,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(4, 0));
  mrb_define_module_function(mrb, image, "affine_transform", image_affine_transform,
                             MRB_ARGS_REQ(2) | MRB_ARGS_KEY(5, 0));
}

/* mruby runs gem finals in reverse dependency order, so this runs before
 * mruby-gpu-runtime's final, which drops the batch and tears the device
 * down: the core gives its pipelines and its kept buffers back while there
 * is a device. */
void mrb_mruby_gpu_image_gem_final(mrb_state *mrb) {
  (void)mrb;
  gpu_img_shutdown();
}
