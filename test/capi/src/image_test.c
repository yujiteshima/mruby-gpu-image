/* image_test.c -- helpers for test/image_test.rb.
 *
 *   ImageTest.sfloat([h, w], [floats])   a float32 array of that shape
 *   ImageTest.uint8(shape, [integers])   a uint8 array of that shape
 *   ImageTest.bytes(array)               an array's bytes, as integers
 *   ImageTest.shape(array)               the shape of its buffer
 *
 * An array is made the way the P2 array contract says a gem makes one: a
 * runtime buffer with the dtype and the shape, wrapped in the class for the
 * dtype, looked up under GPU. Where mruby-gpu-narray has no such class yet,
 * GPU::NArray stands in.
 */
#include <gpu_runtime.h>
#include <mruby/array.h>
#include <mruby/class.h>
#include <string.h>

static mrb_value make_array(mrb_state *mrb, gpu_rt_dtype dtype, const char *klass_name) {
  mrb_value shape, values, result;
  gpu_rt_buffer_desc desc = { .usage = GPU_RT_BUFFER_STORAGE, .dtype = dtype };
  struct RClass *gpu = mrb_module_get(mrb, "GPU");
  struct RClass *klass;
  gpu_rt_buffer *buf;
  size_t count = 1;
  void *mem;

  mrb_get_args(mrb, "AA", &shape, &values);
  desc.ndim = (uint32_t)RARRAY_LEN(shape);
  if (desc.ndim < 1 || desc.ndim > GPU_RT_MAX_DIMS) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "the shape must have 1 to 4 extents");
  }
  for (uint32_t i = 0; i < desc.ndim; i++) {
    desc.shape[i] = (uint32_t)mrb_as_int(mrb, mrb_ary_ref(mrb, shape, i));
    count *= desc.shape[i];
  }
  if ((size_t)RARRAY_LEN(values) != count) {
    mrb_raise(mrb, E_ARGUMENT_ERROR, "the values do not fill the shape");
  }

  klass = mrb_class_defined_under(mrb, gpu, klass_name)
            ? mrb_class_get_under(mrb, gpu, klass_name)
            : mrb_class_get_under(mrb, gpu, "NArray");
  buf = gpu_rt_buffer_create(mrb, gpu_rt_context_get(mrb), &desc);
  result = gpu_rt_buffer_wrap(mrb, klass, buf);
  if (count == 0) return result;

  /* Convert before mapping: a value of the wrong class raises. */
  if (dtype == GPU_RT_DTYPE_FLOAT32) {
    for (size_t i = 0; i < count; i++) mrb_as_float(mrb, mrb_ary_ref(mrb, values, (mrb_int)i));
  }
  else {
    for (size_t i = 0; i < count; i++) mrb_as_int(mrb, mrb_ary_ref(mrb, values, (mrb_int)i));
  }
  mem = gpu_rt_buffer_map(mrb, buf);
  for (size_t i = 0; i < count; i++) {
    mrb_value v = mrb_ary_ref(mrb, values, (mrb_int)i);
    if (dtype == GPU_RT_DTYPE_FLOAT32) ((float *)mem)[i] = (float)mrb_as_float(mrb, v);
    else ((uint8_t *)mem)[i] = (uint8_t)mrb_as_int(mrb, v);
  }
  gpu_rt_buffer_unmap(mrb, buf);
  return result;
}

static mrb_value test_sfloat(mrb_state *mrb, mrb_value self) {
  return make_array(mrb, GPU_RT_DTYPE_FLOAT32, "SFloat");
}

static mrb_value test_uint8(mrb_state *mrb, mrb_value self) {
  return make_array(mrb, GPU_RT_DTYPE_UINT8, "UInt8");
}

static mrb_value test_bytes(mrb_state *mrb, mrb_value self) {
  mrb_value obj, result;
  gpu_rt_buffer *buf;
  size_t size;
  const uint8_t *mem;

  mrb_get_args(mrb, "o", &obj);
  buf = gpu_rt_buffer_get(mrb, obj);
  size = gpu_rt_buffer_size(mrb, buf);
  result = mrb_ary_new_capa(mrb, (mrb_int)size);
  if (size == 0) return result;
  mem = (const uint8_t *)gpu_rt_buffer_map(mrb, buf);
  for (size_t i = 0; i < size; i++) mrb_ary_push(mrb, result, mrb_fixnum_value(mem[i]));
  gpu_rt_buffer_unmap(mrb, buf);
  return result;
}

static mrb_value test_shape(mrb_state *mrb, mrb_value self) {
  mrb_value obj, result;
  gpu_rt_buffer *buf;
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t ndim;

  mrb_get_args(mrb, "o", &obj);
  buf = gpu_rt_buffer_get(mrb, obj);
  ndim = gpu_rt_buffer_ndim(mrb, buf);
  gpu_rt_buffer_shape(mrb, buf, shape);
  result = mrb_ary_new_capa(mrb, (mrb_int)ndim);
  for (uint32_t i = 0; i < ndim; i++) mrb_ary_push(mrb, result, mrb_fixnum_value(shape[i]));
  return result;
}

void mrb_mruby_gpu_image_test_gem_init(mrb_state *mrb) {
  struct RClass *mod = mrb_define_module(mrb, "ImageTest");
  gpu_rt_require(mrb, 0, 1);
  mrb_define_module_function(mrb, mod, "sfloat", test_sfloat, MRB_ARGS_REQ(2));
  mrb_define_module_function(mrb, mod, "uint8", test_uint8, MRB_ARGS_REQ(2));
  mrb_define_module_function(mrb, mod, "bytes", test_bytes, MRB_ARGS_REQ(1));
  mrb_define_module_function(mrb, mod, "shape", test_shape, MRB_ARGS_REQ(1));
}

void mrb_mruby_gpu_image_test_gem_final(mrb_state *mrb) {
}
