# Regenerate the embedded SPIR-V after editing a shader:  make -C shader
#
# Each shader/<name>.comp becomes src/core/shader/<name>_spv.h, the C array
# image_<name>_spv, which src/core/colormap.c or src/core/ndimage_gpu.c
# builds into the binary. The headers are committed, so building the gem
# needs no glslang. Commit a .comp and its header together.
#
# thresholds.glsl and filter_common.glsl are not shaders of their own:
# limits_table.comp includes the first, filter_y.comp and filter_x.comp the
# second.
#
# Use glslang 16.6.0, the GLSLANG_VERSION of .github/workflows/ci.yml. CI makes
# the headers again with that version and fails if they differ from the commit.
GLSLANG ?= glslangValidator

all: $(patsubst %.comp,../src/core/shader/%_spv.h,$(wildcard *.comp))

../src/core/shader/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn image_$*_spv $< -o $@

../src/core/shader/limits_table_spv.h: thresholds.glsl
../src/core/shader/filter_y_spv.h ../src/core/shader/filter_x_spv.h: filter_common.glsl
../src/core/shader/filter_c_spv.h ../src/core/shader/uniform_filter_spv.h ../src/core/shader/median_filter_spv.h ../src/core/shader/affine_spv.h: ext_common.glsl

.PHONY: all
