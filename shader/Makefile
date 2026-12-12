# Regenerate the embedded SPIR-V after editing a shader:  make -C shader
#
# Each shader/<name>.comp becomes src/shader/<name>_spv.h, the C array
# image_<name>_spv, which src/colormap.c or src/ndimage.c builds into the
# binary. The headers are committed, so building the gem needs no glslang.
# Commit a .comp and its header together.
#
# thresholds.glsl is not a shader of its own: limits_table.comp includes it.
#
# Use glslang 16.6.0, the GLSLANG_VERSION of .github/workflows/ci.yml. CI makes
# the headers again with that version and fails if they differ from the commit.
GLSLANG ?= glslangValidator

all: $(patsubst %.comp,../src/shader/%_spv.h,$(wildcard *.comp))

../src/shader/%_spv.h: %.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --vn image_$*_spv $< -o $@

../src/shader/limits_table_spv.h: thresholds.glsl

.PHONY: all
