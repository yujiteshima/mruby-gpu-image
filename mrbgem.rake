MRuby::Gem::Specification.new('mruby-gpu-image') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.1.0'
  spec.summary = 'Image processing for mruby on the GPU: colormaps and PNG output'

  # Neither gem is on mgem-list yet, so they come from GitHub unless the build
  # configuration already lists them (for example from a local path). Name the
  # branch: mruby clones "master" when none is given, and these repositories
  # have only "main".
  #
  # mruby-gpu-runtime is the Vulkan core, and this gem calls its C API
  # (gpu_runtime.h). mruby-gpu-narray has the array classes: GPU::Image takes
  # GPU::SFloat and GPU::UInt8 arrays and returns GPU::UInt8, and
  # mrblib/image.rb adds methods to those two classes.
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
  spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'

  # No library of its own: the Vulkan loader, the one link dependency, comes
  # with mruby-gpu-runtime. The PNG encoder is in src/png.c and needs no zlib
  # or libpng, and files are written with C stdio, so mruby-io is not needed.

  # The shader needs nothing here. Its SPIR-V is committed as a header
  # (src/shader/colormap_spv.h, written by `make -C shader`), and
  # src/colormap.c includes it, so the build runs no glslang and the binary
  # reads no shader file. See shader/Makefile.
end
