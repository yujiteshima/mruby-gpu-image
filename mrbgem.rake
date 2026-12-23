MRuby::Gem::Specification.new('mruby-gpu-image') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.version = '0.2.0'
  spec.summary = 'Image processing for mruby on the GPU: filters, zoom, colormaps and PNG output'

  # Neither gem is on mgem-list yet, so they come from GitHub unless the build
  # configuration already lists them (for example from a local path). Name the
  # branch: mruby clones "master" when none is given, and these repositories
  # have only "main".
  #
  # mruby-gpu-runtime is the Vulkan core: this gem's core calls the runtime's
  # core (gpu_core.h), and its binding the runtime's C API (gpu_runtime.h).
  # mruby-gpu-narray has the array classes: GPU::Image takes GPU::SFloat and
  # GPU::UInt8 arrays and returns GPU::SFloat and GPU::UInt8, and
  # mrblib/image.rb adds methods to those two classes.
  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
  spec.add_dependency 'mruby-gpu-narray', github: 'yujiteshima/mruby-gpu-narray', branch: 'main'

  # The core: plain C in src/core/, with no mruby header (mruby-gpu-runtime's
  # docs/spinel.md), under the binding for mruby in src/. mruby compiles only
  # src/*.c by itself, so the core's files are added here, and the binding
  # finds gpu_image_core.h on the include path.
  spec.cc.include_paths << File.join(dir, 'src/core')
  spec.objs += Dir.glob(File.join(dir, 'src/core/*.c')).map do |f|
    objfile(f.relative_path_from(dir).pathmap("#{build_dir}/%X"))
  end

  # The tests are test/*.rb. mruby reads test/**/*.rb by default, and
  # test/spinel/ holds the programs that `spin test` runs on the binding for
  # Spinel (test/spinel/README.md).
  spec.test_rbfiles = Dir.glob(File.join(dir, 'test/*.rb')).sort

  # No library of its own: the Vulkan loader, the one link dependency, comes
  # with mruby-gpu-runtime. The PNG encoder is in src/core/png.c and needs no
  # zlib or libpng, and files are written with POSIX calls (C stdio on
  # Windows), so mruby-io is not needed.

  # The shaders need nothing here. Their SPIR-V is committed as headers
  # (src/core/shader/*_spv.h, written by `make -C shader`), and
  # src/core/colormap.c and src/core/ndimage_gpu.c include them, so the build
  # runs no glslang and the binary reads no shader file. See shader/Makefile.
end
