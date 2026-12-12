# A test-only gem: it gives test/image_test.rb arrays made from host values
# and the bytes of an array, through mruby-gpu-runtime's C API alone. The
# tests of GPU::Image then need nothing of mruby-gpu-narray but its classes.
MRuby::Gem::Specification.new('mruby-gpu-image-test') do |spec|
  spec.license = 'MIT'
  spec.authors = 'Yuji Teshima'
  spec.summary = 'Test helpers for mruby-gpu-image'

  spec.add_dependency 'mruby-gpu-runtime', github: 'yujiteshima/mruby-gpu-runtime', branch: 'main'
end
