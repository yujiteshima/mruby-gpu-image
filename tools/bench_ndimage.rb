# Time gaussian_filter, zoom, correlate and convolve on a frame.
#
#   mruby tools/bench_ndimage.rb [height width [runs]]     # default: 480 640 50
#
# For each call, after one call that makes the pipeline and the kept
# buffers:
#
#   gpu    the GPU time of its dispatches, from GPU.profile's timestamps
#          (median over the runs), and how many dispatches there are
#   wall   the median host time of the call followed by GPU.sync, which
#          waits for it: recording, submitting, running and the wait
#   upload what the call copied to the GPU after the first call (0: the
#          weights or the table are kept)
#
# Run it in an mruby built with this gem; it needs mruby-time (the default
# gembox has it).

height = (ARGV[0] || 480).to_i
width = (ARGV[1] || 640).to_i
runs = (ARGV[2] || 50).to_i

def median(values)
  s = values.sort
  s[s.size / 2]
end

frame = GPU::SFloat.new(height, width).seq * (1.0 / (height * width))
k3 = [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]
k5 = Array.new(5) { |y| Array.new(5) { |x| 1.0 / (1 + (y - 2) * (y - 2) + (x - 2) * (x - 2)) } }
k5_gpu = GPU::SFloat.cast(k5)

cases = [
  ["gaussian_filter(frame, 1.0)", lambda { GPU::Image.gaussian_filter(frame, 1.0) }],
  ["gaussian_filter(frame, 2.0)", lambda { GPU::Image.gaussian_filter(frame, 2.0) }],
  ["gaussian_filter(frame, 4.0)", lambda { GPU::Image.gaussian_filter(frame, 4.0) }],
  ["gaussian_filter(frame, 2.0, order: [0, 1])", lambda { GPU::Image.gaussian_filter(frame, 2.0, order: [0, 1]) }],
  ["zoom(frame, 0.5, order: 1)", lambda { GPU::Image.zoom(frame, 0.5, order: 1) }],
  ["zoom(frame, 2, order: 1)", lambda { GPU::Image.zoom(frame, 2, order: 1) }],
  ["zoom(frame, 2, order: 0)", lambda { GPU::Image.zoom(frame, 2, order: 0) }],
  ["correlate(frame, 3x3 Array)", lambda { GPU::Image.correlate(frame, k3) }],
  ["correlate(frame, 3x3 Array, constant)", lambda { GPU::Image.correlate(frame, k3, mode: :constant) }],
  ["convolve(frame, 5x5 Array)", lambda { GPU::Image.convolve(frame, k5) }],
  ["convolve(frame, 5x5 Array, constant)", lambda { GPU::Image.convolve(frame, k5, mode: :constant) }],
  ["convolve(frame, 5x5 GPU::SFloat)", lambda { GPU::Image.convolve(frame, k5_gpu) }],
  ["convolve(frame, 5x5 GPU::SFloat, constant)", lambda { GPU::Image.convolve(frame, k5_gpu, mode: :constant) }],
]

puts "device: #{GPU.info[:device]}, frame [#{height}, #{width}], #{runs} runs"
puts

# A GPU that saves power runs slowly until it has been busy for a while (an
# Apple GPU took three times as long for the first calls), so every call
# runs for a second before anything is timed.
t0 = Time.now
while Time.now - t0 < 1.0
  cases.each { |_, call| call.call }
  GPU.sync
end

puts format("%-44s %12s %10s %8s", "call", "gpu (us)", "wall (us)", "upload")
cases.each do |name, call|
  call.call
  GPU.sync
  gpu = []
  wall = []
  dispatches = 0
  uploads = 0
  runs.times do
    prof = GPU.profile { call.call }
    gpu << prof.dispatches.map { |d| d[:time_us] }.sum
    dispatches = prof.dispatches.size
    uploads += prof.transfers.size
  end
  runs.times do
    t0 = Time.now
    call.call
    GPU.sync
    wall << (Time.now - t0) * 1e6
  end
  puts format("%-44s %8.1f x%-2d %10.1f %8d", name, median(gpu), dispatches, median(wall), uploads)
end
