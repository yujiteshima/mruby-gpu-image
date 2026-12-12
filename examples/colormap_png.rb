# Values to colors, and a PNG file.
#
#   mruby examples/colormap_png.rb
#
# It writes colormap_viridis.png, colormap_magma.png and colormap_gray.png
# into the current directory.

# A [256, 256] array whose values grow toward the bottom right corner:
# broadcasting a row and a column, on the GPU.
f = GPU::SFloat.new(256).seq
grid = f.reshape(1, 256) * f.reshape(256, 1)

# One dispatch: normalize, look up the color, write three bytes. With no
# limits given, the colors run from the smallest value to the largest.
rgb = GPU::Image.colormap(grid)                       # viridis
puts "colormap: #{grid.class} #{grid.shape.inspect} -> #{rgb.class} #{rgb.shape.inspect}"

# Only now do the pixels come to the host.
bytes = GPU::Image.write_png("colormap_viridis.png", rgb)
puts "colormap_viridis.png: #{bytes} bytes"

# Fixed limits, as for the frames of a video: values above vmax get the last
# color. The same two steps as methods, in one chain.
bytes = grid.colormap(:magma, vmin: 0, vmax: 20000).write_png("colormap_magma.png")
puts "colormap_magma.png: #{bytes} bytes"

# A uint8 array with two dimensions is a grayscale image as it is. Here: one
# channel of a crop of the picture above.
crop = rgb[64...192, 64...192, 1]
bytes = crop.write_png("colormap_gray.png")           # the method; GPU::Image.write_png(path, crop) is the same
puts "colormap_gray.png: #{crop.class} #{crop.shape.inspect}, #{bytes} bytes"
