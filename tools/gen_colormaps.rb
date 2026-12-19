#!/usr/bin/env ruby
# Write src/core/colormap_data.h from matplotlib's colormap tables.
#
#   curl -fsSLO https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.0/lib/matplotlib/_cm_listed.py
#   ruby tools/gen_colormaps.rb _cm_listed.py > src/core/colormap_data.h
#
# The file is read as text, not run. Each table has 256 rows of three floats
# in 0..1. A byte is the float times 255, cut off, which is what matplotlib
# does for `cmap(x, bytes=True)`:  lut = (lut * 255).astype(np.uint8)
NAMES = %w[viridis magma inferno plasma]

src = File.read(ARGV.fetch(0))

puts <<HEADER
/* colormap_data.h -- the colormap tables. Written by tools/gen_colormaps.rb;
 * do not edit.
 *
 * Source: matplotlib 3.10.0, lib/matplotlib/_cm_listed.py
 *   https://github.com/matplotlib/matplotlib/blob/v3.10.0/lib/matplotlib/_cm_listed.py
 * the tables _viridis_data, _magma_data, _inferno_data and _plasma_data.
 *
 * License: CC0 1.0 (public domain dedication). The colormaps are by
 * Nathaniel J. Smith, Stefan van der Walt, and (in the case of viridis) Eric
 * Firing, who published them in https://github.com/BIDS/colormap
 * (colormaps.py) with this notice:
 *
 *   This file and the colormaps in it are released under the CC0 license /
 *   public domain dedication. We would appreciate credit if you use or
 *   redistribute these colormaps, but do not impose any legal restrictions.
 *
 *   https://creativecommons.org/publicdomain/zero/1.0/
 *
 * matplotlib's copy has the same values. Each entry here is one row of a
 * table as bytes: floor(value * 255), as matplotlib's `cmap(x, bytes=True)`
 * gives them.
 */
#ifndef GPU_IMAGE_COLORMAP_DATA_H
#define GPU_IMAGE_COLORMAP_DATA_H

#include <stdint.h>
HEADER

NAMES.each do |name|
  body = src[/^_#{name}_data = \[(.*?)\]\]/m, 1] or abort "no _#{name}_data"
  rows = body.scan(/\[?\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)/).map { |row| row.map { |v| (v.to_f * 255).floor } }
  abort "_#{name}_data: #{rows.size} rows" unless rows.size == 256
  puts
  puts "static const uint8_t image_cmap_#{name}[256][3] = {"
  rows.each_slice(4) do |four|
    puts "  " + four.map { |r, g, b| format("{%3d,%3d,%3d}", r, g, b) }.join(", ") + ","
  end
  puts "};"
end

puts
puts "#endif"
