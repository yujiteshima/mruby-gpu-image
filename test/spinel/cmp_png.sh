#!/bin/sh
# cmp_png.sh: compares with cmp the PNG files that test/png_test.rb writes.
#
#   sh test/spinel/cmp_png.sh      # from anywhere, after png_test.rb has run
#
# png_test.rb writes them to out/mruby/ or out/spinel/ here, as the form that
# runs it: the reference images, written with write_png, and Example 1's two
# files. Each reference image must be the same bytes as its test/reference/
# file, in each form that ran, and where both forms ran on this machine, each
# file of one form must be the same bytes as the other's. Exits with status 1
# when a file differs or is missing, and when no form ran.
cd "$(dirname "$0")" || exit 1
status=0
pairs=0
forms=0
for form in mruby spinel; do
  [ -d "out/$form" ] || continue
  forms=$((forms + 1))
  for ref in ../reference/*.png; do
    file="out/$form/$(basename "$ref")"
    pairs=$((pairs + 1))
    if [ ! -f "$file" ]; then
      echo "missing: test/spinel/$file"
      status=1
    elif ! cmp "$file" "$ref"; then
      status=1
    fi
  done
done
if [ -d out/mruby ] && [ -d out/spinel ]; then
  for file in out/mruby/*.png; do
    pairs=$((pairs + 1))
    other="out/spinel/$(basename "$file")"
    if [ ! -f "$other" ]; then
      echo "missing: test/spinel/$other"
      status=1
    elif ! cmp "$file" "$other"; then
      status=1
    fi
  done
fi
if [ "$forms" -eq 0 ]; then
  echo "cmp_png.sh: no out/mruby/ or out/spinel/: run test/png_test.rb first"
  exit 1
fi
if [ "$status" -eq 0 ]; then
  echo "cmp_png.sh: $pairs pairs of files, all the same bytes"
else
  echo "cmp_png.sh: $pairs pairs of files, and some differ or are missing"
fi
exit "$status"
