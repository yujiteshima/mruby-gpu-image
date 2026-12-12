/* bench_png.c -- time the PNG encoder alone, without mruby and without a GPU.
 *
 *   cc -O2 -o bench_png tools/bench_png.c
 *   ./bench_png pixels.raw width height channels [runs] [out.png]
 *
 * pixels.raw holds height rows of width pixels of 1 (gray) or 3 (RGB) bytes.
 * The picture is encoded `runs` times (the default is 101), and the line
 * printed has the median and the smallest time of one encoding, the size of
 * the file, and the filter the encoder chose. With a sixth argument the
 * file is written, for a decoder to check (tools/check_png.py out.png).
 *
 * To try other settings, define them when compiling:
 *
 *   -DPNG_MAX_CHAIN=8    how many earlier positions are tried for a match
 *   -DPNG_FILTER=0       this filter for every image (0 None, 1 Sub, 2 Up,
 *                        4 Paeth) in place of the one a sample chooses
 *
 * README.md, "Design", has what these give on a Raspberry Pi 5.
 */
#define _POSIX_C_SOURCE 199309L
#define PNG_ENCODER_ONLY
#include "../src/png.c"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int by_value(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  static const char *const filters[5] = { "None", "Sub", "Up", "Average", "Paeth" };
  uint32_t width, height, channels;
  int runs;
  size_t row_bytes, count, len = 0;
  uint8_t *pixels, *work, *out;
  double *times;
  FILE *fp;

  if (argc < 5) {
    fprintf(stderr, "usage: %s pixels.raw width height channels [runs] [out.png]\n", argv[0]);
    return 2;
  }
  width = (uint32_t)atoi(argv[2]);
  height = (uint32_t)atoi(argv[3]);
  channels = (uint32_t)atoi(argv[4]);
  runs = argc > 5 ? atoi(argv[5]) : 101;
  if (width == 0 || height == 0 || (channels != 1 && channels != 3) || runs < 1) {
    fprintf(stderr, "%s: width and height above 0, 1 or 3 channels, at least 1 run\n", argv[0]);
    return 2;
  }
  row_bytes = (size_t)width * channels;
  count = row_bytes * height;

  pixels = malloc(count);
  work = malloc(png_work_size(height, row_bytes));
  out = malloc(png_encode_bound(height, row_bytes));
  times = malloc(sizeof(double) * (size_t)runs);
  if (!pixels || !work || !out || !times) {
    fprintf(stderr, "%s: out of memory\n", argv[0]);
    return 1;
  }
  fp = fopen(argv[1], "rb");
  if (!fp || fread(pixels, 1, count, fp) != count) {
    fprintf(stderr, "%s: cannot read %zu bytes from %s\n", argv[0], count, argv[1]);
    return 1;
  }
  fclose(fp);

  for (int i = 0; i < runs; i++) {
    double start = now_ms();
    len = png_encode(pixels, width, height, channels, work, out);
    times[i] = now_ms() - start;
  }
  qsort(times, (size_t)runs, sizeof(double), by_value);

  /* The encoder does not say which filter it chose, so ask again. */
  printf("%s: median %.3f ms, min %.3f ms, %zu bytes, filter %s\n", argv[1],
         times[runs / 2], times[0], len,
         filters[choose_filter(pixels, height, row_bytes, channels, (match_tables *)work,
                               work + sizeof(match_tables), out + 41)]);

  if (argc > 6) {
    /* Encode again: finding the filter's name wrote over the file. */
    len = png_encode(pixels, width, height, channels, work, out);
    fp = fopen(argv[6], "wb");
    if (!fp || fwrite(out, 1, len, fp) != len || fclose(fp) != 0) {
      fprintf(stderr, "%s: cannot write %s\n", argv[0], argv[6]);
      return 1;
    }
  }
  return 0;
}
