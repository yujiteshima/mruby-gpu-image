/* png.c -- PNG in the core: the bytes a file needs at most, the file
 * encoded into the caller's memory, and the file written to a path.
 *
 * The encoder is host code with no library behind it: a PNG row filter
 * chosen for each image, an LZ77 matcher, deflate with the fixed Huffman
 * codes (RFC 1951, block type 1) or, for data that those would make larger,
 * stored blocks, and the two checksums, CRC-32 and Adler-32. README.md,
 * "Design", says why.
 *
 * Its output is a function of the pixels alone, the same on every platform,
 * so the tests compare whole files with the references in test/reference.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* tools/bench_png.c defines PNG_ENCODER_ONLY and includes this file for the
 * encoder alone, which needs neither the GPU nor the runtime. */
#ifndef PNG_ENCODER_ONLY
#include "gpu_image_core_internal.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#endif

/* ---- deflate ---- */

#define WINDOW_SIZE 32768u
#define HASH_BITS   15
#define HASH_SIZE   (1u << HASH_BITS)
/* The shortest match the matcher takes. Deflate allows three bytes, but
 * positions are found by a hash of four: with three, the lists of earlier
 * positions are long and most of their entries lead nowhere, so the files
 * came out larger and took longer. */
#define MIN_MATCH   4u
#define MAX_MATCH   258u
/* How many earlier positions with the same hash are tried for one match.
 * The time of an encoding grows with it and the file shrinks; README.md,
 * "Design", has the numbers. */
#ifndef PNG_MAX_CHAIN
#define PNG_MAX_CHAIN 16
#elif PNG_MAX_CHAIN < 1
#error "PNG_MAX_CHAIN must be at least 1"
#endif

static const uint16_t length_base[29] = {
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const uint8_t length_extra[29] = {
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const uint16_t dist_base[30] = {
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const uint8_t dist_extra[30] = {
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

/* What goes out for each literal, length and distance: the bits in the order
 * they are written, and how many there are. A Huffman code goes out with
 * its highest bit first, so it is kept reversed; the extra bits of a length
 * or a distance follow their code. */
typedef struct {
  uint16_t literal[257];        /* a literal byte, and 256: the end of the block */
  uint8_t  literal_bits[257];
  uint16_t length[MAX_MATCH + 1];   /* a match's length: its code and extra bits */
  uint8_t  length_bits[MAX_MATCH + 1];
  uint8_t  dist_code_near[512]; /* the code of distance d: [d - 1] up to 512, */
  uint8_t  dist_code_far[256];  /* [(d - 1) >> 7] above */
  uint8_t  dist_code_rev[30];   /* the 5-bit code, reversed */
} code_tables;

/* The start of the work area: the matcher's tables, and the tables of the
 * codes and of the CRC, which png_encode() fills on every call. They take
 * a few microseconds, and so png_encode() keeps nothing between two calls
 * and shares nothing between two threads. (The functions of
 * gpu_image_core.h below keep the memory it works in: "The host buffers".)
 *
 * `head` has the last position of each hash plus one (0: none), and `prev`
 * the position before it with the same hash, for the positions of the
 * window. */
typedef struct {
  uint32_t    head[HASH_SIZE];
  uint32_t    prev[WINDOW_SIZE];
  uint32_t    crc[256];
  code_tables codes;
} encoder_tables;

static uint32_t reverse_bits(uint32_t code, int count) {
  uint32_t reversed = 0;
  for (int i = 0; i < count; i++) {
    reversed = (reversed << 1) | ((code >> i) & 1u);
  }
  return reversed;
}

/* The fixed code of a literal/length symbol, 0..287 (RFC 1951, 3.2.6),
 * reversed, and its length. */
static uint32_t fixed_code(uint32_t symbol, int *count) {
  if (symbol < 144)      { *count = 8; return reverse_bits(0x30 + symbol, 8); }
  else if (symbol < 256) { *count = 9; return reverse_bits(0x190 + (symbol - 144), 9); }
  else if (symbol < 280) { *count = 7; return reverse_bits(symbol - 256, 7); }
  else                   { *count = 8; return reverse_bits(0xC0 + (symbol - 280), 8); }
}

static void make_tables(encoder_tables *t) {
  code_tables *codes = &t->codes;
  int count;

  for (uint32_t symbol = 0; symbol <= 256; symbol++) {
    codes->literal[symbol] = (uint16_t)fixed_code(symbol, &count);
    codes->literal_bits[symbol] = (uint8_t)count;
  }
  for (uint32_t length = 3; length <= MAX_MATCH; length++) {
    int l = 28;
    uint32_t code;
    while (length_base[l] > length) l--;
    code = fixed_code(257 + (uint32_t)l, &count);
    codes->length[length] = (uint16_t)(code | ((length - length_base[l]) << count));
    codes->length_bits[length] = (uint8_t)(count + length_extra[l]);
  }
  for (uint32_t d = 0; d < 30; d++) {
    uint32_t first = dist_base[d];
    uint32_t last = first + (1u << dist_extra[d]) - 1;
    /* Above 512, a code covers a multiple of 128 distances. */
    for (uint32_t distance = first; distance <= last && distance <= 512; distance++) {
      codes->dist_code_near[distance - 1] = (uint8_t)d;
    }
    if (first > 512) {
      for (uint32_t i = (first - 1) >> 7; i <= (last - 1) >> 7; i++) {
        codes->dist_code_far[i] = (uint8_t)d;
      }
    }
    codes->dist_code_rev[d] = (uint8_t)reverse_bits(d, 5);
  }

  for (uint32_t n = 0; n < 256; n++) {
    uint32_t c = n;
    for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    t->crc[n] = c;
  }
}

typedef struct {
  uint8_t *out;
  size_t   at;
  uint64_t bits;    /* bits not yet written, lowest first */
  int      count;   /* how many: fewer than 32 between two calls */
} bit_writer;

/* Add the lowest `count` bits of `value`, at most 32 of them. Four bytes go
 * out at a time, lowest first; flush_bits() writes what is left. */
static inline void put_bits(bit_writer *w, uint32_t value, int count) {
  w->bits |= (uint64_t)value << w->count;
  w->count += count;
  if (w->count >= 32) {
    uint32_t v = (uint32_t)w->bits;
    w->out[w->at]     = (uint8_t)v;
    w->out[w->at + 1] = (uint8_t)(v >> 8);
    w->out[w->at + 2] = (uint8_t)(v >> 16);
    w->out[w->at + 3] = (uint8_t)(v >> 24);
    w->at += 4;
    w->bits >>= 32;
    w->count -= 32;
  }
}

/* Write the remaining bits, with zeros up to the next whole byte. */
static void flush_bits(bit_writer *w) {
  while (w->count > 0) {
    w->out[w->at++] = (uint8_t)w->bits;
    w->bits >>= 8;
    w->count -= 8;
  }
  w->bits = 0;
  w->count = 0;
}

static inline void put_literal(bit_writer *w, const code_tables *codes, uint32_t symbol) {
  put_bits(w, codes->literal[symbol], codes->literal_bits[symbol]);
}

static inline void put_match(bit_writer *w, const code_tables *codes,
                             uint32_t length, uint32_t distance) {
  uint32_t d = distance <= 512 ? codes->dist_code_near[distance - 1]
                               : codes->dist_code_far[(distance - 1) >> 7];
  put_bits(w, codes->length[length], codes->length_bits[length]);
  put_bits(w, codes->dist_code_rev[d] | ((distance - dist_base[d]) << 5), 5 + dist_extra[d]);
}

/* From single bytes, so that the result does not depend on the byte order. */
static inline uint32_t hash4(const uint8_t *p) {
  uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24);
  return (v * 0x9E3779B1u) >> (32 - HASH_BITS);
}

static inline void remember(encoder_tables *t, const uint8_t *data, uint32_t pos) {
  uint32_t h = hash4(data + pos);
  t->prev[pos & (WINDOW_SIZE - 1)] = t->head[h];
  t->head[h] = pos + 1;
}

/* How many bytes at `a` and at `b` are the same, up to `limit`. */
static inline uint32_t match_length(const uint8_t *a, const uint8_t *b, uint32_t limit) {
  uint32_t n = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__BYTE_ORDER__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  /* Eight bytes at a time: the lowest bit that differs is in the first byte
   * that differs. The result is the same as the loop's below. */
  while (n + 8 <= limit) {
    uint64_t x, y;
    memcpy(&x, a + n, 8);
    memcpy(&y, b + n, 8);
    if (x != y) return n + (uint32_t)(__builtin_ctzll(x ^ y) >> 3);
    n += 8;
  }
#endif
  while (n < limit && a[n] == b[n]) n++;
  return n;
}

/* A deflate block with the fixed codes is written in three steps:
 * deflate_begin(), deflate_bytes() for the bytes, deflate_end(). The image's
 * data is one call of deflate_bytes(). choose_filter() calls it for parts of
 * its sample, and deflate_skip() for the parts between them. */

static void deflate_begin(bit_writer *w, encoder_tables *t, uint8_t *out) {
  w->out = out;
  w->at = 0;
  w->bits = 0;
  w->count = 0;
  memset(t->head, 0, sizeof(t->head));
  put_bits(w, 1, 1);     /* the last block */
  put_bits(w, 1, 2);     /* fixed Huffman codes */
}

/* Write the bytes `from` to `to - 1` of `data`. A byte costs at most 9 bits.
 * Matches come from all the bytes that deflate_bytes() and deflate_skip()
 * have been given since deflate_begin(), which are the ones before `from`. */
static void deflate_bytes(bit_writer *w, encoder_tables *t, const uint8_t *data,
                          uint32_t from, uint32_t to) {
  const code_tables *codes = &t->codes;
  /* The positions before `hashable` have four bytes to hash. */
  uint32_t hashable = to - from >= MIN_MATCH ? to - (MIN_MATCH - 1) : from;
  uint32_t pos = from;

  while (pos < to) {
    uint32_t best_len = 0, best_dist = 0;

    if (pos < hashable) {
      uint32_t limit = to - pos < MAX_MATCH ? to - pos : MAX_MATCH;
      uint32_t cand = t->head[hash4(data + pos)];
      for (int chain = 0; cand != 0 && chain < PNG_MAX_CHAIN; chain++) {
        uint32_t at = cand - 1;
        uint32_t dist = pos - at;
        if (dist > WINDOW_SIZE) break;
        /* Only a longer match counts, and one must agree at best_len, so
         * that byte is looked at first: most candidates end there. */
        if (data[at + best_len] == data[pos + best_len]) {
          uint32_t n = match_length(data + at, data + pos, limit);
          if (n > best_len) {
            best_len = n;
            best_dist = dist;
            if (n == limit) break;
          }
        }
        cand = t->prev[at & (WINDOW_SIZE - 1)];
        /* An entry of `prev` that a newer position overwrote points forward. */
        if (cand != 0 && cand - 1 >= at) break;
      }
    }

    /* A match of four bytes costs at most 25 bits, and four literals 32. */
    if (best_len >= MIN_MATCH) {
      uint32_t stop = pos + best_len < hashable ? pos + best_len : hashable;
      put_match(w, codes, best_len, best_dist);
      for (uint32_t i = pos; i < stop; i++) remember(t, data, i);
      pos += best_len;
    }
    else {
      put_literal(w, codes, data[pos]);
      if (pos < hashable) remember(t, data, pos);
      pos++;
    }
  }
}

/* End the block, and return the bytes written since deflate_begin(). */
static size_t deflate_end(bit_writer *w, const encoder_tables *t) {
  put_literal(w, &t->codes, 256);
  flush_bits(w);
  return w->at;
}

/* The bytes of a zlib stream that holds `len` bytes in stored blocks: the
 * header, five bytes for each block of up to 65535 bytes, and the checksum. */
static size_t stored_size(uint32_t len) {
  return 2 + 5 * (((size_t)len + 65534) / 65535) + len + 4;
}

/* Write `data` (at least one byte) as one zlib stream (RFC 1950) and return
 * its size. The stream holds one deflate block with the fixed codes, or, when
 * that would be larger, as it is for noise, stored blocks. So the stream is
 * never more than len + len / 8 + 16 bytes. */
static size_t zlib_compress(const uint8_t *data, uint32_t len, encoder_tables *t, uint8_t *out) {
  bit_writer w;
  uint32_t s1 = 1, s2 = 0;
  size_t at = 2;

  out[0] = 0x78;   /* deflate, 32K window */
  out[1] = 0x01;   /* no dictionary; makes the two bytes a multiple of 31 */
  deflate_begin(&w, t, out + at);
  deflate_bytes(&w, t, data, 0, len);
  at += deflate_end(&w, t);

  if (at + 4 > stored_size(len)) {
    /* The bytes as they are. Block type 0: a last-block flag, the length and
     * its complement, lowest byte first. */
    at = 2;
    for (uint32_t pos = 0; pos < len; ) {
      uint32_t n = len - pos > 65535 ? 65535 : len - pos;
      out[at++] = pos + n == len ? 1 : 0;
      out[at++] = (uint8_t)n;
      out[at++] = (uint8_t)(n >> 8);
      out[at++] = (uint8_t)~n;
      out[at++] = (uint8_t)(~n >> 8);
      memcpy(out + at, data + pos, n);
      at += n;
      pos += n;
    }
  }

  /* Adler-32 of the uncompressed bytes, highest byte first. */
  for (uint32_t i = 0; i < len; ) {
    uint32_t stop = len - i > 5552 ? i + 5552 : len;
    for (; i < stop; i++) { s1 += data[i]; s2 += s1; }
    s1 %= 65521;
    s2 %= 65521;
  }
  out[at++] = (uint8_t)(s2 >> 8);
  out[at++] = (uint8_t)s2;
  out[at++] = (uint8_t)(s1 >> 8);
  out[at++] = (uint8_t)s1;
  return at;
}

/* ---- PNG ---- */

static void put_be32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)(v >> 16);
  p[2] = (uint8_t)(v >> 8);
  p[3] = (uint8_t)v;
}

/* Finish the chunk whose 8-byte header starts at `chunk` and whose data is
 * the `len` bytes after it: the length, the type and the CRC. Returns the
 * chunk's size. */
static size_t close_chunk(const encoder_tables *t, uint8_t *chunk, const char type[4],
                          uint32_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  put_be32(chunk, len);
  memcpy(chunk + 4, type, 4);
  for (size_t i = 4; i < (size_t)len + 8; i++) {
    crc = t->crc[(crc ^ chunk[i]) & 0xFFu] ^ (crc >> 8);
  }
  put_be32(chunk + 8 + len, ~crc);
  return (size_t)len + 12;
}

static inline uint8_t paeth(int a, int b, int c) {
  int p = a + b - c;
  int pa = p > a ? p - a : a - p;
  int pb = p > b ? p - b : b - p;
  int pc = p > c ? p - c : c - p;
  return (uint8_t)(pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
}

/* The filters the encoder uses (PNG, 9.2). Average, type 3, is not one of
 * them: on no picture that was measured did it give the smallest file. */
enum { FILTER_NONE = 0, FILTER_SUB = 1, FILTER_UP = 2, FILTER_PAETH = 4 };

/* Filter one row of `n` bytes into `out`. `up` is the row above, or NULL for
 * the first row, whose row above counts as zeros; a pixel has `bpp` bytes. */
static void filter_row(int type, const uint8_t *row, const uint8_t *up,
                       size_t n, size_t bpp, uint8_t *out) {
  size_t i;
  if (type == FILTER_UP && up) {
    for (i = 0; i < n; i++) out[i] = (uint8_t)(row[i] - up[i]);
  }
  else if (type == FILTER_PAETH && up) {
    /* Left of the first pixel are zeros, and then Paeth predicts the byte above. */
    for (i = 0; i < bpp; i++) out[i] = (uint8_t)(row[i] - up[i]);
    for (; i < n; i++) out[i] = (uint8_t)(row[i] - paeth(row[i - bpp], up[i], up[i - bpp]));
  }
  else if (type == FILTER_SUB || type == FILTER_PAETH) {
    /* With zeros above, Paeth predicts the byte to the left, as Sub does. */
    for (i = 0; i < bpp; i++) out[i] = row[i];
    for (; i < n; i++) out[i] = (uint8_t)(row[i] - row[i - bpp]);
  }
  else {
    /* None, and Up below a row of zeros. */
    memcpy(out, row, n);
  }
}

/* Filter the rows `first` to `first + count - 1` of an image whose filter is
 * `type`, each after its filter byte, and return the bytes written.
 *
 * The first row of the image has no row above, so Up would leave it as it
 * is. It gets Sub instead: where the rows are like the rows above them, the
 * pixels are mostly like the pixels to their left too. (Paeth is Sub there
 * by itself.) */
static size_t filter_rows(int type, const uint8_t *pixels, uint32_t first, uint32_t count,
                          size_t row_bytes, size_t bpp, uint8_t *out) {
  for (uint32_t y = first; y < first + count; y++) {
    const uint8_t *row = pixels + (size_t)y * row_bytes;
    int row_type = y == 0 && type == FILTER_UP ? FILTER_SUB : type;
    *out++ = (uint8_t)row_type;
    filter_row(row_type, row, y > 0 ? row - row_bytes : NULL, row_bytes, bpp, out);
    out += row_bytes;
  }
  return (size_t)count * (row_bytes + 1);
}

/* ---- the filter of an image ---- */

/* The image gets one filter: the one with which a sample of its rows
 * compresses best.
 *
 * One filter for the whole image, and not one for each row by the smallest
 * sum of absolute values, which is the usual rule: that rule suits an
 * encoder that builds Huffman codes, where small values get short codes.
 * With the fixed codes a byte costs 8 or 9 bits whatever it is, and only the
 * matches make a file smaller, so what counts is how well the filtered rows
 * repeat. Which filter that is depends on the picture, and the matcher is
 * the measure of it. */

/* The sample has at least this many bytes of filtered rows, and an image
 * that has fewer than four times as many is its own sample. */
#define PNG_SAMPLE_LEAST 8192u
/* Otherwise the sample is one row in this many, */
#define PNG_SAMPLE_ONE_IN 16u
/* in this many bands of rows spread over the picture. Several, so that a
 * band in a part unlike the rest, a black bar across a gradient, does not
 * decide alone. */
#define PNG_SAMPLE_BANDS 8u
/* The matcher is given this many bytes of the rows above a band, which are
 * not counted: the matches of a row come from the rows before it, and a
 * band that starts with nothing to match says too little about a picture
 * of few colours, whose filter is None. */
#define PNG_SAMPLE_BEFORE 8192u
/* A filter takes the place of an earlier candidate if its size is smaller
 * by more than one part in this many. */
#define PNG_SAMPLE_MARGIN 64u

/* In this order: of two that are equal, or nearly, the earlier is taken.
 * None is last, because it is the one that can be many times worse than the
 * others for the rows the sample did not see, as it is for a gradient. */
static const int filter_candidates[4] = { FILTER_PAETH, FILTER_SUB, FILTER_UP, FILTER_NONE };

#ifndef PNG_FILTER
/* Take the bytes `from` to `to - 1` of `data` as seen, without writing
 * them: later matches may come from them. */
static void deflate_skip(encoder_tables *t, const uint8_t *data, uint32_t from, uint32_t to) {
  uint32_t hashable = to - from >= MIN_MATCH ? to - (MIN_MATCH - 1) : from;
  for (uint32_t pos = from; pos < hashable; pos++) remember(t, data, pos);
}

/* For each candidate, an estimate of the bits the image compresses to: the
 * exact number if the sample is the whole image. `raw` has room for the
 * filtered image and `out` for its deflate block. */
static void sample_sizes(const uint8_t *pixels, uint32_t height, size_t row_bytes, size_t bpp,
                         encoder_tables *tables, uint8_t *raw, uint8_t *out, uint64_t sizes[4]) {
  size_t line = row_bytes + 1;
  uint32_t bands = PNG_SAMPLE_BANDS;
  uint32_t before = (uint32_t)((PNG_SAMPLE_BEFORE + line - 1) / line);
  uint32_t rows = height / PNG_SAMPLE_ONE_IN;
  uint32_t least = (uint32_t)((PNG_SAMPLE_LEAST + line - 1) / line);
  uint32_t span;

  if (rows < least) rows = least;
  if (rows < bands) bands = rows;
  rows = (rows + bands - 1) / bands;          /* in a band */
  span = height / bands;                      /* the rows a band stands for */

  for (int k = 0; k < 4; k++) {
    bit_writer w;
    uint32_t at;            /* bytes of `raw` filled */
    uint32_t next = rows;   /* the first row after the band before */
    uint64_t top;

    deflate_begin(&w, tables, out);
    if (rows * 4 > span) {
      /* More than a quarter of the rows would be in the sample. */
      at = (uint32_t)filter_rows(filter_candidates[k], pixels, 0, height, row_bytes, bpp, raw);
      deflate_bytes(&w, tables, raw, 0, at);
      sizes[k] = (uint64_t)deflate_end(&w, tables) * 8;
      continue;
    }

    /* The first rows, which have nothing above to match: they are counted
     * once. They cost more than other rows, and how much more depends on
     * the filter. */
    at = (uint32_t)filter_rows(filter_candidates[k], pixels, 0, rows, row_bytes, bpp, raw);
    deflate_bytes(&w, tables, raw, 0, at);
    top = (uint64_t)w.at * 8 + (uint64_t)w.count;

    /* The bands, each in the middle of its span: they stand for the rest. */
    for (uint32_t b = 0; b < bands; b++) {
      uint32_t first = b * span + (span - rows) / 2;
      uint32_t lead = first - next < before ? first - next : before;
      uint32_t start;
      at += (uint32_t)filter_rows(filter_candidates[k], pixels, first - lead, lead + rows,
                                  row_bytes, bpp, raw + at);
      start = at - (uint32_t)(rows * line);
      deflate_skip(tables, raw, start - (uint32_t)(lead * line), start);
      deflate_bytes(&w, tables, raw, start, at);
      next = first + rows;
    }
    sizes[k] = top + ((uint64_t)w.at * 8 + (uint64_t)w.count - top) * (height - rows) / (bands * rows);
  }
}
#endif

/* The filter of the image: None, Sub, Up or Paeth. */
static int choose_filter(const uint8_t *pixels, uint32_t height, size_t row_bytes, size_t bpp,
                         encoder_tables *tables, uint8_t *raw, uint8_t *out) {
#ifdef PNG_FILTER
#if PNG_FILTER != 0 && PNG_FILTER != 1 && PNG_FILTER != 2 && PNG_FILTER != 4
#error "PNG_FILTER must be 0 (None), 1 (Sub), 2 (Up) or 4 (Paeth)"
#endif
  /* For measuring one filter (tools/bench_png.c). */
  (void)pixels; (void)height; (void)row_bytes; (void)bpp; (void)tables; (void)raw; (void)out;
  return PNG_FILTER;
#else
  uint64_t sizes[4];
  int best = 0;
  sample_sizes(pixels, height, row_bytes, bpp, tables, raw, out, sizes);
  for (int k = 1; k < 4; k++) {
    if (sizes[k] + sizes[best] / PNG_SAMPLE_MARGIN < sizes[best]) best = k;
  }
  return filter_candidates[best];
#endif
}

static size_t png_work_size(size_t height, size_t row_bytes) {
  /* The tables and the filtered rows (one filter byte each). */
  return sizeof(encoder_tables) + height * (row_bytes + 1);
}

static size_t png_encode_bound(size_t height, size_t row_bytes) {
  size_t raw = height * (row_bytes + 1);
  /* Signature 8, IHDR 25, IDAT 12 + the zlib stream, IEND 12. */
  return 8 + 25 + 12 + (raw + raw / 8 + 16) + 12;
}

static size_t png_encode(const uint8_t *pixels, uint32_t width, uint32_t height,
                         uint32_t channels, uint8_t *work, uint8_t *out) {
  static const uint8_t signature[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
  size_t row_bytes = (size_t)width * channels;
  size_t raw_len;
  /* The tables first, where the work area is aligned for them. */
  encoder_tables *tables = (encoder_tables *)work;
  uint8_t *raw = work + sizeof(encoder_tables);
  size_t at = 0;
  uint8_t *chunk;
  size_t zlen;
  int filter;

  make_tables(tables);

  memcpy(out, signature, 8);
  at = 8;

  chunk = out + at;
  put_be32(chunk + 8, width);
  put_be32(chunk + 12, height);
  chunk[16] = 8;                                 /* bits per sample */
  chunk[17] = channels == 3 ? 2 : 0;             /* truecolor, or grayscale */
  chunk[18] = 0;                                 /* deflate */
  chunk[19] = 0;                                 /* the filters of PNG, 9.2 */
  chunk[20] = 0;                                 /* not interlaced */
  at += close_chunk(tables, chunk, "IHDR", 13);

  /* The sample is compressed into the room for the IDAT chunk, which the
   * whole image's data then takes. */
  chunk = out + at;
  filter = choose_filter(pixels, height, row_bytes, channels, tables, raw, chunk + 8);
  raw_len = filter_rows(filter, pixels, 0, height, row_bytes, channels, raw);
  zlen = zlib_compress(raw, (uint32_t)raw_len, tables, chunk + 8);
  at += close_chunk(tables, chunk, "IDAT", (uint32_t)zlen);

  at += close_chunk(tables, out + at, "IEND", 0);
  return at;
}

/* ---- The functions of gpu_image_core.h ---- */

#ifndef PNG_ENCODER_ONLY

/* The filtered image must fit one IDAT chunk and the matcher's 32-bit
 * positions, with room to spare. */
#define MAX_RAW_BYTES ((uint64_t)1 << 30)

typedef struct {
  uint32_t height, width, channels;
  size_t row_bytes;
} png_shape;

/* Check `image`, and find its shape. 0 or -1. Each failure returns -1
 * here, not img_shape_fail()'s value: that function is in another file, and
 * GCC, which cannot see that it returns -1, warned that the callers might
 * read `s` unset. */
static long shape_of(const gpu_core_buffer *image, png_shape *s) {
  static const char expected[] =
    "[height, width] (gray) or [height, width, 3] (RGB), with no extent of 0";
  long ndim;
  uint64_t height, width;

  if (img_array_check(image, GPU_CORE_DTYPE_UINT8, "the image") < 0) return -1;
  ndim = gpu_core_buffer_ndim(image);
  if (ndim == 2) {
    s->channels = 1;
  } else if (ndim == 3 && gpu_core_buffer_dim(image, 2) == 3) {
    s->channels = 3;
  } else {
    img_shape_fail(image, "the image", expected);
    return -1;
  }
  height = (uint64_t)gpu_core_buffer_dim(image, 0);
  width = (uint64_t)gpu_core_buffer_dim(image, 1);
  if (height == 0 || width == 0) {
    img_shape_fail(image, "the image", expected);
    return -1;
  }
  if (height > MAX_RAW_BYTES / (width * s->channels + 1)) {
    img_shape_fail(image, "the image", "at most 1 GiB of pixels");
    return -1;
  }
  s->height = (uint32_t)height;
  s->width = (uint32_t)width;
  s->row_bytes = (size_t)width * s->channels;
  return 0;
}

/* ---- The host buffers ----
 *
 * Encoding a file takes three buffers of host memory: the pixels, copied out
 * of the device buffer, the work area (png_work_size()), and, for
 * gpu_img_png_write(), the file. They are kept from one call to the next,
 * grown to the largest image so far, while the three take at most
 * KEPT_LIMIT bytes; a larger image gets buffers of its own, which are freed
 * when the call returns. A program that writes a file in every frame, as
 * Example 1 does, then allocates nothing after the first frame. Buffers
 * that each call allocated and freed cost 0.14 ms a frame on a Raspberry
 * Pi 5: glibc gave the freed memory back to the system (it trimmed the
 * heap), and the next frame faulted the pages in again. The binding for
 * mruby kept them as Strings until the GC freed them, before the core.
 *
 * The kept buffers are process-wide state, as the runtime core's context
 * is: the core is not for concurrent use from several threads, and two
 * mrb_states in one process share them. gpu_img_shutdown() frees them
 * (img_png_release()). */
#define KEPT_LIMIT ((size_t)32 << 20)    /* 32 MiB for the three */

enum { BUF_PIXELS, BUF_WORK, BUF_FILE, BUF_COUNT };

static uint8_t *kept[BUF_COUNT];
static size_t kept_size[BUF_COUNT];

/* The buffers of one call. */
typedef struct {
  uint8_t *p[BUF_COUNT];
  int own;    /* 1: this call's own, freed by buffers_end() */
} png_buffers;

static long no_memory(const png_shape *s) {
  return gpu_core_fail(GPU_CORE_NO_MEMORY, "no host memory to encode a PNG file of %u x %u pixels",
                       (unsigned)s->width, (unsigned)s->height);
}

/* Buffers of size[k] bytes for each k with size[k] > 0 (a file that goes
 * to the caller's memory needs no BUF_FILE): the kept ones, those that are
 * too small grown first, when the three then take at most KEPT_LIMIT
 * bytes, else new ones. A buffer grows by a new allocation, and the old one
 * is freed only when every allocation has succeeded, so on failure the kept
 * buffers are as they were. 0, or -1 (GPU_CORE_NO_MEMORY). */
static long buffers_begin(png_buffers *b, const size_t size[BUF_COUNT], const png_shape *s) {
  uint8_t *grown[BUF_COUNT] = {NULL, NULL, NULL};
  size_t total = 0;
  int keep = 1;
  int k;

  for (k = 0; k < BUF_COUNT; k++) {
    size_t need = size[k] > kept_size[k] ? size[k] : kept_size[k];
    /* Each term is at most KEPT_LIMIT here, so the sum cannot wrap. */
    if (need > KEPT_LIMIT || total + need > KEPT_LIMIT) keep = 0;
    else total += need;
    b->p[k] = NULL;
  }
  if (!keep) {
    b->own = 1;
    for (k = 0; k < BUF_COUNT; k++) {
      if (size[k] == 0) continue;
      b->p[k] = (uint8_t *)malloc(size[k]);
      if (!b->p[k]) {
        while (--k >= 0) free(b->p[k]);
        return no_memory(s);
      }
    }
    return 0;
  }
  for (k = 0; k < BUF_COUNT; k++) {
    if (size[k] <= kept_size[k]) continue;
    grown[k] = (uint8_t *)malloc(size[k]);
    if (!grown[k]) {
      while (--k >= 0) free(grown[k]);
      return no_memory(s);
    }
  }
  b->own = 0;
  for (k = 0; k < BUF_COUNT; k++) {
    if (grown[k]) {
      free(kept[k]);
      kept[k] = grown[k];
      kept_size[k] = size[k];
    }
    if (size[k] > 0) b->p[k] = kept[k];
  }
  return 0;
}

static void buffers_end(png_buffers *b) {
  int k;
  if (!b->own) return;
  for (k = 0; k < BUF_COUNT; k++) free(b->p[k]);
}

void img_png_release(void) {
  int k;
  for (k = 0; k < BUF_COUNT; k++) {
    free(kept[k]);
    kept[k] = NULL;
    kept_size[k] = 0;
  }
}

/* Encode `image`, of shape `s`, into `out`, which has room for
 * png_encode_bound() bytes, with b->p[BUF_PIXELS] and b->p[BUF_WORK]. The
 * bytes written, or -1. */
static int64_t encode(gpu_core_buffer *image, const png_shape *s, const png_buffers *b, uint8_t *out) {
  const size_t pixel_bytes = (size_t)s->height * s->row_bytes;
  const uint8_t *pixels;

  /* Copy the pixels out and unmap at once. The encoder reads every pixel
   * several times, and reading mapped device memory can be slow. */
  pixels = (const uint8_t *)gpu_core_buffer_map(image);   /* waits for the GPU */
  if (!pixels) return -1;
  memcpy(b->p[BUF_PIXELS], pixels, pixel_bytes);
  gpu_core_buffer_unmap(image);
  return (int64_t)png_encode(b->p[BUF_PIXELS], s->width, s->height, s->channels, b->p[BUF_WORK], out);
}

int64_t gpu_img_png_bound(const gpu_core_buffer *image) {
  png_shape s;
  if (shape_of(image, &s) < 0) return -1;
  return (int64_t)png_encode_bound(s.height, s.row_bytes);
}

int64_t gpu_img_png_encode(gpu_core_buffer *image, void *out, int64_t size) {
  png_shape s;
  int64_t bound;
  if (shape_of(image, &s) < 0) return -1;
  bound = (int64_t)png_encode_bound(s.height, s.row_bytes);
  if (!out || size < bound) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "gpu_img_png_encode: room for %lld bytes, and the file may need %lld "
                         "(gpu_img_png_bound)",
                         out ? (long long)size : 0LL, (long long)bound);
  }
  {
    const size_t sizes[BUF_COUNT] = {(size_t)s.height * s.row_bytes, png_work_size(s.height, s.row_bytes), 0};
    png_buffers b;
    int64_t len;
    if (buffers_begin(&b, sizes, &s) < 0) return -1;
    len = encode(image, &s, &b, (uint8_t *)out);
    buffers_end(&b);
    return len;
  }
}

/* write_png writes the file with POSIX calls, on all but Windows. */
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Write `len` bytes to the file at `path`. 0, or -1 with errno set. */
static int write_file(const char *path, const uint8_t *p, size_t len) {
#ifndef _WIN32
  /* The new bytes go over the old ones, and then the file is cut to their
   * length; it is not opened with O_TRUNC. On ext4 (auto_da_alloc, the
   * default), closing a file that was truncated to 0 starts writing it to
   * the disk, and the next truncation waits until that write has ended: a
   * program that writes the same file in every frame waited for a slow SD
   * card for 0.1 to 1.5 s (mruby-gpu-examples#11). POSIX calls, not
   * mruby-io, so the gem still needs no mruby-io. */
  size_t left = len;
  struct stat st;
  int fd = open(path, O_WRONLY | O_CREAT, 0666);
  if (fd < 0) return -1;
  while (left > 0) {
    ssize_t n = write(fd, p, left);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) goto fail_fd;
    if (n == 0) { errno = EIO; goto fail_fd; }
    p += n;
    left -= (size_t)n;
  }
  /* Only a regular file has a length to cut: a FIFO or /dev/stdout is
   * only written to. */
  if (fstat(fd, &st) != 0) goto fail_fd;
  if (S_ISREG(st.st_mode) && st.st_size > (off_t)len && ftruncate(fd, (off_t)len) != 0) goto fail_fd;
  if (close(fd) != 0) return -1;
  return 0;

fail_fd:
  {
    int err = errno;
    close(fd);
    errno = err;
  }
  return -1;
#else
  /* C stdio, so the gem needs no mruby-io. */
  FILE *fp = fopen(path, "wb");
  size_t written;
  int failed;
  if (!fp) return -1;
  written = fwrite(p, 1, len, fp);
  failed = written != len;
  if (fclose(fp) != 0) failed = 1;
  return failed ? -1 : 0;
#endif
}

int64_t gpu_img_png_write(gpu_core_buffer *image, const char *path) {
  png_shape s;
  png_buffers b;
  int64_t len;

  if (shape_of(image, &s) < 0) return -1;
  if (!path) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_img_png_write: no path (NULL)");
  {
    const size_t sizes[BUF_COUNT] = {(size_t)s.height * s.row_bytes, png_work_size(s.height, s.row_bytes),
                                     png_encode_bound(s.height, s.row_bytes)};
    if (buffers_begin(&b, sizes, &s) < 0) return -1;
  }
  len = encode(image, &s, &b, b.p[BUF_FILE]);
  if (len >= 0 && write_file(path, b.p[BUF_FILE], (size_t)len) != 0) {
    /* The record keeps errno as it is now: Errno::ENOENT and the like where
     * the form has them. */
    len = gpu_core_fail(GPU_CORE_IO, "%s", path);
  }
  buffers_end(&b);
  return len;
}

#endif /* PNG_ENCODER_ONLY */
