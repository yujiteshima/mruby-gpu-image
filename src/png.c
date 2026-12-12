/* png.c -- GPU::Image.encode_png and GPU::Image.write_png.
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
 * encoder alone, which needs nothing of mruby. */
#ifndef PNG_ENCODER_ONLY
#include "image_internal.h"
#include <mruby/error.h>
#include <errno.h>
#include <stdio.h>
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
#endif

/* The matcher's tables, in the work area before the filtered rows. `head`
 * has the last position of each hash plus one (0: none), and `prev` the
 * position before it with the same hash, for the positions of the window. */
typedef struct {
  uint32_t head[HASH_SIZE];
  uint32_t prev[WINDOW_SIZE];
} match_tables;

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

/* What goes out for each literal, length and distance, worked out once: the
 * bits in the order they are written, and how many there are. A Huffman code
 * goes out with its highest bit first, so it is kept reversed; the extra
 * bits of a length or a distance follow their code. */
typedef struct {
  uint16_t literal[257];        /* a literal byte, and 256: the end of the block */
  uint8_t  literal_bits[257];
  uint16_t length[MAX_MATCH + 1];   /* a match's length: its code and extra bits */
  uint8_t  length_bits[MAX_MATCH + 1];
  uint8_t  dist_code_near[512]; /* the code of distance d: [d - 1] below 513, */
  uint8_t  dist_code_far[256];  /* [(d - 1) >> 7] above */
  uint8_t  dist_code_rev[30];   /* the 5-bit code, reversed */
  int      ready;
} code_tables;

static code_tables codes;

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

/* Fill `codes`. Every call writes the same values, so two threads that both
 * find it not ready do no harm. */
static void make_code_tables(void) {
  int count;
  for (uint32_t symbol = 0; symbol <= 256; symbol++) {
    codes.literal[symbol] = (uint16_t)fixed_code(symbol, &count);
    codes.literal_bits[symbol] = (uint8_t)count;
  }
  for (uint32_t length = MIN_MATCH; length <= MAX_MATCH; length++) {
    int l = 28;
    uint32_t code;
    while (length_base[l] > length) l--;
    code = fixed_code(257 + (uint32_t)l, &count);
    codes.length[length] = (uint16_t)(code | ((length - length_base[l]) << count));
    codes.length_bits[length] = (uint8_t)(count + length_extra[l]);
  }
  for (uint32_t distance = 1; distance <= WINDOW_SIZE; distance++) {
    int d = 29;
    while (dist_base[d] > distance) d--;
    /* Above 512, a code covers a multiple of 128 distances. */
    if (distance <= 512) codes.dist_code_near[distance - 1] = (uint8_t)d;
    else                 codes.dist_code_far[(distance - 1) >> 7] = (uint8_t)d;
  }
  for (uint32_t d = 0; d < 30; d++) codes.dist_code_rev[d] = (uint8_t)reverse_bits(d, 5);
  codes.ready = 1;
}

static inline void put_literal(bit_writer *w, uint32_t symbol) {
  put_bits(w, codes.literal[symbol], codes.literal_bits[symbol]);
}

static inline void put_match(bit_writer *w, uint32_t length, uint32_t distance) {
  uint32_t d = distance <= 512 ? codes.dist_code_near[distance - 1]
                               : codes.dist_code_far[(distance - 1) >> 7];
  put_bits(w, codes.length[length], codes.length_bits[length]);
  put_bits(w, codes.dist_code_rev[d] | ((distance - dist_base[d]) << 5), 5 + dist_extra[d]);
}

/* From single bytes, so that the result does not depend on the byte order. */
static inline uint32_t hash4(const uint8_t *p) {
  uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24);
  return (v * 0x9E3779B1u) >> (32 - HASH_BITS);
}

static inline void remember(match_tables *t, const uint8_t *data, uint32_t pos) {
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

/* The bytes of a zlib stream that holds `len` bytes in stored blocks: the
 * header, five bytes for each block of up to 65535 bytes, and the checksum. */
static size_t stored_size(uint32_t len) {
  return 2 + 5 * (((size_t)len + 65534) / 65535) + len + 4;
}

/* Write the bytes of `data` from `start` on as one deflate block with the
 * fixed codes, the last of its stream, and return its size in bytes. A byte
 * costs at most 9 bits, so that is never more than (len - start) * 9 / 8 + 2.
 *
 * The bytes before `start` are not written, but matches may reach back into
 * them. The image's data is written with a `start` of 0; choose_filter() has
 * the other use. */
static size_t deflate_fixed(const uint8_t *data, uint32_t start, uint32_t len,
                            match_tables *t, uint8_t *out) {
  bit_writer w = { out, 0, 0, 0 };
  /* The positions before `hashable` have four bytes to hash. */
  uint32_t hashable = len >= MIN_MATCH ? len - (MIN_MATCH - 1) : 0;
  uint32_t pos;

  if (!codes.ready) make_code_tables();
  memset(t->head, 0, sizeof(t->head));
  for (pos = 0; pos < start && pos < hashable; pos++) remember(t, data, pos);
  pos = start;

  put_bits(&w, 1, 1);     /* the last block */
  put_bits(&w, 1, 2);     /* fixed Huffman codes */

  while (pos < len) {
    uint32_t best_len = 0, best_dist = 0;

    if (pos < hashable) {
      uint32_t limit = len - pos < MAX_MATCH ? len - pos : MAX_MATCH;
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
      put_match(&w, best_len, best_dist);
      for (uint32_t i = pos; i < stop; i++) remember(t, data, i);
      pos += best_len;
    }
    else {
      put_literal(&w, data[pos]);
      if (pos < hashable) remember(t, data, pos);
      pos++;
    }
  }
  put_literal(&w, 256);                   /* end of block */
  flush_bits(&w);
  return w.at;
}

/* Write `data` (at least one byte) as one zlib stream (RFC 1950) and return
 * its size. The stream holds one deflate block with the fixed codes, or, when
 * that would be larger, as it is for noise, stored blocks. So the stream is
 * never more than len + len / 8 + 16 bytes. */
static size_t zlib_compress(const uint8_t *data, uint32_t len, match_tables *t, uint8_t *out) {
  uint32_t s1 = 1, s2 = 0;
  size_t at = 2;

  out[0] = 0x78;   /* deflate, 32K window */
  out[1] = 0x01;   /* no dictionary; makes the two bytes a multiple of 31 */
  at += deflate_fixed(data, 0, len, t, out + at);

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

static uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
  static uint32_t table[256];
  if (table[1] == 0) {
    for (uint32_t n = 0; n < 256; n++) {
      uint32_t c = n;
      for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[n] = c;
    }
  }
  for (size_t i = 0; i < len; i++) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  return crc;
}

static void put_be32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)(v >> 16);
  p[2] = (uint8_t)(v >> 8);
  p[3] = (uint8_t)v;
}

/* Finish the chunk whose 8-byte header starts at `chunk` and whose data is
 * the `len` bytes after it: the length, the type and the CRC. Returns the
 * chunk's size. */
static size_t close_chunk(uint8_t *chunk, const char type[4], uint32_t len) {
  put_be32(chunk, len);
  memcpy(chunk + 4, type, 4);
  put_be32(chunk + 8 + len, ~crc32_update(0xFFFFFFFFu, chunk + 4, (size_t)len + 4));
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

/* Filter the rows `first` to `first + count - 1` with `type`, each after its
 * filter byte, and return the bytes written. */
static size_t filter_rows(int type, const uint8_t *pixels, uint32_t first, uint32_t count,
                          size_t row_bytes, size_t bpp, uint8_t *out) {
  for (uint32_t y = first; y < first + count; y++) {
    const uint8_t *row = pixels + (size_t)y * row_bytes;
    *out++ = (uint8_t)type;
    filter_row(type, row, y > 0 ? row - row_bytes : NULL, row_bytes, bpp, out);
    out += row_bytes;
  }
  return (size_t)count * (row_bytes + 1);
}

/* Choose the image's filter: the one with which a sample of the rows
 * compresses best, None, Sub, Up or Paeth.
 *
 * One filter for the whole image, and not one for each row by the smallest
 * sum of absolute values, which is the usual rule: that rule suits an
 * encoder that builds Huffman codes, where small values get short codes.
 * With the fixed codes a byte costs 8 or 9 bits whatever it is, and only the
 * matches make a file smaller, so what counts is how well the filtered rows
 * repeat. Which filter that is depends on the picture, and the matcher is
 * the measure of it.
 *
 * The sample is a band of rows in the middle of each 256 rows: a sixteenth
 * of the rows, at least 8 and at most 16 in a band. The matcher has also seen
 * the rows above a band, as far as a match can reach, without their being
 * counted: a band on its own is not what the rows of a picture are like,
 * because the matches of a row come from the rows before it. A picture of
 * few colours repeats what is far above more than a sample that starts cold
 * can show.
 *
 * `raw` has room for the filtered image and `out` for its deflate block. */
static int choose_filter(const uint8_t *pixels, uint32_t height, size_t row_bytes, size_t bpp,
                         match_tables *tables, uint8_t *raw, uint8_t *out) {
#ifdef PNG_FILTER
  /* For measuring one filter (tools/bench_png.c). */
  return PNG_FILTER;
#else
  /* Paeth before Up: where the two are equal, as for rows that are all the
   * same, Paeth is the better one for the first row, which the sample
   * leaves out. There it is Sub, and Up is None. */
  static const int candidates[4] = { FILTER_NONE, FILTER_SUB, FILTER_PAETH, FILTER_UP };
  uint32_t bands = height / 256 ? height / 256 : 1;
  uint32_t span = height / bands;              /* the rows a band stands for */
  uint32_t band = span / 16 < 8 ? 8 : span / 16 > 16 ? 16 : span / 16;
  /* The rows that hold the window, which is as far back as a match reaches. */
  uint32_t reach = (uint32_t)(WINDOW_SIZE / (row_bytes + 1)) + 1;
  int best = FILTER_NONE;
  size_t best_size = SIZE_MAX;

  if (band > span) band = span;
  for (int k = 0; k < 4; k++) {
    size_t size = 0;
    for (uint32_t b = 0; b < bands; b++) {
      uint32_t first = b * span + (span - band) / 2;
      uint32_t before = first < reach ? first : reach;
      size_t len = filter_rows(candidates[k], pixels, first - before, before + band,
                               row_bytes, bpp, raw);
      size += deflate_fixed(raw, (uint32_t)(before * (row_bytes + 1)), (uint32_t)len, tables, out);
    }
    if (size < best_size) {   /* the earlier filter where two are equal */
      best_size = size;
      best = candidates[k];
    }
  }
  return best;
#endif
}

size_t png_work_size(size_t height, size_t row_bytes) {
  /* The tables and the filtered rows (one filter byte each). */
  return sizeof(match_tables) + height * (row_bytes + 1);
}

size_t png_encode_bound(size_t height, size_t row_bytes) {
  size_t raw = height * (row_bytes + 1);
  /* Signature 8, IHDR 25, IDAT 12 + the zlib stream, IEND 12. */
  return 8 + 25 + 12 + (raw + raw / 8 + 16) + 12;
}

size_t png_encode(const uint8_t *pixels, uint32_t width, uint32_t height,
                  uint32_t channels, uint8_t *work, uint8_t *out) {
  static const uint8_t signature[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
  size_t row_bytes = (size_t)width * channels;
  size_t raw_len;
  /* The tables first, where the work area is aligned for them. */
  match_tables *tables = (match_tables *)work;
  uint8_t *raw = work + sizeof(match_tables);
  size_t at = 0;
  uint8_t *chunk;
  size_t zlen;
  int filter;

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
  at += close_chunk(chunk, "IHDR", 13);

  /* The sample is compressed into the room for the IDAT chunk, which the
   * whole image's data then takes. */
  chunk = out + at;
  filter = choose_filter(pixels, height, row_bytes, channels, tables, raw, chunk + 8);
  raw_len = filter_rows(filter, pixels, 0, height, row_bytes, channels, raw);
  zlen = zlib_compress(raw, (uint32_t)raw_len, tables, chunk + 8);
  at += close_chunk(chunk, "IDAT", (uint32_t)zlen);

  at += close_chunk(out + at, "IEND", 0);
  return at;
}

/* ---- Ruby ---- */

#ifndef PNG_ENCODER_ONLY

/* The filtered image must fit one IDAT chunk and the matcher's 32-bit
 * positions, with room to spare. */
#define MAX_RAW_BYTES ((size_t)1 << 30)

/* Encode `img` and return the file as a String. */
static mrb_value encode(mrb_state *mrb, mrb_value img) {
  gpu_rt_buffer *buf = image_array_arg(mrb, img, GPU_RT_DTYPE_UINT8, "UInt8", "the image");
  static const char expected[] =
    "[height, width] (gray) or [height, width, 3] (RGB), with no extent of 0";
  uint32_t shape[GPU_RT_MAX_DIMS];
  uint32_t ndim = gpu_rt_buffer_ndim(mrb, buf);
  uint32_t channels;
  size_t row_bytes, len;
  mrb_value host, work, out;
  const uint8_t *pixels;

  gpu_rt_buffer_shape(mrb, buf, shape);
  if (ndim == 2) channels = 1;
  else if (ndim == 3 && shape[2] == 3) channels = 3;
  else image_shape_error(mrb, buf, "the image", expected);
  if (shape[0] == 0 || shape[1] == 0) image_shape_error(mrb, buf, "the image", expected);

  row_bytes = (size_t)shape[1] * channels;
  if (shape[0] > MAX_RAW_BYTES / (row_bytes + 1)) {
    image_shape_error(mrb, buf, "the image", "at most 1 GiB of pixels");
  }

  /* The three areas are Strings, so the GC frees them whatever raises below. */
  host = mrb_str_new_capa(mrb, (mrb_int)(shape[0] * row_bytes));
  work = mrb_str_new_capa(mrb, (mrb_int)png_work_size(shape[0], row_bytes));
  out = mrb_str_new_capa(mrb, (mrb_int)png_encode_bound(shape[0], row_bytes));

  /* Copy the pixels out and unmap at once. The encoder reads every pixel
   * several times, and reading mapped device memory can be slow. */
  pixels = (const uint8_t *)gpu_rt_buffer_map(mrb, buf);   /* waits for the GPU */
  memcpy(RSTRING_PTR(host), pixels, shape[0] * row_bytes);
  gpu_rt_buffer_unmap(mrb, buf);

  len = png_encode((const uint8_t *)RSTRING_PTR(host), shape[1], shape[0], channels,
                   (uint8_t *)RSTRING_PTR(work), (uint8_t *)RSTRING_PTR(out));

  mrb_str_resize(mrb, out, (mrb_int)len);
  return out;
}

mrb_value image_encode_png(mrb_state *mrb, mrb_value self) {
  mrb_value img;
  mrb_get_args(mrb, "o", &img);
  return encode(mrb, img);
}

mrb_value image_write_png(mrb_state *mrb, mrb_value self) {
  const char *path;
  mrb_value img, png;
  FILE *fp;
  size_t len, written;
  int failed;

  mrb_get_args(mrb, "zo", &path, &img);
  png = encode(mrb, img);
  len = (size_t)RSTRING_LEN(png);

  /* C stdio, so the gem needs no mruby-io. */
  fp = fopen(path, "wb");
  if (!fp) goto fail;
  written = fwrite(RSTRING_PTR(png), 1, len, fp);
  failed = written != len;
  if (fclose(fp) != 0) failed = 1;
  if (failed) goto fail;
  return mrb_int_value(mrb, (mrb_int)len);

fail:
  {
    /* Errno::ENOENT and the like where the build has them (mruby-errno);
     * a RuntimeError with the same words otherwise. */
    int err = errno;
    if (mrb_class_defined(mrb, "SystemCallError")) {
      errno = err;
      mrb_sys_fail(mrb, path);
    }
    mrb_raisef(mrb, E_RUNTIME_ERROR, "%s - %s", strerror(err), path);
  }
  return mrb_nil_value();   /* not reached */
}

#endif /* PNG_ENCODER_ONLY */
