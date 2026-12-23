/* png_read.c -- PNG decoding in the core: decode an 8-bit or 16-bit
 * grayscale, RGB, or RGBA PNG from memory or a file into a GPU::UInt8 or
 * GPU::UInt16 buffer.
 *
 * Self-contained plain C with no mruby, Spinel, Vulkan, zlib or libpng
 * headers: CRC-32, PNG chunk parsing, RFC 1950 zlib header and Adler-32,
 * RFC 1951 DEFLATE inflate (stored, fixed Huffman and dynamic Huffman blocks),
 * and all five PNG scanline filters (None, Sub, Up, Average, Paeth).
 */
#include "gpu_image_core_internal.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Maximum uncompressed filtered scanline bytes (matches png.c's 1 GiB cap)
 * and maximum encoded PNG file size accepted by read_png/decode. */
#define MAX_DECODE_RAW_BYTES  ((uint64_t)1 << 30)
#define MAX_PNG_FILE_BYTES    ((size_t)1 << 30)

/* ---- Byte-order and checksum helpers ---- */

static inline uint32_t get_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
         ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static void make_crc_table(uint32_t table[256]) {
  for (uint32_t n = 0; n < 256; n++) {
    uint32_t c = n;
    for (int k = 0; k < 8; k++) {
      c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    table[n] = c;
  }
}

static uint32_t crc32_bytes(const uint32_t table[256], const uint8_t *p, size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  }
  return ~crc;
}

static uint32_t adler32_bytes(const uint8_t *p, size_t len) {
  uint32_t s1 = 1, s2 = 0;
  size_t i = 0;
  while (i < len) {
    size_t stop = len - i > 5552 ? i + 5552 : len;
    for (; i < stop; i++) {
      s1 += p[i];
      s2 += s1;
    }
    s1 %= 65521u;
    s2 %= 65521u;
  }
  return (s2 << 16) | s1;
}

/* ---- RFC 1951 DEFLATE inflate ---- */

#define HUFF_MAX_BITS  15
#define HUFF_FAST_BITS 9
#define HUFF_FAST_SIZE (1u << HUFF_FAST_BITS)
#define HUFF_MAX_SYMS  288

typedef struct {
  const uint8_t *data;
  size_t len;
  size_t pos;       /* next unread byte */
  uint64_t bits;    /* buffered bits, LSB first */
  int count;        /* valid bits currently in `bits` */
} bit_reader;

static void br_init(bit_reader *br, const uint8_t *data, size_t len) {
  br->data = data;
  br->len = len;
  br->pos = 0;
  br->bits = 0;
  br->count = 0;
}

static inline void br_fill(bit_reader *br, int n) {
  while (br->count < n && br->pos < br->len) {
    br->bits |= (uint64_t)br->data[br->pos++] << br->count;
    br->count += 8;
  }
}

static inline int br_read_bits(bit_reader *br, int n, uint32_t *out) {
  if (n == 0) {
    *out = 0;
    return 0;
  }
  br_fill(br, n);
  if (br->count < n) {
    *out = 0;
    return -1;
  }
  *out = (uint32_t)(br->bits & ((1ULL << n) - 1u));
  br->bits >>= n;
  br->count -= n;
  return 0;
}

/* Discard remaining bits of the current byte and rewind any prefetched whole
 * bytes back to `br->pos`, so `br->pos` is the exact next byte offset. */
static void br_align_byte(bit_reader *br) {
  int skip = br->count & 7;
  br->bits >>= skip;
  br->count -= skip;
  br->pos -= (size_t)(br->count >> 3);
  br->bits = 0;
  br->count = 0;
}

typedef struct {
  uint16_t count[HUFF_MAX_BITS + 1];
  uint16_t symbol[HUFF_MAX_SYMS];
  uint16_t fast[HUFF_FAST_SIZE];   /* (len << 9) | sym, or 0 for slow path */
  int max_bits;
} huff_tree;

static uint32_t reverse_bits(uint32_t code, int len) {
  uint32_t rev = 0;
  for (int i = 0; i < len; i++) {
    rev = (rev << 1) | ((code >> i) & 1u);
  }
  return rev;
}

static int huff_build(huff_tree *tree, const uint8_t *lengths, uint32_t num_syms,
                      int allow_empty, int allow_single) {
  uint32_t next_code[HUFF_MAX_BITS + 1];
  uint16_t offs[HUFF_MAX_BITS + 1];
  uint32_t total = 0;
  int max_bits = 0;
  int left = 1;

  memset(tree->count, 0, sizeof(tree->count));
  memset(tree->fast, 0, sizeof(tree->fast));
  tree->max_bits = 0;

  if (num_syms > HUFF_MAX_SYMS) return -1;

  for (uint32_t i = 0; i < num_syms; i++) {
    uint8_t len = lengths[i];
    if (len > HUFF_MAX_BITS) return -1;
    if (len > 0) {
      tree->count[len]++;
      total++;
      if ((int)len > max_bits) max_bits = (int)len;
    }
  }

  if (total == 0) {
    return allow_empty ? 0 : -1;
  }

  for (int len = 1; len <= HUFF_MAX_BITS; len++) {
    left = (left << 1) - (int)tree->count[len];
    if (left < 0) return -1; /* oversubscribed */
  }
  if (left > 0) {
    if (!(allow_single && total == 1 && tree->count[1] == 1)) {
      return -1; /* incomplete */
    }
  }

  {
    uint32_t code = 0;
    uint16_t off = 0;
    next_code[0] = 0;
    offs[0] = 0;
    for (int len = 1; len <= HUFF_MAX_BITS; len++) {
      next_code[len] = code;
      code = (code + tree->count[len]) << 1;
      offs[len] = off;
      off = (uint16_t)(off + tree->count[len]);
    }
  }

  for (uint32_t sym = 0; sym < num_syms; sym++) {
    int len = lengths[sym];
    if (len == 0) continue;
    tree->symbol[offs[len]++] = (uint16_t)sym;
    {
      uint32_t c = next_code[len]++;
      if (len <= HUFF_FAST_BITS) {
        uint32_t rev = reverse_bits(c, len);
        uint32_t step = 1u << len;
        uint16_t entry = (uint16_t)(((uint32_t)len << 9) | sym);
        for (uint32_t idx = rev; idx < HUFF_FAST_SIZE; idx += step) {
          tree->fast[idx] = entry;
        }
      }
    }
  }

  tree->max_bits = max_bits;
  return 0;
}

static inline int huff_decode(bit_reader *br, const huff_tree *tree, uint32_t *sym_out) {
  if (tree->max_bits == 0) {
    *sym_out = 0;
    return -1;
  }
  br_fill(br, HUFF_MAX_BITS);
  {
    uint16_t entry = tree->fast[br->bits & (HUFF_FAST_SIZE - 1u)];
    if (entry != 0) {
      int len = entry >> 9;
      if (br->count < len) {
        *sym_out = 0;
        return -1;
      }
      br->bits >>= len;
      br->count -= len;
      *sym_out = entry & 511u;
      return 0;
    }
  }

  /* Slow path for code lengths > HUFF_FAST_BITS (10..15) or invalid codes. */
  {
    uint32_t code = 0;
    uint32_t first = 0;
    uint32_t index = 0;
    for (int len = 1; len <= tree->max_bits; len++) {
      uint32_t bit;
      if (br_read_bits(br, 1, &bit) < 0) {
        *sym_out = 0;
        return -1;
      }
      code = (code << 1) | bit;
      {
        uint32_t cnt = tree->count[len];
        if (code < first + cnt) {
          *sym_out = tree->symbol[index + (code - first)];
          return 0;
        }
        index += cnt;
        first = (first + cnt) << 1;
      }
    }
  }
  *sym_out = 0;
  return -1;
}

static const uint16_t inf_len_base[29] = {
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const uint8_t inf_len_extra[29] = {
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
static const uint16_t inf_dist_base[30] = {
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const uint8_t inf_dist_extra[30] = {
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

static long inflate_huffman_block(bit_reader *br, const huff_tree *litlen, const huff_tree *dist,
                                  uint8_t *out, size_t out_len, size_t *out_pos_io) {
  size_t out_pos = *out_pos_io;

  for (;;) {
    uint32_t sym;
    if (huff_decode(br, litlen, &sym) < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: corrupt or truncated deflate stream");
    }
    if (sym < 256u) {
      if (out_pos >= out_len) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: decompressed PNG data exceeds expected size");
      }
      out[out_pos++] = (uint8_t)sym;
    }
    else if (sym == 256u) {
      *out_pos_io = out_pos;
      return 0;
    }
    else if (sym <= 285u) {
      uint32_t lidx = sym - 257u;
      uint32_t extra = 0, dsym = 0, dextra = 0;
      uint32_t length, distance;

      if (br_read_bits(br, inf_len_extra[lidx], &extra) < 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated deflate length bits");
      }
      length = (uint32_t)inf_len_base[lidx] + extra;

      if (huff_decode(br, dist, &dsym) < 0 || dsym >= 30u) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid deflate distance code");
      }
      if (br_read_bits(br, inf_dist_extra[dsym], &dextra) < 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated deflate distance bits");
      }
      distance = (uint32_t)inf_dist_base[dsym] + dextra;

      if (distance == 0 || distance > 32768u || (size_t)distance > out_pos) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: deflate distance out of range");
      }
      if ((size_t)length > out_len - out_pos) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: decompressed PNG data exceeds expected size");
      }

      /* Byte-by-byte copy handles overlapping matches (distance < length). */
      {
        size_t src = out_pos - (size_t)distance;
        for (uint32_t k = 0; k < length; k++) {
          out[out_pos + k] = out[src + k];
        }
        out_pos += length;
      }
    }
    else {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid deflate literal/length code %u",
                           (unsigned)sym);
    }
  }
}

static long inflate_fixed(bit_reader *br, uint8_t *out, size_t out_len, size_t *out_pos_io) {
  uint8_t ll_lens[288];
  uint8_t dist_lens[32];
  huff_tree litlen, dist;

  for (int i = 0; i < 144; i++) ll_lens[i] = 8;
  for (int i = 144; i < 256; i++) ll_lens[i] = 9;
  for (int i = 256; i < 280; i++) ll_lens[i] = 7;
  for (int i = 280; i < 288; i++) ll_lens[i] = 8;
  for (int i = 0; i < 32; i++) dist_lens[i] = 5;

  if (huff_build(&litlen, ll_lens, 288, 0, 0) < 0 ||
      huff_build(&dist, dist_lens, 32, 0, 0) < 0) {
    return gpu_core_fail(GPU_CORE_RUNTIME, "read_png: failed to build fixed Huffman tables");
  }
  return inflate_huffman_block(br, &litlen, &dist, out, out_len, out_pos_io);
}

static long inflate_dynamic(bit_reader *br, uint8_t *out, size_t out_len, size_t *out_pos_io) {
  static const uint8_t cl_order[19] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
  };
  uint32_t hlit_raw = 0, hdist_raw = 0, hclen_raw = 0;
  uint32_t hlit, hdist, hclen, total_lens;
  uint8_t cl_lens[19];
  uint8_t lens[286 + 30];
  huff_tree cl_tree, litlen, dist;

  if (br_read_bits(br, 5, &hlit_raw) < 0 ||
      br_read_bits(br, 5, &hdist_raw) < 0 ||
      br_read_bits(br, 4, &hclen_raw) < 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated dynamic Huffman header");
  }
  hlit = hlit_raw + 257u;
  hdist = hdist_raw + 1u;
  hclen = hclen_raw + 4u;
  if (hlit > 286u || hdist > 30u) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman header");
  }

  memset(cl_lens, 0, sizeof(cl_lens));
  for (uint32_t i = 0; i < hclen; i++) {
    uint32_t v = 0;
    if (br_read_bits(br, 3, &v) < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated dynamic Huffman code lengths");
    }
    cl_lens[cl_order[i]] = (uint8_t)v;
  }
  if (huff_build(&cl_tree, cl_lens, 19, 0, 0) < 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman code-length table");
  }

  total_lens = hlit + hdist;
  {
    uint32_t i = 0;
    while (i < total_lens) {
      uint32_t sym = 0;
      if (huff_decode(br, &cl_tree, &sym) < 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: corrupt dynamic Huffman code lengths");
      }
      if (sym < 16u) {
        lens[i++] = (uint8_t)sym;
      }
      else if (sym == 16u) {
        uint32_t extra = 0, rep;
        uint8_t prev;
        if (i == 0) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman repeat code");
        }
        if (br_read_bits(br, 2, &extra) < 0) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated dynamic Huffman repeat bits");
        }
        rep = 3u + extra;
        if (rep > total_lens - i) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: dynamic Huffman code lengths overflow");
        }
        prev = lens[i - 1];
        for (uint32_t k = 0; k < rep; k++) lens[i++] = prev;
      }
      else if (sym == 17u) {
        uint32_t extra = 0, rep;
        if (br_read_bits(br, 3, &extra) < 0) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated dynamic Huffman zero-run bits");
        }
        rep = 3u + extra;
        if (rep > total_lens - i) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: dynamic Huffman code lengths overflow");
        }
        for (uint32_t k = 0; k < rep; k++) lens[i++] = 0;
      }
      else if (sym == 18u) {
        uint32_t extra = 0, rep;
        if (br_read_bits(br, 7, &extra) < 0) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated dynamic Huffman zero-run bits");
        }
        rep = 11u + extra;
        if (rep > total_lens - i) {
          return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: dynamic Huffman code lengths overflow");
        }
        for (uint32_t k = 0; k < rep; k++) lens[i++] = 0;
      }
      else {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman code-length symbol");
      }
    }
  }

  if (lens[256] == 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: missing end-of-block symbol in dynamic Huffman table");
  }
  if (huff_build(&litlen, lens, hlit, 0, 1) < 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman literal/length table");
  }
  if (huff_build(&dist, lens + hlit, hdist, 1, 1) < 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid dynamic Huffman distance table");
  }
  return inflate_huffman_block(br, &litlen, &dist, out, out_len, out_pos_io);
}

static long zlib_inflate(const uint8_t *zdata, size_t zlen, uint8_t *out, size_t out_len) {
  bit_reader br;
  size_t out_pos = 0;
  uint32_t bfinal = 0;

  if (zlen < 6) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated zlib stream");
  }
  {
    uint8_t cmf = zdata[0];
    uint8_t flg = zdata[1];
    uint32_t cm = cmf & 0x0Fu;
    uint32_t cinfo = cmf >> 4;
    if (cm != 8u) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid zlib compression method %u", (unsigned)cm);
    }
    if (cinfo > 7u) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid zlib window size %u", (unsigned)cinfo);
    }
    if ((((uint32_t)cmf << 8) | (uint32_t)flg) % 31u != 0u) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid zlib header checksum");
    }
    if ((flg & 0x20u) != 0u) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: zlib preset dictionary is not supported");
    }
  }

  /* Leave the 4-byte Adler-32 trailer outside the DEFLATE bit stream so
   * truncated DEFLATE blocks cannot accidentally consume trailer bytes. */
  br_init(&br, zdata + 2, zlen - 6);

  while (!bfinal) {
    uint32_t btype = 0;
    if (br_read_bits(&br, 1, &bfinal) < 0 || br_read_bits(&br, 2, &btype) < 0) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated deflate block header");
    }
    if (btype == 0u) {
      uint16_t len, nlen;
      br_align_byte(&br);
      if (br.len - br.pos < 4) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated deflate stored block header");
      }
      len = (uint16_t)br.data[br.pos] | ((uint16_t)br.data[br.pos + 1] << 8);
      nlen = (uint16_t)br.data[br.pos + 2] | ((uint16_t)br.data[br.pos + 3] << 8);
      br.pos += 4;
      if ((uint16_t)(len ^ nlen) != 0xFFFFu) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid deflate stored block length");
      }
      if (br.len - br.pos < len) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated deflate stored block");
      }
      if (out_len - out_pos < len) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: decompressed PNG data exceeds expected size");
      }
      if (len > 0) {
        memcpy(out + out_pos, br.data + br.pos, len);
        br.pos += len;
        out_pos += len;
      }
    }
    else if (btype == 1u) {
      if (inflate_fixed(&br, out, out_len, &out_pos) < 0) return -1;
    }
    else if (btype == 2u) {
      if (inflate_dynamic(&br, out, out_len, &out_pos) < 0) return -1;
    }
    else {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid deflate block type 3");
    }
  }

  if (out_pos != out_len) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
                         "read_png: truncated decompressed PNG data (expected %llu bytes, got %llu)",
                         (unsigned long long)out_len, (unsigned long long)out_pos);
  }

  br_align_byte(&br);
  if (br.pos != br.len) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: trailing bytes after zlib deflate stream");
  }

  {
    uint32_t expected_adler = get_be32(zdata + zlen - 4);
    uint32_t actual_adler = adler32_bytes(out, out_len);
    if (actual_adler != expected_adler) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: bad Adler-32 checksum");
    }
  }
  return 0;
}

/* ---- PNG scanline unfiltering ---- */

static inline uint8_t paeth_pred(int a, int b, int c) {
  int p = a + b - c;
  int pa = p > a ? p - a : a - p;
  int pb = p > b ? p - b : b - p;
  int pc = p > c ? p - c : c - p;
  return (uint8_t)(pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
}

/* Unfilter `height` scanlines in-place from `raw` (`height * (row_bytes + 1)`
 * bytes) into contiguous pixels at `raw[0 .. height * row_bytes - 1]`.
 *
 * For row y, dst starts at y * row_bytes while src starts at
 * y * row_bytes + y + 1, so src is always at least y + 1 >= 1 bytes ahead of
 * dst; iterating forward never overwrites unread source bytes, and prev ends
 * at y * row_bytes, strictly before dst. */
static long unfilter_in_place(uint8_t *raw, uint32_t height, size_t row_bytes, size_t bpp) {
  const size_t stride = row_bytes + 1;

  for (uint32_t y = 0; y < height; y++) {
    const uint8_t *line = raw + (size_t)y * stride;
    uint8_t ftype = line[0];
    const uint8_t *src = line + 1;
    uint8_t *dst = raw + (size_t)y * row_bytes;
    const uint8_t *prev = y > 0 ? dst - row_bytes : NULL;
    size_t i;

    switch (ftype) {
      case 0: /* None */
        memmove(dst, src, row_bytes);
        break;

      case 1: /* Sub */
        for (i = 0; i < bpp; i++) dst[i] = src[i];
        for (; i < row_bytes; i++) dst[i] = (uint8_t)(src[i] + dst[i - bpp]);
        break;

      case 2: /* Up */
        if (!prev) {
          memmove(dst, src, row_bytes);
        }
        else {
          for (i = 0; i < row_bytes; i++) dst[i] = (uint8_t)(src[i] + prev[i]);
        }
        break;

      case 3: /* Average */
        if (!prev) {
          for (i = 0; i < bpp; i++) dst[i] = src[i];
          for (; i < row_bytes; i++) dst[i] = (uint8_t)(src[i] + (dst[i - bpp] >> 1));
        }
        else {
          for (i = 0; i < bpp; i++) dst[i] = (uint8_t)(src[i] + (prev[i] >> 1));
          for (; i < row_bytes; i++) {
            dst[i] = (uint8_t)(src[i] + (((unsigned)dst[i - bpp] + (unsigned)prev[i]) >> 1));
          }
        }
        break;

      case 4: /* Paeth */
        if (!prev) {
          for (i = 0; i < bpp; i++) dst[i] = src[i];
          for (; i < row_bytes; i++) dst[i] = (uint8_t)(src[i] + dst[i - bpp]);
        }
        else {
          for (i = 0; i < bpp; i++) dst[i] = (uint8_t)(src[i] + prev[i]);
          for (; i < row_bytes; i++) {
            dst[i] = (uint8_t)(src[i] + paeth_pred(dst[i - bpp], prev[i], prev[i - bpp]));
          }
        }
        break;

      default:
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PNG filter type %u on row %u",
                             (unsigned)ftype, (unsigned)y);
    }
  }
  return 0;
}

/* ---- PNG container parsing and decoding ---- */

static int is_ascii_letter(uint8_t c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static int chunk_is(const uint8_t type[4], const char name[4]) {
  return memcmp(type, name, 4) == 0;
}

typedef struct {
  uint32_t width;
  uint32_t height;
  uint32_t channels;
  uint32_t bit_depth;
  size_t bpp;
  size_t row_bytes;
  size_t raw_len;
  size_t pixel_bytes;
  size_t idat_count;
  size_t idat_total;
  const uint8_t *single_idat;
  size_t iend_end;
} png_info;

/* Validate the signature, all chunks and their CRCs, IHDR, ordering, and
 * collect IDAT metadata without allocating any memory. */
static long parse_png_chunks(const uint8_t *bytes, size_t size, png_info *info) {
  static const uint8_t signature[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
  uint32_t crc_table[256];
  size_t pos = 8;
  int seen_ihdr = 0;
  int seen_plte = 0;
  int seen_iend = 0;
  int idat_state = 0; /* 0: before IDAT, 1: inside IDAT run, 2: after IDAT run */

  memset(info, 0, sizeof(*info));

  if (size < 8 || memcmp(bytes, signature, 8) != 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PNG signature");
  }

  make_crc_table(crc_table);

  while (pos < size) {
    uint32_t chunk_len, expected_crc, actual_crc;
    const uint8_t *type;
    const uint8_t *body;

    if (size - pos < 12) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated PNG chunk");
    }
    chunk_len = get_be32(bytes + pos);
    if (chunk_len > 0x7FFFFFFFu) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PNG chunk length %u",
                           (unsigned)chunk_len);
    }
    if ((size_t)chunk_len > size - pos - 12) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated PNG chunk");
    }
    type = bytes + pos + 4;
    if (!is_ascii_letter(type[0]) || !is_ascii_letter(type[1]) ||
        !is_ascii_letter(type[2]) || !is_ascii_letter(type[3])) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PNG chunk type");
    }
    body = bytes + pos + 8;
    expected_crc = get_be32(body + chunk_len);
    actual_crc = crc32_bytes(crc_table, type, (size_t)chunk_len + 4);
    if (actual_crc != expected_crc) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: bad CRC in %.4s chunk", (const char *)type);
    }

    if (!seen_ihdr) {
      uint8_t bit_depth, color_type, compression, filter_method, interlace;
      uint64_t row_bytes, stride;

      if (!chunk_is(type, "IHDR")) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: first chunk must be IHDR, got %.4s",
                             (const char *)type);
      }
      if (chunk_len != 13) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid IHDR length %u (expected 13)",
                             (unsigned)chunk_len);
      }
      info->width = get_be32(body + 0);
      info->height = get_be32(body + 4);
      bit_depth = body[8];
      color_type = body[9];
      compression = body[10];
      filter_method = body[11];
      interlace = body[12];

      if (info->width == 0 || info->height == 0 ||
          info->width > 0x7FFFFFFFu || info->height > 0x7FFFFFFFu) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid image dimensions %u x %u",
                             (unsigned)info->width, (unsigned)info->height);
      }
      if (compression != 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: unsupported compression method %u (only 0 is supported)",
                             (unsigned)compression);
      }
      if (filter_method != 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: unsupported filter method %u (only 0 is supported)",
                             (unsigned)filter_method);
      }
      if (color_type == 0) {
        info->channels = 1;
      }
      else if (color_type == 2) {
        info->channels = 3;
      }
      else if (color_type == 6) {
        info->channels = 4;
      }
      else {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: unsupported color type %u (only 8-bit and 16-bit grayscale, RGB and RGBA are supported)",
                             (unsigned)color_type);
      }
      if (bit_depth != 8 && bit_depth != 16) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: unsupported bit depth %u (only 8-bit and 16-bit PNG are supported)",
                             (unsigned)bit_depth);
      }
      if (interlace != 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: interlaced PNG (method %u) is not supported",
                             (unsigned)interlace);
      }

      info->bit_depth = (uint32_t)bit_depth;
      info->bpp = (size_t)info->channels * (size_t)(bit_depth / 8u);
      row_bytes = (uint64_t)info->width * (uint64_t)info->bpp;
      stride = row_bytes + 1u;
      if ((uint64_t)info->height > MAX_DECODE_RAW_BYTES / stride) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: image %u x %u (%u channels) exceeds maximum size",
                             (unsigned)info->width, (unsigned)info->height,
                             (unsigned)info->channels);
      }
      info->row_bytes = (size_t)row_bytes;
      info->raw_len = (size_t)((uint64_t)info->height * stride);
      info->pixel_bytes = (size_t)((uint64_t)info->height * row_bytes);

      if (gpu_core_ready()) {
        int64_t max_buf = gpu_core_max_storage_buffer_size();
        uint64_t aligned = ((uint64_t)info->pixel_bytes + 3u) & ~(uint64_t)3u;
        if (max_buf > 0 && aligned > (uint64_t)max_buf) {
          return gpu_core_fail(GPU_CORE_ARGUMENT,
                               "read_png: image %u x %u (%u channels, %llu bytes) exceeds maximum storage buffer size (%lld bytes)",
                               (unsigned)info->width, (unsigned)info->height,
                               (unsigned)info->channels, (unsigned long long)info->pixel_bytes,
                               (long long)max_buf);
        }
      }
      seen_ihdr = 1;
    }
    else if (chunk_is(type, "IHDR")) {
      return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: duplicate IHDR chunk");
    }
    else if (chunk_is(type, "IDAT")) {
      if (idat_state == 2) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: non-consecutive IDAT chunk");
      }
      idat_state = 1;
      if (info->idat_count == 0) info->single_idat = body;
      info->idat_count++;
      info->idat_total += (size_t)chunk_len;
    }
    else if (chunk_is(type, "IEND")) {
      if (chunk_len != 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT,
                             "read_png: invalid IEND chunk length %u (expected 0)",
                             (unsigned)chunk_len);
      }
      seen_iend = 1;
      info->iend_end = pos + 12;
      break;
    }
    else if (chunk_is(type, "PLTE")) {
      if (idat_state == 1) idat_state = 2;
      if (info->channels == 1) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: PLTE chunk is not allowed for grayscale PNG");
      }
      if (seen_plte || idat_state != 0) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PLTE chunk order");
      }
      if (chunk_len == 0 || chunk_len > 768 || (chunk_len % 3u) != 0u) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: invalid PLTE chunk length %u",
                             (unsigned)chunk_len);
      }
      seen_plte = 1;
    }
    else {
      if (idat_state == 1) idat_state = 2;
      /* Bit 5 of the first byte is 0 for critical chunks, 1 for ancillary. */
      if ((type[0] & 0x20u) == 0u) {
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: unsupported critical chunk %.4s",
                             (const char *)type);
      }
    }

    pos += (size_t)chunk_len + 12;
  }

  if (!seen_ihdr) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated PNG (missing IHDR chunk)");
  }
  if (!seen_iend) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: truncated PNG (missing IEND chunk)");
  }
  if (info->idat_count == 0 || info->idat_total == 0) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: missing IDAT chunk");
  }
  return 0;
}

static uint8_t *collect_idat(const uint8_t *bytes, const png_info *info) {
  uint8_t *buf = (uint8_t *)malloc(info->idat_total);
  size_t pos = 8;
  size_t at = 0;

  if (!buf) {
    gpu_core_fail(GPU_CORE_NO_MEMORY, "read_png: no host memory for %llu bytes of PNG data",
                  (unsigned long long)info->idat_total);
    return NULL;
  }
  while (pos < info->iend_end) {
    uint32_t chunk_len = get_be32(bytes + pos);
    const uint8_t *type = bytes + pos + 4;
    if (chunk_is(type, "IDAT") && chunk_len > 0) {
      memcpy(buf + at, bytes + pos + 8, chunk_len);
      at += (size_t)chunk_len;
    }
    pos += (size_t)chunk_len + 12;
  }
  return buf;
}

/* ---- Public core functions ---- */

gpu_core_buffer *gpu_img_png_decode(const void *data, int64_t size) {
  const uint8_t *bytes = (const uint8_t *)data;
  png_info info;
  const uint8_t *zdata;
  uint8_t *zbuf_owned = NULL;
  uint8_t *raw = NULL;
  gpu_core_buffer *buf = NULL;
  void *mapped;

  if (size < 0 || (!data && size > 0)) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_img_png_decode: invalid input buffer");
    return NULL;
  }
  if ((uint64_t)size > (uint64_t)MAX_PNG_FILE_BYTES) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: input exceeds maximum size of %llu bytes",
                  (unsigned long long)MAX_PNG_FILE_BYTES);
    return NULL;
  }

  if (parse_png_chunks(bytes, (size_t)size, &info) < 0) return NULL;

  if (info.idat_count == 1) {
    zdata = info.single_idat;
  }
  else {
    zbuf_owned = collect_idat(bytes, &info);
    if (!zbuf_owned) return NULL;
    zdata = zbuf_owned;
  }

  raw = (uint8_t *)malloc(info.raw_len);
  if (!raw) {
    free(zbuf_owned);
    gpu_core_fail(GPU_CORE_NO_MEMORY,
                  "read_png: no host memory to decode a PNG file of %u x %u pixels",
                  (unsigned)info.width, (unsigned)info.height);
    return NULL;
  }

  if (zlib_inflate(zdata, info.idat_total, raw, info.raw_len) < 0) {
    free(raw);
    free(zbuf_owned);
    return NULL;
  }
  free(zbuf_owned);
  zbuf_owned = NULL;

  if (unfilter_in_place(raw, info.height, info.row_bytes, info.bpp) < 0) {
    free(raw);
    return NULL;
  }

  buf = gpu_core_buffer_create(
    info.pixel_bytes,
    GPU_CORE_BUFFER_STORAGE,
    info.bit_depth == 16u ? GPU_CORE_DTYPE_UINT16 : GPU_CORE_DTYPE_UINT8,
    info.channels == 1u ? 2u : 3u,
    info.height,
    info.width,
    info.channels == 1u ? 0u : info.channels,
    0u
  );
  if (!buf) {
    free(raw);
    return NULL;
  }

  mapped = gpu_core_buffer_map(buf);
  if (!mapped) {
    gpu_core_buffer_release(buf);
    free(raw);
    return NULL;
  }
  if (info.bit_depth == 16u) {
    /* Convert big-endian PNG 16-bit samples to host uint16_t. */
    uint16_t *dst = (uint16_t *)mapped;
    const size_t samples = info.pixel_bytes / 2u;
    for (size_t i = 0; i < samples; i++) {
      dst[i] = (uint16_t)(((uint16_t)raw[2u * i] << 8) | (uint16_t)raw[2u * i + 1u]);
    }
  }
  else {
    memcpy(mapped, raw, info.pixel_bytes);
  }
  gpu_core_buffer_unmap(buf);
  free(raw);
  return buf;
}

/* Read the whole file at `path` into a newly allocated host buffer.
 * Returns 0 on success (caller frees `*out_data`), or -1 with error recorded. */
static long read_file_bytes(const char *path, uint8_t **out_data, size_t *out_len) {
  uint8_t *buf = NULL;
  size_t len = 0;
  size_t cap = 0;

  *out_data = NULL;
  *out_len = 0;

#ifndef _WIN32
  {
    struct stat st;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
    if (fstat(fd, &st) != 0) {
      int err = errno;
      close(fd);
      errno = err;
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
    if (S_ISDIR(st.st_mode)) {
      close(fd);
      errno = EISDIR;
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
    if (S_ISREG(st.st_mode)) {
      if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)MAX_PNG_FILE_BYTES) {
        close(fd);
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: file exceeds maximum size of %llu bytes",
                             (unsigned long long)MAX_PNG_FILE_BYTES);
      }
      if (st.st_size > 0) {
        cap = (size_t)st.st_size + 1u;
        buf = (uint8_t *)malloc(cap);
        if (!buf) {
          close(fd);
          return gpu_core_fail(GPU_CORE_NO_MEMORY, "read_png: no host memory to read %s", path);
        }
      }
    }

    for (;;) {
      size_t want;
      ssize_t n;
      if (len == cap) {
        size_t next_cap;
        uint8_t *grown;
        if (len > MAX_PNG_FILE_BYTES) {
          free(buf);
          close(fd);
          return gpu_core_fail(GPU_CORE_ARGUMENT,
                               "read_png: file exceeds maximum size of %llu bytes",
                               (unsigned long long)MAX_PNG_FILE_BYTES);
        }
        next_cap = cap < 4096u ? 4096u
                 : (cap > (MAX_PNG_FILE_BYTES + 1u) / 2u ? MAX_PNG_FILE_BYTES + 1u : cap * 2u);
        grown = (uint8_t *)realloc(buf, next_cap);
        if (!grown) {
          free(buf);
          close(fd);
          return gpu_core_fail(GPU_CORE_NO_MEMORY, "read_png: no host memory to read %s", path);
        }
        buf = grown;
        cap = next_cap;
      }
      want = cap - len;
      if (want > (1u << 24)) want = (1u << 24);
      n = read(fd, buf + len, want);
      if (n < 0 && errno == EINTR) continue;
      if (n < 0) {
        int err = errno;
        free(buf);
        close(fd);
        errno = err;
        return gpu_core_fail(GPU_CORE_IO, "%s", path);
      }
      if (n == 0) break;
      len += (size_t)n;
      if (len > MAX_PNG_FILE_BYTES) {
        free(buf);
        close(fd);
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: file exceeds maximum size of %llu bytes",
                             (unsigned long long)MAX_PNG_FILE_BYTES);
      }
    }
    if (close(fd) != 0) {
      int err = errno;
      free(buf);
      errno = err;
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
  }
#else
  {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
    for (;;) {
      size_t want, n;
      if (len == cap) {
        size_t next_cap;
        uint8_t *grown;
        if (len > MAX_PNG_FILE_BYTES) {
          free(buf);
          fclose(fp);
          return gpu_core_fail(GPU_CORE_ARGUMENT,
                               "read_png: file exceeds maximum size of %llu bytes",
                               (unsigned long long)MAX_PNG_FILE_BYTES);
        }
        next_cap = cap < 4096u ? 4096u
                 : (cap > (MAX_PNG_FILE_BYTES + 1u) / 2u ? MAX_PNG_FILE_BYTES + 1u : cap * 2u);
        grown = (uint8_t *)realloc(buf, next_cap);
        if (!grown) {
          free(buf);
          fclose(fp);
          return gpu_core_fail(GPU_CORE_NO_MEMORY, "read_png: no host memory to read %s", path);
        }
        buf = grown;
        cap = next_cap;
      }
      want = cap - len;
      if (want > (1u << 24)) want = (1u << 24);
      n = fread(buf + len, 1, want, fp);
      len += n;
      if (len > MAX_PNG_FILE_BYTES) {
        free(buf);
        fclose(fp);
        return gpu_core_fail(GPU_CORE_ARGUMENT, "read_png: file exceeds maximum size of %llu bytes",
                             (unsigned long long)MAX_PNG_FILE_BYTES);
      }
      if (n < want) {
        if (ferror(fp)) {
          int err = errno ? errno : EIO;
          free(buf);
          fclose(fp);
          errno = err;
          return gpu_core_fail(GPU_CORE_IO, "%s", path);
        }
        break;
      }
    }
    if (fclose(fp) != 0) {
      int err = errno;
      free(buf);
      errno = err;
      return gpu_core_fail(GPU_CORE_IO, "%s", path);
    }
  }
#endif

  *out_data = buf;
  *out_len = len;
  return 0;
}

gpu_core_buffer *gpu_img_png_read(const char *path) {
  uint8_t *data = NULL;
  size_t len = 0;
  gpu_core_buffer *buf;

  if (!path) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_img_png_read: no path (NULL)");
    return NULL;
  }
  if (read_file_bytes(path, &data, &len) < 0) return NULL;

  buf = gpu_img_png_decode(data, (int64_t)len);
  free(data);
  return buf;
}
