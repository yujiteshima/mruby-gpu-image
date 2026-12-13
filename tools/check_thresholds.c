/* check_thresholds.c -- compare shader/thresholds.glsl with the host.
 *
 * shader/thresholds.glsl makes the colormap's table on the GPU, with integer
 * arithmetic, for limits found by shader/limits.comp. It is written in the
 * part of GLSL that is also C, so this program includes it and compares
 * every word it gives with what src/core/colormap.c computes on the host in
 * float64, for many pairs of limits: random ones, and the hard ones (limits
 * next to each other, subnormals, the ends of float32, powers of two).
 *
 *   cc -O2 -o /tmp/check_thresholds tools/check_thresholds.c -lm
 *   /tmp/check_thresholds            # 50000 random pairs (about 15 s); or give a count
 *
 * It prints the number of pairs and exits with 1 if any word differs.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- shader/thresholds.glsl, as C ---- */
typedef uint32_t uint;
typedef struct U64 U64;
typedef struct Wide Wide;
#define U64(hi, lo) ((U64){ (hi), (lo) })
#include "../shader/thresholds.glsl"
#undef U64

/* ---- the host: key_of, float_of, entry_of and the bisection of
 * table_fill() in src/core/colormap.c, unchanged but for the names ---- */
static uint32_t host_key_of(float x) {
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

static float host_float_of(uint32_t key) {
  uint32_t bits = (key & 0x80000000u) ? key & 0x7fffffffu : ~key;
  float x;
  memcpy(&x, &bits, sizeof(x));
  return x;
}

static uint32_t host_entry_of(float x, double vmin, double vmax) {
  volatile float d = (float)((double)x - vmin);
  volatile float t = (float)((double)d / (vmax - vmin));
  volatile float s = t * 256.0f;

  if (s == 256.0f) return 255;
  if (s < 0.0f) return 0;
  if (s >= 256.0f) return 255;
  return (uint32_t)s;
}

/* words[0] is the color of NaN, words[e] the threshold of entry e. */
static void host_words(double vmin, double vmax, uint32_t first, uint32_t words[256]) {
  if (vmin == vmax) {
    words[0] = first;
    for (uint32_t e = 1; e < 256; e++) words[e] = 0xFFFFFFFFu;
    return;
  }
  words[0] = 0x000000u;
  {
    uint32_t lo = host_key_of(-INFINITY);
    const uint32_t top = host_key_of(INFINITY);
    for (uint32_t e = 1; e < 256; e++) {
      uint32_t below = lo, at = top;
      while (at - below > 1) {
        uint32_t mid = below + (at - below) / 2;
        if (host_entry_of(host_float_of(mid), vmin, vmax) >= e) at = mid; else below = mid;
      }
      words[e] = at;
      lo = below;
    }
  }
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rng(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (uint32_t)(rng_state >> 16);
}

static float from_bits(uint32_t bits) {
  float x;
  memcpy(&x, &bits, sizeof(x));
  return x;
}

static long pairs, failures;

/* Compare the tables for the limits a and b, in either order. NaN and
 * infinity are not limits. */
static void check(float a, float b) {
  /* By key, as limits.comp orders them: -0 is below +0. */
  float lo = host_key_of(a) < host_key_of(b) ? a : b, hi = host_key_of(a) < host_key_of(b) ? b : a;
  uint32_t expected[256];
  const uint32_t first = 0x00abcdefu;

  if (!isfinite(a) || !isfinite(b)) return;
  pairs++;
  host_words((double)lo, (double)hi, first, expected);
  for (uint32_t e = 0; e < 256; e++) {
    uint32_t got = table_word(e, host_key_of(lo), host_key_of(hi), first);
    if (got != expected[e]) {
      if (failures < 20) {
        printf("FAIL limits %a .. %a, word %u: expected %08x, got %08x\n",
               (double)lo, (double)hi, (unsigned)e, (unsigned)expected[e], (unsigned)got);
      }
      failures++;
      return;
    }
  }
}

int main(int argc, char **argv) {
  long random_pairs = argc > 1 ? atol(argv[1]) : 50000;
  static const float special[] = {
    0.0f, -0.0f, 1.0f, -1.0f, 255.0f, 256.0f, 0.5f, 0.1f, 0.7f, 3.0f, 1.0e-3f, 1.0e10f,
    1.17549435e-38f, -1.17549435e-38f,                 /* the smallest normal */
    1.40129846e-45f, -1.40129846e-45f, 2.8e-45f,       /* subnormals */
    1.1754942e-38f,                                    /* the largest subnormal */
    3.40282347e+38f, -3.40282347e+38f, 1.7014118e+38f, /* the ends of float32 */
    16777216.0f, 16777215.0f, 8388608.0f, 0.99999994f, 1.00000012f,
  };
  const int n_special = (int)(sizeof(special) / sizeof(special[0]));
  /* Limits for which the float64 rounding of the quotient decides a
   * threshold: there is a float32 d with d / (v1 - v0) less than half a
   * float64 gap below the bound of an entry (250, 239, 56 and 48 here). One
   * pair in about 2^30 random ones is like that, so these were searched for. */
  static const float rounding[][2] = {
    { -0x1.67accep+23f, 0x1.05f3ecp+52f },
    { -0x1.bcbfcp+20f,  0x1.673e6ep+52f },
    { -0x1.1f3c4ap+23f, 0x1.0fb54cp+52f },
    { -0x1.6fd52cp+23f, 0x1.113dfep+52f },
  };
  uint32_t expected[256];

  /* No finite value: the limits are 0 and 1. */
  host_words(0.0, 1.0, 7u, expected);
  pairs++;
  for (uint32_t e = 0; e < 256; e++) {
    if (table_word(e, 0xffffffffu, 0u, 7u) != expected[e]) { failures++; printf("FAIL no finite value, word %u\n", (unsigned)e); break; }
  }

  for (int i = 0; i < (int)(sizeof(rounding) / sizeof(rounding[0])); i++) {
    check(rounding[i][0], rounding[i][1]);
  }

  for (int i = 0; i < n_special; i++) {
    for (int j = 0; j < n_special; j++) check(special[i], special[j]);
    /* each special value against its neighbours, up to 40 floats away */
    for (int k = 1; k <= 40; k++) {
      uint32_t bits;
      memcpy(&bits, &special[i], sizeof(bits));
      check(special[i], from_bits(bits + (uint32_t)k));
      if ((bits & 0x7fffffffu) >= (uint32_t)k) check(special[i], from_bits(bits - (uint32_t)k));
    }
  }

  for (long i = 0; i < random_pairs; i++) {
    uint32_t a = rng(), b = rng();
    switch (i % 6) {
    case 0: break;                                             /* any two floats */
    case 1: b = a + (rng() % 1024u); break;                    /* close together */
    case 2: b = (a & 0xff800000u) | (rng() & 0x007fffffu); break;   /* the same exponent */
    case 3: b = (a ^ 0x80000000u) + (rng() % 65536u); break;   /* about -a */
    case 4: a &= 0x807fffffu; if (i % 12 == 4) b &= 0x80ffffffu; break;   /* subnormals */
    case 5: a = (a & 0x80000000u) | (0x7f000000u + (rng() & 0x007fffffu)); break;  /* near the largest */
    }
    check(from_bits(a), from_bits(b));
  }

  printf("%ld pairs of limits, %ld with a different table\n", pairs, failures);
  return failures ? 1 : 0;
}
