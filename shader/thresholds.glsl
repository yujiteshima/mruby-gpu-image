// thresholds.glsl -- the colormap's table for limits that are on the GPU.
//
// limits_table.comp includes this file. It computes what table_fill() in
// src/core/colormap.c computes on the host, for limits that are float32 values:
// for each table entry, the key of the smallest float that gets that entry or
// a later one. The host does it with float64 arithmetic, which a GPU may not
// have (the Raspberry Pi 5's does not) and which GLSL does not promise to
// round as IEEE 754 says. So everything here is done on 32-bit unsigned
// integers, and every device gives the host's table, bit for bit.
//
// The file is written in the part of GLSL that is also C: no `out`
// parameters, no built-in functions, no signed integers, and `U64(hi, lo)` as
// the only constructor. tools/check_thresholds.c includes it too, and
// compares its tables with the host's arithmetic for many pairs of limits.
//
// What is computed. With v0 < v1 the limits, the entry of a value x is at
// least e (1 <= e <= 255) when t >= e / 256, where, as in entry_of() of
// src/core/colormap.c,
//
//   d = float32(float64(x) - v0)
//   t = float32(float64(d) / (v1 - v0))        v1 - v0 rounded to float64
//
// Each conversion rounds to nearest, ties to even. Two steps, backwards:
//
//  1. The smallest float32 d with t >= e / 256. Rounding to float32 gives at
//     least c = e / 256 exactly when the float64 quotient is at least
//     c - (half the gap below c in float32), and rounding to float64 gives at
//     least that exactly when the true quotient is at least m, which is half
//     a float64 gap lower still. (Both ties go up: c has at most 8 significant
//     bits and the first bound at most 25, so both are "even".) So
//     t >= c exactly when d >= m * (v1 - v0), and the smallest such d is that
//     product, which fits in 128 bits, rounded up to float32.
//  2. The smallest x whose d is at least that. This is found as the host
//     finds its thresholds, by bisection over the keys, with the subtraction
//     and its two roundings done on integers.

// An exponent e is kept as e + EXP_BIAS, so that it is never negative.
#define EXP_BIAS 512u

// What NaN becomes: black, as NAN_COLOR in src/core/colormap.c.
#define NAN_COLOR 0x000000u

struct U64 { uint hi; uint lo; };

// A positive number, m * 2^(ex - EXP_BIAS).
struct Wide { U64 m; uint ex; };

// The position of the highest bit that is set; 0 for 0.
uint msb32(uint x) {
    uint p = 0u;
    if (x >= 0x10000u) { x >>= 16u; p += 16u; }
    if (x >= 0x100u)   { x >>= 8u;  p += 8u; }
    if (x >= 0x10u)    { x >>= 4u;  p += 4u; }
    if (x >= 0x4u)     { x >>= 2u;  p += 2u; }
    if (x >= 0x2u)     { p += 1u; }
    return p;
}

uint u64_msb(U64 a) {
    return a.hi != 0u ? 32u + msb32(a.hi) : msb32(a.lo);
}

U64 u64_add(U64 a, U64 b) {
    uint lo = a.lo + b.lo;
    return U64(a.hi + b.hi + (lo < a.lo ? 1u : 0u), lo);
}

U64 u64_sub(U64 a, U64 b) {
    return U64(a.hi - b.hi - (a.lo < b.lo ? 1u : 0u), a.lo - b.lo);
}

// a * 2^n, for a result that fits. A shift of a 32-bit word by 32 or more is
// undefined in GLSL and in C, so no shift here is.
U64 u64_shl(U64 a, uint n) {
    if (n == 0u) return a;
    if (n >= 64u) return U64(0u, 0u);
    if (n >= 32u) return U64(a.lo << (n - 32u), 0u);
    return U64((a.hi << n) | (a.lo >> (32u - n)), a.lo << n);
}

// a / 2^n, cut off, with the lowest bit of the result set if a bit that is
// set was cut off ("jamming"): the result then rounds as `a` does, wherever
// it is rounded above its two lowest bits.
U64 u64_shr_jam(U64 a, uint n) {
    U64 r;
    uint lost;
    if (n == 0u) return a;
    if (n >= 64u) return U64(0u, (a.hi | a.lo) != 0u ? 1u : 0u);
    if (n >= 32u) {
        uint k = n - 32u;
        lost = a.lo | (k == 0u ? 0u : a.hi << (32u - k));
        r = U64(0u, a.hi >> k);
    }
    else {
        lost = a.lo << (32u - n);
        r = U64(a.hi >> n, (a.lo >> n) | (a.hi << (32u - n)));
    }
    if (lost != 0u) r.lo |= 1u;
    return r;
}

// a / 2^n rounded to nearest, ties to even, for a < 2^63.
U64 u64_shr_round(U64 a, uint n) {
    U64 t;
    U64 q;
    uint rest;
    if (n == 0u) return a;
    // Two more bits than the result: the first one cut off, and whether
    // anything below it was set.
    if (n >= 2u) t = u64_shr_jam(a, n - 2u); else t = u64_shl(a, 1u);
    rest = t.lo & 3u;
    q = U64(t.hi >> 2u, (t.lo >> 2u) | (t.hi << 30u));
    if (rest == 3u || (rest == 2u && (q.lo & 1u) != 0u)) q = u64_add(q, U64(0u, 1u));
    return q;
}

// a * b, all 64 bits of it.
U64 mul32(uint a, uint b) {
    uint a0 = a & 0xffffu;
    uint a1 = a >> 16u;
    uint b0 = b & 0xffffu;
    uint b1 = b >> 16u;
    uint p00 = a0 * b0;
    uint p01 = a0 * b1;
    uint p10 = a1 * b0;
    uint p11 = a1 * b1;
    uint mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return U64(p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u), (mid << 16u) | (p00 & 0xffffu));
}

// A finite float32, from its bits: |x| = f32_mant * 2^(f32_exp - EXP_BIAS).
uint f32_mant(uint bits) {
    uint field = (bits >> 23u) & 0xffu;
    uint fraction = bits & 0x7fffffu;
    return field == 0u ? fraction : fraction | 0x800000u;
}

uint f32_exp(uint bits) {
    uint field = (bits >> 23u) & 0xffu;
    return (field == 0u ? 1u : field) + (EXP_BIAS - 150u);
}

// The bits of the positive float32 mant * 2^(lsb - EXP_BIAS), where mant is
// at most 2^24 and has its highest bit at 23 or 24, or else lsb is the
// exponent of the smallest subnormal. Infinity if it is too large.
uint f32_pack(uint mant, uint lsb) {
    uint field;
    if (mant == 0x1000000u) { mant = 0x800000u; lsb += 1u; }
    if (mant < 0x800000u) return mant;   // subnormal, or 0
    field = lsb + 150u - EXP_BIAS;
    if (field >= 255u) return 0x7f800000u;
    return (field << 23u) | (mant & 0x7fffffu);
}

// The exponent of a float32's lowest bit, for a number whose highest bit has
// the exponent `top`: 23 below it, but not below the subnormals'.
uint f32_lsb(uint top) {
    return top >= EXP_BIAS - 126u ? top - 23u : EXP_BIAS - 149u;
}

// float64(x) - float64(v) as float64 computes it, rounded to 53 bits, for
// finite float32 x and v with x > v. (No float64 result here is subnormal or
// too large: the differences of float32 values are far inside float64.)
Wide f64_diff(uint x, uint v) {
    Wide w;
    U64 a;
    U64 b;
    U64 s;
    uint p;
    bool opposite = ((x ^ v) & 0x80000000u) != 0u;   // then the magnitudes add
    bool x_larger = (x & 0x7fffffffu) >= (v & 0x7fffffffu);
    uint big = x_larger ? x : v;
    uint small = x_larger ? v : x;
    uint big_exp = f32_exp(big);

    // The larger magnitude with its 24 bits at the top, the smaller one
    // lined up with it. Bits of the smaller one are cut off only when it is
    // more than 38 places lower, and then the result has more than 53 bits
    // above them, so the jammed bit rounds it correctly.
    a = u64_shl(U64(0u, f32_mant(big)), 38u);
    b = u64_shr_jam(u64_shl(U64(0u, f32_mant(small)), 38u), big_exp - f32_exp(small));
    if (opposite) s = u64_add(a, b); else s = u64_sub(a, b);

    w.m = s;
    w.ex = big_exp - 38u;
    p = u64_msb(s);
    if (p > 52u) {
        w.m = u64_shr_round(s, p - 52u);
        w.ex += p - 52u;
    }
    return w;
}

// float32(w), as bits: to nearest, ties to even. 0 for 0.
uint f32_round(Wide w) {
    uint top;
    uint lsb;
    U64 m;
    if ((w.m.hi | w.m.lo) == 0u) return 0u;
    top = u64_msb(w.m) + w.ex;
    if (top >= EXP_BIAS + 128u) return 0x7f800000u;
    lsb = f32_lsb(top);
    if (lsb > w.ex) m = u64_shr_round(w.m, lsb - w.ex); else m = u64_shl(w.m, w.ex - lsb);
    return f32_pack(m.lo, lsb);
}

// The bits of the smallest float32 d for which float32(float64(d) / r) is at
// least e / 256: step 1 above. r is v1 - v0 as float64, and 1 <= e <= 255.
uint smallest_d(uint e, Wide r) {
    // m, in units of 2^-62: e / 256, less half the float32 gap below it, less
    // half the float64 gap below that. Below a power of two both gaps are
    // half as wide.
    uint high = msb32(e);
    uint narrow = (e & (e - 1u)) == 0u ? 1u : 0u;
    U64 m = U64(e << 22u, 0u);
    U64 ll;
    U64 lh;
    U64 hl;
    U64 hh;
    uint w0;
    uint w1;
    uint w2;
    uint w3;
    uint sum;
    uint carry;
    uint p;
    uint unit;
    uint top;
    uint lsb;
    uint drop;
    uint mant;
    bool lost;

    m = u64_sub(m, u64_shl(U64(0u, 1u), high + 30u - narrow));
    m = u64_sub(m, u64_shl(U64(0u, 1u), high + 1u - narrow));

    // m * r.m, in four words, w3 the highest.
    ll = mul32(m.lo, r.m.lo);
    lh = mul32(m.lo, r.m.hi);
    hl = mul32(m.hi, r.m.lo);
    hh = mul32(m.hi, r.m.hi);
    w0 = ll.lo;
    sum = ll.hi + lh.lo;
    carry = sum < lh.lo ? 1u : 0u;
    w1 = sum + hl.lo;
    carry += w1 < hl.lo ? 1u : 0u;
    sum = lh.hi + hl.hi;
    w3 = sum < hl.hi ? 1u : 0u;
    sum += hh.lo;
    w3 += sum < hh.lo ? 1u : 0u;
    w2 = sum + carry;
    w3 += w2 < carry ? 1u : 0u;
    w3 += hh.hi;

    // The product's highest bit. m is above 2^53, so the product has more
    // than 24 bits, and some are always cut off below.
    if (w3 != 0u) p = 96u + msb32(w3);
    else if (w2 != 0u) p = 64u + msb32(w2);
    else if (w1 != 0u) p = 32u + msb32(w1);
    else p = msb32(w0);

    unit = r.ex - 62u;   // the exponent of the product's lowest bit
    top = p + unit;
    if (top >= EXP_BIAS + 128u) return 0x7f800000u;
    lsb = f32_lsb(top);

    // Cut `drop` bits off, and round up if any of them was set.
    drop = lsb - unit;
    lost = false;
    while (drop >= 32u) {
        lost = lost || w0 != 0u;
        w0 = w1;
        w1 = w2;
        w2 = w3;
        w3 = 0u;
        drop -= 32u;
    }
    if (drop != 0u) {
        lost = lost || (w0 << (32u - drop)) != 0u;
        w0 = (w0 >> drop) | (w1 << (32u - drop));
    }
    mant = w0 + (lost ? 1u : 0u);
    return f32_pack(mant, lsb);
}

// The key of a float: an integer that orders as the floats do, from
// -infinity to +infinity. As in src/core/colormap.c and colormap.comp.
uint key_of(uint bits) {
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

uint bits_of(uint key) {
    return (key & 0x80000000u) != 0u ? key & 0x7fffffffu : ~key;
}

// table[256 + e] for the limits whose keys are `min_key` and `max_key`: the
// smallest and the largest finite value of the array, as limits.comp finds
// them, with min_key > max_key when the array has no finite value. `first`
// is table[0], the color of the first entry.
//
//   e = 0         the color of NaN
//   e = 1..255    the key of the smallest value that gets entry e or a later one
uint table_word(uint e, uint min_key, uint max_key, uint first) {
    uint v0 = bits_of(min_key);
    uint v1 = bits_of(max_key);
    uint d;
    uint below;
    uint at;
    Wide r;

    // No finite value: the limits are 0 and 1.
    if (min_key > max_key) { v0 = 0u; v1 = 0x3f800000u; }
    // -0 and +0 are the same limit.
    if (v0 == 0x80000000u) v0 = 0u;
    if (v1 == 0x80000000u) v1 = 0u;

    if (v0 == v1) {
        // Every value gets the first entry, NaN and infinity too, and no key
        // reaches the thresholds: table_fill() in src/core/colormap.c.
        return e == 0u ? first : 0xffffffffu;
    }
    if (e == 0u) return NAN_COLOR;

    r = f64_diff(v1, v0);
    d = smallest_d(e, r);

    // Step 2: the smallest x with float32(float64(x) - v0) >= d. It is false
    // for -infinity and true for +infinity, and d and the difference are
    // positive, so their bits compare as the floats do.
    below = 0x007fffffu;   // the key of -infinity
    at = 0xff800000u;      // the key of +infinity
    while (at - below > 1u) {
        uint mid = below + (at - below) / 2u;
        uint x = bits_of(mid);
        bool reaches = false;
        if (mid > key_of(v0)) reaches = f32_round(f64_diff(x, v0)) >= d;
        if (reaches) at = mid; else below = mid;
    }
    return at;
}
