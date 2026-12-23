// ext_common.glsl -- boundary folding and coordinate mapping helpers shared
// by the extended shaders (filter_c.comp, uniform_filter.comp,
// median_filter.comp, affine.comp). Kept separate from filter_common.glsl so
// existing 2-D filter shaders stay untouched.

const uint EXT_NEAREST       = 0u;
const uint EXT_WRAP          = 1u;
const uint EXT_REFLECT       = 2u;
const uint EXT_MIRROR        = 3u;
const uint EXT_CONSTANT      = 4u;
const uint EXT_GRID_WRAP     = 5u;
const uint EXT_GRID_CONSTANT = 6u;

// s mod p for p > 0, in 0 .. p - 1, safe for negative s.
int ext_modulo(int s, int p) {
    return s >= 0 ? s % p : p - 1 - (-(s + 1)) % p;
}

// One unsigned compare: negative s wraps above any positive n.
bool ext_outside(int s, int n) {
    return uint(s) >= uint(n);
}

// Boundary index folding for filter modes (0..4), matching SciPy's NI_ExtendMode
// and filter_common.glsl's fold().
int ext_fold(int s, int n, uint mode, bool general) {
    int r = s;
    if (mode == EXT_WRAP) {
        r = general ? ext_modulo(s, n) : s + (s < 0 ? n : 0) - (s >= n ? n : 0);
    } else if (mode == EXT_REFLECT) {              // d c b a | a b c d | d c b a
        if (general) {
            int m = ext_modulo(s, 2 * n);
            r = m < n ? m : 2 * n - 1 - m;
        } else {
            int t = s < 0 ? -1 - s : s;
            r = min(t, 2 * n - 1 - t);
        }
    } else if (mode == EXT_MIRROR) {               //   d c b | a b c d | c b a
        if (general) {
            int m = ext_modulo(s, max(2 * n - 2, 1));
            r = n == 1 ? 0 : (m < n ? m : 2 * n - 2 - m);
        } else {
            int t = abs(s);
            r = min(t, 2 * n - 2 - t);
        }
    }
    return clamp(r, 0, n - 1);
}

// SciPy's map_coordinate() (ni_interpolation.c) in float32 for geometric
// transforms (shift, rotate, affine_transform).
float ext_map_coord(float c, int len, uint mode) {
    if (c < 0.0) {
        if (mode == EXT_MIRROR) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz2 = float(2 * len - 2);
                c = sz2 * floor(-c / sz2) + c;
                c = c <= float(1 - len) ? c + sz2 : -c;
            }
        } else if (mode == EXT_REFLECT) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz2 = float(2 * len);
                if (c < -sz2) c = sz2 * floor(-c / sz2) + c;
                c = c < float(-len) ? c + sz2 : (-c - 1.0);
                // Keep tiny negative inputs inside (-1, 0) as SciPy's -1e-15
                // guard does in float64.
                if (c <= -1.0) c = 0.0;
            }
        } else if (mode == EXT_WRAP) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz = float(len - 1);
                c += sz * (floor(-c / sz) + 1.0);
            }
        } else if (mode == EXT_GRID_WRAP) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz = float(len);
                // trunc() matches C's (int64_t) cast toward zero for -1 < c < 0.
                c += sz * (trunc((-1.0 - c) / sz) + 1.0);
            }
        } else if (mode == EXT_NEAREST) {
            c = 0.0;
        } else if (mode == EXT_CONSTANT) {
            c = -1.0;
        }
    } else if (c > float(len - 1)) {
        if (mode == EXT_MIRROR) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz2 = float(2 * len - 2);
                c -= sz2 * floor(c / sz2);
                if (c >= float(len)) c = sz2 - c;
            }
        } else if (mode == EXT_REFLECT) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz2 = float(2 * len);
                c -= sz2 * floor(c / sz2);
                if (c >= float(len)) c = sz2 - c - 1.0;
            }
        } else if (mode == EXT_WRAP) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz = float(len - 1);
                c -= sz * floor(c / sz);
            }
        } else if (mode == EXT_GRID_WRAP) {
            if (len <= 1) {
                c = 0.0;
            } else {
                float sz = float(len);
                c -= sz * floor(c / sz);
            }
        } else if (mode == EXT_NEAREST) {
            c = float(len - 1);
        } else if (mode == EXT_CONSTANT) {
            c = -1.0;
        }
    }
    return c;
}
