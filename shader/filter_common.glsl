// filter_common.glsl -- what filter_y.comp and filter_x.comp share. Not a
// shader of its own: each includes it after declaring its buffers, its push
// constants, MODE, MASK_LO, MASK_HI, TAPS, SKIPPED, FLIPPED and MASKED.
//
// Everything that tells one call from another is a specialization constant
// (src/core/gpu_image_core.h, "Passes"): the mode, the flags and the
// kernel's extents. So every test below of MODE or of a flag is decided
// before the shader runs, and the driver compiles the case at hand alone.
// There is no branch for each pixel or each tap, which V3D, the Raspberry
// Pi 5's GPU, would run both sides of.
//
// Nor is there a local array. V3D's compiler puts an array that is indexed
// with a variable, such as a loop's counter, in scratch memory, and it does
// so before it unrolls the loops: so even in an unrolled loop, each use of
// the array goes through memory. With the sums in an array, each tap read
// its sum from memory, added to it, wrote it back and waited for the write.
// So each sum is a variable of its own.
//
// And the unrolled code must fit in the registers of 4 threads. When it does
// not, V3D's compiler rolls the loops up again rather than run 2 threads, and
// then each tap waits for its read before the next. So the passes that
// would need the most registers -- a kernel larger than the image, mode
// constant with CHUNK taps or more in one row or one column, and a 2-D
// kernel whose weights the shader tests (above 9 taps) -- are loops
// instead (LOOP), as is a kernel too large to unroll. For a kernel of one
// row or one column, LOOP takes CHUNK unrolled taps at a time. For a 2-D
// kernel, LOOP iterates row by row without dividing each tap's index by the
// kernel's width, unrolling a row of up to 5 taps or taking CHUNK_2D at a
// time. In mode constant, a 2-D unrolled kernel also splits interior
// workgroups (no fold, no edge test, no select) from edge workgroups (a row
// loop without division). The host picks them (src/core/gpu_image_core.h).

// The modes: gpu_img_mode, and SciPy's NI_ExtendMode.
const uint NEAREST = 0u;
const uint WRAP = 1u;
const uint REFLECT = 2u;
const uint MIRROR = 3u;
const uint CONSTANT = 4u;

// The flags: GPU_IMG_FILTER_* in src/core/gpu_image_core.h.
const uint SKIP = 1u;        // leave out the weights of magnitude <= 2^-52, and NaN
const uint FLIP = 2u;        // take the weights in reverse order (convolve)
const uint COPY = 4u;        // copy the input (filter_y)
const uint GENERAL_Y = 8u;   // a tap reaches more than a period past the top or the bottom
const uint GENERAL_X = 16u;  // the same past the left or the right
const uint LOOP = 32u;       // the taps are a loop of CHUNK unrolled taps, one pixel an invocation
const uint MASK = 64u;       // MASK_LO and MASK_HI give the weights SKIP leaves out

// The taps that LOOP unrolls at a time: their reads overlap. CHUNK is for
// a kernel of one row or one column; CHUNK_2D is for a row of a 2-D kernel
// wider than 5 weights (rows of 2 to 5 weights unroll all at once).
const int CHUNK = 8;
const int CHUNK_2D = 4;

// s mod p for p > 0, in 0 .. p - 1, also for a negative s. GLSL leaves %
// undefined for negative operands, so it only sees non-negative ones.
int modulo(int s, int p) {
    return s >= 0 ? s % p : p - 1 - (-(s + 1)) % p;
}

// The pixel that index s reads on an axis of n pixels.
//
// With `general` false the core has made sure that no tap of a pixel that
// is stored reaches more than n pixels past an edge (n - 1 for mirror), so
// one fold is enough, and it is a few selects and no division (V3D has no
// integer division). With `general` true the kernel is larger than the
// image, and the index is reduced by the mode's period first.
//
// Nearest and constant read the nearest pixel; constant then takes cval
// instead (pixel() in each shader). The clamp also keeps inside the image
// the reads of the invocations past the last row or column, whose results
// are not stored.
int fold(int s, int n, uint mode, bool general) {
    int r = s;
    if (mode == WRAP) {
        r = general ? modulo(s, n) : s + (s < 0 ? n : 0) - (s >= n ? n : 0);
    } else if (mode == REFLECT) {              // d c b a | a b c d | d c b a
        if (general) {
            int m = modulo(s, 2 * n);
            r = m < n ? m : 2 * n - 1 - m;
        } else {
            int t = s < 0 ? -1 - s : s;
            r = min(t, 2 * n - 1 - t);
        }
    } else if (mode == MIRROR) {               //   d c b | a b c d | c b a
        if (general) {
            int m = modulo(s, max(2 * n - 2, 1));
            r = n == 1 ? 0 : (m < n ? m : 2 * n - 2 - m);
        } else {
            int t = abs(s);
            r = min(t, 2 * n - 2 - t);
        }
    }
    return clamp(r, 0, n - 1);
}

// One comparison: a negative s, as uint, is above any n.
bool outside(int s, int n) {
    return uint(s) >= uint(n);
}

// SciPy's correlate leaves out a weight w with |w| <= DBL_EPSILON (2^-52),
// which leaves out NaN too. In bits: magnitude above 2^-52 (0x25800000) and
// at most infinity's (0x7f800000), as one unsigned range test.
bool used(uint bits) {
    uint m = bits & 0x7fffffffu;
    return (m - 0x25800001u) < 0x5a000000u;
}

// Whether tap k, in the order a correlation takes the weights, is in the
// sum at all. With MASKED the core has seen the weights (an Array) and given
// one bit for each, so a tap SKIP leaves out is not in the compiled code.
// Without, every tap is, and tap() tests the weight as the shader runs (a
// GPU::SFloat kernel, which the host does not read).
bool kept(int k) {
    int i = FLIPPED ? TAPS - 1 - k : k;
    uint word = i < 32 ? MASK_LO : MASK_HI;
    return !MASKED || ((word >> uint(i & 31)) & 1u) != 0u;
}

// Weight k of the kernel times v, in the order a correlation takes the
// weights. A weight left out gives +0.0, which leaves the sum as it is: the
// sum starts at +0.0 and so is never -0.0, and NaN or infinity times the
// weight never gets in.
float tap(int k, float v) {
    uint bits = weights[FLIPPED ? TAPS - 1 - k : k];
    float p = uintBitsToFloat(bits) * v;
    return (SKIPPED && !MASKED && !used(bits)) ? 0.0 : p;
}

// The sum as the result. SciPy's correlate and convolve (SKIPPED) start
// their sum at 0.0, so they never give -0.0; a compiler may fold the first
// 0.0 + p into p, which is -0.0 when p is. Done on the bits, which no
// compiler folds away. gaussian_filter (SciPy's correlate1d) starts from a
// product, and keeps its sum as it is.
float finish(float sum) {
    return (SKIPPED && floatBitsToUint(sum) == 0x80000000u) ? 0.0 : sum;
}
