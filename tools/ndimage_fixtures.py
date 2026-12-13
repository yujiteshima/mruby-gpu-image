#!/usr/bin/env python3
"""Make the SciPy results that test/image_test.rb compares the GPU with.

    python3 tools/ndimage_fixtures.py                    # test/fixtures/ndimage.txt
    python3 tools/ndimage_fixtures.py --random 400 OUT   # 400 random cases into OUT

Run it in a virtual environment with SciPy (1.13 made the committed file):

    python3 -m venv .venv && .venv/bin/pip install scipy
    .venv/bin/python tools/ndimage_fixtures.py

The committed file is small: a few hundred values for each kind of case. The
random cases are for a longer run on a device, which test/image_test.rb
reads with --ndimage OUT; they are not committed.

The file has three lines for each case:

    input <height> <width> <seed> <special values: index:value,...  or ->
    <call>
    expect <height> <width> <tolerance> <values, row-major>

and the calls are

    gaussian_filter <sigma0> <sigma1> <order0> <order1> <mode0> <mode1> <cval> <truncate> <radius0> <radius1>
    zoom <zoom0> <zoom1> <order> <mode> <cval> <grid_mode 0|1>
    correlate|convolve <kh> <kw> <origin0> <origin1> <mode> <cval> <array|gpu> <weights, row-major>

with "-" for a radius that is not given. The input's values are a formula of
the index, the same in test/image_test.rb, and exact in float32:

    value(i) = ((i * 7919 + seed * 104729) % 4093 - 2046) / 128

A special value replaces the formula at an index: nan, inf, -inf or -0.

The tolerance is README.md's ("Tolerance"): for a filter
(taps + 2 * passes) * 2^-24 * W * M, where W is the sum of |weight| (the
product of both passes' for gaussian_filter) and M the largest |value| the
filter can read (cval included in constant mode); for zoom of order 1
16 * 2^-24 * M; and 0 for zoom of order 0, which copies values.
"""

import math
import random
import sys
import warnings

import numpy as np
import scipy
import scipy.ndimage as ndi
from scipy.ndimage._filters import _gaussian_kernel1d

U = 2.0 ** -24
FILTER_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]
ZOOM_MODES = ["constant", "nearest", "reflect", "mirror", "wrap",
              "grid-constant", "grid-wrap", "grid-mirror"]


def value(i, seed):
    return ((i * 7919 + seed * 104729) % 4093 - 2046) / 128.0


SPECIAL = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf, "-0": -0.0}


def make_input(h, w, seed, specials):
    a = np.array([value(i, seed) for i in range(h * w)], dtype=np.float64)
    for index, kind in specials:
        a[index] = SPECIAL[kind]
    return a.astype(np.float32).reshape(h, w)


def fmt32(v):
    """A float32 as text that reads back as the same float32."""
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if v == 0.0:
        return "-0" if math.copysign(1.0, v) < 0 else "0"
    return "%.9g" % v


def fmt(v):
    """An argument: Python's shortest text for the double."""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return repr(float(v))


def largest(a, cval=None):
    finite = a[np.isfinite(a)]
    m = float(np.max(np.abs(finite))) if finite.size else 0.0
    if cval is not None and math.isfinite(cval):
        m = max(m, abs(cval))
    return m


class Writer:
    def __init__(self):
        self.lines = [
            "ndimage-fixtures 1",
            "# Made by tools/ndimage_fixtures.py with SciPy %s and NumPy %s. Do not edit."
            % (scipy.__version__, np.__version__),
        ]

    def case(self, h, w, seed, specials, call, out, tol):
        sp = ",".join("%d:%s" % (i, k) for i, k in specials) or "-"
        self.lines.append("input %d %d %d %s" % (h, w, seed, sp))
        self.lines.append(call)
        values = " ".join(fmt32(v) for v in out.reshape(-1))
        self.lines.append(("expect %d %d %s %s" % (out.shape[0], out.shape[1], fmt(tol), values)).rstrip())

    def write(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")


def gaussian(wr, h, w, seed, specials, sigma, order=0, mode="reflect", cval=0.0,
             truncate=4.0, radius=None):
    a = make_input(h, w, seed, specials)
    s = sigma if isinstance(sigma, (list, tuple)) else [sigma, sigma]
    o = order if isinstance(order, (list, tuple)) else [order, order]
    m = mode if isinstance(mode, (list, tuple)) else [mode, mode]
    r = radius if isinstance(radius, (list, tuple)) else [radius, radius]
    out = ndi.gaussian_filter(a, s, order=o, mode=m, cval=cval, truncate=truncate,
                              radius=r)
    taps, passes, wsum = 0, 0, 1.0
    for ax in range(2):
        if s[ax] > 1e-15:
            rad = r[ax] if r[ax] is not None else int(truncate * float(s[ax]) + 0.5)
            k = _gaussian_kernel1d(float(s[ax]), o[ax], rad)
            taps += k.size
            passes += 1
            wsum *= float(np.sum(np.abs(k)))
    constant = "constant" in m or "grid-constant" in m
    tol = (taps + 2 * passes) * U * wsum * largest(a, cval if constant else None)
    call = "gaussian_filter %s %s %d %d %s %s %s %s %s %s" % (
        fmt(s[0]), fmt(s[1]), o[0], o[1], m[0], m[1], fmt(cval), fmt(truncate),
        "-" if r[0] is None else str(r[0]), "-" if r[1] is None else str(r[1]))
    wr.case(h, w, seed, specials, call, out, tol)


def zoom(wr, h, w, seed, specials, z, order, mode="constant", cval=0.0, grid_mode=False):
    a = make_input(h, w, seed, specials)
    zz = z if isinstance(z, (list, tuple)) else [z, z]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # grid_mode with constant or wrap
        out = ndi.zoom(a, zz, order=order, mode=mode, cval=cval, grid_mode=grid_mode)
    tol = 0.0 if order == 0 else 16 * U * largest(a, cval)
    call = "zoom %s %s %d %s %s %d" % (fmt(zz[0]), fmt(zz[1]), order, mode, fmt(cval),
                                      1 if grid_mode else 0)
    wr.case(h, w, seed, specials, call, out, tol)


def correlate(wr, h, w, seed, specials, weights, convolve=False, mode="reflect", cval=0.0,
              origin=0, source="array"):
    a = make_input(h, w, seed, specials)
    k = np.array(weights, dtype=np.float64)
    if source == "gpu":
        assert np.array_equal(k.astype(np.float32).astype(np.float64), k, equal_nan=True)
    o = origin if isinstance(origin, (list, tuple)) else [origin, origin]
    f = ndi.convolve if convolve else ndi.correlate
    out = f(a, k, mode=mode, cval=cval, origin=o)
    used = np.abs(k) > np.finfo(np.float64).eps   # NaN is False
    taps = int(np.count_nonzero(used))
    wsum = float(np.sum(np.abs(k[used])))
    tol = (taps + 2) * U * wsum * largest(a, cval if mode in ("constant", "grid-constant") else None)
    call = "%s %d %d %d %d %s %s %s %s" % (
        "convolve" if convolve else "correlate", k.shape[0], k.shape[1], o[0], o[1], mode,
        fmt(cval), source, " ".join(fmt(v) if not math.isnan(v) else "nan" for v in k.reshape(-1)))
    wr.case(h, w, seed, specials, call, out, tol)


def committed(wr):
    # ---- gaussian_filter ----
    gaussian(wr, 1, 1, 1, [], 1.0)
    gaussian(wr, 1, 7, 2, [], 1.5)
    gaussian(wr, 7, 1, 3, [], 1.5, mode="mirror")
    for i, mode in enumerate(FILTER_MODES):
        gaussian(wr, 5, 6, 4 + i, [], 1.0, mode=mode)
    gaussian(wr, 5, 6, 9, [], 1.0, mode="constant", cval=2.5)
    gaussian(wr, 6, 5, 10, [], [2.0, 0.5], mode="wrap")
    gaussian(wr, 3, 130, 11, [], 3.0)                  # wider than a workgroup, kernel taller than the image
    gaussian(wr, 130, 3, 12, [], 1.2, mode="nearest")
    gaussian(wr, 9, 10, 13, [], 1.0, order=1)
    gaussian(wr, 9, 10, 14, [], [1.5, 1.0], order=[2, 0], mode="mirror")
    gaussian(wr, 8, 8, 15, [], 1.0, order=[0, 3], mode="nearest")
    gaussian(wr, 4, 5, 16, [(3, "nan"), (7, "-0"), (12, "inf")], 0.0)   # no axis: a copy
    gaussian(wr, 6, 7, 17, [], 1.0, truncate=2.0)
    gaussian(wr, 6, 7, 18, [], 2.0, radius=[1, 3])
    gaussian(wr, 6, 7, 19, [], [1e-16, 1.5])         # SciPy leaves the first axis alone
    gaussian(wr, 8, 9, 20, [(10, "nan"), (31, "inf"), (40, "-inf"), (60, "inf"), (64, "-inf")], 1.0)
    gaussian(wr, 8, 9, 21, [(22, "inf")], 1.0, order=1)
    gaussian(wr, 0, 5, 22, [], 1.0)
    gaussian(wr, 4, 0, 23, [], 1.0)
    for i, mode in enumerate(["reflect", "mirror", "wrap", "nearest", "constant"]):
        gaussian(wr, 4, 4, 24 + i, [], 4.0, mode=mode)   # a kernel of 33 on 4 pixels
    gaussian(wr, 2, 3, 29, [], 6.0, mode="mirror")
    gaussian(wr, 6, 7, 30, [], 1.0, mode=["reflect", "constant"], cval=-1.0)
    gaussian(wr, 6, 7, 31, [], 1.0, mode="grid-wrap")
    gaussian(wr, 6, 7, 32, [], 1.0, mode="grid-constant", cval=1.5)
    gaussian(wr, 5, 5, 33, [], 0.5, truncate=0.4)       # radius 0: one tap
    # An odd order with radius 0: axis 1's one weight is 0, so is the
    # tolerance, and the zeros' signs differ (README.md, "Tolerance").
    gaussian(wr, 65, 100, 34, [], 6.0, order=5, mode="mirror", cval=2.5, radius=[1, 0])

    # ---- zoom ----
    zoom(wr, 5, 3, 40, [], 1.5, 0)                       # [8, 4]: 7.5 -> 8, 4.5 -> 4
    zoom(wr, 7, 1, 41, [], 0.5, 1)                        # [4, 0]: 0.5 -> 0
    for i, mode in enumerate(ZOOM_MODES):
        zoom(wr, 3, 5, 42 + i, [], 1.5, 1, mode=mode, cval=0.75)
        zoom(wr, 3, 5, 52 + i, [], 1.7, 0, mode=mode, cval=0.75)
    for i, mode in enumerate(ZOOM_MODES):
        zoom(wr, 4, 3, 62 + i, [], 2.0, 1, mode=mode, cval=-2.0, grid_mode=True)
        zoom(wr, 5, 6, 72 + i, [], 0.6, 1, mode=mode, cval=-2.0, grid_mode=True)
    zoom(wr, 4, 6, 82, [], [2.0, 0.5], 1)
    zoom(wr, 1, 1, 83, [], 3.0, 1)
    zoom(wr, 1, 1, 84, [], 3.0, 1, grid_mode=True, mode="grid-constant", cval=5.0)
    zoom(wr, 5, 5, 85, [], 1.0, 1)
    zoom(wr, 6, 7, 86, [(4, "nan"), (20, "inf"), (33, "-inf"), (9, "-0")], 1.7, 1, mode="reflect")
    zoom(wr, 6, 7, 87, [(4, "nan"), (20, "inf"), (33, "-inf"), (9, "-0"), (0, "-0")], 1.7, 0, mode="reflect")
    zoom(wr, 3, 70, 88, [], 2.0, 1, mode="nearest")      # [6, 140]
    zoom(wr, 2, 2, 89, [], 0.2, 1)                        # [0, 0]
    zoom(wr, 9, 4, 90, [], [0.34, 2.6], 0, mode="mirror")

    # ---- correlate and convolve ----
    k33 = [[1.0, -2.0, 0.5], [0.25, 3.0, -1.0], [2.0, 0.0, -0.5]]
    for i, mode in enumerate(FILTER_MODES):
        correlate(wr, 5, 6, 100 + i, [], k33, mode=mode, cval=1.25)
        correlate(wr, 5, 6, 105 + i, [], k33, mode=mode, cval=1.25, convolve=True)
    correlate(wr, 5, 6, 110, [], k33, source="gpu")
    correlate(wr, 5, 6, 111, [], k33, convolve=True, source="gpu", mode="wrap")
    k22 = [[1.0, 2.0], [3.0, -4.0]]
    correlate(wr, 4, 5, 112, [], k22)
    correlate(wr, 4, 5, 113, [], k22, convolve=True)
    correlate(wr, 4, 5, 114, [], k22, origin=-1)
    correlate(wr, 4, 5, 115, [], k22, convolve=True, origin=[0, -1])
    correlate(wr, 4, 5, 116, [], k22, convolve=True, origin=[-1, 0], source="gpu")
    k42 = [[1.0, 0.5], [-1.0, 2.0], [0.25, 0.0], [1.5, -0.75]]
    correlate(wr, 6, 5, 117, [], k42, origin=[1, 0], mode="mirror")
    correlate(wr, 6, 5, 118, [], k42, origin=[-2, -1], convolve=True, mode="nearest")
    k55 = [[(i * 5 + j) % 7 - 3.0 for j in range(5)] for i in range(5)]
    for i, mode in enumerate(FILTER_MODES):
        correlate(wr, 3, 4, 120 + i, [], k55, mode=mode, cval=-0.5)   # a kernel larger than the image
    cross = [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]
    correlate(wr, 6, 6, 125, [(14, "nan"), (27, "inf")], cross)        # a zero weight leaves NaN out
    correlate(wr, 6, 6, 126, [(14, "nan")], cross, source="gpu")
    correlate(wr, 5, 5, 127, [], [[1.0, math.nan, 1.0], [1e-17, 2.0, -1e-17], [1.0, 1.0, 1.0]])
    correlate(wr, 1, 1, 128, [], k33)
    for i, mode in enumerate(FILTER_MODES):
        correlate(wr, 1, 1, 129 + i, [], k33, mode=mode, cval=4.0, convolve=True)
    correlate(wr, 4, 130, 134, [], k33, mode="reflect")                  # wider than a workgroup
    correlate(wr, 7, 1, 135, [], [[1.0], [2.0], [-1.0]], mode="mirror")
    correlate(wr, 1, 7, 136, [], [[1.0, 2.0, -1.0]], mode="wrap")
    correlate(wr, 6, 6, 137, [], k33, mode="grid-constant", cval=3.0)
    correlate(wr, 6, 6, 138, [], k33, mode="grid-wrap", convolve=True)
    correlate(wr, 6, 6, 139, [], k33, mode="grid-mirror", origin=[1, -1])

    # ---- kernels of more than 64 weights, whose taps the shaders loop over ----
    gaussian(wr, 8, 40, 140, [], 9.0)                                 # 73 taps, more than the image is tall
    gaussian(wr, 8, 40, 141, [], [9.0, 0.0], mode="constant", cval=1.5)
    gaussian(wr, 8, 40, 142, [], [0.0, 9.0], mode="mirror", order=[0, 1])
    k99 = [[((i * 9 + j) * 5) % 11 - 5.0 for j in range(9)] for i in range(9)]   # zeros too
    correlate(wr, 10, 12, 143, [], k99, mode="wrap", origin=[1, -2])
    correlate(wr, 10, 12, 144, [(30, "inf")], k99, convolve=True, mode="nearest", source="gpu")
    k1x70 = [[(j * 7) % 13 - 6.0 for j in range(70)]]
    correlate(wr, 3, 90, 145, [], k1x70, mode="reflect")
    correlate(wr, 3, 40, 146, [], k1x70, convolve=True, mode="constant", cval=-1.0)   # wider than the image
    k70x1 = [[(j * 7) % 13 - 6.0] for j in range(70)]
    correlate(wr, 75, 5, 147, [], k70x1, mode="mirror", origin=[3, 0])


def random_cases(wr, count, rng):
    sizes = [1, 2, 3, 4, 5, 7, 8, 16, 31, 63, 64, 65, 100, 127, 129, 200]
    seed = 1000
    for _ in range(count):
        seed += 1
        h, w = rng.choice(sizes), rng.choice(sizes)
        while h * w > 40000:
            h, w = rng.choice(sizes), rng.choice(sizes)
        specials = []
        if rng.random() < 0.3:
            for _ in range(rng.randint(1, 4)):
                specials.append((rng.randrange(h * w), rng.choice(["nan", "inf", "-inf", "-0"])))
            specials = sorted(dict(specials).items())
        kind = rng.choice(["gaussian", "gaussian", "zoom", "zoom", "correlate", "convolve"])
        if kind == "gaussian":
            sigma = [rng.choice([0.0, 0.3, 0.7, 1.0, 1.5, 2.5, 4.0, 7.0, 9.0]) for _ in range(2)]
            order = [rng.choice([0, 0, 0, 1, 2]) for _ in range(2)]
            mode = [rng.choice(FILTER_MODES) for _ in range(2)]
            gaussian(wr, h, w, seed, specials, sigma, order=order, mode=mode,
                     cval=rng.choice([0.0, 1.5, -3.25]), truncate=rng.choice([4.0, 4.0, 2.0, 6.5]))
        elif kind == "zoom":
            # mruby's Arrays hold at most 131072 values (MRB_ARY_LENGTH_MAX),
            # and the test reads an expect line into one.
            z = [3.0, 3.0]
            while round(h * z[0]) * round(w * z[1]) > 65536:
                z = [rng.choice([0.25, 0.5, 0.75, 1.0, 1.3, 1.5, 2.0, 2.7, 3.0]) for _ in range(2)]
            zoom(wr, h, w, seed, specials, z, rng.choice([0, 1]), mode=rng.choice(ZOOM_MODES),
                 cval=rng.choice([0.0, 2.5]), grid_mode=rng.random() < 0.4)
        else:
            kh, kw = rng.randint(1, 9), rng.randint(1, 9)
            k = [[rng.choice([0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 1.75]) for _ in range(kw)] for _ in range(kh)]
            origin = [rng.randint(-(kh // 2), (kh - 1) // 2), rng.randint(-(kw // 2), (kw - 1) // 2)]
            mode = rng.choice(FILTER_MODES)
            # SciPy's correlate in reflect mode reads outside the row for a
            # tap 4n or more pixels before an axis of n (README.md, "Where
            # this differs from SciPy"); a kernel of more than 4n reaches it.
            if mode == "reflect" and ((h > 1 and kh > 4 * h) or (w > 1 and kw > 4 * w)):
                mode = "mirror"
            correlate(wr, h, w, seed, specials, k, convolve=(kind == "convolve"),
                      mode=mode, cval=rng.choice([0.0, 1.5]), origin=origin,
                      source=rng.choice(["array", "gpu"]))


def main(argv):
    wr = Writer()
    if len(argv) >= 3 and argv[0] == "--random":
        random_cases(wr, int(argv[1]), random.Random(int(argv[3]) if len(argv) > 3 else 61))
        wr.write(argv[2])
    elif not argv:
        committed(wr)
        wr.write("test/fixtures/ndimage.txt")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
