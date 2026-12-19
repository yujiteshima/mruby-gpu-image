#!/usr/bin/env python3
"""Check test/reference/*.png with a decoder this gem did not write.

    python3 tools/check_png.py                 # the reference images
    python3 tools/check_png.py --sips          # also decode them with macOS's sips
    python3 tools/check_png.py --matplotlib    # take viridis from matplotlib, not from src/
    python3 tools/check_png.py file.png ...    # only decode these and print what they hold

It reads a PNG with Python's zlib (the real zlib, not src/core/png.c): it checks
the signature and each chunk's CRC, inflates the IDAT data, undoes the row
filters, and compares the pixels with the same formulas test/image_test.rb
makes the images from. Only the standard library is needed, except with
--matplotlib.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


FILTERS = ["None", "Sub", "Up", "Average", "Paeth"]


def decode(path, filters=None):
    """Return (width, height, channels, pixels) of an 8-bit gray or RGB PNG.

    The filter type of each row is added to the set `filters`, if one is given.
    """
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad signature"
    at = 8
    chunks = []
    while at < len(data):
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length:at + 12 + length])
        assert zlib.crc32(kind + body) == crc, "bad CRC in %r" % kind
        chunks.append((kind, body))
        at += 12 + length
    assert at == len(data), "bytes after the last chunk"
    assert chunks[0][0] == b"IHDR" and chunks[-1] == (b"IEND", b""), "chunk order"
    width, height, depth, color, comp, filt, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (depth, comp, filt, interlace) == (8, 0, 0, 0), "unexpected IHDR"
    channels = {0: 1, 2: 3}[color]
    raw = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    stride = width * channels
    assert len(raw) == height * (stride + 1), "wrong amount of pixel data"

    pixels = bytearray()
    prev = bytearray(stride)
    for y in range(height):
        line = raw[y * (stride + 1):(y + 1) * (stride + 1)]
        kind, row = line[0], bytearray(line[1:])
        if filters is not None:
            filters.add(kind)
        for i in range(stride):
            a = row[i - channels] if i >= channels else 0
            b = prev[i]
            c = prev[i - channels] if i >= channels else 0
            if kind == 0:
                pred = 0
            elif kind == 1:
                pred = a
            elif kind == 2:
                pred = b
            elif kind == 3:
                pred = (a + b) // 2
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
            else:
                raise AssertionError("bad filter %d" % kind)
            row[i] = (row[i] + pred) & 0xFF
        pixels += row
        prev = row
    return width, height, channels, bytes(pixels)


def decode_with_sips(path):
    """Decode with macOS's Image I/O: sips converts to BMP, which is read here."""
    with tempfile.TemporaryDirectory() as tmp:
        bmp = os.path.join(tmp, "out.bmp")
        subprocess.run(["sips", "-s", "format", "bmp", path, "--out", bmp],
                       check=True, stdout=subprocess.DEVNULL)
        data = open(bmp, "rb").read()
    offset, = struct.unpack("<I", data[10:14])
    width, height, planes, bpp, compression = struct.unpack("<iiHHI", data[18:34])
    assert compression in (0, 3) and bpp in (24, 32), "unexpected BMP (%d bpp)" % bpp
    step = bpp // 8
    stride = (width * step + 3) & ~3
    rows = []
    for y in range(abs(height)):
        line = data[offset + y * stride:offset + y * stride + width * step]
        rows.append([(line[x * step + 2], line[x * step + 1], line[x * step]) for x in range(width)])
    if height > 0:
        rows.reverse()   # a BMP is stored bottom row first
    return width, abs(height), rows


def viridis(use_matplotlib):
    if use_matplotlib:
        import matplotlib
        import numpy
        table = matplotlib.colormaps["viridis"](numpy.arange(256), bytes=True)
        return [tuple(int(v) for v in row[:3]) for row in table], "matplotlib %s" % matplotlib.__version__
    src = open(os.path.join(ROOT, "src", "core", "colormap_data.h")).read()
    body = re.search(r"image_cmap_viridis\[256\]\[3\] = \{(.*?)\};", src, re.S).group(1)
    table = [tuple(int(v) for v in row) for row in re.findall(r"\{\s*(\d+),\s*(\d+),\s*(\d+)\}", body)]
    assert len(table) == 256
    return table, "src/core/colormap_data.h"


def expected(use_matplotlib):
    """name -> (width, height, channels, pixels), as test/image_test.rb makes them."""
    noise = bytearray()
    state = 1
    for _ in range(1024):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        noise.append((state >> 16) & 0xFF)
    table, source = viridis(use_matplotlib)
    ramp = b"".join(bytes(table[x]) for x in range(256)) * 16
    rings = b"".join(bytes(table[(((x - 80) ** 2 + (y - 80) ** 2) >> 5) & 255])
                     for y in range(160) for x in range(160))
    return {
        "gray16": (16, 16, 1, bytes(range(256))),
        "rgb16": (16, 16, 3, bytes(v for y in range(16) for x in range(16)
                                   for v in (x * 17, y * 17, (x ^ y) * 17))),
        "noise32": (32, 32, 1, bytes(noise)),
        "flat": (512, 64, 1, bytes([7]) * (512 * 64)),
        "gray1": (1, 1, 1, bytes([200])),
        "rgb1": (1, 1, 3, bytes([10, 20, 30])),
        "viridis_ramp": (256, 16, 3, ramp),
        "rings": (200, 200, 1, bytes(((x * x + y * y) >> 5) & 255
                                     for y in range(200) for x in range(200))),
        "wave": (160, 120, 1, bytes((x * 37 + y * 2) & 255
                                    for y in range(120) for x in range(160))),
        "viridis_rings": (160, 160, 3, rings),
    }, source


def main():
    args = sys.argv[1:]
    use_sips = "--sips" in args
    use_matplotlib = "--matplotlib" in args
    files = [a for a in args if not a.startswith("--")]
    if files:
        for path in files:
            used = set()
            width, height, channels, pixels = decode(path, used)
            print("%s: %dx%d, %s, filter %s, first pixels %s" % (
                path, width, height, "gray" if channels == 1 else "RGB",
                "/".join(FILTERS[k] for k in sorted(used)), list(pixels[:4 * channels])))
        return 0

    images, source = expected(use_matplotlib)
    print("viridis from %s" % source)
    failed = 0
    all_used = set()
    for name, want in sorted(images.items()):
        path = os.path.join(ROOT, "test", "reference", name + ".png")
        try:
            used = set()
            got = decode(path, used)
            all_used |= used
            assert got[:3] == want[:3], "is %dx%d with %d channels" % got[:3]
            assert got[3] == want[3], "pixels differ"
            note = "zlib"
            if use_sips:
                width, height, rows = decode_with_sips(path)
                assert (width, height) == want[:2], "sips reads %dx%d" % (width, height)
                c = want[2]
                for y in range(height):
                    for x in range(width):
                        p = want[3][(y * width + x) * c:(y * width + x + 1) * c]
                        rgb = tuple(p) if c == 3 else (p[0],) * 3
                        assert rows[y][x] == rgb, "sips reads %r at (%d, %d), not %r" % (rows[y][x], x, y, rgb)
                note += " and sips"
            print("ok   %-13s %dx%d %s, %d bytes, filter %s (%s)" % (
                name, want[0], want[1], "gray" if want[2] == 1 else "RGB",
                os.path.getsize(path), "/".join(FILTERS[k] for k in sorted(used)), note))
        except (AssertionError, zlib.error, OSError, subprocess.CalledProcessError) as e:
            failed += 1
            print("FAIL %-13s %s" % (name, e))
    # The encoder chooses among these four, and the references are there to
    # show each of them decoded.
    missing = [FILTERS[k] for k in (0, 1, 2, 4) if k not in all_used]
    if missing:
        failed += 1
        print("FAIL no reference uses the filter %s" % ", ".join(missing))
    print("%d images, %d failed" % (len(images), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
