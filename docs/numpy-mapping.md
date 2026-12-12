# Python to mruby-gpu-image

What a Python program does with matplotlib or Pillow, and the same thing here. `a` is a two-dimensional float32 array, and `rgb` and `gray` are uint8 arrays. In Python they are NumPy or CuPy arrays (a CuPy array must come to the host first, with `cupy.asnumpy`, before matplotlib or Pillow can take it); here they are `GPU::SFloat` and `GPU::UInt8`.

```python
import matplotlib
from matplotlib.colors import Normalize
from PIL import Image
```

Every function below is also a method of the array: `a.colormap(:viridis, vmin: 0, vmax: 1)` is `GPU::Image.colormap(a, :viridis, vmin: 0, vmax: 1)`, `rgb.write_png("out.png")` is `GPU::Image.write_png("out.png", rgb)`, and `rgb.encode_png` is `GPU::Image.encode_png(rgb)`. So `a.colormap.write_png("out.png")` is matplotlib's `imsave('out.png', a)`.

## Colormaps

| Python | mruby-gpu-image | Notes |
|---|---|---|
| `matplotlib.colormaps['viridis'](Normalize(vmin, vmax)(a), bytes=True)[..., :3]` | `GPU::Image.colormap(a, :viridis, vmin: vmin, vmax: vmax)` | The same bytes, also for values on the boundary between two entries, on every device: the host does matplotlib's arithmetic (matplotlib 3.9 with NumPy 2, float32 input) and the GPU only compares. Entry `floor(256 t)` of 256; values outside the limits get the first or the last color. The result is `[height, width, 3]`; matplotlib's has a fourth channel, alpha. Computed on the GPU. |
| `matplotlib.colormaps['viridis'](Normalize()(a), bytes=True)[..., :3]` | `GPU::Image.colormap(a)` | viridis is the default, as in matplotlib. Without limits, both take the smallest and the largest value. This gem skips NaN and infinity when it looks for them, as `imshow` does; `Normalize()` alone does not. The GPU finds them, so nothing is read on the host. |
| `Normalize(vmin=0)(a)` | `GPU::Image.colormap(a, vmin: 0)` | One limit given, the other from the data. The host reads the values for this. |
| `matplotlib.colormaps['gray']`, `['magma']`, `['inferno']`, `['plasma']` | `:gray`, `:magma`, `:inferno`, `:plasma` | The names are matplotlib's. `GPU::Image.colormaps` lists them. `:gray` is exactly `[i, i, i]` for entry `i`; matplotlib's gray is one less for some entries, a rounding effect. |
| `list(matplotlib.colormaps)` | `GPU::Image.colormaps` | Five here. |
| `cmap.set_bad('black')` | (always) | NaN becomes `[0, 0, 0]`. matplotlib's default is black with alpha 0, which is black once the alpha channel is dropped. The color cannot be changed yet. |
| `cmap.set_under(...)`, `cmap.set_over(...)` | not available | Values outside the limits always get the first or the last color, matplotlib's default. |
| `matplotlib.colormaps['viridis_r']` | not available | No reversed colormaps yet. |
| `Normalize(vmin, vmax)` with `vmin > vmax` raises `ValueError` | raises `ArgumentError` | A limit beyond the float32 range (±3.4e38) raises `ArgumentError` too; matplotlib computes with it and gives infinity or NaN. |
| `Normalize(3, 3)(a)` is 0 everywhere | `GPU::Image.colormap(a, vmin: 3, vmax: 3)` | Every value gets the first color, NaN and infinity too, as in matplotlib. |
| `LogNorm`, `PowerNorm`, ... | not available | Scale the array first, with mruby-gpu-narray. |

## PNG output

| Python | mruby-gpu-image | Notes |
|---|---|---|
| `Image.fromarray(rgb).save('out.png')` | `GPU::Image.write_png("out.png", rgb)` | `rgb` is uint8, `[height, width, 3]`. Returns the number of bytes written. |
| `Image.fromarray(gray).save('out.png')` | `GPU::Image.write_png("out.png", gray)` | `gray` is uint8, `[height, width]`: an 8-bit grayscale PNG. |
| `matplotlib.pyplot.imsave('out.png', rgb)` | `GPU::Image.write_png("out.png", rgb)` | The path comes first in both. `imsave` writes RGBA; this writes RGB. |
| `matplotlib.pyplot.imsave('out.png', a, cmap='viridis', vmin=0, vmax=1)` | `GPU::Image.write_png("out.png", GPU::Image.colormap(a, :viridis, vmin: 0, vmax: 1))` | `imsave` does both steps for a two-dimensional array; here they are two calls. |
| `matplotlib.pyplot.imsave('out.png', gray, cmap='gray', vmin=0, vmax=255)` | `GPU::Image.write_png("out.png", gray)` | A uint8 array is written as it is, with no colormap. |
| `buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format='png'); buf.getvalue()` | `GPU::Image.encode_png(rgb)` | The file's bytes, as a `String`. |
| `cv2.imencode('.png', bgr)[1].tobytes()` | `GPU::Image.encode_png(rgb)` | OpenCV's channel order is BGR; this gem's is RGB. |
| `Image.fromarray(rgba).save(...)`, 16-bit images | not available | Only 8-bit gray and RGB. |
| `Image.open('in.png')`, `matplotlib.pyplot.imread` | not available | The gem writes PNG files and does not read them. |

The files differ from Pillow's in size, not in content: Pillow compresses with zlib's dynamic Huffman codes, this gem with the fixed ones (see the README, "Design"). Every PNG reader shows the same pixels.
