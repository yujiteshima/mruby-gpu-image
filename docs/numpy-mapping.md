# Python to mruby-gpu-image

What a Python program does with scipy.ndimage (or CuPy's cupyx.scipy.ndimage), matplotlib or Pillow, and the same thing here. `a` is a two-dimensional float32 array, and `rgb` and `gray` are uint8 arrays. In Python they are NumPy or CuPy arrays (a CuPy array must come to the host first, with `cupy.asnumpy`, before matplotlib or Pillow can take it); here they are `GPU::SFloat` and `GPU::UInt8`.

```python
import matplotlib
from matplotlib.colors import Normalize
from PIL import Image
import scipy.ndimage as ndi
import cupyx.scipy.ndimage as cndi
```

Every function below but `correlate` and `convolve` is also a method of the array: `a.colormap(:viridis, vmin: 0, vmax: 1)` is `GPU::Image.colormap(a, :viridis, vmin: 0, vmax: 1)`, `a.gaussian_filter(2.0)` is `GPU::Image.gaussian_filter(a, 2.0)`, `a.zoom(0.5, order: 1)` is `GPU::Image.zoom(a, 0.5, order: 1)`, `rgb.write_png("out.png")` is `GPU::Image.write_png("out.png", rgb)`, and `rgb.encode_png` is `GPU::Image.encode_png(rgb)`. So `a.colormap.write_png("out.png")` is matplotlib's `imsave('out.png', a)`.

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

## PNG I/O

| Python | mruby-gpu-image | Notes |
|---|---|---|
| `Image.fromarray(rgb).save('out.png')` | `GPU::Image.write_png("out.png", rgb)` | `rgb` is uint8, `[height, width, 3]`. Returns the number of bytes written. |
| `Image.fromarray(gray).save('out.png')` | `GPU::Image.write_png("out.png", gray)` | `gray` is uint8, `[height, width]`: an 8-bit grayscale PNG. |
| `matplotlib.pyplot.imsave('out.png', rgb)` | `GPU::Image.write_png("out.png", rgb)` | The path comes first in both. `imsave` writes RGBA; this writes RGB. |
| `matplotlib.pyplot.imsave('out.png', a, cmap='viridis', vmin=0, vmax=1)` | `GPU::Image.write_png("out.png", GPU::Image.colormap(a, :viridis, vmin: 0, vmax: 1))` | `imsave` does both steps for a two-dimensional array; here they are two calls. |
| `matplotlib.pyplot.imsave('out.png', gray, cmap='gray', vmin=0, vmax=255)` | `GPU::Image.write_png("out.png", gray)` | A uint8 array is written as it is, with no colormap. |
| `buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format='png'); buf.getvalue()` | `GPU::Image.encode_png(rgb)` | The file's bytes, as a `String`. |
| `cv2.imencode('.png', bgr)[1].tobytes()` | `GPU::Image.encode_png(rgb)` | OpenCV's channel order is BGR; this gem's is RGB. |
| `numpy.asarray(Image.open('in.png'))` | `GPU::Image.read_png("in.png")` | Decodes non-interlaced 8-bit (`GPU::UInt8`) or 16-bit (`GPU::UInt16`, host byte order) grayscale (`[height, width]`), RGB (`[height, width, 3]`) and RGBA (`[height, width, 4]`) PNGs directly, without zlib or libpng. |
| `matplotlib.pyplot.imread('in.png')` | `GPU::SFloat.cast(GPU::Image.read_png("in.png")) / 255.0` | `imread` returns float32 in `[0, 1]`; `read_png` returns `GPU::UInt8` (`0..255`) or `GPU::UInt16` (`0..65535`). |
| `Image.fromarray(rgba).save(...)`, indexed / interlaced PNGs | not available | `write_png`/`encode_png` support 8-bit gray and RGB; `read_png` supports non-interlaced 8-bit and 16-bit gray, RGB and RGBA. |

The files differ from Pillow's in size, not in content: Pillow compresses with zlib's dynamic Huffman codes, this gem with the fixed ones (see the README, "Design"). Every PNG reader shows the same pixels.

## Filters and zoom

`cndi`'s functions take and return CuPy arrays and have the same arguments as `ndi`'s, so a row for `ndi` is one for `cndi` too. The results are SciPy's (1.13) within the README's tolerance ("Tolerance"), and `zoom` with `order=0` gives SciPy's values exactly. Everything is computed on the GPU, and nothing is read back.

| Python | mruby-gpu-image | Notes |
|---|---|---|
| `ndi.gaussian_filter(a, 2.0)` | `GPU::Image.gaussian_filter(a, 2.0)` | Two dispatches, one for each axis. `mode='reflect'` and `truncate=4.0` by default, as in SciPy. |
| `ndi.gaussian_filter(a, (2.0, 0.5), order=(0, 1), mode=('reflect', 'nearest'))` | `GPU::Image.gaussian_filter(a, [2.0, 0.5], order: [0, 1], mode: [:reflect, :nearest])` | A sequence, one value for each axis, is an Array of two. `order: 1` is the first derivative. |
| `ndi.gaussian_filter(a, 2.0, mode='constant', cval=1.0, radius=5)` | `GPU::Image.gaussian_filter(a, 2.0, mode: :constant, cval: 1.0, radius: 5)` | |
| `ndi.gaussian_filter(a, 2.0, axes=(1,))` | `GPU::Image.gaussian_filter(a, [0, 2.0])` | No `axes:`. A sigma of 0 leaves an axis alone, as in SciPy. |
| `ndi.gaussian_filter(a, -1.0)` | raises `ArgumentError` | SciPy leaves an axis with a negative sigma as it is. |
| `ndi.gaussian_filter(a, 2.0, output=out)` | not available | The result is always a new array. |
| `ndi.zoom(a, 0.5, order=1)` | `GPU::Image.zoom(a, 0.5, order: 1)` | Linear. The output's shape is SciPy's, `round(n * zoom)` rounded half to even: 480 × 0.5 is 240. |
| `ndi.zoom(a, 2, order=0)` | `GPU::Image.zoom(a, 2, order: 0)` | Nearest. |
| `ndi.zoom(a, (2, 0.5), order=1, mode='grid-constant', cval=1.0, grid_mode=True)` | `GPU::Image.zoom(a, [2, 0.5], order: 1, mode: "grid-constant", cval: 1.0, grid_mode: true)` | All of SciPy's modes. SciPy warns for `grid_mode` with `constant` or `wrap`; this gem does not. |
| `ndi.zoom(a, 2)`, the default `order=3` | raises `ArgumentError` | Orders 2 to 5, B-splines, are not there yet. The default stays SciPy's, so that code written for SciPy does not get other results here. |
| `ndi.correlate(a, [[1, 2, 1], [2, 4, 2], [1, 2, 1]])` | `GPU::Image.correlate(a, [[1, 2, 1], [2, 4, 2], [1, 2, 1]])` | One dispatch. A weight of 0 (or of magnitude 2⁻⁵² or less, or NaN) is left out, as in SciPy. |
| `ndi.convolve(a, k, mode='constant', cval=0.0, origin=(0, -1))` | `GPU::Image.convolve(a, k, mode: :constant, cval: 0.0, origin: [0, -1])` | The kernel is flipped and the origin moved as in SciPy. |
| `cndi.convolve(a, k)` with `k` a CuPy array | `GPU::Image.convolve(a, k)` with `k` a `GPU::SFloat` | The kernel stays on the GPU, and the shader reads it there. |
| `ndi.gaussian_filter(uint8_image, 2.0)` | `GPU::Image.gaussian_filter(GPU::SFloat.cast(uint8_image), 2.0)` | float32 only: other arrays raise `TypeError`. The result is float32; SciPy's would be uint8, with the fractions cut off. |
| `numpy.correlate(x, v)`, `numpy.convolve(x, v)` | not available | One-dimensional, and not the same functions. |
| `ndi.uniform_filter(a, size, mode='reflect', cval=0.0, origin=0)` | `GPU::Image.uniform_filter(a, size, mode: :reflect, cval: 0.0, origin: 0)` | Separable box mean on `[h, w]` or `[h, w, c]` float32 images; scalar or `[sy, sx]` size and origin. |
| `ndi.median_filter(a, size, mode='reflect', cval=0.0, origin=0)` | `GPU::Image.median_filter(a, size, mode: :reflect, cval: 0.0, origin: 0)` | 2-D spatial median on `[h, w]` or `[h, w, c]` (`sy * sx <= 121`). Returns sorted index `n / 2`, matching SciPy's exact definition for even windows. |
| `ndi.shift(a, shift, order=1, mode='constant', cval=0.0)` | `GPU::Image.shift(a, shift, order: 1, mode: :constant, cval: 0.0)` | `order: 0` or `1` (default `1`), all 7 SciPy modes, `[h, w]` or `[h, w, c]`. |
| `ndi.rotate(a, angle, reshape=True, order=1, mode='constant', cval=0.0)` | `GPU::Image.rotate(a, angle, reshape: true, order: 1, mode: :constant, cval: 0.0)` | Degrees counterclockwise, `order: 0` or `1` (default `1`), `[h, w]` or `[h, w, c]`. |
| `ndi.affine_transform(a, matrix, offset=0, output_shape=None, order=1, mode='constant', cval=0.0)` | `GPU::Image.affine_transform(a, matrix, offset: [0.0, 0.0], output_shape: nil, order: 1, mode: :constant, cval: 0.0)` | 2×2 matrix + 2-element offset, `order: 0` or `1` (default `1`), all 7 SciPy modes, `[h, w]` or `[h, w, c]`. |
