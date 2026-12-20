# Draft `mruby/mgem-list` entry

This document holds the draft `.gem` file and submission steps for registering `mruby-gpu-image` in [`mruby/mgem-list`](https://github.com/mruby/mgem-list) after `0.1.0` merges and `v0.1.0` is tagged.

It is kept as documentation here rather than as a top-level `.gem` file so it does not clutter `spin pack` copies or the repository root.

## `mruby-gpu-image.gem`

Matches the YAML format of `mruby-gpu-narray.gem` and `mruby-gpu-kernel.gem` in `mruby/mgem-list`:

```yaml
name: mruby-gpu-image
description: GPU image processing for mruby (filters, zoom, colormaps, and PNG output)
author: Yuji Teshima
website: https://github.com/yujiteshima/mruby-gpu-image
protocol: git
repository: https://github.com/yujiteshima/mruby-gpu-image.git
branch: main
dependencies:
  - mruby-gpu-narray
license: MIT
```

Notes:

- `description` omits `: ` so the unquoted YAML scalar passes `YAML.load_file` in `mruby/mgem-list`'s `.check.rb` cleanly.
- `dependencies` lists only `mruby-gpu-narray`, matching `mruby-gpu-kernel.gem`: `mruby-gpu-runtime` is not yet on `mruby/mgem-list`, and `mrbgem.rake` already fetches `mruby-gpu-runtime` from GitHub `main` (as `mruby-gpu-narray` does). Add `- mruby-gpu-runtime` here if/when it is registered on `mruby/mgem-list`.

## Submission steps (after merging this release PR)

1. Tag and push `v0.1.0` on `main` (and optionally publish a GitHub Release from `CHANGELOG.md`):

   ```sh
   git fetch origin
   git tag -a v0.1.0 origin/main -m "mruby-gpu-image 0.1.0"
   git push origin v0.1.0
   ```

2. Fork/clone `mruby/mgem-list`, create a branch, and add `mruby-gpu-image.gem` at the repository root with the YAML above.
3. Validate with `ruby .check.rb` inside the `mgem-list` clone (must print `gem files check OK`).
4. Open a PR to `mruby/mgem-list` titled `mrbgems: add mruby-gpu-image` (following `mruby/mgem-list#527` and `#546`), noting the repository URL, `mruby-gpu-narray` dependency, Vulkan loader requirement, and tested devices (Apple M-series / MoltenVK, Raspberry Pi 5 / Mesa V3DV, and Linux x86-64/arm64 Mesa lavapipe in CI).
