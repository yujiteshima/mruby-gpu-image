# `mruby/mgem-list` entry

`mruby-gpu-image` is registered in [`mruby/mgem-list`](https://github.com/mruby/mgem-list) via [`mruby/mgem-list#584`](https://github.com/mruby/mgem-list/pull/584) (tag `v0.2.0` is pushed).

This document is kept for reference rather than as a top-level `.gem` file so it does not clutter `spin pack` copies or the repository root.

## `mruby-gpu-image.gem`

```yaml
name: mruby-gpu-image
description: GPU image processing for mruby (filters, geometric transforms, colormaps, and PNG I/O)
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
- `dependencies` currently lists only `mruby-gpu-narray`, matching `mruby-gpu-kernel.gem`. `mruby-gpu-runtime` is also registered in `mruby/mgem-list` via [`mruby/mgem-list#583`](https://github.com/mruby/mgem-list/pull/583), and `mrbgem.rake` resolves both `mruby-gpu-runtime` and `mruby-gpu-narray` from `mgem-list` unless overridden in `build_config.rb`.
