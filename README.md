# gaussian-fields

[![tests](https://github.com/davidtmscott/gaussian-fields/actions/workflows/tests.yml/badge.svg)](https://github.com/davidtmscott/gaussian-fields/actions/workflows/tests.yml)

Generate 1D and 2D autocorrelated random fields using FFT-based Gaussian processes.

`gaussian-fields` is a small, dependency-light package (NumPy only) for simulating smooth, spatially or temporally correlated variation, such as environmental noise, landscape variation or autocorrelated time series. Fields are generated with periodic boundaries using an FFT (circulant embedding) approach, which is fast even for large grids.

![Example output](https://raw.githubusercontent.com/davidtmscott/gaussian-fields/main/docs/example.png)

## Features

- 1D series (`gaussian_field_1d`) and 2D fields (`gaussian_field_2d`)
- Fast FFT-based generation
- Periodic (wrap-around) boundaries
- Reproducible output via a `seed` argument
- Pluggable covariance functions (squared-exponential, exponential and Matérn 3/2 included, write your own easily)
- Only depends on NumPy

## Installation

From GitHub:

```bash
pip install git+https://github.com/davidtmscott/gaussian-fields.git
```

For development:

```bash
git clone https://github.com/davidtmscott/gaussian-fields.git
cd gaussian-fields
python -m venv venv
venv\Scripts\activate          # Windows (cmd); on macOS/Linux: source venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.9 or later.

## Quick start

```python
import matplotlib.pyplot as plt
import gaussian_fields as gf

# 1D: an autocorrelated series of length 100
series = gf.gaussian_field_1d(n=100, V=1.0, L=5, seed=42)

# 2D: an autocorrelated field, 100 rows by 200 columns
field = gf.gaussian_field_2d(extent_x=200, extent_y=100, V=1.0, L=10, seed=42)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(series)
ax1.set_title("1D series")
im = ax2.imshow(field, cmap="viridis")
ax2.set_title("2D field")
fig.colorbar(im, ax=ax2)
plt.show()
```

## Parameters

| Parameter | Description |
|---|---|
| `n` | (1D) Length of the series. |
| `extent_x`, `extent_y` | (2D) Number of grid cells along x and y. The output has shape `(extent_y, extent_x)`. |
| `V` | Scale factor applied to the output, or its standard deviation when `normalize=True`. See the notes below. |
| `L` | Length scale of the covariance function. Larger values give smoother, more strongly correlated fields. |
| `func` | Covariance function `func(Q, L)`, where `Q` is squared distance. Defaults to `rbf`. |
| `seed` | An integer, a `numpy.random.Generator`, or `None`. Use an integer for reproducible output. |
| `normalize` | Keyword-only, default `False`. If `True`, the output is standardised to mean 0 and standard deviation `V`. |

Both functions return a NumPy array. Sizes must be positive integers, `L` must be positive and finite, `V` must be finite and `func` must be callable. Other values raise a `ValueError` or `TypeError`.

## Reproducibility

```python
a = gf.gaussian_field_1d(100, 1.0, 5, seed=1)
b = gf.gaussian_field_1d(100, 1.0, 5, seed=1)
assert (a == b).all()
```

You can also pass your own generator, which is useful for drawing many independent fields:

```python
import numpy as np

rng = np.random.default_rng(123)
fields = [gf.gaussian_field_2d(64, 64, 1.0, 8, seed=rng) for _ in range(10)]
```

## Covariance functions

Three kernels are included. Each takes the **squared distance** `Q` and the length scale `L`:

| Kernel | Formula (with `r = sqrt(Q)`) | Fields look |
|---|---|---|
| `gf.rbf` (default) | `exp(-r² / (2 L²))` | very smooth |
| `gf.matern32` | `(1 + √3 r / L) · exp(-√3 r / L)` | moderately rough |
| `gf.exponential` | `exp(-r / L)` | rough |

```python
import gaussian_fields as gf

series = gf.gaussian_field_1d(200, 1.0, 10, func=gf.exponential, seed=0)
field = gf.gaussian_field_2d(100, 100, 1.0, 10, func=gf.matern32, seed=0)
```

### Custom covariance functions

You can pass any function `func(Q, L)` that takes the squared distance and the length scale, and returns the covariance. For example, a rational quadratic kernel:

```python
def rational_quadratic(Q, L, alpha=1.0):
    return (1 + Q / (2 * alpha * L**2)) ** -alpha

field = gf.gaussian_field_2d(100, 100, 1.0, 10, func=rational_quadratic, seed=0)
```

## How it works

The covariance between two points depends only on the distance between them. For periodic boundaries, the covariance is evaluated from each corner of the grid (the four reflected quadrants in 2D, two directions in 1D) and summed. The FFT of this covariance gives the spectral density. Complex white noise is multiplied by the square root of the spectral density and transformed back, and the real part is the autocorrelated field.

## Notes and limitations

- **By default, `V` is a scale factor, not the standard deviation.** The FFT is unnormalised, so the variance of the output depends on `L` and the grid size as well as `V`. If you need a specific standard deviation, pass `normalize=True`:

  ```python
  z = gf.gaussian_field_2d(100, 100, V=2.0, L=10, seed=0, normalize=True)
  z.mean(), z.std()   # (0.0, 2.0), up to rounding
  ```

  This standardises each output by its own sample mean and standard deviation, so every field has exactly mean 0 and standard deviation `V`. Normalised fields therefore don't vary in overall level or spread between draws. A single-cell output is all zeros.

- **Periodic boundaries.** The field wraps around: the right edge is correlated with the left edge, and the top with the bottom. If you need non-periodic fields, generate a larger grid and crop it.
- **Length scale vs. grid size.** Keep `L` well below the grid size (roughly a quarter or less) to avoid the wrap-around dominating the field.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Citation

If you use `gaussian-fields` in your work, please cite it. Citation details are in [`CITATION.cff`](https://github.com/davidtmscott/gaussian-fields/blob/main/CITATION.cff), and GitHub's "Cite this repository" button gives APA and BibTeX versions. For example:

```bibtex
@software{scott_gaussian_fields,
  author  = {Scott, David},
  title   = {gaussian-fields: 1D and 2D autocorrelated Gaussian random fields},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/davidtmscott/gaussian-fields}
}
```

## Changelog

See [`CHANGELOG.md`](https://github.com/davidtmscott/gaussian-fields/blob/main/CHANGELOG.md).

## Licence

Released under the [MIT Licence](https://github.com/davidtmscott/gaussian-fields/blob/main/LICENSE).