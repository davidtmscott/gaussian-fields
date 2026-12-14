# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Python 3.14 is tested in CI and listed in the package classifiers.

## [0.1.0] - 2026-12-13

First release.

### Added

- `gaussian_field_1d(n, V, L, func=rbf, seed=None, *, normalize=False)` for 1D autocorrelated series with periodic boundaries.
- `gaussian_field_2d(extent_x, extent_y, V, L, func=rbf, seed=None, *, normalize=False)` for 2D autocorrelated fields with periodic boundaries.
- `rbf` (squared-exponential), `exponential` and `matern32` covariance functions, and support for custom covariance functions `func(Q, L)`.
- Reproducible output via `seed` (an integer, a `numpy.random.Generator` or `None`).
- `normalize=True` option to standardise the output to mean 0 and standard deviation `V`.
- Input validation with clear `TypeError` and `ValueError` messages.
- Type hints and a `py.typed` marker.

[Unreleased]: https://github.com/davidtmscott/gaussian-fields/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/davidtmscott/gaussian-fields/releases/tag/v0.1.0
