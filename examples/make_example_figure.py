"""Generate docs/example.png, the figure shown in the README.

Run from anywhere:

    python examples/make_example_figure.py

Uses the same parameters as the README quick start (seed 42).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write to file without needing a display
import matplotlib.pyplot as plt

import gaussian_fields as gf

OUT = Path(__file__).resolve().parent.parent / "docs" / "example.png"


def main():
    series = gf.gaussian_field_1d(n_years=100, V=1.0, L=5, seed=42)
    field = gf.gaussian_field_2d(extent_x=200, extent_y=100, V=1.0, L=10, seed=42)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(series)
    ax1.set_title("1D series")
    ax1.set_xlabel("index")
    im = ax2.imshow(field, cmap="viridis")
    ax2.set_title("2D field")
    fig.colorbar(im, ax=ax2)
    fig.tight_layout()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
