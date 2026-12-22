"""Coarse spatial CIELAB family decomposition ("squint, then Otsu").

Each image is converted to CIELAB, blurred with ``gaussian_filter`` (reflect
edge padding so borders are not artificially darkened), and split by Otsu's
threshold on up to five perceptual axes: ``L``, ``warm``, ``b``, ``a``, and
``chroma``. Masks are reduced to a common coarse grid (default ``32x32``) by
exact block majority voting with no interpolation whenever dimensions divide
the grid size.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import lab2rgb
from skimage.filters import threshold_otsu
from skimage.transform import resize

from .color import CHANNELS, WARM_ANGLE, as_float_rgb, fields_from_lab, to_lab

DEFAULT_GRID: int = 32
DEFAULT_SQUINT: float = 0.02
SWATCH_L: float = 62.0
L_PAIR: tuple[np.ndarray, np.ndarray] = (
    np.array([0.10, 0.10, 0.10], dtype=np.float64),  # shadow — near-black
    np.array([0.95, 0.95, 0.95], dtype=np.float64),  # light — near-white
)


def _split_field(
    field: np.ndarray, squint: float
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Apply reflect-padded Gaussian blur and Otsu split to one scalar field."""
    sigma = max(squint * field.shape[0], 1e-6)
    blurred = gaussian_filter(field, sigma=sigma, mode="reflect")
    if float(np.ptp(blurred)) < 1e-12:
        t = float(blurred.ravel()[0]) if blurred.size else 0.0
        return np.zeros(blurred.shape, dtype=bool), t, 0.0, blurred
    t = float(threshold_otsu(blurred))
    mask = blurred > t
    lo, hi = blurred[~mask], blurred[mask]
    gap = 0.0 if lo.size == 0 or hi.size == 0 else float(hi.mean() - lo.mean())
    return mask, t, gap, blurred


def all_families(
    image_rgb: np.ndarray,
    squint: float = DEFAULT_SQUINT,
    channels: Sequence[str] | None = None,
    warm_angle: float = WARM_ANGLE,
) -> dict[str, tuple[np.ndarray, float, float, np.ndarray]]:
    """Compute Otsu family splits for all requested channels with one Lab pass.

    Returns ``{channel: (mask, threshold, gap, blurred_field)}``.
    """
    ch_list = list(CHANNELS) if channels is None else list(channels)
    for ch in ch_list:
        if ch not in CHANNELS:
            raise ValueError(f"unknown channel {ch!r}; choose from {list(CHANNELS)}")
    fields = fields_from_lab(to_lab(image_rgb), warm_angle=warm_angle)
    return {ch: _split_field(fields[ch], squint) for ch in ch_list}


def families(
    image_rgb: np.ndarray,
    squint: float = DEFAULT_SQUINT,
    channel: str = "L",
    warm_angle: float = WARM_ANGLE,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Compute the Otsu family split for a single CIELAB axis."""
    return all_families(
        image_rgb, squint=squint, channels=[channel], warm_angle=warm_angle
    )[channel]


def to_common(
    mask: np.ndarray, grid_size: int = DEFAULT_GRID, strict: bool = True
) -> np.ndarray:
    """Reduce a 2D binary mask to ``(grid_size, grid_size)`` by majority vote.

    When both spatial dimensions are divisible by ``grid_size``, uses exact
    non-interpolated block averaging and thresholds strictly at ``> 0.5`` (so
    an exact 50/50 tile stays ``False``). If ``strict=False`` and dimensions
    are not divisible, falls back to anti-aliased area resizing followed by
    ``> 0.5``.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"expected 2D mask, got shape {m.shape}")
    h, w = m.shape
    if h % grid_size == 0 and w % grid_size == 0:
        bh, bw = h // grid_size, w // grid_size
        return m.reshape(grid_size, bh, grid_size, bw).mean(axis=(1, 3)) > 0.5
    if strict:
        raise ValueError(
            f"mask shape {(h, w)} is not divisible by grid_size={grid_size}; "
            f"pass strict=False to allow area-resized fallback"
        )
    pooled = resize(
        m.astype(np.float64),
        (grid_size, grid_size),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )
    return pooled > 0.5


def field_grid(
    image_rgb: np.ndarray,
    channel: str,
    squint: float = DEFAULT_SQUINT,
    grid_size: int = DEFAULT_GRID,
    warm_angle: float = WARM_ANGLE,
    strict: bool = True,
) -> np.ndarray:
    """Blurred scalar CIELAB field area-averaged to a flat ``grid_size**2`` vector."""
    fields = fields_from_lab(to_lab(image_rgb), warm_angle=warm_angle)
    if channel not in fields:
        raise ValueError(f"unknown channel {channel!r}; choose from {list(CHANNELS)}")
    field = fields[channel]
    blurred = gaussian_filter(field, sigma=max(squint * field.shape[0], 1e-6), mode="reflect")
    h, w = blurred.shape
    if h % grid_size == 0 and w % grid_size == 0:
        bh, bw = h // grid_size, w // grid_size
        return blurred.reshape(grid_size, bh, grid_size, bw).mean(axis=(1, 3)).ravel()
    if strict:
        raise ValueError(
            f"image shape {(h, w)} is not divisible by grid_size={grid_size}; "
            f"pass strict=False to allow area-resized fallback"
        )
    pooled = resize(
        blurred,
        (grid_size, grid_size),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )
    return pooled.ravel()


def otsu_mask(values: np.ndarray) -> np.ndarray:
    """Otsu threshold on a 1D or N-D predicted map -> boolean mask of same shape."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0 or float(np.ptp(v)) < 1e-12:
        return np.zeros(v.shape, dtype=bool)
    return v > float(threshold_otsu(v))


def centroid(mask: np.ndarray) -> tuple[float, float]:
    """Normalised ``(x, y)`` centroid in [0, 1]; returns ``(0.5, 0.5)`` if empty."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0.5, 0.5
    ys, xs = np.nonzero(m)
    x_den = max(m.shape[1] - 1, 1)
    y_den = max(m.shape[0] - 1, 1)
    return float(xs.mean() / x_den), float(ys.mean() / y_den)


def family_swatch(
    lab_pixels: np.ndarray,
    channel: str,
    upper: bool,
    warm_angle: float = WARM_ANGLE,
) -> np.ndarray:
    """Representative RGB colour for one family along its splitting axis."""
    if channel == "L":
        return L_PAIR[1].copy() if upper else L_PAIR[0].copy()
    a, b = lab_pixels[:, 1], lab_pixels[:, 2]
    if channel == "a":
        lab = (SWATCH_L, float(np.median(a)), 0.0)
    elif channel == "b":
        lab = (SWATCH_L, 0.0, float(np.median(b)))
    elif channel == "warm":
        th = np.radians(warm_angle)
        w = float(np.median(a * np.cos(th) + b * np.sin(th)))
        lab = (SWATCH_L, w * np.cos(th), w * np.sin(th))
    elif channel == "chroma":
        lab = (SWATCH_L, float(np.median(a)), float(np.median(b)))
    else:
        raise ValueError(f"unknown channel {channel!r}; choose from {list(CHANNELS)}")
    rgb = lab2rgb(np.asarray(lab, dtype=np.float64).reshape(1, 1, 3))[0, 0]
    return np.clip(rgb, 0.0, 1.0)


def two_colour(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    channel: str | None = None,
    warm_angle: float = WARM_ANGLE,
) -> np.ndarray:
    """Render an image reduced to its two Otsu families using median swatches."""
    a = as_float_rgb(image_rgb)
    m = np.asarray(mask, dtype=bool)
    out = np.zeros_like(a)
    lab = to_lab(a).reshape(-1, 3) if channel is not None else None
    for upper, sel in ((False, ~m), (True, m)):
        if not sel.any():
            continue
        if channel is not None and lab is not None:
            out[sel] = family_swatch(lab[sel.ravel()], channel, upper, warm_angle=warm_angle)
        else:
            out[sel] = np.median(a[sel], axis=0)
    return out
