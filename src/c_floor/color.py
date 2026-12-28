"""Perceptual colour utilities: sRGB/linear/CIELAB transforms, ΔE00, and scalar axes.

Design notes carried over from ``color-real-or-inferred``:
- ``skimage.color.rgb2lab`` and ``deltaE_ciede2000`` are used as validated
  references rather than hand-rolled approximations.
- Linear-light averaging is used whenever pixel colours are physically pooled
  (e.g. ``squint_grid``); averaging gamma-encoded sRGB systematically darkens
  mid-tones.
- Rec. 601 sRGB luma (0.299 R + 0.587 G + 0.114 B) is kept distinct from CIE L*
  for histogram-level luminance comparisons.
"""

from __future__ import annotations

import warnings

import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

# Each axis supports a painter-style binary family split (below vs. above Otsu).
CHANNELS: dict[str, str] = {
    "L": "shadow / light",
    "warm": "cool / warm",        # orange-blue painter's axis at WARM_ANGLE
    "b": "blue / yellow",         # raw CIELAB opponent axis (90 deg)
    "a": "green / red",           # raw CIELAB opponent axis (0 deg)
    "chroma": "neutral / colourful",
}

# Warm/cool axis angle in CIELAB a*-b* plane (degrees): circular mean of warm
# references (66.6 deg) pooled with opposite of cool references (84.8 deg).
WARM_ANGLE: float = 75.4

# Rec. 601 sRGB luma weights.
LUMA_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)

# 11 English basic colour categories (Berlin & Kay), matching the physical
# histogram target in Selezneva & Goel (2026). First 8 are chromatic; last 3
# (black, white, gray) are achromatic.
COLOR_NAMES: tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
)
CHROMATIC_COLS: tuple[int, ...] = tuple(range(8))
_COLOR_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(COLOR_NAMES)}


def as_float_rgb(rgb: np.ndarray) -> np.ndarray:
    """Normalize an sRGB array in [0, 1] or [0, 255] to float64 in [0, 1]."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"expected last axis of length 3 (RGB), got shape {arr.shape}")
    if arr.size > 0 and float(np.nanmax(arr)) > 1.001:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Decode sRGB in [0, 1] to linear light (IEC 61966-2-1)."""
    a = np.asarray(rgb, dtype=np.float64)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Encode linear light in [0, 1] to sRGB (IEC 61966-2-1)."""
    a = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * (a ** (1.0 / 2.4)) - 0.055)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` sRGB in [0, 1] or [0, 255] to CIELAB."""
    return rgb2lab(as_float_rgb(rgb))


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` CIELAB to float64 sRGB clipped to [0, 1]."""
    arr = np.asarray(lab, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"expected last axis of length 3 (Lab), got shape {arr.shape}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rgb = lab2rgb(arr)
    return np.clip(rgb, 0.0, 1.0)


def fields_from_lab(lab: np.ndarray, warm_angle: float = WARM_ANGLE) -> dict[str, np.ndarray]:
    """Compute all five scalar CIELAB fields for family decomposition."""
    a, b = lab[..., 1], lab[..., 2]
    th = np.radians(warm_angle)
    return {
        "L": lab[..., 0],
        "a": a,
        "b": b,
        "warm": a * np.cos(th) + b * np.sin(th),
        "chroma": np.sqrt(a * a + b * b),
    }


def channel_image(image_rgb: np.ndarray, channel: str, warm_angle: float = WARM_ANGLE) -> np.ndarray:
    """Extract a single scalar CIELAB axis from an sRGB image."""
    fields = fields_from_lab(to_lab(image_rgb), warm_angle=warm_angle)
    if channel not in fields:
        raise ValueError(f"unknown channel {channel!r}; choose from {list(CHANNELS)}")
    return fields[channel]


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 sRGB luma (0.299 R + 0.587 G + 0.114 B) in [0, 1]."""
    a = as_float_rgb(rgb)
    return LUMA_WEIGHTS[0] * a[..., 0] + LUMA_WEIGHTS[1] * a[..., 1] + LUMA_WEIGHTS[2] * a[..., 2]


def luminance_histogram(image_rgb: np.ndarray, bins: int = 11) -> np.ndarray:
    """Normalised ``bins``-bin Rec. 601 luminance histogram over [0, 1]."""
    lum = luma(image_rgb).ravel()
    counts, _ = np.histogram(lum, bins=bins, range=(0.0, 1.0))
    total = float(counts.sum())
    return counts.astype(np.float64) / max(total, 1.0)


def squint_grid(image_rgb: np.ndarray, grid_size: int) -> np.ndarray:
    """Exact linear-light area-averaging of a square sRGB image to ``(G, G, 3)``."""
    a = as_float_rgb(image_rgb)
    if a.ndim != 3 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected square (S, S, 3) RGB image, got {a.shape}")
    size = a.shape[0]
    if size % grid_size != 0:
        raise ValueError(f"grid_size {grid_size} does not divide image size {size}")
    block = size // grid_size
    lin = srgb_to_linear(a)
    lin = lin.reshape(grid_size, block, grid_size, block, 3).mean(axis=(1, 3))
    return linear_to_srgb(lin)


def region_colour(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray | None, int]:
    """Mean CIELAB colour over masked pixels, plus pixel count."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return None, 0
    lab = to_lab(image_rgb)
    return lab[m].mean(axis=0), n


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float | np.ndarray:
    """CIEDE2000 perceptual colour distance between Lab colours or arrays."""
    a = np.atleast_2d(np.asarray(lab_a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(lab_b, dtype=np.float64))
    d = deltaE_ciede2000(a, b)
    return float(d[0]) if d.size == 1 else d


def delta_components(
    lab_a: np.ndarray, lab_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose CIELAB difference into lightness (dL), chroma (dC), and hue (dH).

    Satisfies ``dL**2 + dC**2 + dH**2 == dE76**2`` up to numerical precision.
    """
    a = np.asarray(lab_a, dtype=np.float64)
    b = np.asarray(lab_b, dtype=np.float64)
    dL = b[..., 0] - a[..., 0]
    Ca = np.hypot(a[..., 1], a[..., 2])
    Cb = np.hypot(b[..., 1], b[..., 2])
    dC = Cb - Ca
    da = b[..., 1] - a[..., 1]
    db = b[..., 2] - a[..., 2]
    dH2 = np.maximum(da ** 2 + db ** 2 - dC ** 2, 0.0)
    dH = np.sqrt(dH2) * np.sign(da * b[..., 2] - db * b[..., 1])
    return dL, dC, dH


def hue_error(
    truth_ab: np.ndarray,
    other_ab: np.ndarray,
    min_chroma: float = 5.0,
    achromatic_penalty: float = 90.0,
) -> np.ndarray:
    """Symmetric, rotation-invariant chroma-weighted mean absolute hue error (degrees).

    Weights each cell by ``max(chroma_truth, chroma_other)`` so both chromatic
    omission (coloured -> grey) and chromatic hallucination (grey -> coloured)
    are penalised. Cells where both images have chroma below ``min_chroma`` are
    ignored. When exactly one side is achromatic (``chroma < min_chroma``), its
    hue angle is undefined (avoiding the ``atan2(0, 0) == 0 deg`` bias toward
    red), so the cell receives ``achromatic_penalty`` (default ``90.0`` deg,
    the expected error of a uniform random hue).
    """
    t = np.asarray(truth_ab, dtype=np.float64)
    o = np.asarray(other_ab, dtype=np.float64)
    ct = np.hypot(t[..., 0], t[..., 1])
    co = np.hypot(o[..., 0], o[..., 1])
    ht = np.arctan2(t[..., 1], t[..., 0])
    ho = np.arctan2(o[..., 1], o[..., 0])
    diff_deg = np.abs(np.angle(np.exp(1j * (ho - ht)))) * (180.0 / np.pi)
    one_achromatic = (ct < min_chroma) ^ (co < min_chroma)
    diff_deg = np.where(one_achromatic, float(achromatic_penalty), diff_deg)
    weight = np.maximum(ct, co)
    weight = np.where(weight >= min_chroma, weight, 0.0)
    total = weight.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (diff_deg * weight).sum(axis=-1) / total
    return np.where(total > 0, out, np.nan)


def color_histogram(image_rgb: np.ndarray) -> np.ndarray:
    """11-way Berlin & Kay basic-colour distribution summing to 1.0.

    Column order matches :data:`COLOR_NAMES`:
    ``red, orange, yellow, green, blue, purple, pink, brown, black, white, gray``.
    Uses the same transparent HSV partition as the NSD physical palette target
    in Selezneva & Goel (2026). Note that ``black`` (``v < 0.2``) is a
    luminance threshold rather than a chroma test; pass ``cols=CHROMATIC_COLS``
    to :func:`evaluate_histograms` when isolating chromatic bins.
    """
    a = as_float_rgb(image_rgb)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.max(a, axis=-1)
    mn = np.min(a, axis=-1)
    diff = mx - mn + 1e-12

    h = np.zeros_like(mx)
    m_r = mx == r
    h[m_r] = (60.0 * ((g[m_r] - b[m_r]) / diff[m_r]) + 360.0) % 360.0
    m_g = mx == g
    h[m_g] = (60.0 * ((b[m_g] - r[m_g]) / diff[m_g]) + 120.0) % 360.0
    m_b = mx == b
    h[m_b] = (60.0 * ((r[m_b] - g[m_b]) / diff[m_b]) + 240.0) % 360.0

    s = np.where(mx == 0.0, 0.0, (mx - mn) / (mx + 1e-12))
    v = mx

    idx = np.full(h.shape, _COLOR_NAME_TO_IDX["gray"], dtype=np.int8)
    idx[v < 0.2] = _COLOR_NAME_TO_IDX["black"]
    achrom = s < 0.15
    idx[achrom & (v >= 0.2) & (v < 0.75)] = _COLOR_NAME_TO_IDX["gray"]
    idx[achrom & (v >= 0.75)] = _COLOR_NAME_TO_IDX["white"]

    chrom = (s >= 0.15) & (v >= 0.2)
    idx[chrom & ((h < 15.0) | (h >= 345.0))] = _COLOR_NAME_TO_IDX["red"]
    idx[chrom & (h >= 15.0) & (h < 45.0)] = _COLOR_NAME_TO_IDX["orange"]
    idx[chrom & (h >= 45.0) & (h < 70.0)] = _COLOR_NAME_TO_IDX["yellow"]
    idx[chrom & (h >= 70.0) & (h < 170.0)] = _COLOR_NAME_TO_IDX["green"]
    idx[chrom & (h >= 170.0) & (h < 260.0)] = _COLOR_NAME_TO_IDX["blue"]
    idx[chrom & (h >= 260.0) & (h < 300.0)] = _COLOR_NAME_TO_IDX["purple"]
    idx[chrom & (h >= 300.0) & (h < 345.0)] = _COLOR_NAME_TO_IDX["pink"]

    # Overrides applied last: dark orange-red -> brown; light desaturated red/magenta -> pink.
    brown = chrom & (h < 45.0) & (v < 0.6) & (s > 0.3)
    pink = chrom & (((h < 20.0) | (h >= 330.0)) & (v > 0.8) & (s < 0.5))
    idx[brown] = _COLOR_NAME_TO_IDX["brown"]
    idx[pink] = _COLOR_NAME_TO_IDX["pink"]

    counts = np.bincount(idx.ravel(), minlength=len(COLOR_NAMES)).astype(np.float64)
    total = counts.sum()
    return counts / total if total > 0 else counts
