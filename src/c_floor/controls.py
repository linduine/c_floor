"""Falsification controls: blur, tonal stretching, and mismatched baselines.

Every colour-fidelity finding can be attacked on low-level image-quality
grounds (smoothness/blur or global brightness/contrast shifts). These controls
let callers run the exact same pipeline on blurred or retoned ground truth to
separate chromatic loss from low-level rendering artefacts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .color import as_float_rgb, lab_to_rgb, luma, to_lab


def box_blur(image_rgb: np.ndarray, kernel_size: int) -> np.ndarray:
    """Separable integral-image box blur of width ``kernel_size`` pixels."""
    im = as_float_rgb(image_rgb)
    if kernel_size <= 1:
        return im.copy()
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd (or <= 1), got {kernel_size}")
    pad = kernel_size // 2
    padded = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    cs = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0), (0, 0)))
    h, w = im.shape[:2]
    k = kernel_size
    out = (cs[k : k + h, k : k + w] - cs[0:h, k : k + w] - cs[k : k + h, 0:w] + cs[0:h, 0:w]) / float(
        k * k
    )
    return np.clip(out, 0.0, 1.0)


def retone(
    image_rgb: np.ndarray, gain: float, offset: float, mode: str = "gain"
) -> np.ndarray:
    """Stretch contrast around mean luma and shift brightness.

    Parameters
    ----------
    mode:
        - ``"gain"``: rescale RGB by the ratio of target luma to current luma,
          preserving HSV saturation (up to [0, 1] clipping).
        - ``"affine"``: apply the same affine transform directly to each RGB
          channel, which shifts both lightness and saturation.
    """
    im = as_float_rgb(image_rgb)
    lum = luma(im)
    mean_lum = float(lum.mean())
    if mode == "gain":
        target_lum = gain * (lum - mean_lum) + mean_lum + offset
        return np.clip(im * (target_lum / np.maximum(lum, 1e-6))[..., None], 0.0, 1.0)
    if mode == "affine":
        return np.clip(gain * (im - mean_lum) + mean_lum + offset, 0.0, 1.0)
    raise ValueError(f"unknown retone mode {mode!r}; choose 'gain' or 'affine'")


def mismatched_baseline(sim_matrix: np.ndarray) -> np.ndarray:
    """Extract all off-diagonal (mismatched-pair) values from a similarity matrix."""
    S = np.asarray(sim_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"expected square similarity matrix, got {S.shape}")
    return S[~np.eye(S.shape[0], dtype=bool)]


def grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Exact-lightness CIELAB grayscale counterfactual (matched ``L*``, ``a* = b* = 0``).

    Accepts a single ``(H, W, 3)`` image or a batch ``(N, H, W, 3)`` in [0, 1] or [0, 255],
    and returns float64 sRGB in [0, 1].
    """
    lab = to_lab(image_rgb)
    out_lab = np.zeros_like(lab)
    out_lab[..., 0] = lab[..., 0]
    return lab_to_rgb(out_lab)


def fit_mean_tint(images_rgb: np.ndarray | Sequence[np.ndarray]) -> tuple[float, float]:
    """Estimate the training-split mean CIELAB chromaticity ``(mean_a, mean_b)``.

    Fit strictly on the training split and pass the returned ``(mean_a, mean_b)`` to
    :func:`mean_tint` on held-out test images to avoid colour leakage.
    """
    if isinstance(images_rgb, np.ndarray) and images_rgb.ndim == 3:
        images = [images_rgb]
    else:
        images = list(images_rgb)
    if not images:
        raise ValueError("fit_mean_tint requires at least one RGB image")
    means = np.stack([to_lab(im)[..., 1:3].mean(axis=(0, 1)) for im in images], axis=0)
    return float(means[:, 0].mean()), float(means[:, 1].mean())


def mean_tint(image_rgb: np.ndarray, mean_a: float, mean_b: float) -> np.ndarray:
    """Uniform plausible-tint counterfactual (matched ``L*`` within the sRGB gamut).

    Replaces all image-specific colour with a single dataset-mean chromaticity
    ``(mean_a, mean_b)`` while keeping full-resolution ``L*`` exact wherever
    ``(L*, mean_a, mean_b)`` lies inside the sRGB gamut. Very bright or very dark
    pixels near the gamut boundary (e.g. white glass background above ``L* ~ 93``
    under a strong pink H&E tint) are clipped to ``[0, 1]`` sRGB, which slightly
    reduces both ``L*`` and realised chroma there. Comparing a classifier on
    ``mean_tint`` versus :func:`grayscale` separates unfamiliarity with neutral
    grey from plausible-colour shift.

    Accepts a single ``(H, W, 3)`` image or a batch ``(N, H, W, 3)`` in [0, 1] or [0, 255],
    and returns float64 sRGB in [0, 1].
    """
    lab = to_lab(image_rgb)
    out_lab = np.empty_like(lab)
    out_lab[..., 0] = lab[..., 0]
    out_lab[..., 1] = float(mean_a)
    out_lab[..., 2] = float(mean_b)
    return lab_to_rgb(out_lab)
