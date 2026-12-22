"""Falsification controls: blur, tonal stretching, and mismatched baselines.

Every colour-fidelity finding can be attacked on low-level image-quality
grounds (smoothness/blur or global brightness/contrast shifts). These controls
let callers run the exact same pipeline on blurred or retoned ground truth to
separate chromatic loss from low-level rendering artefacts.
"""

from __future__ import annotations

import numpy as np

from .color import as_float_rgb, luma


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
