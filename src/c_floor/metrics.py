"""Similarity matrices, rank-based two-way identification, correlations, and bootstraps.

Key invariants preserved from ``color-real-or-inferred``:
- ``two_way`` uses the Mann-Whitney / AUC half-credit tie convention
  (``beats + 0.5 * tied``) so coarse grids with frequent exact IoU ties hold
  the null at exactly 0.500 and a constant mask scores exactly 0.500.
- All bootstrap intervals resample **images** (the sampling unit).
- ``boot_error_diff`` flips the sign (``floor_error - model_error``) so
  positive advantage always means the model beat the floor.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .color import luma


def iou_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """``(N, M)`` IoU matrix between flat boolean masks ``A`` and ``B``.

    Two empty masks yield ``0.0`` (never ``NaN``).
    """
    Af = np.asarray(A, dtype=np.float32)
    Bf = np.asarray(B, dtype=np.float32)
    if Af.ndim == 1:
        Af = Af[None, :]
    if Bf.ndim == 1:
        Bf = Bf[None, :]
    inter = Af @ Bf.T
    union = Af.sum(axis=1)[:, None] + Bf.sum(axis=1)[None, :] - inter
    return inter / np.maximum(union, 1.0)


def per_image_scores(sim_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Per-image matched IoU, mismatched IoU, half-credit two-way, tie rate, and rank."""
    S = np.asarray(sim_matrix, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"expected square (N, N) similarity matrix, got {S.shape}")
    n = S.shape[0]
    if n < 2:
        raise ValueError("need at least 2 images to compute mismatched / two-way scores")
    off = S[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    correct = np.diag(S)[:, None]
    beats = (off < correct).mean(axis=1)
    tied = (off == correct).mean(axis=1)
    strict_above = (off > correct).sum(axis=1)
    tied_count = (off == correct).sum(axis=1)
    top1 = np.where(strict_above == 0, 1.0 / (1.0 + tied_count), 0.0)
    return {
        "matched": correct[:, 0].copy(),
        "mismatch": off.mean(axis=1),
        "two_way": beats + 0.5 * tied,
        "tied": tied,
        "rank": strict_above,
        "top1": top1,
    }


def retrieval_scores(sim_matrix: np.ndarray) -> tuple[float, float]:
    """Return ``(top1_accuracy, mean_two_way)`` from a square similarity matrix.

    Ties at rank 0 receive fractional credit ``1 / (1 + n_tied)`` (expected
    top-1 under uniform tie-breaking), so an all-tied similarity matrix scores
    ``1 / N`` (chance) rather than ``1.0``.
    """
    d = per_image_scores(sim_matrix)
    return float(d["top1"].mean()), float(d["two_way"].mean())


def corr_columns(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized column-wise Pearson ``r`` between two ``(N, D)`` arrays."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    Az = A - A.mean(axis=0)
    Bz = B - B.mean(axis=0)
    den = np.sqrt((Az * Az).sum(axis=0) * (Bz * Bz).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Az * Bz).sum(axis=0) / den
    return np.where(den > 1e-12, r, np.nan)


def vw_corr(
    actual: np.ndarray,
    pred: np.ndarray,
    cols: Sequence[int] | None = None,
) -> float:
    """Variance-weighted mean Pearson correlation across columns."""
    A = np.asarray(actual, dtype=np.float64)
    P = np.asarray(pred, dtype=np.float64)
    if cols is not None:
        idx = np.asarray(cols)
        A = A[:, idx]
        P = P[:, idx]
    w = A.var(axis=0)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return float("nan")
    r = corr_columns(A, P)
    return float(np.nansum(r * w) / w_sum)


def boot_diff(
    actual: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    cols: Sequence[int] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Image-level bootstrap CI for ``vw_corr(actual, a) - vw_corr(actual, b)``."""
    A = np.asarray(actual, dtype=np.float64)
    X = np.asarray(a, dtype=np.float64)
    Y = np.asarray(b, dtype=np.float64)
    if cols is not None:
        idx = np.asarray(cols)
        A, X, Y = A[:, idx], X[:, idx], Y[:, idx]
    rng = np.random.default_rng(seed)
    n = len(A)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        k = rng.integers(0, n, size=n)
        diffs[i] = vw_corr(A[k], X[k]) - vw_corr(A[k], Y[k])
    obs = vw_corr(A, X) - vw_corr(A, Y)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": float(obs),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_nonneg": float(np.mean(diffs >= 0.0)),
    }


def boot_mean_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Image-level bootstrap CI for ``mean(a - b)`` on paired per-image scores."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    ok = np.isfinite(d)
    d = d[ok]
    if len(d) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_nonneg": float("nan")}
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_nonneg": float(np.mean(means >= 0.0)),
    }


def boot_corr_diff(
    truth: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Image-level bootstrap CI for ``corr(truth, a) - corr(truth, b)`` on 1D arrays."""
    T = np.asarray(truth, dtype=np.float64)[:, None]
    A = np.asarray(a, dtype=np.float64)[:, None]
    B = np.asarray(b, dtype=np.float64)[:, None]
    rng = np.random.default_rng(seed)
    n = len(T)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        k = rng.integers(0, n, size=n)
        diffs[i] = corr_columns(T[k], A[k])[0] - corr_columns(T[k], B[k])[0]
    obs = float(corr_columns(T, A)[0] - corr_columns(T, B)[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": obs,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_nonneg": float(np.mean(diffs >= 0.0)),
    }


def boot_error_diff(
    err_floor: np.ndarray,
    err_model: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Image-level bootstrap CI for ``mean(err_floor - err_model)``.

    Positive means the model has LOWER error than the floor (model wins).
    """
    ef = np.asarray(err_floor, dtype=np.float64)
    em = np.asarray(err_model, dtype=np.float64)
    ok = np.isfinite(ef) & np.isfinite(em)
    d = (ef - em)[ok]
    n = len(d)
    if n == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_nonpos": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_nonpos": float(np.mean(means <= 0.0)),
        "n": int(n),
    }


def key_range(image_rgb: np.ndarray) -> tuple[float, float]:
    """Exact mean brightness (key) and P10-P90 spread (range) from pixels."""
    lum = luma(image_rgb).ravel()
    p10, p90 = np.percentile(lum, [10, 90])
    return float(lum.mean()), float(p90 - p10)


def hist_key(h: np.ndarray) -> np.ndarray | float:
    """Mean brightness of a normalised histogram over [0, 1]."""
    arr = np.asarray(h, dtype=np.float64)
    n = arr.shape[-1]
    centres = (np.arange(n) + 0.5) / n
    out = arr @ centres
    return float(out) if arr.ndim == 1 else out


def percentile_from_hist(h: np.ndarray, q: float) -> np.ndarray | float:
    """Linearly interpolated ``q``-th quantile (q in [0, 1]) from a histogram."""
    arr = np.asarray(h, dtype=np.float64)
    n = arr.shape[-1]
    edges = np.arange(n + 1, dtype=np.float64) / n
    c = np.cumsum(arr, axis=-1)
    c = c / np.maximum(c[..., -1:], 1e-12)
    flat = c.reshape(-1, n)
    out = np.empty(len(flat), dtype=np.float64)
    for i, row in enumerate(flat):
        j = min(int(np.searchsorted(row, q, side="left")), n - 1)
        below = row[j - 1] if j > 0 else 0.0
        span = row[j] - below
        frac = 0.5 if span <= 1e-12 else (q - below) / span
        out[i] = edges[j] + frac / n
    return out.reshape(arr.shape[:-1]) if arr.ndim > 1 else float(out[0])


def clean_histogram(h: np.ndarray) -> tuple[np.ndarray, float]:
    """Clip unconstrained ridge histogram predictions to >= 0 and renormalise.

    Returns ``(cleaned_hist, fraction_negative_before_clip)``.
    """
    arr = np.asarray(h, dtype=np.float64)
    neg = float((arr < 0).mean())
    arr = np.clip(arr, 0.0, None)
    s = arr.sum(axis=-1, keepdims=True)
    return arr / np.maximum(s, 1e-12), neg
