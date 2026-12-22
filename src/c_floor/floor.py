"""Semantic floor models: held-out ridge regression, box painting, and consistency checks.

The semantic floor asks: *how much colour or spatial light/chroma layout can be
predicted from annotations alone (without ever seeing test pixels)?*

Key design safeguards preserved from ``color-real-or-inferred``:
- Regularisation ``alpha`` is chosen strictly on a held-out split of the fit
  set, never on test images.
- Outputs are variance-calibrated on the fit set so ridge shrinkage toward the
  mean does not artificially handicap the floor.
- Saved floor caches stamp all defining parameters (``channels``, ``squint``,
  ``grid_size``, ``warm_angle``, ``n_fit``) and raise loudly on mismatch rather
  than silently reusing a stale fit.
- ``mean_mask_`` is always tracked as the blandness reference.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .color import CHANNELS, WARM_ANGLE
from .families import (
    DEFAULT_GRID,
    DEFAULT_SQUINT,
    all_families,
    field_grid,
    otsu_mask,
    to_common,
)

DEFAULT_ALPHAS: tuple[float, ...] = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)


def fit_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Multi-output standardised ridge with held-out alpha choice & variance calibration."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError(f"expected matching 2D arrays X and Y, got {X.shape} and {Y.shape}")
    n = len(X)
    if n < 5:
        raise ValueError(f"need at least 5 samples to fit held-out ridge, got {n}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    cut = max(1, min(n - 1, int(round(n * (1.0 - val_fraction)))))
    tr, va = perm[:cut], perm[cut:]

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Xz = (X - mu) / sd
    ym = Y.mean(axis=0)
    Yc = Y - ym

    A_tr = Xz[tr].T @ Xz[tr]
    B_tr = Xz[tr].T @ Yc[tr]
    eye = np.eye(A_tr.shape[0], dtype=np.float64)

    best_r2 = -np.inf
    best_a = float(alphas[0])
    tot_va = np.maximum(((Yc[va] - Yc[va].mean(axis=0)) ** 2).sum(axis=0), 1e-12)
    for alpha in alphas:
        W_try = np.linalg.solve(A_tr + float(alpha) * eye, B_tr)
        pred_va = Xz[va] @ W_try
        ss_va = ((Yc[va] - pred_va) ** 2).sum(axis=0)
        r2 = float(np.mean(1.0 - ss_va / tot_va))
        if r2 > best_r2:
            best_r2 = r2
            best_a = float(alpha)

    A = Xz.T @ Xz
    B = Xz.T @ Yc
    W = np.linalg.solve(A + best_a * eye, B)

    # Fit-set variance calibration so ridge shrinkage does not handicap the floor.
    p = Xz @ W
    p_std = p.std(axis=0)
    scale = Y.std(axis=0) / np.maximum(p_std, 1e-9)
    scale = np.where(p_std > 1e-9, scale, 0.0)
    return {
        "mu": mu,
        "sd": sd,
        "ym": ym,
        "W": W,
        "scale": scale,
        "alpha": best_a,
        "held_out_r2": best_r2,
    }


def apply_ridge(fit: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    """Predict target array from a fitted ridge dictionary."""
    X = np.asarray(X, dtype=np.float64)
    return ((X - fit["mu"]) / fit["sd"]) @ fit["W"] * fit["scale"] + fit["ym"]


def paint_from_boxes(
    boxes: Sequence[Mapping[str, Any]],
    cat_rgb: Mapping[str, np.ndarray],
    bg_rgb: np.ndarray,
    size: int,
    box_coord_size: float | None = None,
) -> np.ndarray:
    """Build an ``(size, size, 3)`` sRGB canvas purely from bounding-box annotations.

    Largest boxes are painted first so smaller foreground objects sit on top.
    Each box dict must contain ``"category"`` and ``"bbox_xywh"`` (``[x, y, w, h]``).
    If ``box_coord_size`` is omitted, coordinates are assumed to be in ``size`` pixels.
    """
    canvas = np.empty((size, size, 3), dtype=np.float64)
    canvas[:] = np.asarray(bg_rgb, dtype=np.float64)
    if not boxes:
        return canvas
    scale = 1.0 if box_coord_size is None else float(size) / float(box_coord_size)
    order = sorted(boxes, key=lambda d: -(d["bbox_xywh"][2] * d["bbox_xywh"][3]))
    for obj in order:
        colour = cat_rgb.get(obj["category"])
        if colour is None:
            continue
        x, y, w, h = obj["bbox_xywh"]
        x0 = max(int(round(x * scale)), 0)
        y0 = max(int(round(y * scale)), 0)
        x1 = min(int(round((x + w) * scale)), size)
        y1 = min(int(round((y + h) * scale)), size)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = colour
    return canvas


def consistency_check(
    images: Sequence[np.ndarray],
    squint: float = DEFAULT_SQUINT,
    channels: Sequence[str] | None = None,
    grid_size: int = DEFAULT_GRID,
    warm_angle: float = WARM_ANGLE,
    strict: bool = True,
    n: int = 50,
    seed: int = 0,
    threshold: float = 0.85,
) -> dict[str, Any]:
    """Check agreement between 'threshold then vote' and 'average then threshold'.

    The model pipeline thresholds at full resolution and majority-votes down to
    ``grid_size``. A semantic floor predicts continuous values at ``grid_size``
    and applies Otsu there. If the two disagree strongly on real images, the
    floor would be handicapped for a purely numerical reason.
    """
    ch_list = list(CHANNELS) if channels is None else list(channels)
    rng = np.random.default_rng(seed)
    count = min(n, len(images))
    pick = rng.choice(len(images), size=count, replace=False)
    per_channel: dict[str, float] = {}
    for ch in ch_list:
        ious = []
        for idx in pick:
            im = images[int(idx)]
            real = to_common(
                all_families(im, squint=squint, channels=[ch], warm_angle=warm_angle)[ch][0],
                grid_size=grid_size,
                strict=strict,
            )
            alt = otsu_mask(
                field_grid(
                    im,
                    ch,
                    squint=squint,
                    grid_size=grid_size,
                    warm_angle=warm_angle,
                    strict=strict,
                )
            ).reshape(grid_size, grid_size)
            inter = int((real & alt).sum())
            union = int((real | alt).sum())
            ious.append(inter / max(union, 1))
        per_channel[ch] = float(np.mean(ious)) if ious else float("nan")
    worst = min(per_channel.values()) if per_channel else float("nan")
    return {
        "per_channel_iou": per_channel,
        "worst": float(worst),
        "threshold": float(threshold),
        "passes": bool(worst > threshold),
        "n_images_checked": int(count),
        "squint": float(squint),
        "grid_size": int(grid_size),
        "warm_angle": float(warm_angle),
    }


class SemanticFloor:
    """Annotation-only semantic floor for coarse spatial CIELAB family masks.

    Fits one variance-calibrated multi-output ridge model per CIELAB axis from
    annotation features ``X`` (e.g. category presences, painted box grids, or
    per-channel feature dicts) onto ``grid_size x grid_size`` binary family
    masks, and tracks each channel's fit-set ``mean_mask`` as a blandness check.
    """

    def __init__(
        self,
        channels: Sequence[str] | None = None,
        squint: float = DEFAULT_SQUINT,
        grid_size: int = DEFAULT_GRID,
        warm_angle: float = WARM_ANGLE,
        alphas: Sequence[float] = DEFAULT_ALPHAS,
        strict: bool = True,
        seed: int = 0,
    ) -> None:
        self.channels: list[str] = list(CHANNELS) if channels is None else list(channels)
        for ch in self.channels:
            if ch not in CHANNELS:
                raise ValueError(f"unknown channel {ch!r}; choose from {list(CHANNELS)}")
        self.squint = float(squint)
        self.grid_size = int(grid_size)
        self.warm_angle = float(warm_angle)
        self.alphas = tuple(float(a) for a in alphas)
        self.strict = bool(strict)
        self.seed = int(seed)
        self.fits_: dict[str, dict[str, Any]] = {}
        self.mean_masks_: dict[str, np.ndarray] = {}
        self.n_fit_: int = 0

    def _resolve_features(
        self, X: np.ndarray | Mapping[str, np.ndarray], ch: str
    ) -> np.ndarray:
        if isinstance(X, Mapping):
            return np.asarray(X[ch], dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def fit(
        self,
        X: np.ndarray | Mapping[str, np.ndarray],
        images: Sequence[np.ndarray] | None = None,
        target_masks: Mapping[str, np.ndarray] | None = None,
    ) -> "SemanticFloor":
        """Fit per-channel semantic floor models from training images or precomputed masks."""
        if (images is None) == (target_masks is None):
            raise ValueError("pass exactly one of `images` or `target_masks`")

        cells = self.grid_size * self.grid_size
        if target_masks is None:
            assert images is not None
            n = len(images)
            Y_map = {ch: np.zeros((n, cells), dtype=np.float64) for ch in self.channels}
            for i, im in enumerate(images):
                fam = all_families(
                    im, squint=self.squint, channels=self.channels, warm_angle=self.warm_angle
                )
                for ch in self.channels:
                    Y_map[ch][i] = to_common(
                        fam[ch][0], grid_size=self.grid_size, strict=self.strict
                    ).ravel()
        else:
            Y_map = {
                ch: np.asarray(target_masks[ch], dtype=np.float64).reshape(
                    len(target_masks[ch]), -1
                )
                for ch in self.channels
            }
            n = len(Y_map[self.channels[0]])

        self.fits_ = {}
        self.mean_masks_ = {}
        self.n_fit_ = int(n)
        for ch in self.channels:
            X_ch = self._resolve_features(X, ch)
            Y_ch = Y_map[ch]
            self.fits_[ch] = fit_ridge(X_ch, Y_ch, alphas=self.alphas, seed=self.seed)
            self.mean_masks_[ch] = Y_ch.mean(axis=0)
        return self

    def predict_continuous(
        self, X: np.ndarray | Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Predict continuous ``(N, grid_size**2)`` maps per channel."""
        if not self.fits_:
            raise RuntimeError("SemanticFloor must be fitted before calling predict")
        return {
            ch: apply_ridge(self.fits_[ch], self._resolve_features(X, ch))
            for ch in self.channels
        }

    def predict_masks(
        self, X: np.ndarray | Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Predict Otsu-thresholded boolean ``(N, grid_size**2)`` masks per channel."""
        cont = self.predict_continuous(X)
        out: dict[str, np.ndarray] = {}
        for ch, pred in cont.items():
            masks = np.zeros(pred.shape, dtype=bool)
            for i, row in enumerate(pred):
                masks[i] = otsu_mask(row)
            out[ch] = masks
        return out

    def mean_mask_binary(self) -> dict[str, np.ndarray]:
        """Otsu-thresholded fit-set mean mask per channel (the blandness reference)."""
        if not self.mean_masks_:
            raise RuntimeError("SemanticFloor must be fitted first")
        return {ch: otsu_mask(m) for ch, m in self.mean_masks_.items()}

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save fitted weights and full parameter metadata to a compressed ``.npz``."""
        if not self.fits_:
            raise RuntimeError("cannot save an unfitted SemanticFloor")
        blob: dict[str, Any] = {
            "n_fit": np.array([self.n_fit_], dtype=np.int64),
            "channels": np.array(self.channels),
            "squint": np.array([self.squint], dtype=np.float64),
            "grid_size": np.array([self.grid_size], dtype=np.int64),
            "warm_angle": np.array([self.warm_angle], dtype=np.float64),
        }
        for ch in self.channels:
            fit = self.fits_[ch]
            for k in ("mu", "sd", "ym", "W", "scale"):
                blob[f"{ch}_{k}"] = np.asarray(fit[k], dtype=np.float64)
            blob[f"{ch}_alpha"] = np.array([fit["alpha"]], dtype=np.float64)
            blob[f"{ch}_r2"] = np.array([fit["held_out_r2"]], dtype=np.float64)
            blob[f"{ch}_mean_mask"] = np.asarray(self.mean_masks_[ch], dtype=np.float64)
        parent = os.path.dirname(os.fspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(path, **blob)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_squint: float | None = None,
        expected_grid_size: int | None = None,
        expected_warm_angle: float | None = None,
        expected_channels: Sequence[str] | None = None,
    ) -> "SemanticFloor":
        """Load a saved ``SemanticFloor`` and verify parameter stamps if given."""
        z = np.load(path, allow_pickle=False)
        channels = [str(c) for c in z["channels"]]
        squint = float(z["squint"][0])
        grid_size = int(z["grid_size"][0])
        warm_angle = float(z["warm_angle"][0])
        if expected_squint is not None and not np.isclose(squint, expected_squint):
            raise ValueError(f"cache squint={squint} != expected {expected_squint}")
        if expected_grid_size is not None and grid_size != expected_grid_size:
            raise ValueError(f"cache grid_size={grid_size} != expected {expected_grid_size}")
        if expected_warm_angle is not None and not np.isclose(warm_angle, expected_warm_angle):
            raise ValueError(f"cache warm_angle={warm_angle} != expected {expected_warm_angle}")
        if expected_channels is not None and sorted(channels) != sorted(expected_channels):
            raise ValueError(f"cache channels={channels} != expected {list(expected_channels)}")

        obj = cls(
            channels=channels,
            squint=squint,
            grid_size=grid_size,
            warm_angle=warm_angle,
        )
        obj.n_fit_ = int(z["n_fit"][0])
        for ch in channels:
            obj.fits_[ch] = {
                "mu": z[f"{ch}_mu"],
                "sd": z[f"{ch}_sd"],
                "ym": z[f"{ch}_ym"],
                "W": z[f"{ch}_W"],
                "scale": z[f"{ch}_scale"],
                "alpha": float(z[f"{ch}_alpha"][0]),
                "held_out_r2": float(z[f"{ch}_r2"][0]),
            }
            obj.mean_masks_[ch] = z[f"{ch}_mean_mask"]
        return obj
