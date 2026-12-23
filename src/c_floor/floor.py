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

from scipy.ndimage import gaussian_filter, sobel
from skimage.color import lab2rgb
from skimage.transform import resize

from .color import CHANNELS, COLOR_NAMES, WARM_ANGLE, color_histogram, fields_from_lab, to_lab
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
    tot_va = float(((Yc[va] - Yc[va].mean(axis=0)) ** 2).sum())
    tot_va = max(tot_va, 1e-12)
    for alpha in alphas:
        W_try = np.linalg.solve(A_tr + float(alpha) * eye, B_tr)
        pred_va = Xz[va] @ W_try
        ss_va = float(((Yc[va] - pred_va) ** 2).sum())
        r2 = 1.0 - ss_va / tot_va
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
        self.hist_fit_: dict[str, Any] | None = None
        self.mean_hist_: np.ndarray | None = None
        self.n_fit_: int = 0

    def _resolve_features(
        self, X: np.ndarray | Mapping[str, np.ndarray], ch: str
    ) -> np.ndarray:
        if isinstance(X, Mapping):
            return np.asarray(X[ch], dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def _resolve_hist_features(self, X: np.ndarray | Mapping[str, np.ndarray]) -> np.ndarray:
        if isinstance(X, Mapping):
            if "hist" in X:
                return np.asarray(X["hist"], dtype=np.float64)
            return np.asarray(next(iter(X.values())), dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def fit(
        self,
        X: np.ndarray | Mapping[str, np.ndarray],
        images: Sequence[np.ndarray] | None = None,
        target_masks: Mapping[str, np.ndarray] | None = None,
        target_hists: np.ndarray | None = None,
    ) -> "SemanticFloor":
        """Fit per-channel spatial masks and (when images/hists given) 11-way colour histograms."""
        if (images is None) == (target_masks is None):
            raise ValueError("pass exactly one of `images` or `target_masks`")

        cells = self.grid_size * self.grid_size
        hist_targets: np.ndarray | None = None
        if target_masks is None:
            assert images is not None
            n = len(images)
            Y_map = {ch: np.zeros((n, cells), dtype=np.float64) for ch in self.channels}
            hist_targets = np.zeros((n, len(COLOR_NAMES)), dtype=np.float64)
            for i, im in enumerate(images):
                fam = all_families(
                    im, squint=self.squint, channels=self.channels, warm_angle=self.warm_angle
                )
                for ch in self.channels:
                    Y_map[ch][i] = to_common(
                        fam[ch][0], grid_size=self.grid_size, strict=self.strict
                    ).ravel()
                hist_targets[i] = color_histogram(im)
        else:
            Y_map = {
                ch: np.asarray(target_masks[ch], dtype=np.float64).reshape(
                    len(target_masks[ch]), -1
                )
                for ch in self.channels
            }
            n = len(Y_map[self.channels[0]])
            if target_hists is not None:
                hist_targets = np.asarray(target_hists, dtype=np.float64)

        self.fits_ = {}
        self.mean_masks_ = {}
        self.hist_fit_ = None
        self.mean_hist_ = None
        self.n_fit_ = int(n)
        for ch in self.channels:
            X_ch = self._resolve_features(X, ch)
            Y_ch = Y_map[ch]
            self.fits_[ch] = fit_ridge(X_ch, Y_ch, alphas=self.alphas, seed=self.seed)
            self.mean_masks_[ch] = Y_ch.mean(axis=0)
        if hist_targets is not None:
            X_h = self._resolve_hist_features(X)
            self.hist_fit_ = fit_ridge(X_h, hist_targets, alphas=self.alphas, seed=self.seed)
            self.mean_hist_ = hist_targets.mean(axis=0)
        return self

    def fit_histograms(
        self,
        X: np.ndarray | Mapping[str, np.ndarray],
        images: Sequence[np.ndarray] | None = None,
        target_hists: np.ndarray | None = None,
    ) -> "SemanticFloor":
        """Fit only the label-to-colour-histogram palette floor (no spatial masks required)."""
        if (images is None) == (target_hists is None):
            raise ValueError("pass exactly one of `images` or `target_hists`")
        if target_hists is None:
            assert images is not None
            Y_h = np.stack([color_histogram(im) for im in images])
        else:
            Y_h = np.asarray(target_hists, dtype=np.float64)
        X_h = self._resolve_hist_features(X)
        self.hist_fit_ = fit_ridge(X_h, Y_h, alphas=self.alphas, seed=self.seed)
        self.mean_hist_ = Y_h.mean(axis=0)
        if self.n_fit_ == 0:
            self.n_fit_ = int(len(Y_h))
        return self

    def predict_histograms(
        self,
        X: np.ndarray | Mapping[str, np.ndarray],
        *,
        normalize: bool = False,
    ) -> np.ndarray:
        """Predict 11-way colour histograms ``(N, 11)`` purely from labels/annotations.

        Keep ``normalize=False`` (default) when passing to :func:`evaluate_histograms`
        to preserve exact variance calibration; pass ``normalize=True`` to clip
        negatives and renormalise each row to sum to 1.0 for palette visualisation.
        """
        if self.hist_fit_ is None:
            raise RuntimeError("SemanticFloor histogram model is not fitted; call fit(..., images=...) or fit_histograms(...)")
        pred = apply_ridge(self.hist_fit_, self._resolve_hist_features(X))
        if normalize:
            pred = np.clip(pred, 0.0, None)
            s = pred.sum(axis=-1, keepdims=True)
            pred = np.where(s > 1e-12, pred / np.maximum(s, 1e-12), pred)
        return pred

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
        if self.hist_fit_ is not None and self.mean_hist_ is not None:
            for k in ("mu", "sd", "ym", "W", "scale"):
                blob[f"hist_{k}"] = np.asarray(self.hist_fit_[k], dtype=np.float64)
            blob["hist_alpha"] = np.array([self.hist_fit_["alpha"]], dtype=np.float64)
            blob["hist_r2"] = np.array([self.hist_fit_["held_out_r2"]], dtype=np.float64)
            blob["hist_mean"] = np.asarray(self.mean_hist_, dtype=np.float64)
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
        if "hist_W" in z:
            obj.hist_fit_ = {
                "mu": z["hist_mu"],
                "sd": z["hist_sd"],
                "ym": z["hist_ym"],
                "W": z["hist_W"],
                "scale": z["hist_scale"],
                "alpha": float(z["hist_alpha"][0]),
                "held_out_r2": float(z["hist_r2"][0]),
            }
            obj.mean_hist_ = z["hist_mean"]
        return obj


def _pool_2d(arr: np.ndarray, grid_size: int, strict: bool = True) -> np.ndarray:
    """Area-pool a 2D float field to ``(grid_size, grid_size)``."""
    h, w = arr.shape
    if h % grid_size == 0 and w % grid_size == 0:
        bh, bw = h // grid_size, w // grid_size
        return arr.reshape(grid_size, bh, grid_size, bw).mean(axis=(1, 3))
    if strict:
        raise ValueError(
            f"image shape {(h, w)} is not divisible by grid_size={grid_size}; "
            f"pass strict=False to allow area-resized fallback"
        )
    return resize(
        arr,
        (grid_size, grid_size),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )


def extract_luminance_features(
    image_rgb: np.ndarray,
    *,
    grid_size: int = DEFAULT_GRID,
    squint: float = DEFAULT_SQUINT,
    hist_bins: int = 11,
    strict: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly grayscale-only features from an image's CIELAB ``L*`` channel.

    Returns ``(feature_vector, L_grid)`` where ``L_grid`` has shape
    ``(grid_size, grid_size)`` and ``feature_vector`` concatenates:
      - blurred, area-pooled ``L*`` map (``grid_size**2``)
      - Sobel gradient-magnitude texture map of ``L*`` (``grid_size**2``)
      - global ``L*`` histogram over ``[0, 100]`` (``hist_bins``) + mean & std.

    Zero chromatic ``(a*, b*)`` information is read at any step.
    """
    L = to_lab(image_rgb)[..., 0]
    sigma = max(squint * L.shape[0], 1e-6)
    L_blur = gaussian_filter(L, sigma=sigma, mode="reflect")
    L_grid = _pool_2d(L_blur, grid_size, strict=strict)

    gx = sobel(L, axis=1, mode="reflect")
    gy = sobel(L, axis=0, mode="reflect")
    grad_mag = np.hypot(gx, gy)
    grad_grid = _pool_2d(grad_mag, grid_size, strict=strict)

    counts, _ = np.histogram(L.ravel(), bins=hist_bins, range=(0.0, 100.0))
    hist = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
    stats = np.array([float(L.mean()), float(L.std())], dtype=np.float64)
    feat = np.concatenate([L_grid.ravel(), grad_grid.ravel(), hist, stats])
    return feat, L_grid


class LuminanceFloor:
    """Grayscale-to-colour structural floor for medical & natural imaging.

    Predicts coarse ``(grid_size, grid_size)`` CIELAB ``(a*, b*)`` fields purely
    from grayscale ``L*`` structure (blurred lightness, local Sobel texture
    energy, and global lightness distribution — plus optional extra annotation
    features). Because it outputs continuous ``(a*, b*)`` predictions paired
    with each image's own ``L*``, callers can evaluate ANY model against this
    grayscale-structure floor across all metrics: ``two_way``, ``matched_iou``,
    chromatic split ``gap``, perceptual ``delta_e`` (CIEDE2000), and
    rotation-invariant ``hue_error``.
    """

    def __init__(
        self,
        *,
        squint: float = DEFAULT_SQUINT,
        grid_size: int = DEFAULT_GRID,
        warm_angle: float = WARM_ANGLE,
        hist_bins: int = 11,
        alphas: Sequence[float] = DEFAULT_ALPHAS,
        strict: bool = True,
        seed: int = 0,
    ) -> None:
        self.squint = float(squint)
        self.grid_size = int(grid_size)
        self.warm_angle = float(warm_angle)
        self.hist_bins = int(hist_bins)
        self.alphas = tuple(float(a) for a in alphas)
        self.strict = bool(strict)
        self.seed = int(seed)
        self.fit_a_: dict[str, Any] = {}
        self.fit_b_: dict[str, Any] = {}
        self.n_fit_: int = 0
        self.has_extra_: bool = False

    def _build_features(
        self, images: Sequence[np.ndarray], extra_features: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        feats = []
        L_grids = []
        for im in images:
            f, lg = extract_luminance_features(
                im,
                grid_size=self.grid_size,
                squint=self.squint,
                hist_bins=self.hist_bins,
                strict=self.strict,
            )
            feats.append(f)
            L_grids.append(lg)
        X = np.stack(feats)
        if extra_features is not None:
            ex = np.asarray(extra_features, dtype=np.float64)
            if ex.ndim == 1:
                ex = ex[:, None]
            if len(ex) != len(X):
                raise ValueError(f"extra_features length {len(ex)} != images length {len(X)}")
            X = np.hstack([X, ex])
        return X, np.stack(L_grids)

    def fit(
        self,
        images: Sequence[np.ndarray],
        extra_features: np.ndarray | None = None,
    ) -> "LuminanceFloor":
        """Fit held-out variance-calibrated ridge models from ``L*`` -> ``(a*, b*)``."""
        X, _ = self._build_features(images, extra_features=extra_features)
        n = len(images)
        cells = self.grid_size * self.grid_size
        Ya = np.zeros((n, cells), dtype=np.float64)
        Yb = np.zeros((n, cells), dtype=np.float64)
        for i, im in enumerate(images):
            lab = to_lab(im)
            sigma = max(self.squint * lab.shape[0], 1e-6)
            ab = gaussian_filter(lab[..., 1], sigma=sigma, mode="reflect")
            bb = gaussian_filter(lab[..., 2], sigma=sigma, mode="reflect")
            Ya[i] = _pool_2d(ab, self.grid_size, strict=self.strict).ravel()
            Yb[i] = _pool_2d(bb, self.grid_size, strict=self.strict).ravel()

        self.fit_a_ = fit_ridge(X, Ya, alphas=self.alphas, seed=self.seed)
        self.fit_b_ = fit_ridge(X, Yb, alphas=self.alphas, seed=self.seed)
        self.n_fit_ = int(n)
        self.has_extra_ = extra_features is not None
        return self

    def predict_lab_grid(
        self,
        images: Sequence[np.ndarray],
        extra_features: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict ``(N, grid_size, grid_size, 3)`` CIELAB grids purely from ``L*``."""
        if not self.fit_a_:
            raise RuntimeError("LuminanceFloor must be fitted before calling predict")
        if self.has_extra_ and extra_features is None:
            raise ValueError("LuminanceFloor was fitted with extra_features; pass them at predict time")
        X, L_grids = self._build_features(images, extra_features=extra_features)
        a_pred = apply_ridge(self.fit_a_, X).reshape(-1, self.grid_size, self.grid_size)
        b_pred = apply_ridge(self.fit_b_, X).reshape(-1, self.grid_size, self.grid_size)
        return np.stack([L_grids, a_pred, b_pred], axis=-1)

    def predict_rgb_grid(
        self,
        images: Sequence[np.ndarray],
        extra_features: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict coarse ``(N, grid_size, grid_size, 3)`` sRGB reconstructions from ``L*``."""
        lab = self.predict_lab_grid(images, extra_features=extra_features)
        return np.stack([np.clip(lab2rgb(g), 0.0, 1.0) for g in lab])

    def predict_masks_and_gaps(
        self,
        images: Sequence[np.ndarray],
        extra_features: np.ndarray | None = None,
        channels: Sequence[str] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Predict Otsu boolean ``(N, grid_size**2)`` masks and split gaps per channel."""
        ch_list = list(CHANNELS) if channels is None else list(channels)
        lab_grids = self.predict_lab_grid(images, extra_features=extra_features)
        n = len(lab_grids)
        cells = self.grid_size * self.grid_size
        masks = {ch: np.zeros((n, cells), dtype=bool) for ch in ch_list}
        gaps = {ch: np.zeros(n, dtype=np.float64) for ch in ch_list}
        for i, lg in enumerate(lab_grids):
            fields = fields_from_lab(lg, warm_angle=self.warm_angle)
            for ch in ch_list:
                v = fields[ch].ravel()
                m = otsu_mask(v)
                masks[ch][i] = m
                lo, hi = v[~m], v[m]
                gaps[ch][i] = 0.0 if lo.size == 0 or hi.size == 0 else float(hi.mean() - lo.mean())
        return masks, gaps

    def predict_masks(
        self,
        images: Sequence[np.ndarray],
        extra_features: np.ndarray | None = None,
        channels: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict Otsu boolean ``(N, grid_size**2)`` masks per channel."""
        masks, _ = self.predict_masks_and_gaps(
            images, extra_features=extra_features, channels=channels
        )
        return masks

    def save(self, path: str | os.PathLike[str]) -> None:
        """Save fitted ``LuminanceFloor`` with full parameter stamps."""
        if not self.fit_a_:
            raise RuntimeError("cannot save an unfitted LuminanceFloor")
        blob: dict[str, Any] = {
            "n_fit": np.array([self.n_fit_], dtype=np.int64),
            "squint": np.array([self.squint], dtype=np.float64),
            "grid_size": np.array([self.grid_size], dtype=np.int64),
            "warm_angle": np.array([self.warm_angle], dtype=np.float64),
            "hist_bins": np.array([self.hist_bins], dtype=np.int64),
            "has_extra": np.array([int(self.has_extra_)], dtype=np.int64),
        }
        for tag, fit in (("a", self.fit_a_), ("b", self.fit_b_)):
            for k in ("mu", "sd", "ym", "W", "scale"):
                blob[f"{tag}_{k}"] = np.asarray(fit[k], dtype=np.float64)
            blob[f"{tag}_alpha"] = np.array([fit["alpha"]], dtype=np.float64)
            blob[f"{tag}_r2"] = np.array([fit["held_out_r2"]], dtype=np.float64)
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
    ) -> "LuminanceFloor":
        """Load a saved ``LuminanceFloor`` and verify parameter stamps if given."""
        z = np.load(path, allow_pickle=False)
        squint = float(z["squint"][0])
        grid_size = int(z["grid_size"][0])
        warm_angle = float(z["warm_angle"][0])
        hist_bins = int(z["hist_bins"][0])
        if expected_squint is not None and not np.isclose(squint, expected_squint):
            raise ValueError(f"cache squint={squint} != expected {expected_squint}")
        if expected_grid_size is not None and grid_size != expected_grid_size:
            raise ValueError(f"cache grid_size={grid_size} != expected {expected_grid_size}")
        if expected_warm_angle is not None and not np.isclose(warm_angle, expected_warm_angle):
            raise ValueError(f"cache warm_angle={warm_angle} != expected {expected_warm_angle}")

        obj = cls(
            squint=squint,
            grid_size=grid_size,
            warm_angle=warm_angle,
            hist_bins=hist_bins,
        )
        obj.n_fit_ = int(z["n_fit"][0])
        obj.has_extra_ = bool(int(z["has_extra"][0]))
        for tag, attr in (("a", "fit_a_"), ("b", "fit_b_")):
            setattr(
                obj,
                attr,
                {
                    "mu": z[f"{tag}_mu"],
                    "sd": z[f"{tag}_sd"],
                    "ym": z[f"{tag}_ym"],
                    "W": z[f"{tag}_W"],
                    "scale": z[f"{tag}_scale"],
                    "alpha": float(z[f"{tag}_alpha"][0]),
                    "held_out_r2": float(z[f"{tag}_r2"][0]),
                },
            )
        return obj
