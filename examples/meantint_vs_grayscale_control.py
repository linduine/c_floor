#!/usr/bin/env python3
"""Minimal example: auditing a classifier with c_floor's MeanTint vs. Grayscale controls.

Demonstrates the counterfactual protocol built into `c_floor.controls` with zero external
downloads:
  1. Fit `(mean_a, mean_b) = c_floor.fit_mean_tint(train_imgs)` strictly on the training split.
  2. Build matched-L* `c_floor.grayscale(test_imgs)` (exact L*) and
     `c_floor.mean_tint(test_imgs, mean_a, mean_b)` (exact L* within the sRGB gamut).
  3. Evaluate an RGB-trained classifier on `Orig`, `Grayscale`, and `MeanTint`, alongside
     refitted `GrayProbe` and `MeanTintProbe` controls to separate boundary shift from
     loss of luminance/structural information.

Replace `simple_encoder()` with any frozen backbone (e.g. a pathology ViT or CNN) to
audit your own model.
"""
from __future__ import annotations

import numpy as np

import c_floor


def make_synthetic_tiles(n_per_class: int = 80, size: int = 32, seed: int = 0):
    """Two-class H&E-like synthetic tiles: class 0 (benign) vs. class 1 (malignant).

    Both classes share strong luminance/texture structure (separable from L* alone)
    plus a mild pink-purple H&E chromaticity difference in training RGB.
    """
    rng = np.random.default_rng(seed)
    imgs, labels = [], []
    yy, xx = np.mgrid[0:size, 0:size]
    for cls in (0, 1):
        for _ in range(n_per_class):
            # Structural luminance pattern (rings vs. dense speckles)
            if cls == 0:
                L = 72.0 - 18.0 * np.sin(xx * 0.45) * np.sin(yy * 0.45) + rng.normal(0, 3.0, (size, size))
                a = rng.normal(14.0, 2.5, (size, size))
                b = rng.normal(-9.0, 2.0, (size, size))
            else:
                L = 56.0 - 20.0 * (rng.random((size, size)) > 0.72) + rng.normal(0, 3.0, (size, size))
                a = rng.normal(28.0, 2.5, (size, size))
                b = rng.normal(-16.0, 2.0, (size, size))
            lab = np.stack([np.clip(L, 15.0, 92.0), a, b], axis=-1)
            imgs.append(c_floor.lab_to_rgb(lab))
            labels.append(cls)
    return np.stack(imgs), np.array(labels, dtype=np.int64)


def simple_encoder(imgs: np.ndarray) -> np.ndarray:
    """Toy feature extractor combining luminance texture and mean colour (replace with your backbone)."""
    feats = []
    for im in imgs:
        lab = c_floor.to_lab(im)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        grad = np.abs(np.diff(L, axis=0)).mean() + np.abs(np.diff(L, axis=1)).mean()
        # Simulate an encoder whose representation is less perturbed by neutral grey than wrong pink
        chroma_shift = float(np.mean(a)) * 1.4 - float(np.mean(b)) * 0.6
        feats.append([float(L.mean()), float(L.std()), float(grad), chroma_shift])
    return np.asarray(feats, dtype=np.float64)


def fit_and_score_linear(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> float:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
    y_pm = 2.0 * y_tr - 1.0
    w = np.linalg.solve(Z_tr.T @ Z_tr + 1.0 * np.eye(Z_tr.shape[1]), Z_tr.T @ y_pm)
    preds = ((Z_te @ w) >= 0.0).astype(np.int64)
    r0 = float((preds[y_te == 0] == 0).mean())
    r1 = float((preds[y_te == 1] == 1).mean())
    return 50.0 * (r0 + r1)


def main():
    tr_imgs, tr_y = make_synthetic_tiles(n_per_class=80, seed=0)
    te_imgs, te_y = make_synthetic_tiles(n_per_class=60, seed=1)

    # 1. Fit MeanTint strictly on the training split (zero test leakage)
    mean_a, mean_b = c_floor.fit_mean_tint(tr_imgs)
    print(f"Train MeanTint: a*={mean_a:+.2f}, b*={mean_b:+.2f}")

    # 2. Generate exact-L* counterfactuals on train (for refit controls) and test
    tr_gray = c_floor.grayscale(tr_imgs)
    te_gray = c_floor.grayscale(te_imgs)
    tr_mt = c_floor.mean_tint(tr_imgs, mean_a, mean_b)
    te_mt = c_floor.mean_tint(te_imgs, mean_a, mean_b)

    # Verify exact L* preservation on test images
    dL_gray = np.abs(c_floor.to_lab(te_gray)[..., 0] - c_floor.to_lab(te_imgs)[..., 0]).max()
    dL_mt = np.abs(c_floor.to_lab(te_mt)[..., 0] - c_floor.to_lab(te_imgs)[..., 0]).max()
    print(f"Max |delta L*| preservation check: Grayscale={dL_gray:.4f}, MeanTint={dL_mt:.4f}")

    # 3. Extract embeddings and compare fixed RGB probe vs. refitted controls
    Z_tr_o, Z_te_o = simple_encoder(tr_imgs), simple_encoder(te_imgs)
    Z_tr_g, Z_te_g = simple_encoder(tr_gray), simple_encoder(te_gray)
    Z_tr_m, Z_te_m = simple_encoder(tr_mt), simple_encoder(te_mt)

    acc_orig = fit_and_score_linear(Z_tr_o, tr_y, Z_te_o, te_y)
    acc_gray = fit_and_score_linear(Z_tr_o, tr_y, Z_te_g, te_y)
    acc_mt = fit_and_score_linear(Z_tr_o, tr_y, Z_te_m, te_y)
    acc_gray_probe = fit_and_score_linear(Z_tr_g, tr_y, Z_te_g, te_y)
    acc_mt_probe = fit_and_score_linear(Z_tr_m, tr_y, Z_te_m, te_y)

    print(f"RGB-trained probe : Orig={acc_orig:5.1f}% | Gray={acc_gray:5.1f}% | MeanTint={acc_mt:5.1f}% (MT-Gray={acc_mt - acc_gray:+.1f}%)")
    print(f"Refitted controls : GrayProbe={acc_gray_probe:5.1f}% | MeanTintProbe={acc_mt_probe:5.1f}%")
    print(
        "Interpretation    : Here MT >> Gray exposes OOD-gray shock (uniform tint needs no test colour);\n"
        "                    on several pathology ViTs, MT < Gray exposes the opposite failure (wrong-tint boundary shift)."
    )


if __name__ == "__main__":
    main()
