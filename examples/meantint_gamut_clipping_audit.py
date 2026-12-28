#!/usr/bin/env python3
"""Reproducible sRGB gamut-clipping audit for MeanTint across PathMNIST, BreakHis, and CAMELYON17.

Measures the fraction of pixels clipped by [0, 1] sRGB conversion when applying each
dataset's training-split MeanTint (mean a*, mean b*) at full-resolution L*, reporting:
  - % pixels clipped (|dL*| > 0.05 or |da*| > 0.1 or |db*| > 0.1 after sRGB round-trip)
  - % pixels with |dL*| > 1.0
  - mean |dL*| across ALL pixels
  - mean |dL*| across CLIPPED pixels only
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from skimage.color import lab2rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from c_floor.color import to_lab
from breakhis_6model_meantint_audit import BREAKHIS_ZIP, load_breakhis
from colour_reliance_audit import load_parquet_images, stratified_split


def fit_ab(imgs: np.ndarray) -> tuple[float, float]:
    ab = np.stack([to_lab(im)[..., 1:3].mean(axis=(0, 1)) for im in imgs], axis=0)
    return float(ab[:, 0].mean()), float(ab[:, 1].mean())


def measure_clipping(name: str, imgs: np.ndarray, ma: float, mb: float) -> None:
    tot_px = 0
    clip_px = 0
    gt1_px = 0
    sum_dl_all = 0.0
    sum_dl_clip = 0.0
    for im in imgs:
        lab = to_lab(im)
        L = lab[..., 0]
        mt = np.empty_like(lab)
        mt[..., 0] = L
        mt[..., 1] = ma
        mt[..., 2] = mb
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rgb = np.clip(lab2rgb(mt), 0.0, 1.0)
        lab_back = to_lab(rgb)
        dl = np.abs(lab_back[..., 0] - L)
        da = np.abs(lab_back[..., 1] - ma)
        db = np.abs(lab_back[..., 2] - mb)
        clipped = (dl > 0.05) | (da > 0.1) | (db > 0.1)
        tot_px += dl.size
        clip_px += int(clipped.sum())
        gt1_px += int((dl > 1.0).sum())
        sum_dl_all += float(dl.sum())
        sum_dl_clip += float(dl[clipped].sum())

    mean_all = sum_dl_all / max(tot_px, 1)
    mean_clip = sum_dl_clip / max(clip_px, 1)
    print(
        f"{name:12s} (n={len(imgs):4d}, a*={ma:+.2f}, b*={mb:+.2f}) | "
        f"clipped={100.0 * clip_px / tot_px:5.2f}% | |dL|>1={100.0 * gt1_px / tot_px:5.2f}% | "
        f"mean |dL| (all px)={mean_all:.3f} | mean |dL| (clipped px)={mean_clip:.2f} L* units",
        flush=True,
    )


def main() -> None:
    # 1. PathMNIST (seed=0 stratified split: 600 train / 300 test)
    p_imgs, p_y = load_parquet_images(REPO_ROOT / "examples/data/pathmnist_224_val.parquet", size=224)
    tr, te = stratified_split(p_y, 600, 300, seed=0)
    ma_p, mb_p = fit_ab(p_imgs[tr])
    measure_clipping("PathMNIST", p_imgs[te], ma_p, mb_p)

    # 2. BreakHis 200x (81 unique patients, 1,182 images)
    bh_imgs, _, _, _ = load_breakhis(BREAKHIS_ZIP, mag="200", max_per_patient=15, seed=42)
    ma_b, mb_b = fit_ab(bh_imgs)
    measure_clipping("BreakHis", bh_imgs, ma_b, mb_b)

    # 3. CAMELYON17 (ID-train MeanTint from centers {0, 3, 4}, evaluated on all 2,731 patches)
    d = np.load(REPO_ROOT / "examples/data/camelyon17_allpatients.npz")
    cam_imgs, centers = d["images"], d["centers"]
    id_tr = np.isin(centers, [0, 3, 4])
    ma_c, mb_c = fit_ab(cam_imgs[id_tr])
    measure_clipping("CAMELYON17", cam_imgs, ma_c, mb_c)


if __name__ == "__main__":
    main()
