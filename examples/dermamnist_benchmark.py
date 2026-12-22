#!/usr/bin/env python3
"""Biomedical testbed for c_floor on DermaMNIST (HAM10000 dermoscopy, 128x128).

Demonstrates why grayscale structural metrics (SSIM) miss chromatic failure in
clinical dermoscopy, while c_floor's 5-axis CIELAB family splits + SemanticFloor
separate real patient-specific colour from class-prior chromatic hallucination.

Three controlled conditions on held-out DermaMNIST test lesions:
  1. class_chroma   Exact patient L* (lightness/structure preserved -> high SSIM)
                    with pixel (a*, b*) replaced by training-set diagnosis-class
                    mean colour (simulating a model that nails lesion borders
                    while hallucinating "typical" diagnosis-conditioned colour).
  2. blurred_truth  Box-blurred (k=9) ground truth (simulates VAE/diffusion
                    softness while retaining real spatial colour layout).
  3. retoned_truth  Contrast/brightness shift (gain=1.15, offset=+0.05),
                    simulating dermatoscope illumination drift.

Usage:
    .venv/bin/python examples/dermamnist_benchmark.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from skimage.color import lab2rgb
from skimage.metrics import structural_similarity as ssim

import c_floor
from c_floor import (
    CHANNELS,
    SemanticFloor,
    box_blur,
    consistency_check,
    delta_e,
    evaluate_families,
    hue_error,
    luma,
    retone,
    to_lab,
)
from c_floor.viz import plot_family_comparison

OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"
DERMA_PARQUET = DATA_DIR / "dermamnist_224_val.parquet"

DERMA_LABELS = {
    0: "actinic keratoses",
    1: "basal cell carcinoma",
    2: "benign keratosis",
    3: "dermatofibroma",
    4: "melanoma",
    5: "melanocytic nevi",
    6: "vascular lesions",
}


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels).ravel().astype(int)
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def compute_mean_ssim(gt_imgs: np.ndarray, pred_imgs: np.ndarray) -> float:
    """Mean grayscale SSIM (matching standard medical CV / NSD evaluation)."""
    scores = [
        float(ssim(luma(g), luma(p), data_range=1.0))
        for g, p in zip(gt_imgs, pred_imgs)
    ]
    return float(np.mean(scores))


def make_class_chroma_recons(
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    train_imgs: np.ndarray,
    train_labels: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Keep exact patient L*, replace (a*, b*) with training-set diagnosis mean."""
    class_ab = np.zeros((n_classes, 2), dtype=np.float64)
    for c in range(n_classes):
        idx = np.flatnonzero(train_labels == c)
        if len(idx) == 0:
            continue
        # Sample up to 200 training lesions per class for clean mean Lab chroma.
        sample = idx[: min(200, len(idx))]
        labs = np.stack([to_lab(train_imgs[i]) for i in sample])
        class_ab[c] = labs[..., 1:].mean(axis=(0, 1, 2))

    out = np.empty_like(test_imgs, dtype=np.float64)
    for i, (im, lbl) in enumerate(zip(test_imgs, test_labels)):
        lab = to_lab(im)
        lab_mod = lab.copy()
        lab_mod[..., 1] = class_ab[int(lbl), 0]
        lab_mod[..., 2] = class_ab[int(lbl), 1]
        out[i] = np.clip(lab2rgb(lab_mod), 0.0, 1.0)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    class_names = DERMA_LABELS
    n_classes = len(class_names)
    if not DERMA_PARQUET.exists():
        raise SystemExit(
            f"Missing {DERMA_PARQUET}. Download from "
            "https://huggingface.co/datasets/danjacobellis/dermamnist_224/resolve/main/data/validation-00000-of-00001.parquet"
        )
    print(f"Loading {DERMA_PARQUET.name} (224x224, {n_classes} diagnostic classes)...", flush=True)
    table = pq.read_table(DERMA_PARQUET)
    raw_labels = [int(x[0]) for x in table.column("label").to_pylist()]
    raw_imgs = [
        np.asarray(Image.open(io.BytesIO(entry["bytes"])).convert("RGB"), dtype=np.float64) / 255.0
        for entry in table.column("image").to_pylist()
    ]
    all_imgs = np.stack(raw_imgs)
    all_labels = np.asarray(raw_labels, dtype=int)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(all_imgs))
    n_train = 700
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    n_test = len(te_idx)

    train_imgs, train_labels = all_imgs[tr_idx], all_labels[tr_idx]
    test_imgs, test_labels = all_imgs[te_idx], all_labels[te_idx]

    X_train = one_hot(train_labels, n_classes)
    X_test = one_hot(test_labels, n_classes)

    print(f"Using {n_train} train / {n_test} test clinical dermoscopy images (224x224).", flush=True)

    # 1. Consistency check on real dermoscopy images
    cons = consistency_check(test_imgs, squint=0.02, grid_size=32, n=50, seed=0)
    print(
        f"\nConsistency check ('threshold then vote' vs 'average then threshold'): "
        f"worst IoU = {cons['worst']:.3f} ({'PASS' if cons['passes'] else 'FAIL'})"
    )
    for ch, val in cons["per_channel_iou"].items():
        print(f"  {ch:6s}: {val:.3f}")

    # 2. Fit diagnosis-only SemanticFloor on training split (never seeing test pixels)
    print("\nFitting SemanticFloor from 7-class diagnostic labels only...", flush=True)
    floor = SemanticFloor(grid_size=32, squint=0.02, seed=0).fit(X_train, images=train_imgs)
    floor_masks = floor.predict_masks(X_test)

    # 3. Build three controlled reconstruction conditions
    print("Generating three biomedical failure/control conditions...", flush=True)
    conditions = {
        "class_chroma (L* exact, class-mean a*b*)": make_class_chroma_recons(
            test_imgs, test_labels, train_imgs, train_labels, n_classes
        ),
        "blurred_truth (box_blur k=9)": np.stack([box_blur(im, 9) for im in test_imgs]),
        "retoned_truth (gain=1.15, +0.05)": np.stack(
            [retone(im, gain=1.15, offset=0.05, mode="gain") for im in test_imgs]
        ),
    }

    summary = {"n_train": n_train, "n_test": n_test, "consistency": cons, "conditions": {}}

    print("\n=== DermaMNIST (224x224) Results: Grayscale SSIM vs c_floor (2-way ID) ===")
    header = f"{'Condition':42s} {'SSIM':>6s} {'dE00':>6s} {'HueErr':>7s} | " + " ".join(
        f"{ch:>7s}" for ch in CHANNELS
    )
    print(header)
    print("-" * len(header))

    for name, preds in conditions.items():
        mean_ssim = compute_mean_ssim(test_imgs, preds)
        # Perceptual Delta E00 & symmetric hue error on 32x32 linear-light squint grid
        gt_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in test_imgs])
        pr_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in preds])
        mean_de = float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, pr_lab)]))
        mean_hue = float(np.nanmean(hue_error(gt_lab[..., 1:], pr_lab[..., 1:])))

        rep = evaluate_families(
            test_imgs,
            preds,
            floor_masks=floor_masks,
            mean_masks=floor.mean_masks_,
            grid_size=32,
            squint=0.02,
            n_boot=1000,
            seed=0,
        )
        tw_vals = [rep["channels"][ch]["model"]["two_way"] for ch in CHANNELS]
        print(
            f"{name:42s} {mean_ssim:6.3f} {mean_de:6.2f} {mean_hue:6.1f}° | "
            + " ".join(f"{v:7.3f}" for v in tw_vals)
        )
        summary["conditions"][name] = {
            "grayscale_ssim": mean_ssim,
            "mean_delta_e00": mean_de,
            "mean_hue_error_deg": mean_hue,
            "channels": {
                ch: {
                    "model_two_way": rep["channels"][ch]["model"]["two_way"],
                    "floor_two_way": rep["channels"][ch]["floor"]["two_way"],
                    "mean_mask_two_way": rep["channels"][ch]["mean_mask"]["two_way"],
                    "model_matched_iou": rep["channels"][ch]["model"]["matched_iou_mean"],
                    "floor_matched_iou": rep["channels"][ch]["floor"]["matched_iou_mean"],
                    "adv_two_way": rep["channels"][ch]["advantage_over_floor"]["two_way"],
                }
                for ch in CHANNELS
            },
        }

    # Print floor row for reference
    first_cond = next(iter(summary["conditions"].values()))
    floor_tw = [first_cond["channels"][ch]["floor_two_way"] for ch in CHANNELS]
    print(
        f"{'Diagnostic SemanticFloor (labels only)':42s} {'—':>6s} {'—':>6s} {'—':>7s} | "
        + " ".join(f"{v:7.3f}" for v in floor_tw)
    )

    # 4. Save diagnostic figure for a melanoma (class 4) or vascular lesion (class 6)
    mel_candidates = np.flatnonzero(test_labels == 4)
    pick_i = int(mel_candidates[0]) if len(mel_candidates) else 0
    pick_cls = class_names[int(test_labels[pick_i])]
    fig_path = OUT_DIR / "dermamnist_cfloor_diagnostic.png"
    fig = plot_family_comparison(
        [
            test_imgs[pick_i],
            conditions["class_chroma (L* exact, class-mean a*b*)"][pick_i],
            conditions["blurred_truth (box_blur k=9)"][pick_i],
            conditions["retoned_truth (gain=1.15, +0.05)"][pick_i],
        ],
        [
            f"Original\n({pick_cls})",
            "Class-prior chroma\n(SSIM~1.0)",
            "Blurred truth\n(box k=9)",
            "Retoned truth\n(+15% / +0.05)",
        ],
        grid_size=32,
        squint=0.02,
        save_path=fig_path,
    )
    plt.close(fig)

    json_path = OUT_DIR / "dermamnist_cfloor_results.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved figure  -> {fig_path}")
    print(f"Saved results -> {json_path}")


if __name__ == "__main__":
    main()
