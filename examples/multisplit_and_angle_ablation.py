#!/usr/bin/env python3
"""Reproducible 5-split stability benchmark and train-derived PC2 warm_angle evaluation.

Runs 5 independent 500/150 train/test splits (seed=0..4) on PathMNIST and DermaMNIST
using v0.3.0's 5-fold cross-validated dual-form LuminanceFloor against local TAESD.

For PathMNIST, computes the CIELAB a*-b* second principal axis (PC2, orthogonal to
luminance-coupled stain density PC1) strictly on each split's training images before
evaluating warm_angle=PC2 on the unseen test split (zero test-set selection).

Usage
-----
    .venv/bin/python examples/multisplit_and_angle_ablation.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import AutoencoderTiny
from PIL import Image
from scipy.ndimage import zoom
from skimage.color import lab2rgb
from skimage.metrics import structural_similarity as ssim

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import c_floor
from c_floor import LuminanceFloor, delta_e, evaluate_families, hue_error, to_lab

DATA_DIR = REPO_ROOT / "examples" / "data"
OUT_PATH = REPO_ROOT / "examples" / "outputs" / "multisplit_v03_results.json"
TAESD_DIR = DATA_DIR / "taesd"


def load_split(parquet_path: Path, n_train: int = 500, n_test: int = 150, size: int = 128, seed: int = 0):
    table = pq.read_table(parquet_path)
    rng = np.random.default_rng(seed)
    pick = rng.choice(table.num_rows, size=n_train + n_test, replace=False)
    sub = table.take(pick.tolist())
    imgs = np.stack([
        np.asarray(
            Image.open(io.BytesIO(e["bytes"])).convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
            dtype=np.float64,
        ) / 255.0
        for e in sub.column("image").to_pylist()
    ])
    return imgs[:n_train], imgs[n_train:]


def reconstruct_taesd(taesd: AutoencoderTiny, imgs: np.ndarray, batch_size: int = 32) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch_size):
            x = torch.from_numpy(imgs[i : i + batch_size]).permute(0, 3, 1, 2).float()
            batch = x * 2.0 - 1.0
            rec = taesd.decode(taesd.encode(batch).latents).sample
            rec = ((rec + 1.0) * 0.5).clamp(0.0, 1.0)
            outs.append(rec.permute(0, 2, 3, 1).cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0)


def fit_train_ab_pca(train_imgs: np.ndarray) -> tuple[float, float, float]:
    """Compute PC1/PC2 angles (degrees in [0, 180)) and PC1 variance share strictly on train pixels."""
    ab = np.concatenate([to_lab(im)[..., 1:].reshape(-1, 2) for im in train_imgs], axis=0)
    ab_c = ab - ab.mean(axis=0, keepdims=True)
    cov = (ab_c.T @ ab_c) / max(len(ab_c) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending order: index 1 is PC1, index 0 is PC2
    v1, v2 = eigvecs[:, 1], eigvecs[:, 0]
    pc1_deg = float(np.degrees(np.arctan2(v1[1], v1[0])) % 180.0)
    pc2_deg = float(np.degrees(np.arctan2(v2[1], v2[0])) % 180.0)
    pc1_share = float(eigvals[1] / max(eigvals.sum(), 1e-12))
    return pc1_deg, pc2_deg, pc1_share


def match_luminance(gt_imgs: np.ndarray, chroma_imgs: np.ndarray) -> np.ndarray:
    out = np.empty_like(gt_imgs)
    for i in range(len(gt_imgs)):
        L = to_lab(gt_imgs[i])[..., 0]
        ab = to_lab(chroma_imgs[i])[..., 1:]
        out[i] = np.clip(lab2rgb(np.dstack([L, ab])), 0.0, 1.0)
    return out


def floor_fullres_rgb(gt_imgs: np.ndarray, pred_lab_grid: np.ndarray) -> np.ndarray:
    H, W = gt_imgs.shape[1], gt_imgs.shape[2]
    g = pred_lab_grid.shape[1]
    sh, sw = H / g, W / g
    out = np.empty_like(gt_imgs)
    for i in range(len(gt_imgs)):
        L = to_lab(gt_imgs[i])[..., 0]
        a_up = zoom(pred_lab_grid[i, :, :, 1], (sh, sw), order=1)
        b_up = zoom(pred_lab_grid[i, :, :, 2], (sh, sw), order=1)
        out[i] = np.clip(lab2rgb(np.dstack([L, a_up, b_up])), 0.0, 1.0)
    return out


def run_dataset(taesd: AutoencoderTiny, name: str, parquet_path: Path, n_splits: int = 5) -> dict[str, object]:
    print(f"\n=== {name} ({n_splits} splits, 500/150) ===", flush=True)
    rows = []
    for seed in range(n_splits):
        train_imgs, test_imgs = load_split(parquet_path, n_train=500, n_test=150, size=128, seed=seed)
        pc1_deg, pc2_deg, pc1_share = fit_train_ab_pca(train_imgs)

        t0 = time.time()
        lf = LuminanceFloor(grid_size=32, squint=0.02, cv=5, seed=seed).fit(train_imgs)
        fit_sec = time.time() - t0

        taesd_raw = reconstruct_taesd(taesd, test_imgs)
        taesd_matched = match_luminance(test_imgs, taesd_raw)
        pred_lab = lf.predict_lab_grid(test_imgs)
        floor_rgb = floor_fullres_rgb(test_imgs, pred_lab)

        ssim_floor = float(np.mean([ssim(test_imgs[i], floor_rgb[i], channel_axis=2, data_range=1.0) for i in range(len(test_imgs))]))
        ssim_taesd = float(np.mean([ssim(test_imgs[i], taesd_matched[i], channel_axis=2, data_range=1.0) for i in range(len(test_imgs))]))

        # Match biomedical_luminance_floor.py: evaluate ΔE00 and hue_error on 32x32 linear-light squint grids
        gt_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in test_imgs])
        fl_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in floor_rgb])
        tm_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in taesd_matched])
        de_floor = float(np.mean([float(delta_e(a, b).mean()) for a, b in zip(gt_lab, fl_lab)]))
        de_taesd = float(np.mean([float(delta_e(a, b).mean()) for a, b in zip(gt_lab, tm_lab)]))
        hue_floor = float(np.nanmean(hue_error(gt_lab[..., 1:], fl_lab[..., 1:])))
        hue_taesd = float(np.nanmean(hue_error(gt_lab[..., 1:], tm_lab[..., 1:])))

        # Extract LuminanceFloor masks through the exact same squint+Otsu+vote pipeline as gt and TAESD
        floor_masks = c_floor.extract_family_masks(floor_rgb, grid_size=32, squint=0.02)["masks"]
        rep = evaluate_families(test_imgs, taesd_raw, floor_masks=floor_masks, n_boot=200)
        rep_mg = evaluate_families(test_imgs, taesd_raw, floor_masks=floor_masks, channels=["warm"], min_gap=3.0, n_boot=200)

        # Train-derived PC2 warm_angle (zero test peeking, same mask-extraction pipeline)
        floor_masks_pc2 = c_floor.extract_family_masks(
            floor_rgb, grid_size=32, squint=0.02, channels=["warm"], warm_angle=pc2_deg
        )["masks"]
        rep_pc2 = evaluate_families(
            test_imgs, taesd_raw, floor_masks=floor_masks_pc2, channels=["warm"], warm_angle=pc2_deg, n_boot=200
        )

        row = {
            "seed": seed,
            "fit_sec": round(fit_sec, 2),
            "train_pc1_deg": round(pc1_deg, 1),
            "train_pc2_deg": round(pc2_deg, 1),
            "train_pc1_var": round(pc1_share * 100.0, 1),
            "ssim_floor": ssim_floor,
            "ssim_taesd": ssim_taesd,
            "de_floor": de_floor,
            "de_taesd": de_taesd,
            "hue_floor": hue_floor,
            "hue_taesd": hue_taesd,
            "diff_a": rep["channels"]["a"]["advantage_over_floor"]["two_way"]["diff"],
            "diff_b": rep["channels"]["b"]["advantage_over_floor"]["two_way"]["diff"],
            "diff_warm": rep["channels"]["warm"]["advantage_over_floor"]["two_way"]["diff"],
            "diff_warm_mg3": rep_mg["channels"]["warm"]["advantage_over_floor"]["two_way"]["diff"],
            "diff_chroma": rep["channels"]["chroma"]["advantage_over_floor"]["two_way"]["diff"],
            "pc2_taesd": rep_pc2["channels"]["warm"]["model"]["two_way"],
            "pc2_floor": rep_pc2["channels"]["warm"]["floor"]["two_way"],
            "diff_warm_pc2": rep_pc2["channels"]["warm"]["advantage_over_floor"]["two_way"]["diff"],
            "pc2_gt_gap_median": rep_pc2["channels"]["warm"]["gt_gap_median"],
        }
        rows.append(row)
        print(
            f"  seed={seed} fit={fit_sec:.1f}s PC2={pc2_deg:.1f}° (PC1 var={pc1_share*100:.1f}%) "
            f"| SSIM {ssim_floor:.3f}/{ssim_taesd:.3f} | warm75={row['diff_warm']:+.3f} "
            f"| warmPC2={row['diff_warm_pc2']:+.3f} ({row['pc2_taesd']:.3f} vs {row['pc2_floor']:.3f})",
            flush=True,
        )

    summary = {}
    for k in rows[0]:
        if k == "seed":
            continue
        vals = [r[k] for r in rows]
        summary[k] = [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]
    print(
        f"  MEAN±SD ({name}): PC2={summary['train_pc2_deg'][0]:.1f}±{summary['train_pc2_deg'][1]:.1f}° "
        f"| warm75={summary['diff_warm'][0]:+.3f}±{summary['diff_warm'][1]:.3f} "
        f"| warmPC2={summary['diff_warm_pc2'][0]:+.3f}±{summary['diff_warm_pc2'][1]:.3f} "
        f"({summary['pc2_taesd'][0]:.3f} vs {summary['pc2_floor'][0]:.3f})",
        flush=True,
    )
    return {"splits": rows, "summary_mean_sd": summary}


def main() -> None:
    taesd = AutoencoderTiny.from_pretrained(TAESD_DIR)
    taesd.eval()
    out = {
        "PathMNIST": run_dataset(taesd, "PathMNIST", DATA_DIR / "pathmnist_224_val.parquet", n_splits=5),
        "DermaMNIST": run_dataset(taesd, "DermaMNIST", DATA_DIR / "dermamnist_224_val.parquet", n_splits=5),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
