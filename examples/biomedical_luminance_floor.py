#!/usr/bin/env python3
"""Joint biomedical benchmark: DermaMNIST (dermoscopy) + PathMNIST (H&E histopathology).

Compares pretrained Stable Diffusion Tiny VAE (TAESD) against two c_floor
baselines on both clinical RGB modalities:
  - SemanticFloor (diagnosis / tissue-class labels only)
  - LuminanceFloor (grayscale L* structure & texture only — zero chroma access)

Reports Grayscale SSIM, RGB SSIM, CIEDE2000 (dE00), rotation-invariant Hue Error,
5-axis two-way identification, and chromatic split-gap retention, and saves a
combined visual showcase figure for README / docs.

Usage:
    .venv/bin/python examples/biomedical_luminance_floor.py
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import AutoencoderTiny
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize

import c_floor
from c_floor import (
    CHANNELS,
    LuminanceFloor,
    SemanticFloor,
    all_families,
    centroid,
    delta_e,
    evaluate_families,
    hue_error,
    luma,
    to_common,
    to_lab,
    two_colour,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DOCS_ASSETS = ROOT / "docs" / "assets"
TAESD_DIR = DATA_DIR / "taesd"

DERMA_PARQUET = DATA_DIR / "dermamnist_224_val.parquet"
PATH_PARQUET = DATA_DIR / "pathmnist_224_val.parquet"

DERMA_LABELS = {
    0: "actinic keratoses",
    1: "basal cell carcinoma",
    2: "benign keratosis",
    3: "dermatofibroma",
    4: "melanoma",
    5: "melanocytic nevi",
    6: "vascular lesions",
}

PATH_LABELS = {
    0: "adipose",
    1: "background",
    2: "debris",
    3: "lymphocytes",
    4: "mucus",
    5: "smooth muscle",
    6: "normal colon mucosa",
    7: "cancer-associated stroma",
    8: "colorectal adenocarcinoma",
}


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels).ravel().astype(int)
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def load_parquet_subset(
    path: Path, n_total: int = 650, img_size: int = 128, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    total_rows = table.num_rows
    rng = np.random.default_rng(seed)
    pick = rng.choice(total_rows, size=min(n_total, total_rows), replace=False)
    sub = table.take(pick.tolist())

    raw_lbl = sub.column("label").to_pylist()
    labels = np.array([int(x[0]) if isinstance(x, list) else int(x) for x in raw_lbl], dtype=int)
    imgs = [
        np.asarray(
            Image.open(io.BytesIO(entry["bytes"])).convert("RGB").resize(
                (img_size, img_size), Image.Resampling.LANCZOS
            ),
            dtype=np.float64,
        )
        / 255.0
        for entry in sub.column("image").to_pylist()
    ]
    return np.stack(imgs), labels


@torch.no_grad()
def run_taesd(imgs: np.ndarray, batch_size: int = 16) -> np.ndarray:
    src = str(TAESD_DIR) if TAESD_DIR.exists() else "madebyollin/taesd"
    vae = AutoencoderTiny.from_pretrained(src, torch_dtype=torch.float32)
    vae.eval()
    x = torch.from_numpy(imgs.transpose(0, 3, 1, 2).astype(np.float32))
    outs = []
    t0 = time.time()
    for i in range(0, len(x), batch_size):
        batch = x[i : i + batch_size] * 2.0 - 1.0
        rec = vae.decode(vae.encode(batch).latents).sample
        rec = ((rec + 1.0) * 0.5).clamp(0.0, 1.0).numpy()
        outs.append(rec.transpose(0, 2, 3, 1))
    print(f"    [TAESD] {len(x)} images in {time.time()-t0:.1f}s", flush=True)
    return np.concatenate(outs, axis=0).astype(np.float64)


def upscale_grid_rgb(rgb_grids: np.ndarray, size: int = 128) -> np.ndarray:
    """Upsample (N, 32, 32, 3) LuminanceFloor RGB grids to (N, size, size, 3) for SSIM/viz."""
    return np.stack(
        [
            np.clip(resize(g, (size, size, 3), order=1, mode="reflect", preserve_range=True), 0.0, 1.0)
            for g in rgb_grids
        ]
    )


def evaluate_domain(
    name: str,
    parquet_path: Path,
    label_map: dict[int, str],
    showcase_class: int,
    n_train: int = 500,
    n_test: int = 150,
    grid_size: int = 32,
) -> tuple[dict, dict]:
    print(f"\n=== {name} ===", flush=True)
    all_imgs, all_labels = load_parquet_subset(parquet_path, n_total=n_train + n_test, img_size=128, seed=0)
    train_imgs, train_labels = all_imgs[:n_train], all_labels[:n_train]
    test_imgs, test_labels = all_imgs[n_train:], all_labels[n_train:]
    n_classes = len(label_map)
    X_train = one_hot(train_labels, n_classes)
    X_test = one_hot(test_labels, n_classes)

    t0 = time.time()
    sem_floor = SemanticFloor(grid_size=grid_size, squint=0.02, seed=0).fit(X_train, images=train_imgs)
    sem_masks = sem_floor.predict_masks(X_test)
    print(f"    [SemanticFloor] fitted on {n_train} images in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    lum_floor = LuminanceFloor(grid_size=grid_size, squint=0.02, seed=0).fit(train_imgs)
    lum_lab_grids = lum_floor.predict_lab_grid(test_imgs)
    lum_rgb_grids = lum_floor.predict_rgb_grid(test_imgs)
    lum_masks, lum_gaps = lum_floor.predict_masks_and_gaps(test_imgs)
    print(
        f"    [LuminanceFloor] fitted in {time.time()-t1:.1f}s "
        f"(held-out R2: a*={lum_floor.fit_a_['held_out_r2']:+.3f}, b*={lum_floor.fit_b_['held_out_r2']:+.3f})",
        flush=True,
    )

    taesd_preds = run_taesd(test_imgs)

    # Ground-truth and TAESD Lab at 32x32 linear-light squint grid
    gt_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in test_imgs])
    taesd_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in taesd_preds])

    # Reconstruct full-res LuminanceFloor RGB (exact patient L* + upsampled floor a*b*) for fair SSIM & viz
    from skimage.color import lab2rgb

    lum_full_rgb = np.empty_like(test_imgs)
    for i in range(len(test_imgs)):
        gt_full_lab = to_lab(test_imgs[i])
        ab_up = resize(
            lum_lab_grids[i, :, :, 1:],
            (test_imgs.shape[1], test_imgs.shape[2], 2),
            order=1,
            mode="reflect",
            preserve_range=True,
        )
        merged = np.concatenate([gt_full_lab[..., :1], ab_up], axis=-1)
        lum_full_rgb[i] = np.clip(lab2rgb(merged), 0.0, 1.0)

    # Evaluate LuminanceFloor Lab through the exact same squint_grid pipeline as gt and TAESD
    lum_lab_flat = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in lum_full_rgb])
    lum_masks_same_pipe = c_floor.extract_family_masks(
        lum_full_rgb, grid_size=grid_size, squint=0.02
    )["masks"]

    # Matched true-L* control: combine ground-truth L* with TAESD's predicted (a*, b*) chroma
    taesd_matched_L = np.empty_like(taesd_preds)
    for i in range(len(test_imgs)):
        gl = to_lab(test_imgs[i])
        pl = to_lab(taesd_preds[i])
        taesd_matched_L[i] = np.clip(
            lab2rgb(np.concatenate([gl[..., :1], pl[..., 1:]], axis=-1)), 0.0, 1.0
        )
    taesd_matched_lab = np.stack(
        [to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in taesd_matched_L]
    )

    def _psnr_and_r(preds_rgb):
        psnrs = [
            10.0 * np.log10(1.0 / max(float(np.mean((g - p) ** 2)), 1e-12))
            for g, p in zip(test_imgs, preds_rgb)
        ]
        corrs = [float(np.corrcoef(g.ravel(), p.ravel())[0, 1]) for g, p in zip(test_imgs, preds_rgb)]
        return float(np.mean(psnrs)), float(np.mean(corrs))

    def _scores(preds_rgb, preds_lab_flat, floor_masks_ref):
        ssim_gray = float(np.mean([ssim(luma(g), luma(p), data_range=1.0) for g, p in zip(test_imgs, preds_rgb)]))
        ssim_rgb = float(
            np.mean([ssim(g, p, data_range=1.0, channel_axis=-1) for g, p in zip(test_imgs, preds_rgb)])
        )
        psnr_db, pearson_r = _psnr_and_r(preds_rgb)
        mean_de = float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, preds_lab_flat)]))
        mean_hue = float(np.nanmean(hue_error(gt_lab[..., 1:], preds_lab_flat[..., 1:])))
        rep = evaluate_families(
            test_imgs,
            preds_rgb,
            floor_masks=floor_masks_ref,
            mean_masks=sem_floor.mean_masks_,
            grid_size=grid_size,
            squint=0.02,
            n_boot=2000,
            seed=0,
        )
        return {
            "ssim_gray": ssim_gray,
            "ssim_rgb": ssim_rgb,
            "psnr_db": psnr_db,
            "pearson_r": pearson_r,
            "delta_e00": mean_de,
            "hue_error_deg": mean_hue,
            "channels": {
                ch: {
                    "two_way": rep["channels"][ch]["model"]["two_way"],
                    "matched_iou": rep["channels"][ch]["model"]["matched_iou_mean"],
                    "floor_two_way": rep["channels"][ch]["floor"]["two_way"],
                    "adv_two_way": rep["channels"][ch]["advantage_over_floor"]["two_way"],
                }
                for ch in CHANNELS
            },
        }

    # Evaluate TAESD (raw + matched true L*) vs LuminanceFloor, and LuminanceFloor vs SemanticFloor
    taesd_vs_lum = _scores(taesd_preds, taesd_lab, lum_masks_same_pipe)
    taesd_matched_vs_lum = _scores(taesd_matched_L, taesd_matched_lab, lum_masks_same_pipe)
    lum_vs_sem = _scores(lum_full_rgb, lum_lab_flat, sem_masks)

    print(
        f"  {'Model / Floor':30s} {'SSIM-G':>6s} {'SSIM-C':>6s} {'PSNR':>6s} {'r':>5s} {'dE00':>6s} {'HueErr':>7s} | "
        + " ".join(f"{ch:>6s}" for ch in CHANNELS)
    )
    for label, sc in (
        ("TAESD (raw SD VAE)", taesd_vs_lum),
        ("TAESD (matched true L*)", taesd_matched_vs_lum),
        ("LuminanceFloor (L* only)", lum_vs_sem),
    ):
        tws = [sc["channels"][ch]["two_way"] for ch in CHANNELS]
        print(
            f"  {label:30s} {sc['ssim_gray']:6.3f} {sc['ssim_rgb']:6.3f} {sc['psnr_db']:6.1f} {sc['pearson_r']:5.3f} "
            f"{sc['delta_e00']:6.2f} {sc['hue_error_deg']:6.1f}° | "
            + " ".join(f"{v:6.3f}" for v in tws)
        )
    print("  TAESD - LuminanceFloor [95% CI, 2000 boot]:")
    for ch in CHANNELS:
        a = taesd_vs_lum["channels"][ch]["adv_two_way"]
        print(f"    {ch:6s}: {a['diff']:+.3f} [{a['ci_low']:+.3f}, {a['ci_high']:+.3f}]")
    sem_tws = [lum_vs_sem["channels"][ch]["floor_two_way"] for ch in CHANNELS]
    print(
        f"  {'SemanticFloor (labels only)':30s} {'—':>6s} {'—':>6s} {'—':>6s} {'—':>5s} {'—':>6s} {'—':>7s} | "
        + " ".join(f"{v:6.3f}" for v in sem_tws)
    )

    # Pick a high-chroma showcase sample from the target clinical class
    cand = np.flatnonzero(test_labels == showcase_class)
    if len(cand):
        # Choose candidate with strong redness/chroma contrast so visual difference is clear
        best_i = int(
            max(
                cand,
                key=lambda idx: all_families(test_imgs[idx], 0.02, ["a", "chroma"])["a"][2],
            )
        )
    else:
        best_i = 0

    showcase = {
        "domain": name,
        "class_name": label_map[int(test_labels[best_i])],
        "orig": test_imgs[best_i],
        "taesd": taesd_preds[best_i],
        "lum_floor": lum_full_rgb[best_i],
    }
    res = {
        "n_train": n_train,
        "n_test": len(test_imgs),
        "lum_floor_held_out_r2": {
            "a": float(lum_floor.fit_a_["held_out_r2"]),
            "b": float(lum_floor.fit_b_["held_out_r2"]),
        },
        "taesd_vs_luminance_floor": taesd_vs_lum,
        "taesd_matched_L_vs_luminance_floor": taesd_matched_vs_lum,
        "luminance_floor_vs_semantic_floor": lum_vs_sem,
    }
    return res, showcase


def build_combined_showcase(showcases: list[dict], save_path: Path) -> None:
    """Create a compact 6-row x 5-col README figure (3 rows DermaMNIST + 3 rows PathMNIST)."""
    cols = ["L", "warm", "a", "chroma"]
    n_rows = len(showcases) * 3
    n_cols = len(cols) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.25 * n_cols, 2.05 * n_rows))

    for block_idx, sc in enumerate(showcases):
        panels = [
            (f"{sc['domain']}\nOriginal ({sc['class_name']})", sc["orig"]),
            ("TAESD\n(pretrained SD VAE)", sc["taesd"]),
            ("LuminanceFloor\n(grayscale L* only)", sc["lum_floor"]),
        ]
        ref_small = {}
        for local_r, (label, img) in enumerate(panels):
            r = block_idx * 3 + local_r
            fam = all_families(img, squint=0.02, channels=cols)
            ax0 = axes[r, 0]
            ax0.imshow(img)
            ax0.set_ylabel(label, fontsize=8)
            ax0.set_xticks([])
            ax0.set_yticks([])
            if r == 0:
                ax0.set_title("RGB image", fontsize=9)

            for c, ch in enumerate(cols, start=1):
                mask, _, gap, _ = fam[ch]
                small = to_common(mask, grid_size=32)
                cx, cy = centroid(mask)
                if local_r == 0:
                    ref_small[ch] = small
                    title = f"{ch} ({CHANNELS[ch]})\ngap={gap:.1f}" if r == 0 else f"gap={gap:.1f}"
                else:
                    inter = int((ref_small[ch] & small).sum())
                    union = int((ref_small[ch] | small).sum())
                    iou = inter / max(union, 1)
                    title = f"IoU={iou:.2f}  gap={gap:.1f}"
                ax = axes[r, c]
                ax.imshow(two_colour(img, mask, channel=ch))
                x_px = cx * (mask.shape[1] - 1)
                y_px = cy * (mask.shape[0] - 1)
                ax.plot(x_px, y_px, "+", color="white", ms=10, mew=1.8)
                ax.plot(x_px, y_px, "+", color="black", ms=7, mew=0.9)
                ax.set_title(title, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    derma_res, derma_sc = evaluate_domain(
        "DermaMNIST (Dermoscopy)", DERMA_PARQUET, DERMA_LABELS, showcase_class=4
    )
    path_res, path_sc = evaluate_domain(
        "PathMNIST (H&E Histopathology)", PATH_PARQUET, PATH_LABELS, showcase_class=8
    )

    fig_path = DOCS_ASSETS / "biomedical_cfloor_showcase.png"
    build_combined_showcase([derma_sc, path_sc], fig_path)

    out_json = OUT_DIR / "biomedical_luminance_floor_results.json"
    out_json.write_text(json.dumps({"dermamnist": derma_res, "pathmnist": path_res}, indent=2))
    print(f"\nSaved combined showcase -> {fig_path}")
    print(f"Saved JSON results      -> {out_json}")


if __name__ == "__main__":
    main()
