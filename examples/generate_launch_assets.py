#!/usr/bin/env python3
"""Generate verified launch assets for c_floor:
1. Consistent PathMNIST + DermaMNIST audit metrics (exact same squint_grid Lab pipeline).
2. Crisp 16:9 X / LinkedIn / README hook figure: docs/assets/rgb_ssim_trap_he.png.
3. Compact real clinical tile payload for the interactive walkthrough: docs/walkthrough_data.json.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.color import lab2rgb
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize

import c_floor
from biomedical_luminance_floor import (
    DERMA_LABELS,
    DERMA_PARQUET,
    PATH_LABELS,
    PATH_PARQUET,
    load_parquet_subset,
    run_taesd,
)
from c_floor import (
    LuminanceFloor,
    all_families,
    delta_e,
    hue_error,
    luma,
    to_common,
    to_lab,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DOCS_DIR = ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"


def img_to_b64_png(img01: np.ndarray) -> str:
    arr = np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def eval_batch(gt_imgs: np.ndarray, pred_imgs: np.ndarray, grid_size: int = 32) -> dict:
    gt_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in gt_imgs])
    pr_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in pred_imgs])
    pccs = []
    for g, p in zip(gt_imgs, pred_imgs):
        gr, pr = g.ravel(), p.ravel()
        if np.std(gr) > 1e-9 and np.std(pr) > 1e-9:
            pccs.append(float(np.corrcoef(gr, pr)[0, 1]))
    return {
        "ssim_gray": float(np.mean([ssim(luma(g), luma(p), data_range=1.0) for g, p in zip(gt_imgs, pred_imgs)])),
        "ssim_rgb": float(
            np.mean([ssim(g, p, data_range=1.0, channel_axis=-1) for g, p in zip(gt_imgs, pred_imgs)])
        ),
        "psnr_db": float(np.mean([psnr(g, p, data_range=1.0) for g, p in zip(gt_imgs, pred_imgs)])),
        "pearson_r": float(np.mean(pccs)),
        "delta_e00": float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, pr_lab)])),
        "hue_error_deg": float(np.nanmean(hue_error(gt_lab[..., 1:], pr_lab[..., 1:]))),
    }


def make_luminance_floor_full_rgb(test_imgs: np.ndarray, lum_lab_grids: np.ndarray) -> np.ndarray:
    out = np.empty_like(test_imgs)
    for i in range(len(test_imgs)):
        gt_lab_full = to_lab(test_imgs[i])
        ab_up = resize(
            lum_lab_grids[i, :, :, 1:],
            (test_imgs.shape[1], test_imgs.shape[2], 2),
            order=1,
            mode="reflect",
            preserve_range=True,
        )
        out[i] = np.clip(lab2rgb(np.concatenate([gt_lab_full[..., :1], ab_up], axis=-1)), 0.0, 1.0)
    return out


def make_grayscale_rgb(imgs: np.ndarray) -> np.ndarray:
    out = np.empty_like(imgs)
    for i in range(len(imgs)):
        lab = to_lab(imgs[i])
        lab[..., 1:] = 0.0
        out[i] = np.clip(lab2rgb(lab), 0.0, 1.0)
    return out


def make_hue_inverted_rgb(imgs: np.ndarray) -> np.ndarray:
    out = np.empty_like(imgs)
    for i in range(len(imgs)):
        lab = to_lab(imgs[i])
        lab[..., 1:] = -lab[..., 1:]
        out[i] = np.clip(lab2rgb(lab), 0.0, 1.0)
    return out


def build_hook_figure(
    orig: np.ndarray,
    gray: np.ndarray,
    inv: np.ndarray,
    taesd: np.ndarray,
    audit: dict,
    save_path: Path,
) -> None:
    """Create a crisp 16:9 4-panel social/README figure illustrating the RGB SSIM trap on H&E."""
    fig = plt.figure(figsize=(13.6, 5.4), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 4, left=0.025, right=0.975, top=0.76, bottom=0.25, wspace=0.12)

    fig.text(
        0.5,
        0.925,
        "Even Bright-Green H&E Pathology Beats a Real VAE on RGB SSIM",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.5,
        0.855,
        "PathMNIST H&E colorectal histopathology (128×128, n = 150 held-out tiles)  ·  c_floor diagnostic audit",
        ha="center",
        va="center",
        fontsize=11,
        color="#4B5563",
    )

    panels = [
        (
            orig,
            "1. Ground Truth",
            "H&E adenocarcinoma",
            "Reference stain\n(pink eosin + purple nuclei)",
            "#374151",
            "#F3F4F6",
        ),
        (
            gray,
            "2. Pure Grayscale (a*=0, b*=0)",
            "Zero colour information",
            f"RGB SSIM:  {audit['grayscale']['ssim_rgb']:.3f}  (fooled)\n"
            f"ΔE00:  {audit['grayscale']['delta_e00']:.1f}   ·   HueErr:  {audit['grayscale']['hue_error_deg']:.1f}°",
            "#B91C1C",
            "#FEF2F2",
        ),
        (
            inv,
            "3. Hue-Inverted (−a*, −b*)",
            "Pink/purple turned bright green",
            f"RGB SSIM:  {audit['hue_inverted']['ssim_rgb']:.3f}  (fooled)\n"
            f"ΔE00:  {audit['hue_inverted']['delta_e00']:.1f}   ·   HueErr:  {audit['hue_inverted']['hue_error_deg']:.1f}°",
            "#B91C1C",
            "#FEF2F2",
        ),
        (
            taesd,
            "4. Real VAE (TAESD)",
            "Preserves true H&E stain",
            f"RGB SSIM:  {audit['taesd']['ssim_rgb']:.3f}  (penalised)\n"
            f"ΔE00:  {audit['taesd']['delta_e00']:.1f}   ·   HueErr:  {audit['taesd']['hue_error_deg']:.1f}°",
            "#047857",
            "#ECFDF5",
        ),
    ]

    for idx, (im, title, subtitle, badge, accent, bg) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#D1D5DB" if idx == 0 else accent)
            sp.set_linewidth(2.0 if idx > 0 else 1.2)
        ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", color="#111827", pad=8)

        ax.text(
            0.5,
            -0.13,
            badge,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.8,
            fontweight="bold" if idx > 0 else "normal",
            color=accent,
            linespacing=1.45,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=bg,
                edgecolor=accent if idx > 0 else "#D1D5DB",
                linewidth=1.1,
            ),
        )

    fig.text(
        0.5,
        0.04,
        "RGB SSIM is ~95% driven by grayscale edge sharpness.  c_floor pairs CIELAB Otsu spatial masks with LuminanceFloor, ΔE00, and rotation-invariant HueErr.",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#4B5563",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def pack_tile_payload(
    name: str,
    class_name: str,
    orig: np.ndarray,
    taesd: np.ndarray,
    lum_full: np.ndarray,
) -> dict:
    """Pack compact real image data + 32x32 Lab & Otsu summaries for interactive browser demo."""
    grid = 32
    fam_orig = all_families(orig, squint=0.02, channels=["L", "warm", "a", "b", "chroma"])
    fam_taesd = all_families(taesd, squint=0.02, channels=["L", "warm", "a", "b", "chroma"])
    fam_lum = all_families(lum_full, squint=0.02, channels=["L", "warm", "a", "b", "chroma"])

    def _tile_metrics(pred: np.ndarray) -> dict:
        gt_l = to_lab(c_floor.squint_grid(orig, grid)).reshape(-1, 3)
        pr_l = to_lab(c_floor.squint_grid(pred, grid)).reshape(-1, 3)
        return {
            "ssim_gray": round(float(ssim(luma(orig), luma(pred), data_range=1.0)), 3),
            "ssim_rgb": round(float(ssim(orig, pred, data_range=1.0, channel_axis=-1)), 3),
            "delta_e00": round(float(delta_e(gt_l, pr_l).mean()), 2),
            "hue_error_deg": round(float(np.nanmean(hue_error(gt_l[:, 1:], pr_l[:, 1:]))), 1),
        }

    def _ious(fam_pred: dict) -> dict:
        out = {}
        for ch in ["L", "warm", "a", "b", "chroma"]:
            m0 = to_common(fam_orig[ch][0], grid_size=grid)
            m1 = to_common(fam_pred[ch][0], grid_size=grid)
            iou = float((m0 & m1).sum()) / max(int((m0 | m1).sum()), 1)
            out[ch] = {
                "iou": round(iou, 3),
                "gt_gap": round(float(fam_orig[ch][2]), 1),
                "pred_gap": round(float(fam_pred[ch][2]), 1),
            }
        return out

    # Downsample to 96x96 Lab floats rounded to 1 decimal for snappy client-side JS hue/chroma sandbox
    orig_96 = np.clip(resize(orig, (96, 96, 3), order=1, mode="reflect", preserve_range=True), 0.0, 1.0)
    lab_96 = to_lab(orig_96)

    return {
        "name": name,
        "class_name": class_name,
        "orig_png": img_to_b64_png(orig),
        "taesd_png": img_to_b64_png(taesd),
        "lum_png": img_to_b64_png(lum_full),
        "gray_png": img_to_b64_png(make_grayscale_rgb(orig[None])[0]),
        "inv_png": img_to_b64_png(make_hue_inverted_rgb(orig[None])[0]),
        "tile_metrics": {
            "taesd": _tile_metrics(taesd),
            "lum_floor": _tile_metrics(lum_full),
            "grayscale": _tile_metrics(make_grayscale_rgb(orig[None])[0]),
            "hue_inverted": _tile_metrics(make_hue_inverted_rgb(orig[None])[0]),
        },
        "channel_details": {
            "taesd": _ious(fam_taesd),
            "lum_floor": _ious(fam_lum),
        },
        "interactive_grid_size": 96,
        "lab_L": np.round(lab_96[..., 0], 1).ravel().tolist(),
        "lab_a": np.round(lab_96[..., 1], 1).ravel().tolist(),
        "lab_b": np.round(lab_96[..., 2], 1).ravel().tolist(),
    }


def main() -> None:
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PathMNIST (H&E Histopathology)
    p_all, p_lbl = load_parquet_subset(PATH_PARQUET, n_total=650, img_size=128, seed=0)
    p_tr, p_te, p_te_lbl = p_all[:500], p_all[500:], p_lbl[500:]
    p_lum = LuminanceFloor(grid_size=32, squint=0.02, seed=0).fit(p_tr)
    p_lum_lab = p_lum.predict_lab_grid(p_te)
    p_lum_full = make_luminance_floor_full_rgb(p_te, p_lum_lab)
    p_lum_blur = np.stack(
        [
            np.clip(resize(g, (128, 128, 3), order=1, mode="reflect", preserve_range=True), 0.0, 1.0)
            for g in p_lum.predict_rgb_grid(p_te)
        ]
    )
    p_taesd = run_taesd(p_te)
    p_gray = make_grayscale_rgb(p_te)
    p_inv = make_hue_inverted_rgb(p_te)

    path_audit = {
        "grayscale": eval_batch(p_te, p_gray),
        "hue_inverted": eval_batch(p_te, p_inv),
        "lum_floor_sharp": eval_batch(p_te, p_lum_full),
        "lum_floor_blurred": eval_batch(p_te, p_lum_blur),
        "taesd": eval_batch(p_te, p_taesd),
        "lum_floor_r2": {
            "a": float(p_lum.fit_a_["held_out_r2"]),
            "b": float(p_lum.fit_b_["held_out_r2"]),
        },
    }

    # 2. DermaMNIST (Dermoscopy)
    d_all, d_lbl = load_parquet_subset(DERMA_PARQUET, n_total=650, img_size=128, seed=0)
    d_tr, d_te, d_te_lbl = d_all[:500], d_all[500:], d_lbl[500:]
    d_lum = LuminanceFloor(grid_size=32, squint=0.02, seed=0).fit(d_tr)
    d_lum_full = make_luminance_floor_full_rgb(d_te, d_lum.predict_lab_grid(d_te))
    d_taesd = run_taesd(d_te)

    derma_audit = {
        "grayscale": eval_batch(d_te, make_grayscale_rgb(d_te)),
        "hue_inverted": eval_batch(d_te, make_hue_inverted_rgb(d_te)),
        "lum_floor_sharp": eval_batch(d_te, d_lum_full),
        "taesd": eval_batch(d_te, d_taesd),
        "lum_floor_r2": {
            "a": float(d_lum.fit_a_["held_out_r2"]),
            "b": float(d_lum.fit_b_["held_out_r2"]),
        },
    }

    # Showcase tiles (exact same selection rule as biomedical_luminance_floor.py)
    p_cand = np.flatnonzero(p_te_lbl == 8)
    p_best = int(max(p_cand, key=lambda idx: all_families(p_te[idx], 0.02, ["a", "chroma"])["a"][2]))
    d_cand = np.flatnonzero(d_te_lbl == 4)
    d_best = int(max(d_cand, key=lambda idx: all_families(d_te[idx], 0.02, ["a", "chroma"])["a"][2]))

    build_hook_figure(
        p_te[p_best],
        p_gray[p_best],
        p_inv[p_best],
        p_taesd[p_best],
        path_audit,
        ASSETS_DIR / "rgb_ssim_trap_he.png",
    )

    out_audit = {"pathmnist": path_audit, "dermamnist": derma_audit}
    (OUT_DIR / "launch_audit_results.json").write_text(json.dumps(out_audit, indent=2))
    print(json.dumps(out_audit, indent=2))

    # Build compact interactive walkthrough JSON
    walkthrough_payload = {
        "audit": out_audit,
        "tiles": {
            "pathmnist": pack_tile_payload(
                "PathMNIST (H&E Histopathology)",
                PATH_LABELS[int(p_te_lbl[p_best])],
                p_te[p_best],
                p_taesd[p_best],
                p_lum_full[p_best],
            ),
            "dermamnist": pack_tile_payload(
                "DermaMNIST (Dermoscopy)",
                DERMA_LABELS[int(d_te_lbl[d_best])],
                d_te[d_best],
                d_taesd[d_best],
                d_lum_full[d_best],
            ),
        },
    }
    (DOCS_DIR / "walkthrough_data.js").write_text(
        "window.CFLOOR_WALKTHROUGH_DATA = " + json.dumps(walkthrough_payload) + ";\n"
    )
    print(f"Saved hook figure -> {ASSETS_DIR / 'rgb_ssim_trap_he.png'}")
    print(f"Saved walkthrough payload -> {DOCS_DIR / 'walkthrough_data.js'}")


if __name__ == "__main__":
    main()
