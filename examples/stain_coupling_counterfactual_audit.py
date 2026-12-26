#!/usr/bin/env python3
"""Controlled Counterfactual Audit of H&E Colour–Morphology Coupling + Layer-by-Layer Depth Curves.

Extends c_floor's confound-control framework to separate WHY uniform `MeanTint`
hurts H&E pathology foundation models below `Grayscale` (while natural DINOv2 does not):

  6 Full-Resolution (224x224, exact matched L*, zero 32x32 blur) Counterfactuals:
    1. Orig               : unmodified clinical H&E
    2. Grayscale          : exact L*, a* = b* = 0 (triggers SSL RandomGrayscale invariance)
    3. MeanTint           : exact L*, uniform train mean (a*, b*) everywhere (incl. white glass/adipose)
    4. EosinOnly_from_L   : zero test colour; white background preserved, all tissue OD painted with real train Eosin vector
    5. SyntheticHE_from_L : zero test colour; smooth 1-D empirical E[a*, b* | L*] learned on train H&E
                            (white background -> pink eosin stroma -> purple haematoxylin nuclei)
    6. Macenko_SwappedHE  : real H&E stain palette & crisp white background, H and E stain vectors SWAPPED
                            (eosin-pink nuclei, haematoxylin-purple stroma — biologically inverted coupling)

Evaluated across 4 12-block ViT models (3 independent pathology FMs + 1 size-matched natural control):
  - owkin/phikon (ViT-B/16, iBOT, Pathology)
  - kaiko        (ViT-B/16, DINOv2, Pathology)
  - lunit        (ViT-S/16, DINO, Pathology)
  - dinov2-base  (ViT-B/14, DINOv2, Natural images)

Outputs:
  - Visual inspection strip (`docs/assets/stain_coupling_strip.png`)
  - 2-panel summary figure (`docs/assets/fig_stain_coupling_layers.png`):
      Panel A: Probe balanced accuracy across all 6 stain-physics counterfactuals
      Panel B: Layer-by-layer CLS cosine similarity to Orig across transformer blocks 1..12
  - Full JSON results (`examples/data/stain_coupling_results.json`)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CACHE_DEFAULT = "/Users/nina/.gemini/antigravity/brain/6aa62a1b-625f-4f61-8aa0-1b4596b39891/scratch/hf_cache"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", CACHE_DEFAULT)
os.environ.setdefault("HF_HUB_CACHE", CACHE_DEFAULT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from c_floor.color import to_lab
from colour_reliance_audit import PATH_CLASSES, lab_to_uint8, load_parquet_images, stratified_split
from foundation_model_meantint_audit import bal_acc_mc, boot_mc_diff, fit_multiclass_l2_logreg

PATH_PARQUET = REPO_ROOT / "examples" / "data" / "pathmnist_224_val.parquet"
OUT_STRIP = REPO_ROOT / "docs" / "assets" / "stain_coupling_strip.png"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig_stain_coupling_layers.png"
OUT_JSON = REPO_ROOT / "examples" / "data" / "stain_coupling_results.json"

COND_ORDER = [
    "Orig",
    "SyntheticHE_from_L",
    "Grayscale",
    "EosinOnly_from_L",
    "MeanTint",
    "Macenko_SwappedHE",
]

TARGET_MODELS = [
    {"key": "phikon", "label": "Phikon (ViT-B/16, iBOT)", "domain": "Pathology", "backend": "transformers", "repo_id": "owkin/phikon"},
    {"key": "phikon_v2", "label": "Phikon-v2 (ViT-L/16, DINOv2)", "domain": "Pathology", "backend": "transformers", "repo_id": "owkin/phikon-v2"},
    {"key": "kaiko_vitb16", "label": "Kaiko (ViT-B/16, DINOv2)", "domain": "Pathology", "backend": "timm", "repo_id": "1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms"},
    {"key": "lunit_dino", "label": "Lunit (ViT-S/16, DINO)", "domain": "Pathology", "backend": "timm", "repo_id": "1aurent/vit_small_patch16_224.lunit_dino"},
    {"key": "dinov2_base", "label": "DINOv2-base (ViT-B/14, Nat)", "domain": "Natural", "backend": "transformers", "repo_id": "facebook/dinov2-base"},
]


def fit_macenko_he_vectors(train_imgs: np.ndarray) -> np.ndarray:
    """Fit sign-verified 3x2 H&E Macenko optical-density stain matrix [v_H, v_E] on training tiles."""
    ods = []
    for im in train_imgs[::3]:
        rgb = np.clip(im.astype(np.float64), 1.0, 255.0)
        od = -np.log(rgb / 255.0).reshape(-1, 3)
        mask = np.all(od > 0.15, axis=1)
        if mask.sum() > 50:
            ods.append(od[mask][::8])
    od_all = np.concatenate(ods, axis=0)
    cov = np.cov(od_all.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Orient top-2 eigenvectors into positive OD orthant
    v1, v2 = eigvecs[:, 2].copy(), eigvecs[:, 1].copy()
    if v1.sum() < 0:
        v1 = -v1
    if (v2[0] - v2[2]) < 0:
        v2 = -v2
    proj = od_all @ np.stack([v1, v2], axis=1)
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi, max_phi = np.percentile(phi, 1), np.percentile(phi, 99)
    vec1 = np.cos(min_phi) * v1 + np.sin(min_phi) * v2
    vec2 = np.cos(max_phi) * v1 + np.sin(max_phi) * v2
    for v in (vec1, vec2):
        if v.sum() < 0:
            v *= -1.0
        v[:] = np.maximum(v, 0.0)
        v /= max(np.linalg.norm(v), 1e-8)
    # Hematoxylin absorbs more red (channel 0) relative to blue (channel 2) than Eosin
    if vec1[0] > vec2[0]:
        v_H, v_E = vec1, vec2
    else:
        v_H, v_E = vec2, vec1
    W = np.stack([v_H, v_E], axis=1)  # (3, 2)
    print(f"  [Macenko] v_H={np.round(v_H, 3).tolist()} | v_E={np.round(v_E, 3).tolist()}", flush=True)
    return W


def fit_L_to_ab_curve(train_imgs: np.ndarray, n_bins: int = 50):
    """Fit smooth empirical 1-D lookup E[a*, b* | L*] strictly on training H&E tiles."""
    edges = np.linspace(0.0, 100.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sum_a = np.zeros(n_bins, dtype=np.float64)
    sum_b = np.zeros(n_bins, dtype=np.float64)
    cnt = np.zeros(n_bins, dtype=np.float64)
    for im in train_imgs:
        lab = to_lab(im)
        L = lab[..., 0].ravel()
        a = lab[..., 1].ravel()
        b = lab[..., 2].ravel()
        idx = np.clip(np.searchsorted(edges, L, side="right") - 1, 0, n_bins - 1)
        np.add.at(sum_a, idx, a)
        np.add.at(sum_b, idx, b)
        np.add.at(cnt, idx, 1.0)
    valid = cnt > 20
    raw_a = np.interp(centers, centers[valid], sum_a[valid] / cnt[valid])
    raw_b = np.interp(centers, centers[valid], sum_b[valid] / cnt[valid])
    # Light 1-D Gaussian smoothing for clean monotonic behaviour
    curve_a = gaussian_filter1d(raw_a, sigma=1.2)
    curve_b = gaussian_filter1d(raw_b, sigma=1.2)
    # Print key landmarks to verify physical H&E curve
    for lv in (35.0, 55.0, 75.0, 95.0):
        aa = float(np.interp(lv, centers, curve_a))
        bb = float(np.interp(lv, centers, curve_b))
        print(f"  [L->ab curve] L*={lv:4.1f} -> a*={aa:+5.1f}, b*={bb:+5.1f}", flush=True)
    return centers, curve_a, curve_b


def build_stain_physics_counterfactuals(train_imgs: np.ndarray, test_imgs: np.ndarray) -> dict[str, np.ndarray]:
    # Fit everything strictly on train_imgs
    tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in train_imgs])
    mean_a, mean_b = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())
    W_he = fit_macenko_he_vectors(train_imgs)  # (3, 2): [v_H, v_E]
    W_swap = W_he[:, [1, 0]]  # [v_E, v_H]
    W_pinv = np.linalg.pinv(W_he)  # (2, 3)
    v_E = W_he[:, 1]
    l_centers, curve_a, curve_b = fit_L_to_ab_curve(train_imgs)

    # For EosinOnly_from_L: map each pixel's grayscale OD along v_E, then match exact L*
    out = {k: np.empty_like(test_imgs) for k in COND_ORDER}
    out["Orig"] = test_imgs.copy()

    for i, im in enumerate(test_imgs):
        lab = to_lab(im)
        L = lab[..., 0]

        # 1. Grayscale
        out["Grayscale"][i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))

        # 2. MeanTint (uniform pink everywhere)
        out["MeanTint"][i] = lab_to_uint8(L, np.full_like(L, mean_a), np.full_like(L, mean_b))

        # 3. SyntheticHE_from_L (zero test colour, full-res L* -> E[a*, b* | L*])
        syn_a = np.interp(L, l_centers, curve_a)
        syn_b = np.interp(L, l_centers, curve_b)
        out["SyntheticHE_from_L"][i] = lab_to_uint8(L, syn_a, syn_b)

        # 4. EosinOnly_from_L (zero test colour, white background preserved, single real Eosin stain from L*)
        gray_rgb = np.clip(lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L)).astype(np.float64), 1.0, 255.0)
        od_gray = -np.log(gray_rgb[..., 0] / 255.0)  # 0 at white, >0 on tissue
        # Project scalar OD onto Eosin vector (scaled to preserve mean OD magnitude)
        od_eosin = np.clip(od_gray[..., None] * (v_E[None, None, :] / max(float(v_E.mean()), 1e-6)), 0.0, 8.0)
        rgb_eosin = np.clip(np.exp(-od_eosin), 0.0, 1.0)
        lab_eosin = to_lab((rgb_eosin * 255.0).astype(np.uint8))
        out["EosinOnly_from_L"][i] = lab_to_uint8(L, lab_eosin[..., 1], lab_eosin[..., 2])

        # 5. Macenko_SwappedHE (real H&E palette & white background, H and E vectors swapped, exact L*)
        rgb_f = np.clip(im.astype(np.float64), 1.0, 255.0)
        od = -np.log(rgb_f / 255.0).reshape(-1, 3)
        C = np.maximum(od @ W_pinv.T, 0.0)  # (HW, 2) non-negative [C_H, C_E]
        od_sw = np.clip(C @ W_swap.T, 0.0, 8.0).reshape(im.shape)
        rgb_sw = np.clip(np.exp(-od_sw), 0.0, 1.0)
        lab_sw = to_lab((rgb_sw * 255.0).astype(np.uint8))
        out["Macenko_SwappedHE"][i] = lab_to_uint8(L, lab_sw[..., 1], lab_sw[..., 2])

    return out


class LayerEncoder:
    def __init__(self, spec: dict, cache_dir: str):
        self.spec = spec
        self.backend = spec["backend"]
        repo = spec["repo_id"]
        if self.backend == "transformers":
            from transformers import AutoImageProcessor, AutoModel

            self.proc = AutoImageProcessor.from_pretrained(repo, cache_dir=cache_dir, local_files_only=True)
            self.model = AutoModel.from_pretrained(repo, cache_dir=cache_dir, local_files_only=True).eval()
            self.mean = torch.tensor(self.proc.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
            self.std = torch.tensor(self.proc.image_std, dtype=torch.float32).view(1, 3, 1, 1)
        else:
            import timm

            self.model = timm.create_model(f"hf-hub:{repo}", pretrained=True, num_classes=0).eval()
            cfg = timm.data.resolve_model_data_config(self.model)
            self.mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
            self.std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode_with_layers(self, imgs_u8: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Return (final_cls [N, D], layer_cls [n_blocks, N, D]) for all transformer blocks."""
        finals = []
        layers = None
        for i in range(0, len(imgs_u8), batch_size):
            b = torch.from_numpy(imgs_u8[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
            b = (b - self.mean) / self.std
            if self.backend == "transformers":
                out = self.model(pixel_values=b, output_hidden_states=True)
                finals.append(out.last_hidden_state[:, 0, :].cpu().numpy())
                n_blk = len(out.hidden_states) - 1
                if layers is None:
                    layers = [[] for _ in range(n_blk)]
                for li in range(n_blk):
                    layers[li].append(out.hidden_states[li + 1][:, 0, :].cpu().numpy())
            else:
                n_blk = len(self.model.blocks)
                if layers is None:
                    layers = [[] for _ in range(n_blk)]
                gl = self.model.get_intermediate_layers(b, n=n_blk, return_prefix_tokens=True, norm=False)
                for li in range(n_blk):
                    layers[li].append(gl[li][1][:, 0, :].cpu().numpy())
                finals.append(self.model.norm(gl[-1][1][:, 0, :]).cpu().numpy())
        final_arr = np.concatenate(finals, axis=0).astype(np.float32)
        layer_arr = np.stack([np.concatenate(l, axis=0) for l in layers], axis=0).astype(np.float32)
        return final_arr, layer_arr


def mean_cos(A: np.ndarray, B: np.ndarray) -> float:
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return float(np.mean(np.sum(An * Bn, axis=1)))


def save_strip(conds: dict[str, np.ndarray], labels: np.ndarray, out_path: Path):
    # Pick 4 informative tissue classes: Lymphocytes(3), Stroma(7), Smooth muscle(5), Tumor(8)
    pick_classes = [3, 7, 5, 8]
    titles = [
        "Orig\n(real H&E)",
        "SyntheticHE_from_L\n(0 colour, valid H&E)",
        "Grayscale\n(a*=b*=0)",
        "EosinOnly_from_L\n(white bg, pink tissue)",
        "MeanTint\n(uniform pink)",
        "Macenko_SwappedHE\n(pink nuclei, purple stroma)",
    ]
    fig, axes = plt.subplots(len(pick_classes), len(COND_ORDER), figsize=(13.2, 8.8))
    for r, cls_id in enumerate(pick_classes):
        idx = int(np.where(labels == cls_id)[0][1])
        for c, cname in enumerate(COND_ORDER):
            ax = axes[r, c]
            ax.imshow(conds[cname][idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=8.8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(PATH_CLASSES[cls_id], fontsize=9.8, fontweight="bold")
    plt.suptitle("Full-Resolution H&E Stain-Physics Counterfactual Ladder (Exact Matched L*)", fontsize=12, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_main_figure(results: dict, out_path: Path):
    mkeys = [m["key"] for m in TARGET_MODELS if m["key"] in results]
    short_labels = {
        "phikon": "Phikon\n(iBOT, B)",
        "phikon_v2": "Phikon-v2\n(DINOv2, L)",
        "kaiko_vitb16": "Kaiko\n(DINOv2, B)",
        "lunit_dino": "Lunit\n(DINO, S)",
        "dinov2_base": "DINOv2-base\n(Natural, B)",
    }
    mlabels = [short_labels[k] for k in mkeys]

    fig = plt.figure(figsize=(14.4, 9.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.55)
    ax_top = fig.add_subplot(gs[0, :3])
    ax_diff = fig.add_subplot(gs[0, 3:])
    ax_b1 = fig.add_subplot(gs[1, 0:2])
    ax_b2 = fig.add_subplot(gs[1, 2:4])
    ax_b3 = fig.add_subplot(gs[1, 4:6])

    cond_colors = {
        "SyntheticHE_from_L": "#047857",
        "Grayscale": "#111827",
        "EosinOnly_from_L": "#d97706",
        "MeanTint": "#dc2626",
        "Macenko_SwappedHE": "#7c3aed",
    }
    cond_labels = {
        "SyntheticHE_from_L": "SyntheticHE_from_L (0 col, valid H&E)",
        "Grayscale": "Grayscale (a*=b*=0)",
        "EosinOnly_from_L": "EosinOnly_from_L (white bg, 1 stain)",
        "MeanTint": "MeanTint (uniform pink)",
        "Macenko_SwappedHE": "Macenko_SwappedHE (H↔E swapped)",
    }

    # Panel A: Behavioral accuracy bar plot (clean legend above plot, zero bar overlap)
    x = np.arange(len(mkeys))
    bar_conds = ["Orig", "SyntheticHE_from_L", "Grayscale", "EosinOnly_from_L", "MeanTint", "Macenko_SwappedHE"]
    bar_cols = ["#64748b", "#047857", "#111827", "#d97706", "#dc2626", "#7c3aed"]
    w = 0.13
    for j, c in enumerate(bar_conds):
        vals = [results[k]["bal_acc"][c] for k in mkeys]
        ax_top.bar(x + (j - 2.5) * w, vals, width=w, color=bar_cols[j], label=c, alpha=0.92)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(mlabels, fontsize=8.8)
    ax_top.set_ylim(55, 105)
    ax_top.set_ylabel("Balanced Accuracy (%)")
    ax_top.set_title("A. PathMNIST Balanced Accuracy Across Stain Counterfactuals (n=300)", fontsize=10.3, fontweight="bold", pad=34)
    ax_top.grid(axis="y", linestyle=":", alpha=0.4)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(frameon=False, fontsize=7.6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))

    # Panel B: Diff vs Grayscale (95% CI)
    ax_diff.axhline(0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    diff_conds = ["SyntheticHE_from_L", "EosinOnly_from_L", "MeanTint", "Macenko_SwappedHE"]
    offs = [-0.24, -0.08, 0.08, 0.24]
    for j, c in enumerate(diff_conds):
        for i, k in enumerate(mkeys):
            ci = results[k]["diff_vs_gray"][c]
            ax_diff.errorbar(
                i + offs[j], ci["diff"],
                yerr=[[ci["diff"] - ci["ci_low"]], [ci["ci_high"] - ci["diff"]]],
                fmt="o", color=cond_colors[c], capsize=3, markersize=5.2, linewidth=1.6,
                label=cond_labels[c] if i == 0 else None,
            )
    ax_diff.set_xticks(x)
    ax_diff.set_xticklabels(mlabels, fontsize=8.8)
    ax_diff.set_ylabel("Condition − Grayscale (percentage points)")
    ax_diff.set_title("B. Gain / Drop Relative to Grayscale [95% Bootstrap CI]", fontsize=10.3, fontweight="bold", pad=22)
    ax_diff.grid(axis="y", linestyle=":", alpha=0.4)
    ax_diff.spines["top"].set_visible(False)
    ax_diff.spines["right"].set_visible(False)
    ax_diff.legend(frameon=False, fontsize=7.6, loc="lower right")

    # Bottom row: Layer-by-layer CLS cosine similarity for Phikon (12 blk), Phikon-v2 (24 blk), DINOv2-base (12 blk)
    panels = [
        (ax_b1, "phikon", "C. owkin/phikon (Pathology iBOT, 12 blks)"),
        (ax_b2, "phikon_v2" if "phikon_v2" in results else "kaiko_vitb16",
         "D. owkin/phikon-v2 (Pathology DINOv2, 24 blks)" if "phikon_v2" in results else "D. Kaiko (Pathology DINOv2, 12 blks)"),
        (ax_b3, "dinov2_base", "E. facebook/dinov2-base (Natural DINOv2, 12 blks)"),
    ]
    for idx_p, (ax, mk, title) in enumerate(panels):
        n_blk = len(results[mk]["layer_cos_to_orig"]["Grayscale"])
        blocks = np.arange(1, n_blk + 1)
        for c in ["SyntheticHE_from_L", "Grayscale", "EosinOnly_from_L", "MeanTint", "Macenko_SwappedHE"]:
            ls = "--" if c == "Grayscale" else "-"
            lw = 2.3 if c in ("Grayscale", "MeanTint", "SyntheticHE_from_L") else 1.7
            ax.plot(blocks, results[mk]["layer_cos_to_orig"][c], marker="o", markersize=3.2, color=cond_colors[c], linestyle=ls, linewidth=lw, label=cond_labels[c])
        ax.set_xticks(blocks if n_blk <= 12 else blocks[1::2])
        ax.set_xlabel("Transformer Block (earliest → deepest)")
        if idx_p == 0:
            ax.set_ylabel("Mean CLS Cosine Similarity to Orig")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylim(0.45, 1.02)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_b1.legend(frameon=False, fontsize=7.4, loc="lower left")

    fig.suptitle("H&E Colour–Morphology Coupling: Behavioral & Layer-by-Layer Counterfactual Audit", fontsize=12.6, y=0.985)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=CACHE_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", type=str, default="all", help="Comma-separated model keys or 'all'")
    args = ap.parse_args()

    t0 = time.time()
    print("Loading PathMNIST 224x224 parquet (600 train / 300 test)...", flush=True)
    imgs, labels = load_parquet_images(PATH_PARQUET, size=224)
    tr_idx, te_idx = stratified_split(labels, 600, 300, seed=args.seed)
    tr_imgs, tr_y = imgs[tr_idx], labels[tr_idx]
    te_imgs, te_y = imgs[te_idx], labels[te_idx]

    print("Building 6 full-resolution stain-physics counterfactuals...", flush=True)
    conds = build_stain_physics_counterfactuals(tr_imgs, te_imgs)
    save_strip(conds, te_y, OUT_STRIP)
    print(f"Saved visual strip to {OUT_STRIP}", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    chosen = [m for m in TARGET_MODELS if args.models == "all" or m["key"] in args.models.split(",")]
    for spec in chosen:
        k = spec["key"]
        tm = time.time()
        bs = 16 if "v2" in k else 32
        print(f"\n==================== {spec['label']} ====================", flush=True)
        enc = LayerEncoder(spec, args.cache_dir)
        f_tr, _ = enc.encode_with_layers(tr_imgs, batch_size=bs)
        W, b, mu, sd = fit_multiclass_l2_logreg(f_tr, tr_y, 9, seed=args.seed)

        f_conds, l_conds = {}, {}
        for cname in COND_ORDER:
            f_conds[cname], l_conds[cname] = enc.encode_with_layers(conds[cname], batch_size=bs)

        n_blk = l_conds["Orig"].shape[0]
        preds = {c: (((f_conds[c] - mu) / sd) @ W + b).argmax(1) for c in COND_ORDER}
        accs = {c: round(bal_acc_mc(te_y, preds[c], 9), 2) for c in COND_ORDER}
        diffs = {
            c: boot_mc_diff(te_y, preds[c], preds["Grayscale"], 9, n_boot=2000, seed=0)
            for c in COND_ORDER if c != "Grayscale"
        }
        final_cos = {c: round(mean_cos(f_conds["Orig"], f_conds[c]), 4) for c in COND_ORDER}
        layer_cos = {
            c: [round(mean_cos(l_conds["Orig"][li], l_conds[c][li]), 4) for li in range(n_blk)]
            for c in COND_ORDER
        }
        results[k] = {
            "spec": spec,
            "bal_acc": accs,
            "diff_vs_gray": diffs,
            "final_cos_to_orig": final_cos,
            "layer_cos_to_orig": layer_cos,
        }
        mid = n_blk // 2 - 1
        print(
            "  BalAcc: " + " | ".join(f"{c}={accs[c]:.1f}%" for c in COND_ORDER),
            flush=True,
        )
        for c in ("SyntheticHE_from_L", "EosinOnly_from_L", "MeanTint", "Macenko_SwappedHE"):
            ci = diffs[c]
            print(
                f"    {c:20s} - Gray = {ci['diff']:+5.1f}% [{ci['ci_low']:+5.1f}, {ci['ci_high']:+5.1f}] | "
                f"cos(b1={layer_cos[c][0]:.3f}, b{mid+1}={layer_cos[c][mid]:.3f}, b{n_blk}={layer_cos[c][-1]:.3f}, final={final_cos[c]:.3f})",
                flush=True,
            )
        print(
            f"    {'Grayscale':20s}          ref                     | "
            f"cos(b1={layer_cos['Grayscale'][0]:.3f}, b{mid+1}={layer_cos['Grayscale'][mid]:.3f}, b{n_blk}={layer_cos['Grayscale'][-1]:.3f}, final={final_cos['Grayscale']:.3f})",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  Completed {k} in {time.time() - tm:.1f}s (saved incrementally).", flush=True)

    save_main_figure(results, OUT_FIG)
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {OUT_JSON} and {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
