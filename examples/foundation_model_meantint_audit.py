#!/usr/bin/env python3
"""Multi-Foundation-Model Replication of Plausible-Tint Override (MeanTint vs. Grayscale).

Tests whether the `MeanTint < Grayscale` finding observed on `owkin/phikon`
generalizes across open H&E pathology foundation models (spanning Owkin, Kaiko,
and Lunit; iBOT, DINO, and DINOv2; ViT-S, ViT-B, and ViT-L) compared against
size-matched natural-image DINOv2 controls:

  Pathology FMs (all open, ungated):
    1. owkin/phikon                                                      (ViT-B/16, iBOT, TCGA H&E)
    2. owkin/phikon-v2                                                   (ViT-L/16, DINOv2, 460M H&E)
    3. 1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms (ViT-B/16, DINOv2, Kaiko TCGA)
    4. 1aurent/vit_small_patch16_224.lunit_dino                          (ViT-S/16, DINO, Lunit TCGA)

  Natural-image controls:
    5. facebook/dinov2-base                                              (ViT-B/14, DINOv2, LVD-142M)
    6. facebook/dinov2-small                                             (ViT-S/14, DINOv2, LVD-142M)

Evaluated identically on two H&E benchmarks using grid-free, full-resolution L*
counterfactuals (Orig, MeanTint, Grayscale + GrayProbe ceiling):
  A. PathMNIST (9 classes, 3 independent stratified splits, 600 train / 300 test)
  B. CAMELYON17-WILDS (43 patients, 3 patient-disjoint folds; ID_test 26p,
     OOD_Hosp1 8p, OOD_Hosp2 9p; patient-cluster bootstrap 95% CIs, 2,000 resamples)

Also reports mean CLS-embedding cosine similarity to `Orig` for `MeanTint` vs.
`Grayscale` to inspect feature-space drift directly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from c_floor.color import to_lab
from colour_reliance_audit import (
    lab_to_uint8,
    load_parquet_images,
    make_grayscale_batch,
    stratified_split,
)
from camelyon17_protocol import (
    DATA_PATH as CAM_DATA_PATH,
    bal_acc_and_recalls,
    fit_binary_l2_logreg,
    make_3_patient_folds,
    patient_cluster_boot_diff,
)

PATH_PARQUET = REPO_ROOT / "examples" / "data" / "pathmnist_224_val.parquet"
OUT_JSON = REPO_ROOT / "examples" / "data" / "fm_meantint_replication.json"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig_fm_meantint_replication.png"

MODELS = [
    {
        "key": "phikon",
        "label": "Phikon (ViT-B/16, iBOT)",
        "domain": "Pathology",
        "backend": "transformers",
        "repo_id": "owkin/phikon",
    },
    {
        "key": "phikon_v2",
        "label": "Phikon-v2 (ViT-L/16, DINOv2)",
        "domain": "Pathology",
        "backend": "transformers",
        "repo_id": "owkin/phikon-v2",
    },
    {
        "key": "kaiko_vitb16",
        "label": "Kaiko (ViT-B/16, DINOv2)",
        "domain": "Pathology",
        "backend": "timm",
        "repo_id": "1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms",
    },
    {
        "key": "lunit_dino",
        "label": "Lunit (ViT-S/16, DINO)",
        "domain": "Pathology",
        "backend": "timm",
        "repo_id": "1aurent/vit_small_patch16_224.lunit_dino",
    },
    {
        "key": "dinov2_base",
        "label": "DINOv2-base (ViT-B/14, Nat)",
        "domain": "Natural",
        "backend": "transformers",
        "repo_id": "facebook/dinov2-base",
    },
    {
        "key": "dinov2_small",
        "label": "DINOv2-small (ViT-S/14, Nat)",
        "domain": "Natural",
        "backend": "transformers",
        "repo_id": "facebook/dinov2-small",
    },
]


class UnifiedEncoder:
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
            sz = getattr(self.proc, "crop_size", None) or getattr(self.proc, "size", 224)
            if hasattr(sz, "get"):
                self.img_size = int(sz.get("height") or sz.get("shortest_edge") or 224)
            elif hasattr(sz, "height") and sz.height:
                self.img_size = int(sz.height)
            else:
                self.img_size = int(sz) if isinstance(sz, (int, float)) else 224
        else:
            import timm

            os.environ["HF_HOME"] = cache_dir
            os.environ["HF_HUB_CACHE"] = cache_dir
            self.model = timm.create_model(f"hf-hub:{repo}", pretrained=True, num_classes=0).eval()
            cfg = timm.data.resolve_model_data_config(self.model)
            self.mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
            self.std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)
            self.img_size = int(cfg["input_size"][-1])
        print(
            f"  [Loaded] {spec['key']:14s} | size={self.img_size} | mean={self.mean.view(-1).tolist()} | std={self.std.view(-1).tolist()}",
            flush=True,
        )

    @torch.inference_mode()
    def encode(self, imgs_u8: np.ndarray, batch_size: int = 32) -> np.ndarray:
        feats = []
        for i in range(0, len(imgs_u8), batch_size):
            b = torch.from_numpy(imgs_u8[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
            if b.shape[-1] != self.img_size or b.shape[-2] != self.img_size:
                b = F.interpolate(b, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            b = (b - self.mean) / self.std
            if self.backend == "transformers":
                out = self.model(pixel_values=b).last_hidden_state[:, 0, :]
            else:
                out = self.model(b)
                if out.ndim == 3:
                    out = out[:, 0, :]
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def make_meantint_batch(imgs_u8: np.ndarray, mean_a: float, mean_b: float) -> np.ndarray:
    out = np.empty_like(imgs_u8)
    for i, im in enumerate(imgs_u8):
        L = to_lab(im)[..., 0]
        out[i] = lab_to_uint8(L, np.full_like(L, mean_a), np.full_like(L, mean_b))
    return out


def mean_cosine_sim(A: np.ndarray, B: np.ndarray) -> float:
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    return float(np.mean(np.sum(An * Bn, axis=1)))


def fit_multiclass_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, n_cls: int, seed: int = 0):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xn = (X_tr - mu) / sd
    reg_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

    def solve(Xa, ya, lam):
        Xt = torch.from_numpy(Xa).float()
        yt = torch.from_numpy(ya).long()
        W = torch.zeros(Xt.shape[1], n_cls, requires_grad=True)
        b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Xt @ W + b, yt) + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return W.detach(), b.detach()

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_tr)), 5)
    best_lam, best_acc = reg_grid[0], -1.0
    for lam in reg_grid:
        oof = np.empty_like(y_tr)
        for k in range(5):
            va = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            Wk, bk = solve(Xn[tr], y_tr[tr], lam)
            with torch.no_grad():
                oof[va] = (torch.from_numpy(Xn[va]).float() @ Wk + bk).argmax(dim=1).numpy()
        acc = float(np.mean(oof == y_tr))
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    W, b = solve(Xn, y_tr, best_lam)
    return W.numpy(), b.numpy(), mu, sd


def bal_acc_mc(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    recs = []
    for c in range(n_cls):
        m = (y_true == c)
        if m.any():
            recs.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recs)) * 100.0


def boot_mc_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_cls: int, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    obs = bal_acc_mc(y, pa, n_cls) - bal_acc_mc(y, pb, n_cls)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = bal_acc_mc(y[idx], pa[idx], n_cls) - bal_acc_mc(y[idx], pb[idx], n_cls)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(obs, 2), "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2)}


def eval_pathmnist(enc: UnifiedEncoder, imgs: np.ndarray, gray_imgs: np.ndarray, labels: np.ndarray, n_splits: int = 3):
    bs = 16 if "v2" in enc.spec["key"] else 32
    # Precompute Orig and Grayscale embeddings once for all parquet tiles used across splits
    splits = [stratified_split(labels, 600, 300, seed=s) for s in range(n_splits)]
    used = np.unique(np.concatenate([np.concatenate([tr, te]) for tr, te in splits]))
    idx_map = {int(u): pos for pos, u in enumerate(used)}

    emb_orig_all = enc.encode(imgs[used], batch_size=bs)
    emb_gray_all = enc.encode(gray_imgs[used], batch_size=bs)

    per_split = []
    pooled_y, pooled_mt, pooled_gr, pooled_orig = [], [], [], []
    cos_mt_list, cos_gr_list = [], []

    for s, (tr, te) in enumerate(splits):
        tr_p = np.array([idx_map[int(i)] for i in tr])
        te_p = np.array([idx_map[int(i)] for i in te])

        # Compute split-specific MeanTint from train RGB
        tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in imgs[tr]])
        ma, mb = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())
        mt_te_imgs = make_meantint_batch(imgs[te], ma, mb)
        emb_mt_te = enc.encode(mt_te_imgs, batch_size=bs)

        W, b, mu, sd = fit_multiclass_l2_logreg(emb_orig_all[tr_p], labels[tr], 9, seed=s)
        Wg, bg, mug, sdg = fit_multiclass_l2_logreg(emb_gray_all[tr_p], labels[tr], 9, seed=s)

        p_orig = (((emb_orig_all[te_p] - mu) / sd) @ W + b).argmax(1)
        p_mt = (((emb_mt_te - mu) / sd) @ W + b).argmax(1)
        p_gr = (((emb_gray_all[te_p] - mu) / sd) @ W + b).argmax(1)
        p_gp = (((emb_gray_all[te_p] - mug) / sdg) @ Wg + bg).argmax(1)

        per_split.append({
            "Orig": bal_acc_mc(labels[te], p_orig, 9),
            "MeanTint": bal_acc_mc(labels[te], p_mt, 9),
            "Grayscale": bal_acc_mc(labels[te], p_gr, 9),
            "GrayProbe": bal_acc_mc(labels[te], p_gp, 9),
            "MT_minus_Gray": bal_acc_mc(labels[te], p_mt, 9) - bal_acc_mc(labels[te], p_gr, 9),
        })
        pooled_y.append(labels[te])
        pooled_orig.append(p_orig)
        pooled_mt.append(p_mt)
        pooled_gr.append(p_gr)
        cos_mt_list.append(mean_cosine_sim(emb_orig_all[te_p], emb_mt_te))
        cos_gr_list.append(mean_cosine_sim(emb_orig_all[te_p], emb_gray_all[te_p]))

    py = np.concatenate(pooled_y)
    pmt = np.concatenate(pooled_mt)
    pgr = np.concatenate(pooled_gr)
    ci_mt_gr = boot_mc_diff(py, pmt, pgr, 9, n_boot=2000, seed=0)

    summary = {}
    for k in ("Orig", "MeanTint", "Grayscale", "GrayProbe", "MT_minus_Gray"):
        vals = [r[k] for r in per_split]
        summary[k] = {"mean": round(float(np.mean(vals)), 2), "sd": round(float(np.std(vals)), 2)}
    summary["MT_minus_Gray_pooled_ci"] = ci_mt_gr
    summary["cos_sim_to_orig"] = {
        "MeanTint": round(float(np.mean(cos_mt_list)), 4),
        "Grayscale": round(float(np.mean(cos_gr_list)), 4),
    }
    return summary


def eval_camelyon17(
    enc: UnifiedEncoder,
    imgs: np.ndarray,
    gray_imgs: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    patients: np.ndarray,
    folds: list[set[int]],
):
    bs = 16 if "v2" in enc.spec["key"] else 32
    emb_orig = enc.encode(imgs, batch_size=bs)
    emb_gray = enc.encode(gray_imgs, batch_size=bs)

    train_pool_idx = np.where(np.isin(centers, [0, 3, 4]))[0]
    ood1_idx = np.where(centers == 1)[0]
    ood2_idx = np.where(centers == 2)[0]

    # Collect OOF predictions for ID_test (all 26 training-hospital patients) and per-fold predictions for OOD
    oof_preds = {c: np.empty(len(imgs), dtype=np.int64) for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe")}
    id_mask_all = np.zeros(len(imgs), dtype=bool)

    fold_scores = {dom: {c: [] for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe")} for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2")}
    ood_fold_preds = {dom: {c: [] for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe")} for dom in ("OOD_Hosp1", "OOD_Hosp2")}
    cos_stats = {dom: {"MeanTint": [], "Grayscale": []} for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2")}

    for f_i, val_pats in enumerate(folds):
        val_m = np.isin(patients, list(val_pats))
        tr_m = np.isin(centers, [0, 3, 4]) & (~val_m)
        tr_idx = np.where(tr_m)[0]
        va_idx = np.where(val_m)[0]
        id_mask_all |= val_m

        # Training-fold mean (a*, b*) for MeanTint
        tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in imgs[tr_idx]])
        ma, mb = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())

        W, b, mu, sd = fit_binary_l2_logreg(emb_orig[tr_idx], labels[tr_idx], seed=f_i)
        Wg, bg, mug, sdg = fit_binary_l2_logreg(emb_gray[tr_idx], labels[tr_idx], seed=f_i)

        for dom, idx in (("ID_test", va_idx), ("OOD_Hosp1", ood1_idx), ("OOD_Hosp2", ood2_idx)):
            mt_imgs = make_meantint_batch(imgs[idx], ma, mb)
            emb_mt = enc.encode(mt_imgs, batch_size=bs)

            cos_stats[dom]["MeanTint"].append(mean_cosine_sim(emb_orig[idx], emb_mt))
            cos_stats[dom]["Grayscale"].append(mean_cosine_sim(emb_orig[idx], emb_gray[idx]))

            lg_orig = ((emb_orig[idx] - mu) / sd) @ W + b
            lg_mt = ((emb_mt - mu) / sd) @ W + b
            lg_gr = ((emb_gray[idx] - mu) / sd) @ W + b
            lg_gp = ((emb_gray[idx] - mug) / sdg) @ Wg + bg

            for cname, lg in (("Orig", lg_orig), ("MeanTint", lg_mt), ("Grayscale", lg_gr), ("GrayProbe", lg_gp)):
                pred = lg.argmax(1)
                fold_scores[dom][cname].append(bal_acc_and_recalls(labels[idx], pred)[0])
                if dom == "ID_test":
                    oof_preds[cname][idx] = pred
                else:
                    ood_fold_preds[dom][cname].append(pred)

    out = {}
    for dom, idx in (("ID_test", np.where(id_mask_all)[0]), ("OOD_Hosp1", ood1_idx), ("OOD_Hosp2", ood2_idx)):
        if dom == "ID_test":
            p_orig, p_mt, p_gr = oof_preds["Orig"][idx], oof_preds["MeanTint"][idx], oof_preds["Grayscale"][idx]
        else:
            # 3-fold majority vote (scale-invariant across fold L2 regularisations, matching camelyon17_protocol.py)
            p_orig = (np.sum(ood_fold_preds[dom]["Orig"], axis=0) >= 2).astype(np.int64)
            p_mt = (np.sum(ood_fold_preds[dom]["MeanTint"], axis=0) >= 2).astype(np.int64)
            p_gr = (np.sum(ood_fold_preds[dom]["Grayscale"], axis=0) >= 2).astype(np.int64)

        ci_mt_gr = patient_cluster_boot_diff(labels[idx], patients[idx], p_mt, p_gr, n_boot=2000, seed=0)
        ci_orig_gr = patient_cluster_boot_diff(labels[idx], patients[idx], p_orig, p_gr, n_boot=2000, seed=1)

        out[dom] = {
            "scores": {
                c: {"mean": round(float(np.mean(fold_scores[dom][c])), 2), "sd": round(float(np.std(fold_scores[dom][c])), 2)}
                for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe")
            },
            "MT_minus_Gray_pat_ci": ci_mt_gr,
            "Orig_minus_Gray_pat_ci": ci_orig_gr,
            "cos_sim_to_orig": {
                "MeanTint": round(float(np.mean(cos_stats[dom]["MeanTint"])), 4),
                "Grayscale": round(float(np.mean(cos_stats[dom]["Grayscale"])), 4),
            },
        }
    return out


def plot_summary(results: dict, out_path: Path):
    keys = [m["key"] for m in MODELS if m["key"] in results]
    labels = [m["label"] for m in MODELS if m["key"] in results]
    is_path = [m["domain"] == "Pathology" for m in MODELS if m["key"] in results]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)
    y_pos = np.arange(len(keys))

    # Left panel: PathMNIST (pooled 95% CI on MeanTint - Gray)
    ax = axes[0]
    ax.axvline(0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    for i, k in enumerate(keys):
        ci = results[k]["pathmnist"]["MT_minus_Gray_pooled_ci"]
        col = "#b91c1c" if ci["diff"] < 0 and ci["ci_high"] < 0 else ("#047857" if is_path[i] else "#2563eb")
        ax.errorbar(
            ci["diff"], i, xerr=[[ci["diff"] - ci["ci_low"]], [ci["ci_high"] - ci["diff"]]],
            fmt="o", color=col, capsize=4, markersize=7, linewidth=2.0,
        )
        ax.text(ci["ci_high"] + 0.6, i, f"{ci['diff']:+.1f}% [{ci['ci_low']:+.1f}, {ci['ci_high']:+.1f}]", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_title("PathMNIST (9 classes, 3 splits)\nMeanTint − Grayscale [95% CI]", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Balanced accuracy difference (percentage points)")
    ax.set_xlim(-22, 18)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right panel: CAMELYON17-WILDS (ID_test 26p, OOD_Hosp1 8p, OOD_Hosp2 9p; patient-cluster 95% CIs)
    ax = axes[1]
    ax.axvline(0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
    offsets = {"ID_test": -0.22, "OOD_Hosp1": 0.0, "OOD_Hosp2": 0.22}
    dom_cols = {"ID_test": "#111827", "OOD_Hosp1": "#d97706", "OOD_Hosp2": "#7c3aed"}
    dom_names = {"ID_test": "ID_test (26p)", "OOD_Hosp1": "OOD_Hosp1 (8p)", "OOD_Hosp2": "OOD_Hosp2 (9p)"}
    for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
        for i, k in enumerate(keys):
            ci = results[k]["camelyon17"][dom]["MT_minus_Gray_pat_ci"]
            ax.errorbar(
                ci["diff"], i + offsets[dom],
                xerr=[[ci["diff"] - ci["ci_low"]], [ci["ci_high"] - ci["diff"]]],
                fmt="o", color=dom_cols[dom], capsize=3, markersize=5.5, linewidth=1.6,
                label=dom_names[dom] if i == 0 else None,
            )
    ax.set_title("CAMELYON17-WILDS (43 patients, 3 folds)\nMeanTint − Grayscale [patient-cluster 95% CI]", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Balanced accuracy difference (percentage points)")
    ax.set_xlim(-26, 22)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.8)

    plt.suptitle("Does Plausible-Tint Override (MeanTint < Gray) Generalize Across Pathology Foundation Models?", fontsize=12.2, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default="/Users/nina/.gemini/antigravity/brain/6aa62a1b-625f-4f61-8aa0-1b4596b39891/scratch/hf_cache")
    ap.add_argument("--models", type=str, default="all", help="Comma-separated model keys or 'all'")
    ap.add_argument("--max-per-patient-label", type=int, default=20)
    ap.add_argument("--camelyon-only", action="store_true", help="Keep cached PathMNIST results and recompute only CAMELYON17")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = args.cache_dir
    os.environ["HF_HUB_CACHE"] = args.cache_dir

    t0 = time.time()
    print("Loading PathMNIST 224x224 parquet + building Grayscale...", flush=True)
    p_imgs, p_labels = load_parquet_images(PATH_PARQUET, size=224)
    p_gray = make_grayscale_batch(p_imgs)
    print(f"  PathMNIST: {p_imgs.shape}", flush=True)

    print("Loading CAMELYON17-WILDS all-43-patient dataset...", flush=True)
    d = np.load(CAM_DATA_PATH, allow_pickle=True)
    c_imgs, c_labels, c_centers, c_patients = d["images"], d["labels"], d["centers"], d["patients"]
    if args.max_per_patient_label > 0:
        rng_sub = np.random.default_rng(42)
        keep_idx = []
        for p in sorted(np.unique(c_patients).tolist()):
            for lbl in (0, 1):
                pos = np.where((c_patients == p) & (c_labels == lbl))[0]
                if len(pos) == 0:
                    continue
                if len(pos) > args.max_per_patient_label:
                    pos = rng_sub.choice(pos, size=args.max_per_patient_label, replace=False)
                keep_idx.append(pos)
        keep_idx = np.sort(np.concatenate(keep_idx))
        c_imgs, c_labels, c_centers, c_patients = c_imgs[keep_idx], c_labels[keep_idx], c_centers[keep_idx], c_patients[keep_idx]
    c_gray = make_grayscale_batch(c_imgs)
    c_folds = make_3_patient_folds(c_centers, c_labels, c_patients)
    print(f"  CAMELYON17: {c_imgs.shape}, {len(np.unique(c_patients))} patients, 3 folds ready ({time.time()-t0:.1f}s)", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    chosen = [m for m in MODELS if args.models == "all" or m["key"] in args.models.split(",")]

    for spec in chosen:
        k = spec["key"]
        tm = time.time()
        print(f"\n==================== {spec['label']} ====================", flush=True)
        enc = UnifiedEncoder(spec, args.cache_dir)
        if args.camelyon_only and k in results and "pathmnist" in results[k]:
            pm = results[k]["pathmnist"]
            print(f"  [PathMNIST] Kept cached result for {k}", flush=True)
        else:
            pm = eval_pathmnist(enc, p_imgs, p_gray, p_labels, n_splits=3)
            print(
                f"  [PathMNIST] Orig={pm['Orig']['mean']:.1f}±{pm['Orig']['sd']:.1f}% | "
                f"MT={pm['MeanTint']['mean']:.1f}±{pm['MeanTint']['sd']:.1f}% | "
                f"Gray={pm['Grayscale']['mean']:.1f}±{pm['Grayscale']['sd']:.1f}% | "
                f"GrayProbe={pm['GrayProbe']['mean']:.1f}% | "
                f"MT-Gray={pm['MT_minus_Gray_pooled_ci']['diff']:+.1f}% "
                f"[{pm['MT_minus_Gray_pooled_ci']['ci_low']:+.1f}, {pm['MT_minus_Gray_pooled_ci']['ci_high']:+.1f}] | "
                f"cos(MT)={pm['cos_sim_to_orig']['MeanTint']:.3f} vs cos(Gray)={pm['cos_sim_to_orig']['Grayscale']:.3f}",
                flush=True,
            )
        cm = eval_camelyon17(enc, c_imgs, c_gray, c_labels, c_centers, c_patients, c_folds)
        for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
            sc = cm[dom]["scores"]
            ci = cm[dom]["MT_minus_Gray_pat_ci"]
            cs = cm[dom]["cos_sim_to_orig"]
            print(
                f"  [CAM {dom:9s}] Orig={sc['Orig']['mean']:.1f}% | MT={sc['MeanTint']['mean']:.1f}% | "
                f"Gray={sc['Grayscale']['mean']:.1f}% | GP={sc['GrayProbe']['mean']:.1f}% | "
                f"MT-Gray={ci['diff']:+.1f}% [{ci['ci_low']:+.1f}, {ci['ci_high']:+.1f}] ({ci['n_patients']}p) | "
                f"cos(MT)={cs['MeanTint']:.3f} vs cos(Gray)={cs['Grayscale']:.3f}",
                flush=True,
            )
        results[k] = {"spec": spec, "pathmnist": pm, "camelyon17": cm}
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  Completed {k} in {time.time()-tm:.1f}s (saved incrementally).", flush=True)

    plot_summary(results, OUT_FIG)
    print(f"\nAll done in {time.time()-t0:.1f}s. Saved {OUT_JSON} and {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
