#!/usr/bin/env python3
"""c_floor Confounder & Baseline Checking Protocol on CAMELYON17-WILDS (5 Hospitals).

Demonstrates an end-to-end, leak-free multi-hospital evaluation protocol using BOTH
``SemanticFloor`` and ``LuminanceFloor`` on patient-disjoint CAMELYON17-WILDS splits:

  Stage 1 (Dataset Confounder Audit — SemanticFloor, before training any model):
    - Hospital stain confounder: SemanticFloor(X = hospital_id) -> 11-colour palette
    - Label-colour signal:       SemanticFloor(X = tumor_label) -> 11-colour palette
      (comparing ID held-out patients vs. unseen OOD hospitals 1 & 2)
    - Pairwise inter-hospital mean CIELAB shift (ΔE00 & hue difference)

  Stage 2 (Grayscale Predictability Floor — LuminanceFloor on training hospitals 0, 3, 4):
    - Fits LuminanceFloor + train-derived PC2 strictly on training hospitals (0, 3, 4)
    - Quantifies grayscale-to-colour predictability on ID held-out patients vs.
      unseen OOD hospitals 1 & 2

  Stage 3 (Downstream Classifier Audit — 7-step counterfactual ladder on ID & OOD):
    - Evaluates owkin/phikon, facebook/dinov2-small, ResNet_StandardRGB, ResNet_ColorJitter
      (all trained strictly on patient-disjoint train_id from hospitals 0, 3, 4) across:
      Orig_full, Orig_32, LuminanceFloor (train hospitals), MeanTint (train hospitals),
      CrossHospitalChroma, Grayscale, BlurredL_RealChroma (+ GrayProbe ceiling).

Usage
-----
    .venv/bin/python examples/camelyon17_protocol.py --stage 12
    .venv/bin/python examples/camelyon17_protocol.py --stage all --cache-dir /path/to/hf_cache
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from skimage.color import lab2rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import c_floor
from c_floor import (
    CHROMATIC_COLS,
    LuminanceFloor,
    SemanticFloor,
    color_histogram,
    delta_e,
    evaluate_families,
    evaluate_histograms,
    hue_error,
    to_lab,
)
from c_floor.floor import _pool_2d

DATA_PATH = REPO_ROOT / "examples" / "data" / "camelyon17_subset.npz"
OUT_DIR = REPO_ROOT / "examples" / "outputs" / "camelyon17_protocol"

COND_ORDER = [
    "Orig_full",
    "Orig_32",
    "LuminanceFloor",
    "MeanTint",
    "CrossHospitalChroma",
    "Grayscale",
    "BlurredL_RealChroma",
]


def load_camelyon_splits() -> dict[str, dict[str, np.ndarray]]:
    """Create strictly patient-disjoint ID train/test splits from training hospitals (0,3,4)
    plus canonical unseen OOD hospitals 1 (val) and 2 (test)."""
    d = np.load(DATA_PATH, allow_pickle=True)
    imgs = d["images"]       # (1920, 96, 96, 3) uint8
    labels = d["labels"]     # 0=normal, 1=tumor
    centers = d["centers"]   # 0..4
    patients = d["patients"]

    # Strictly patient-disjoint split inside training hospitals (0, 3, 4):
    # Hold out at least 1 patient who has BOTH normal and tumor tiles per training hospital
    # so ID_test is balanced and has zero patient overlap with train_id.
    id_test_patients = {17, 16, 75, 99}  # center 0: {16,17}, center 3: {75}, center 4: {99}
    train_mask = np.isin(centers, [0, 3, 4]) & (~np.isin(patients, list(id_test_patients)))
    id_test_mask = np.isin(centers, [0, 3, 4]) & np.isin(patients, list(id_test_patients))
    ood1_mask = centers == 1
    ood2_mask = centers == 2

    # Sanity assertions: zero patient overlap across all 4 partitions
    p_tr = set(patients[train_mask].tolist())
    p_id = set(patients[id_test_mask].tolist())
    p_o1 = set(patients[ood1_mask].tolist())
    p_o2 = set(patients[ood2_mask].tolist())
    assert not (p_tr & p_id), f"Patient overlap train vs id_test: {p_tr & p_id}"
    assert not (p_tr & p_o1) and not (p_tr & p_o2) and not (p_o1 & p_o2)

    def pack(mask: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "images": imgs[mask],
            "labels": labels[mask],
            "centers": centers[mask],
            "patients": patients[mask],
        }

    splits = {
        "train_id": pack(train_mask),
        "ID_test": pack(id_test_mask),
        "OOD_Hosp1": pack(ood1_mask),
        "OOD_Hosp2": pack(ood2_mask),
        "all": {"images": imgs, "labels": labels, "centers": centers, "patients": patients},
    }
    for name in ("train_id", "ID_test", "OOD_Hosp1", "OOD_Hosp2"):
        s = splits[name]
        n0 = int((s["labels"] == 0).sum())
        n1 = int((s["labels"] == 1).sum())
        ctrs = sorted(set(s["centers"].tolist()))
        pats = sorted(set(s["patients"].tolist()))
        print(f"  Partition {name:10s}: n={len(s['labels']):4d} (norm={n0}, tum={n1}), centers={ctrs}, n_patients={len(pats)}", flush=True)
    return splits


def one_hot(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(arr), k), dtype=np.float64)
    out[np.arange(len(arr)), arr] = 1.0
    return out


def fit_train_ab_pca(train_imgs: np.ndarray) -> tuple[float, float, float]:
    ab = np.concatenate([to_lab(im)[..., 1:].reshape(-1, 2) for im in train_imgs], axis=0)
    ab_c = ab - ab.mean(axis=0, keepdims=True)
    cov = (ab_c.T @ ab_c) / max(len(ab_c) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v1, v2 = eigvecs[:, 1], eigvecs[:, 0]
    pc1_deg = float(np.degrees(np.arctan2(v1[1], v1[0])) % 180.0)
    pc2_deg = float(np.degrees(np.arctan2(v2[1], v2[0])) % 180.0)
    pc1_share = float(eigvals[1] / max(eigvals.sum(), 1e-12))
    return pc1_deg, pc2_deg, pc1_share


def lab_to_uint8(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.clip(lab2rgb(np.stack([L, a, b], axis=-1)), 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


def run_stage1_semantic_confounder_audit(splits: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    print("\n================ STAGE 1: SemanticFloor Confounder Audit ================", flush=True)
    all_d = splits["all"]
    imgs, labels, centers, patients = all_d["images"], all_d["labels"], all_d["centers"], all_d["patients"]

    # 1A) Patient-disjoint 70/30 split across ALL 5 hospitals to test how strongly hospital_id predicts stain palette
    rng = np.random.default_rng(0)
    fit_idx, eval_idx = [], []
    for c in range(5):
        pats = sorted(set(patients[centers == c].tolist()))
        rng.shuffle(pats)
        n_ev = max(1, len(pats) // 3)
        ev_p = set(pats[:n_ev])
        for i in np.where(centers == c)[0]:
            (eval_idx if patients[i] in ev_p else fit_idx).append(i)
    fit_idx, eval_idx = np.array(fit_idx), np.array(eval_idx)

    X_hosp_fit = one_hot(centers[fit_idx], 5)
    X_hosp_eval = one_hot(centers[eval_idx], 5)
    sf_hosp = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(
        X_hosp_fit, images=imgs[fit_idx]
    )
    pred_hosp_hist = sf_hosp.predict_histograms(X_hosp_eval)
    gt_eval_hist = np.stack([color_histogram(im) for im in imgs[eval_idx]])
    rep_hosp = evaluate_histograms(
        gt_eval_hist, gt_eval_hist, floor_hists=pred_hosp_hist, cols=CHROMATIC_COLS, n_boot=2000, seed=0
    )

    # 1B) Tumor label palette predictability on the EXACT SAME patient-disjoint all-5-hospital split
    X_lbl_fit = one_hot(labels[fit_idx], 2)
    X_lbl_eval = one_hot(labels[eval_idx], 2)
    sf_lbl_all = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(
        X_lbl_fit, images=imgs[fit_idx]
    )
    pred_lbl_all_hist = sf_lbl_all.predict_histograms(X_lbl_eval)
    rep_lbl_all = evaluate_histograms(
        gt_eval_hist, gt_eval_hist, floor_hists=pred_lbl_all_hist, cols=CHROMATIC_COLS, n_boot=2000, seed=0
    )

    # 1C) Tumor label palette predictability trained strictly on training hospitals (0,3,4) -> tested on ID vs OOD1 vs OOD2
    tr = splits["train_id"]
    sf_lbl_tr = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(
        one_hot(tr["labels"], 2), images=tr["images"]
    )
    lbl_by_domain = {}
    for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
        sd = splits[dom]
        gh = np.stack([color_histogram(im) for im in sd["images"]])
        ph = sf_lbl_tr.predict_histograms(one_hot(sd["labels"], 2))
        rep_d = evaluate_histograms(gh, gh, floor_hists=ph, cols=CHROMATIC_COLS, n_boot=1000, seed=0)
        lbl_by_domain[dom] = round(float(rep_d["floor_vw_corr"]), 4)

    # 1D) Per-hospital mean CIELAB (L*, a*, b*) and pairwise inter-hospital ΔE00
    hosp_means = {}
    for c in range(5):
        sub_im = imgs[centers == c]
        labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in sub_im])
        hosp_means[c] = {
            "L_mean": round(float(labs[:, 0].mean()), 2),
            "a_mean": round(float(labs[:, 1].mean()), 2),
            "b_mean": round(float(labs[:, 2].mean()), 2),
            "L_sd": round(float(labs[:, 0].std()), 2),
            "a_sd": round(float(labs[:, 1].std()), 2),
            "b_sd": round(float(labs[:, 2].std()), 2),
        }
    train_mean_lab = np.mean([to_lab(im).mean(axis=(0, 1)) for im in tr["images"]], axis=0)
    de_from_train = {}
    for c in range(5):
        cm = np.array([hosp_means[c]["L_mean"], hosp_means[c]["a_mean"], hosp_means[c]["b_mean"]])
        de_from_train[c] = round(float(delta_e(train_mean_lab, cm)), 2)

    print(f"  SemanticFloor(hospital_id -> 11-colour palette) chromatic r = {rep_hosp['floor_vw_corr']:.3f}", flush=True)
    print(f"  SemanticFloor(tumor_label -> 11-colour palette) chromatic r = {rep_lbl_all['floor_vw_corr']:.3f} (all 5 hospitals)", flush=True)
    print(f"  SemanticFloor(tumor_label, fit on train hosp)   chromatic r = {lbl_by_domain}", flush=True)
    print("  Per-hospital mean CIELAB (L*, a*, b*) and ΔE00 from train-hospital mean:", flush=True)
    for c in range(5):
        hm = hosp_means[c]
        tag = "TRAIN" if c in (0, 3, 4) else ("OOD-VAL" if c == 1 else "OOD-TEST")
        print(
            f"    Hospital {c} ({tag:8s}): L*={hm['L_mean']:5.1f}±{hm['L_sd']:4.1f}  "
            f"a*={hm['a_mean']:5.1f}±{hm['a_sd']:4.1f}  b*={hm['b_mean']:5.1f}±{hm['b_sd']:4.1f}  "
            f"ΔE_from_train={de_from_train[c]:5.2f}",
            flush=True,
        )

    # Save a visual montage of 4 tiles from each of the 5 hospitals
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pad, s = 6, 96
    canvas = Image.new("RGB", (4 * (s + pad) + pad, 5 * (s + pad) + pad), (250, 250, 250))
    for c in range(5):
        idx_0 = np.where((centers == c) & (labels == 0))[0][:2]
        idx_1 = np.where((centers == c) & (labels == 1))[0][:2]
        for j, idx in enumerate(list(idx_0) + list(idx_1)):
            canvas.paste(Image.fromarray(imgs[idx]), (pad + j * (s + pad), pad + c * (s + pad)))
    canvas.save(OUT_DIR / "camelyon17_5hospitals_montage.png")

    return {
        "hospital_palette_r": round(float(rep_hosp["floor_vw_corr"]), 4),
        "tumor_palette_r_all5": round(float(rep_lbl_all["floor_vw_corr"]), 4),
        "tumor_palette_r_by_domain": lbl_by_domain,
        "hospital_mean_lab": hosp_means,
        "hospital_de_from_train_mean": de_from_train,
        "train_mean_lab": [round(float(x), 2) for x in train_mean_lab],
    }


def build_counterfactuals_for_domain(
    floor: LuminanceFloor,
    train_mean_ab: tuple[float, float],
    target_imgs: np.ndarray,
    donor_pool_imgs: np.ndarray,
    *,
    grid_size: int = 32,
    squint: float = 0.02,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    rng = np.random.default_rng(seed)
    pred_lab_grid = floor.predict_lab_grid(target_imgs)
    N, H, W, _ = target_imgs.shape
    sh, sw = H / grid_size, W / grid_size
    sig = max(squint * H, 1e-6)
    blur_sigma = 0.0625 * H  # 6.0 px at 96x96

    # Precompute donor 32x32 chroma maps from a DIFFERENT hospital pool
    donor_pick = rng.integers(0, len(donor_pool_imgs), size=N)
    donor_a32 = np.empty((N, grid_size, grid_size), dtype=np.float64)
    donor_b32 = np.empty((N, grid_size, grid_size), dtype=np.float64)
    for i, j in enumerate(donor_pick):
        dl = to_lab(donor_pool_imgs[j])
        donor_a32[i] = _pool_2d(gaussian_filter(dl[..., 1], sigma=sig, mode="reflect"), grid_size, strict=True)
        donor_b32[i] = _pool_2d(gaussian_filter(dl[..., 2], sigma=sig, mode="reflect"), grid_size, strict=True)

    out = {k: np.empty_like(target_imgs) for k in COND_ORDER}
    out["Orig_full"] = target_imgs.copy()
    mean_a, mean_b = train_mean_ab

    for i, im in enumerate(target_imgs):
        lab = to_lab(im)
        L, a_full, b_full = lab[..., 0], lab[..., 1], lab[..., 2]
        a32 = _pool_2d(gaussian_filter(a_full, sigma=sig, mode="reflect"), grid_size, strict=True)
        b32 = _pool_2d(gaussian_filter(b_full, sigma=sig, mode="reflect"), grid_size, strict=True)

        out["Orig_32"][i] = lab_to_uint8(L, zoom(a32, (sh, sw), order=1), zoom(b32, (sh, sw), order=1))
        out["LuminanceFloor"][i] = lab_to_uint8(
            L,
            zoom(pred_lab_grid[i, :, :, 1], (sh, sw), order=1),
            zoom(pred_lab_grid[i, :, :, 2], (sh, sw), order=1),
        )
        out["MeanTint"][i] = lab_to_uint8(L, np.full_like(L, mean_a), np.full_like(L, mean_b))
        out["CrossHospitalChroma"][i] = lab_to_uint8(
            L, zoom(donor_a32[i], (sh, sw), order=1), zoom(donor_b32[i], (sh, sw), order=1)
        )
        out["Grayscale"][i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))
        out["BlurredL_RealChroma"][i] = lab_to_uint8(
            gaussian_filter(L, sigma=blur_sigma, mode="reflect"), a_full, b_full
        )

    # Compute 32x32 squint-grid ΔE00 and hue_error of LuminanceFloor vs Orig_full (matching c_floor convention)
    gt_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in target_imgs])
    fl_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in out["LuminanceFloor"]])
    mt_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in out["MeanTint"]])
    gr_lab = np.stack([to_lab(c_floor.squint_grid(im, grid_size)).reshape(-1, 3) for im in out["Grayscale"]])

    stats = {
        "floor_de00": round(float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, fl_lab)])), 2),
        "floor_hue_deg": round(float(np.nanmean(hue_error(gt_lab[..., 1:], fl_lab[..., 1:]))), 1),
        "meantint_de00": round(float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, mt_lab)])), 2),
        "gray_de00": round(float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_lab, gr_lab)])), 2),
    }
    return out, stats


def run_stage2_luminance_floor(splits: dict[str, dict[str, np.ndarray]]):
    print("\n================ STAGE 2: LuminanceFloor ID vs. OOD Audit ================", flush=True)
    tr = splits["train_id"]
    pc1_deg, pc2_deg, pc1_share = fit_train_ab_pca(tr["images"])
    t0 = time.time()
    floor = LuminanceFloor(grid_size=32, squint=0.02, warm_angle=pc2_deg, cv=5, seed=0).fit(tr["images"])
    fit_sec = time.time() - t0
    tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in tr["images"]])
    train_mean_ab = (float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean()))

    print(
        f"  Fitted LuminanceFloor on {len(tr['images'])} train-hospital tiles in {fit_sec:.1f}s "
        f"(train PC1={pc1_deg:.1f}° [{pc1_share*100:.1f}% var], PC2={pc2_deg:.1f}°; "
        f"OOF R2: a*={floor.fit_a_['held_out_r2']:+.3f}, b*={floor.fit_b_['held_out_r2']:+.3f})",
        flush=True,
    )

    # Cross-hospital donor pools:
    # - For ID_test (hospitals 0,3,4), donate chroma from unseen OOD_Hosp2 (real hospital shift!)
    # - For OOD_Hosp1 & OOD_Hosp2, donate chroma from training hospitals (train_id)
    donor_map = {
        "ID_test": splits["OOD_Hosp2"]["images"],
        "OOD_Hosp1": splits["train_id"]["images"],
        "OOD_Hosp2": splits["train_id"]["images"],
    }

    cfs_by_dom = {}
    stage2_stats = {
        "fit_sec": round(fit_sec, 2),
        "train_pc1_deg": round(pc1_deg, 1),
        "train_pc2_deg": round(pc2_deg, 1),
        "train_pc1_var_pct": round(pc1_share * 100.0, 1),
        "oof_r2_a": round(float(floor.fit_a_["held_out_r2"]), 3),
        "oof_r2_b": round(float(floor.fit_b_["held_out_r2"]), 3),
        "domains": {},
    }

    for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
        dom_imgs = splits[dom]["images"]
        cfs, st = build_counterfactuals_for_domain(
            floor, train_mean_ab, dom_imgs, donor_map[dom], seed=0
        )
        cfs_by_dom[dom] = cfs
        # Also score LuminanceFloor spatial two_way against ground truth on default + train PC2
        fl_masks = c_floor.extract_family_masks(
            cfs["LuminanceFloor"], grid_size=32, squint=0.02, warm_angle=pc2_deg
        )["masks"]
        rep = evaluate_families(
            dom_imgs, cfs["LuminanceFloor"], channels=["a", "b", "warm", "chroma"], warm_angle=pc2_deg, n_boot=200
        )
        st["two_way_a"] = round(float(rep["channels"]["a"]["model"]["two_way"]), 3)
        st["two_way_b"] = round(float(rep["channels"]["b"]["model"]["two_way"]), 3)
        st["two_way_pc2"] = round(float(rep["channels"]["warm"]["model"]["two_way"]), 3)
        st["two_way_chroma"] = round(float(rep["channels"]["chroma"]["model"]["two_way"]), 3)
        stage2_stats["domains"][dom] = st
        print(
            f"  {dom:10s}: Floor ΔE00={st['floor_de00']:4.2f} (MeanTint={st['meantint_de00']:4.2f}, Gray={st['gray_de00']:5.2f}), "
            f"HueErr={st['floor_hue_deg']:4.1f}°, 2-way a*={st['two_way_a']:.3f}, b*={st['two_way_b']:.3f}, PC2={st['two_way_pc2']:.3f}",
            flush=True,
        )

    # Save 7-step visual strips for ID_test and OOD_Hosp2
    for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
        # Pick a tumor tile for visual inspection
        idx = int(np.where(splits[dom]["labels"] == 1)[0][0])
        pad, s = 6, 96
        canvas = Image.new("RGB", (len(COND_ORDER) * (s + pad) + pad, s + 2 * pad), (250, 250, 250))
        for k_i, k in enumerate(COND_ORDER):
            canvas.paste(Image.fromarray(cfs_by_dom[dom][k][idx]), (pad + k_i * (s + pad), pad))
        canvas.save(OUT_DIR / f"strip_{dom.lower()}.png")

    return floor, cfs_by_dom, stage2_stats


class BackboneRunner:
    def __init__(self, model_id: str, cache_dir: str | None = None):
        from transformers import AutoImageProcessor, AutoModel

        kw = {"cache_dir": cache_dir, "local_files_only": True} if cache_dir else {"local_files_only": True}
        self.processor = AutoImageProcessor.from_pretrained(model_id, **kw)
        self.model = AutoModel.from_pretrained(model_id, **kw)
        self.model.eval()
        self.mean = torch.tensor(self.processor.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(self.processor.image_std, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, imgs_96: np.ndarray, batch_size: int = 48) -> np.ndarray:
        # Upsample 96x96 -> 224x224 bilinear to match ViT native resolution
        feats = []
        for i in range(0, len(imgs_96), batch_size):
            b = torch.from_numpy(imgs_96[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
            b = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False)
            b = (b - self.mean) / self.std
            feats.append(self.model(pixel_values=b).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def fit_binary_l2_logreg(
    X_tr: np.ndarray, y_tr: np.ndarray, reg_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), seed: int = 0
):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xn = (X_tr - mu) / sd

    def solve(Xa, ya, lam):
        Xt = torch.from_numpy(Xa).float()
        yt = torch.from_numpy(ya).long()
        W = torch.zeros(Xt.shape[1], 2, requires_grad=True)
        b = torch.zeros(2, requires_grad=True)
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
    return W.numpy(), b.numpy(), mu, sd, float(best_lam)


def make_gray_batch(imgs: np.ndarray) -> np.ndarray:
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        L = to_lab(im)[..., 0]
        out[i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))
    return out


class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)), inplace=True))) + self.shortcut(x), inplace=True)


class CompactResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True), nn.MaxPool2d(2)
        )
        self.layer1 = ResBlock(24, 48, stride=2)
        self.layer2 = ResBlock(48, 96, stride=2)
        self.layer3 = ResBlock(96, 160, stride=2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(160, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))


def train_resnet(train_imgs: np.ndarray, train_y: np.ndarray, colour_jitter: bool, epochs: int = 18, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CompactResNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X = torch.from_numpy(train_imgs).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(train_y).long()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            xb = X[perm[i : i + 64]]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[2])
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                xb = torch.rot90(xb, k, dims=[2, 3])
            if colour_jitter:
                B = xb.shape[0]
                xb = xb * (1.0 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.4)
                m = xb.mean(dim=(2, 3), keepdim=True)
                xb = (xb - m) * (1.0 + (torch.rand(B, 1, 1, 1) - 0.5) * 0.4) + m
                g = 0.299 * xb[:, 0:1] + 0.587 * xb[:, 1:2] + 0.114 * xb[:, 2:3]
                xb = g + (xb - g) * (0.5 + torch.rand(B, 1, 1, 1))
                xb = (xb * (1.0 + (torch.rand(B, 3, 1, 1) - 0.5) * 0.30)).clamp(0.0, 1.0)
            opt.zero_grad()
            F.cross_entropy(model(xb), y[perm[i : i + 64]]).backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def bal_acc_pct(y: np.ndarray, p: np.ndarray) -> float:
    r0 = float(np.mean(p[y == 0] == 0)) if (y == 0).any() else float("nan")
    r1 = float(np.mean(p[y == 1] == 1)) if (y == 1).any() else float("nan")
    return 50.0 * (r0 + r1)


def boot_diff_acc(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """Paired bootstrap 95% CI on balanced accuracy difference (percentage points)."""
    rng = np.random.default_rng(seed)
    obs = bal_acc_pct(y, pa) - bal_acc_pct(y, pb)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = bal_acc_pct(y[idx], pa[idx]) - bal_acc_pct(y[idx], pb[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(obs, 2), round(float(lo), 2), round(float(hi), 2)]


def run_stage3_classifiers(
    splits: dict[str, dict[str, np.ndarray]],
    cfs_by_dom: dict[str, dict[str, np.ndarray]],
    cache_dir: str | None,
) -> dict[str, object]:
    print("\n================ STAGE 3: Downstream Classifiers (ID vs OOD Hospitals) ================", flush=True)
    tr_imgs, tr_y = splits["train_id"]["images"], splits["train_id"]["labels"]
    tr_gray = make_gray_batch(tr_imgs)
    doms = ("ID_test", "OOD_Hosp1", "OOD_Hosp2")
    out: dict[str, object] = {}

    # 3A) Foundation models (owkin/phikon and facebook/dinov2-small)
    for tag, mid in (("Phikon", "owkin/phikon"), ("DINOv2_small", "facebook/dinov2-small")):
        t0 = time.time()
        runner = BackboneRunner(mid, cache_dir=cache_dir)
        z_tr_rgb = runner.encode(tr_imgs)
        z_tr_gr = runner.encode(tr_gray)
        W, b, mu, sd, lam = fit_binary_l2_logreg(z_tr_rgb, tr_y, seed=0)
        Wg, bg, mug, sdg, lamg = fit_binary_l2_logreg(z_tr_gr, tr_y, seed=0)

        m_res = {"model_id": mid, "lam_rgb": lam, "lam_gray": lamg, "domains": {}}
        print(f"\n--- {tag} ({mid}) ---", flush=True)
        for dom in doms:
            y_te = splits[dom]["labels"]
            preds = {}
            scores = {}
            for cond in COND_ORDER:
                z = runner.encode(cfs_by_dom[dom][cond])
                p = ((z - mu) / sd @ W + b).argmax(axis=1)
                preds[cond] = p
                scores[cond] = round(bal_acc_pct(y_te, p), 2)
                if cond == "Grayscale":
                    pg = ((z - mug) / sdg @ Wg + bg).argmax(axis=1)
                    scores["GrayProbe_on_Gray"] = round(bal_acc_pct(y_te, pg), 2)
            gaps = {
                "BeyondFloor (Orig32 - Floor)": boot_diff_acc(y_te, preds["Orig_32"], preds["LuminanceFloor"]),
                "Floor_vs_Gray (Floor - Gray)": boot_diff_acc(y_te, preds["LuminanceFloor"], preds["Grayscale"]),
                "MeanTint_vs_Gray (Mean - Gray)": boot_diff_acc(y_te, preds["MeanTint"], preds["Grayscale"]),
                "Floor_vs_Orig (Floor - Orig)": boot_diff_acc(y_te, preds["LuminanceFloor"], preds["Orig_full"]),
                "Gray_vs_Orig (Gray - Orig)": boot_diff_acc(y_te, preds["Grayscale"], preds["Orig_full"]),
                "CrossHospDrop (Orig32 - CrossHosp)": boot_diff_acc(y_te, preds["Orig_32"], preds["CrossHospitalChroma"]),
            }
            m_res["domains"][dom] = {"acc": scores, "gaps": gaps}
            print(
                f"  {dom:10s}: Orig={scores['Orig_full']:5.1f}%  Orig32={scores['Orig_32']:5.1f}%  "
                f"Floor={scores['LuminanceFloor']:5.1f}%  Mean={scores['MeanTint']:5.1f}%  "
                f"CrossH={scores['CrossHospitalChroma']:5.1f}%  Gray={scores['Grayscale']:5.1f}%  "
                f"BlurL={scores['BlurredL_RealChroma']:5.1f}%  GrayPrb={scores['GrayProbe_on_Gray']:5.1f}%",
                flush=True,
            )
            print(
                f"             BeyondFl={gaps['BeyondFloor (Orig32 - Floor)']}  "
                f"Fl-Gr={gaps['Floor_vs_Gray (Floor - Gray)']}  "
                f"Fl-Orig={gaps['Floor_vs_Orig (Floor - Orig)']}",
                flush=True,
            )
        print(f"  ({tag} finished in {time.time()-t0:.1f}s)", flush=True)
        out[tag] = m_res

    # 3B) Compact ResNets (StandardRGB vs ColorJitter, averaged over 3 training seeds for stability)
    for tag, jitter in (("ResNet_StandardRGB", False), ("ResNet_ColorJitter", True)):
        t0 = time.time()
        print(f"\n--- {tag} (3 seeds averaged) ---", flush=True)
        seed_preds = {dom: {cond: [] for cond in COND_ORDER} for dom in doms}
        seed_accs = {dom: {cond: [] for cond in COND_ORDER} for dom in doms}
        for s in range(3):
            model = train_resnet(tr_imgs, tr_y, colour_jitter=jitter, epochs=18, seed=s)
            with torch.no_grad():
                for dom in doms:
                    y_te = splits[dom]["labels"]
                    for cond in COND_ORDER:
                        Xt = torch.from_numpy(cfs_by_dom[dom][cond]).permute(0, 3, 1, 2).float() / 255.0
                        p = np.concatenate([model(Xt[i : i + 64]).argmax(dim=1).numpy() for i in range(0, len(Xt), 64)])
                        seed_preds[dom][cond].append(p)
                        seed_accs[dom][cond].append(bal_acc_pct(y_te, p))
        m_res = {"domains": {}}
        for dom in doms:
            y_te = splits[dom]["labels"]
            scores_mean = {c: round(float(np.mean(seed_accs[dom][c])), 2) for c in COND_ORDER}
            scores_sd = {c: round(float(np.std(seed_accs[dom][c])), 2) for c in COND_ORDER}
            # Pairwise gaps mean±SD across 3 seeds
            def gap_sd(a: str, b: str) -> list[float]:
                ds = [seed_accs[dom][a][s] - seed_accs[dom][b][s] for s in range(3)]
                return [round(float(np.mean(ds)), 2), round(float(np.std(ds)), 2)]

            gaps = {
                "BeyondFloor (Orig32 - Floor)": gap_sd("Orig_32", "LuminanceFloor"),
                "Floor_vs_Gray (Floor - Gray)": gap_sd("LuminanceFloor", "Grayscale"),
                "MeanTint_vs_Gray (Mean - Gray)": gap_sd("MeanTint", "Grayscale"),
                "Floor_vs_MeanTint (Floor - Mean)": gap_sd("LuminanceFloor", "MeanTint"),
                "Floor_vs_Orig (Floor - Orig)": gap_sd("LuminanceFloor", "Orig_full"),
                "Gray_vs_Orig (Gray - Orig)": gap_sd("Grayscale", "Orig_full"),
                "CrossHospDrop (Orig32 - CrossHosp)": gap_sd("Orig_32", "CrossHospitalChroma"),
            }
            m_res["domains"][dom] = {"acc": scores_mean, "acc_sd": scores_sd, "gaps_mean_sd": gaps}
            print(
                f"  {dom:10s}: Orig={scores_mean['Orig_full']:5.1f}±{scores_sd['Orig_full']:3.1f}  "
                f"Orig32={scores_mean['Orig_32']:5.1f}  Floor={scores_mean['LuminanceFloor']:5.1f}±{scores_sd['LuminanceFloor']:3.1f}  "
                f"Mean={scores_mean['MeanTint']:5.1f}  CrossH={scores_mean['CrossHospitalChroma']:5.1f}  "
                f"Gray={scores_mean['Grayscale']:5.1f}±{scores_sd['Grayscale']:3.1f}  BlurL={scores_mean['BlurredL_RealChroma']:5.1f}",
                flush=True,
            )
            print(
                f"             BeyondFl={gaps['BeyondFloor (Orig32 - Floor)']}  "
                f"Fl-Gr={gaps['Floor_vs_Gray (Floor - Gray)']}  "
                f"Fl-Orig={gaps['Floor_vs_Orig (Floor - Orig)']}",
                flush=True,
            )
        print(f"  ({tag} finished in {time.time()-t0:.1f}s)", flush=True)
        out[tag] = m_res

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["12", "all"], default="all")
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CAMELYON17-WILDS patient-disjoint splits...", flush=True)
    splits = load_camelyon_splits()
    stage1 = run_stage1_semantic_confounder_audit(splits)
    _, cfs_by_dom, stage2 = run_stage2_luminance_floor(splits)

    res = {"stage1_semantic_confounder": stage1, "stage2_luminance_floor": stage2}
    if args.stage == "all":
        res["stage3_classifiers"] = run_stage3_classifiers(splits, cfs_by_dom, args.cache_dir)

    out_json = OUT_DIR / "camelyon17_protocol_results.json"
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved CAMELYON17 protocol results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
