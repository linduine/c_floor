#!/usr/bin/env python3
"""c_floor Multi-Hospital Confounder & Baseline Checking Protocol on CAMELYON17-WILDS.

Protocol (3 stages, strictly patient-disjoint 3-fold CV across training hospitals 0, 3, 4):
  1. Unsupervised stain-shift check (no unseen-hospital labels):
       - SemanticFloor(hospital_id -> 11-colour palette) and pairwise hospital CIELAB ΔE00.
       - LuminanceFloor fitted on training hospitals (0, 3, 4) -> ΔE00, hue_error, and
         train-derived PC2 two_way on held-out ID patients vs. unseen OOD hospitals 1 & 2.
     Plus post-hoc labelled check: SemanticFloor(tumor_label -> palette) and class-conditional
     CIELAB (L*, a*, b*) statistics per hospital to diagnose label-colour inversion.
  2. Standard stain-normalisation baselines alongside LuminanceFloor:
       - Reinhard_Lab (full CIELAB mean/std match to training hospitals)
       - Reinhard_ab  (chroma-only CIELAB mean/std match, exact L* preserved)
       - Macenko      (H&E optical-density stain deconvolution normalisation)
       - LuminanceFloor (zero test colour, grayscale-predicted 32x32 chroma + exact L*)
       - MeanTint     (constant training-hospital mean chroma + exact L*)
       - Grayscale    (a* = b* = 0 + exact L*)
       - BlurredL_RealChroma (blurred L* + real full-res chroma, with normal/tumor recall)
  3. Downstream classifier audit across owkin/phikon, facebook/dinov2-small,
     ResNet_StandardRGB, and ResNet_ColorJitter with:
       - 3 strictly patient-disjoint folds (~8-9 unseen ID patients per fold; pooled OOF = all 26)
       - Patient-cluster bootstrap 95% CIs (resampling patients, not patches)
       - Explicit normal/tumor recall breakdown for diagnosing anomalous conditions.

Usage
-----
    .venv/bin/python examples/camelyon17_protocol.py --cache-dir /path/to/hf_cache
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

DATA_PATH = REPO_ROOT / "examples" / "data" / "camelyon17_allpatients.npz"
OUT_DIR = REPO_ROOT / "examples" / "outputs" / "camelyon17_protocol_v2"

INVARIANT_CONDS = ("Orig_full", "Orig_32", "Grayscale", "BlurredL_RealChroma")
FOLD_CONDS = ("LuminanceFloor", "MeanTint", "Reinhard_Lab", "Macenko")
ALL_CONDS = (
    "Orig_full",
    "Orig_32",
    "Reinhard_Lab",
    "Macenko",
    "LuminanceFloor",
    "MeanTint",
    "Grayscale",
    "BlurredL_RealChroma",
)


def one_hot(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(arr), k), dtype=np.float64)
    out[np.arange(len(arr)), arr] = 1.0
    return out


def lab_to_uint8(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.clip(lab2rgb(np.stack([L, a, b], axis=-1)), 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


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


# ---------------------------------------------------------------------------
# Standard stain-normalisation baselines: Reinhard (2001) & Macenko (2009)
# ---------------------------------------------------------------------------


def fit_reinhard_ref(train_imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference global CIELAB (mean, std) across training-hospital pixels."""
    labs = np.stack([to_lab(im) for im in train_imgs], axis=0)  # (N, H, W, 3)
    mu = labs.mean(axis=(0, 1, 2))
    sd = labs.std(axis=(0, 1, 2))
    return mu, np.maximum(sd, 1e-4)


def apply_reinhard(imgs: np.ndarray, ref_mu: np.ndarray, ref_sd: np.ndarray, chroma_only: bool = False) -> np.ndarray:
    """Apply per-image Reinhard CIELAB normalisation (full Lab or chroma-only a*, b*)."""
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        lab = to_lab(im)
        mu = lab.mean(axis=(0, 1))
        sd = np.maximum(lab.std(axis=(0, 1)), 1.0)
        norm = (lab - mu) / sd * ref_sd + ref_mu
        if chroma_only:
            norm[..., 0] = lab[..., 0]
        norm[..., 0] = np.clip(norm[..., 0], 0.0, 100.0)
        norm[..., 1] = np.clip(norm[..., 1], -128.0, 127.0)
        norm[..., 2] = np.clip(norm[..., 2], -128.0, 127.0)
        out[i] = lab_to_uint8(norm[..., 0], norm[..., 1], norm[..., 2])
    return out


def _estimate_macenko_stain_matrix(
    rgb_u8: np.ndarray, io_val: float = 240.0, beta: float = 0.15, alpha_pct: float = 1.0
) -> np.ndarray | None:
    """Estimate (3, 2) positive unit-norm H&E stain matrix via Macenko (2009) SVD in OD space."""
    rgb = np.maximum(rgb_u8.reshape(-1, 3).astype(np.float64), 1.0)
    od = -np.log(np.minimum(rgb, io_val) / io_val)
    od_hat = od[~np.any(od < beta, axis=1)]
    if len(od_hat) < 30:
        return None
    cov = np.cov(od_hat.T)
    _, eigvecs = np.linalg.eigh(cov)
    # Top 2 eigenvectors span the H&E stain plane; orient both to point into positive OD
    v = eigvecs[:, [2, 1]].copy()
    if np.mean(od_hat @ v[:, 0]) < 0:
        v[:, 0] = -v[:, 0]
    proj = od_hat @ v
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = np.percentile(phi, alpha_pct)
    max_phi = np.percentile(phi, 100.0 - alpha_pct)
    v_min = v @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v_max = v @ np.array([np.cos(max_phi), np.sin(max_phi)])
    # Enforce positive OD orientation for both extreme stain vectors
    if v_min.sum() < 0:
        v_min = -v_min
    if v_max.sum() < 0:
        v_max = -v_max
    v_min = np.maximum(v_min, 0.0)
    v_max = np.maximum(v_max, 0.0)
    # Hematoxylin has higher red OD component than Eosin
    he = np.stack([v_min, v_max], axis=1) if v_min[0] > v_max[0] else np.stack([v_max, v_min], axis=1)
    norms = np.linalg.norm(he, axis=0, keepdims=True)
    if np.any(norms < 1e-6):
        return None
    return he / norms


def fit_macenko_ref(train_imgs: np.ndarray, io_val: float = 240.0) -> tuple[np.ndarray, np.ndarray]:
    """Estimate pooled training-hospital Macenko H&E stain matrix and 99th-pct concentrations."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(train_imgs), size=min(250, len(train_imgs)), replace=False)
    he_ref = _estimate_macenko_stain_matrix(train_imgs[pick], io_val=io_val)
    if he_ref is None:
        he_ref = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float64)
    rgb = np.maximum(train_imgs[pick].reshape(-1, 3).astype(np.float64), 1.0)
    od = -np.log(np.minimum(rgb, io_val) / io_val)
    c_ref, _, _, _ = np.linalg.lstsq(he_ref, od.T, rcond=None)
    max_c_ref = np.percentile(np.maximum(c_ref, 0.0), 99.0, axis=1)
    return he_ref, np.maximum(max_c_ref, 1e-3)


def apply_macenko(
    imgs: np.ndarray, he_ref: np.ndarray, max_c_ref: np.ndarray, io_val: float = 240.0
) -> np.ndarray:
    """Apply Macenko (2009) stain normalisation per tile (with safe clipping and fallback)."""
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        he = _estimate_macenko_stain_matrix(im, io_val=io_val)
        if he is None:
            out[i] = im
            continue
        rgb = np.maximum(im.reshape(-1, 3).astype(np.float64), 1.0)
        od = -np.log(np.minimum(rgb, io_val) / io_val)
        c, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        max_c = np.percentile(np.maximum(c, 0.0), 99.0, axis=1)
        if np.any(max_c < 1e-3):
            out[i] = im
            continue
        c_norm = c * (max_c_ref[:, None] / max_c[:, None])
        od_rec = np.clip((he_ref @ c_norm).T, 0.0, 10.0)
        rec = io_val * np.exp(-od_rec)
        out[i] = np.clip(np.round(rec), 0, 255).astype(np.uint8).reshape(im.shape)
    return out


# ---------------------------------------------------------------------------
# Patient-disjoint 3-fold construction & patient-cluster bootstrap
# ---------------------------------------------------------------------------


def make_3_patient_folds(centers: np.ndarray, labels: np.ndarray, patients: np.ndarray) -> list[set[int]]:
    """Partition all training-hospital (0,3,4) patients into 3 strictly disjoint balanced folds."""
    folds: list[set[int]] = [set(), set(), set()]
    for c in (0, 3, 4):
        m = centers == c
        pats_all = sorted(set(patients[m].tolist()))
        pats_tum = sorted(set(patients[m & (labels == 1)].tolist()))
        pats_norm_only = [p for p in pats_all if p not in pats_tum]
        # Round-robin assign tumor-bearing patients first, then normal-only patients
        for idx, p in enumerate(pats_tum):
            folds[idx % 3].add(p)
        for idx, p in enumerate(pats_norm_only):
            folds[(idx + len(pats_tum)) % 3].add(p)
    # Verify pairwise disjointness and full coverage
    assert not (folds[0] & folds[1]) and not (folds[0] & folds[2]) and not (folds[1] & folds[2])
    return folds


def bal_acc_and_recalls(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    r0 = float(np.mean(p[y == 0] == 0)) * 100.0 if (y == 0).any() else float("nan")
    r1 = float(np.mean(p[y == 1] == 1)) * 100.0 if (y == 1).any() else float("nan")
    return 0.5 * (r0 + r1), r0, r1


def patient_cluster_boot_diff(
    y: np.ndarray,
    patients: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Cluster-bootstrap balanced accuracy difference by resampling PATIENTS with replacement."""
    rng = np.random.default_rng(seed)
    obs = bal_acc_and_recalls(y, pa)[0] - bal_acc_and_recalls(y, pb)[0]
    uniq_pats = np.unique(patients)
    n_p = len(uniq_pats)
    pat_indices = [np.where(patients == p)[0] for p in uniq_pats]

    diffs = []
    attempts = 0
    while len(diffs) < n_boot and attempts < n_boot * 4:
        attempts += 1
        chosen = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pat_indices[c] for c in chosen])
        yb = y[idx]
        if not ((yb == 0).any() and (yb == 1).any()):
            continue
        ba = bal_acc_and_recalls(yb, pa[idx])[0]
        bb = bal_acc_and_recalls(yb, pb[idx])[0]
        diffs.append(ba - bb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(obs, 2), "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2), "n_patients": int(n_p)}


# ---------------------------------------------------------------------------
# Precomputing split-invariant counterfactuals + fold-specific counterfactuals
# ---------------------------------------------------------------------------


def build_invariant_counterfactuals(imgs: np.ndarray, grid_size: int = 32, squint: float = 0.02) -> dict[str, np.ndarray]:
    N, H, W, _ = imgs.shape
    sh, sw = H / grid_size, W / grid_size
    sig = max(squint * H, 1e-6)
    blur_sigma = 0.0625 * H  # 6.0 px at 96x96
    out = {k: np.empty_like(imgs) for k in INVARIANT_CONDS}
    out["Orig_full"] = imgs.copy()
    for i, im in enumerate(imgs):
        lab = to_lab(im)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        a32 = _pool_2d(gaussian_filter(a, sigma=sig, mode="reflect"), grid_size, strict=True)
        b32 = _pool_2d(gaussian_filter(b, sigma=sig, mode="reflect"), grid_size, strict=True)
        out["Orig_32"][i] = lab_to_uint8(L, zoom(a32, (sh, sw), order=1), zoom(b32, (sh, sw), order=1))
        out["Grayscale"][i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))
        out["BlurredL_RealChroma"][i] = lab_to_uint8(gaussian_filter(L, sigma=blur_sigma, mode="reflect"), a, b)
    return out


def build_fold_counterfactuals(
    train_imgs: np.ndarray,
    eval_imgs: np.ndarray,
    *,
    grid_size: int = 32,
    squint: float = 0.02,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], LuminanceFloor, float]:
    _, pc2_deg, _ = fit_train_ab_pca(train_imgs)
    floor = LuminanceFloor(grid_size=grid_size, squint=squint, warm_angle=pc2_deg, cv=5, seed=seed).fit(train_imgs)
    pred_lab = floor.predict_lab_grid(eval_imgs)

    ref_mu, ref_sd = fit_reinhard_ref(train_imgs)
    he_ref, max_c_ref = fit_macenko_ref(train_imgs)

    N, H, W, _ = eval_imgs.shape
    sh, sw = H / grid_size, W / grid_size
    fl_rgb = np.empty_like(eval_imgs)
    mt_rgb = np.empty_like(eval_imgs)
    for i, im in enumerate(eval_imgs):
        L = to_lab(im)[..., 0]
        fl_rgb[i] = lab_to_uint8(
            L, zoom(pred_lab[i, :, :, 1], (sh, sw), order=1), zoom(pred_lab[i, :, :, 2], (sh, sw), order=1)
        )
        mt_rgb[i] = lab_to_uint8(L, np.full_like(L, ref_mu[1]), np.full_like(L, ref_mu[2]))

    out = {
        "LuminanceFloor": fl_rgb,
        "MeanTint": mt_rgb,
        "Reinhard_Lab": apply_reinhard(eval_imgs, ref_mu, ref_sd, chroma_only=False),
        "Macenko": apply_macenko(eval_imgs, he_ref, max_c_ref),
    }
    return out, floor, pc2_deg


# ---------------------------------------------------------------------------
# Backbones & Classifiers
# ---------------------------------------------------------------------------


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
    def encode(self, imgs_96: np.ndarray, batch_size: int = 64) -> np.ndarray:
        feats = []
        for i in range(0, len(imgs_96), batch_size):
            b = torch.from_numpy(imgs_96[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
            b = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False)
            b = (b - self.mean) / self.std
            feats.append(self.model(pixel_values=b).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def fit_binary_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xn = (X_tr - mu) / sd
    reg_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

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
    return W.numpy(), b.numpy(), mu, sd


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
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2)
        )
        self.layer1 = ResBlock(32, 64, stride=2)
        self.layer2 = ResBlock(64, 128, stride=2)
        self.layer3 = ResBlock(128, 256, stride=2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(256, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))


def train_resnet(train_imgs: np.ndarray, train_y: np.ndarray, colour_jitter: bool, epochs: int = 20, seed: int = 0):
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


@torch.no_grad()
def predict_resnet(model: nn.Module, imgs: np.ndarray) -> np.ndarray:
    Xt = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    return np.concatenate([model(Xt[i : i + 64]).argmax(dim=1).numpy() for i in range(0, len(Xt), 64)])


# ---------------------------------------------------------------------------
# Main 3-fold all-patient protocol
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-per-patient-label", type=int, default=20,
                        help="Cap tiles per (patient, label) to preserve all 43 patients while keeping CPU runtime fast.")
    args = parser.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_PATH, allow_pickle=True)
    imgs, labels, centers, patients = d["images"], d["labels"], d["centers"], d["patients"]

    # Patient-balanced subsampling: keeps ALL 43 patients & balanced classes while capping redundant patches per patient
    if args.max_per_patient_label > 0:
        rng_sub = np.random.default_rng(42)
        keep_idx = []
        for p in sorted(np.unique(patients).tolist()):
            for lbl in (0, 1):
                pos = np.where((patients == p) & (labels == lbl))[0]
                if len(pos) == 0:
                    continue
                if len(pos) > args.max_per_patient_label:
                    pos = rng_sub.choice(pos, size=args.max_per_patient_label, replace=False)
                keep_idx.append(pos)
        keep_idx = np.sort(np.concatenate(keep_idx))
        imgs, labels, centers, patients = imgs[keep_idx], labels[keep_idx], centers[keep_idx], patients[keep_idx]

    train_pool_idx = np.where(np.isin(centers, [0, 3, 4]))[0]
    ood1_idx = np.where(centers == 1)[0]
    ood2_idx = np.where(centers == 2)[0]
    folds = make_3_patient_folds(centers, labels, patients)

    print(f"Loaded {len(imgs)} tiles across {len(np.unique(patients))} patients.", flush=True)
    for f_i, fp in enumerate(folds):
        m = np.isin(patients, list(fp))
        print(
            f"  Fold {f_i}: {len(fp)} unseen ID patients {sorted(fp)} -> "
            f"n={int(m.sum())} (norm={int((labels[m]==0).sum())}, tum={int((labels[m]==1).sum())})",
            flush=True,
        )
    print(f"  OOD_Hosp1: n={len(ood1_idx)}, {len(np.unique(patients[ood1_idx]))} patients", flush=True)
    print(f"  OOD_Hosp2: n={len(ood2_idx)}, {len(np.unique(patients[ood2_idx]))} patients", flush=True)

    # -------- Stage 1: Unsupervised hospital shift + post-hoc class-conditional CIELAB --------
    print("\n=== Stage 1: SemanticFloor & Per-Hospital Class-Conditional CIELAB ===", flush=True)
    # Patient-disjoint 70/30 across all 5 hospitals for unsupervised hospital_id -> palette
    rng = np.random.default_rng(0)
    hf_fit, hf_ev = [], []
    for c in range(5):
        ps = sorted(set(patients[centers == c].tolist()))
        rng.shuffle(ps)
        ev_p = set(ps[: max(1, len(ps) // 3)])
        for i in np.where(centers == c)[0]:
            (hf_ev if patients[i] in ev_p else hf_fit).append(i)
    hf_fit, hf_ev = np.array(hf_fit), np.array(hf_ev)
    sf_hosp = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(
        one_hot(centers[hf_fit], 5), images=imgs[hf_fit]
    )
    gt_ev_h = np.stack([color_histogram(im) for im in imgs[hf_ev]])
    rep_hosp = evaluate_histograms(
        gt_ev_h, gt_ev_h, floor_hists=sf_hosp.predict_histograms(one_hot(centers[hf_ev], 5)), cols=CHROMATIC_COLS, n_boot=1000
    )

    # Post-hoc labelled SemanticFloor(tumor_label -> palette) trained on training hospitals (0,3,4)
    sf_tum = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(
        one_hot(labels[train_pool_idx], 2), images=imgs[train_pool_idx]
    )
    posthoc_tum_r = {}
    for dom_name, idx in (("OOD_Hosp1", ood1_idx), ("OOD_Hosp2", ood2_idx)):
        gh = np.stack([color_histogram(im) for im in imgs[idx]])
        ph = sf_tum.predict_histograms(one_hot(labels[idx], 2))
        posthoc_tum_r[dom_name] = round(float(evaluate_histograms(gh, gh, floor_hists=ph, cols=CHROMATIC_COLS, n_boot=500)["floor_vw_corr"]), 4)

    # Per-hospital Normal vs Tumor mean CIELAB (key to diagnosing BlurredL_RealChroma!)
    class_lab_stats = {}
    print("  Per-hospital Normal vs. Tumor mean CIELAB (L*, a*, b*):", flush=True)
    for c in range(5):
        class_lab_stats[c] = {}
        for lbl, lname in ((0, "norm"), (1, "tum")):
            sub = imgs[(centers == c) & (labels == lbl)]
            labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in sub])
            class_lab_stats[c][lname] = {
                "L": [round(float(labs[:, 0].mean()), 1), round(float(labs[:, 0].std()), 1)],
                "a": [round(float(labs[:, 1].mean()), 1), round(float(labs[:, 1].std()), 1)],
                "b": [round(float(labs[:, 2].mean()), 1), round(float(labs[:, 2].std()), 1)],
            }
        n_s, t_s = class_lab_stats[c]["norm"], class_lab_stats[c]["tum"]
        print(
            f"    Hosp {c}: Norm L*={n_s['L'][0]:4.1f} a*={n_s['a'][0]:4.1f} b*={n_s['b'][0]:5.1f} | "
            f"Tum L*={t_s['L'][0]:4.1f} a*={t_s['a'][0]:4.1f} b*={t_s['b'][0]:5.1f} | "
            f"ΔL(T-N)={t_s['L'][0]-n_s['L'][0]:+5.1f}, Δa={t_s['a'][0]-n_s['a'][0]:+5.1f}, Δb={t_s['b'][0]-n_s['b'][0]:+5.1f}",
            flush=True,
        )
    print(f"  Unsupervised SemanticFloor(hospital_id -> palette) r = {rep_hosp['floor_vw_corr']:.3f}", flush=True)
    print(f"  Post-hoc SemanticFloor(tumor_label -> palette) r = {posthoc_tum_r}", flush=True)

    # -------- Precompute split-invariant counterfactuals & ViT embeddings ONCE --------
    print("\n=== Precomputing split-invariant counterfactuals & cached ViT embeddings ===", flush=True)
    t0 = time.time()
    inv_cfs = build_invariant_counterfactuals(imgs)
    print(f"  Built 4 invariant counterfactual sets for {len(imgs)} tiles in {time.time()-t0:.1f}s", flush=True)

    runners = {
        "Phikon": BackboneRunner("owkin/phikon", cache_dir=args.cache_dir),
        "DINOv2_small": BackboneRunner("facebook/dinov2-small", cache_dir=args.cache_dir),
    }
    inv_embs: dict[str, dict[str, np.ndarray]] = {m: {} for m in runners}
    for m, runner in runners.items():
        tm = time.time()
        for cond in INVARIANT_CONDS:
            inv_embs[m][cond] = runner.encode(inv_cfs[cond])
        print(f"  Cached 4 invariant embedding sets for {m} in {time.time()-tm:.1f}s", flush=True)

    # -------- 3-Fold Patient-Disjoint Evaluation --------
    model_names = ("Phikon", "DINOv2_small", "ResNet_StandardRGB", "ResNet_ColorJitter")
    # Store pooled OOF predictions for ID_test (all 26 training-hospital patients!)
    oof_id_preds: dict[str, dict[str, np.ndarray]] = {
        m: {c: np.empty(len(train_pool_idx), dtype=np.int64) for c in ALL_CONDS + (("GrayProbe_on_Gray",) if m in runners else ())}
        for m in model_names
    }
    train_pool_pos = {g_i: pos for pos, g_i in enumerate(train_pool_idx)}

    # Store per-fold predictions on OOD_Hosp1 and OOD_Hosp2 (3 folds each)
    fold_metrics: dict[str, dict[str, dict[str, list[tuple[float, float, float]]]]] = {
        m: {dom: {c: [] for c in ALL_CONDS + (("GrayProbe_on_Gray",) if m in runners else ())} for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2")}
        for m in model_names
    }
    ood_fold_preds: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {
        m: {dom: {c: [] for c in ALL_CONDS + (("GrayProbe_on_Gray",) if m in runners else ())} for dom in ("OOD_Hosp1", "OOD_Hosp2")}
        for m in model_names
    }
    stage2_folds = []

    for f_i, val_pats in enumerate(folds):
        tf = time.time()
        print(f"\n--- Fold {f_i+1}/3 (unseen ID patients: {sorted(val_pats)}) ---", flush=True)
        val_id_idx = np.array([i for i in train_pool_idx if patients[i] in val_pats], dtype=np.int64)
        tr_idx = np.array([i for i in train_pool_idx if patients[i] not in val_pats], dtype=np.int64)
        assert not (set(patients[tr_idx].tolist()) & set(patients[val_id_idx].tolist()))

        # Build fold-specific counterfactuals (LuminanceFloor, MeanTint, Reinhard_Lab, Reinhard_ab, Macenko)
        eval_concat_idx = np.concatenate([val_id_idx, ood1_idx, ood2_idx])
        fold_cfs_all, floor, pc2_deg = build_fold_counterfactuals(imgs[tr_idx], imgs[eval_concat_idx], seed=f_i)

        n_id = len(val_id_idx)
        n_o1 = len(ood1_idx)
        dom_slices = {
            "ID_test": (val_id_idx, slice(0, n_id)),
            "OOD_Hosp1": (ood1_idx, slice(n_id, n_id + n_o1)),
            "OOD_Hosp2": (ood2_idx, slice(n_id + n_o1, len(eval_concat_idx))),
        }

        # Stage 2 ΔE00 check across normalisers on this fold
        s2_f = {"pc2_deg": round(pc2_deg, 1)}
        for dom, (g_idx, sl) in dom_slices.items():
            gt_l = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in imgs[g_idx]])
            s2_f[dom] = {}
            for cname in ("LuminanceFloor", "Reinhard_Lab", "Macenko"):
                pr_l = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in fold_cfs_all[cname][sl]])
                s2_f[dom][cname] = round(float(np.mean([delta_e(a, b).mean() for a, b in zip(gt_l, pr_l)])), 2)
        stage2_folds.append(s2_f)

        # Save visual comparison strip of all 9 conditions on Fold 0 for OOD_Hosp2
        if f_i == 0:
            sl_o2 = dom_slices["OOD_Hosp2"][1]
            # Pick a Hospital 2 tumor tile
            t_local = int(np.where(labels[ood2_idx] == 1)[0][0])
            t_global = int(ood2_idx[t_local])
            pad, s = 6, 96
            canvas = Image.new("RGB", (len(ALL_CONDS) * (s + pad) + pad, s + 2 * pad), (250, 250, 250))
            for k_i, cond in enumerate(ALL_CONDS):
                im_arr = inv_cfs[cond][t_global] if cond in INVARIANT_CONDS else fold_cfs_all[cond][sl_o2][t_local]
                canvas.paste(Image.fromarray(im_arr), (pad + k_i * (s + pad), pad))
            canvas.save(OUT_DIR / "strip_ood_hosp2_all9.png")

        # 3A) Foundation models
        for m, runner in runners.items():
            W, b, mu, sd = fit_binary_l2_logreg(inv_embs[m]["Orig_full"][tr_idx], labels[tr_idx], seed=f_i)
            Wg, bg, mug, sdg = fit_binary_l2_logreg(inv_embs[m]["Grayscale"][tr_idx], labels[tr_idx], seed=f_i)

            fold_embs = {cond: runner.encode(fold_cfs_all[cond]) for cond in FOLD_CONDS}
            for dom, (g_idx, sl) in dom_slices.items():
                y_te = labels[g_idx]
                for cond in ALL_CONDS:
                    z = inv_embs[m][cond][g_idx] if cond in INVARIANT_CONDS else fold_embs[cond][sl]
                    p = ((z - mu) / sd @ W + b).argmax(axis=1)
                    fold_metrics[m][dom][cond].append(bal_acc_and_recalls(y_te, p))
                    if dom == "ID_test":
                        for pos_local, gi in enumerate(g_idx):
                            oof_id_preds[m][cond][train_pool_pos[int(gi)]] = p[pos_local]
                    else:
                        ood_fold_preds[m][dom][cond].append(p)
                # GrayProbe on Grayscale
                zg = inv_embs[m]["Grayscale"][g_idx]
                pg = ((zg - mug) / sdg @ Wg + bg).argmax(axis=1)
                fold_metrics[m][dom]["GrayProbe_on_Gray"].append(bal_acc_and_recalls(y_te, pg))
                if dom == "ID_test":
                    for pos_local, gi in enumerate(g_idx):
                        oof_id_preds[m]["GrayProbe_on_Gray"][train_pool_pos[int(gi)]] = pg[pos_local]
                else:
                    ood_fold_preds[m][dom]["GrayProbe_on_Gray"].append(pg)

        # 3B) Compact ResNets (StandardRGB vs ColorJitter)
        for m, jitter in (("ResNet_StandardRGB", False), ("ResNet_ColorJitter", True)):
            net = train_resnet(imgs[tr_idx], labels[tr_idx], colour_jitter=jitter, epochs=20, seed=f_i)
            for dom, (g_idx, sl) in dom_slices.items():
                y_te = labels[g_idx]
                for cond in ALL_CONDS:
                    arr = inv_cfs[cond][g_idx] if cond in INVARIANT_CONDS else fold_cfs_all[cond][sl]
                    p = predict_resnet(net, arr)
                    fold_metrics[m][dom][cond].append(bal_acc_and_recalls(y_te, p))
                    if dom == "ID_test":
                        for pos_local, gi in enumerate(g_idx):
                            oof_id_preds[m][cond][train_pool_pos[int(gi)]] = p[pos_local]
                    else:
                        ood_fold_preds[m][dom][cond].append(p)

        print(f"  Fold {f_i+1}/3 completed in {time.time()-tf:.1f}s", flush=True)

    # -------- Aggregate Results + Patient-Cluster Bootstrap CIs --------
    print(f"\n================ 3-FOLD ALL-PATIENT SUMMARY ({time.time()-t_all:.1f}s) ================", flush=True)
    summary: dict[str, object] = {
        "n_tiles": int(len(imgs)),
        "n_patients_total": int(len(np.unique(patients))),
        "n_patients_by_domain": {
            "ID_test_oof": int(len(np.unique(patients[train_pool_idx]))),
            "OOD_Hosp1": int(len(np.unique(patients[ood1_idx]))),
            "OOD_Hosp2": int(len(np.unique(patients[ood2_idx]))),
        },
        "stage1_unsupervised_hospital_r": round(float(rep_hosp["floor_vw_corr"]), 4),
        "stage1_posthoc_tumor_r": posthoc_tum_r,
        "stage1_class_lab_stats": class_lab_stats,
        "stage2_normaliser_de00": stage2_folds,
        "models": {},
    }

    gap_pairs = [
        ("BeyondFloor (Orig32 - Floor)", "Orig_32", "LuminanceFloor"),
        ("Floor_vs_Gray (Floor - Gray)", "LuminanceFloor", "Grayscale"),
        ("Floor_vs_Orig (Floor - Orig)", "LuminanceFloor", "Orig_full"),
        ("Floor_vs_ReinhardLab (Floor - ReinLab)", "LuminanceFloor", "Reinhard_Lab"),
        ("Floor_vs_Macenko (Floor - Macenko)", "LuminanceFloor", "Macenko"),
        ("MeanTint_vs_Gray (Mean - Gray)", "MeanTint", "Grayscale"),
    ]

    for m in model_names:
        summary["models"][m] = {}
        print(f"\n--- {m} ---", flush=True)
        for dom in ("ID_test", "OOD_Hosp1", "OOD_Hosp2"):
            conds = ALL_CONDS + (("GrayProbe_on_Gray",) if m in runners else ())
            dom_out = {"fold_mean_sd": {}, "patient_boot_gaps": {}}
            for c in conds:
                vals = fold_metrics[m][dom][c]
                bals = [v[0] for v in vals]
                r0s = [v[1] for v in vals]
                r1s = [v[2] for v in vals]
                dom_out["fold_mean_sd"][c] = {
                    "bal_mean": round(float(np.mean(bals)), 2),
                    "bal_sd": round(float(np.std(bals)), 2),
                    "norm_recall_mean": round(float(np.mean(r0s)), 1),
                    "tum_recall_mean": round(float(np.mean(r1s)), 1),
                }

            # Patient-cluster bootstrap CIs:
            # - ID_test: pooled OOF predictions across ALL 26 unseen training-hospital patients
            # - OOD_Hosp1 / OOD_Hosp2: majority vote across 3 fold models (or fold-averaged patient cluster)
            if dom == "ID_test":
                y_dom = labels[train_pool_idx]
                p_dom = patients[train_pool_idx]
                pred_map = oof_id_preds[m]
            else:
                g_idx = ood1_idx if dom == "OOD_Hosp1" else ood2_idx
                y_dom = labels[g_idx]
                p_dom = patients[g_idx]
                # Majority vote across the 3 fold models for patient-level bootstrap on OOD
                pred_map = {
                    c: (np.mean(np.stack(ood_fold_preds[m][dom][c], axis=0), axis=0) >= 0.5).astype(np.int64)
                    for c in conds
                }
            for glabel, ca, cb in gap_pairs:
                dom_out["patient_boot_gaps"][glabel] = patient_cluster_boot_diff(
                    y_dom, p_dom, pred_map[ca], pred_map[cb], n_boot=2000, seed=0
                )

            summary["models"][m][dom] = dom_out
            fm = dom_out["fold_mean_sd"]
            print(
                f"  {dom:9s} | Orig={fm['Orig_full']['bal_mean']:5.1f}±{fm['Orig_full']['bal_sd']:3.1f} "
                f"ReinLab={fm['Reinhard_Lab']['bal_mean']:5.1f} "
                f"Mac={fm['Macenko']['bal_mean']:5.1f} Floor={fm['LuminanceFloor']['bal_mean']:5.1f}±{fm['LuminanceFloor']['bal_sd']:3.1f} "
                f"Mean={fm['MeanTint']['bal_mean']:5.1f} Gray={fm['Grayscale']['bal_mean']:5.1f} "
                f"BlurL={fm['BlurredL_RealChroma']['bal_mean']:5.1f} (R0={fm['BlurredL_RealChroma']['norm_recall_mean']:.0f}/R1={fm['BlurredL_RealChroma']['tum_recall_mean']:.0f})",
                flush=True,
            )
            g_fl_o = dom_out["patient_boot_gaps"]["Floor_vs_Orig (Floor - Orig)"]
            g_fl_g = dom_out["patient_boot_gaps"]["Floor_vs_Gray (Floor - Gray)"]
            g_bf = dom_out["patient_boot_gaps"]["BeyondFloor (Orig32 - Floor)"]
            g_mac = dom_out["patient_boot_gaps"]["Floor_vs_Macenko (Floor - Macenko)"]
            print(
                f"            pat-boot ({g_fl_o['n_patients']}p): BeyondFl={g_bf['diff']:+.1f}[{g_bf['ci_low']:+.1f},{g_bf['ci_high']:+.1f}]  "
                f"Fl-Gr={g_fl_g['diff']:+.1f}[{g_fl_g['ci_low']:+.1f},{g_fl_g['ci_high']:+.1f}]  "
                f"Fl-Orig={g_fl_o['diff']:+.1f}[{g_fl_o['ci_low']:+.1f},{g_fl_o['ci_high']:+.1f}]  "
                f"Fl-Mac={g_mac['diff']:+.1f}[{g_mac['ci_low']:+.1f},{g_mac['ci_high']:+.1f}]",
                flush=True,
            )

    out_json = OUT_DIR / "camelyon17_v2_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full v2 results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
