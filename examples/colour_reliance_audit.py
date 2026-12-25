"""Multi-split counterfactual colour-reliance audit using ``c_floor.LuminanceFloor``.

Evaluates pretrained vision foundation models (``owkin/phikon`` ViT-B/16 and
``facebook/dinov2-small`` ViT-S/14 via frozen CLS embeddings + 5-fold CV convex
L2 linear probes) alongside end-to-end compact RGB ResNets (standard RGB vs.
colour-jittered) across multiple independent stratified train/test splits.

Every unseen test image is evaluated across 7 matched CIELAB counterfactuals:
  1. Orig_full           : unmodified RGB
  2. Orig_32             : full-res L* + real 32x32 (a*, b*) upsampled
  3. LuminanceFloor      : full-res L* + grayscale-predicted 32x32 (a*, b*) [0 test colour]
  4. MeanTint            : full-res L* + constant training-set mean (a*, b*)
  5. DiffClassChroma     : full-res L* + real 32x32 (a*, b*) from a different-class test image
  6. Grayscale           : full-res L*, a* = b* = 0
  7. BlurredL_RealChroma : blurred L* (6.25% height) + real full-res (a*, b*)

Usage
-----
    python examples/colour_reliance_audit.py --splits 3
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from skimage.color import lab2rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import c_floor
from c_floor.color import to_lab
from c_floor.floor import _pool_2d

PATH_CLASSES = [
    "Adipose", "Background", "Debris", "Lymphocytes",
    "Mucus", "Smooth muscle", "Normal mucosa", "Stroma", "Tumor (CRC)",
]
DERMA_CLASSES = [
    "Actinic ker.", "BCC", "Benign ker.", "Dermatofib.",
    "Melanoma", "Melanoc. nevus", "Vascular",
]
COND_ORDER = [
    "Orig_full",
    "Orig_32",
    "LuminanceFloor",
    "MeanTint",
    "DiffClassChroma",
    "Grayscale",
    "BlurredL_RealChroma",
]


def load_parquet_images(parquet_path: Path, size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    tbl = pq.read_table(parquet_path)
    raw_imgs = tbl["image"].to_pylist()
    labels = np.array(tbl["label"].to_pylist(), dtype=np.int64).ravel()
    imgs = np.empty((len(raw_imgs), size, size, 3), dtype=np.uint8)
    for i, item in enumerate(raw_imgs):
        b = item["bytes"] if isinstance(item, dict) else item
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.BILINEAR)
        imgs[i] = np.asarray(im, dtype=np.uint8)
    return imgs, labels


def stratified_split(
    labels: np.ndarray, n_train: int, n_test: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    train_idx, test_idx = [], []
    for c, cnt in zip(classes, counts):
        idx = np.where(labels == c)[0].copy()
        rng.shuffle(idx)
        n_te_c = min(cnt - 2, max(2, int(round(cnt * n_test / total))))
        n_tr_c = min(cnt - n_te_c, max(2, int(round(cnt * n_train / total))))
        test_idx.append(idx[:n_te_c])
        train_idx.append(idx[n_te_c : n_te_c + n_tr_c])
    tr = np.concatenate(train_idx)
    te = np.concatenate(test_idx)
    rng.shuffle(tr)
    rng.shuffle(te)
    return tr, te


def lab_to_uint8(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.clip(lab2rgb(np.stack([L, a, b], axis=-1)), 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


def make_grayscale_batch(imgs: np.ndarray) -> np.ndarray:
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        L = to_lab(im)[..., 0]
        out[i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))
    return out


def build_counterfactuals(
    train_imgs: np.ndarray,
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    *,
    grid_size: int = 32,
    squint: float = 0.02,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    floor = c_floor.LuminanceFloor(grid_size=grid_size, squint=squint, cv=5, seed=seed).fit(train_imgs)
    pred_lab_grid = floor.predict_lab_grid(test_imgs)

    mean_a_vals, mean_b_vals = [], []
    for im in train_imgs:
        lab = to_lab(im)
        mean_a_vals.append(float(lab[..., 1].mean()))
        mean_b_vals.append(float(lab[..., 2].mean()))
    mean_a, mean_b = float(np.mean(mean_a_vals)), float(np.mean(mean_b_vals))

    N, H, W, _ = test_imgs.shape
    sh, sw = H / grid_size, W / grid_size
    blur_sigma = 0.0625 * H

    test_L = np.empty((N, H, W), dtype=np.float64)
    test_a_full = np.empty((N, H, W), dtype=np.float64)
    test_b_full = np.empty((N, H, W), dtype=np.float64)
    real_a_32 = np.empty((N, grid_size, grid_size), dtype=np.float64)
    real_b_32 = np.empty((N, grid_size, grid_size), dtype=np.float64)
    for i, im in enumerate(test_imgs):
        lab = to_lab(im)
        test_L[i], test_a_full[i], test_b_full[i] = lab[..., 0], lab[..., 1], lab[..., 2]
        sig = max(squint * H, 1e-6)
        real_a_32[i] = _pool_2d(gaussian_filter(lab[..., 1], sigma=sig, mode="reflect"), grid_size, strict=True)
        real_b_32[i] = _pool_2d(gaussian_filter(lab[..., 2], sigma=sig, mode="reflect"), grid_size, strict=True)

    donor_idx = np.array(
        [int(rng.choice(np.where(test_labels != test_labels[i])[0])) for i in range(N)],
        dtype=np.int64,
    )

    out = {k: np.empty_like(test_imgs) for k in COND_ORDER}
    out["Orig_full"] = test_imgs.copy()
    for i in range(N):
        L = test_L[i]
        out["Orig_32"][i] = lab_to_uint8(L, zoom(real_a_32[i], (sh, sw), order=1), zoom(real_b_32[i], (sh, sw), order=1))
        out["LuminanceFloor"][i] = lab_to_uint8(
            L,
            zoom(pred_lab_grid[i, :, :, 1], (sh, sw), order=1),
            zoom(pred_lab_grid[i, :, :, 2], (sh, sw), order=1),
        )
        out["MeanTint"][i] = lab_to_uint8(L, np.full_like(L, mean_a), np.full_like(L, mean_b))
        j = donor_idx[i]
        out["DiffClassChroma"][i] = lab_to_uint8(L, zoom(real_a_32[j], (sh, sw), order=1), zoom(real_b_32[j], (sh, sw), order=1))
        out["Grayscale"][i] = lab_to_uint8(L, np.zeros_like(L), np.zeros_like(L))
        out["BlurredL_RealChroma"][i] = lab_to_uint8(
            gaussian_filter(L, sigma=blur_sigma, mode="reflect"), test_a_full[i], test_b_full[i]
        )
    return out


class BackboneRunner:
    """Loads a Hugging Face ViT once and runs batched CLS embedding extraction."""

    def __init__(self, model_id: str, cache_dir: str | None = None, local_only: bool = True):
        from transformers import AutoImageProcessor, AutoModel

        kw = {"cache_dir": cache_dir, "local_files_only": local_only} if cache_dir else {"local_files_only": local_only}
        self.processor = AutoImageProcessor.from_pretrained(model_id, **kw)
        self.model = AutoModel.from_pretrained(model_id, **kw)
        self.model.eval()
        self.mean = torch.tensor(self.processor.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(self.processor.image_std, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, imgs: np.ndarray, batch_size: int = 48) -> np.ndarray:
        feats = []
        for i in range(0, len(imgs), batch_size):
            b = torch.from_numpy(imgs[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
            b = (b - self.mean) / self.std
            feats.append(self.model(pixel_values=b).last_hidden_state[:, 0, :].cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def fit_l2_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    *,
    class_weighted: bool = False,
    reg_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = (X_tr - mu) / sd

    if class_weighted:
        cnts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
        cw_t = torch.tensor(cnts.sum() / (n_classes * np.maximum(cnts, 1.0)), dtype=torch.float32)
    else:
        cw_t = None

    def solve(Xa: np.ndarray, ya: np.ndarray, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
        Xt = torch.from_numpy(Xa).float()
        yt = torch.from_numpy(ya).long()
        W = torch.zeros(Xt.shape[1], n_classes, requires_grad=True)
        b = torch.zeros(n_classes, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Xt @ W + b, yt, weight=cw_t) + 0.5 * lam * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return W.detach(), b.detach()

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_tr)), 5)
    best_lam, best_score = reg_grid[0], -1.0
    for lam in reg_grid:
        oof = np.empty_like(y_tr)
        for k in range(5):
            va = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            Wk, bk = solve(Xn[tr], y_tr[tr], lam)
            with torch.no_grad():
                oof[va] = (torch.from_numpy(Xn[va]).float() @ Wk + bk).argmax(dim=1).numpy()
        score = (
            float(np.mean([np.mean(oof[y_tr == c] == c) for c in range(n_classes) if (y_tr == c).any()]))
            if class_weighted
            else float(np.mean(oof == y_tr))
        )
        if score > best_score:
            best_score, best_lam = score, lam

    W, b = solve(Xn, y_tr, best_lam)
    return W.numpy(), b.numpy(), mu, sd


def eval_preds(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, object]:
    per_cls = [
        float(np.mean(y_pred[y_true == c] == c)) * 100.0 if (y_true == c).any() else float("nan")
        for c in range(n_classes)
    ]
    return {
        "acc": float(np.mean(y_true == y_pred)) * 100.0,
        "bal_acc": float(np.nanmean(per_cls)),
        "per_class": per_cls,
    }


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
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class CompactResNet(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.layer1 = ResBlock(24, 48, stride=2)
        self.layer2 = ResBlock(48, 96, stride=2)
        self.layer3 = ResBlock(96, 160, stride=2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(160, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.layer3(self.layer2(self.layer1(self.stem(x)))))


def train_and_eval_resnet(
    train_imgs: np.ndarray,
    train_y: np.ndarray,
    cfs: dict[str, np.ndarray],
    test_y: np.ndarray,
    n_classes: int,
    *,
    colour_jitter: bool,
    class_weighted: bool,
    epochs: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CompactResNet(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if class_weighted:
        cnts = np.bincount(train_y, minlength=n_classes).astype(np.float64)
        w = np.sqrt(cnts.sum() / (n_classes * np.maximum(cnts, 1.0)))
        wt = torch.tensor(w, dtype=torch.float32)
    else:
        wt = None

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
            F.cross_entropy(model(xb), y[perm[i : i + 64]], weight=wt).backward()
            opt.step()
        sched.step()

    model.eval()
    res = {}
    with torch.no_grad():
        for cond, arr in cfs.items():
            Xt = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            preds = np.concatenate([model(Xt[i : i + 64]).argmax(dim=1).numpy() for i in range(0, len(Xt), 64)])
            res[cond] = eval_preds(test_y, preds, n_classes)
    return res


def resize_batch(imgs: np.ndarray, size: int) -> np.ndarray:
    out = np.empty((len(imgs), size, size, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        out[i] = np.asarray(Image.fromarray(im).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    return out


def summarize_splits(split_runs: list[dict[str, dict[str, object]]], class_names: list[str]) -> dict[str, object]:
    keys = list(split_runs[0].keys())
    summary = {"conditions": {}, "gaps": {}, "per_class_key": {}}
    for k in keys:
        accs = [r[k]["acc"] for r in split_runs]
        bals = [r[k]["bal_acc"] for r in split_runs]
        summary["conditions"][k] = {
            "acc_mean": round(float(np.mean(accs)), 2),
            "acc_sd": round(float(np.std(accs)), 2),
            "bal_mean": round(float(np.mean(bals)), 2),
            "bal_sd": round(float(np.std(bals)), 2),
        }
    gap_specs = [
        ("BeyondFloor (Orig32 - Floor)", "Orig_32", "LuminanceFloor"),
        ("Floor_vs_Gray (Floor - Gray)", "LuminanceFloor", "Grayscale"),
        ("MeanTint_vs_Gray (MeanTint - Gray)", "MeanTint", "Grayscale"),
        ("Total_Naive (Orig - Gray)", "Orig_full", "Grayscale"),
        ("ShortcutDrop (Floor - DiffCls)", "LuminanceFloor", "DiffClassChroma"),
    ]
    for label, a, b in gap_specs:
        da = [r[a]["acc"] - r[b]["acc"] for r in split_runs]
        db = [r[a]["bal_acc"] - r[b]["bal_acc"] for r in split_runs]
        summary["gaps"][label] = {
            "acc_mean": round(float(np.mean(da)), 2),
            "acc_sd": round(float(np.std(da)), 2),
            "bal_mean": round(float(np.mean(db)), 2),
            "bal_sd": round(float(np.std(db)), 2),
        }
    for c_idx, cname in enumerate(class_names):
        summary["per_class_key"][cname] = {}
        for cond in ("Orig_full", "Orig_32", "LuminanceFloor", "MeanTint", "Grayscale"):
            vals = [r[cond]["per_class"][c_idx] for r in split_runs]
            summary["per_class_key"][cname][cond] = [round(float(np.mean(vals)), 1), round(float(np.std(vals)), 1)]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "examples/outputs/colour_reliance_multisplit.json"))
    args = parser.parse_args()

    t_start = time.time()
    phikon = BackboneRunner("owkin/phikon", cache_dir=args.cache_dir, local_only=True)
    dinov2 = BackboneRunner("facebook/dinov2-small", cache_dir=args.cache_dir, local_only=True)

    results: dict[str, object] = {"splits": args.splits, "datasets": {}}

    # -------- 1) PathMNIST (3 independent stratified 600/300 splits) --------
    print("\n=== PathMNIST 3-split audit ===", flush=True)
    p_imgs, p_y = load_parquet_images(REPO_ROOT / "examples/data/pathmnist_224_val.parquet", size=224)
    p_runs: dict[str, list] = {m: [] for m in ("Phikon", "DINOv2_small", "ResNet_StandardRGB", "ResNet_ColorJitter")}

    for s in range(args.splits):
        t0 = time.time()
        tr, te = stratified_split(p_y, n_train=600, n_test=300, seed=100 + s)
        tr_im, tr_y = p_imgs[tr], p_y[tr]
        te_im, te_y = p_imgs[te], p_y[te]
        cfs = build_counterfactuals(tr_im, te_im, te_y, seed=s)
        tr_gray = make_grayscale_batch(tr_im)

        for tag, runner in (("Phikon", phikon), ("DINOv2_small", dinov2)):
            z_tr_rgb = runner.encode(tr_im)
            z_tr_gr = runner.encode(tr_gray)
            z_te = {k: runner.encode(cfs[k]) for k in COND_ORDER}
            W, b, mu, sd = fit_l2_logreg(z_tr_rgb, tr_y, len(PATH_CLASSES), class_weighted=False, seed=s)
            run_d = {k: eval_preds(te_y, ((z_te[k] - mu) / sd @ W + b).argmax(axis=1), len(PATH_CLASSES)) for k in COND_ORDER}
            Wg, bg, mug, sdg = fit_l2_logreg(z_tr_gr, tr_y, len(PATH_CLASSES), class_weighted=False, seed=s)
            run_d["GrayProbe_on_Gray"] = eval_preds(te_y, ((z_te["Grayscale"] - mug) / sdg @ Wg + bg).argmax(axis=1), len(PATH_CLASSES))
            p_runs[tag].append(run_d)

        # Compact ResNets at 128x128 on exact same split
        tr_128 = resize_batch(tr_im, 128)
        cfs_128 = {k: resize_batch(v, 128) for k, v in cfs.items()}
        p_runs["ResNet_StandardRGB"].append(
            train_and_eval_resnet(tr_128, tr_y, cfs_128, te_y, len(PATH_CLASSES), colour_jitter=False, class_weighted=False, epochs=14, seed=s)
        )
        p_runs["ResNet_ColorJitter"].append(
            train_and_eval_resnet(tr_128, tr_y, cfs_128, te_y, len(PATH_CLASSES), colour_jitter=True, class_weighted=False, epochs=14, seed=s)
        )
        print(f"  PathMNIST split {s+1}/{args.splits} done in {time.time()-t0:.1f}s", flush=True)

    results["datasets"]["PathMNIST"] = {
        "n_train": 600,
        "n_test": 300,
        "models": {m: summarize_splits(p_runs[m], PATH_CLASSES) for m in p_runs},
    }

    # -------- 2) DermaMNIST (3 independent stratified 699/304 splits) --------
    print("\n=== DermaMNIST 3-split audit ===", flush=True)
    d_imgs, d_y = load_parquet_images(REPO_ROOT / "examples/data/dermamnist_224_val.parquet", size=224)
    d_runs: dict[str, list] = {m: [] for m in ("DINOv2_small", "ResNet_StandardRGB", "ResNet_ColorJitter")}

    for s in range(args.splits):
        t0 = time.time()
        tr, te = stratified_split(d_y, n_train=700, n_test=303, seed=100 + s)
        tr_im, tr_y = d_imgs[tr], d_y[tr]
        te_im, te_y = d_imgs[te], d_y[te]
        cfs = build_counterfactuals(tr_im, te_im, te_y, seed=s)
        tr_gray = make_grayscale_batch(tr_im)

        z_tr_rgb = dinov2.encode(tr_im)
        z_tr_gr = dinov2.encode(tr_gray)
        z_te = {k: dinov2.encode(cfs[k]) for k in COND_ORDER}
        W, b, mu, sd = fit_l2_logreg(z_tr_rgb, tr_y, len(DERMA_CLASSES), class_weighted=True, seed=s)
        run_d = {k: eval_preds(te_y, ((z_te[k] - mu) / sd @ W + b).argmax(axis=1), len(DERMA_CLASSES)) for k in COND_ORDER}
        Wg, bg, mug, sdg = fit_l2_logreg(z_tr_gr, tr_y, len(DERMA_CLASSES), class_weighted=True, seed=s)
        run_d["GrayProbe_on_Gray"] = eval_preds(te_y, ((z_te["Grayscale"] - mug) / sdg @ Wg + bg).argmax(axis=1), len(DERMA_CLASSES))
        d_runs["DINOv2_small"].append(run_d)

        tr_128 = resize_batch(tr_im, 128)
        cfs_128 = {k: resize_batch(v, 128) for k, v in cfs.items()}
        d_runs["ResNet_StandardRGB"].append(
            train_and_eval_resnet(tr_128, tr_y, cfs_128, te_y, len(DERMA_CLASSES), colour_jitter=False, class_weighted=True, epochs=18, seed=s)
        )
        d_runs["ResNet_ColorJitter"].append(
            train_and_eval_resnet(tr_128, tr_y, cfs_128, te_y, len(DERMA_CLASSES), colour_jitter=True, class_weighted=True, epochs=18, seed=s)
        )
        print(f"  DermaMNIST split {s+1}/{args.splits} done in {time.time()-t0:.1f}s", flush=True)

    results["datasets"]["DermaMNIST"] = {
        "n_train": 699,
        "n_test": 304,
        "models": {m: summarize_splits(d_runs[m], DERMA_CLASSES) for m in d_runs},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print crisp summary tables
    print(f"\n=== 3-Split Summary (total {time.time()-t_start:.1f}s) ===", flush=True)
    for ds_name, ds in results["datasets"].items():
        print(f"\n[{ds_name}]", flush=True)
        for m, info in ds["models"].items():
            c = info["conditions"]
            g = info["gaps"]
            print(
                f"  {m:19s}  Orig={c['Orig_full']['bal_mean']:.1f}±{c['Orig_full']['bal_sd']:.1f}  "
                f"Orig32={c['Orig_32']['bal_mean']:.1f}±{c['Orig_32']['bal_sd']:.1f}  "
                f"Floor={c['LuminanceFloor']['bal_mean']:.1f}±{c['LuminanceFloor']['bal_sd']:.1f}  "
                f"Mean={c['MeanTint']['bal_mean']:.1f}±{c['MeanTint']['bal_sd']:.1f}  "
                f"Gray={c['Grayscale']['bal_mean']:.1f}±{c['Grayscale']['bal_sd']:.1f}  "
                f"| BeyondFl={g['BeyondFloor (Orig32 - Floor)']['bal_mean']:+.1f}±{g['BeyondFloor (Orig32 - Floor)']['bal_sd']:.1f}  "
                f"Fl-Gr={g['Floor_vs_Gray (Floor - Gray)']['bal_mean']:+.1f}±{g['Floor_vs_Gray (Floor - Gray)']['bal_sd']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
