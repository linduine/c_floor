#!/usr/bin/env python3
"""Check Whether `MeanTint < Grayscale` Persists Beyond Frozen Linear Probes.

Compares three classifier heads trained strictly on unmodified RGB PathMNIST
training images (`seed = 0`, 600 train / 300 test, 9 classes) on `owkin/phikon`
(iBOT, ViT-B/16) and `kaiko` (DINOv2, ViT-B/16):

  1. Frozen Linear Probe      : L2 multinomial logistic regression on CLS embeddings
  2. Frozen 2-Layer MLP Probe : 768 -> 256 -> LayerNorm -> GELU -> Dropout(0.2) -> 9
  3. Partial Fine-Tune (2 blks): Unfreezes the last 2 transformer blocks (blocks 10-11)
                                + final LayerNorm + linear head, trained end-to-end
                                with AdamW (lr=5e-5 on blocks, 1e-3 on head, 10 epochs)
                                using exact cached block-10 input tokens (zero
                                approximation, mathematically identical to full
                                backprop through blocks 10-11).

Evaluated on `Orig`, `MeanTint`, and `Grayscale` with 2,000-resample paired
bootstrap 95% CIs on `MeanTint - Grayscale`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

CACHE_DEFAULT = "/Users/nina/.gemini/antigravity/brain/6aa62a1b-625f-4f61-8aa0-1b4596b39891/scratch/hf_cache"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", CACHE_DEFAULT)
os.environ.setdefault("HF_HUB_CACHE", CACHE_DEFAULT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from c_floor.color import to_lab
from colour_reliance_audit import load_parquet_images, make_grayscale_batch, stratified_split
from foundation_model_meantint_audit import (
    bal_acc_mc,
    boot_mc_diff,
    fit_multiclass_l2_logreg,
    make_meantint_batch,
)

PATH_PARQUET = REPO_ROOT / "examples" / "data" / "pathmnist_224_val.parquet"
OUT_JSON = REPO_ROOT / "examples" / "data" / "nonlinear_finetune_audit.json"


def train_mlp_probe(X_tr: np.ndarray, y_tr: np.ndarray, n_cls: int = 9, epochs: int = 80, seed: int = 0):
    torch.manual_seed(seed)
    mu = X_tr.mean(0, keepdims=True)
    sd = np.where(X_tr.std(0, keepdims=True) < 1e-6, 1.0, X_tr.std(0, keepdims=True))
    Xt = torch.from_numpy((X_tr - mu) / sd).float()
    yt = torch.from_numpy(y_tr).long()

    net = nn.Sequential(
        nn.Linear(Xt.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, n_cls),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            F.cross_entropy(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    net.eval()
    return net, mu, sd


@torch.inference_mode()
def pred_mlp(net, mu, sd, X: np.ndarray) -> np.ndarray:
    Xt = torch.from_numpy((X - mu) / sd).float()
    return net(Xt).argmax(1).numpy()


def run_phikon_or_kaiko(kind: str, tr_imgs: np.ndarray, tr_y: np.ndarray, te_conds: dict[str, np.ndarray], te_y: np.ndarray, cache_dir: str, seed: int = 0):
    t0 = time.time()
    if kind == "phikon":
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained("owkin/phikon", cache_dir=cache_dir, local_files_only=True)
        model = AutoModel.from_pretrained("owkin/phikon", cache_dir=cache_dir, local_files_only=True).eval()
        mean = torch.tensor(proc.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(proc.image_std, dtype=torch.float32).view(1, 3, 1, 1)

        @torch.inference_mode()
        def extract_b10_and_cls(imgs_u8: np.ndarray, bs: int = 32):
            b10s, clss = [], []
            for i in range(0, len(imgs_u8), bs):
                b = (torch.from_numpy(imgs_u8[i : i + bs]).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                out = model(pixel_values=b, output_hidden_states=True)
                # hidden_states[10] is exact input to transformer layer 10 (blocks 10 & 11 are last 2)
                b10s.append(out.hidden_states[10].cpu())
                clss.append(out.last_hidden_state[:, 0, :].cpu().numpy())
            return torch.cat(b10s, dim=0), np.concatenate(clss, axis=0)

        def build_tail():
            blk10 = copy.deepcopy(model.layers[10])
            blk11 = copy.deepcopy(model.layers[11])
            norm = copy.deepcopy(model.layernorm)
            head = nn.Linear(768, 9)

            class Tail(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.b10, self.b11, self.norm, self.head = blk10, blk11, norm, head

                def forward(self, x):
                    h = self.b10(x)
                    h = h[0] if isinstance(h, tuple) else h
                    h = self.b11(h)
                    h = h[0] if isinstance(h, tuple) else h
                    return self.head(self.norm(h)[:, 0, :])

            return Tail()

    else:
        import timm

        model = timm.create_model(
            "hf-hub:1aurent/vit_base_patch16_224.kaiko_ai_towards_large_pathology_fms",
            pretrained=True,
            num_classes=0,
        ).eval()
        cfg = timm.data.resolve_model_data_config(model)
        mean = torch.tensor(cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)

        @torch.inference_mode()
        def extract_b10_and_cls(imgs_u8: np.ndarray, bs: int = 32):
            b10s, clss = [], []
            for i in range(0, len(imgs_u8), bs):
                b = (torch.from_numpy(imgs_u8[i : i + bs]).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
                # Exact forward up to block 10
                x = model.patch_embed(b)
                x = model._pos_embed(x)
                x = model.patch_drop(x)
                x = model.norm_pre(x)
                for bi in range(10):
                    x = model.blocks[bi](x)
                b10s.append(x.cpu())
                y = model.blocks[10](x)
                y = model.blocks[11](y)
                y = model.norm(y)
                clss.append(y[:, 0, :].cpu().numpy())
            return torch.cat(b10s, dim=0), np.concatenate(clss, axis=0)

        def build_tail():
            blk10 = copy.deepcopy(model.blocks[10])
            blk11 = copy.deepcopy(model.blocks[11])
            norm = copy.deepcopy(model.norm)
            head = nn.Linear(768, 9)

            class Tail(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.b10, self.b11, self.norm, self.head = blk10, blk11, norm, head

                def forward(self, x):
                    h = self.b11(self.b10(x))
                    return self.head(self.norm(h)[:, 0, :])

            return Tail()

    print(f"\n==================== {kind} (Linear vs. MLP vs. Last-2-Blocks Fine-Tune) ====================", flush=True)
    b10_tr, cls_tr = extract_b10_and_cls(tr_imgs)
    b10_te, cls_te = {}, {}
    for c, arr in te_conds.items():
        b10_te[c], cls_te[c] = extract_b10_and_cls(arr)
    print(f"  Extracted frozen prefix tokens in {time.time() - t0:.1f}s (b10_tr={tuple(b10_tr.shape)})", flush=True)

    # 1. Frozen Linear Probe
    W, b, mu, sd = fit_multiclass_l2_logreg(cls_tr, tr_y, 9, seed=seed)
    p_lin = {c: (((cls_te[c] - mu) / sd) @ W + b).argmax(1) for c in te_conds}

    # 2. Frozen 2-Layer MLP Probe
    mlp, m_mu, m_sd = train_mlp_probe(cls_tr, tr_y, n_cls=9, epochs=80, seed=seed)
    p_mlp = {c: pred_mlp(mlp, m_mu, m_sd, cls_te[c]) for c in te_conds}

    # 3. Partial End-to-End Fine-Tune (Last 2 Transformer Blocks + Norm + Linear Head)
    torch.manual_seed(seed)
    tail = build_tail()
    opt = torch.optim.AdamW(
        [
            {"params": list(tail.b10.parameters()) + list(tail.b11.parameters()) + list(tail.norm.parameters()), "lr": 5e-5, "weight_decay": 1e-2},
            {"params": list(tail.head.parameters()), "lr": 1e-3, "weight_decay": 1e-2},
        ]
    )
    epochs_ft = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_ft)
    yt = torch.from_numpy(tr_y).long()
    t_ft = time.time()
    tail.train()
    for ep in range(epochs_ft):
        perm = torch.randperm(len(b10_tr))
        for i in range(0, len(b10_tr), 32):
            idx = perm[i : i + 32]
            opt.zero_grad()
            F.cross_entropy(tail(b10_tr[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    tail.eval()
    print(f"  Fine-tuned last 2 blocks ({epochs_ft} epochs) in {time.time() - t_ft:.1f}s", flush=True)

    p_ft = {}
    with torch.inference_mode():
        for c in te_conds:
            preds = []
            for i in range(0, len(b10_te[c]), 32):
                preds.append(tail(b10_te[c][i : i + 32]).argmax(1).numpy())
            p_ft[c] = np.concatenate(preds)

    res = {}
    for hname, pdict in (("LinearProbe", p_lin), ("MLP_2Layer", p_mlp), ("FineTune_Last2Blocks", p_ft)):
        accs = {c: round(bal_acc_mc(te_y, pdict[c], 9), 2) for c in te_conds}
        ci = boot_mc_diff(te_y, pdict["MeanTint"], pdict["Grayscale"], 9, n_boot=2000, seed=0)
        res[hname] = {"bal_acc": accs, "MT_minus_Gray_ci": ci}
        print(
            f"  [{hname:20s}] Orig={accs['Orig']:.1f}% | MeanTint={accs['MeanTint']:.1f}% | Gray={accs['Grayscale']:.1f}% | "
            f"MT-Gray={ci['diff']:+.1f}% [{ci['ci_low']:+.1f}, {ci['ci_high']:+.1f}]",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=CACHE_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    imgs, labels = load_parquet_images(PATH_PARQUET, size=224)
    tr_idx, te_idx = stratified_split(labels, 600, 300, seed=args.seed)
    tr_imgs, tr_y = imgs[tr_idx], labels[tr_idx]
    te_imgs, te_y = imgs[te_idx], labels[te_idx]

    tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in tr_imgs])
    ma, mb = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())
    te_conds = {
        "Orig": te_imgs,
        "MeanTint": make_meantint_batch(te_imgs, ma, mb),
        "Grayscale": make_grayscale_batch(te_imgs),
    }

    out = {}
    for kind in ("phikon", "kaiko"):
        out[kind] = run_phikon_or_kaiko(kind, tr_imgs, tr_y, te_conds, te_y, args.cache_dir, seed=args.seed)

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
