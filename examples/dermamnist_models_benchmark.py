#!/usr/bin/env python3
"""Evaluate real neural-network reconstruction models on DermaMNIST (224x224) with c_floor.

Compares three real models on the same 303 held-out HAM10000 dermoscopy lesions:
  1. TAESD (madebyollin/taesd):
       Pretrained Stable Diffusion distilled VAE (zero medical fine-tuning).
       Tests how well an off-the-shelf diffusion latent bottleneck preserves
       diagnostic lesion colour vs. lightness.
  2. DermaConvAE (trained on DermaMNIST train split, RGB MSE loss):
       Compact convolutional bottleneck autoencoder (classic medical
       reconstruction / anomaly-detection architecture).
  3. Gray2ColorUNet (trained on DermaMNIST train split, grayscale -> RGB):
       Sees ONLY grayscale structure/borders and learns to predict colour from
       lesion morphology — directly testing semantic/structural colour inference
       against c_floor's 7-class diagnostic SemanticFloor.

Usage:
    .venv/bin/python examples/dermamnist_models_benchmark.py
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
import torch.nn as nn
from diffusers import AutoencoderTiny
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader, TensorDataset

import c_floor
from c_floor import (
    CHANNELS,
    SemanticFloor,
    delta_e,
    evaluate_families,
    hue_error,
    luma,
    to_lab,
)
from c_floor.viz import plot_family_comparison

OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"
DERMA_PARQUET = DATA_DIR / "dermamnist_224_val.parquet"
TAESD_DIR = DATA_DIR / "taesd"

DERMA_LABELS = {
    0: "actinic keratoses",
    1: "basal cell carcinoma",
    2: "benign keratosis",
    3: "dermatofibroma",
    4: "melanoma",
    5: "melanocytic nevi",
    6: "vascular lesions",
}


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels).ravel().astype(int)
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def compute_mean_ssim(gt_imgs: np.ndarray, pred_imgs: np.ndarray) -> float:
    return float(
        np.mean([ssim(luma(g), luma(p), data_range=1.0) for g, p in zip(gt_imgs, pred_imgs)])
    )


class DermaConvAE(nn.Module):
    """Compact 16x spatial-bottleneck convolutional autoencoder (RGB -> RGB)."""

    def __init__(self, bottleneck_ch: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 64
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),  # 32
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(inplace=True),  # 16
            nn.Conv2d(48, bottleneck_ch, 3, stride=2, padding=1),              # 8
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(bottleneck_ch, 48, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class Gray2ColorUNet(nn.Module):
    """Compact U-Net mapping 1-channel grayscale luminance -> 3-channel RGB."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.enc3 = nn.Sequential(nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.up3 = nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1)
        self.dec3 = nn.Sequential(nn.Conv2d(96, 48, 3, padding=1), nn.ReLU(inplace=True))
        self.up2 = nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1)
        self.dec2 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Conv2d(16, 3, 1), nn.Sigmoid())

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(gray)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        m = self.mid(e3)
        d3 = self.dec3(torch.cat([self.up3(m), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


@torch.no_grad()
def run_taesd(test_imgs: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    print("Loading pretrained Stable Diffusion Tiny VAE (madebyollin/taesd)...", flush=True)
    src = str(TAESD_DIR) if TAESD_DIR.exists() else "madebyollin/taesd"
    vae = AutoencoderTiny.from_pretrained(src, torch_dtype=torch.float32).to(device)
    vae.eval()
    x = torch.from_numpy(test_imgs.transpose(0, 3, 1, 2).astype(np.float32))
    outs = []
    t0 = time.time()
    for i in range(0, len(x), batch_size):
        batch = x[i : i + batch_size].to(device) * 2.0 - 1.0  # [-1, 1] for diffusers
        latents = vae.encode(batch).latents
        rec = vae.decode(latents).sample
        rec = ((rec + 1.0) * 0.5).clamp(0.0, 1.0).cpu().numpy()
        outs.append(rec.transpose(0, 2, 3, 1))
    print(f"  [TAESD] encoded/decoded {len(x)} images in {time.time()-t0:.1f}s", flush=True)
    return np.concatenate(outs, axis=0).astype(np.float64)


def train_and_predict_convae(
    train_imgs: np.ndarray, test_imgs: np.ndarray, device: torch.device, epochs: int = 12
) -> np.ndarray:
    torch.manual_seed(0)
    x_tr = torch.from_numpy(train_imgs.transpose(0, 3, 1, 2).astype(np.float32))
    x_te = torch.from_numpy(test_imgs.transpose(0, 3, 1, 2).astype(np.float32))
    loader = DataLoader(TensorDataset(x_tr), batch_size=32, shuffle=True)

    model = DermaConvAE(bottleneck_ch=8).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    t0 = time.time()
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(xb)
        if (ep + 1) in (1, 6, epochs):
            print(f"  [DermaConvAE] epoch {ep+1:2d}/{epochs}  MSE={tot/len(x_tr):.5f}  ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_te), 32):
            rec = model(x_te[i : i + 32].to(device)).clamp(0.0, 1.0).cpu().numpy()
            outs.append(rec.transpose(0, 2, 3, 1))
    return np.concatenate(outs, axis=0).astype(np.float64)


def train_and_predict_gray2color(
    train_imgs: np.ndarray, test_imgs: np.ndarray, device: torch.device, epochs: int = 12
) -> np.ndarray:
    torch.manual_seed(0)
    g_tr = np.stack([luma(im) for im in train_imgs])[:, None, :, :].astype(np.float32)
    g_te = np.stack([luma(im) for im in test_imgs])[:, None, :, :].astype(np.float32)
    y_tr = train_imgs.transpose(0, 3, 1, 2).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(g_tr), torch.from_numpy(y_tr)),
        batch_size=32,
        shuffle=True,
    )
    model = Gray2ColorUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.L1Loss()

    t0 = time.time()
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for gb, yb in loader:
            gb, yb = gb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(gb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(gb)
        if (ep + 1) in (1, 6, epochs):
            print(f"  [Gray2ColorUNet] epoch {ep+1:2d}/{epochs}  L1={tot/len(g_tr):.5f}  ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    outs = []
    g_te_t = torch.from_numpy(g_te)
    with torch.no_grad():
        for i in range(0, len(g_te_t), 32):
            rec = model(g_te_t[i : i + 32].to(device)).clamp(0.0, 1.0).cpu().numpy()
            outs.append(rec.transpose(0, 2, 3, 1))
    return np.concatenate(outs, axis=0).astype(np.float64)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = pick_device()
    print(f"Running real-model DermaMNIST benchmark on device={device}", flush=True)

    table = pq.read_table(DERMA_PARQUET)
    raw_labels = [int(x[0]) for x in table.column("label").to_pylist()]
    raw_imgs = [
        np.asarray(
            Image.open(io.BytesIO(entry["bytes"])).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
        / 255.0
        for entry in table.column("image").to_pylist()
    ]
    all_imgs = np.stack(raw_imgs)
    all_labels = np.asarray(raw_labels, dtype=int)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(all_imgs), size=650, replace=False)
    tr_idx, te_idx = pick[:500], pick[500:650]
    train_imgs, train_labels = all_imgs[tr_idx], all_labels[tr_idx]
    test_imgs, test_labels = all_imgs[te_idx], all_labels[te_idx]

    n_classes = len(DERMA_LABELS)
    X_train = one_hot(train_labels, n_classes)
    X_test = one_hot(test_labels, n_classes)

    print(f"Fitting 7-class diagnostic SemanticFloor on {len(train_imgs)} training lesions...", flush=True)
    floor = SemanticFloor(grid_size=32, squint=0.02, seed=0).fit(X_train, images=train_imgs)
    floor_masks = floor.predict_masks(X_test)

    preds_by_model = {
        "TAESD (pretrained SD VAE)": run_taesd(test_imgs, device=device, batch_size=16),
        "DermaConvAE (trained RGB MSE)": train_and_predict_convae(train_imgs, test_imgs, device=device, epochs=10),
        "Gray2ColorUNet (trained gray->RGB)": train_and_predict_gray2color(train_imgs, test_imgs, device=device, epochs=10),
    }

    gt_lab = np.stack([to_lab(c_floor.squint_grid(im, 32)).reshape(-1, 3) for im in test_imgs])
    summary = {"device": str(device), "n_train": len(train_imgs), "n_test": len(test_imgs), "models": {}}

    print(f"\n=== Real Neural Models on DermaMNIST (128x128, n={len(test_imgs)}): SSIM vs c_floor (2-way ID) ===")
    header = f"{'Model':36s} {'SSIM':>6s} {'dE00':>6s} {'HueErr':>7s} | " + " ".join(
        f"{ch:>7s}" for ch in CHANNELS
    )
    print(header)
    print("-" * len(header))

    for name, preds in preds_by_model.items():
        mean_ssim = compute_mean_ssim(test_imgs, preds)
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
        tw = [rep["channels"][ch]["model"]["two_way"] for ch in CHANNELS]
        print(
            f"{name:36s} {mean_ssim:6.3f} {mean_de:6.2f} {mean_hue:6.1f}° | "
            + " ".join(f"{v:7.3f}" for v in tw)
        )
        summary["models"][name] = {
            "grayscale_ssim": mean_ssim,
            "mean_delta_e00": mean_de,
            "mean_hue_error_deg": mean_hue,
            "channels": {
                ch: {
                    "model_two_way": rep["channels"][ch]["model"]["two_way"],
                    "floor_two_way": rep["channels"][ch]["floor"]["two_way"],
                    "model_matched_iou": rep["channels"][ch]["model"]["matched_iou_mean"],
                    "floor_matched_iou": rep["channels"][ch]["floor"]["matched_iou_mean"],
                    "adv_two_way": rep["channels"][ch]["advantage_over_floor"]["two_way"],
                }
                for ch in CHANNELS
            },
        }

    first = next(iter(summary["models"].values()))
    floor_tw = [first["channels"][ch]["floor_two_way"] for ch in CHANNELS]
    print(
        f"{'Diagnostic SemanticFloor (labels)':36s} {'—':>6s} {'—':>6s} {'—':>7s} | "
        + " ".join(f"{v:7.3f}" for v in floor_tw)
    )

    # Diagnostic melanoma comparison figure
    mel_idx = np.flatnonzero(test_labels == 4)
    pick_i = int(mel_idx[0]) if len(mel_idx) else 0
    pick_cls = DERMA_LABELS[int(test_labels[pick_i])]
    fig_path = OUT_DIR / "dermamnist_real_models_diagnostic.png"
    fig = plot_family_comparison(
        [
            test_imgs[pick_i],
            preds_by_model["TAESD (pretrained SD VAE)"][pick_i],
            preds_by_model["DermaConvAE (trained RGB MSE)"][pick_i],
            preds_by_model["Gray2ColorUNet (trained gray->RGB)"][pick_i],
        ],
        [
            f"Original\n({pick_cls})",
            "TAESD\n(pretrained SD VAE)",
            "DermaConvAE\n(trained RGB MSE)",
            "Gray2ColorUNet\n(trained gray->RGB)",
        ],
        grid_size=32,
        squint=0.02,
        save_path=fig_path,
    )
    plt.close(fig)

    json_path = OUT_DIR / "dermamnist_real_models_results.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved figure  -> {fig_path}")
    print(f"Saved results -> {json_path}")


if __name__ == "__main__":
    main()
