#!/usr/bin/env python3
"""Block-by-Block Linear-Probe Accuracy Curves Across Stain Counterfactuals (PathMNIST, 3 Splits).

Directly tests the mechanistic hypothesis raised by CLS cosine depth curves:
Instead of measuring raw CLS cosine distance (which measures representation movement
regardless of classifier direction), this script fits a separate L2-regularised linear
probe on ORIGINAL clinical H&E images at EVERY transformer block k = 1..L, then evaluates
that block-k probe on five exact-luminance test conditions:
  - Orig               : unmodified clinical H&E
  - Grayscale          : exact L*, a* = b* = 0
  - MeanTint           : exact L*, uniform train mean (a*, b*)
  - SyntheticHE_from_L : exact L*, smooth empirical E[a*, b* | L*] learned on train H&E
  - Macenko_SwappedHE  : exact L*, Macenko H and E stain vectors swapped

Evaluated across 3 stratified splits of PathMNIST (600 train / 300 test each) and 5 models:
  - owkin/phikon       (ViT-B/16, 12 blocks, Pathology)
  - owkin/phikon-v2    (ViT-L/16, 24 blocks, Pathology)
  - kaiko              (ViT-B/16, 12 blocks, Pathology)
  - lunit              (ViT-S/16, 12 blocks, Pathology)
  - dinov2-base        (ViT-B/14, 12 blocks, Natural control)

Outputs:
  - JSON results: examples/data/layer_probe_accuracy_results.json
  - Summary figure: docs/assets/fig_layer_probe_accuracy.png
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from colour_reliance_audit import load_parquet_images, stratified_split
from foundation_model_meantint_audit import bal_acc_mc, boot_mc_diff, fit_multiclass_l2_logreg
from stain_coupling_counterfactual_audit import (
    PATH_PARQUET,
    TARGET_MODELS,
    LayerEncoder,
    build_stain_physics_counterfactuals,
)

OUT_JSON = REPO_ROOT / "examples" / "data" / "layer_probe_accuracy_results.json"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig_layer_probe_accuracy.png"

CONDS = ["Orig", "Grayscale", "SyntheticHE_from_L", "MeanTint", "Macenko_SwappedHE"]
SEEDS = (0, 1, 2)


def plot_layer_probe_curves(results: dict, out_path: Path):
    order = ["phikon", "phikon_v2", "kaiko_vitb16", "lunit_dino", "dinov2_base"]
    avail = [k for k in order if k in results]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(3.6 * len(avail), 4.1), sharey=True)
    if len(avail) == 1:
        axes = [axes]

    styles = {
        "Orig":               dict(color="#111827", ls="-",  marker="o", lw=1.9, ms=3.0, label="Orig (real H&E)"),
        "Grayscale":          dict(color="#4b5563", ls="--", marker="s", lw=2.2, ms=3.4, label="Grayscale (no colour)"),
        "SyntheticHE_from_L": dict(color="#2563eb", ls="-.", marker="^", lw=1.8, ms=3.2, label="SyntheticHE_from_L"),
        "MeanTint":           dict(color="#dc2626", ls="-",  marker="D", lw=2.2, ms=3.3, label="MeanTint (uniform pink)"),
        "Macenko_SwappedHE":  dict(color="#7c3aed", ls=":",  marker="v", lw=1.9, ms=3.2, label="Macenko Swapped H<->E"),
    }

    for ax, key in zip(axes, avail):
        r = results[key]
        n_blk = r["n_blocks"]
        xs = np.arange(1, n_blk + 1)
        for cond in CONDS:
            means = np.array(r["mean_acc"][cond])
            stds = np.array(r["std_acc"][cond])
            st = styles[cond]
            ax.plot(xs, means, **st)
            ax.fill_between(xs, means - stds, means + stds, color=st["color"], alpha=0.10, linewidth=0)

        # Mark the LASTING 95%-CI separation: first block k* from which the
        # paired bootstrap 95% CI for (MeanTint - Grayscale) stays strictly < 0
        # for every remaining block k*..n_blk (none if final block CI includes 0)
        ci_arr = r["mt_minus_gray_ci"]  # list of [diff, lo, hi]
        cross_idx = None
        if ci_arr[-1][2] < 0:
            k_star = n_blk - 1
            while k_star > 0 and ci_arr[k_star - 1][2] < 0:
                k_star -= 1
            if k_star > 0:
                cross_idx = k_star + 1
        if cross_idx is not None:
            ax.axvline(cross_idx, color="#dc2626", ls=":", lw=1.2, alpha=0.65)
            x_txt = cross_idx + (0.6 if n_blk == 24 else 0.35)
            ha = "left"
            if cross_idx > 0.50 * n_blk:
                x_txt = cross_idx - (0.6 if n_blk == 24 else 0.35)
                ha = "right"
            lbl_txt = (
                f"Gray > MT (95% CI)\nat blk {cross_idx}"
                if cross_idx == n_blk
                else f"Gray > MT (95% CI)\nfrom blk {cross_idx}"
            )
            ax.text(
                x_txt,
                21.0,
                lbl_txt,
                fontsize=7.4,
                color="#991b1b",
                va="bottom",
                ha=ha,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.84),
            )

        dom_tag = "Pathology" if r["domain"] == "Pathology" else "Natural"
        title_col = "#111827" if r["domain"] == "Pathology" else "#0f766e"
        ax.set_title(f"{r['label']}\n[{dom_tag}]", fontsize=9.2, fontweight="bold", color=title_col)
        ax.set_xlabel(f"Transformer block (1..{n_blk})", fontsize=8.8)
        ax.set_xlim(1, n_blk)
        ax.set_xticks([1, n_blk // 3, (2 * n_blk) // 3, n_blk])
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Block-k RGB linear-probe\nbalanced accuracy (%)", fontsize=9.5)
    axes[0].set_ylim(18, 103)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=False,
        fontsize=8.6,
    )
    fig.suptitle(
        "PathMNIST (3 splits, 600 train / 300 test): RGB-trained linear probe fitted at every block",
        fontsize=10.8,
        fontweight="bold",
        y=1.08,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure to {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="phikon,kaiko_vitb16,lunit_dino,dinov2_base,phikon_v2")
    ap.add_argument("--cache-dir", type=str, default=CACHE_DEFAULT)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        results = json.loads(OUT_JSON.read_text())
        plot_layer_probe_curves(results, OUT_FIG)
        return

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print("Loading PathMNIST 224x224...", flush=True)
    imgs, labels = load_parquet_images(PATH_PARQUET, size=224)

    # Pre-build deterministic stain counterfactuals per split (train-only fitting)
    split_data = {}
    for seed in seeds:
        print(f"\nBuilding counterfactuals for seed={seed}...", flush=True)
        tr_idx, te_idx = stratified_split(labels, 600, 300, seed=seed)
        cfs_all = build_stain_physics_counterfactuals(imgs[tr_idx], imgs[te_idx])
        split_data[seed] = {
            "tr_imgs": imgs[tr_idx],
            "tr_y": labels[tr_idx],
            "te_y": labels[te_idx],
            "te_cfs": {c: cfs_all[c] for c in CONDS},
        }

    results = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text())
        except Exception:
            results = {}

    spec_map = {s["key"]: s for s in TARGET_MODELS}
    for key in wanted:
        spec = spec_map[key]
        t0 = time.time()
        print(f"\n==================== {spec['label']} ====================", flush=True)
        enc = LayerEncoder(spec, args.cache_dir)

        per_seed_acc = {c: [] for c in CONDS}
        pooled_y = []
        pooled_preds = None
        n_blk = None

        for seed in seeds:
            sd = split_data[seed]
            bs = 16 if key == "phikon_v2" else 32
            tr_final, tr_layers = enc.encode_with_layers(sd["tr_imgs"], batch_size=bs)
            if spec["backend"] == "timm":
                tr_layers[-1] = tr_final
            n_blk = tr_layers.shape[0]
            if pooled_preds is None:
                pooled_preds = {c: [[] for _ in range(n_blk)] for c in CONDS}

            te_layers_by_cond = {}
            for cond in CONDS:
                te_final, te_layers = enc.encode_with_layers(sd["te_cfs"][cond], batch_size=bs)
                if spec["backend"] == "timm":
                    te_layers[-1] = te_final
                te_layers_by_cond[cond] = te_layers

            seed_accs = {c: [] for c in CONDS}
            for bi in range(n_blk):
                W, b, mu, sd_norm = fit_multiclass_l2_logreg(tr_layers[bi], sd["tr_y"], 9, seed=seed)
                for cond in CONDS:
                    Z = (te_layers_by_cond[cond][bi] - mu) / sd_norm
                    pr = (Z @ W + b).argmax(1)
                    seed_accs[cond].append(float(bal_acc_mc(sd["te_y"], pr, 9)))
                    pooled_preds[cond][bi].append(pr)
            for cond in CONDS:
                per_seed_acc[cond].append(seed_accs[cond])
            pooled_y.append(sd["te_y"])
            print(
                f"  seed={seed} | blk 1: Orig={seed_accs['Orig'][0]:.1f} Gray={seed_accs['Grayscale'][0]:.1f} "
                f"MT={seed_accs['MeanTint'][0]:.1f} Syn={seed_accs['SyntheticHE_from_L'][0]:.1f} | "
                f"blk {n_blk}: Orig={seed_accs['Orig'][-1]:.1f} Gray={seed_accs['Grayscale'][-1]:.1f} "
                f"MT={seed_accs['MeanTint'][-1]:.1f} Syn={seed_accs['SyntheticHE_from_L'][-1]:.1f}",
                flush=True,
            )

        y_all = np.concatenate(pooled_y)
        mean_acc = {}
        std_acc = {}
        for cond in CONDS:
            arr = np.array(per_seed_acc[cond])  # (n_seeds, n_blk)
            mean_acc[cond] = [round(float(x), 2) for x in arr.mean(axis=0)]
            std_acc[cond] = [round(float(x), 2) for x in arr.std(axis=0)]

        # Block-by-block paired bootstrap CIs for MT - Gray and Syn - Gray (pooled across splits)
        mt_minus_gray_ci = []
        syn_minus_gray_ci = []
        for bi in range(n_blk):
            p_g = np.concatenate(pooled_preds["Grayscale"][bi])
            p_m = np.concatenate(pooled_preds["MeanTint"][bi])
            p_s = np.concatenate(pooled_preds["SyntheticHE_from_L"][bi])
            b_mg = boot_mc_diff(y_all, p_m, p_g, 9, n_boot=1000, seed=100 + bi)
            b_sg = boot_mc_diff(y_all, p_s, p_g, 9, n_boot=1000, seed=200 + bi)
            mt_minus_gray_ci.append([b_mg["diff"], b_mg["ci_low"], b_mg["ci_high"]])
            syn_minus_gray_ci.append([b_sg["diff"], b_sg["ci_low"], b_sg["ci_high"]])

        results[key] = {
            "label": spec["label"],
            "domain": spec["domain"],
            "n_blocks": int(n_blk),
            "seeds": seeds,
            "mean_acc": mean_acc,
            "std_acc": std_acc,
            "mt_minus_gray_ci": mt_minus_gray_ci,
            "syn_minus_gray_ci": syn_minus_gray_ci,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))

        print(f"  Summary (3-split mean MT - Gray by block):", flush=True)
        for bi in range(n_blk):
            d_mg, lo_mg, hi_mg = mt_minus_gray_ci[bi]
            d_sg, lo_sg, hi_sg = syn_minus_gray_ci[bi]
            print(
                f"    blk {bi+1:2d}: Orig={mean_acc['Orig'][bi]:5.1f} | Gray={mean_acc['Grayscale'][bi]:5.1f} | "
                f"MT={mean_acc['MeanTint'][bi]:5.1f} ({d_mg:+5.1f} [{lo_mg:+5.1f},{hi_mg:+5.1f}]) | "
                f"Syn={mean_acc['SyntheticHE_from_L'][bi]:5.1f} ({d_sg:+5.1f}) | Swap={mean_acc['Macenko_SwappedHE'][bi]:5.1f}",
                flush=True,
            )
        print(f"  Completed {key} in {time.time() - t0:.1f}s.", flush=True)

    plot_layer_probe_curves(results, OUT_FIG)


if __name__ == "__main__":
    main()
