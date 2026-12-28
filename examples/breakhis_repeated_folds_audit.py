#!/usr/bin/env python3
"""BreakHis 200x Repeated-Fold Stability Audit (5 Independent Random 3-Fold Splits, 81 Patients).

Quantifies fold-assignment variance on BreakHis 200x (81 unique patients, 1,182 images)
across 5 independent random stratified 3-fold patient-disjoint splits (15 folds total),
strictly leak-free:
  - Orig and Grayscale embeddings are computed once per model (2 x 1,182 images).
  - For every repeat r in 0..4 and every fold f in 0..2, test-fold MeanTint (a*, b*) is
    fitted strictly on that fold's training patients and encoded on the held-out test fold
    (5 x 1,182 images total per model).
  - Reports per-repeat OOF balanced accuracy, Benign/Malignant recalls (R0/R1), and
    mean +/- SD + [min, max] across the 5 independent 3-fold splits for both 2-class and 8-class.

Outputs:
  - JSON results: examples/data/breakhis_repeated_folds.json
  - Summary figure: docs/assets/fig_breakhis_repeated_folds.png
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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from c_floor.color import to_lab
from colour_reliance_audit import make_grayscale_batch
from foundation_model_meantint_audit import (
    MODELS,
    UnifiedEncoder,
    bal_acc_mc,
    fit_multiclass_l2_logreg,
    make_meantint_batch,
)
from breakhis_6model_meantint_audit import (
    BREAKHIS_ZIP,
    SUBTYPES,
    load_breakhis,
)

OUT_JSON = REPO_ROOT / "examples" / "data" / "breakhis_repeated_folds.json"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig_breakhis_repeated_folds.png"


def make_random_3_stratified_patient_folds(y8: np.ndarray, patients: np.ndarray, seed: int) -> list[set[str]]:
    """Assign each of 81 unique patients to 1 of 3 folds, randomly shuffled within each primary subtype."""
    rng = np.random.default_rng(seed)
    folds = [set(), set(), set()]
    assigned: set[str] = set()
    for s in range(len(SUBTYPES)):
        ps = [p for p in sorted(set(patients[y8 == s].tolist())) if p not in assigned]
        rng.shuffle(ps)
        offset = int(rng.integers(0, 3))
        for idx, p in enumerate(ps):
            folds[(idx + offset) % 3].add(p)
            assigned.add(p)
    assert not (folds[0] & folds[1]) and not (folds[0] & folds[2]) and not (folds[1] & folds[2])
    assert len(assigned) == len(np.unique(patients))
    return folds


def plot_repeated_folds(results: dict, out_path: Path):
    keys = [m["key"] for m in MODELS if m["key"] in results]
    if not keys:
        return
    labels = [m["label"] for m in MODELS if m["key"] in results]
    is_path = [m["domain"] == "Pathology" for m in MODELS if m["key"] in results]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)
    y_pos = np.arange(len(keys))

    for ax, tkey, title, xlims in [
        (axes[0], "eight_class", "BreakHis 8-Class Subtypes\nMeanTint − Grayscale across 5 Random 3-Fold Splits", (-18, 18)),
        (axes[1], "two_class", "BreakHis 2-Class Benign vs. Malignant\nMeanTint − Grayscale across 5 Random 3-Fold Splits", (-32, 22)),
    ]:
        ax.axvline(0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
        for i, k in enumerate(keys):
            d = results[k][tkey]
            vals = np.array(d["repeat_mt_minus_gray"], dtype=float)
            mu = float(vals.mean())
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            all_neg = bool(np.all(vals < 0))
            col = "#b91c1c" if all_neg else ("#047857" if is_path[i] else "#2563eb")
            # Individual repeat dots with tiny vertical jitter
            jit = np.linspace(-0.14, 0.14, len(vals))
            ax.scatter(vals, i + jit, color=col, alpha=0.55, s=28, zorder=3, edgecolors="white", linewidths=0.4)
            ax.errorbar(mu, i, xerr=sd, fmt="D", color=col, capsize=4, markersize=6.5, linewidth=2.0, zorder=4)
            hi_txt = max(float(vals.max()), mu + sd)
            ax.text(
                hi_txt + 0.7,
                i,
                f"{mu:+.1f} ± {sd:.1f}%  [{vals.min():+.1f}, {vals.max():+.1f}]",
                va="center",
                fontsize=8.0,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.2)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Balanced accuracy difference (percentage points)")
        ax.set_xlim(*xlims)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].invert_yaxis()

    plt.suptitle("BreakHis 200× Fold-Assignment Sensitivity (81 Unique Patients, 5 Independent 3-Fold Splits)", fontsize=11.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure to {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=CACHE_DEFAULT)
    ap.add_argument("--models", type=str, default="phikon,kaiko_vitb16,lunit_dino,dinov2_base,dinov2_small,phikon_v2")
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        results = json.loads(OUT_JSON.read_text())
        plot_repeated_folds(results, OUT_FIG)
        return

    print("Loading BreakHis 200x (81 unique patients)...", flush=True)
    imgs, y8, y2, pats = load_breakhis(BREAKHIS_ZIP, mag="200", max_per_patient=15, seed=42)
    gray_imgs = make_grayscale_batch(imgs)
    # Precompute per-image mean (a*, b*) once so computing fold train MeanTint is instant
    img_ab = np.stack([to_lab(im)[..., 1:3].mean(axis=(0, 1)) for im in imgs])

    # Pre-generate 5 independent stratified 3-fold splits + their leak-free OOF MeanTint image arrays
    repeats = []
    for r in range(args.n_repeats):
        folds = make_random_3_stratified_patient_folds(y8, pats, seed=1000 + r)
        mt_oof = np.empty_like(imgs)
        for fi, fp in enumerate(folds):
            val_m = np.isin(pats, list(fp))
            tr_m = ~val_m
            ma, mb = float(img_ab[tr_m, 0].mean()), float(img_ab[tr_m, 1].mean())
            mt_oof[val_m] = make_meantint_batch(imgs[val_m], ma, mb)
        repeats.append({"seed": 1000 + r, "folds": folds, "mt_oof": mt_oof})
    print(f"Prepared {args.n_repeats} independent leak-free 3-fold splits across {len(np.unique(pats))} patients.", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"meta": {"n_images": int(len(imgs)), "n_patients": int(len(np.unique(pats))), "n_repeats": args.n_repeats}}
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    spec_map = {m["key"]: m for m in MODELS}

    for k in wanted:
        spec = spec_map[k]
        t0 = time.time()
        bs = 16 if "v2" in k else 32
        print(f"\n==================== {spec['label']} ({args.n_repeats} repeats) ====================", flush=True)
        enc = UnifiedEncoder(spec, args.cache_dir)
        emb_orig = enc.encode(imgs, batch_size=bs)
        emb_gray = enc.encode(gray_imgs, batch_size=bs)

        emb_mt_repeats = [enc.encode(rep["mt_oof"], batch_size=bs) for rep in repeats]

        out_m = {"spec": spec}
        for tkey, y_tgt, n_cls in [("eight_class", y8, 8), ("two_class", y2, 2)]:
            rep_orig, rep_gray, rep_mt, rep_diff = [], [], [], []
            rep_r0_mt, rep_r1_mt, rep_r0_gr, rep_r1_gr = [], [], [], []
            for r_idx, rep in enumerate(repeats):
                emb_mt = emb_mt_repeats[r_idx]
                p_o = np.empty_like(y_tgt)
                p_g = np.empty_like(y_tgt)
                p_m = np.empty_like(y_tgt)
                for fi, fp in enumerate(rep["folds"]):
                    val_m = np.isin(pats, list(fp))
                    tr_m = ~val_m
                    W, b, mu, sd = fit_multiclass_l2_logreg(emb_orig[tr_m], y_tgt[tr_m], n_cls, seed=10 * r_idx + fi)
                    p_o[val_m] = (((emb_orig[val_m] - mu) / sd) @ W + b).argmax(1)
                    p_g[val_m] = (((emb_gray[val_m] - mu) / sd) @ W + b).argmax(1)
                    p_m[val_m] = (((emb_mt[val_m] - mu) / sd) @ W + b).argmax(1)
                ao = float(bal_acc_mc(y_tgt, p_o, n_cls))
                ag = float(bal_acc_mc(y_tgt, p_g, n_cls))
                am = float(bal_acc_mc(y_tgt, p_m, n_cls))
                rep_orig.append(round(ao, 2))
                rep_gray.append(round(ag, 2))
                rep_mt.append(round(am, 2))
                rep_diff.append(round(am - ag, 2))
                if n_cls == 2:
                    rep_r0_mt.append(round(float((p_m[y_tgt == 0] == 0).mean() * 100.0), 1))
                    rep_r1_mt.append(round(float((p_m[y_tgt == 1] == 1).mean() * 100.0), 1))
                    rep_r0_gr.append(round(float((p_g[y_tgt == 0] == 0).mean() * 100.0), 1))
                    rep_r1_gr.append(round(float((p_g[y_tgt == 1] == 1).mean() * 100.0), 1))

            arr_d = np.array(rep_diff)
            out_m[tkey] = {
                "repeat_orig": rep_orig,
                "repeat_gray": rep_gray,
                "repeat_mt": rep_mt,
                "repeat_mt_minus_gray": rep_diff,
                "mean_orig": round(float(np.mean(rep_orig)), 2),
                "mean_gray": round(float(np.mean(rep_gray)), 2),
                "mean_mt": round(float(np.mean(rep_mt)), 2),
                "mean_mt_minus_gray": round(float(arr_d.mean()), 2),
                "sd_mt_minus_gray": round(float(arr_d.std(ddof=1)), 2),
                "min_mt_minus_gray": round(float(arr_d.min()), 2),
                "max_mt_minus_gray": round(float(arr_d.max()), 2),
                "n_negative_repeats": int(np.sum(arr_d < 0)),
            }
            if n_cls == 2:
                out_m[tkey]["mean_mt_R0_R1"] = [round(float(np.mean(rep_r0_mt)), 1), round(float(np.mean(rep_r1_mt)), 1)]
                out_m[tkey]["mean_gray_R0_R1"] = [round(float(np.mean(rep_r0_gr)), 1), round(float(np.mean(rep_r1_gr)), 1)]
                out_m[tkey]["repeat_mt_R0"] = rep_r0_mt
            print(
                f"  [{tkey:11s}] Orig={out_m[tkey]['mean_orig']:.1f}% | Gray={out_m[tkey]['mean_gray']:.1f}% | "
                f"MT={out_m[tkey]['mean_mt']:.1f}% | MT-Gray={out_m[tkey]['mean_mt_minus_gray']:+.1f} +/- {out_m[tkey]['sd_mt_minus_gray']:.1f}% "
                f"[{out_m[tkey]['min_mt_minus_gray']:+.1f}, {out_m[tkey]['max_mt_minus_gray']:+.1f}] ({out_m[tkey]['n_negative_repeats']}/{args.n_repeats} neg)"
                + (f" | MT R0/R1={out_m[tkey]['mean_mt_R0_R1']}" if n_cls == 2 else ""),
                flush=True,
            )

        results[k] = out_m
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  Completed {k} in {time.time() - t0:.1f}s.", flush=True)

    plot_repeated_folds(results, OUT_FIG)


if __name__ == "__main__":
    main()
