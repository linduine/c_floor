#!/usr/bin/env python3
"""Second Multi-Class H&E Replication: BreakHis (81 Patients, Unnormalised Breast H&E).

Tests whether the 4-pathology-FM vs. 2-natural-DINOv2 separation on `MeanTint < Grayscale`
replicates on a completely different organ (breast vs. colon), unnormalised H&E slides,
and strict 3-fold patient-disjoint splits across all 81 patients (200x magnification):

  - 8 histological subtypes:
      Benign:    A (Adenosis), F (Fibroadenoma), PT (Phyllodes Tumor), TA (Tubular Adenoma)
      Malignant: DC (Ductal Carcinoma), LC (Lobular Carcinoma), MC (Mucinous), PC (Papillary)
  - Evaluated on BOTH 8-class subtype balanced accuracy and 2-class Benign vs. Malignant
  - All 95% CIs use patient-cluster bootstrapping across all 81 unseen OOF patients (2,000 resamples).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

CACHE_DEFAULT = "/Users/nina/.gemini/antigravity/brain/6aa62a1b-625f-4f61-8aa0-1b4596b39891/scratch/hf_cache"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", CACHE_DEFAULT)
os.environ.setdefault("HF_HUB_CACHE", CACHE_DEFAULT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "examples"))

import c_floor
from c_floor import CHROMATIC_COLS, SemanticFloor, color_histogram, evaluate_histograms
from c_floor.color import to_lab
from colour_reliance_audit import make_grayscale_batch
from foundation_model_meantint_audit import (
    MODELS,
    UnifiedEncoder,
    bal_acc_mc,
    fit_multiclass_l2_logreg,
    make_meantint_batch,
    mean_cosine_sim,
)

BREAKHIS_ZIP = REPO_ROOT / "examples" / "data" / "breakhis.zip"
OUT_JSON = REPO_ROOT / "examples" / "data" / "breakhis_6model_replication.json"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig_breakhis_6model_replication.png"
OUT_STRIP = REPO_ROOT / "docs" / "assets" / "breakhis_sample_strip.png"

SUBTYPES = ["SOB_B_A", "SOB_B_F", "SOB_B_PT", "SOB_B_TA", "SOB_M_DC", "SOB_M_LC", "SOB_M_MC", "SOB_M_PC"]
SUB_NAMES = ["Adenosis (B)", "Fibroaden. (B)", "Phyllodes (B)", "Tubular Ad. (B)", "Ductal Ca. (M)", "Lobular Ca. (M)", "Mucinous (M)", "Papillary (M)"]
S2I = {s: i for i, s in enumerate(SUBTYPES)}


def load_breakhis(zip_path: Path, mag: str = "200", max_per_patient: int = 15, seed: int = 42):
    rng = np.random.default_rng(seed)
    by_pat: dict[str, list[tuple[str, int, int]]] = {}
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            if n.endswith("/") or not n.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fn = n.split("/")[-1].rsplit(".", 1)[0]
            parts = fn.split("-")
            if len(parts) < 4:
                continue
            sub, yr, sid, m = parts[0], parts[1], parts[2], parts[3]
            if m != mag or sub not in S2I:
                continue
            pat = f"{yr}-{sid}"
            mal = 1 if "_M_" in sub else 0
            by_pat.setdefault(pat, []).append((n, S2I[sub], mal))

        imgs, y8, y2, pats = [], [], [], []
        for pat in sorted(by_pat):
            items = by_pat[pat]
            if max_per_patient > 0 and len(items) > max_per_patient:
                pick = sorted(rng.choice(len(items), size=max_per_patient, replace=False))
                items = [items[j] for j in pick]
            for n, s_id, mal in items:
                with z.open(n) as f:
                    im = Image.open(io.BytesIO(f.read())).convert("RGB")
                if im.size != (224, 224):
                    im = im.resize((224, 224), Image.Resampling.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
                y8.append(s_id)
                y2.append(mal)
                pats.append(pat)
    return np.stack(imgs), np.array(y8, dtype=np.int64), np.array(y2, dtype=np.int64), np.array(pats)


def make_3_stratified_patient_folds(y8: np.ndarray, patients: np.ndarray) -> list[set[str]]:
    """Assign each unique patient ID (81 total) to exactly one of 3 folds, stratified by primary subtype."""
    folds = [set(), set(), set()]
    assigned: set[str] = set()
    for s in range(len(SUBTYPES)):
        ps = [p for p in sorted(set(patients[y8 == s].tolist())) if p not in assigned]
        for idx, p in enumerate(ps):
            folds[idx % 3].add(p)
            assigned.add(p)
    assert not (folds[0] & folds[1]) and not (folds[0] & folds[2]) and not (folds[1] & folds[2])
    assert len(assigned) == len(np.unique(patients))
    return folds


def patient_cluster_boot_mc_diff(
    y: np.ndarray,
    patients: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    n_cls: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    obs = bal_acc_mc(y, pa, n_cls) - bal_acc_mc(y, pb, n_cls)
    uniq = np.unique(patients)
    n_p = len(uniq)
    pat_idx = [np.where(patients == p)[0] for p in uniq]
    diffs = []
    attempts = 0
    while len(diffs) < n_boot and attempts < n_boot * 4:
        attempts += 1
        chosen = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pat_idx[c] for c in chosen])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(bal_acc_mc(yb, pa[idx], n_cls) - bal_acc_mc(yb, pb[idx], n_cls))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": round(float(obs), 2), "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2), "n_patients": int(n_p)}


def save_sample_strip(imgs, mt_imgs, gray_imgs, y8, out_path: Path):
    picks = [0, 1, 4, 6]  # Adenosis, Fibroadenoma, Ductal Ca, Mucinous Ca
    fig, axes = plt.subplots(len(picks), 3, figsize=(6.8, 8.2))
    for r, cls_id in enumerate(picks):
        idx = int(np.where(y8 == cls_id)[0][0])
        for c, (title, arr) in enumerate([("Orig (unnormalised H&E)", imgs), ("MeanTint", mt_imgs), ("Grayscale", gray_imgs)]):
            ax = axes[r, c]
            ax.imshow(arr[idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold")
            if c == 0:
                ax.set_ylabel(SUB_NAMES[cls_id], fontsize=9.2, fontweight="bold")
    plt.suptitle("BreakHis 200× Breast H&E (Unnormalised, 81 Patients)", fontsize=11.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_summary(results: dict, out_path: Path):
    keys = [m["key"] for m in MODELS if m["key"] in results]
    labels = [m["label"] for m in MODELS if m["key"] in results]
    is_path = [m["domain"] == "Pathology" for m in MODELS if m["key"] in results]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)
    y_pos = np.arange(len(keys))

    for ax, tkey, title, xlims in [
        (axes[0], "eight_class", "BreakHis 8-Class Histological Subtypes\nMeanTint − Grayscale [81-patient 95% CI]", (-18, 22)),
        (axes[1], "two_class", "BreakHis 2-Class Benign vs. Malignant\nMeanTint − Grayscale [81-patient 95% CI]", (-34, 22)),
    ]:
        ax.axvline(0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
        for i, k in enumerate(keys):
            ci = results[k][tkey]["MT_minus_Gray_pat_ci"]
            col = "#b91c1c" if ci["diff"] < 0 and ci["ci_high"] < 0 else ("#047857" if is_path[i] else "#2563eb")
            ax.errorbar(
                ci["diff"], i, xerr=[[ci["diff"] - ci["ci_low"]], [ci["ci_high"] - ci["diff"]]],
                fmt="o", color=col, capsize=4, markersize=7, linewidth=2.0,
            )
            ax.text(ci["ci_high"] + 0.8, i, f"{ci['diff']:+.1f}% [{ci['ci_low']:+.1f}, {ci['ci_high']:+.1f}]", va="center", fontsize=8.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.4)
        ax.set_title(title, fontsize=10.6, fontweight="bold")
        ax.set_xlabel("Balanced accuracy difference (percentage points)")
        ax.set_xlim(*xlims)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].invert_yaxis()

    plt.suptitle("Second Multi-Class H&E Dataset: BreakHis 200× (Unnormalised Breast H&E, 81 Patients, 3 Disjoint Folds)", fontsize=11.8, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=str, default=CACHE_DEFAULT)
    ap.add_argument("--models", type=str, default="all")
    ap.add_argument("--max-per-patient", type=int, default=15)
    ap.add_argument("--mag", type=str, default="200")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading BreakHis {args.mag}x (max {args.max_per_patient}/patient)...", flush=True)
    imgs, y8, y2, pats = load_breakhis(BREAKHIS_ZIP, mag=args.mag, max_per_patient=args.max_per_patient, seed=42)
    gray_imgs = make_grayscale_batch(imgs)
    folds = make_3_stratified_patient_folds(y8, pats)
    print(f"Loaded {imgs.shape}, {len(np.unique(pats))} distinct patients across 8 subtypes.", flush=True)
    for fi, fp in enumerate(folds):
        m = np.isin(pats, list(fp))
        print(f"  Fold {fi}: {len(fp)} unseen patients, n={int(m.sum())} images", flush=True)

    # Check SemanticFloor(8-class subtype -> 11-colour palette) on fold 0 (patient-disjoint)
    val0 = np.isin(pats, list(folds[0]))
    tr0 = ~val0
    oh8 = np.eye(8)[y8]
    sf = SemanticFloor(channels=["a", "b"], grid_size=32, squint=0.02, cv=5, seed=0).fit(oh8[tr0], images=imgs[tr0])
    gt_h = np.stack([color_histogram(im) for im in imgs[val0]])
    pred_h = sf.predict_histograms(oh8[val0])
    rep_sf = evaluate_histograms(gt_h, gt_h, floor_hists=pred_h, cols=CHROMATIC_COLS, n_boot=500)
    sf_r = float(rep_sf["floor_vw_corr"])
    print(f"[SemanticFloor] BreakHis 8-subtype -> 11-colour palette chromatic r = {sf_r:.3f} (vs PathMNIST 0.894)", flush=True)

    # Precompute fold-specific MeanTint for each OOF image (every image appears in exactly 1 val fold!)
    mt_imgs_oof = np.empty_like(imgs)
    for fi, fp in enumerate(folds):
        val_m = np.isin(pats, list(fp))
        tr_m = ~val_m
        tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in imgs[tr_m]])
        ma, mb = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())
        print(f"  Fold {fi} train MeanTint: a*={ma:+.2f}, b*={mb:+.2f}", flush=True)
        mt_imgs_oof[val_m] = make_meantint_batch(imgs[val_m], ma, mb)

    save_sample_strip(imgs, mt_imgs_oof, gray_imgs, y8, OUT_STRIP)
    print(f"Saved sample strip to {OUT_STRIP}", flush=True)

    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"meta": {"semantic_floor_palette_r": round(sf_r, 4), "n_images": int(len(imgs)), "n_patients": int(len(np.unique(pats))), "mag": args.mag}}
    chosen = [m for m in MODELS if args.models == "all" or m["key"] in args.models.split(",")]

    for spec in chosen:
        k = spec["key"]
        tm = time.time()
        bs = 16 if "v2" in k else 32
        print(f"\n==================== {spec['label']} ====================", flush=True)
        enc = UnifiedEncoder(spec, args.cache_dir)
        emb_orig = enc.encode(imgs, batch_size=bs)
        emb_mt = enc.encode(mt_imgs_oof, batch_size=bs)
        emb_gray = enc.encode(gray_imgs, batch_size=bs)

        cos_mt = mean_cosine_sim(emb_orig, emb_mt)
        cos_gr = mean_cosine_sim(emb_orig, emb_gray)

        # Precompute leak-free fold-specific MeanTint embeddings for each fold's training set once (reused for 8-cls & 2-cls)
        fold_mt_tr_embs = []
        for fi, fp in enumerate(folds):
            val_m = np.isin(pats, list(fp))
            tr_m = ~val_m
            tr_labs = np.stack([to_lab(im).mean(axis=(0, 1)) for im in imgs[tr_m]])
            ma, mb = float(tr_labs[:, 1].mean()), float(tr_labs[:, 2].mean())
            fold_mt_tr_embs.append(enc.encode(make_meantint_batch(imgs[tr_m], ma, mb), batch_size=bs))

        res_m = {"spec": spec, "cos_sim_to_orig": {"MeanTint": round(cos_mt, 4), "Grayscale": round(cos_gr, 4)}}
        for tname, y_all, n_cls in (("eight_class", y8, 8), ("two_class", y2, 2)):
            oof = {c: np.empty(len(imgs), dtype=np.int64) for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe", "MeanTintProbe")}
            fold_ba = {c: [] for c in ("Orig", "MeanTint", "Grayscale", "GrayProbe", "MeanTintProbe")}
            for fi, fp in enumerate(folds):
                val_m = np.isin(pats, list(fp))
                tr_m = ~val_m
                W, b, mu, sd = fit_multiclass_l2_logreg(emb_orig[tr_m], y_all[tr_m], n_cls, seed=fi)
                Wg, bg, mug, sdg = fit_multiclass_l2_logreg(emb_gray[tr_m], y_all[tr_m], n_cls, seed=fi)
                # 100% leak-free symmetric control: probe refitted on fold-tinted training images
                Wm, bm, mum, sdm = fit_multiclass_l2_logreg(fold_mt_tr_embs[fi], y_all[tr_m], n_cls, seed=fi)
                for cname, Z, (Ww, bb, mm, ss) in [
                    ("Orig", emb_orig[val_m], (W, b, mu, sd)),
                    ("MeanTint", emb_mt[val_m], (W, b, mu, sd)),
                    ("Grayscale", emb_gray[val_m], (W, b, mu, sd)),
                    ("GrayProbe", emb_gray[val_m], (Wg, bg, mug, sdg)),
                    ("MeanTintProbe", emb_mt[val_m], (Wm, bm, mum, sdm)),
                ]:
                    p = (((Z - mm) / ss) @ Ww + bb).argmax(1)
                    oof[cname][val_m] = p
                    fold_ba[cname].append(bal_acc_mc(y_all[val_m], p, n_cls))

            ci_mt_gr = patient_cluster_boot_mc_diff(y_all, pats, oof["MeanTint"], oof["Grayscale"], n_cls, n_boot=2000, seed=0)
            ci_orig_gr = patient_cluster_boot_mc_diff(y_all, pats, oof["Orig"], oof["Grayscale"], n_cls, n_boot=2000, seed=1)
            recalls = {}
            if n_cls == 2:
                for cname in oof:
                    r0 = float((oof[cname][y_all == 0] == 0).mean()) * 100.0
                    r1 = float((oof[cname][y_all == 1] == 1).mean()) * 100.0
                    recalls[cname] = [round(r0, 1), round(r1, 1)]
            res_m[tname] = {
                "oof_bal_acc": {c: round(bal_acc_mc(y_all, oof[c], n_cls), 2) for c in oof},
                "recalls_benign_malig": recalls,
                "fold_mean_sd": {c: {"mean": round(float(np.mean(fold_ba[c])), 2), "sd": round(float(np.std(fold_ba[c])), 2)} for c in fold_ba},
                "MT_minus_Gray_pat_ci": ci_mt_gr,
                "Orig_minus_Gray_pat_ci": ci_orig_gr,
            }
            ob = res_m[tname]["oof_bal_acc"]
            rec_str = f" | R0/R1: Orig={recalls['Orig']}, MT={recalls['MeanTint']}, Gray={recalls['Grayscale']}, MTProbe={recalls['MeanTintProbe']}" if recalls else ""
            print(
                f"  [{tname:11s}] Orig={ob['Orig']:.1f}% | MT={ob['MeanTint']:.1f}% | Gray={ob['Grayscale']:.1f}% | GP={ob['GrayProbe']:.1f}% | MTProbe={ob['MeanTintProbe']:.1f}% | "
                f"MT-Gray={ci_mt_gr['diff']:+.1f}% [{ci_mt_gr['ci_low']:+.1f}, {ci_mt_gr['ci_high']:+.1f}] ({ci_mt_gr['n_patients']}p){rec_str}",
                flush=True,
            )
        results[k] = res_m
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(f"  Completed {k} in {time.time() - tm:.1f}s (saved incrementally).", flush=True)

    plot_summary(results, OUT_FIG)
    print(f"\nAll done in {time.time() - t0:.1f}s. Saved {OUT_JSON} and {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
