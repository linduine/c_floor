# Companion Study 3: Multi-Model Replication, Probe-Refit Control, and Block-by-Block Depth Curves

**Summary:** Across four open H&E pathology foundation models on PathMNIST, CLS-token classifiers trained on real colour score `2.9–9.9` percentage points lower on a uniform plausible pink tint (`MeanTint`) than on grayscale (`Grayscale`), whereas neither natural-image `DINOv2` control does; this penalty is unchanged under a 2-layer MLP or partial fine-tuning (`seed = 0`, 2 models), and recurs across 5 random reshuffles of the 81 BreakHis patients for the three ViT-B/L pathology models (`−16.6%` to `−21.8%` 2-class via one-class benign collapse, `−5.9%` to `−8.0%` 8-class; 5/5 splits negative), while natural `DINOv2-base` is also negative in 5/5 splits at ~2.5–3× smaller magnitude (`−7.2%` 2-class, `−2.7%` 8-class; `DINOv2-small` `+6.6%`), `Lunit` sits near zero, and CAMELYON17 is clearly negative only on `Phikon`. Refitting a linear probe directly on tinted images (`MeanTintProbe`) recovers almost all accuracy (`97.4–99.1%` on PathMNIST; `76.2–80.5%` on BreakHis), showing that wrong colour shifts features across a fixed RGB decision boundary rather than erasing morphological signal. Probing every transformer block on PathMNIST (3 splits) reveals that part of the headline effect lives in the CLS token: with mean-pooled patch tokens, the `Gray > MeanTint` gap opens in the middle third of `Phikon`, `Phikon-v2`, and `Kaiko` (`−14.8%` to `−22.1%`), then mostly closes again by the final block in `Phikon-v2` (`−1.7%`) and `Kaiko` (`−3.1%`), disappears in `Lunit` (`+1.2%`), and remains large only in `Phikon` (`−7.9%`) — showing that which token is read out changes how much a wrong tint costs.

**Reproducible scripts:**
- PathMNIST & CAMELYON17 6-model audit: [`examples/foundation_model_meantint_audit.py`](../examples/foundation_model_meantint_audit.py)
- BreakHis 200× 81-patient 6-model audit (with `MeanTintProbe` and `R0/R1` recalls): [`examples/breakhis_6model_meantint_audit.py`](../examples/breakhis_6model_meantint_audit.py)
- BreakHis 200× 5-repeat fold-stability audit (5 random 3-fold reshuffles, 81 patients): [`examples/breakhis_repeated_folds_audit.py`](../examples/breakhis_repeated_folds_audit.py)
- Linear vs. 2-layer MLP vs. last-2-blocks fine-tuning audit: [`examples/nonlinear_probe_and_finetune_audit.py`](../examples/nonlinear_probe_and_finetune_audit.py)
- Block-by-block RGB linear-probe accuracy — CLS token (PathMNIST, 3 splits, 5 models): [`examples/layer_probe_accuracy_audit.py`](../examples/layer_probe_accuracy_audit.py)
- Block-by-block RGB linear-probe accuracy — mean-pooled patch tokens (PathMNIST, 3 splits, 5 models): [`examples/layer_patch_mean_probe_audit.py`](../examples/layer_patch_mean_probe_audit.py)
- Exploratory 6-condition stain counterfactuals & CLS cosine geometry (PathMNIST, 1 split): [`examples/stain_coupling_counterfactual_audit.py`](../examples/stain_coupling_counterfactual_audit.py)
- `MeanTint` sRGB gamut-clipping audit across all 3 datasets: [`examples/meantint_gamut_clipping_audit.py`](../examples/meantint_gamut_clipping_audit.py)

---

## Part 1: Six-Model Replication (`MeanTint` vs. `Grayscale`, Grid-Free Full-Resolution `L*`)

We evaluated four open H&E pathology foundation models (`owkin/phikon` ViT-B/16 iBOT, `owkin/phikon-v2` ViT-L/16 DINOv2, `kaiko` ViT-B/16 DINOv2, `lunit` ViT-S/16 DINO) alongside two size-matched natural-image controls (`facebook/dinov2-base` ViT-B/14, `facebook/dinov2-small` ViT-S/14), using each model's declared native normalisation (`[0.5, 0.5, 0.5]` for `kaiko`; ImageNet mean/std for the others). Unless noted as a refitted control (`GrayProbe`, `MeanTintProbe`), probes are fitted on original RGB training images only, and mean `(a*, b*)` tints are fitted strictly on each training split. Every condition preserves full-resolution `L*` with zero `32×32` downsampling (`Grayscale` is exact everywhere; `MeanTint` is exact within the sRGB gamut — very bright background pixels above `L* ~ 93` clip to `[0, 1]` sRGB, slightly darkening and carrying less tint than the tissue, affecting `20.5%` of pixels on PathMNIST [mean `|ΔL*| = 0.33` over all pixels, `1.59` over clipped pixels], `7.3%` on BreakHis [`0.10` all, `1.39` clipped], and `10.2%` on CAMELYON17 [`0.15` all, `1.48` clipped]; reproducible via `examples/meantint_gamut_clipping_audit.py`).

### 1A. PathMNIST (colon, 9 classes, 3 splits) & CAMELYON17-WILDS (lymph node, 43 patients, 3 folds)

![Six-model MeanTint vs Grayscale replication across PathMNIST and CAMELYON17](assets/fig_fm_meantint_replication.png)

| Model | Domain | PathMNIST `Orig` / `MT` / `Gray` | PathMNIST `MT − Gray` [95% CI] | PathMNIST `cos(MT)` vs `cos(Gray)` | CAM `ID_test` (26p) `MT − Gray` [pat CI] | CAM `OOD1` (8p) [pat CI] | CAM `OOD2` (9p) [pat CI] | CAM `ID` `cos(MT)` vs `cos(Gray)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (ViT-B/16, iBOT) | Pathology | 99.8 / 87.4 / 97.3 | −9.9 [−12.6, −7.4] | 0.597 vs 0.646 | −10.9 [−18.6, −4.0] | −3.4 [−5.6, −1.6] | −2.2 [−6.7, +1.8] | 0.586 vs 0.745 |
| `owkin/phikon-v2` (ViT-L/16, DINOv2) | Pathology | 99.6 / 92.0 / 98.3 | −6.3 [−8.5, −4.2] | 0.466 vs 0.595 | −6.8 [−14.8, +1.6] | −4.4 [−15.0, +12.8] | +7.9 [−6.9, +23.9] | 0.425 vs 0.591 |
| `kaiko` (ViT-B/16, DINOv2) | Pathology | 99.3 / 93.4 / 98.1 | −4.8 [−6.3, −3.3] | 0.682 vs 0.787 | −2.3 [−7.5, +1.7] | +6.9 [+0.6, +17.5] | −2.6 [−5.6, +0.9] | 0.659 vs 0.792 |
| `lunit` (ViT-S/16, DINO) | Pathology | 98.8 / 92.0 / 94.9 | −2.9 [−4.6, −1.4] | 0.842 vs 0.858 | +4.2 [+2.3, +6.1] | +1.6 [−0.6, +3.4] | +1.1 [−0.3, +2.5] | 0.749 vs 0.746 |
| `dinov2-base` (ViT-B/14) | Natural | 96.3 / 92.7 / 91.2 | +1.5 [−0.3, +3.3] | 0.930 vs 0.909 | +2.6 [−0.4, +5.6] | +1.9 [−1.2, +4.4] | +0.9 [−1.2, +2.8] | 0.935 vs 0.916 |
| `dinov2-small` (ViT-S/14) | Natural | 96.0 / 92.4 / 92.6 | −0.1 [−1.6, +1.3] | 0.950 vs 0.905 | +5.0 [+1.3, +8.9] | +8.4 [+0.9, +15.9] | +7.8 [+3.6, +12.6] | 0.948 vs 0.909 |

### 1B. BreakHis 200× (breast, unnormalised H&E, 81 unique patients, single split + 5 random reshuffles)

To test whether the PathMNIST result depended on Macenko stain normalisation or strong class–colour correlation (`SemanticFloor` palette `r = 0.894`), we repeated the 6-model audit on unnormalised breast H&E tiles from `BreakHis` at 200× (`1,182` images across `81` unique patient IDs `yr-sid`, capped at 15 images per patient; `SemanticFloor` 8-subtype palette `r = 0.288`; 3 strictly patient-disjoint folds; 81-patient cluster-bootstrap 95% CIs, `2,000` resamples). For every fold, we also fitted a symmetric **`MeanTintProbe`** directly on that fold's tinted training images (mirroring `GrayProbe`) and logged 2-class Benign/Malignant recalls (`R0 / R1`).

> **Revision & fold-sensitivity note:** An earlier revision keyed BreakHis patients by `(subtype, yr-sid)` (`82` entries, `1,197` images), counting patient `14-13412` twice across two malignant subtypes (`SOB_M_DC`, `SOB_M_LC`). Fixing the key to unique `yr-sid` (`81` patients) changed the deterministic 3-fold assignment and shifted `Lunit` 2-class `MT − Gray` from `−8.7% [−13.8, −3.5]` to `+1.3% [−4.8, +7.3]`. To measure fold-assignment stability directly, we ran **5 random stratified 3-fold reshuffles** of the 81 unique patients (strictly leak-free per-fold `MeanTint` on every split; table and figure below).

![BreakHis 200x unnormalised breast H&E sample strip](assets/breakhis_sample_strip.png)

![BreakHis 200x fold-assignment sensitivity across 5 random 3-fold splits](assets/fig_breakhis_repeated_folds.png)

**BreakHis 5-Repeat Fold-Assignment Stability (81 unique patients, 5 random 3-fold reshuffles, Mean ± SD `[min, max]`):**

| Model | Domain | 2-Class `MT − Gray` (5 random splits) | 2-Class `MT R0/R1` (mean) | 8-Class `MT − Gray` (5 random splits) |
| :--- | :--- | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Pathology | **−18.4 ± 1.2%** `[−19.4, −16.6]` *(5/5 neg)* | 2.5 / 99.9 | **−5.9 ± 2.1%** `[−8.6, −3.5]` *(5/5 neg)* |
| `owkin/phikon-v2` (DINOv2, L) | Pathology | **−16.6 ± 1.6%** `[−18.2, −14.2]` *(5/5 neg)* | 10.7 / 98.6 | **−7.2 ± 1.9%** `[−10.3, −5.8]` *(5/5 neg)* |
| `kaiko` (DINOv2, B) | Pathology | **−21.8 ± 3.1%** `[−25.7, −18.9]` *(5/5 neg)* | 10.2 / 99.5 | **−8.0 ± 2.5%** `[−10.5, −5.3]` *(5/5 neg)* |
| `lunit` (DINO, S) | Pathology | +0.1 ± 3.4% `[−4.8, +4.7]` *(2/5 neg)* | 48.7 / 81.9 | +1.2 ± 1.1% `[−0.1, +3.0]` *(1/5 neg)* |
| `dinov2-base` (Natural, B) | Natural | −7.2 ± 2.3% `[−9.5, −4.7]` *(5/5 neg)* | 20.8 / 94.9 | −2.7 ± 1.7% `[−4.7, −0.7]` *(5/5 neg)* |
| `dinov2-small` (Natural, S) | Natural | +6.6 ± 1.4% `[+5.2, +8.3]` *(0/5 neg)* | 47.9 / 82.2 | +0.8 ± 2.2% `[−1.5, +3.5]` *(2/5 neg)* |

**Single-Split Detail with Symmetric `MeanTintProbe` / `GrayProbe` Controls (deterministic 3-fold split, 81 patients, 2-class Benign/Malignant):**

![Six-model MeanTint vs Grayscale replication on BreakHis 200x (deterministic split)](assets/fig_breakhis_6model_replication.png)

| Model | Domain | `Orig` (`R0/R1`) | `Gray` (`R0/R1`) | `MeanTint` (`R0/R1`) | `MT − Gray` [81-pat CI] | `GrayProbe` | `MeanTintProbe` (`R0/R1`) | `cos(MT)` vs `cos(Gray)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Pathology | 84.2 (75.6/92.9) | 70.0 (46.6/93.5) | 50.7 (1.4/100.0) | −19.3 [−25.9, −12.8] | 81.8 | 78.3 (71.1/85.5) | 0.494 vs 0.645 |
| `owkin/phikon-v2` (DINOv2, L) | Pathology | 85.0 (76.7/93.2) | 71.2 (47.2/95.3) | 53.2 (7.3/99.2) | −18.0 [−24.7, −11.2] | 83.2 | 77.6 (67.1/88.1) | 0.416 vs 0.579 |
| `kaiko` (DINOv2, B) | Pathology | 86.8 (80.3/93.3) | 75.2 (72.5/78.0) | 52.7 (5.6/99.8) | −22.5 [−29.2, −15.2] | 82.0 | 80.5 (72.8/88.3) | 0.686 vs 0.706 |
| `lunit` (DINO, S) | Pathology | 81.8 (74.4/89.1) | 65.3 (78.4/52.2) | 66.6 (45.2/87.9) | +1.3 [−4.8, +7.3] | 76.2 | 76.2 (67.4/85.0) | 0.789 vs 0.790 |
| `dinov2-base` (Natural, B) | Natural | 78.6 (68.3/89.0) | 61.8 (62.6/60.9) | 55.8 (16.3/95.3) | −6.0 [−10.5, −1.2] | 72.3 | 73.8 (60.1/87.4) | 0.942 vs 0.946 |
| `dinov2-small` (Natural, S) | Natural | 78.7 (70.5/86.9) | 55.5 (84.6/26.4) | 60.7 (53.1/68.3) | +5.2 [−0.3, +10.6] | 68.6 | 71.4 (58.7/84.0) | 0.948 vs 0.918 |

*(8-class `MeanTintProbe` vs. `GrayProbe` on the deterministic split: `Phikon 33.8 / 32.9%`, `Phikon-v2 35.5 / 33.4%`, `Kaiko 35.1 / 32.5%`, `Lunit 31.1 / 31.5%`, `DINOv2-base 30.1 / 29.6%`, `DINOv2-small 26.1 / 29.0%`.)*

Three takeaways from the BreakHis controls:
1. **Fold-stable one-class boundary collapse on `Phikon`, `Phikon-v2`, and `Kaiko`:** Across all 5 random patient reshuffles, `MeanTint` pushes `89–98%` of benign tiles onto the malignant side (`mean R0 = 2.5–10.7%`, `R1 = 98.6–99.9%`), keeping `MT − Gray` at `−16.6%` to `−21.8%` with `1.2–3.1%` SD (and `5/5` negative on 8-class too, `−5.9%` to `−8.0%`, though 8-class `Orig` accuracy is modest at `37–39%`). Natural `DINOv2-base` is also negative in `5/5` reshuffles (`−7.2 ± 2.3%` 2-class, `−2.7 ± 1.7%` 8-class, `R0 = 20.8%`), so on BreakHis the ViT-B/L pathology models and `DINOv2-base` differ in **size of effect** (~2.5–3× larger) rather than strictly in kind, while `DINOv2-small` stays positive (`+6.6 ± 1.4%`, 0/5 neg).
2. **`Lunit` sits near zero:** Across 5 random reshuffles, `Lunit` averages `+0.1 ± 3.4%` (`R0/R1 = 48.7 / 81.9%`, no collapse) on 2-class and `+1.2 ± 1.1%` on 8-class — confirming the earlier `−8.7%` was a duplicate-patient split artefact.
3. **`MeanTintProbe` recovers almost all accuracy:** Refitting on tinted training images recovers `76.2–80.5%` on 2-class (restoring `R0 = 67.1–72.8%`) and `31.1–35.5%` on 8-class (matching `GrayProbe`), confirming feature shift across a fixed RGB decision boundary rather than loss of morphological signal.

---

## Part 2: Probe-Refit Control on PathMNIST & Beyond Frozen Linear Probes

### 2A. PathMNIST `MeanTintProbe` vs. `GrayProbe` (`seed = 0`, 600 train / 300 test)

| Model | RGB-Trained Probe (`Orig` / `MT` / `Gray`) | Refitted Probe (`MeanTintProbe` / `GrayProbe`) |
| :--- | :---: | :---: |
| `owkin/phikon` (iBOT, B) | 100.0 / 89.7 / 96.4 | **99.1** / 99.5 |
| `kaiko` (DINOv2, B) | 98.5 / 93.0 / 97.5 | **98.9** / 99.5 |
| `lunit` (DINO, S) | 98.6 / 95.3 / 95.9 | **97.4** / 98.2 |
| `dinov2-base` (Natural, B) | 97.0 / 93.5 / 91.1 | **97.4** / 96.8 |

As on BreakHis, refitting a linear probe directly on `MeanTint` recovers `97.4–99.1%` (within `0.4–0.8` points of `GrayProbe`).

### 2B. Frozen Linear Probe vs. 2-Layer MLP vs. Partial Fine-Tuning (PathMNIST, `seed = 0`)

Comparing a frozen L2 linear probe, a frozen 2-layer MLP (`768 → 256 → LayerNorm → GELU → Dropout(0.2) → 9`), and end-to-end partial fine-tuning of the last 2 transformer blocks (blocks 10–11 + final LayerNorm + head, AdamW, `lr = 5e-5` on blocks, `1e-3` on head, 10 epochs) trained strictly on unmodified RGB (`seed = 0`, 2 models):

| Model | Classifier Head | `Orig` | `MeanTint` | `Grayscale` | `MeanTint − Gray` [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Frozen Linear Probe | 100.0 | 89.7 | 96.4 | −6.7 [−10.8, −2.8] |
| | Frozen 2-Layer MLP | 100.0 | 87.9 | 94.2 | −6.3 [−10.7, −1.9] |
| | Fine-Tune Last 2 Blocks | 100.0 | 90.3 | 97.5 | −7.2 [−11.7, −2.9] |
| `kaiko` (DINOv2, B) | Frozen Linear Probe | 98.5 | 93.0 | 97.5 | −4.4 [−7.2, −2.1] |
| | Frozen 2-Layer MLP | 98.5 | 93.1 | 96.8 | −3.6 [−6.5, −1.3] |
| | Fine-Tune Last 2 Blocks | 99.8 | 92.1 | 97.9 | −5.9 [−8.6, −3.4] |

The transfer penalty is unchanged under both nonlinear heads and partial fine-tuning of the final two transformer blocks (within bootstrap CIs; 2 models on 1 split).

---

## Part 3: Block-by-Block Probe Accuracy (CLS & Mean-Patch, 3 Splits) & Stain Counterfactuals

### 3A. Block-by-Block RGB Linear-Probe Accuracy — CLS Token vs. Mean-Pooled Patch Tokens (PathMNIST, 3 Splits)

Because isotropic CLS cosine distance does not track classifier direction, we fitted an L2-regularised linear probe on unmodified RGB training images at **every transformer block `k = 1..L`** (`600` train / `300` test across 3 splits, `seeds 0, 1, 2`) and evaluated five matched-luminance test conditions (`Orig`, `Grayscale`, `SyntheticHE_from_L`, `MeanTint`, `Macenko_SwappedHE`, each preserving `L*` within the sRGB gamut). To address the fact that shallow-block CLS tokens have barely aggregated spatial context, we ran the identical experiment using **both the CLS token** and **spatially averaged patch tokens** (all 5 models verified to have `0` register tokens).

![Block-by-block RGB linear-probe accuracy (CLS token) across 5 models on PathMNIST](assets/fig_layer_probe_accuracy.png)

![Block-by-block RGB linear-probe accuracy (mean-pooled patch tokens) across 5 models on PathMNIST](assets/fig_layer_patch_mean_probe.png)

| Model (Blocks) | Readout | Block 1 (`Orig` / `Gray` / `MT` / `SynHE`) | Peak `MT − Gray` (95% CI < 0) | Lasting `Gray > MT` (95% CI < 0) | Final Block (`Orig` / `Gray` / `MT` / `SynHE` / `Swap`) | Final `MT − Gray` [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `phikon` (12) | CLS | 87.7 / 26.2 / 35.5 / 57.6 | −17.5 @ blk 3 | from **blk 2** | 99.5 / 95.9 / 86.7 / 88.5 / 69.3 | −9.3 [−12.0, −6.8] |
| | Mean-Patch | 90.8 / 37.3 / 47.8 / 61.0 | **−21.9 @ blk 6** | from **blk 2** | 99.4 / 97.5 / 89.7 / 88.7 / 75.9 | −7.9 [−10.5, −5.3] |
| `phikon-v2` (24) | CLS | 88.0 / 33.0 / 39.4 / 64.8 | −19.2 @ blk 17 | from **blk 13** | 99.4 / 98.2 / 92.9 / 94.9 / 88.9 | −5.3 [−7.2, −3.4] |
| | Mean-Patch | 83.0 / 41.6 / 54.2 / 59.6 | **−22.1 @ blk 9** | blk 3–15, 17–18, 21–24 | 99.4 / 98.7 / 97.0 / 95.3 / 92.5 | −1.7 [−3.0, −0.5] |
| `kaiko` (12) | CLS | 83.0 / 34.0 / 36.6 / 55.0 | −10.2 @ blk 9 | from **blk 8** | 99.3 / 98.1 / 93.4 / 92.6 / 79.8 | −4.8 [−6.4, −3.3] |
| | Mean-Patch | 91.4 / 50.1 / 54.1 / 60.4 | **−14.8 @ blk 5** | blk 2–9, 12 | 99.1 / 97.8 / 94.6 / 94.1 / 80.4 | −3.1 [−4.8, −1.4] |
| `lunit` (12) | CLS | 79.7 / 29.7 / 30.9 / 51.0 | −2.9 @ blk 12 | at **blk 12** | 98.8 / 94.9 / 92.0 / 94.4 / 84.1 | −2.9 [−4.6, −1.5] |
| | Mean-Patch | 88.3 / 43.0 / 46.0 / 60.7 | −1.8 @ blk 4 | **none** | 98.8 / 89.5 / 90.7 / 94.4 / 74.5 | +1.2 [+0.2, +2.4] |
| `dinov2-base` (12) | CLS | 86.8 / 40.7 / 56.0 / 66.0 | *(mid dips only)* | **none** | 96.0 / 91.1 / 92.9 / 94.5 / 90.4 | +1.8 [+0.0, +3.6] |
| | Mean-Patch | 89.2 / 39.5 / 55.5 / 68.9 | −2.0 @ blk 7 | **none** | 95.3 / 92.0 / 93.0 / 93.0 / 91.8 | +1.1 [−0.7, +2.7] |

What comparing CLS and mean-pooled patch tokens across depth changes in the interpretation:
1. **Part of the headline effect lives in the CLS token — token readout changes how much a wrong tint costs:** On PathMNIST, "4 of 4 pathology models negative" holds for the CLS token (`−2.9%` to `−9.9%`), but drops to 3 of 4 with mean-pooled patch tokens — shrinking substantially in `Phikon-v2` (`−5.3% → −1.7%`) and `Kaiko` (`−4.8% → −3.1%`), flipping positive in `Lunit` (`−2.9% → +1.2%`), and staying large only in `Phikon` (`−9.3% → −7.9%`).
2. **In patch tokens, the tint curve also recovers by the final blocks in `Phikon-v2` and `Kaiko`:** Under mean-pooled patch tokens, all three ViT-B/L pathology models (`Phikon`, `Phikon-v2`, `Kaiko`) open a `Gray > MeanTint` gap that **peaks in the middle third** of the network (`−21.9%` @ blk 6/12, `−22.1%` @ blk 9/24, `−14.8%` @ blk 5/12), before the tinted curve recovers in the late blocks of `Phikon-v2` (`97.0%` vs `98.7%`) and `Kaiko` (`94.6%` vs `97.8%`). Thus "recovers from missing colour but not from wrong colour" holds clearly through the final patch tokens only in `Phikon`. Neither `Lunit` nor natural `DINOv2-base` opens a mid-network gap.
3. **The shallow-block ordering is not a CLS artefact:** Under mean-pooled patch tokens, block-1 `Orig` rises to `83–91%` and `Grayscale` rises by `+8` to `+16` points over CLS, yet `Grayscale` still starts well below `MeanTint` (`+3.0` to `+16.0` pts) and `SyntheticHE_from_L` (`+10.3` to `+29.4` pts) in every model.
4. **Cosine crossover depths & descriptive scope:** Cosine similarity (Part 3B) suggested a one-third-depth crossover for both `Phikon` models (`blk 4/12` and `blk 7–8/24`); CLS accuracy instead separates cleanly from `blk 2/12` (`Phikon`) and `blk 13/24` (`Phikon-v2`). These curves show **where** across depth the ordering changes; they do not establish **why** (causal intervention on pretraining recipes remains future work).

### 3B. Exploratory Six-Condition Stain-Physics Ladder (`seed = 0`, `n = 300`)

> **Exploratory note:** This 6-condition comparison (adding `EosinOnly_from_L` alongside CLS cosine curves) was run on a single PathMNIST split (`seed = 0`, `n = 300`, 20 unadjusted comparisons) without pre-registered predictions.

![Full-resolution H&E stain-physics counterfactual strip](assets/stain_coupling_strip.png)

![Behavioral stain-coupling ladder and transformer block cosine curves](assets/fig_stain_coupling_layers.png)

Balanced accuracy (`%`) and paired difference vs. `Grayscale` (`[95% bootstrap CI]`, `n = 300`):

| Model | `Orig` | `Grayscale` | `SyntheticHE_from_L` *(Δ vs Gray)* | `EosinOnly_from_L` *(Δ vs Gray)* | `MeanTint` *(Δ vs Gray)* | `Macenko_SwappedHE` *(Δ vs Gray)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | 100.0 | 96.4 | 88.0 *(−8.3 [−12.6, −3.8])* | 86.4 *(−9.9 [−14.2, −5.6])* | 89.7 *(−6.7 [−10.8, −2.8])* | 69.8 *(−26.6 [−30.3, −22.6])* |
| `owkin/phikon-v2` (DINOv2, L) | 100.0 | 97.9 | 95.3 *(−2.6 [−5.5, +0.2])* | 89.4 *(−8.5 [−12.2, −4.8])* | 91.9 *(−6.0 [−9.4, −2.8])* | 90.2 *(−7.7 [−11.6, −3.9])* |
| `kaiko` (DINOv2, B) | 98.5 | 97.5 | 92.7 *(−4.7 [−7.6, −2.3])* | 89.5 *(−8.0 [−11.4, −4.8])* | 93.0 *(−4.4 [−7.2, −2.1])* | 81.8 *(−15.6 [−19.9, −11.6])* |
| `lunit` (DINO, S) | 98.6 | 95.9 | 95.3 *(−0.6 [−2.2, +0.9])* | 93.3 *(−2.7 [−5.6, +0.1])* | 95.3 *(−0.6 [−3.0, +1.6])* | 85.8 *(−10.1 [−14.0, −6.4])* |
| `dinov2-base` (Natural, B) | 97.0 | 91.1 | 93.9 *(+2.7 [−0.4, +5.9])* | 94.5 *(+3.4 [+0.3, +6.4])* | 93.5 *(+2.3 [−1.2, +5.8])* | 89.2 *(−1.9 [−5.3, +1.3])* |

Preserving a neutral white background (`EosinOnly_from_L`) does not eliminate the penalty (`−8.0%` to `−9.9%` in `Phikon`, `Phikon-v2`, `Kaiko`), and a pure H↔E stain-coupling account is only partially supported: swapping H↔E is worst in three models (`Phikon`, `Kaiko`, `Lunit`), sits level with `EosinOnly_from_L` and `MeanTint` in `Phikon-v2`, and even lightness-matched `SyntheticHE_from_L` still falls below `Grayscale` in `Phikon`, `Phikon-v2`, and `Kaiko`.

---

## Relation to Recent Literature

Several recent studies evaluate colour dependence, training curricula, and stain robustness:

- **Grayscale vs. colour in pathology:**
  - **PANDA-PLUS-Bench** (Ebbert & Della Corte, [arXiv:2512.14922](https://arxiv.org/abs/2512.14922)) evaluates 7 pathology foundation models (including `Phikon` and `Phikon-v2`) via `k=5` kNN on 9 Radboud prostate WSIs across 8 perturbations (`ColorJitter`, `Grayscale`, `Macenko`, `HED ±20%`, etc.), finding cross-slide accuracy drops of `0.5–4` percentage points under grayscale (`Phikon −1.9` pts; slide-ID predictability `81–90%` even on grayscale). Because each perturbation is applied symmetrically to both reference and query embeddings, that evaluation corresponds closely to our `GrayProbe` ceiling rather than cross-condition transfer from an RGB-trained classifier to a wrong tint, and it does not compare a uniform plausible tint against grayscale or include natural-image controls.
  - **Dalton, Ellis, & Rakha (2026)** (*"Structure over color: Diagnostic information in H&E images resides primarily in grayscale"*, *J. Pathol. Inform.* 21:100646, [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2153353926001045)) manipulate YCbCr channels (`Grayscale`, `Color-only`, `Color-Blind-Friendly`, and `1:1000` extreme chroma compression) on breast H&E grading with ConvNeXt, concluding that diagnostic signal resides primarily in luminance structure (`MS-SSIM > 0.95`, `AUC ≥ 0.85`). They do not evaluate self-supervised pathology foundation models or compare uniform plausible tint against grayscale under an RGB-trained classifier.
- **Training exposure & grayscale robustness:** **Vogelsang et al. (*Science*, 2024)** show in human developmental vision and neural-network modelling that early exposure to grayscale/degraded colour yields stronger luminance-based recognition on grayscale inputs than colour-first training — directly motivating the open question of how SSL pretraining recipes (`RandomGrayscale` probability vs. colour jitter) drive the divergence between `Phikon`/`Phikon-v2`/`Kaiko` and `Lunit`.
- **Multi-center & stain-perturbation benchmarks for pathology FMs:** **PathoROB** ([arXiv:2507.17845](https://arxiv.org/abs/2507.17845)), **CRoMa** ([arXiv:2607.25497](https://arxiv.org/abs/2607.25497)), **H&E staining-variation evaluation protocols** ([arXiv:2603.12886](https://arxiv.org/abs/2603.12886)), **REET / PPI** ([arXiv:2607.04401](https://arxiv.org/abs/2607.04401)), and **robustifying fine-tuning** ([Filiot et al., arXiv:2607.22861](https://arxiv.org/abs/2607.22861)).

Our study is complementary to this literature: rather than asking whether morphological information survives grayscale conversion (`GrayProbe`, where we replicate high retention), we test whether an **RGB-trained downstream classifier** transfers worse to a **plausible wrong tint** than to **grayscale**, and map where that divergence appears across transformer depth and token readouts.

---

## Scope & Limitations

- **Task, dataset, and readout boundaries:** On PathMNIST, `MeanTint < Grayscale` holds for 4/4 pathology FMs using the CLS token and shrinks to 3/4 using mean-pooled patch tokens (`Phikon −7.9%`, `Kaiko −3.1%`, `Phikon-v2 −1.7%`; `Lunit +1.2%`). On BreakHis 200×, the three ViT-B/L pathology models (`Phikon`, `Phikon-v2`, `Kaiko`) are negative in 5/5 random reshuffles on both 2-class and 8-class, and natural `DINOv2-base` is also negative in 5/5 at ~2.5–3× smaller size (`−7.2%`, `−2.7%`), while `Lunit` sits near zero (`+0.1 ± 3.4%`) and `DINOv2-small` stays positive (`+6.6%`). On CAMELYON17-WILDS (43 patients across 5 hospitals), only `Phikon` is clearly negative. Causally testing how multi-hospital training diversity, token readout pooling, and SSL pretraining recipes (`RandomGrayscale` vs. colour jitter) control these boundaries remains open.
- **Scope of Part 2 & Part 3B:** The `MeanTintProbe` PathMNIST check, MLP / partial fine-tuning comparison, and 6-condition `EosinOnly_from_L` ladder were run on a single PathMNIST split (`seed = 0`, `n = 300`; full fine-tuning of all 12/24 blocks has not been tested). Both CLS and mean-patch block-by-block probe curves (Part 3A) cover 3 splits across 5 models.
- **Real clinical stain shifts & virtual staining:** All perturbations here are controlled counterfactuals on benchmark tiles; testing whether real multi-scanner colour casts or real virtual-staining outputs trigger the same RGB-boundary shift (and whether mean-patch pooling mitigates it on real clinical tasks) is the clear next step.
- **Grayscale of stained slides ≠ unstained brightfield tissue:** Chemical H&E staining creates the physical lightness contrast (`L*`) preserved in `Grayscale`.
