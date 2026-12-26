# Companion Study 3: Multi-Model Replication, Probe-Refit Control, and Block-by-Block Depth Curves

**Summary:** Across four open H&E pathology foundation models on PathMNIST, classifiers trained on real colour score `2.9–9.9` percentage points lower on a uniform plausible pink tint (`MeanTint`) than on grayscale (`Grayscale`), whereas neither natural-image `DINOv2` control does; this gap is unchanged under a 2-layer MLP or partial fine-tuning (`seed = 0`, 2 models), and recurs as a one-class boundary collapse for the three ViT-B/L pathology models on BreakHis 2-class (though not on BreakHis 8-class, `Lunit`, or overall on CAMELYON17). Refitting a linear probe directly on tinted images (`MeanTintProbe`) recovers almost all accuracy (`97.4–99.1%` on PathMNIST; `76.2–80.5%` on BreakHis), showing that wrong colour shifts features across a fixed RGB decision boundary rather than erasing morphological signal. Fitting RGB linear probes at every transformer block on PathMNIST (3 splits) shows where the ordering reverses across depth in the pathology models (from `Gray < MeanTint` at block 1 to lasting `Gray > MeanTint` in deeper blocks), while natural `DINOv2-base` shows no lasting reversal.

**Reproducible scripts:**
- PathMNIST & CAMELYON17 6-model audit: [`examples/foundation_model_meantint_audit.py`](../examples/foundation_model_meantint_audit.py)
- BreakHis 200× 81-patient 6-model audit (with `MeanTintProbe` and `R0/R1` recalls): [`examples/breakhis_6model_meantint_audit.py`](../examples/breakhis_6model_meantint_audit.py)
- Linear vs. 2-layer MLP vs. last-2-blocks fine-tuning audit: [`examples/nonlinear_probe_and_finetune_audit.py`](../examples/nonlinear_probe_and_finetune_audit.py)
- Block-by-block RGB linear-probe accuracy curves (PathMNIST, 3 splits, 5 models): [`examples/layer_probe_accuracy_audit.py`](../examples/layer_probe_accuracy_audit.py)
- Exploratory 6-condition stain counterfactuals & CLS cosine geometry (PathMNIST, 1 split): [`examples/stain_coupling_counterfactual_audit.py`](../examples/stain_coupling_counterfactual_audit.py)

---

## Part 1: Six-Model Replication (`MeanTint` vs. `Grayscale`, Grid-Free Full-Resolution `L*`)

We evaluated four open H&E pathology foundation models (`owkin/phikon` ViT-B/16 iBOT, `owkin/phikon-v2` ViT-L/16 DINOv2, `kaiko` ViT-B/16 DINOv2, `lunit` ViT-S/16 DINO) alongside two size-matched natural-image controls (`facebook/dinov2-base` ViT-B/14, `facebook/dinov2-small` ViT-S/14), using each model's declared native normalisation (`[0.5, 0.5, 0.5]` for `kaiko`; ImageNet mean/std for the others). Unless noted as a refitted control (`GrayProbe`, `MeanTintProbe`), probes are fitted on original RGB training images only, and mean `(a*, b*)` tints are fitted strictly on each training split. Every condition preserves exact full-resolution `L*` with zero `32×32` downsampling.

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

### 1B. BreakHis 200× (breast, unnormalised H&E, 81 unique patients, 3 patient-disjoint folds)

To test whether the PathMNIST result depended on Macenko stain normalisation or strong class–colour correlation (`SemanticFloor` palette `r = 0.894`), we repeated the 6-model audit on unnormalised breast H&E tiles from `BreakHis` at 200× (`1,182` images across `81` unique patient IDs `yr-sid`, capped at 15 images per patient; `SemanticFloor` 8-subtype palette `r = 0.288`; 3 strictly patient-disjoint folds; 81-patient cluster-bootstrap 95% CIs, `2,000` resamples). For every fold, we also fitted a symmetric **`MeanTintProbe`** directly on that fold's tinted training images (mirroring `GrayProbe`) and logged 2-class Benign/Malignant recalls (`R0 / R1`) to distinguish genuine decline from one-class threshold collapse.

> **Revision & fold-sensitivity note:** An earlier revision of this branch keyed BreakHis patients by `(subtype, yr-sid)` (`82` entries, `1,197` images), which counted patient `14-13412` twice across two malignant subtypes (`SOB_M_DC`, `SOB_M_LC`) and allowed that patient to appear in both training and test folds. Fixing the patient key to unique `yr-sid` (`81` patients) changed the 3-fold assignment and shifted `Lunit` 2-class `MT − Gray` by 10 points — from `−8.7% [−13.8, −3.5]` in the earlier commit to `+1.3% [−4.8, +7.3]` below (while `Phikon`, `Phikon-v2`, and `Kaiko` stayed at `−18.0%` to `−22.5%`). Because a single 3-fold split can shift an estimate by that much, the single-split patient bootstrap understates total uncertainty; repeated random fold assignments are needed before relying on exact BreakHis magnitudes.

![BreakHis 200x unnormalised breast H&E sample strip](assets/breakhis_sample_strip.png)

![Six-model MeanTint vs Grayscale replication on BreakHis 200x](assets/fig_breakhis_6model_replication.png)

**BreakHis 2-Class Benign vs. Malignant (balanced accuracy `%` and Benign/Malignant recalls `R0 / R1`):**

| Model | Domain | `Orig` (`R0/R1`) | `Gray` (`R0/R1`) | `MeanTint` (`R0/R1`) | `MT − Gray` [81-pat CI] | `GrayProbe` | `MeanTintProbe` (`R0/R1`) | `cos(MT)` vs `cos(Gray)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Pathology | 84.2 (75.6/92.9) | 70.0 (46.6/93.5) | 50.7 (1.4/100.0) | −19.3 [−25.9, −12.8] | 81.8 | 78.3 (71.1/85.5) | 0.494 vs 0.645 |
| `owkin/phikon-v2` (DINOv2, L) | Pathology | 85.0 (76.7/93.2) | 71.2 (47.2/95.3) | 53.2 (7.3/99.2) | −18.0 [−24.7, −11.2] | 83.2 | 77.6 (67.1/88.1) | 0.416 vs 0.579 |
| `kaiko` (DINOv2, B) | Pathology | 86.8 (80.3/93.3) | 75.2 (72.5/78.0) | 52.7 (5.6/99.8) | −22.5 [−29.2, −15.2] | 82.0 | 80.5 (72.8/88.3) | 0.686 vs 0.706 |
| `lunit` (DINO, S) | Pathology | 81.8 (74.4/89.1) | 65.3 (78.4/52.2) | 66.6 (45.2/87.9) | +1.3 [−4.8, +7.3] | 76.2 | 76.2 (67.4/85.0) | 0.789 vs 0.790 |
| `dinov2-base` (Natural, B) | Natural | 78.6 (68.3/89.0) | 61.8 (62.6/60.9) | 55.8 (16.3/95.3) | −6.0 [−10.5, −1.2] | 72.3 | 73.8 (60.1/87.4) | 0.942 vs 0.946 |
| `dinov2-small` (Natural, S) | Natural | 78.7 (70.5/86.9) | 55.5 (84.6/26.4) | 60.7 (53.1/68.3) | +5.2 [−0.3, +10.6] | 68.6 | 71.4 (58.7/84.0) | 0.948 vs 0.918 |

**BreakHis 8-Class Histological Subtypes (balanced accuracy `%`):**

| Model | `Orig` | `Gray` | `MeanTint` | `MT − Gray` [81-pat CI] | `GrayProbe` | `MeanTintProbe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | 38.6 | 19.8 | 16.9 | −2.8 [−7.8, +2.3] | 32.9 | 33.8 |
| `owkin/phikon-v2` (DINOv2, L) | 38.0 | 23.4 | 18.1 | −5.3 [−11.5, +0.8] | 33.4 | 35.5 |
| `kaiko` (DINOv2, B) | 39.2 | 27.2 | 16.7 | −10.5 [−15.3, −6.0] | 32.5 | 35.1 |
| `lunit` (DINO, S) | 36.8 | 24.6 | 26.7 | +2.1 [−3.2, +8.1] | 31.5 | 31.1 |
| `dinov2-base` (Natural, B) | 31.9 | 24.4 | 23.4 | −1.0 [−5.9, +5.6] | 29.6 | 30.1 |
| `dinov2-small` (Natural, S) | 31.3 | 20.5 | 23.1 | +2.6 [−1.8, +7.1] | 29.0 | 26.1 |

Three details are critical here:
1. **The 2-class BreakHis drop is a one-class boundary collapse, not gradual degradation:** On `Phikon`, `Phikon-v2`, and `Kaiko`, `MeanTint` pushes `93–99%` of benign tiles onto the malignant side of the RGB decision boundary (`R0 = 1.4%`, `7.3%`, `5.6%`; `R1 = 99.2–100.0%`), driving balanced accuracy to chance (`50.7–53.2%`). Consequently, the size of `MT − Gray` (`−18.0` to `−22.5` pts) is governed largely by how well `Gray` stays balanced (`R0 = 46.6–72.5%`). Natural `DINOv2-base` shows a smaller version of the same benign shift (`R0 = 16.3%`, `MT − Gray = −6.0%`).
2. **Refitting on tinted images (`MeanTintProbe`) recovers almost all accuracy:** Every model recovers cleanly when a probe is refitted on `MeanTint` (`76.2–80.5%` on 2-class, restoring `R0 = 67.1–72.8%`; `31.1–35.5%` on 8-class, matching or exceeding `GrayProbe`). Thus, the backbone still extracts the diagnostic tissue morphology under a uniform tint — the failure is **cross-condition transfer from an RGB-trained classifier to wrong-colour inputs**.
3. **Model and task boundaries:** On this 81-patient split, smaller `Lunit` (ViT-S DINO) is flat (`+1.3%` 2-class, `+2.1%` 8-class), and on 8-class subtypes baseline accuracy is weak (`37–39%`, with only 3–4 patients in several benign subtypes) so only `Kaiko` remains clearly negative.

---

## Part 2: Probe-Refit Control on PathMNIST & Beyond Frozen Linear Probes

### 2A. PathMNIST `MeanTintProbe` vs. `GrayProbe` (`seed = 0`, 600 train / 300 test)

| Model | RGB-Trained Probe (`Orig` / `MT` / `Gray`) | Refitted Probe (`MeanTintProbe` / `GrayProbe`) |
| :--- | :---: | :---: |
| `owkin/phikon` (iBOT, B) | 100.0 / 89.7 / 96.4 | **99.1** / 99.5 |
| `kaiko` (DINOv2, B) | 98.5 / 93.0 / 97.5 | **98.9** / 99.5 |
| `lunit` (DINO, S) | 98.6 / 95.3 / 95.9 | **97.4** / 98.2 |
| `dinov2-base` (Natural, B) | 97.0 / 93.5 / 91.1 | **97.4** / 96.8 |

As on BreakHis, refitting a linear probe directly on `MeanTint` recovers `97.4–99.1%` (within `0.4–0.8` points of `GrayProbe`), confirming a **representation shift across a fixed RGB-trained decision boundary** rather than loss of morphological information.

### 2B. Frozen Linear Probe vs. 2-Layer MLP vs. Partial Fine-Tuning (PathMNIST, `seed = 0`)

To check whether the RGB-to-`MeanTint` transfer penalty is an artefact of linear probing, we compared a frozen L2 linear probe, a frozen 2-layer MLP (`768 → 256 → LayerNorm → GELU → Dropout(0.2) → 9`), and end-to-end partial fine-tuning of the last 2 transformer blocks (blocks 10–11 + final LayerNorm + head, AdamW, `lr = 5e-5` on blocks, `1e-3` on head, 10 epochs) trained strictly on unmodified RGB (`seed = 0`, 2 models):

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

## Part 3: Block-by-Block Probe Accuracy (3 Splits) & Stain Counterfactuals

### 3A. Block-by-Block RGB Linear-Probe Accuracy (PathMNIST, 3 Splits, 5 Models)

Because isotropic CLS cosine distance measures how far embeddings move regardless of classifier direction, we fitted a separate L2-regularised linear probe on **unmodified RGB training CLS embeddings at every transformer block `k = 1..L`** (`600` train / `300` test across 3 splits, `seeds 0, 1, 2`), and evaluated each block-`k` probe on five exact-luminance test conditions (`Orig`, `Grayscale`, `SyntheticHE_from_L`, `MeanTint`, and `Macenko_SwappedHE`, all stain parameters fitted strictly on each split's training set).

![Block-by-block RGB linear-probe accuracy across 5 models on PathMNIST (3 splits)](assets/fig_layer_probe_accuracy.png)

| Model | Blocks | Block 1 (`Gray` / `MT` / `SynHE`) | Lasting `Gray > MT` (95% CI < 0) | Lasting `Gray > SynHE` (95% CI < 0) | Final Block (`Orig` / `Gray` / `MT` / `SynHE` / `Swap`) | Final `MT − Gray` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | 12 | 26.2 / 35.5 / 57.6 | **blk 2** (`−10.2 [−13.6, −7.0]`) | **blk 5** (`−6.5`) | 99.5 / 95.9 / 86.7 / 88.5 / 69.3 | −9.3 [−12.0, −6.8] |
| `owkin/phikon-v2` (DINOv2, L) | 24 | 33.0 / 39.4 / 64.8 | **blk 13** (`−4.8 [−7.8, −1.6]`, opens sharply at blk 14: `−13.8`) | **blk 14** (`−6.5`, peak `−16.1` @ blk 15) | 99.4 / 98.2 / 92.9 / 94.9 / 88.9 | −5.3 [−7.2, −3.4] |
| `kaiko` (DINOv2, B) | 12 | 34.0 / 36.6 / 55.0 | **blk 8** (`−7.5 [−10.0, −5.0]`) | **blk 8** (`−3.8`) | 99.3 / 98.1 / 93.4 / 92.6 / 79.8 | −4.8 [−6.4, −3.3] |
| `lunit` (DINO, S) | 12 | 29.7 / 30.9 / 51.0 | **blk 12** (`−2.9 [−4.6, −1.5]`) | *(ties at blk 12)* | 98.8 / 94.9 / 92.0 / 94.4 / 84.1 | −2.9 [−4.6, −1.5] |
| `dinov2-base` (Natural, B) | 12 | 40.7 / 56.0 / 66.0 | **none** *(flips back in blks 9–12)* | **none** | 96.0 / 91.1 / 92.9 / 94.5 / 90.4 | +1.8 [+0.0, +3.6] |

What these depth curves show — and their limits:
1. **Where the ordering reverses:** In all four pathology models, `Grayscale` climbs sharply in deeper blocks and establishes a lasting `Grayscale > MeanTint` lead (with 95% CI excluding zero from **block 2** in `Phikon`, **block 13–14** in `Phikon-v2` after overlapping noise in blocks 2–12 where CIs straddle zero at blocks 7, 9, and 12, **block 8** in `Kaiko`, and only at the final **block 12** in `Lunit`), while also overtaking `SyntheticHE_from_L` in `Phikon`, `Phikon-v2`, and `Kaiko`. Natural `DINOv2-base` shows no lasting reversal (`MeanTint` and `SyntheticHE_from_L` finish above `Grayscale`).
2. **Cosine crossover depths were not confirmed by accuracy:** Isotropic CLS cosine curves (Part 3B) suggested a crossover around one-third depth for both `Phikon` models (`blk 4/12` and `blk 7–8/24`); linear-probe accuracy separates cleanly at `blk 2/12` in `Phikon` and `blk 13–14/24` in `Phikon-v2`, and tracks `SyntheticHE_from_L` accurately where cosine distance did not.
3. **Shallow-block CLS caveat & descriptive scope:** At block 1, the CLS token has barely aggregated spatial patch context, so every altered condition drops to `26–40%` while `Orig` scores `80–88%`; averaging patch tokens would provide a fairer readout at shallow depth. More broadly, these curves show **where** across depth the condition ordering changes — they do not establish **why** (e.g. via causal intervention or SSL augmentation ablations).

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

Several recent studies evaluate colour dependence and stain robustness in computational pathology:

- **Grayscale vs. colour evaluation:**
  - **PANDA-PLUS-Bench** (Ebbert & Della Corte, [arXiv:2512.14922](https://arxiv.org/abs/2512.14922)) evaluates 7 pathology foundation models (including `Phikon` and `Phikon-v2`) via `k=5` kNN on 9 Radboud prostate WSIs across 8 perturbations (`ColorJitter`, `Grayscale`, `Macenko`, `HED ±20%`, etc.), finding cross-slide accuracy drops of `0.5–4` percentage points under grayscale (`Phikon −1.9` pts; slide-ID predictability `81–90%` even on grayscale). Because each perturbation is applied symmetrically to both reference and query embeddings, that evaluation corresponds closely to our `GrayProbe` ceiling rather than cross-condition transfer from an RGB-trained classifier to a wrong tint, and it does not compare a uniform plausible tint against grayscale or include natural-image controls.
  - **Dalton, Ellis, & Rakha (2026)** (*"Structure over color: Diagnostic information in H&E images resides primarily in grayscale"*, *J. Pathol. Inform.* 21:100646, [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2153353926001045)) manipulate YCbCr channels (`Grayscale`, `Color-only`, `Color-Blind-Friendly`, and `1:1000` extreme chroma compression) on breast H&E grading with ConvNeXt, concluding that diagnostic signal resides primarily in luminance structure (`MS-SSIM > 0.95`, `AUC ≥ 0.85`). They do not evaluate self-supervised pathology foundation models or compare uniform plausible tint against grayscale under an RGB-trained classifier.
- **Multi-center & stain-perturbation benchmarks for pathology FMs:** **PathoROB** ([arXiv:2507.17845](https://arxiv.org/abs/2507.17845)), **CRoMa** ([arXiv:2607.25497](https://arxiv.org/abs/2607.25497)), **H&E staining-variation evaluation protocols** ([arXiv:2603.12886](https://arxiv.org/abs/2603.12886)), **REET / PPI** ([arXiv:2607.04401](https://arxiv.org/abs/2607.04401)), and **robustifying fine-tuning** ([Filiot et al., arXiv:2607.22861](https://arxiv.org/abs/2607.22861)).

Our study is complementary to this literature: rather than asking whether morphological information survives grayscale conversion (`GrayProbe`, where we replicate high retention), we test whether an **RGB-trained downstream classifier** transfers worse to a **plausible wrong tint** than to **grayscale**, and map where that divergence appears across transformer depth.

---

## Scope & Limitations

- **Task, dataset, and fold-assignment boundaries:** `MeanTint < Grayscale` holds cleanly on PathMNIST (4/4 pathology FMs) and BreakHis 200× 2-class for the three ViT-B/L pathology FMs (`Phikon`, `Phikon-v2`, `Kaiko`, via one-class boundary collapse), whereas BreakHis 8-class is weak (`37–39%` baseline; only `Kaiko` clearly negative), CAMELYON17-WILDS (43 patients across 5 hospitals) is clearly negative only on `Phikon`, and smaller `Lunit` (ViT-S DINO) is flat on BreakHis and positive on CAMELYON17. Moreover, fixing a single duplicate patient ID on BreakHis shifted `Lunit` by 10 points through fold reassignment, so BreakHis requires repeated random fold assignments before leaning on exact magnitudes.
- **Scope of Part 2 & Part 3:** The `MeanTintProbe` PathMNIST check, MLP / partial fine-tuning comparison, and 6-condition `EosinOnly_from_L` ladder were run on a single PathMNIST split (`seed = 0`, `n = 300`; full fine-tuning of all 12/24 blocks has not been tested). The block-by-block probe curves (Part 3A) cover 3 splits across 5 models using the CLS token; mean-pooled patch tokens remain to be tested at shallow blocks.
- **Real clinical stain shifts & virtual staining:** All perturbations here are controlled counterfactuals on benchmark tiles; testing whether real multi-scanner colour casts or real virtual-staining outputs trigger the same RGB-boundary shift is the clear next step.
- **Grayscale of stained slides ≠ unstained brightfield tissue:** Chemical H&E staining creates the physical lightness contrast (`L*`) preserved in `Grayscale`.
