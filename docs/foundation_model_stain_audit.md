# Companion Study 3: Multi-Model Replication Across Three H&E Datasets, Fine-Tuning Check, and Exploratory Stain Counterfactuals

**Short answer:** Does `MeanTint < Grayscale` generalise across open H&E pathology foundation models?
- **Yes on PathMNIST** (colon, 9 classes, 3 splits: all 4 pathology models drop `−2.9%` to `−9.9%` below grayscale, every 95% CI excludes zero; neither natural-image `DINOv2` model does).
- **Yes on BreakHis 200×** (breast, unnormalised H&E, 82 patients, 3 patient-disjoint folds, `SemanticFloor` palette `r = 0.281`): on 2-class Benign vs. Malignant (`Orig = 84–88%`), all 4 pathology models drop sharply below grayscale (`Phikon −22.8%`, `Kaiko −21.2%`, `Phikon-v2 −18.3%`, `Lunit −8.7%`, every 82-patient CI excludes zero), while natural `DINOv2-base` drops less (`−6.0% [−11.2, −0.8]`) and `DINOv2-small` stays positive (`+4.2%`). On 8-class subtypes (weaker baseline, `37–38%`), `Phikon` (`−5.9%`) and `Kaiko` (`−7.7%`) remain negative (`Phikon-v2 −5.7% [−12.6, +0.9]`, `Lunit +1.0%`).
- **No on CAMELYON17-WILDS** (lymph node, 43 patients, 5 hospitals): only `owkin/phikon` is clearly negative across patients (`−10.9%` ID, `−3.4%` Hosp 1); `Phikon-v2` and `Kaiko` have wide or mixed patient intervals, and `Lunit` is positive (`+4.2% [+2.3, +6.1]` ID).
- **Not a linear-probe artefact:** Replacing the frozen linear head on PathMNIST with a 2-layer MLP or end-to-end partial fine-tuning of the last 2 transformer blocks preserves (and slightly widens) the drop (`Phikon`: `−6.7% → −7.2%`; `Kaiko`: `−4.4% → −5.9%`).

**Reproducible scripts:**
- PathMNIST & CAMELYON17 6-model audit: [`examples/foundation_model_meantint_audit.py`](../examples/foundation_model_meantint_audit.py)
- BreakHis 200× 82-patient 6-model audit: [`examples/breakhis_6model_meantint_audit.py`](../examples/breakhis_6model_meantint_audit.py)
- Linear vs. 2-layer MLP vs. last-2-blocks fine-tuning audit: [`examples/nonlinear_probe_and_finetune_audit.py`](../examples/nonlinear_probe_and_finetune_audit.py)
- Exploratory stain counterfactuals & layer geometry (PathMNIST, 1 split): [`examples/stain_coupling_counterfactual_audit.py`](../examples/stain_coupling_counterfactual_audit.py)

---

## Part 1: Six-Model Replication (`MeanTint` vs. `Grayscale`, Grid-Free Full-Resolution `L*`)

We evaluated four open H&E pathology foundation models (`owkin/phikon` ViT-B/16 iBOT, `owkin/phikon-v2` ViT-L/16 DINOv2, `kaiko` ViT-B/16 DINOv2, `lunit` ViT-S/16 DINO) alongside two size-matched natural-image controls (`facebook/dinov2-base` ViT-B/14, `facebook/dinov2-small` ViT-S/14), using each model's declared native normalisation (`[0.5, 0.5, 0.5]` for `kaiko`; ImageNet mean/std for the others). Probes are fitted on original RGB training images only, and mean `(a*, b*)` tints are fitted strictly on each training split. Every condition preserves exact full-resolution `L*` with zero `32×32` downsampling.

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

### 1B. BreakHis 200× (breast, unnormalised H&E, 82 patients, 3 patient-disjoint folds)

To test whether the PathMNIST result depended on Macenko stain normalisation or strong class–colour correlation (`SemanticFloor` palette `r = 0.894`), we repeated the exact 6-model audit on unnormalised breast H&E tiles from `BreakHis` at 200× (`1,197` images across `82` distinct patients, capped at 15 images per patient; `SemanticFloor` 8-subtype palette `r = 0.281`; 3 strictly patient-disjoint folds; 82-patient cluster-bootstrap 95% CIs, `2,000` resamples).

![BreakHis 200x unnormalised breast H&E sample strip](assets/breakhis_sample_strip.png)

![Six-model MeanTint vs Grayscale replication on BreakHis 200x](assets/fig_breakhis_6model_replication.png)

| Model | Domain | 2-Class Benign/Malig `Orig` / `MT` / `Gray` | 2-Class `MT − Gray` [82-pat CI] | 8-Class Subtypes `Orig` / `MT` / `Gray` | 8-Class `MT − Gray` [82-pat CI] | `cos(MT)` vs `cos(Gray)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Pathology | 84.2 / 50.8 / 73.6 | −22.8 [−30.5, −15.2] | 38.2 / 17.4 / 23.4 | −5.9 [−12.0, −0.7] | 0.495 vs 0.645 |
| `owkin/phikon-v2` (DINOv2, L) | Pathology | 87.2 / 53.0 / 71.3 | −18.3 [−24.6, −12.2] | 38.0 / 17.1 / 22.8 | −5.7 [−12.6, +0.9] | 0.417 vs 0.578 |
| `kaiko` (DINOv2, B) | Pathology | 88.1 / 54.7 / 75.9 | −21.2 [−27.6, −14.4] | 37.5 / 23.8 / 31.5 | −7.7 [−13.8, −2.6] | 0.688 vs 0.705 |
| `lunit` (DINO, S) | Pathology | 85.5 / 66.1 / 74.8 | −8.7 [−13.8, −3.5] | 37.4 / 28.2 / 27.2 | +1.0 [−3.4, +5.4] | 0.788 vs 0.789 |
| `dinov2-base` (Natural, B) | Natural | 80.2 / 60.1 / 66.1 | −6.0 [−11.2, −0.8] | 30.5 / 22.7 / 25.1 | −2.4 [−7.0, +2.2] | 0.943 vs 0.947 |
| `dinov2-small` (Natural, S) | Natural | 81.2 / 59.5 / 55.4 | +4.2 [−1.2, +9.5] | 30.4 / 22.5 / 20.0 | +2.5 [−3.4, +8.2] | 0.948 vs 0.918 |

*(GrayProbe ceilings on 2-class BreakHis: `Phikon 84.0%`, `Phikon-v2 83.1%`, `Kaiko 82.1%`, `Lunit 77.7%`, `DINOv2-base 73.9%`, `DINOv2-small 70.5%`.)*

On 2-class Benign vs. Malignant BreakHis, `MeanTint` collapses `Phikon` (`50.8%`), `Phikon-v2` (`53.0%`), and `Kaiko` (`54.7%`) near chance (`−18.3` to `−22.8` points below `Grayscale`) and lowers `Lunit` by `−8.7% [−13.8, −3.5]`. Natural `DINOv2-base` also shows a smaller drop (`−6.0% [−11.2, −0.8]`, roughly 3× smaller than the three ViT-B/L pathology FMs), while `DINOv2-small` stays positive (`+4.2%`). Note that 8-class subtype balanced accuracy is modest (`37–38%` vs. `12.5%` chance) because several benign subtypes contain only 3–4 patients.

---

## Part 2: Beyond Frozen Linear Probes (MLP & Partial Fine-Tuning)

To check whether `MeanTint < Grayscale` is an artefact of frozen linear probing, we compared a frozen L2 linear probe, a frozen 2-layer MLP (`768 → 256 → LayerNorm → GELU → Dropout(0.2) → 9`), and end-to-end partial fine-tuning of the last 2 transformer blocks (blocks 10–11 + final LayerNorm + head, AdamW, `lr = 5e-5` on blocks, `1e-3` on head, 10 epochs) on PathMNIST (`seed = 0`, `600` train / `300` test, trained strictly on unmodified RGB):

| Model | Classifier Head | `Orig` | `MeanTint` | `Grayscale` | `MeanTint − Gray` [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `owkin/phikon` (iBOT, B) | Frozen Linear Probe | 100.0 | 89.7 | 96.4 | −6.7 [−10.8, −2.8] |
| | Frozen 2-Layer MLP | 100.0 | 87.9 | 94.2 | −6.3 [−10.7, −1.9] |
| | Fine-Tune Last 2 Blocks | 100.0 | 90.3 | 97.5 | −7.2 [−11.7, −2.9] |
| `kaiko` (DINOv2, B) | Frozen Linear Probe | 98.5 | 93.0 | 97.5 | −4.4 [−7.2, −2.1] |
| | Frozen 2-Layer MLP | 98.5 | 93.1 | 96.8 | −3.6 [−6.5, −1.3] |
| | Fine-Tune Last 2 Blocks | 99.8 | 92.1 | 97.9 | −5.9 [−8.6, −3.4] |

The penalty is unchanged under both nonlinear heads and end-to-end fine-tuning of the final two transformer blocks.

---

## Part 3 (Exploratory): Stain Counterfactuals & Layer-by-Layer CLS Geometry

> **Exploratory note:** Part 3 runs on a single PathMNIST split (`seed = 0`, `n = 300` test tiles, 20 unadjusted comparisons across 5 models × 4 non-gray conditions) without pre-registered predictions. It is hypothesis-generating rather than a confirmatory test of mechanism.

To probe which kinds of colour error hurt more than removing colour, we constructed six full-resolution (`224×224`, exact matched `L*`) counterfactuals with all stain parameters fitted strictly on the 600 training tiles:

1. `Orig`: unmodified H&E.
2. `SyntheticHE_from_L`: zero test colour; smooth 1-D empirical training-set lookup `L* → E[a*, b* | L*]` (neutral white background, pink mid-tones, purple-blue dark nuclei).
3. `Grayscale`: exact `L*`, `a* = b* = 0`.
4. `EosinOnly_from_L`: zero test colour; neutral white background preserved, tissue optical density painted along the training-set Macenko eosin vector.
5. `MeanTint`: uniform training-set mean `(ā*, b̄*)` everywhere, including white background.
6. `Macenko_SwappedHE`: real H&E palette and white background, with Macenko haematoxylin and eosin vectors swapped (pink nuclei, purple stroma).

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

What Part 3 suggests — and what it does not show:
1. **Inaccurate colour is generally worse than no colour on PathMNIST:** Across the pathology models, every synthetic colour condition tends to score at or below `Grayscale`, whereas natural `DINOv2-base` scores at or above `Grayscale` on `SyntheticHE_from_L`, `EosinOnly_from_L`, and `MeanTint`. Preserving a white background (`EosinOnly_from_L`) does not remove the drop (`−8.0%` to `−9.9%` in `Phikon`, `Phikon-v2`, `Kaiko`).
2. **A pure "stain-coupling" explanation is only partially supported:** Swapping H↔E (`Macenko_SwappedHE`) produces the largest drop in three models (`Phikon −26.6%`, `Kaiko −15.6%`, `Lunit −10.1%`), but in `Phikon-v2` (`−7.7%`) it sits level with `EosinOnly_from_L` (`−8.5%`) and `MeanTint` (`−6.0%`). Moreover, a physically valid lightness-only H&E colouring (`SyntheticHE_from_L`) still falls below `Grayscale` in `Phikon` (`−8.3%`) and `Kaiko` (`−4.7%`), which a pure stain-coupling account would not predict.
3. **CLS cosine similarity describes geometry only and does not track accuracy:** In Panels C and D, `Grayscale` starts lowest at Block 1 and crosses above `MeanTint`, `EosinOnly_from_L`, and `Macenko_SwappedHE` at Block 4/12 (`Phikon`) and Block 7–8/24 (`Phikon-v2`), whereas `DINOv2-base` shows no crossover. However, `SyntheticHE_from_L` stays closer to `Orig` in CLS cosine similarity than `Grayscale` at *every* block of `Phikon` (and `Phikon-v2`), yet still scores `8.3` points lower than `Grayscale` on `Phikon`. Thus, isotropic CLS cosine similarity cannot explain the linear-probe accuracy drops.

---

## Relation to Recent Stain-Robustness Benchmarks

Recent pathology foundation-model robustness benchmarks evaluate multi-center confounding, realistic H&E stain/scanner variation, and fine-tuning mitigation — including **PathoROB** ([arXiv:2507.17845](https://arxiv.org/abs/2507.17845)), **CRoMa** ([arXiv:2607.25497](https://arxiv.org/abs/2607.25497)), **H&E staining-variation evaluation protocols** ([arXiv:2603.12886](https://arxiv.org/abs/2603.12886)), **REET / PPI** ([arXiv:2607.04401](https://arxiv.org/abs/2607.04401)), and **robustifying fine-tuning** ([Filiot et al., arXiv:2607.22861](https://arxiv.org/abs/2607.22861)). Full-text keyword checks across `2507.17845`, `2603.12886`, `2607.22861`, and `2607.04401` found no comparison of uniform plausible tint against pure grayscale (`MeanTint < Grayscale`).

---

## Scope & Limitations

- **Task and dataset dependence:** All four pathology FMs show clear `MeanTint < Grayscale` drops on PathMNIST (9-class colon) and BreakHis 200× (2-class breast across 82 patients), whereas CAMELYON17-WILDS (binary lymph node) is clearly negative only on `Phikon`. Understanding why CAMELYON17 behaves differently from BreakHis and PathMNIST remains open.
- **Part 2 & Part 3 scope:** The MLP / partial fine-tuning check and the 6-condition stain counterfactuals were run on a single PathMNIST split (`seed = 0`, `n = 300`); full end-to-end fine-tuning of all 12/24 blocks has not yet been tested.
- **Grayscale of stained slides ≠ unstained brightfield tissue:** Chemical H&E staining creates the physical lightness contrast (`L*`) preserved in `Grayscale`.
