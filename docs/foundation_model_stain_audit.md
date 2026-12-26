# Companion Study 3: Multi-Model Replication & Exploratory Stain Counterfactuals

**Short answer:** Does `MeanTint < Grayscale` generalise across open H&E pathology foundation models? **Yes on PathMNIST** (all four pathology models drop below grayscale across three splits; neither natural-image model does), and **no on CAMELYON17-WILDS** (only `owkin/phikon` is clearly negative across patients; `Phikon-v2` and `Kaiko` have wide or mixed intervals, and `Lunit` goes the other way at `+4.2% [+2.3, +6.1]`).

**Reproducible scripts:**
- 6-model replication (PathMNIST 3 splits & CAMELYON17 43 patients): [`examples/foundation_model_meantint_audit.py`](../examples/foundation_model_meantint_audit.py)
- Exploratory stain counterfactuals & layer geometry (PathMNIST, 1 split): [`examples/stain_coupling_counterfactual_audit.py`](../examples/stain_coupling_counterfactual_audit.py)

---

## Part 1: Six-Model Replication (`MeanTint` vs. `Grayscale`, Grid-Free Full-Resolution `L*`)

We evaluated four open H&E pathology foundation models (`owkin/phikon` ViT-B/16 iBOT, `owkin/phikon-v2` ViT-L/16 DINOv2, `kaiko` ViT-B/16 DINOv2, `lunit` ViT-S/16 DINO) alongside two size-matched natural-image controls (`facebook/dinov2-base` ViT-B/14, `facebook/dinov2-small` ViT-S/14), using each model's declared native normalisation (`[0.5, 0.5, 0.5]` for `kaiko`; ImageNet mean/std for the others). Linear probes are fitted on original RGB training images only, and mean `(a*, b*)` tints are fitted strictly on each training split. Every condition preserves exact full-resolution `L*` with zero `32×32` downsampling.

- **PathMNIST:** 9 colorectal tissue classes, 3 independent stratified splits (`600` train / `300` test per split; pooled `n = 900` image-level bootstrap 95% CIs, `2,000` resamples).
- **CAMELYON17-WILDS:** 43 distinct patients across 5 hospitals, 3 strictly patient-disjoint folds (`ID_test`: 26 pooled unseen training-hospital patients; `OOD_Hosp1`: 8 patients; `OOD_Hosp2`: 9 patients; 3-fold majority vote on OOD; patient-cluster bootstrap 95% CIs, `2,000` resamples).

![Six-model MeanTint vs Grayscale replication across PathMNIST and CAMELYON17](assets/fig_fm_meantint_replication.png)

| Model | Domain | PathMNIST `Orig` / `MT` / `Gray` | PathMNIST `MT − Gray` [95% CI] | PathMNIST `cos(MT)` vs `cos(Gray)` | CAM `ID_test` (26p) `MT − Gray` [pat CI] | CAM `OOD1` (8p) [pat CI] | CAM `OOD2` (9p) [pat CI] | CAM `ID` `cos(MT)` vs `cos(Gray)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (ViT-B/16, iBOT) | Pathology | 99.8 / 87.4 / 97.3 | −9.9 [−12.6, −7.4] | 0.597 vs 0.646 | −10.9 [−18.6, −4.0] | −3.4 [−5.6, −1.6] | −2.2 [−6.7, +1.8] | 0.586 vs 0.745 |
| `owkin/phikon-v2` (ViT-L/16, DINOv2) | Pathology | 99.6 / 92.0 / 98.3 | −6.3 [−8.5, −4.2] | 0.466 vs 0.595 | −6.8 [−14.8, +1.6] | −4.4 [−15.0, +12.8] | +7.9 [−6.9, +23.9] | 0.425 vs 0.591 |
| `kaiko` (ViT-B/16, DINOv2) | Pathology | 99.3 / 93.4 / 98.1 | −4.8 [−6.3, −3.3] | 0.682 vs 0.787 | −2.3 [−7.5, +1.7] | +6.9 [+0.6, +17.5] | −2.6 [−5.6, +0.9] | 0.659 vs 0.792 |
| `lunit` (ViT-S/16, DINO) | Pathology | 98.8 / 92.0 / 94.9 | −2.9 [−4.6, −1.4] | 0.842 vs 0.858 | +4.2 [+2.3, +6.1] | +1.6 [−0.6, +3.4] | +1.1 [−0.3, +2.5] | 0.749 vs 0.746 |
| `dinov2-base` (ViT-B/14) | Natural | 96.3 / 92.7 / 91.2 | +1.5 [−0.3, +3.3] | 0.930 vs 0.909 | +2.6 [−0.4, +5.6] | +1.9 [−1.2, +4.4] | +0.9 [−1.2, +2.8] | 0.935 vs 0.916 |
| `dinov2-small` (ViT-S/14) | Natural | 96.0 / 92.4 / 92.6 | −0.1 [−1.6, +1.3] | 0.950 vs 0.905 | +5.0 [+1.3, +8.9] | +8.4 [+0.9, +15.9] | +7.8 [+3.6, +12.6] | 0.948 vs 0.909 |

What Part 1 shows:
- **PathMNIST (9-class tissue typing):** All four independent H&E pathology models score lower under `MeanTint` than under `Grayscale` (every 95% CI excludes zero, from `−2.9` to `−9.9` points), whereas neither size-matched natural-image control does (`+1.5% [−0.3, +3.3]` and `−0.1% [−1.6, +1.3]`).
- **CAMELYON17-WILDS (binary tumor vs. normal):** The PathMNIST pattern does not replicate uniformly here. Only `Phikon` is clearly negative across patients (`−10.9% [−18.6, −4.0]` ID; `−3.4% [−5.6, −1.6]` Hosp 1). `Phikon-v2` leans negative on ID (`−6.8%`) and Hosp 1 (`−4.4%`) with wide patient intervals that include zero; `Kaiko` is near zero on ID (`−2.3%`) and Hosp 2 (`−2.6%`) and positive on dark Hosp 1 (`+6.9% [+0.6, +17.5]`); and `Lunit` goes the other way (`+4.2% [+2.3, +6.1]` ID).

---

## Part 2 (Exploratory): Stain Counterfactuals & Layer-by-Layer CLS Geometry

> **Exploratory note:** Part 2 runs on a single PathMNIST split (`seed = 0`, `n = 300` test tiles, 20 unadjusted comparisons across 5 models × 4 non-gray conditions) without pre-registered predictions. It is hypothesis-generating rather than a confirmatory test of mechanism.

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

What Part 2 suggests — and what it does not show:
1. **Inaccurate colour is generally worse than no colour on PathMNIST:** Across the pathology models, every synthetic colour condition tends to score at or below `Grayscale`, whereas natural `DINOv2-base` scores at or above `Grayscale` on `SyntheticHE_from_L`, `EosinOnly_from_L`, and `MeanTint`. Preserving a white background (`EosinOnly_from_L`) does not remove the drop (`−8.0%` to `−9.9%` in `Phikon`, `Phikon-v2`, `Kaiko`).
2. **A pure "stain-coupling" explanation is only partially supported:** Swapping H↔E (`Macenko_SwappedHE`) produces the largest drop in three models (`Phikon −26.6%`, `Kaiko −15.6%`, `Lunit −10.1%`), but in `Phikon-v2` (`−7.7%`) it sits level with `EosinOnly_from_L` (`−8.5%`) and `MeanTint` (`−6.0%`). Moreover, a physically valid lightness-only H&E colouring (`SyntheticHE_from_L`) still falls below `Grayscale` in `Phikon` (`−8.3%`) and `Kaiko` (`−4.7%`), which a pure stain-coupling account would not predict.
3. **CLS cosine similarity describes geometry only and does not track accuracy:** In Panels C and D, `Grayscale` starts lowest at Block 1 and crosses above `MeanTint`, `EosinOnly_from_L`, and `Macenko_SwappedHE` at Block 4/12 (`Phikon`) and Block 7–8/24 (`Phikon-v2`), whereas `DINOv2-base` shows no crossover. However, `SyntheticHE_from_L` stays closer to `Orig` in CLS cosine similarity than `Grayscale` at *every* block of `Phikon` (and `Phikon-v2`), yet still scores `8.3` points lower than `Grayscale` on `Phikon`. Thus, isotropic CLS cosine similarity cannot explain the linear-probe accuracy drops.

---

## Scope & Limitations

- **One dataset carries the 4-model headline:** PathMNIST tiles are stain-normalised and several of its 9 tissue classes differ strongly in colour (`SemanticFloor` palette `r = 0.894`). Because CAMELYON17 does not replicate the effect across all four pathology models, the clean PathMNIST separation may belong to properties of PathMNIST (multi-class tissue colour differences and stain normalisation) as much as to the models themselves, and needs testing on a second multi-class H&E dataset.
- **Part 2 is exploratory:** Single split (`seed = 0`, `n = 300`), 20 unadjusted comparisons, and post-hoc hypotheses.
- **Grayscale of stained slides ≠ unstained brightfield tissue:** Chemical H&E staining creates the physical lightness contrast (`L*`) preserved in `Grayscale`.
- **Frozen linear probes:** All evaluations audit frozen CLS embeddings with L2 linear probes rather than end-to-end fine-tuning.
