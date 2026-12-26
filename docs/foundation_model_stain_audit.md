# Companion Study 3: Multi-Model Replication & Counterfactual Stain-Coupling Audit

**Reproducible scripts:**
- 6-model replication (PathMNIST 3 splits & CAMELYON17 43 patients): [`examples/foundation_model_meantint_audit.py`](../examples/foundation_model_meantint_audit.py)
- 5-model stain-coupling & layer-by-layer depth audit (PathMNIST): [`examples/stain_coupling_counterfactual_audit.py`](../examples/stain_coupling_counterfactual_audit.py)

---

## Question

Companion Studies 1 and 2 showed that on `owkin/phikon`, replacing an H&E image's chroma with a grid-free uniform pink tint (`MeanTint`) lowered balanced accuracy below pure `Grayscale` on both PathMNIST and CAMELYON17-WILDS. Two follow-up questions remained:

1. **Generalisation:** Is `MeanTint < Grayscale` specific to `Phikon` (ViT-B/16, iBOT), or does it appear across other H&E pathology foundation models from different labs and SSL objectives — and how do size-matched natural-image DINOv2 backbones behave?
2. **Mechanism:** Does `MeanTint` hurt because it tints white glass/adipose pink, because it removes two-stain contrast, or because it violates the H&E morphology–stain coupling (purple-blue haematoxylin on nuclei vs. pink eosin on stroma/cytoplasm)? And at what transformer depth does the representation split occur?

---

## Part 1: Six-Model Replication (`MeanTint` vs. `Grayscale`, Grid-Free Full-Resolution `L*`)

We evaluated four open H&E pathology foundation models (`owkin/phikon` ViT-B/16 iBOT, `owkin/phikon-v2` ViT-L/16 DINOv2, `kaiko` ViT-B/16 DINOv2, `lunit` ViT-S/16 DINO) alongside two size-matched natural-image controls (`facebook/dinov2-base` ViT-B/14, `facebook/dinov2-small` ViT-S/14), using each model's declared native normalisation (`[0.5, 0.5, 0.5]` for `kaiko`; ImageNet mean/std for the others). Every condition preserves exact full-resolution `L*` with zero `32×32` downsampling.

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

Observations:
- **PathMNIST (9-class tissue typing):** All four independent H&E pathology models drop below `Grayscale` under `MeanTint` (every 95% CI excludes zero, from `−2.9` to `−9.9` points) and show lower final CLS cosine similarity to `Orig` under `MeanTint` than under `Grayscale`. Neither size-matched natural-image control drops below grayscale, and both show the opposite cosine ordering (`cos(MeanTint) > cos(Grayscale)`), ruling out backbone capacity as the explanation.
- **CAMELYON17-WILDS (binary tumor vs. normal):** At the representation level, `Phikon`, `Phikon-v2`, and `Kaiko` all keep `cos(MeanTint) < cos(Grayscale)` across every hospital (for `Phikon-v2`: `0.425 vs 0.591` ID, `0.541 vs 0.585` Hosp 1, `0.263 vs 0.488` Hosp 2), whereas both natural `DINOv2` models keep `cos(MeanTint) > cos(Grayscale)` everywhere. At the accuracy level, `Phikon` shows clear negative patient-cluster CIs on `ID_test` (`−10.9%`) and `OOD_Hosp1` (`−3.4%`); `Phikon-v2` shows negative point estimates on `ID_test` (`−6.8%`) and `OOD_Hosp1` (`−4.4%`) with wider patient intervals that include zero; `Kaiko` is near zero on `ID_test`/`OOD_Hosp2` and positive on dark `OOD_Hosp1` (`+6.9%`, where `Kaiko`'s grayscale accuracy drops to `80.6%`); and `Lunit` is positive on `ID_test` (`+4.2%`).

---

## Part 2: Counterfactual Stain-Physics Ladder & Layer-by-Layer Depth Curves

To test *why* uniform pink hurts H&E pathology models relative to grayscale, we constructed six full-resolution (`224×224`, exact matched `L*`) counterfactuals on PathMNIST (`seed = 0`, `600` train / `300` test), fitting all stain parameters strictly on the training split:

1. `Orig`: unmodified H&E.
2. `SyntheticHE_from_L`: zero test colour; smooth 1-D empirical training-set lookup `L* → E[a*, b* | L*]` (bright glass/adipose stays neutral white, mid-tone stroma receives eosin pink, dark nuclei receive haematoxylin purple-blue).
3. `Grayscale`: exact `L*`, `a* = b* = 0`.
4. `EosinOnly_from_L`: zero test colour; bright background stays pure white, all tissue optical density is painted along the training-set Macenko eosin vector (single-stain control isolating white-background preservation).
5. `MeanTint`: uniform training-set mean `(ā*, b̄*)` everywhere, including white background.
6. `Macenko_SwappedHE`: crisp real H&E palette and neutral white background, with Macenko haematoxylin and eosin stain vectors swapped (eosin-pink nuclei, haematoxylin-purple stroma).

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

Key findings from Part 2:
1. **Pink background is not the cause:** Preserving pure white glass/adipose in `EosinOnly_from_L` produces drops as large or larger than `MeanTint` on `Phikon` (`−9.9%`), `Phikon-v2` (`−8.5%`), and `Kaiko` (`−8.0%`), while improving natural `DINOv2-base` (`+3.4% [+0.3, +6.4]`).
2. **Inverting H&E morphology–stain coupling breaks all four pathology FMs, not natural `DINOv2-base`:** Swapping haematoxylin and eosin (`Macenko_SwappedHE`) drops every pathology model sharply below `Grayscale` (`−7.7%` to `−26.6%`), while `DINOv2-base` sits within noise of `Grayscale` (`−1.9% [−5.3, +1.3]`).
3. **Even physically valid lightness-only H&E (`SyntheticHE_from_L`) can fall below `Grayscale`:** `SyntheticHE_from_L` still lowers `Phikon` (`−8.3%`) and `Kaiko` (`−4.7%`) below `Grayscale` (on `Phikon-v2` it narrows to `−2.6% [−5.5, +0.2]`), showing that predicting plausible two-stain H&E colour solely from lightness `L*` can still hurt H&E foundation models relative to grayscale.
4. **Mid-network depth crossover (`~33%` depth) inside pathology FMs:** Extracting intermediate CLS tokens across all transformer blocks shows that `Grayscale` starts *farthest* from `Orig` in Block 1 (`Phikon`: `0.962`; `Phikon-v2`: `0.877`), then crosses above `MeanTint`, `EosinOnly_from_L`, and `Macenko_SwappedHE` at **Block 4/12** in `Phikon` and **Block 7–8/24** in `Phikon-v2` (where `Grayscale` actively climbs upward from `0.80` at Block 4 to `0.87` at Block 14 before descending to `0.68`, while the three biologically broken stains diverge to `0.55–0.59`). Size-matched natural `DINOv2-base` exhibits no crossover (`Grayscale` remains the lowest curve from Block 1 through Block 12).

---

## Scope & Limitations

- **Grayscale of stained slides ≠ unstained brightfield tissue:** Chemical H&E staining creates the physical lightness contrast (`L*`) present in `Grayscale`; these results address how H&E foundation models handle colour perturbations when sharp morphology is already present (e.g., grayscale H&E or label-free optical modalities providing nuclear contrast), not whether physical contrast can be omitted.
- **Frozen linear probes:** All evaluations audit frozen backbone CLS representations with L2 linear probes rather than end-to-end fine-tuning.
- **Single split for Part 2:** The 6-condition stain-coupling ladder and layer curves were run on PathMNIST `seed = 0` (`n = 300`, tile-level bootstrap CIs); Part 1 uses 3 splits on PathMNIST and 43 patients (3 folds, patient-cluster CIs) on CAMELYON17.
- **Internal localisation scope:** Layer-by-layer CLS cosine curves identify *at which depth* the representation divergence occurs, but do not yet localize individual attention heads or MLP channels via causal activation patching.
