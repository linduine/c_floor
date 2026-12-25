# Companion Study 2: Multi-Hospital Protocol on CAMELYON17-WILDS

**Reproducible script:** [`examples/camelyon17_protocol.py`](../examples/camelyon17_protocol.py) (`--max-per-patient-label 20`)

---

## Protocol Summary

Given a multi-hospital dataset and a trained classifier, the `c_floor` checking protocol runs in three steps: (1) measure unsupervised hospital stain shift with `SemanticFloor(hospital_id → 11-colour palette)` and training-fitted `LuminanceFloor` ($\Delta E_{00}$, `hue_error`), plus post-hoc labelled class-conditional CIELAB checks when labels are available; (2) evaluate the classifier across original RGB, matched-resolution `Orig_32`, standard stain-normalisation baselines (`Reinhard_Lab`, `Macenko`), zero-test-colour `LuminanceFloor`, uniform `MeanTint`, pure `Grayscale`, and `BlurredL_RealChroma`; (3) compute patient-cluster bootstrap 95% CIs on pairwise differences to separate unfamiliarity with neutral grey (`MeanTint − Gray`), brightness-predictable spatial tint (`Floor − MeanTint`), reliance beyond a linear grayscale predictor (`BeyondFloor = Orig_32 − Floor`), and plausible-colour override (`MeanTint < Gray` or `Floor < Gray`).

---

## Dataset & Splits (All 43 Patients, 3 Disjoint Patient Folds)

We sampled `1,367` balanced `96×96` H&E patches spanning all **43 distinct patients** in our 5-hospital CAMELYON17-WILDS subset (capped at 20 patches per `(patient, label)` to prevent any single slide from dominating):

- Training hospitals (`0, 3, 4`): `26` patients split into **3 strictly disjoint patient folds** (`Fold 0`: `10` unseen ID patients, `n = 301`; `Fold 1`: `8` patients, `n = 273`; `Fold 2`: `8` patients, `n = 243`). Pooling out-of-fold predictions evaluates `ID_test` across all `26` training-hospital patients.
- Unseen `OOD_Hosp1` (validation center `1`): `240` tiles across `8` patients.
- Unseen `OOD_Hosp2` (test center `2`): `310` tiles across `9` patients.

All confidence intervals use **patient-cluster bootstrapping** (`2,000` resamples drawing patients with replacement).

---

## Stage 1: Unsupervised Stain Shift & Post-Hoc Class-Conditional CIELAB

- **Unsupervised check (no unseen-hospital labels):** `SemanticFloor(hospital_id → 11-colour palette)` reaches chromatic `r = 0.424` across all 5 hospitals (patient-disjoint split).
- **Post-hoc labelled check (requires hospital labels):** Fitting `SemanticFloor(tumor_label → palette)` on training hospitals `0, 3, 4` yields `r = +0.257` on `OOD_Hosp1` and flips to `r = −0.476` on `OOD_Hosp2`.
- **Per-hospital Normal vs. Tumor mean CIELAB `(L*, a*, b*)`:**
  - Hospital 0 (`train`): Norm `(69.0, 15.6, −6.9)` vs. Tum `(67.4, 17.5, −8.6)` (`ΔL = −1.6, Δa = +1.9, Δb = −1.7`)
  - Hospital 1 (`OOD-val`): Norm `(52.0, 17.6, −11.7)` vs. Tum `(54.4, 21.8, −13.1)` (`ΔL = +2.4, Δa = +4.2, Δb = −1.4`)
  - Hospital 2 (`OOD-test`): Norm `(61.5, 27.5, −23.1)` vs. Tum `(55.7, 34.5, −31.1)` (`ΔL = −5.8, Δa = +7.0, Δb = −8.0`)
  - Hospital 3 (`train`): Norm `(58.4, 20.2, −9.7)` vs. Tum `(65.8, 24.1, −8.8)` (`ΔL = +7.4, Δa = +3.9, Δb = +0.9`)
  - Hospital 4 (`train`): Norm `(72.5, 18.9, −15.2)` vs. Tum `(70.9, 22.5, −17.0)` (`ΔL = −1.6, Δa = +3.6, Δb = −1.8`)

![Hospital 2 8-condition visual strip](assets/strip_ood_hosp2_all9.png)
*Unseen Hospital 2 tumor tile across all 8 conditions (left to right: `Orig_full`, `Orig_32`, `Reinhard_Lab`, `Macenko`, `LuminanceFloor`, `MeanTint`, `Grayscale`, `BlurredL_RealChroma`).*

---

## Stage 2 & 3: 3-Fold Balanced Accuracy & Patient-Cluster Bootstrap

> **Methodological note on `owkin/phikon` under OOD stain shift:** On the two unseen hospitals, reducing chroma resolution to `32×32` alone (`Orig_32` vs. `Orig`) lowers `owkin/phikon` balanced accuracy by `11.5–14.8` points (`92.8% → 81.3%` on `OOD_Hosp1`; `91.9% → 77.1%` on `OOD_Hosp2`), compared with a `1.4`-point drop on `ID_test` (`95.3% → 93.9%`). Because `LuminanceFloor` also predicts chroma on a `32×32` grid, floor-based comparisons for `Phikon` on unseen hospitals are confounded by that resolution sensitivity. **For `Phikon`, grid-free `MeanTint` is the control to trust** — and `MeanTint < Gray` replicates the PathMNIST finding on a second dataset.

![CAMELYON17 MeanTint-Gray sign flip and Hospital 2 normaliser comparison](assets/fig_camelyon17_protocol.png)

3-fold mean ± SD balanced accuracy (%) across `ID_test` (`26` pooled patients), `OOD_Hosp1` (`8` patients), and `OOD_Hosp2` (`9` patients):

| Model | Domain | `Orig` | `Orig_32` | `Reinhard_Lab` | `Macenko` | `LuminanceFloor` | `MeanTint` | `Grayscale` | `BlurredL` `(R0/R1)` | `MeanTint − Gray` [patient 95% CI] | `Floor − Orig` [patient 95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` | `ID_test` (26p) | 95.3 ± 2.1 | 93.9 | 85.8 | 85.8 | 89.3 ± 4.2 | 80.4 | 91.1 | 50.7 (100/2) | −10.9 [−18.6, −4.0] | −5.7 [−9.1, −2.4] |
| | `OOD_Hosp1` (8p) | 92.8 ± 0.0 | 81.3 | 89.9 | 88.5 | 83.8 ± 11.8 | 78.0 | 91.6 | 49.9 (100/0) | −3.4 [−5.6, −1.6] | −1.2 [−4.7, +5.2] |
| | `OOD_Hosp2` (9p) | 91.9 ± 1.2 | 77.1 | 79.0 | 85.9 | 84.4 ± 2.1 | 81.6 | 88.2 | 57.5 (100/15) | −2.2 [−6.7, +1.8] | −8.4 [−13.4, −3.5] |
| `facebook/dinov2-small` | `ID_test` (26p) | 88.0 ± 3.1 | 85.5 | 86.1 | 86.5 | 84.6 ± 5.3 | 86.3 | 81.7 | 49.2 (97/2) | +5.0 [+1.3, +8.9] | −3.5 [−5.8, −1.2] |
| | `OOD_Hosp1` (8p) | 84.9 ± 3.7 | 81.6 | 84.0 | 86.2 | 82.8 ± 4.3 | 82.5 | 78.7 | 53.3 (98/9) | +8.4 [+0.9, +15.9] | −1.6 [−6.0, +3.1] |
| | `OOD_Hosp2` (9p) | 83.8 ± 0.7 | 80.8 | 77.5 | 83.8 | 85.8 ± 1.4 | 82.8 | 76.0 | 53.9 (98/10) | +7.8 [+3.6, +12.6] | +7.0 [+0.3, +16.9] |
| `ResNet_StandardRGB` | `ID_test` (26p) | 82.1 ± 5.2 | 81.5 | 50.3 | 69.1 | 78.8 ± 6.1 | 77.9 | 54.4 | 62.6 (37/88) | +23.6 [+15.7, +31.2] | −3.7 [−7.0, +0.1] |
| | `OOD_Hosp1` (8p) | 76.8 ± 3.9 | 76.8 | 58.4 | 73.8 | 76.0 ± 4.0 | 72.7 | 50.8 | 59.6 (24/95) | +23.8 [+2.7, +46.2] | −1.9 [−5.0, +0.0] |
| | `OOD_Hosp2` (9p) | 70.8 ± 13.0 | 75.5 | 36.1 | 64.5 | 72.5 ± 3.5 | 71.3 | 49.6 | 81.1 (66/96) | +24.0 [+15.1, +32.8] | −3.4 [−8.8, +1.2] |
| `ResNet_ColorJitter` | `ID_test` (26p) | 78.6 ± 5.7 | 77.8 | 56.6 | 72.4 | 77.3 ± 8.6 | 76.8 | 70.8 | 40.6 (77/4) | +5.8 [+2.1, +10.2] | −1.1 [−3.6, +1.4] |
| | `OOD_Hosp1` (8p) | 73.5 ± 2.9 | 70.5 | 58.1 | 71.0 | 70.0 ± 1.2 | 70.9 | 66.5 | 44.7 (34/56) | +3.1 [+0.8, +5.7] | −5.6 [−8.8, −3.0] |
| | `OOD_Hosp2` (9p) | 61.0 ± 6.2 | 61.8 | 48.6 | 63.9 | 64.3 ± 1.2 | 64.0 | 61.4 | 75.8 (63/89) | +3.8 [−0.3, +9.3] | +1.7 [−0.6, +5.2] |

*(GrayProbe ceilings on `Grayscale`: `Phikon` = `94.7%` ID / `89.7%` Hosp 1 / `91.4%` Hosp 2; `DINOv2` = `86.0%` ID / `78.1%` Hosp 1 / `82.2%` Hosp 2.)*

---

## Findings & Explicit Resolution of Earlier Anomalies

1. **Replicated finding — `MeanTint < Gray` on `owkin/phikon` holds under patient-cluster bootstrapping:**
   - Applying a uniform, grid-free training-hospital pink tint (`MeanTint`, zero `32×32` chroma downsampling) lowers `owkin/phikon` balanced accuracy below pure `Grayscale` on `ID_test` (`−10.9% [−18.6, −4.0]`, 26 patients) and `OOD_Hosp1` (`−3.4% [−5.6, −1.6]`, 8 patients; `OOD_Hosp2` is `−2.2% [−6.7, +1.8]`, interval includes zero). This replicates the PathMNIST finding on a second dataset.
   - Every other model shows the opposite sign: `MeanTint` outperforms `Grayscale` on `DINOv2-small` (`+5.0%` to `+8.4%`), `ResNet_StandardRGB` (`+23.6%` to `+24.0%`), and `ResNet_ColorJitter` (`+3.1%` to `+5.8%`). On `ResNet_StandardRGB`, almost all of `Floor − Gray` (`+24.1` to `+26.2` pts) is already captured by uniform `MeanTint − Gray` (`+23.6` to `+24.0` pts), isolating unfamiliarity with neutral grey rather than spatially predicted chroma.
   - Because `Orig_32` alone costs `Phikon` `11.5–14.8` points on `OOD_Hosp1`/`OOD_Hosp2`, `MeanTint` (not `32×32` `LuminanceFloor`) is the reliable control for `Phikon` under stain shift.
2. **Comparison against `Reinhard_Lab` and `Macenko` — and correction of the earlier ResNet jump:**
   - With all 43 patients, 3 folds, and a stronger `32→256` ResNet (`ID = 82.1%`), `ResNet_StandardRGB` reaches `70.8 ± 13.0%` on `OOD_Hosp2` original RGB vs. `72.5 ± 3.5%` on `LuminanceFloor` (patient CI for `Floor − Orig = −3.4% [−8.8, +1.2]`, includes zero). The large `+21` point jump seen in the earlier single-split prototype was a property of the weaker `74%` CNN, not a general gain over original RGB — though `LuminanceFloor` sharply reduced fold-to-fold variance (`±3.5%` vs. `±13.0%`).
   - Per-tile `Reinhard_Lab` degrades both ResNets severely (`36–58%`) because matching per-tile `L*` mean/std distorts cellular brightness contrast; `Macenko` avoids that failure (`64.5–73.8%` on ResNets; `85.8–88.5%` on `Phikon`). On `OOD_Hosp2`, `LuminanceFloor` slightly exceeds `Macenko` on `DINOv2-small` (`+4.4% [+2.1, +7.5]`) and matches `Macenko` within patient CIs on `Phikon` and both ResNets. Neither `Macenko`, `Reinhard_Lab`, nor `LuminanceFloor` outperforms `Orig_full` on `Phikon` (`91.9%`).
3. **Working hypothesis for the `BlurredL_RealChroma` anomaly (`75.8–81.1%` on Hospital 2 vs. `40.6%` on ID):**
   - On `Phikon` and `DINOv2`, blurring `L*` collapses tumor recall to `0–15%` (`R0 = 97–100%`), yielding chance balanced accuracy (`49–58%`) — consistent with reliance on cellular morphology.
   - On `ResNet_ColorJitter` `ID_test`, blurring `L*` similarly collapses tumor recall (`R0 = 77%`, `R1 = 4%`, bal = `40.6%`).
   - On `OOD_Hosp2`, both ResNets jump to `75.8–81.1%` (`R0 = 63–66%`, `R1 = 89–96%`). This pattern is consistent with a low-frequency contrast hypothesis: Hospital 2 has the strongest global class separation in lightness and chroma (`ΔL = −5.8`, `Δa = +7.0`, `Δb = −8.0`; Stage 1 table above), so blurring `L*` removes sharp out-of-distribution nuclear edges while leaving that coarse darkness and saturation contrast intact. That mechanism has not been directly tested here.
