# Companion Study 2: Multi-Hospital Confounder & Baseline Protocol on CAMELYON17-WILDS

**Reproducible script:** [`examples/camelyon17_protocol.py`](../examples/camelyon17_protocol.py)

---

## Protocol Overview

Multi-centre histopathology datasets mix two colour signals: genuine stain differences tied to pathology, and hospital- or scanner-specific staining variation. This study demonstrates a three-stage confounder and baseline protocol using both `SemanticFloor` and `LuminanceFloor` on a patient-disjoint balanced subset of **CAMELYON17-WILDS** (`1,920` `96×96` H&E lymph-node patches across all 5 hospitals):

- `train_id`: `873` tiles (`498` normal, `375` tumor) from training hospitals `0, 3, 4` (`22` patients)
- `ID_test`: `327` tiles (`102` normal, `225` tumor) from training hospitals `0, 3, 4` (`4` unseen patients; zero patient overlap with `train_id`)
- `OOD_Hosp1`: `360` tiles (`180` normal, `180` tumor) from unseen validation hospital `1` (`8` patients)
- `OOD_Hosp2`: `360` tiles (`180` normal, `180` tumor) from unseen test hospital `2` (`9` patients)

All classification scores report **balanced accuracy** (`(normal_recall + tumor_recall) / 2`) with 2,000-resample paired bootstrap 95% CIs (foundation models) or mean ± SD across 3 training seeds (ResNets).

![CAMELYON17 5-hospital montage](assets/camelyon17_5hospitals_montage.png)
*Sample patches across all 5 CAMELYON17 hospitals (rows 1–5 = Hospitals 0–4; left two columns = normal, right two = tumor). Hospital 2 (row 3) exhibits a strong violet-magenta stain shift; Hospital 1 (row 2) is darker in lightness (`L*`) with muted chroma.*

---

## Stage 1 & Stage 2: Pre-Training Confounder Audit (`SemanticFloor` + `LuminanceFloor`)

Before training any classifier, `SemanticFloor` and `LuminanceFloor` separate Hospital 1 and Hospital 2 into two distinct types of domain shift:

1. **Hospital- vs. tumour-palette correlation (`SemanticFloor`):** Across all 5 hospitals (patient-disjoint split), `SemanticFloor(hospital_id → 11-colour palette)` reaches chromatic `r = 0.169` vs. `0.145` for `SemanticFloor(tumor_label → palette)`. More tellingly, fitting `SemanticFloor(tumor_label → palette)` strictly on training hospitals `0, 3, 4` yields **`r = +0.281`** on `ID_test` and **`r = +0.285`** on `OOD_Hosp1`, then **flips sign to `r = −0.469`** on `OOD_Hosp2`. Any classifier relying on training-hospital tumour-colour shortcuts faces an inverted colour cue on Hospital 2.
2. **Lightness shift vs. chromatic stain shift (`LuminanceFloor` fitted on `train_id` in `6.8s`; train `PC1 = 148.8° [79.6% var]`, `PC2 = 58.8°`; OOF `R²`: `a* = +0.504`, `b* = +0.400`):**
   - `ID_test` (`H0,3,4`): `Floor ΔE00 = 4.90`, `MeanTint = 5.92`, `Gray = 18.25`, `HueErr = 13.1°`, spatial `two_way`: `a* = 0.861`, `b* = 0.972`, `PC2 = 0.740`.
   - `OOD_Hosp1` (`L* = 51.8`, `a* = 21.1`, `b* = −13.0`): primarily a **lightness shift**; chromatic predictability stays close to ID (`Floor ΔE00 = 5.04`, `HueErr = 11.9°`, `PC2 = 0.742`).
   - `OOD_Hosp2` (`L* = 58.8`, `a* = 30.9`, `b* = −27.0`): a strong **chromatic shift**; `Floor ΔE00` rises to `8.76` (`MeanTint = 11.19`), `HueErr` rises to `17.6°`, and `PC2` `two_way` drops to `0.610`.

![CAMELYON17 OOD Hospital 2 7-step counterfactual strip](assets/strip_ood_hosp2.png)
*Unseen Hospital 2 tumor patch across all 7 counterfactuals (left to right: `Orig_full`, `Orig_32`, `LuminanceFloor`, `MeanTint`, `CrossHospitalChroma`, `Grayscale`, `BlurredL_RealChroma`). `LuminanceFloor` (fitted on training hospitals `0, 3, 4`) preserves cellular morphology while mapping Hospital 2's violet-magenta stain back into the training-hospital H&E palette with zero test colour.*

---

## Stage 3: Downstream Classifiers Across ID and Unseen Hospitals

![CAMELYON17 Stage 1 confounder map and Stage 3 OOD Hospital 2 results](assets/fig_camelyon17_protocol.png)

Balanced accuracy (%) on `ID_test`, `OOD_Hosp1`, and `OOD_Hosp2`:

| Model | Domain | `Orig_full` | `Orig_32` | `LuminanceFloor` | `MeanTint` | `CrossHosp` | `Grayscale` | `BlurredL+Col` | `GrayProbe` | `BeyondFloor` (`Orig_32 − Floor`) | `Floor − Gray` | `Floor − Orig` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` | `ID_test` | 94.8 | 94.7 | 93.9 | 91.9 | 92.0 | 93.5 | 50.4 | 95.2 | +0.8 [−1.4, +3.3] | +0.4 [−2.3, +3.0] | −0.9 [−3.5, +1.4] |
| | `OOD_Hosp1` | 93.3 | 93.1 | 91.7 | 91.9 | 91.4 | 94.2 | 50.0 | 92.5 | +1.4 [−0.7, +3.4] | −2.5 [−4.7, −0.3] | −1.7 [−3.8, +0.6] |
| | `OOD_Hosp2` | 97.5 | 98.3 | 95.0 | 94.7 | 92.2 | 91.1 | 50.8 | 85.0 | +3.3 [+1.4, +5.3] | +3.9 [+1.0, +7.1] | −2.5 [−4.7, −0.2] |
| `facebook/dinov2-small` | `ID_test` | 88.8 | 90.6 | 89.9 | 89.3 | 84.9 | 83.3 | 50.9 | 89.5 | +0.7 [−1.9, +3.3] | +6.6 [+3.0, +10.0] | +1.1 [−1.9, +3.9] |
| | `OOD_Hosp1` | 82.5 | 81.1 | 80.8 | 78.9 | 76.1 | 68.9 | 50.6 | 76.4 | +0.3 [−1.7, +2.3] | +11.9 [+8.5, +15.4] | −1.7 [−4.6, +1.2] |
| | `OOD_Hosp2` | 85.8 | 83.3 | 84.7 | 84.4 | 83.9 | 74.2 | 51.7 | 84.4 | −1.4 [−4.1, +1.3] | +10.6 [+6.7, +14.4] | −1.1 [−3.6, +1.4] |
| `ResNet_StandardRGB` *(3 seeds)* | `ID_test` | 74.0 ± 0.9 | 75.4 | 82.4 ± 0.8 | 78.3 | 57.0 | 49.8 ± 0.2 | 65.1 | — | −7.0 ± 2.0 | +32.6 ± 0.8 | +8.4 ± 1.6 |
| | `OOD_Hosp1` | 68.4 ± 0.5 | 68.6 | 77.0 ± 1.0 | 60.8 | 58.2 | 50.0 ± 0.0 | 64.3 | — | −8.4 ± 1.0 | +27.0 ± 1.0 | +8.6 ± 0.6 |
| | `OOD_Hosp2` | 51.9 ± 2.0 | 52.9 | 73.2 ± 0.5 | 55.3 | 56.7 | 50.0 ± 0.0 | 73.8 | — | −20.4 ± 3.6 | +23.2 ± 0.5 | +21.4 ± 2.6 |
| `ResNet_ColorJitter` *(3 seeds)* | `ID_test` | 76.3 ± 1.4 | 77.1 | 77.7 ± 1.0 | 76.6 | 76.0 | 76.2 ± 1.0 | 44.9 | — | −0.6 ± 0.6 | +1.5 ± 0.3 | +1.4 ± 0.4 |
| | `OOD_Hosp1` | 68.5 ± 0.9 | 68.0 | 71.0 ± 0.5 | 68.1 | 68.7 | 64.9 ± 0.5 | 50.6 | — | −3.1 ± 0.6 | +6.1 ± 1.0 | +2.5 ± 1.3 |
| | `OOD_Hosp2` | 54.5 ± 1.1 | 56.6 | 63.7 ± 0.9 | 60.9 | 60.4 | 56.3 ± 2.1 | 81.4 | — | −7.1 ± 1.1 | +7.4 ± 2.4 | +9.2 ± 1.9 |

---

## Key Observations

1. **Stage 1's `SemanticFloor` sign flip predicted Hospital 2's CNN collapse — and `LuminanceFloor` rescued it with zero test colour:** `ResNet_StandardRGB` collapsed from `74.0%` (`ID_test`) to `51.9 ± 2.0%` on `OOD_Hosp2` (and `50.0%` on grayscale). Stripping Hospital 2's colour and repainting from `L*` with training-hospital `LuminanceFloor` lifted balanced accuracy by **`+21.4 ± 2.6` points to `73.2 ± 0.5%`** (and lifted `ResNet_ColorJitter` by `+9.2 ± 1.9` points, `54.5% → 63.7%`). On `ResNet_StandardRGB`, `LuminanceFloor` even outperformed `Orig_full` on unseen patients in the training hospitals (`+8.4 ± 1.6` pts) and Hospital 1 (`+8.6 ± 0.6` pts), while uniform `MeanTint` only partially helped (`55.3%` on Hosp 2, `60.8%` on Hosp 1). This shows that the CNN's cross-hospital failure was driven heavily by stain-colour overfitting — and that a 5-second linear grayscale-to-colour floor isolates how much OOD error is purely chromatic.
2. **`DINOv2-small` shows zero `BeyondFloor` reliance across all three domains, masked by grayscale OOD shock:** `BeyondFloor` (`Orig_32 − Floor`) straddles zero on `ID_test` (`+0.7% [−1.9, +3.3]`), `OOD_Hosp1` (`+0.3% [−1.7, +2.3]`), and `OOD_Hosp2` (`−1.4% [−4.1, +1.3]`), and `BlurredL+Col` sits at chance (`50.6–51.7%`). Naive grayscale ablation would nevertheless report a `5.5–13.6` point drop purely from unfamiliarity with neutral grey (`Floor − Gray = +6.6%` to `+11.9%`).
3. **`owkin/phikon` is largely stain-robust (`93.3–97.5%`) with domain-dependent colour behaviour:** `BlurredL+Col` sits at exact chance (`50.0–50.8%`) on every domain, confirming morphology drives classification. On `OOD_Hosp1`, `Phikon` shows a small plausible-colour dip below grayscale (`Floor − Gray = −2.5% [−4.7, −0.3]`, `91.7%` vs. `94.2%`), similar in direction to PathMNIST. On `OOD_Hosp2`, however, `Phikon` gains modestly from Hospital 2's high-contrast stain (`BeyondFloor = +3.3% [+1.4, +5.3]`; `Floor` beats `Gray` by `+3.9% [+1.0, +7.1]`). Plausible-colour override is therefore task- and stain-dependent rather than universal — underscoring why running the protocol per cohort is informative.

---

## Limitations

- **Compact subset & patient counts:** We sampled `1,920` balanced patches across all 5 hospitals (`22` train patients, `4` unseen `ID_test` patients, `8` Hospital 1 patients, `9` Hospital 2 patients) rather than all `455,954` WILDS patches; `ID_test` in particular spans only 4 unseen patients.
- **Frozen linear probes vs. fine-tuning:** `Phikon` and `DINOv2-small` were evaluated via frozen CLS linear probes on `96×96` patches upsampled to `224×224`, whereas the compact ResNets were trained from scratch on `96×96`.
- **Linear floor bound:** `LuminanceFloor` captures linearly predictable stain colour from `32×32` grayscale features; `BeyondFloor` measures colour reliance beyond this linear predictor.
