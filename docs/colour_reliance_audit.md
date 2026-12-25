# Companion Study: Counterfactual Colour-Reliance Audit for Medical Classifiers

**Reproducible script:** [`examples/colour_reliance_audit.py`](../examples/colour_reliance_audit.py) (`python examples/colour_reliance_audit.py --splits 3`)

---

## Question

When an RGB classifier performs well on histopathology or dermoscopy images, how much did it rely on tissue colour vs. grayscale morphology?

The standard test — converting test images to grayscale — has two opposite failure modes:

1. **Out-of-distribution (OOD) shock in supervised RGB CNNs:** A model trained only on pink-and-purple H&E slides has never seen pure neutral grey (`a* = 0, b* = 0`). Accuracy can drop sharply on grayscale even when the model relies mostly on morphology.
2. **Plausible-colour override in self-supervised foundation models:** Models pretrained with grayscale and colour-jitter augmentations (such as `owkin/phikon` and `facebook/dinov2-small`) treat pure grayscale as in-distribution. They can score well on pure grayscale when colour is absent, yet still drop when plausible-looking but inaccurate H&E tint is present.

Here we use `c_floor.LuminanceFloor` as an in-distribution, zero-test-colour counterfactual to separate those effects.

---

## Method: 7-Step Matched Counterfactual Ladder

Each unseen test image is evaluated under seven CIELAB conditions. Conditions 1–6 preserve the exact full-resolution lightness channel (`L*`):

| # | Condition | Construction | Role |
| :-: | :--- | :--- | :--- |
| 1 | `Orig_full` | Unmodified RGB | Baseline |
| 2 | `Orig_32` | Full-res `L*` + real `32×32` `(a*, b*)` upsampled | Matched-resolution control (`Orig_full − Orig_32` = fine-scale chroma) |
| 3 | `LuminanceFloor` | Full-res `L*` + grayscale-predicted `32×32` `(a*, b*)` | Zero test colour, in-distribution RGB (`Orig_32 − Floor` = `BeyondFloor`, reliance on colour beyond what a linear grayscale model predicts) |
| 4 | `MeanTint` | Full-res `L*` + constant training-set mean `(ā*, b̄*)` | Uniform tint with zero `32×32` grid structure; checks for upsampling artefacts |
| 5 | `DiffClassChroma` | Full-res `L*` + real `32×32` `(a*, b*)` from a different-class tile | Sensitivity to wrong-class colour (`Floor − DiffClassChroma`) |
| 6 | `Grayscale` | Full-res `L*`, `a* = b* = 0` | Standard grayscale ablation |
| 7 | `BlurredL_RealChroma` | Blurred `L*` (`6.25%` of image height) + real full-res `(a*, b*)` | Colour with fine morphology removed |

For frozen foundation models (`owkin/phikon` ViT-B/16, `facebook/dinov2-small` ViT-S/14), we fit convex L2 multinomial linear probes (`5-fold` CV inside train) on RGB CLS embeddings, plus a grayscale-trained linear probe (`GrayProbe`) on grayscale embeddings to check how much morphology is linearly recoverable from the frozen backbone.

![PathMNIST 7-step counterfactual strip](assets/pathmnist_counterfactual_strip.png)
*PathMNIST H&E tile across all 7 conditions (left to right: `Orig_full`, `Orig_32`, `LuminanceFloor`, `MeanTint`, `DiffClassChroma`, `Grayscale`, `BlurredL_RealChroma`).*

![DermaMNIST 7-step counterfactual strip](assets/dermamnist_counterfactual_strip.png)
*DermaMNIST lesion across all 7 conditions. `Orig_full` and `Orig_32` preserve the central blue-grey pigment; `LuminanceFloor` keeps sharp borders and skin tone but predicts an ordinary brown-red tint from `L*` alone.*

---

## Main Finding: PathMNIST (3 Independent Splits, `600` train / `300` test)

Balanced accuracy (mean ± SD across 3 stratified splits):

| Model | `Orig_full` | `Orig_32` | `LuminanceFloor` | `MeanTint` | `Grayscale` | `BeyondFloor` (`Orig_32 − Floor`) | `Floor − Gray` | `GrayProbe` ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `owkin/phikon` (ViT-B/16) | 99.5 ± 0.3% | 98.0 ± 0.9% | 87.0 ± 2.0% | 87.7 ± 1.6% | 97.0 ± 1.6% | +11.1 ± 2.2% | −10.1 ± 3.3% | 99.3 ± 1.1% |
| `facebook/dinov2-small` (ViT-S/14) | 97.2 ± 0.6% | 94.2 ± 1.4% | 90.5 ± 0.9% | 94.1 ± 0.6% | 93.2 ± 0.2% | +3.7 ± 1.8% | −2.7 ± 1.0% | 96.1 ± 0.8% |
| `ResNet_StandardRGB` | 86.6 ± 2.4% | 85.7 ± 2.9% | 56.4 ± 6.1% | 47.9 ± 6.3% | 31.8 ± 7.7% | +29.3 ± 3.3% | +24.6 ± 13.1% | — |
| `ResNet_ColorJitter` | 75.3 ± 2.2% | 76.3 ± 3.2% | 68.1 ± 3.0% | 67.2 ± 2.3% | 65.2 ± 1.9% | +8.2 ± 2.1% | +2.8 ± 1.1% | — |

The clearest contrast is the opposite sign of `Floor − Gray` between `ResNet_StandardRGB` and `owkin/phikon`:

- **`ResNet_StandardRGB` (`Floor − Gray = +24.6 ± 13.1%`):** Naive grayscale drops balanced accuracy by 54.8 points (`86.6%` → `31.8%`). Using `MeanTint` splits that drop cleanly into four parts: `+16.1` points (`MeanTint − Gray`, `47.9%` vs. `31.8%`) from neutral grey being unfamiliar even under a uniform tint with zero image-specific colour; `+8.5` points (`Floor − MeanTint`, `56.4%` vs. `47.9%`) from spatially varying colour predictable linearly from brightness; `+29.3 ± 3.3` points (`BeyondFloor`, `Orig_32 − Floor`) from colour beyond the linear grayscale predictor; and `+0.9` points (`Orig_full − Orig_32`) from fine-scale chroma.
- **`owkin/phikon` (`Floor − Gray = −10.1 ± 3.3%`):** `Phikon`'s grayscale-trained linear probe reaches `99.3 ± 1.1%`, and its RGB probe stays at `97.0 ± 1.6%` on pure grayscale. Yet on `LuminanceFloor`, balanced accuracy drops 10.1 points below pure grayscale (`87.0 ± 2.0%`). Smooth uniform `MeanTint` (zero `32×32` grid structure) produces almost the same drop (`87.7 ± 1.6%` vs. `97.0 ± 1.6%`), ruling out `32×32` upsampling artefacts as the primary cause.
- **Preliminary per-class pattern (`~33` test tiles per class per split):** On `Phikon`, `Tumor (CRC)` stays near ceiling across all conditions (`97.5–99.4%`), whereas the drop under `LuminanceFloor` and `MeanTint` concentrates on `Debris` (`87.2 ± 7.3%` Gray → `48.7 ± 23.8%` Floor, `43.6 ± 3.6%` MeanTint), `Smooth muscle` (`97.2 ± 3.9%` → `66.7 ± 15.6%` / `70.8 ± 12.3%`), and `Stroma` (`94.7 ± 4.3%` → `73.7 ± 4.3%` / `77.2 ± 2.5%`). Because per-class sample sizes are small and split variance is wide on `Debris` and `Smooth muscle`, these class-level estimates should be read as preliminary.

---

## Preliminary Check: DermaMNIST (3 Splits, `699` train / `304` test)

Because these models achieve modest baseline balanced accuracy on 7-class imbalanced DermaMNIST (`37–50%`, with only `n = 4` test tiles in the smallest classes), we treat the DermaMNIST numbers as preliminary:

| Model | `Orig_full` | `Orig_32` | `LuminanceFloor` | `MeanTint` | `Grayscale` | `BeyondFloor` (`Orig_32 − Floor`) | `Floor − Gray` | `GrayProbe` ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `facebook/dinov2-small` (ViT-S/14) | 49.9 ± 7.3% | 52.1 ± 7.3% | 36.1 ± 3.7% | 36.7 ± 1.1% | 41.0 ± 1.5% | +16.1 ± 3.6% | −4.9 ± 3.7% | 41.3 ± 1.5% |
| `ResNet_StandardRGB` | 39.5 ± 1.6% | 41.9 ± 2.5% | 26.1 ± 3.2% | 27.4 ± 1.1% | 14.3 ± 0.7% | +15.8 ± 1.5% | +11.8 ± 3.2% | — |
| `ResNet_ColorJitter` | 37.3 ± 3.3% | 37.1 ± 1.9% | 28.4 ± 4.0% | 31.2 ± 4.8% | 32.0 ± 6.7% | +8.7 ± 3.3% | −3.6 ± 7.6% | — |

On `ResNet_StandardRGB`, grayscale collapses to chance (`14.3 ± 0.7%`, predicting the majority `Melanocytic nevus` class) and `LuminanceFloor` recovers `+11.8 ± 3.2%` balanced accuracy. On `DINOv2-small`, `BeyondFloor` is `+16.1 ± 3.6%` while `Floor − Gray` (`−4.9 ± 3.7%`) is within noise across 3 splits (on the primary split with 2,000 bootstrap resamples, `Melanoma` dropped from `58.8%` Gray to `11.8%` Floor, and across 3 splits from `55.9 ± 2.4%` Gray to `30.4 ± 9.7%` Floor / `24.5 ± 1.4%` MeanTint).

---

## Single-Split Diagnostic Figures

![Counterfactual colour-reliance ladder across PathMNIST and DermaMNIST models](assets/fig1_colour_reliance_ladder.png)
*Primary split (`PathMNIST` `n = 450` foundation / `601` CNN; `DermaMNIST` `n = 304`) with 2,000-resample paired bootstrap CIs.*

![Per-class recall across Orig_32, LuminanceFloor, and Grayscale](assets/fig2_per_class_colour_audit.png)
*Primary-split per-class recall across `Orig_32`, `LuminanceFloor`, and `Grayscale`.*

---

## Relation to Virtual Staining & Limitations

In [`docs/biomedical_validation.md`](biomedical_validation.md), `LuminanceFloor` reaches RGB SSIM `0.955` on PathMNIST despite carrying zero test colour. Observing that those same synthetic zero-colour recolourings can lower `Phikon`'s balanced accuracy below pure grayscale suggests a risk worth testing on real virtual-staining outputs — specifically, checking whether visually plausible virtual stains that miss independent hue cues hurt downstream foundation models on colour-sensitive tissue classes.

**Limitations:**
- **No real virtual stain tested yet:** This study evaluates synthetic CIELAB recolourings of `128–224 px` benchmark crops with linear probes, not clinical whole-slide images or real unstained-to-stained virtual-staining models.
- **`BeyondFloor` is relative to a linear predictor:** `Orig_32 − LuminanceFloor` measures reliance on colour beyond what a linear `32×32` grayscale ridge model predicts; a stronger nonlinear grayscale-to-colour baseline would shrink this gap.
- **Sample size & model strength:** Per-class test counts on PathMNIST (`~33` per class per split) and DermaMNIST minority classes (`n = 4`) are small, and DermaMNIST baseline models reach only `37–50%` balanced accuracy.
- **Frozen probes:** Foundation models were audited via frozen CLS linear probes rather than full end-to-end fine-tuning.
