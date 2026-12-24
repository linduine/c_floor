# Counterfactual Colour-Reliance Audit for Medical Vision Models

**Reproducible script:** [`examples/colour_reliance_audit.py`](../examples/colour_reliance_audit.py) (`python examples/colour_reliance_audit.py --splits 3`)

---

## Motivation

When a computational pathology or dermoscopy classifier scores well on RGB images, a natural question is whether it relied on **tissue colour** (e.g. eosin vs. haematoxylin balance, vascular redness, melanoma pigment variegation) or on **grayscale morphology**.

The standard check — **naive grayscale ablation** — fails in **two opposite ways**:

1. **False positive (out-of-distribution shock):** A supervised RGB network trained only on pink-and-purple H&E slides (or pigmented skin) has never seen pure neutral grey (`a* = 0, b* = 0`). Its accuracy can collapse on grayscale even when it primarily uses morphology, purely because neutral grey sits outside its training distribution.
2. **False negative (plausible-colour override):** Self-supervised vision foundation models (e.g. `owkin/phikon`, `facebook/dinov2-small`) are pretrained with grayscale and colour-jitter augmentations, so pure grayscale is *in-distribution*. They handle pure grayscale cleanly when colour is visibly absent — yet can still let **plausible-looking but inaccurate colour** override morphology when colour *is* present (a direct risk when feeding virtually stained or colour-normalised images into downstream foundation models).

Using `c_floor.LuminanceFloor` as an **in-distribution counterfactual** — painting realistic H&E or skin palettes back onto exact full-resolution `L*` with **zero test-image colour information** — separates true independent colour reliance from both failure modes.

---

## Method: 7-Step Matched Counterfactual Ladder

Every unseen test image is evaluated across seven matched CIELAB conditions. Conditions 1–6 preserve the exact full-resolution lightness channel (`L*`) identically:

| # | Condition | What changes | Diagnostic role |
| :-: | :--- | :--- | :--- |
| 1 | `Orig_full` | Unmodified RGB | Baseline performance |
| 2 | `Orig_32` | Full-res `L*` + real `32×32` `(a*, b*)` upsampled | Matched-resolution control (`Orig_full − Orig_32` = fine-scale pixel chroma reliance) |
| 3 | **`LuminanceFloor`** | Full-res `L*` + grayscale-predicted `32×32` `(a*, b*)` | **Zero test colour, in-distribution RGB** (`Orig_32 − Floor` = OOD-controlled independent colour reliance) |
| 4 | `MeanTint` | Full-res `L*` + constant training-set mean `(ā*, b̄*)` | Smooth uniform tint with zero `32×32` grid structure; rules out grid upsampling artefacts |
| 5 | `DiffClassChroma` | Full-res `L*` + real `32×32` `(a*, b*)` from a different-class test tile | Stain / palette shortcut vulnerability (`Floor − DiffClassChroma`) |
| 6 | `Grayscale` | Full-res `L*`, `a* = b* = 0` | Standard naive ablation |
| 7 | `BlurredL_RealChroma` | Blurred `L*` (`6.25%` of image height) + real full-res `(a*, b*)` | Colour-only cue with fine morphology destroyed |

For frozen foundation models (`owkin/phikon` ViT-B/16 and `facebook/dinov2-small` ViT-S/14), we fit convex L2 multinomial linear probes (`5-fold` CV inside train) on RGB CLS embeddings, alongside a **grayscale-trained linear probe (`GrayProbe`)** to measure the morphology ceiling recoverable from the frozen backbone.

![PathMNIST 7-step counterfactual strip](assets/pathmnist_counterfactual_strip.png)
*PathMNIST H&E tile across all 7 conditions (left to right: `Orig_full`, `Orig_32`, `LuminanceFloor`, `MeanTint`, `DiffClassChroma`, `Grayscale`, `BlurredL_RealChroma`).*

![DermaMNIST 7-step counterfactual strip](assets/dermamnist_counterfactual_strip.png)
*DermaMNIST skin lesion across all 7 conditions. `Orig_full` and `Orig_32` retain the central blue-grey lesion pigment; `LuminanceFloor` stays visually realistic in-distribution dermoscopy but predicts an ordinary brown-red tint from grayscale `L*` alone.*

---

## Multi-Split Replication (3 Independent Stratified Splits)

All models were evaluated across **3 independent stratified splits** (`PathMNIST`: `600` train / `300` test per split; `DermaMNIST`: `699` train / `304` test per split; mean ± SD of **Balanced Accuracy** across splits):

| Dataset | Model | `Orig_full` | `Orig_32` | `LuminanceFloor` | `MeanTint` | `Grayscale` | `TrueColor` (`Orig_32 − Floor`) | `Floor − Gray` | `GrayProbe` ceiling |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PathMNIST** *(9 H&E classes)* | **`owkin/phikon`** (ViT-B/16) | `99.5 ± 0.3%` | `98.0 ± 0.9%` | **`87.0 ± 2.0%`** | **`87.7 ± 1.6%`** | **`97.0 ± 1.6%`** | **`+11.1 ± 2.2%`** | **`−10.1 ± 3.3%`** | `99.3 ± 1.1%` |
| | **`facebook/dinov2-small`** (ViT-S/14) | `97.2 ± 0.6%` | `94.2 ± 1.4%` | `90.5 ± 0.9%` | `94.1 ± 0.6%` | `93.2 ± 0.2%` | `+3.7 ± 1.8%` | `−2.7 ± 1.0%` | `96.1 ± 0.8%` |
| | **`ResNet_StandardRGB`** | `86.6 ± 2.4%` | `85.7 ± 2.9%` | **`56.4 ± 6.1%`** | `47.9 ± 6.3%` | **`31.8 ± 7.7%`** | **`+29.3 ± 3.3%`** | **`+24.6 ± 13.1%`** | — |
| | **`ResNet_ColorJitter`** | `75.3 ± 2.2%` | `76.3 ± 3.2%` | `68.1 ± 3.0%` | `67.2 ± 2.3%` | `65.2 ± 1.9%` | `+8.2 ± 2.1%` | `+2.8 ± 1.1%` | — |
| **DermaMNIST** *(7 lesion classes)* | **`facebook/dinov2-small`** (ViT-S/14) | `49.9 ± 7.3%` | `52.1 ± 7.3%` | **`36.1 ± 3.7%`** | **`36.7 ± 1.1%`** | **`41.0 ± 1.5%`** | **`+16.1 ± 3.6%`** | **`−4.9 ± 3.7%`** | `41.3 ± 1.5%` |
| | **`ResNet_StandardRGB`** | `39.5 ± 1.6%` | `41.9 ± 2.5%` | **`26.1 ± 3.2%`** | `27.4 ± 1.1%` | **`14.3 ± 0.7%`** | **`+15.8 ± 1.5%`** | **`+11.8 ± 3.2%`** | — |
| | **`ResNet_ColorJitter`** | `37.3 ± 3.3%` | `37.1 ± 1.9%` | `28.4 ± 4.0%` | `31.2 ± 4.8%` | `32.0 ± 6.7%` | `+8.7 ± 3.3%` | `−3.6 ± 7.6%` | — |

Notice the opposite signs of **`Floor − Gray`** across all three splits:

- **Supervised RGB CNNs (`ResNet_StandardRGB`):** `Floor − Gray` is strongly **positive** (`+24.6 ± 13.1%` on PathMNIST; `+11.8 ± 3.2%` on DermaMNIST, where pure grayscale collapses to chance `14.3 ± 0.7%` by predicting the majority class `Melanocytic nevus` on nearly every image). Nearly half of the naive grayscale drop is OOD shock, not true colour reliance.
- **Self-supervised foundation models (`owkin/phikon`, `facebook/dinov2-small`):** `Floor − Gray` is consistently **negative** (`−10.1 ± 3.3%` for `Phikon` on PathMNIST; `−2.7 ± 1.0%` and `−4.9 ± 3.7%` for `DINOv2-small`). Crucially, smooth uniform **`MeanTint`** (zero `32×32` grid structure) causes almost the exact same drop below grayscale (`Phikon`: `87.7 ± 1.6%` vs. `97.0 ± 1.6%`; `DINOv2` DermaMNIST: `36.7 ± 1.1%` vs. `41.0 ± 1.5%`), ruling out `32×32` upsampling artefacts as the cause.

### Consistent Per-Class Drivers Across All 3 Splits

- **`owkin/phikon` on PathMNIST:** `Tumor (CRC)` stays morphology-driven across every condition (`Orig_32 = 99.4 ± 0.9%`, `Floor = 97.5 ± 3.6%`, `MeanTint = 99.4 ± 0.9%`, `Gray = 99.4 ± 0.9%`). The plausible-colour override concentrates on three colour-diagnostic tissue classes:
  - **`Debris`:** `Orig_32 = 100.0 ± 0.0%` | `Gray = 87.2 ± 7.3%` → **`Floor = 48.7 ± 23.8%`**, **`MeanTint = 43.6 ± 3.6%`**
  - **`Smooth muscle`:** `Orig_32 = 83.3 ± 9.0%` | `Gray = 97.2 ± 3.9%` → **`Floor = 66.7 ± 15.6%`**, **`MeanTint = 70.8 ± 12.3%`**
  - **`Stroma`:** `Orig_32 = 100.0 ± 0.0%` | `Gray = 94.7 ± 4.3%` → **`Floor = 73.7 ± 4.3%`**, **`MeanTint = 77.2 ± 2.5%`**
- **`facebook/dinov2-small` on DermaMNIST:** Painting typical benign skin tone onto lesions shifts predictions toward `Melanocytic nevus` (`Gray = 62.9 ± 4.7%` → `Floor = 81.6 ± 6.5%`, `MeanTint = 86.5 ± 2.4%`) while hurting **`Melanoma`** (`Gray = 55.9 ± 2.4%` → `Floor = 30.4 ± 9.7%`, `MeanTint = 24.5 ± 1.4%`) and **`Vascular`** lesions (`Orig_32 = 50.0 ± 35.4%` → `Floor = 16.7 ± 11.8%`, `MeanTint = 0.0 ± 0.0%`).

---

## Single-Split Detailed Diagnostic Figures (`95%` Bootstrap CIs)

![Counterfactual colour-reliance ladder across PathMNIST and DermaMNIST models](assets/fig1_colour_reliance_ladder.png)
*Primary split (`PathMNIST` `n = 450` foundation / `601` CNN; `DermaMNIST` `n = 304`) with 2,000-resample paired bootstrap CIs.*

![Per-class recall across Orig_32, LuminanceFloor, and Grayscale](assets/fig2_per_class_colour_audit.png)
*Per-class recall separating morphology-sufficient classes (`Adipose`, `Background`, `Tumor`), genuinely colour-dependent classes (`Smooth muscle`, `Debris`, `Melanoma`, `Vascular`), and plausible-colour override cases (`Phikon` on `Smooth muscle`, `DINOv2` on `Melanoma`).*

---

## Implications for Virtual Staining & Paired Label-Free Pipelines

In [`docs/biomedical_validation.md`](biomedical_validation.md), `LuminanceFloor` achieves **RGB SSIM = `0.955`** on PathMNIST (indistinguishable from a real VAE at `0.954` under matched luminance) despite carrying zero test colour. The downstream audit here shows the clinical consequence: **a visually plausible, high-SSIM virtual stain that misses independent chromatic cues can degrade a downstream foundation model *below* raw unstained grayscale** on colour-sensitive tissues.

For real paired virtual-staining pipelines (e.g. unstained autofluorescence or phase contrast → chemical H&E or IHC), `LuminanceFloor.fit(unstained_images, target_images=stained_images)` accepts separate 2-D or 3-channel unstained inputs and chemically stained RGB targets directly.

## Limitations

- PathMNIST and DermaMNIST are curated `128–224 px` benchmark crops rather than multi-scanner whole-slide images (WSIs); evaluating real cross-hospital stain shift (e.g. CAMELYON17-WILDS) and paired biomarker staining (e.g. H&E → HER2 IHC) is the natural next step.
- `LuminanceFloor` is linear on `32×32` grayscale features, providing a fast, convex lower bound on grayscale-predictable colour.
- Foundation models are audited via frozen CLS linear probes rather than full end-to-end fine-tuning; DermaMNIST minority classes (`Vascular`, `Dermatofibroma`) have small per-split counts.
