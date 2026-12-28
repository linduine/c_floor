# c_floor

[![CI](https://github.com/linduine/c_floor/actions/workflows/ci.yml/badge.svg)](https://github.com/linduine/c_floor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Interactive Walkthrough](https://img.shields.io/badge/Interactive-Walkthrough-047857)](https://linduine.github.io/c_floor/)

**When a model reconstructs a colourful image, how much of that colour did it actually recover — versus infer from labels or grayscale structure?**

`c_floor` is a small, model-agnostic Python library (`numpy`, `scipy`, `scikit-image`) that fits zero-colour baselines (`SemanticFloor` and `LuminanceFloor`) on the training split and measures whether a model's colour outputs clear them. Explore the [interactive walkthrough](https://linduine.github.io/c_floor/) to inspect each step on real data.

**Protocol:** (1) Fit `SemanticFloor` on class labels or hospital/scanner metadata (`predict_histograms()`) to check how strongly colour palettes correlate with labels or site ID before training; (2) fit `LuminanceFloor` strictly on the training split to measure how much colour is linearly predictable from grayscale `L*` alone ($\Delta E_{00}$, grey-safe `hue_error`, and spatial `two_way` on CIELAB axes plus training-set `PC2`), establishing the baseline an image-reconstruction or virtual-staining model must clear; (3) when auditing downstream RGB classifiers, compare original RGB, matched-resolution `Orig_32`, `LuminanceFloor`, uniform `MeanTint`, and `Grayscale` (clustering CIs by patient when patches share patients) to separate unfamiliarity with neutral grey (`MeanTint − Gray`), brightness-predictable spatial tint (`Floor − MeanTint`), reliance beyond a linear grayscale model (`Orig_32 − Floor`), and plausible-colour override (`MeanTint < Gray`).

![DermaMNIST and PathMNIST c_floor diagnostic showcase](docs/assets/biomedical_cfloor_showcase.png)

## Quick Start

```bash
pip install "git+https://github.com/linduine/c_floor.git"
# For diagnostic plots, also install matplotlib (or `pip install -e ".[viz,dev]"` locally)
```

```python
import c_floor
from c_floor.viz import plot_family_comparison

# 1. Fit a grayscale-only floor on training RGB images (never sees test colour)
#    grid_size=32: majority-vote mask grid; squint=0.02: Gaussian blur (2% of image height)
floor = c_floor.LuminanceFloor(grid_size=32, squint=0.02).fit(train_images)
floor_masks, _ = floor.predict_masks_and_gaps(test_images)

# 2. Score your model's RGB outputs against the floor
#    n_boot=2000: image-level bootstrap resamples for the 95% CI on (model - floor)
report = c_floor.evaluate_families(
    gt_images=test_images,
    pred_images=model_outputs,
    floor_masks=floor_masks,
    n_boot=2000,
)

for ch, stats in report["channels"].items():
    adv = stats["advantage_over_floor"]["two_way"]
    print(
        f"{ch:6s}  model={stats['model']['two_way']:.3f}  "
        f"floor={stats['floor']['two_way']:.3f}  "
        f"diff={adv['diff']:+.3f} [{adv['ci_low']:+.3f}, {adv['ci_high']:+.3f}]"
    )

# 3. Visual inspection: compare ground truth vs. model across all 5 CIELAB family splits
plot_family_comparison(
    [test_images[0], model_outputs[0]],
    labels=["Ground truth", "Model"],
    save_path="family_comparison.png",
)
```

For label-only baselines (palette histograms or spatial masks), use `c_floor.SemanticFloor().fit(X_train, images=train_images)` with `predict_histograms()` / `predict_masks()`, and pair with `c_floor.delta_e()` and `c_floor.hue_error()` for perceptual colour distance and hue error.

For auditing a downstream RGB classifier with matched-`L*` counterfactuals (`MeanTint` vs. `Grayscale`; see [`examples/meantint_vs_grayscale_control.py`](examples/meantint_vs_grayscale_control.py)):

```python
mean_a, mean_b = c_floor.fit_mean_tint(train_images)       # fit strictly on train split
test_gray = c_floor.grayscale(test_images)                 # exact L*, a* = b* = 0
test_tint = c_floor.mean_tint(test_images, mean_a, mean_b) # exact L* within sRGB gamut
```

For local development with plots and tests: `git clone https://github.com/linduine/c_floor.git && cd c_floor && pip install -e ".[viz,dev]" && pytest -v`.

---

## Two Parts of `c_floor`

1. **Direct colour fidelity:** perceptual distance (`delta_e` / $\Delta E_{00}$), grey-safe hue angle (`hue_error`), coarse spatial placement (`evaluate_families` / `two_way`), and side-by-side visual inspection (`plot_family_comparison`).
2. **Zero-colour predictability floors:** `SemanticFloor` (labels or captions only, zero pixels) and `LuminanceFloor` (grayscale structure only; supports paired `fit(unstained, target_images=stained)` for virtual staining).

In fMRI decoding and image reconstruction, the floors act as confound controls; in grayscale-to-colour tasks (virtual staining, colourisation), `LuminanceFloor` serves as a minimal linear baseline.

---

## Biomedical Benchmarks (`DermaMNIST` & `PathMNIST`)

### 1. Five-split averages (5 independent `500/150` splits, `seed = 0..4`)

Across five independent random splits (`128×128`, `500` train / `150` test each) using 5-fold cross-validated dual-form ridge (`LuminanceFloor` fits in `5.0 ± 0.2 s` on CPU) and a unified `32×32` linear-light `squint_grid` ($\Delta E_{00}$, `hue_error`) and mask-extraction pipeline (`TAESD`, pretrained Stable Diffusion VAE, zero medical tuning):

| Modality (`5` splits × `150` tiles) | Matched-`L*` RGB SSIM (`Floor` vs `TAESD`) | $\Delta E_{00}$ (`Floor` vs `TAESD`) | HueErr (`Floor` vs `TAESD`) | `a*` diff | `b*` diff | `warm` (`75.4°`) diff | `warm` (train `PC2`) diff | `chroma` diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PathMNIST *(H&E)* | 0.955 ± 0.004 vs 0.954 ± 0.003 | 4.91 ± 0.27 vs 2.29 ± 0.04 | 11.9° ± 1.3° vs 5.1° ± 0.4° | +0.033 ± 0.013 | −0.019 ± 0.010 | +0.043 ± 0.045 *(+0.071 w/ `min_gap=3`)* | +0.294 ± 0.036 *(53.6°)* | +0.004 ± 0.012 |
| DermaMNIST *(Dermoscopy)* | 0.944 ± 0.002 vs 0.957 ± 0.001 | 7.38 ± 0.45 vs 1.76 ± 0.05 | 21.1° ± 2.2° vs 4.6° ± 0.4° | +0.110 ± 0.005 | +0.129 ± 0.012 | +0.100 ± 0.011 | +0.332 ± 0.020 *(129.8°)* | +0.108 ± 0.016 |

Across all five splits on PathMNIST, matched-`L*` RGB SSIM gives nearly identical scores to `LuminanceFloor` (`0.955 ± 0.004`, zero test colour) and `TAESD` (`0.954 ± 0.003`), despite `TAESD`'s 2.1× lower $\Delta E_{00}$ (`2.29` vs. `4.91`) and 2.3× lower hue error (`5.1°` vs. `11.9°`). Along the default axes on PathMNIST, `LuminanceFloor` already captures most of the coarse spatial layout (`b*`, `warm 75.4°`, `chroma`), whereas aligning `warm_angle` to each split's training-set `PC2` separates `TAESD` cleanly across every split (`+0.294 ± 0.036` on PathMNIST, `+0.332 ± 0.020` on DermaMNIST).

- **Palette vs. spatial `SemanticFloor`:** On unaligned crops, class labels alone cannot locate *where* colour sits (`0.501–0.521` spatial `two_way`), so class-level colour leakage registers in `SemanticFloor.predict_histograms()` instead — reaching variance-weighted chromatic `r = 0.894` on 9-class PathMNIST (and `r = 0.138` on 7-class DermaMNIST, where skin tone and lighting vary widely within each diagnosis).
- **Domain-aligned `warm_angle` via training-set `PC2`:** In CIELAB `a*–b*`, the first principal component (`PC1`) tracks luminance-coupled stain or pigment density (`89.4%` of pixel variance on PathMNIST, `82.5%` on DermaMNIST), while the orthogonal second axis (`PC2`) isolates hue variation. Selecting `warm_angle = PC2` strictly on each split's training images (zero test-set peeking) increases `TAESD − LuminanceFloor` across all 5 splits from `+0.043 ± 0.045` to `+0.294 ± 0.036` on PathMNIST (`PC2 = 53.6 ± 1.6°`, `0.934` vs. `0.639`) and from `+0.100 ± 0.011` to `+0.332 ± 0.020` on DermaMNIST (`PC2 = 129.8 ± 0.3°`, `0.973` vs. `0.641`).

### 2. Matched-`L*` and raw control audit (`PathMNIST` H&E, single split `seed = 0`, `n = 150`)

A natural objection when comparing a grayscale-conditioned floor against an autoencoder is that `LuminanceFloor` keeps exact full-resolution `L*` edges while `TAESD` slightly softens them. To control for edge sharpness directly, the table below compares raw `TAESD` against **`TAESD (matched true L*)`**, where `TAESD`'s predicted `(a*, b*)` chroma is combined with the exact ground-truth `L*` given to `LuminanceFloor` (note: `seed = 0` is one of the five splits in Table 1 and is slightly favourable to `LuminanceFloor`, with `4.43` / `9.7°` vs. the 5-split means `4.91` / `11.9°`):

| Condition / Model (`PathMNIST`, `seed = 0`, `n = 150`) | RGB SSIM ↑ | PSNR ↑ | Pearson `r` ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TAESD` (matched true `L*` + `TAESD` chroma)** | 0.956 | **31.2 dB** | **0.986** | **2.23** | **4.7°** |
| **`LuminanceFloor` (true `L*` + grayscale-predicted chroma)** | **0.957** | 28.3 dB | 0.975 | 4.43 | 9.7° |
| *Control:* Pure black-and-white (true `L*`, `a* = 0, b* = 0`) | 0.937 | 19.4 dB | 0.738 | 19.43 | 90.0° |
| *Control:* Inverted hue (true `L*`, `−a*, −b*` → bright green) | 0.750 | 12.5 dB | 0.221 | 38.33 | 179.5° |
| **`TAESD` (raw unmodified VAE output)** | 0.529 | 21.9 dB | 0.825 | 3.74 | 4.8° |
| *Edge check:* `LuminanceFloor` (`32×32` blurred `L*` + predicted chroma) | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |

Even under matched true `L*`, RGB SSIM yields nearly identical mean scores for `LuminanceFloor` (`0.957`, zero test colour) and `TAESD` (`0.956`) despite `TAESD`'s 2.1× lower hue error (`4.7°` vs. `9.7°`) and 2.0× lower $\Delta E_{00}$ (`2.23` vs. `4.43`), and pure grayscale (`0.937`) sits within `0.019` of `TAESD`. Once luminance is matched, PSNR (`31.2` vs. `28.3 dB`) and Pearson `r` (`0.986` vs. `0.975`) do rank `TAESD` correctly — they flip only on raw unmodified outputs (`21.9` vs. `28.3 dB`; `0.825` vs. `0.975`) because `TAESD` softens edges.

![Sanity check: grayscale and hue-inverted H&E controls vs TAESD on RGB SSIM](docs/assets/rgb_ssim_trap_he.png)

### 3. Per-split `two_way` scores with 95% bootstrap CIs (`seed = 0`, `n = 150`, `2,000` resamples)

| Modality (`128×128`, `seed = 0`, `n = 150`) | Model / Floor | Gray SSIM ↑ | RGB SSIM ↑ | $\Delta E_{00}$ ↓ | HueErr ↓ | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** *(Dermoscopy)* | `TAESD` (raw) | 0.845 | 0.823 | 2.15 | 4.6° | 0.992 | 0.995 | 0.997 | 0.978 | 0.977 |
| | `TAESD` (matched `L*`) | 0.999 | 0.956 | **1.80** | **4.6°** | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.998 | 0.943 | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.008 [−0.019, −0.000] | **+0.102 [+0.066, +0.142]** | **+0.147 [+0.108, +0.191]** | **+0.108 [+0.069, +0.151]** | **+0.132 [+0.088, +0.178]** |
| | `SemanticFloor` (7 classes) | — | — | — | — | 0.501 | 0.501 | 0.501 | 0.501 | 0.502 |
| **PathMNIST** *(H&E Pathology)* | `TAESD` (raw) | 0.543 | 0.529 | 3.74 | 4.8° | 0.989 | 0.805 | 0.826 | 0.924 | 0.923 |
| | `TAESD` (matched `L*`) | 0.999 | 0.956 | **2.23** | **4.7°** | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.999 | 0.957 | 4.43 | 9.7° | 1.000 | 0.762 | 0.840 | 0.883 | 0.911 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.011 [−0.028, −0.000] | +0.043 [−0.010, +0.098] | −0.014 [−0.058, +0.030] | +0.041 [+0.005, +0.077] *(marginal)* | +0.011 [−0.022, +0.046] |
| | `SemanticFloor` (9 classes) | — | — | — | — | 0.506 | 0.511 | 0.510 | 0.521 | 0.520 |

On DermaMNIST, `TAESD` clears `LuminanceFloor` on all four chromatic axes (every 95% CI excludes zero). On PathMNIST under default `cv=5` ridge tuning, `LuminanceFloor` matches `TAESD` within 95% CIs on 3 of the 4 default chromatic axes (`warm 75.4°`: `+0.043 [−0.010, +0.098]`, `b*`: `−0.014`, `chroma`: `+0.011`), with only a marginal gain on `a*` (`+0.041 [+0.005, +0.077]`).

### Limitations

- **Domain & model scope:** Benchmarks currently cover `128×128` MedMNIST tiles with one pretrained VAE (`TAESD`, plus two compact trained baselines on DermaMNIST) rather than clinical virtual-staining networks or large-scale natural-image diffusion/flow models.
- **Linear floors:** Ridge regression keeps both floors fast, convex, and interpretable, though a nonlinear floor (e.g., GBR or U-Net on grayscale features) would set an even stricter structural bar.
- **Coarse spatial grid & distractor-pool dependence:** The default `32×32` majority-vote grid measures coarse region layout rather than pixel-level accuracy (which is why $\Delta E_{00}$ and `hue_error` remain essential complements), and raw `two_way` retrieval scores depend on the test distractor pool — placing cross-dataset interpretation on the paired **`model − floor`** gap measured on the same pool.
- **Bootstrap scope:** Per-split 95% CIs in Table 3 resample test images (`n_boot = 2000`); multi-split SDs in Table 1 above quantify split-to-split variation directly.

### Reproducing Each Table

| Table / Study | Script | Output documented in |
| :--- | :--- | :--- |
| Table 1 (5-split averages & train-derived `PC2`, `seed = 0..4`) | `examples/multisplit_and_angle_ablation.py` | [README.md](README.md), [docs/biomedical_validation.md](docs/biomedical_validation.md) |
| Tables 2 & 3 (`DermaMNIST` & `PathMNIST`, `seed = 0`, matched `L*` + 95% CIs) | `examples/biomedical_luminance_floor.py` | [README.md](README.md), [docs/biomedical_validation.md](docs/biomedical_validation.md) |
| Companion Study 1 (PathMNIST / DermaMNIST classifier audit, 3 splits) | `examples/colour_reliance_audit.py --splits 3` | [docs/colour_reliance_audit.md](docs/colour_reliance_audit.md) |
| Companion Study 2 (CAMELYON17-WILDS 5-hospital protocol, 43 patients, 3 folds, Reinhard & Macenko) | `examples/camelyon17_protocol.py --max-per-patient-label 20` | [docs/camelyon17_protocol.md](docs/camelyon17_protocol.md) |

---

## How `c_floor` Works

1. **Coarse CIELAB family splits (`color.py`, `families.py`, `evaluate.py`):** Converts sRGB to CIELAB and decomposes each image into five scalar axes — `L` (shadow/light), `warm` (cool/warm), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful). Each field is lightly Gaussian-blurred (`squint`, default `0.02` of image height, reflect-padded), split by Otsu's threshold, and downsampled to a common `grid_size` (default `32×32`) by strict block majority voting (`> 50%`, zero interpolation). Pass `min_gap` to `evaluate_families()` to exclude unimodal or low-saturation tiles where Otsu splits noise; per-channel `gt_gap_median`, `gt_gap_p10`, `n_evaluated`, and `n_excluded_low_gap` are always reported.
   - **Origin of `WARM_ANGLE = 75.4°` (customisable):** Derived in the parent NSD study (`Selezneva & Goel, 2026`) as the circular mean in the CIELAB `a*–b*` plane of warm reference hues (`66.6°`) pooled with the opposite of cool reference hues (`84.8°`). Users on non-natural domains (e.g., H&E pathology) can pass any custom `warm_angle` to `evaluate_families`, `SemanticFloor`, `LuminanceFloor`, `all_families`, and `plot_family_comparison` (stamped in `.npz` caches).
2. **Row-wise half-credit retrieval (`metrics.py`):** Given the pairwise `N × N` IoU matrix between predictions and ground-truth masks, `per_image_scores()` performs a two-alternative ("two-way") comparison along each row: comparing image `i`'s matched diagonal IoU `S[i, i]` against each of the `N − 1` unmatched distractors `S[i, j]` in row `i`. Exact ties receive half-credit (`beats + 0.5 * tied`, the Mann–Whitney convention), holding any constant prediction strictly at `0.500` (chance); top-1 accuracy awards `1 / (1 + n_tied)` at rank 0 (holding an all-tied matrix at `1 / N`).
3. **Zero-colour floors (`floor.py`):** Both baselines use closed-form ridge regression (`fit_ridge`) with **5-fold cross-validation** (`cv=5`, fold-internal standardisation, exact dual `n × n` Gram eigendecomposition when `p > n`) and a **low-$R^2$ variance-calibration guard** (rescaling predictions only when out-of-fold variance-weighted $R^2 \ge 0.05$, or configurable via `calibrate_variance=False`):
   - `SemanticFloor`: fits from annotations or class labels alone (zero test pixels), predicting both **11-way basic-colour palette histograms** (`predict_histograms()`, `color_histogram()`, `evaluate_histograms()`) and **spatial `grid_size × grid_size` masks** (`predict_masks()`).
   - `LuminanceFloor`: extracts `L*` lightness grids, Sobel edge magnitude, and 11-bin `L*` histogram statistics (`2,061` grayscale features at `grid_size = 32`) to predict coarse CIELAB `(a*, b*)` maps, masks, and split gaps with zero test chroma access.
4. **Perceptual & falsification diagnostics (`color.py`, `controls.py`):** CIEDE2000 ($\Delta E_{00}$), `lab_to_rgb`, symmetric chroma-weighted `hue_error` (assigning a `90°` random-hue penalty when exactly one side is achromatic to avoid the `atan2(0, 0) = 0°` red bias), matched-`L*` `grayscale` / `fit_mean_tint` / `mean_tint` counterfactuals (`L*` exact within the sRGB gamut), `box_blur` and `retone` controls, parameter-stamped `.npz` caches, and image-level bootstrap CIs.

---

## Related Work

Standard colourisation and virtual-staining benchmarks typically report pixel-space fidelity (**PSNR**, **SSIM**, **Pearson `r`**), perceptual colour distance (**CIELAB $\Delta E_{76}$ / $\Delta E_{00}$**), vividness scores such as **Hasler–Süsstrunk colourfulness**, learned feature distances (**LPIPS**, **CLIP**), or distribution-level metrics (**FID**, **KID**; e.g., [Zhang et al., 2016](https://arxiv.org/abs/1603.08511)). Pixel metrics are heavily weighted by luminance edges, pretrained ImageNet CNN features exhibit strong texture bias ([Geirhos et al., 2019](https://arxiv.org/abs/1811.12231)) and entangle semantics, texture, and colour rather than isolating per-image chromatic accuracy, and FID/KID assess dataset-level realism rather than whether a specific image's colour matches its ground truth. `c_floor` complements these metrics by adding **explicit zero-colour baselines** fitted on the same dataset split, answering how much of a model's colour performance exceeds what labels or grayscale structure already predict.

### References

- Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness.* ICLR 2019. https://arxiv.org/abs/1811.12231
- Zhang, R., Isola, P., & Efros, A. A. (2016). *Colorful Image Colorization.* ECCV 2016. https://arxiv.org/abs/1603.08511

---

## Origin & Citation

`c_floor` grew out of a 7T fMRI colour-decoding study on the Natural Scenes Dataset (MindEye2, 8 participants, 213,000 trials; Neuroscience 2026 poster `LBP039.38`):

- **Preprint:** Selezneva, N., & Goel, R. (2026). *Is color in the human visual cortex chromatic or content-predictable? A confound-controlled decoding study of the Natural Scenes Dataset.* Zenodo: [10.5281/zenodo.23973001](https://doi.org/10.5281/zenodo.23973001)
- **NSD Methods Walkthrough:** [linduine.github.io/nsd-color-methods](https://linduine.github.io/nsd-color-methods/)

## License

MIT — see [LICENSE](LICENSE).
