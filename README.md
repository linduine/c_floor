# c_floor

[![CI](https://github.com/linduine/c_floor/actions/workflows/ci.yml/badge.svg)](https://github.com/linduine/c_floor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Interactive Walkthrough](https://img.shields.io/badge/Interactive-Walkthrough-047857)](https://linduine.github.io/c_floor/)

**When a model reconstructs a colourful image, how much of that colour did it actually recover — versus infer from labels or grayscale structure?**

`c_floor` is a small, model-agnostic Python library (`numpy`, `scipy`, `scikit-image`) that fits zero-colour baselines (`SemanticFloor` and `LuminanceFloor`) on the training split and measures whether a model's colour outputs clear them. Explore the [interactive walkthrough](https://linduine.github.io/c_floor/) to inspect each step on real data.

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

For local development with plots and tests: `git clone https://github.com/linduine/c_floor.git && cd c_floor && pip install -e ".[viz,dev]" && pytest -v`.

---

## Biomedical Benchmarks (`DermaMNIST` & `PathMNIST`, `n = 150` each)

### 1. Matched-`L*` and raw comparison (`PathMNIST` H&E, `128×128`, `n = 150`)

A natural objection when comparing a grayscale-conditioned floor against an autoencoder (`TAESD`, pretrained Stable Diffusion VAE, zero medical tuning) is that `LuminanceFloor` keeps exact full-resolution `L*` edges while `TAESD` slightly softens them. To control for edge sharpness directly, the table below includes **`TAESD (matched true L*)`**, where `TAESD`'s predicted `(a*, b*)` chroma is combined with the exact same ground-truth `L*` given to `LuminanceFloor`:

| Condition / Model (`PathMNIST`, `n = 150`) | RGB SSIM ↑ | PSNR ↑ | Pearson `r` ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TAESD` (matched true `L*` + `TAESD` chroma)** | 0.956 | **31.2 dB** | **0.986** | **2.23** | **4.7°** |
| **`LuminanceFloor` (true `L*` + grayscale-predicted chroma)** | **0.957** | 27.9 dB | 0.973 | 4.66 | 11.1° |
| *Control:* Pure black-and-white (true `L*`, `a* = 0, b* = 0`) | 0.937 | 19.4 dB | 0.738 | 19.43 | 90.0° |
| *Control:* Inverted hue (true `L*`, `−a*, −b*` → bright green) | 0.750 | 12.5 dB | 0.221 | 38.33 | 179.5° |
| **`TAESD` (raw unmodified VAE output)** | 0.529 | 21.9 dB | 0.825 | 3.74 | 4.8° |
| *Edge check:* `LuminanceFloor` (`32×32` blurred `L*` + predicted chroma) | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |

Even under matched true `L*`, RGB SSIM yields nearly identical mean scores for `LuminanceFloor` (`0.957`, zero test colour) and `TAESD` (`0.956`) despite `TAESD`'s 2.4× lower hue error (`4.7°` vs. `11.1°`) and 2.1× lower $\Delta E_{00}$ (`2.23` vs. `4.66`), and pure grayscale (`0.937`) sits within `0.019` of `TAESD`. Once luminance is matched, PSNR (`31.2` vs. `27.9 dB`) and Pearson `r` (`0.986` vs. `0.973`) do rank `TAESD` correctly — they flip only on raw unmodified outputs (`21.9` vs. `27.9 dB`; `0.825` vs. `0.973`) because `TAESD` softens edges.

![Sanity check: grayscale and hue-inverted H&E controls vs TAESD on RGB SSIM](docs/assets/rgb_ssim_trap_he.png)

### 2. Spatial `two_way` scores with 95% bootstrap CIs (`500` train / `150` test, `2,000` resamples)

| Modality (`128×128`, `n = 150`) | Model / Floor | Gray SSIM ↑ | RGB SSIM ↑ | $\Delta E_{00}$ ↓ | HueErr ↓ | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** *(Dermoscopy)* | `TAESD` (raw) | 0.845 | 0.823 | 2.15 | 4.6° | 0.992 | 0.995 | 0.997 | 0.978 | 0.977 |
| | `TAESD` (matched `L*`) | 0.999 | 0.956 | **1.80** | **4.6°** | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.998 | 0.943 | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.008 [−0.019, −0.000] | **+0.102 [+0.066, +0.142]** | **+0.147 [+0.108, +0.191]** | **+0.108 [+0.069, +0.151]** | **+0.132 [+0.088, +0.178]** |
| | `SemanticFloor` (7 classes) | — | — | — | — | 0.516 | 0.533 | 0.547 | 0.506 | 0.507 |
| **PathMNIST** *(H&E Pathology)* | `TAESD` (raw) | 0.543 | 0.529 | 3.74 | 4.8° | 0.989 | 0.805 | 0.826 | 0.924 | 0.923 |
| | `TAESD` (matched `L*`) | 0.999 | 0.956 | **2.23** | **4.7°** | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.999 | 0.957 | 4.66 | 11.1° | 1.000 | 0.663 | 0.838 | 0.883 | 0.913 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.011 [−0.028, −0.000] | **+0.141 [+0.091, +0.193]** | −0.012 [−0.053, +0.030] | +0.040 [+0.004, +0.076] *(marginal)* | +0.010 [−0.022, +0.041] |
| | `SemanticFloor` (9 classes) | — | — | — | — | 0.506 | 0.517 | 0.510 | 0.521 | 0.519 |

On DermaMNIST, `TAESD` clears `LuminanceFloor` on all four chromatic axes (every 95% CI excludes zero). On PathMNIST, `TAESD` clearly clears the floor on `warm` (`+0.141`) while the `a*` gain (`+0.040 [+0.004, +0.076]`) is marginal — sitting just above zero as one of eight unadjusted chromatic comparisons — and `b*` (`−0.012`) and `chroma` (`+0.010`) straddle zero, showing how much of H&E's coarse spatial chroma layout is already linearly predictable from grayscale tissue morphology alone.

### Limitations

- **Single split & sample size:** Each `128×128` benchmark uses a single deterministic `500` train / `150` test split from MedMNIST validation tiles (`seed=0`).
- **Model scope:** The cross-modality comparison evaluates one pretrained VAE (`TAESD`, plus two compact trained baselines on DermaMNIST) rather than domain-specific clinical virtual-staining networks.
- **Bootstrap scope:** Reported 95% CIs resample test images (`n_boot = 2000`), capturing test-image sampling variance rather than variation across train/test splits or model training seeds.

Full validation notes and additional neural-model baselines live in [docs/biomedical_validation.md](docs/biomedical_validation.md).

---

## How `c_floor` Works

1. **Coarse CIELAB family splits (`color.py`, `families.py`):** Converts sRGB to CIELAB and decomposes each image into five scalar axes — `L` (shadow/light), `warm` (cool/warm), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful). Each field is lightly Gaussian-blurred (`squint`, default `0.02` of image height, reflect-padded), split by Otsu's threshold, and downsampled to a common `grid_size` (default `32×32`) by strict block majority voting (`> 50%`, zero interpolation).
   - **Origin of `WARM_ANGLE = 75.4°`:** Derived in the parent NSD study (`Selezneva & Goel, 2026`) as the circular mean in the CIELAB `a*–b*` plane of warm reference hues (`66.6°`) pooled with the opposite of cool reference hues (`84.8°`), aligning the `warm` axis with the perceptual orange–blue axis.
2. **Row-wise half-credit retrieval (`metrics.py`):** Given the pairwise `N × N` IoU matrix between predictions and ground-truth masks, `per_image_scores()` performs a two-alternative ("two-way") comparison along each row: comparing image `i`'s matched diagonal IoU `S[i, i]` against each of the `N − 1` unmatched distractors `S[i, j]` in row `i`. Exact ties receive half-credit (`beats + 0.5 * tied`, the Mann–Whitney convention), holding any constant prediction strictly at `0.500` (chance).
3. **Zero-colour floors (`floor.py`):** Both baselines use closed-form ridge regression (`fit_ridge`) with internal 80/20 held-out $\alpha$ selection (by variance-weighted $R^2$) and fit-set variance calibration:
   - `SemanticFloor`: fits from annotations or class labels alone (zero test pixels), predicting both **11-way basic-colour palette histograms** (`predict_histograms()`, `color_histogram()`, `evaluate_histograms()`) and **spatial `grid_size × grid_size` masks** (`predict_masks()`).
   - `LuminanceFloor`: extracts `L*` lightness grids, Sobel edge magnitude, and 11-bin `L*` histogram statistics (`2,061` grayscale features at `grid_size = 32`) to predict coarse CIELAB `(a*, b*)` maps, masks, and split gaps with zero test chroma access.
4. **Perceptual & falsification diagnostics (`color.py`, `controls.py`):** CIEDE2000 ($\Delta E_{00}$), symmetric chroma-weighted `hue_error` (assigning a `90°` random-hue penalty when exactly one side is achromatic to avoid the `atan2(0, 0) = 0°` red bias), `box_blur` and `retone` controls, parameter-stamped `.npz` caches, and image-level bootstrap CIs.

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
