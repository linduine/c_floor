# c_floor

[![CI](https://github.com/linduine/c_floor/actions/workflows/ci.yml/badge.svg)](https://github.com/linduine/c_floor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Interactive Walkthrough](https://img.shields.io/badge/Interactive-Walkthrough-047857)](https://linduine.github.io/c_floor/)

**Chromatic and spatial color-fidelity evaluation against semantic and grayscale-structure floors.**

![Even bright-green H&E pathology beats a real VAE on RGB SSIM](docs/assets/rgb_ssim_trap_he.png)

Standard image-reconstruction metrics (grayscale SSIM, and even channel-averaged **RGB SSIM**) are overwhelmingly driven by high-frequency luminance edges. On held-out H&E colorectal histopathology (`PathMNIST`, `n = 150`), a **pure black-and-white** slide scores **`RGB SSIM = 0.937`**, and **inverting pink/purple H&E to bright green** (`−a*, −b*`, `HueErr = 179.5°`) still scores **`0.750`** — beating a real pretrained Stable Diffusion VAE (`TAESD`, `0.529`) that preserved the actual H&E stain (`HueErr = 4.8°`, $\Delta E_{00} = 3.74$).

`c_floor` is a lightweight, model-agnostic, zero-retraining evaluation library (`numpy`, `scipy`, `scikit-image`) built to catch chromatic hallucination in medical imaging, virtual staining, neuroimaging reconstruction, and generative vision:

1. **Coarse CIELAB Family Decomposition:** Reflect-padded Gaussian smoothing (`squint`, default `0.02`) + Otsu splits across five perceptual axes — `L` (shadow/light), `warm` (cool/warm at 75.4°), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful) — reduced to a configurable `grid_size` (default `32×32`) by exact zero-interpolation block majority voting.
2. **Blandness-Proof Retrieval (`two_way`):** Pairwise IoU matrices scored via rank-based two-way identification with the Mann–Whitney half-credit tie convention (`beats + 0.5 * tied`), holding any constant mask at exactly `0.500`.
3. **Two Confound-Controlled Floors:**
   - **`SemanticFloor`:** Variance-calibrated, held-out cross-validated multi-output ridge from annotations/labels alone (zero test pixels).
   - **`LuminanceFloor`:** Grayscale-to-colour structural floor predicting coarse CIELAB `(a*, b*)` maps, masks, and split gaps purely from `L*` lightness & Sobel texture energy — exposing how much colour in clinical images (dermoscopy, H&E histopathology) is already inferable from grayscale anatomy alone.
4. **Falsification & Perceptual Diagnostics:** CIEDE2000 ($\Delta E_{00}$), rotation-invariant symmetric `hue_error` (penalising both omission and invention with a `90°` random-hue penalty), split-strength `gap`, `box_blur` and `retone` controls, parameter-stamped `.npz` caches, and image-level bootstrap CIs.

---

## Why RGB SSIM Is More SSIM Than RGB (`PathMNIST`, `n = 150`)

Auditing explicit colour-failure controls on `150` held-out H&E tiles (`128×128`, evaluated on the same `32×32` linear-light `squint_grid` CIELAB pipeline):

| Control / Model | RGB SSIM ↑ | PSNR ↑ | Pearson `r` ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TAESD` (pretrained SD VAE — preserves real H&E stain)** | 0.529 | 21.9 dB | 0.825 | **3.74** | **4.8°** |
| **`LuminanceFloor` (exact `L*` + grayscale-predicted `a*b*`, zero test colour)** | **0.957** | **27.9 dB** | **0.973** | 4.66 | 11.1° |
| **Pure black-and-white (`a* = 0, b* = 0`)** | **0.937** | 19.4 dB | **0.738** | 19.43 | 90.0° |
| **Inverted hue (`−a*, −b*`: pink/purple → bright green)** | **0.750** | 12.5 dB | 0.221 | 38.33 | 179.5° |
| *Edge check:* **`LuminanceFloor` (`32×32` blurred `L*` + predicted `a*b*`)** | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |

While **PSNR** and **Pearson `r`** do catch gross green hue inversion (`12.5 dB`, `r = 0.221`), all three standard metrics (**RGB SSIM `0.957`**, **PSNR `27.9 dB`**, **Pearson `r = 0.973`**) still rank our grayscale-only **`LuminanceFloor`** (zero test colour seen) far above `TAESD` (`0.529`, `21.9 dB`, `0.825`), despite `TAESD` having **2.3× better hue accuracy (`4.8°` vs `11.1°`)**. Swapping `LuminanceFloor`'s sharp full-resolution `L*` edges for its coarse `32×32` edges (`0.957 → 0.436`) confirms RGB SSIM is overwhelmingly driven by grayscale edge sharpness.

> **Not just RGB SSIM:** Other standard reconstruction metrics share related colour blind spots — **PSNR/MSE** is luminance-dominated and rewards washing uncertain colours toward grey; **Pearson correlation (PCC/PixCorr)** tracks bright/dark edges more than hue; **LPIPS/CLIP** are strongly shape- and category-biased; and **FID/KID** evaluate distribution-level realism rather than per-image colour faithfulness.

---

## Biomedical Showcase (`DermaMNIST` + `PathMNIST`)

![DermaMNIST and PathMNIST c_floor diagnostic showcase](docs/assets/biomedical_cfloor_showcase.png)

| Modality (`128×128`, `n = 150`) | Model / Floor | Gray SSIM | RGB SSIM | $\Delta E_{00}$ | HueErr | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** *(Dermoscopy)* | **TAESD** *(pretrained SD VAE)* | 0.845 | 0.823 | **2.15** | **4.6°** | 0.992 | **0.995** | **0.997** | **0.978** | **0.977** |
| | **LuminanceFloor** *(L\* only)* | **0.998** | **0.943** | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | **SemanticFloor** *(7 classes)* | — | — | — | — | 0.516 | 0.533 | 0.547 | 0.506 | 0.507 |
| **PathMNIST** *(H&E Pathology)* | **TAESD** *(pretrained SD VAE)* | 0.543 | 0.529 | **3.74** | **4.8°** | 0.989 | **0.805** | 0.826 | **0.924** | **0.923** |
| | **LuminanceFloor** *(L\* only)* | **0.999** | **0.957** | 4.66 | 11.1° | 1.000 | 0.663 | **0.838** | 0.883 | 0.913 |
| | **SemanticFloor** *(9 classes)* | — | — | — | — | 0.506 | 0.517 | 0.510 | 0.521 | 0.519 |

See [docs/biomedical_validation.md](docs/biomedical_validation.md) for all controlled failure-mode tests, held-out $R^2$ values, and bootstrap intervals, or explore the [interactive walkthrough](https://linduine.github.io/c_floor/).

---

## Installation

```bash
# Install directly from GitHub
pip install "git+https://github.com/linduine/c_floor.git"

# Or for local development with visualization and tests
git clone https://github.com/linduine/c_floor.git
cd c_floor
pip install -e ".[viz,dev]"
```

## Quick Start

```python
import c_floor

# 1. Fit a grayscale-only structural floor (zero test chroma used)
lum_floor = c_floor.LuminanceFloor(grid_size=32, squint=0.02).fit(train_images)
floor_masks, floor_gaps = lum_floor.predict_masks_and_gaps(test_images)

# 2. Evaluate any model's RGB outputs against the floor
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
```

## Running Tests

```bash
pytest -v
```

## Origin & Citation

`c_floor` grew out of an independent 7T fMRI colour-decoding study on the Natural Scenes Dataset (MindEye2, 8 subjects, 213,000 trials; Neuroscience 2026 poster `LBP039.38`):

- **Preprint:** Selezneva, N. (2026). *Is color in the human visual cortex chromatic or content-predictable?* Zenodo: [10.5281/zenodo.23973001](https://zenodo.org/records/23973001)
- **NSD Methods Walkthrough:** [linduine.github.io/nsd-color-methods](https://linduine.github.io/nsd-color-methods/)

## License

MIT — see [LICENSE](LICENSE).
