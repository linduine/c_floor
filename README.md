# c_floor

[![CI](https://github.com/linduine/c_floor/actions/workflows/ci.yml/badge.svg)](https://github.com/linduine/c_floor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Interactive Walkthrough](https://img.shields.io/badge/Interactive-Walkthrough-047857)](https://linduine.github.io/c_floor/)

**When a model reconstructs a colourful image, how much of that colour did it actually recover — versus infer from labels or grayscale structure?**

`c_floor` is a lightweight, model-agnostic Python library (`numpy`, `scipy`, `scikit-image`) for floor-calibrated colour evaluation in neuroimaging reconstruction, medical imaging, virtual staining, and generative vision. Rather than grading reconstructions with a raw similarity number, `c_floor` fits explicit zero-colour baselines on the training split and measures whether a model's colour outputs clear them:

1. **Coarse CIELAB Family Decomposition:** Reflect-padded Gaussian smoothing (`squint`, default `0.02`) + Otsu splits across five perceptual axes — `L` (shadow/light), `warm` (cool/warm at 75.4°), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful) — reduced to a configurable `grid_size` (default `32×32`) by exact zero-interpolation block majority voting.
2. **Blandness-Proof Retrieval (`two_way`):** Pairwise IoU matrices scored via rank-based two-way identification with the Mann–Whitney half-credit tie convention (`beats + 0.5 * tied`), holding any constant prediction strictly at `0.500` (chance).
3. **Two Confound-Controlled Floors (zero test colour access):**
   - **`SemanticFloor`:** Cross-validated, variance-calibrated ridge regression from annotations or class labels alone (zero test pixels) — predicting both **11-way basic-colour palette histograms** (`predict_histograms()`, `color_histogram()`, `evaluate_histograms()`) and **spatial `grid_size × grid_size` masks** (`predict_masks()`).
   - **`LuminanceFloor`:** Grayscale-to-colour structural baseline predicting coarse CIELAB `(a*, b*)` maps, spatial masks, and split gaps purely from `L*` lightness and Sobel texture energy — measuring how much colour is already predictable from grayscale structure alone.
4. **Perceptual & Falsification Diagnostics:** CIEDE2000 ($\Delta E_{00}$), symmetric rotation-invariant `hue_error` (fixing the `atan2(0, 0) = 0°` red-vs-grey edge case with a `90°` random-hue penalty), split-strength `gap`, `box_blur` and `retone` controls, parameter-stamped `.npz` caches, and image-level bootstrap CIs.

Explore the [interactive walkthrough](https://linduine.github.io/c_floor/) to step through each stage on real data.

---

## Example: Separating Recovered Colour from Structural Priors (`DermaMNIST` & `PathMNIST`)

![DermaMNIST and PathMNIST c_floor diagnostic showcase](docs/assets/biomedical_cfloor_showcase.png)

On `150` held-out test images (`128×128`, `500` train), comparing a pretrained Stable Diffusion VAE (`TAESD`, zero medical tuning) against `LuminanceFloor` (grayscale `L*` only) and `SemanticFloor` (diagnosis/tissue labels only):

| Modality (`128×128`, `n = 150`) | Model / Floor | Gray SSIM ↑ | RGB SSIM ↑ | $\Delta E_{00}$ ↓ | HueErr ↓ | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** *(Dermoscopy)* | **TAESD** *(pretrained SD VAE)* | 0.845 | 0.823 | **2.15** | **4.6°** | 0.992 | **0.995** | **0.997** | **0.978** | **0.977** |
| | **LuminanceFloor** *(L\* only)* | **0.998** | **0.943** | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | **SemanticFloor** *(7 classes)* | — | — | — | — | 0.516 | 0.533 | 0.547 | 0.506 | 0.507 |
| **PathMNIST** *(H&E Pathology)* | **TAESD** *(pretrained SD VAE)* | 0.543 | 0.529 | **3.74** | **4.8°** | 0.989 | **0.805** | 0.826 | **0.924** | **0.923** |
| | **LuminanceFloor** *(L\* only)* | **0.999** | **0.957** | 4.66 | 11.1° | 1.000 | 0.663 | **0.838** | 0.883 | 0.913 |
| | **SemanticFloor** *(9 classes)* | — | — | — | — | 0.506 | 0.517 | 0.510 | 0.521 | 0.519 |

On both modalities, a simple linear model seeing only grayscale structure (`LuminanceFloor`) already achieves `0.85–0.91` two-way spatial matching on chromatic channels — and **beats `TAESD` on RGB SSIM (`0.957` vs. `0.529` on PathMNIST; `0.943` vs. `0.823` on DermaMNIST)** despite never seeing a single test colour pixel. `c_floor` separates the two: `TAESD` clearly outperforms the floor on hue accuracy (`4.8°` vs. `11.1°` on H&E; `4.6°` vs. `22.0°` on dermoscopy), $\Delta E_{00}$, and chromatic `two_way` on `a*` and `warm`.

---

## Why Standard Reconstruction Metrics Miss This (`PathMNIST`, `n = 150`)

Standard reconstruction metrics are strongly driven by luminance edges rather than chroma. On the same `150` held-out `PathMNIST` H&E tiles (`128×128`), **RGB SSIM, PSNR, and Pearson `r` all rank grayscale-only `LuminanceFloor` ahead of `TAESD`**:

| Model / Control (`PathMNIST`, `n = 150`) | RGB SSIM ↑ | PSNR ↑ | Pearson `r` ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TAESD` (pretrained SD VAE — preserves real H&E stain)** | 0.529 | 21.9 dB | 0.825 | **3.74** | **4.8°** |
| **`LuminanceFloor` (exact `L*` + grayscale-predicted `a*b*`, zero test colour)** | **0.957** | **27.9 dB** | **0.973** | 4.66 | 11.1° |
| *Sanity check:* **Pure black-and-white (`a* = 0, b* = 0`)** | 0.937 | 19.4 dB | 0.738 | 19.43 | 90.0° |
| *Sanity check:* **Inverted hue (`−a*, −b*`: pink/purple → bright green)** | 0.750 | 12.5 dB | 0.221 | 38.33 | 179.5° |
| *Edge check:* **`LuminanceFloor` (`32×32` blurred `L*` + predicted `a*b*`)** | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |

While PSNR (`12.5 dB`) and Pearson `r` (`0.221`) catch gross green hue inversion where RGB SSIM (`0.750`) does not, **all three standard metrics still rank a zero-colour baseline above `TAESD`** because sharp grayscale edges dominate the score. Swapping `LuminanceFloor`'s sharp full-resolution `L*` edges for its coarse `32×32` edges (`RGB SSIM 0.957 → 0.436`) confirms how strongly edge sharpness drives the gap.

![Sanity check: grayscale and hue-inverted H&E controls vs TAESD on RGB SSIM](docs/assets/rgb_ssim_trap_he.png)

> **Beyond pixel metrics:** Deep perceptual metrics have related limitations for per-image colour fidelity — **LPIPS / CLIP** are shape- and category-biased, and **FID / KID** measure dataset-level realism rather than whether a specific image's colour matches ground truth.

See [docs/biomedical_validation.md](docs/biomedical_validation.md) for all controlled failure-mode tests, held-out $R^2$ values, and bootstrap intervals.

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

- **Preprint:** Selezneva, N., & Goel, R. (2026). *Is color in the human visual cortex chromatic or content-predictable? A confound-controlled decoding study of the Natural Scenes Dataset.* Zenodo: [10.5281/zenodo.23973001](https://doi.org/10.5281/zenodo.23973001)
- **NSD Methods Walkthrough:** [linduine.github.io/nsd-color-methods](https://linduine.github.io/nsd-color-methods/)

## License

MIT — see [LICENSE](LICENSE).
