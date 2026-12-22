# c_floor

[![CI](https://github.com/linduine/c_floor/actions/workflows/ci.yml/badge.svg)](https://github.com/linduine/c_floor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Chromatic and spatial color-fidelity evaluation against semantic and grayscale-structure floors.**

Standard image-reconstruction metrics (grayscale SSIM, and even channel-averaged RGB SSIM) reward plausible scene or tissue structure while hiding chromatic hallucination — models guessing semantically or structurally expected colours rather than recovering actual chromatic signal.

`c_floor` provides a lightweight, model-agnostic, zero-retraining evaluation suite (`numpy`, `scipy`, `scikit-image`):

1. **Coarse CIELAB Family Decomposition:** Reflect-padded Gaussian smoothing + Otsu splits across five perceptual axes — `L` (shadow/light), `warm` (cool/warm at 75.4°), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful) — reduced to `32×32` by exact zero-interpolation block majority voting.
2. **Blandness-Proof Retrieval (`two_way`):** Pairwise IoU matrices scored via rank-based two-way identification with the Mann–Whitney half-credit tie convention (`beats + 0.5 * tied`), holding any constant mask at exactly `0.500`.
3. **Two Confound-Controlled Floors:**
   - **`SemanticFloor`:** Variance-calibrated, held-out cross-validated multi-output ridge from annotations/labels alone (zero test pixels).
   - **`LuminanceFloor`:** Grayscale-to-colour structural floor predicting coarse CIELAB `(a*, b*)` maps, masks, and split gaps purely from `L*` lightness & Sobel texture energy — exposing how much colour in clinical images (dermoscopy, H&E histopathology) is already inferable from grayscale anatomy alone.
4. **Falsification & Perceptual Diagnostics:** CIEDE2000 ($\Delta E_{00}$), rotation-invariant symmetric `hue_error` (penalising both omission and invention), split-strength `gap`, `box_blur` and `retone` controls, parameter-stamped `.npz` caches, and image-level bootstrap CIs.

---

## Biomedical Showcase (`DermaMNIST` + `PathMNIST` H&E Histopathology)

![DermaMNIST and PathMNIST c_floor diagnostic showcase](docs/assets/biomedical_cfloor_showcase.png)

Even **RGB SSIM** (`SSIM-C`) ranks our grayscale-only **`LuminanceFloor`** (which never sees a single colour pixel at test time!) dramatically higher than a real pretrained Stable Diffusion VAE (`TAESD`) on both dermoscopy (`0.943` vs `0.823`) and H&E histopathology (`0.957` vs `0.529`). Pairing `c_floor` with `LuminanceFloor`, $\Delta E_{00}$, and `hue_error` immediately separates real chromatic fidelity from grayscale-inferred pigment/stain:

| Modality (`128×128`, `n=150`) | Model / Floor | Gray SSIM | RGB SSIM | $\Delta E_{00}$ | HueErr | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** *(Dermoscopy)* | **TAESD** *(pretrained SD VAE)* | 0.845 | 0.823 | **2.15** | **4.6°** | 0.992 | **0.995** | **0.997** | **0.978** | **0.977** |
| | **LuminanceFloor** *(L\* only)* | **0.998** | **0.943** | 7.65 | 22.1° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | **SemanticFloor** *(7 classes)* | — | — | — | — | 0.516 | 0.533 | 0.547 | 0.506 | 0.507 |
| **PathMNIST** *(H&E Pathology)* | **TAESD** *(pretrained SD VAE)* | 0.543 | 0.529 | **3.74** | **4.8°** | 0.989 | **0.805** | 0.826 | **0.924** | **0.923** |
| | **LuminanceFloor** *(L\* only)* | **0.999** | **0.957** | 6.03 | 11.5° | 1.000 | 0.663 | **0.838** | 0.883 | 0.913 |
| | **SemanticFloor** *(9 classes)* | — | — | — | — | 0.506 | 0.517 | 0.510 | 0.521 | 0.519 |

See [docs/biomedical_validation.md](docs/biomedical_validation.md) for full details, controlled failure-mode tests, and bootstrap intervals.

---

## Installation

```bash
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
    print(f"{ch:6s}  model={stats['model']['two_way']:.3f}  "
          f"floor={stats['floor']['two_way']:.3f}  "
          f"diff={adv['diff']:+.3f} [{adv['ci_low']:+.3f}, {adv['ci_high']:+.3f}]")
```

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
