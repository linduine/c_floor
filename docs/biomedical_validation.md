# Biomedical Validation & Design Notes (`DermaMNIST` & `PathMNIST` H&E Histopathology)

*Recorded December 22–23, 2026 — validation of `c_floor` on clinical dermoscopy (`DermaMNIST` / HAM10000) and H&E colorectal histopathology (`PathMNIST`). All `128×128` (`500` train / `150` test) experiments share the same deterministic `rng.choice(..., seed=0)` split.*

## Motivation

In dermoscopy, colour variation is directly relevant to diagnosis (erythema/redness, blue-white veil, brown/black pigment asymmetry). In H&E histopathology, pink eosin and purple haematoxylin carry distinct tissue information. Standard reconstruction metrics such as grayscale SSIM and channel-averaged RGB SSIM are heavily driven by luminance edges, so a model that preserves grayscale borders while guessing or shifting colour can still obtain high scores.

## Experiment 1 — Controlled Failure Modes (`DermaMNIST`, `224×224`, `n = 303`)

Script: [`examples/dermamnist_benchmark.py`](../examples/dermamnist_benchmark.py) (`700` train / `303` test; 7 HAM10000 diagnostic classes).

- Consistency check (`threshold then vote` vs. `average then threshold`): pass, worst-channel IoU = `0.978` (`L: 0.997`, `warm: 0.986`, `b: 0.984`, `a: 0.978`, `chroma: 0.988`).

| Condition | Grayscale SSIM ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Class-prior chroma *(exact $L^*$, class-mean $a^*b^*$)* | 0.998 | 7.55 | 19.9° | 1.000 | 0.513 | 0.504 | 0.526 | 0.530 |
| Blurred truth *(box blur $k = 9$)* | 0.863 | 0.47 | 0.9° | 1.000 | 1.000 | 0.999 | 0.997 | 0.999 |
| Retoned truth *(+15% contrast, +0.05 brightness)* | 0.993 | 3.79 | 0.6° | 1.000 | 1.000 | 0.996 | 0.985 | 0.998 |
| 7-class `SemanticFloor` *(diagnosis labels only)* | — | — | — | 0.549 | 0.550 | 0.567 | 0.533 | 0.535 |

Replacing image-specific chroma with its diagnosis-class mean yields `SSIM = 0.998` while scoring below the label-only `SemanticFloor` on all four chromatic axes (`b`: `−0.063 [−0.096, −0.029]`; `warm`: `−0.037 [−0.070, −0.001]`). Under `k = 9` blur (`0.997–1.000`) and brightness/contrast retoning (`0.985–1.000`), `c_floor` spatial scores remain stable.

---

## Experiment 2 — Real Neural Models vs. Floors (`DermaMNIST`, `128×128`, `n = 150`)

Script: [`examples/dermamnist_models_benchmark.py`](../examples/dermamnist_models_benchmark.py) (`500` train / `150` test, unified split matching Experiment 3).

| Model / Floor | Gray SSIM ↑ | RGB SSIM ↑ | PSNR ↑ | $\Delta E_{00}$ ↓ | HueErr ↓ | `a` (red) 2-way ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TAESD` *(pretrained SD VAE, zero medical tuning)* | 0.845 | 0.823 | 31.4 dB | 2.15 | 4.6° | 0.978 |
| `DermaConvAE` *(trained RGB MSE bottleneck)* | 0.733 | 0.698 | 24.9 dB | 6.16 | 15.5° | 0.767 |
| `Gray2ColorUNet` *(trained gray → RGB, zero test colour)* | 0.893 | 0.866 | 24.2 dB | 7.62 | 17.5° | 0.897 |
| `LuminanceFloor` *(linear grayscale `L*` structure only)* | 0.998 | 0.943 | 26.2 dB | 7.55 | 22.0° | 0.870 |
| `SemanticFloor` *(7 diagnosis labels only, palette chromatic `r = 0.138`)* | — | — | — | — | — | 0.506 |

Observations:
1. Both grayscale SSIM (`0.893` vs. `0.845`) and RGB SSIM (`0.866` vs. `0.823`) rank `Gray2ColorUNet` (which never saw test colour) ahead of `TAESD`, even though `Gray2ColorUNet` shifts a pink-red melanoma toward brown (`a*` split gap `24.2 → 13.8`, $\Delta E_{00} = 7.62$, `HueErr = 17.5°`) while `TAESD` retains its redness (`a*` gap `24.6`, $\Delta E_{00} = 2.15$, `HueErr = 4.6°`).
2. `DermaConvAE` (`a* 2-way = 0.767`) falls below the linear `LuminanceFloor` (`0.870`), whereas `TAESD` (`0.978`) clears both `LuminanceFloor` and `Gray2ColorUNet`.
3. Because centered dermoscopy lesions are typically both darker and more chromatic than surrounding skin, grayscale anatomy alone predicts much of the spatial mask (`0.870–0.897`). This motivates pairing spatial masks with split strength (`gap`), $\Delta E_{00}$, `hue_error`, and a grayscale-structure baseline (`LuminanceFloor`).

---

## Experiment 3 — `LuminanceFloor` on `DermaMNIST` & `PathMNIST` (`128×128`, `seed = 0`, `n = 150` each)

Script: [`examples/biomedical_luminance_floor.py`](../examples/biomedical_luminance_floor.py) (`500` train / `150` test per modality; pure-NumPy dual-form `LuminanceFloor` fits in ~6.5–6.8 s on CPU). *Note: `seed = 0` is a single split whose PathMNIST floor errors (`4.43`, `9.7°`) sit slightly below the 5-split averages in Experiment 4 (`4.91 ± 0.27`, `11.9° ± 1.3°`), which are the more representative headline figures.*

- `DermaMNIST` (7-class dermoscopy): `LuminanceFloor` 5-fold OOF $R^2$ is `+0.343` on `a*` and `+0.212` on `b*`. `SemanticFloor` 11-way palette chromatic `r = 0.138`.
- `PathMNIST` (9-class H&E colon histopathology): `LuminanceFloor` 5-fold OOF $R^2$ is `+0.595` on `a*` and `+0.336` on `b*`. `SemanticFloor` 11-way palette chromatic `r = 0.894` (tissue labels strongly predict colour mix, though not spatial placement).

| Modality | Model / Floor | Gray SSIM ↑ | RGB SSIM ↑ | $\Delta E_{00}$ ↓ | HueErr ↓ | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** | `TAESD` (raw) | 0.845 | 0.823 | 2.15 | 4.6° | 0.992 | 0.995 | 0.997 | 0.978 | 0.977 |
| | `TAESD` (matched true `L*`) | 0.999 | 0.956 | 1.80 | 4.6° | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.998 | 0.943 | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.008 [−0.019, −0.000] | +0.102 [+0.066, +0.142] | +0.147 [+0.108, +0.191] | +0.108 [+0.069, +0.151] | +0.132 [+0.088, +0.178] |
| | `SemanticFloor` (7 classes) | — | — | — | — | 0.501 | 0.501 | 0.501 | 0.501 | 0.502 |
| **PathMNIST** | `TAESD` (raw) | 0.543 | 0.529 | 3.74 | 4.8° | 0.989 | 0.805 | 0.826 | 0.924 | 0.923 |
| | `TAESD` (matched true `L*`) | 0.999 | 0.956 | 2.23 | 4.7° | — | — | — | — | — |
| | `LuminanceFloor` (`L*` only) | 0.999 | 0.957 | 4.43 | 9.7° | 1.000 | 0.762 | 0.840 | 0.883 | 0.911 |
| | *`TAESD` − `LuminanceFloor` [95% CI]* | — | — | — | — | −0.011 [−0.028, −0.000] | +0.043 [−0.010, +0.098] | −0.014 [−0.058, +0.030] | +0.041 [+0.005, +0.077] *(marginal)* | +0.011 [−0.022, +0.046] |
| | `SemanticFloor` (9 classes) | — | — | — | — | 0.506 | 0.511 | 0.510 | 0.521 | 0.520 |

*(Bootstrap CIs use 2,000 image-level resamples comparing `TAESD` masks against `LuminanceFloor` masks extracted through the same `squint = 0.02`, `grid_size = 32` pipeline under `v0.4.0`'s `cv = 5` default. Note that PathMNIST `a*` (`+0.041 [+0.005, +0.077]`) is marginal as one of eight unadjusted chromatic comparisons across the two modalities.)*

### Matched-`L*` and Control Audit (`PathMNIST`, `n = 150`)

To separate edge sharpness from colour fidelity, we compared `TAESD` both unmodified and with exact ground-truth `L*` swapped in (matching `LuminanceFloor`'s lightness channel), alongside explicit grayscale, hue-inverted, and blurred-`L*` controls:

| Control / Model | Gray SSIM ↑ | RGB SSIM ↑ | PSNR ↑ | Pearson `r` ↑ | $\Delta E_{00}$ ↓ | Hue Error ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TAESD` (matched true `L*` + `TAESD` chroma) | 0.999 | 0.956 | 31.2 dB | 0.986 | 2.23 | 4.7° |
| `LuminanceFloor` (true `L*` + predicted `a*b*`) | 0.999 | 0.957 | 28.3 dB | 0.975 | 4.43 | 9.7° |
| Pure black-and-white (true `L*`, `a* = 0, b* = 0`) | 0.999 | 0.937 | 19.4 dB | 0.738 | 19.43 | 90.0° |
| Inverted hue (true `L*`, `−a*, −b*` → bright green) | 0.980 | 0.750 | 12.5 dB | 0.221 | 38.33 | 179.5° |
| `TAESD` (raw unmodified VAE output) | 0.543 | 0.529 | 21.9 dB | 0.825 | 3.74 | 4.8° |
| `LuminanceFloor` (`32×32` blurred `L*` + predicted `a*b*`) | 0.435 | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |

Summary of the control audit:
- Under matched true `L*`, RGB SSIM yields nearly identical mean scores for `LuminanceFloor` (`0.957`) and `TAESD` (`0.956`), despite `TAESD` having less than half the hue error (`4.7°` vs. `9.7°`) and half the $\Delta E_{00}$ (`2.23` vs. `4.43`). Pure grayscale (`0.937`) sits `0.019` below `TAESD (matched L*)`.
- Once luminance is matched, PSNR (`31.2` vs. `28.3 dB`) and Pearson `r` (`0.986` vs. `0.975`) do rank `TAESD` correctly; they flip only on raw unmodified outputs (`21.9` vs. `28.3 dB`; `0.825` vs. `0.975`) because `TAESD` softens edges.
- Replacing `LuminanceFloor`'s full-resolution `L*` with its native `32×32` `L*` grid lowers RGB SSIM from `0.957` to `0.436` with the exact same predicted chroma, showing how strongly edge sharpness drives the score. This matters in virtual staining, where an unstained input already supplies exact grayscale boundaries.

## Experiment 4 — `v0.3.0` Multi-Split Stability and Train-Derived `PC2` Axis (`examples/multisplit_and_angle_ablation.py`)

Across 5 independent random `500/150` splits (`seed = 0..4`) using `v0.3.0`'s 5-fold cross-validated dual-form ridge (`LuminanceFloor` fits in `5.0 ± 0.2 s` on CPU) and the same `32×32` linear-light `squint_grid` ($\Delta E_{00}$, `hue_error`) and `extract_family_masks` pipeline as Experiments 1–3:

1. **Train-derived `PC2` `warm_angle` (zero test-set selection):**
   On each split, we compute the CIELAB `a*–b*` principal components strictly on the `500` training tiles. `PC1` captures luminance-coupled stain or pigment density (`89.4 ± 0.2%` of chromatic pixel variance on PathMNIST at `143.6 ± 1.6°`; `82.5 ± 0.6%` on DermaMNIST at `39.8 ± 0.3°`), while the orthogonal `PC2` isolates hue shifts (`53.6 ± 1.6°` on PathMNIST; `129.8 ± 0.3°` on DermaMNIST). Evaluating `warm_angle = train PC2` on the unseen test tiles increases `TAESD − LuminanceFloor` on every split:
   - **PathMNIST:** `+0.294 ± 0.036` (`TAESD = 0.934 ± 0.012` vs. `Floor = 0.639 ± 0.037`, median GT `gap = 4.08 ± 0.21`), compared to `+0.043 ± 0.045` at default `75.4°` (`+0.071 ± 0.049` with `min_gap = 3.0`).
   - **DermaMNIST:** `+0.332 ± 0.020` (`TAESD = 0.973 ± 0.004` vs. `Floor = 0.641 ± 0.023`, median GT `gap = 5.03 ± 0.17`), compared to `+0.100 ± 0.011` at default `75.4°`.

2. **5-split summary (`Floor` vs. `TAESD` matched-`L*` / raw `two_way`):**
   - **PathMNIST (`5` splits):** Matched-`L*` RGB SSIM `0.955 ± 0.004` vs `0.954 ± 0.003`; $\Delta E_{00}$ `4.91 ± 0.27` vs `2.29 ± 0.04`; `HueErr` `11.9° ± 1.3°` vs `5.1° ± 0.4°`; `TAESD − Floor` `two_way`: `a* = +0.033 ± 0.013`, `b* = −0.019 ± 0.010`, `warm (75.4°) = +0.043 ± 0.045`, `warm (train PC2) = +0.294 ± 0.036`, `chroma = +0.004 ± 0.012`.
   - **DermaMNIST (`5` splits):** Matched-`L*` RGB SSIM `0.944 ± 0.002` vs `0.957 ± 0.001`; $\Delta E_{00}$ `7.38 ± 0.45` vs `1.76 ± 0.05`; `HueErr` `21.1° ± 2.2°` vs `4.6° ± 0.4°`; `TAESD − Floor` `two_way`: `a* = +0.110 ± 0.005`, `b* = +0.129 ± 0.012`, `warm (75.4°) = +0.100 ± 0.011`, `warm (train PC2) = +0.332 ± 0.020`, `chroma = +0.108 ± 0.016`.

## Limitations

- Benchmarks currently test `128×128` MedMNIST crops with one pretrained VAE (`TAESD`, plus two compact trained baselines on DermaMNIST) rather than clinical virtual-staining models or large-scale natural-image generative models.
- Both built-in floors use linear ridge regression; a nonlinear structural floor (e.g., GBR or U-Net on grayscale features) would set an even stronger bar.
- Per-split 95% bootstrap intervals (`n_boot = 2000`) capture test-image sampling variance, while Experiment 4 reports split-to-split standard deviation across 5 independent splits.

![Combined DermaMNIST and PathMNIST showcase](assets/biomedical_cfloor_showcase.png)
