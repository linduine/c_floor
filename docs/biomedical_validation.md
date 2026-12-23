# Biomedical Validation & Design Notes (`DermaMNIST` & `PathMNIST` H&E Histopathology)

*Recorded December 22–23, 2026 — biomedical validation of `c_floor` on clinical dermoscopy (`DermaMNIST` / HAM10000) and H&E colorectal histopathology (`PathMNIST`).*

## Why Dermoscopy?
In clinical dermatology, colour variegation is directly diagnostic (the **C** in the ABCDE melanoma criteria: erythema/redness, blue-white veil, brown/black asymmetry). Standard structural metrics such as grayscale SSIM (and even channel-averaged RGB SSIM, where R/G/B remain ~80–90% luminance-correlated) can give near-ceiling scores to models that preserve lesion borders while hallucinating generic skin/nevus colour.

## Experiment 1 — Controlled Failure Modes (`224×224`, `n = 303` held-out lesions)
Script: [`examples/dermamnist_benchmark.py`](../examples/dermamnist_benchmark.py) (`700` train / `303` test; 7 HAM10000 diagnostic classes).

- **Consistency check** (`'threshold then vote'` vs. `'average then threshold'`): **PASS**, worst-channel IoU = **`0.978`** (`L: 0.997`, `warm: 0.986`, `b: 0.984`, `a: 0.978`, `chroma: 0.988`).

| Condition | Grayscale SSIM | $\Delta E_{00}$ | Hue Error | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Class-prior chroma** *(exact $L^*$, class-mean $a^*b^*$)* | **0.998** | 7.55 | 19.9° | 1.000 | **0.513** | **0.504** | **0.526** | **0.530** |
| **Blurred truth** *(box blur $k=9$)* | 0.863 | 0.47 | 0.9° | 1.000 | 1.000 | 0.999 | 0.997 | 0.999 |
| **Retoned truth** *(+15% contrast, +0.05 brightness)* | 0.993 | 3.79 | 0.6° | 1.000 | 1.000 | 0.996 | 0.985 | 0.998 |
| **7-class `SemanticFloor`** *(diagnosis labels only)* | — | — | — | 0.549 | 0.550 | 0.567 | 0.533 | 0.535 |

**Takeaway:** Replacing patient-specific pigment chroma with its diagnosis-class mean achieves **`SSIM = 0.998`** while dropping **below** the label-only `SemanticFloor` on all four chromatic axes (`b`: `-0.063 [-0.096, -0.029]`; `warm`: `-0.037 [-0.070, -0.001]`). Meanwhile, `c_floor` remains invariant to blur (`k=9`: `0.997–1.000`) and dermatoscope lighting shifts (`0.985–1.000`).

---

## Experiment 2 — Real Neural Models (`128×128`, `n = 150` held-out lesions)
Script: [`examples/dermamnist_models_benchmark.py`](../examples/dermamnist_models_benchmark.py) (`500` train / `150` test).

| Model | Grayscale SSIM | $\Delta E_{00}$ | Hue Error | `L` 2-way | `warm` 2-way | `b` 2-way | `a` (red) 2-way | `chroma` 2-way |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TAESD** *(pretrained SD VAE, zero medical fine-tuning)* | 0.840 | **2.12** | **4.4°** | **1.000** | **0.995** | **0.992** | **0.983** | **0.993** |
| **DermaConvAE** *(trained RGB MSE bottleneck)* | 0.714 | 5.96 | 13.8° | 0.998 | 0.899 | 0.906 | **0.803** | 0.845 |
| **Gray2ColorUNet** *(trained gray→RGB; NEVER saw colour)* | **0.904** | 7.14 | 15.6° | 1.000 | 0.914 | 0.902 | 0.911 | 0.920 |
| **7-class `SemanticFloor`** *(diagnosis labels only)* | — | — | — | 0.528 | 0.527 | 0.524 | 0.537 | 0.533 |

### Key Scientific Insights & `v0.2` Design Implications
1. **SSIM inverts model ranking:** Grayscale SSIM ranks `Gray2ColorUNet` (`0.904`) above `TAESD` (`0.840`), even though `Gray2ColorUNet` never saw colour and painted a bright pink-red melanoma dull brownish-tan (`a*` gap collapsed from `21.1` → `8.7`, $\Delta E_{00} = 7.14$, `HueErr = 15.6°`), whereas `TAESD` preserved the clinical redness (`a*` gap `23.4`, $\Delta E_{00} = 2.12$, `HueErr = 4.4°`).
2. **RGB-MSE bottlenecks drop clinical redness (`a*`) first:** `DermaConvAE` retains near-perfect lightness (`L = 0.998`) while losing green–red `a*` hardest (`0.803` two-way, `IoU = 0.527`).
3. **Why spatial Otsu masks alone are not enough when anatomy dictates the blob (Structural / Luminance Floor for `v0.2`):**
   - In natural scenes (COCO), object outlines and chromatic regions often diverge. In centered dermoscopy lesions, the lesion is both darker than surrounding skin *and* more chromatic than surrounding skin, so knowing the **grayscale outline alone** already tells `Gray2ColorUNet` *where* the chromatic mass sits (`0.90–0.92` binary two-way) even when it guesses the **wrong hue and strength**.
   - **Design rule for `c_floor` `v0.2`:**
     1. Always report **spatial Otsu masks (`two_way`, `matched_iou`) together with split strength (`gap`), perceptual distance ($\Delta E_{00}$), and rotation-invariant `hue_error`** — never mask shape alone.
     2. Add a **Luminance-Conditioned / Grayscale-to-Colour Structural Floor (`LuminanceFloor`)** alongside the label-only `SemanticFloor` for medical imaging domains where grayscale anatomy strongly predicts where pigment or stain lives.

---

## Experiment 3 — `LuminanceFloor` (`v0.2`) on `DermaMNIST` + `PathMNIST` H&E Histopathology (`128×128`, `n = 150` each)
Script: [`examples/biomedical_luminance_floor.py`](../examples/biomedical_luminance_floor.py) (`500` train / `150` test per modality; pure-NumPy `LuminanceFloor` fits in ~26–33 s on CPU).

- **`DermaMNIST` (7-class dermoscopy):** `LuminanceFloor` held-out $R^2$: `a* = +0.492`, `b* = +0.267`.
- **`PathMNIST` (9-class H&E colon histopathology):** `LuminanceFloor` held-out $R^2$: **`a* = +0.666`**, **`b* = +0.450`** — two-thirds of spatial pink/purple (`a*`) H&E stain variance is already linearly predictable from grayscale `L*` morphology alone!

| Modality | Model / Floor | Gray SSIM | RGB SSIM | $\Delta E_{00}$ | HueErr | `L` 2-way | `warm` 2-way | `b` 2-way | `a` 2-way | `chroma` 2-way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DermaMNIST** | **TAESD** *(pretrained SD VAE)* | 0.845 | 0.823 | **2.15** | **4.6°** | 0.992 | **0.995** | **0.997** | **0.978** | **0.977** |
| | **LuminanceFloor** *(L\* only)* | **0.998** | **0.943** | 7.55 | 22.0° | 1.000 | 0.892 | 0.850 | 0.870 | 0.845 |
| | **SemanticFloor** *(7 classes)* | — | — | — | — | 0.516 | 0.533 | 0.547 | 0.506 | 0.507 |
| **PathMNIST** | **TAESD** *(pretrained SD VAE)* | 0.543 | 0.529 | **3.74** | **4.8°** | 0.989 | **0.805** | 0.826 | **0.924** | **0.923** |
| | **LuminanceFloor** *(L\* only)* | **0.999** | **0.957** | 4.66 | 11.1° | 1.000 | 0.663 | **0.838** | 0.883 | 0.913 |
| | **SemanticFloor** *(9 classes)* | — | — | — | — | 0.506 | 0.517 | 0.510 | 0.521 | 0.519 |

### Key Takeaways from H&E Histopathology (`PathMNIST`)
1. **Even RGB SSIM fails severely on H&E pathology:** `LuminanceFloor` (zero test chroma) scores **`RGB SSIM = 0.957`** vs. `TAESD`'s **`0.529`**, while incurring **~2.3× higher hue error (`11.1°` vs `4.8°`)** and **+25% higher $\Delta E_{00}$ (`4.66` vs `3.74`)** under the unified `squint_grid` Lab pipeline.
2. **`LuminanceFloor` sets a genuinely hard floor for virtual H&E staining:** A linear ridge on grayscale `L*` already reaches **`0.838`** on `b*` (actually beating `TAESD`'s `0.826`!) and **`0.913`** on `chroma` — proving that raw spatial scores without a grayscale-structure floor vastly overstate how much real stain information a model recovered.

### RGB SSIM Falsification Audit (`PathMNIST`, `n = 150`)
To separate high-frequency edge sharpness from true chromatic fidelity (and verify no bug or colour leakage inflated `LuminanceFloor`'s RGB SSIM), we audited four explicit controls on the same `150` H&E histopathology tiles:

| Control / Model | Gray SSIM | RGB SSIM | PSNR | Pearson `r` | $\Delta E_{00}$ | Hue Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure black-and-white (`a* = 0, b* = 0`)** | 0.999 | **0.937** | 19.4 dB | **0.738** | 19.43 | 90.0° |
| **Inverted hue (`-a*, -b*`: pink/purple H&E turned bright GREEN)** | 0.980 | **0.750** | 12.5 dB | 0.221 | 38.33 | 179.5° |
| **`LuminanceFloor` (exact full-res `L*` + predicted `a*b*`)** | 0.999 | **0.957** | **27.9 dB** | **0.973** | 4.66 | 11.1° |
| **`LuminanceFloor` (`32×32` blurred `L*` + predicted `a*b*`)** | 0.435 | 0.436 | 20.7 dB | 0.805 | 6.32 | 11.4° |
| **`TAESD` (pretrained SD VAE — real H&E stain, softened nuclei)** | 0.543 | **0.529** | 21.9 dB | 0.825 | **3.74** | **4.8°** |

- **Three simultaneous lessons:** (a) Even a **pure black-and-white** H&E slide scores **`RGB SSIM = 0.937`** and **`Pearson r = 0.738`**, and **inverting pink/purple H&E to bright green** (`HueErr = 179.5°`) still scores **`RGB SSIM = 0.750`** — beating `TAESD` (`0.529`), which preserved the real stain (`HueErr = 4.8°`); (b) while PSNR and Pearson `r` do catch gross green inversion (`12.5 dB`, `r = 0.221`), **all three** (`RGB SSIM = 0.957`, `PSNR = 27.9 dB`, `Pearson r = 0.973`) still rank our grayscale-only `LuminanceFloor` far above `TAESD` (`0.529`, `21.9 dB`, `0.825`) despite 2.3× worse hue error; (c) comparing `LuminanceFloor` with sharp vs. blurred `L*` (`0.957` vs. `0.436`, `27.9` vs. `20.7 dB`) proves these metrics are overwhelmingly driven by high-frequency grayscale edge sharpness rather than chroma, which is especially dangerous in **virtual staining** where the unstained input already supplies exact grayscale edges.

![Combined DermaMNIST and PathMNIST showcase](assets/biomedical_cfloor_showcase.png)
