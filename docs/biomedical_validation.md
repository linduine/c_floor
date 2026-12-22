# Biomedical Validation & Design Notes (`DermaMNIST` / HAM10000)

*Recorded December 22, 2026 — first non-NSD validation of `c_floor` on clinical dermoscopy.*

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
     2. Add a **Luminance-Conditioned / Grayscale-to-Colour Structural Floor** alongside the label-only `SemanticFloor` for medical imaging domains where grayscale anatomy strongly predicts where pigment lives: a model should have to beat *what can be inferred from grayscale structure alone* on $\Delta E_{00}$, `hue_error`, and chromatic `gap`!
