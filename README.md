# c_floor

**Chromatic and spatial color-fidelity evaluation against a semantic floor.**

Standard image-reconstruction metrics (SSIM, PixCorr, CLIP, luminance) reward plausible scene structure and semantics while hiding chromatic hallucination — models guessing semantically expected colours rather than recovering actual colour and its spatial placement.

`c_floor` implements the **SQUINT / semantic-floor** evaluation framework extracted from `color-real-or-inferred`:

1. **Coarse CIELAB Family Decomposition:** Smooth each image in CIELAB (`reflect` padding) and split by Otsu's threshold across five perceptual axes — `L` (shadow/light), `warm` (cool/warm at 75.4°), `b` (blue/yellow), `a` (green/red), and `chroma` (neutral/colourful) — reduced to a common coarse grid (`32×32`) by exact zero-interpolation block majority voting.
2. **Blandness-Proof Retrieval (`two_way`):** Pairwise IoU matrices scored with rank-based two-way identification using the Mann–Whitney half-credit tie convention (`beats + 0.5 * tied`), holding any constant/average mask at exactly `0.500`.
3. **Semantic Floor (`SemanticFloor`):** Variance-calibrated, held-out cross-validated multi-output ridge regression from annotations alone (without seeing test pixels) onto coarse spatial family masks, with parameter-stamped caching and an automatic `'threshold then vote'` vs. `'average then threshold'` consistency check.
4. **Falsification Controls:** Separable `box_blur`, saturation-preserving and affine `retone`, `hue_error` (penalising both omission and invention), and image-level bootstrap confidence intervals.

## Installation

```bash
pip install -e ".[viz,dev]"
```

## Quick Start

```python
import numpy as np
import c_floor

# gt_images, pred_images: lists or arrays of (H, W, 3) sRGB images in [0, 1] or [0, 255]
# X_train, X_test: annotation feature matrices (e.g., category presences + box maps)
floor = c_floor.SemanticFloor(grid_size=32, squint=0.02).fit(X_train, images=train_images)
floor_masks = floor.predict_masks(X_test)

report = c_floor.evaluate_families(
    gt_images,
    pred_images,
    floor_masks=floor_masks,
    mean_masks=floor.mean_masks_,
    n_boot=2000,
)

for ch, stats in report["channels"].items():
    adv = stats["advantage_over_floor"]["two_way"]
    print(f"{ch:6s}  model 2-way={stats['model']['two_way']:.3f}  "
          f"floor={stats['floor']['two_way']:.3f}  "
          f"diff={adv['diff']:+.3f} [{adv['ci_low']:+.3f}, {adv['ci_high']:+.3f}]")
```

## Running Tests

```bash
pytest
```

## Biomedical Validation (`DermaMNIST` / HAM10000)

See [docs/biomedical_validation.md](docs/biomedical_validation.md) for controlled and real-model (`TAESD`, `DermaConvAE`, `Gray2ColorUNet`) benchmarks on clinical dermoscopy, including a key `v0.2` design lesson: in medical domains where grayscale anatomy already locates the lesion blob, binary Otsu masks should be paired with `gap`, $\Delta E_{00}$, `hue_error`, and a **grayscale-to-colour structural floor** so models must beat colour inferred from grayscale morphology alone.

## License

MIT — see [LICENSE](LICENSE).
