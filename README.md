# c_floor

**Chromatic & Spatial Color-Fidelity Evaluation Against a Semantic Floor.**

`c_floor` benchmarks whether generative, reconstruction, or vision models recover *actual* chromatic information and spatial color layout rather than hallucinating semantically expected colors.

## Core Idea
1. **Semantic Floor (Confound Control):** Fit annotation-only baselines on training data (predicting color/luminance histograms and coarse spatial maps purely from object/scene annotations, without seeing test pixels).
2. **Coarse Spatial CIELAB Sketching Maps:** Convert images to CIELAB (`L*`, `a*`, `b*`), apply Gaussian smoothing, downsample to a coarse grid (default `32×32`), and evaluate spatial lightness vs. chromatic masks (`IoU`, `Dice`, two-way identification) alongside chromatic/luminance histogram correlations and perceptual color error.

## Status
Work in progress (`v0.1` extraction from `color-real-or-inferred` / NSD MindEye2 analysis).
