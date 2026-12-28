"""Invariant and unit tests for c_floor (ported from selfcheck_metric.py + end-to-end checks)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import c_floor
from c_floor import (
    CHANNELS,
    DEFAULT_GRID,
    WARM_ANGLE,
    LuminanceFloor,
    SemanticFloor,
    all_families,
    box_blur,
    consistency_check,
    delta_components,
    delta_e,
    evaluate_families,
    evaluate_histograms,
    extract_luminance_features,
    families,
    hue_error,
    iou_matrix,
    linear_to_srgb,
    luminance_histogram,
    paint_from_boxes,
    per_image_scores,
    retone,
    srgb_to_linear,
    to_common,
    to_lab,
    vw_corr,
)


def _synthetic_images(n: int, size: int = 64, seed: int = 0) -> list[np.ndarray]:
    """Smooth, structured colour images (not white noise, which Otsu splits arbitrarily)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        im = rng.random((size, size, 3))
        im = gaussian_filter(im, sigma=(size / 10.0, size / 10.0, 0.0))
        im -= im.min()
        out.append(np.clip(im / max(float(im.max()), 1e-9), 0.0, 1.0))
    return out


# ---------------------------------------------------------------------------
# 1. Core invariants ported verbatim from selfcheck_metric.py
# ---------------------------------------------------------------------------


def test_families_and_all_families_agree():
    for im in _synthetic_images(4, size=128, seed=1):
        allf = all_families(im, squint=0.02, channels=list(CHANNELS), warm_angle=WARM_ANGLE)
        for ch in CHANNELS:
            m1, t1, g1, _ = allf[ch]
            m2, t2, g2, _ = families(im, squint=0.02, channel=ch, warm_angle=WARM_ANGLE)
            assert int((m1 != m2).sum()) == 0
            assert abs(g1 - g2) < 1e-9
            assert abs(t1 - t2) < 1e-9


def test_to_common_exact_tiling_and_tie_rule():
    for size in (224, 256):
        b = size // DEFAULT_GRID
        idx = np.arange(size * size).reshape(size, size)
        blk = idx.reshape(DEFAULT_GRID, b, DEFAULT_GRID, b)
        for i in range(DEFAULT_GRID):
            for j in range(DEFAULT_GRID):
                expected = {
                    (i * b + r) * size + (j * b + c)
                    for r in range(b)
                    for c in range(b)
                }
                assert set(blk[i, :, j, :].ravel()) == expected

    # Exact 50/50 tile stays False (no rounding up on tie).
    m = np.zeros((DEFAULT_GRID * 2, DEFAULT_GRID * 2), dtype=bool)
    m[0, :2] = True  # 2 of 4 pixels in block (0, 0)
    assert bool(to_common(m, DEFAULT_GRID)[0, 0]) is False

    # Non-divisible size raises in strict mode and succeeds with strict=False.
    non_div = np.ones((50, 50), dtype=bool)
    with pytest.raises(ValueError):
        to_common(non_div, grid_size=32, strict=True)
    pooled = to_common(non_div, grid_size=32, strict=False)
    assert pooled.shape == (32, 32) and pooled.all()


def test_iou_matrix_matches_bruteforce_and_empty_safe():
    rng = np.random.default_rng(0)
    A = rng.random((25, 128)) > 0.6
    B = rng.random((25, 128)) > 0.5
    ref = np.array([[(a & b).sum() / max((a | b).sum(), 1) for b in B] for a in A])
    assert float(np.abs(iou_matrix(A, B) - ref).max()) < 1e-6

    empty = np.zeros((2, 64), dtype=bool)
    val = float(iou_matrix(empty, empty)[0, 0])
    assert np.isfinite(val) and val == 0.0


def test_constant_mask_scores_exact_chance_on_two_way():
    rng = np.random.default_rng(0)
    const = np.tile(rng.random(DEFAULT_GRID * DEFAULT_GRID) > 0.5, (200, 1))
    truth = rng.random((200, DEFAULT_GRID * DEFAULT_GRID)) > 0.5
    tw = float(per_image_scores(iou_matrix(const, truth))["two_way"].mean())
    assert abs(tw - 0.5) < 1e-9


def test_half_credit_tie_convention_holds_null_at_chance():
    rng = np.random.default_rng(0)
    for grid in (2, 4, 32):
        cells = grid * grid
        S = iou_matrix(
            rng.random((300, cells)) > 0.5,
            rng.random((300, cells)) > 0.5,
        )
        tw = float(per_image_scores(S)["two_way"].mean())
        assert abs(tw - 0.5) < 0.025


def test_warm_axis_geometry():
    th = np.radians(WARM_ANGLE)
    align = float(np.cos(np.radians(90.0 - WARM_ANGLE)))
    assert abs(np.sin(th) - align) < 1e-12


# ---------------------------------------------------------------------------
# 2. Perceptual colour & diagnostic sanity checks
# ---------------------------------------------------------------------------


def test_linear_srgb_roundtrip_and_delta_components():
    rng = np.random.default_rng(42)
    rgb = rng.random((20, 3))
    assert float(np.abs(linear_to_srgb(srgb_to_linear(rgb)) - rgb).max()) < 1e-12

    lab_a = to_lab(rgb[:10])
    lab_b = to_lab(rgb[10:])
    dL, dC, dH = delta_components(lab_a, lab_b)
    dE76_sq = ((lab_b - lab_a) ** 2).sum(axis=-1)
    assert np.allclose(dL ** 2 + dC ** 2 + dH ** 2, dE76_sq, atol=1e-9)
    de00 = delta_e(lab_a, lab_b)
    assert np.all(np.isfinite(de00)) and np.all(de00 >= 0.0)


def test_hue_error_penalises_both_omission_and_invention():
    # Pure hallucination (grey truth -> red or blue pred) must be rotation-invariant (90 deg).
    inv_red = hue_error(np.array([[[0.0, 0.0]]]), np.array([[[40.0, 0.0]]]), min_chroma=5.0)
    inv_blue = hue_error(np.array([[[0.0, 0.0]]]), np.array([[[0.0, -40.0]]]), min_chroma=5.0)
    assert inv_red[0] == pytest.approx(90.0)
    assert inv_blue[0] == pytest.approx(90.0)

    # Pure omission (red or yellow truth -> grey pred) must also be rotation-invariant (90 deg),
    # unaffected by atan2(0, 0) == 0 deg.
    om_red = hue_error(np.array([[[40.0, 0.0]]]), np.array([[[0.0, 0.0]]]), min_chroma=5.0)
    om_yellow = hue_error(np.array([[[0.0, 40.0]]]), np.array([[[0.0, 0.0]]]), min_chroma=5.0)
    assert om_red[0] == pytest.approx(90.0)
    assert om_yellow[0] == pytest.approx(90.0)

    # Opposite hues (red vs. green) yield 180 deg.
    opp_err = hue_error(np.array([[[40.0, 0.0]]]), np.array([[[-40.0, 0.0]]]), min_chroma=5.0)
    assert opp_err[0] == pytest.approx(180.0)

    # Purely grey pair below min_chroma returns NaN (no hue to compare).
    grey = np.array([[[0.5, 0.5], [1.0, -1.0]]])
    assert np.isnan(hue_error(grey, grey, min_chroma=5.0)[0])


def test_vw_corr_matches_loop_reference():
    rng = np.random.default_rng(7)
    actual = rng.random((60, 11))
    pred = actual + 0.3 * rng.standard_normal((60, 11))
    cols = [0, 2, 4, 5, 7]
    w = actual.var(axis=0)
    rs = np.array([np.corrcoef(actual[:, j], pred[:, j])[0, 1] for j in range(11)])
    ref = float(np.nansum(rs[cols] * w[cols]) / w[cols].sum())
    assert abs(vw_corr(actual, pred, cols=cols) - ref) < 1e-10


def test_identical_vs_flipped_images_detects_spatial_loss():
    imgs = _synthetic_images(12, size=64, seed=3)
    flipped = [im[:, ::-1, :] for im in imgs]

    # Identical predictions score 1.0 on IoU and two-way.
    rep_id = evaluate_families(imgs, imgs, grid_size=16, n_boot=100)
    for ch in CHANNELS:
        assert rep_id["channels"][ch]["model"]["matched_iou_mean"] == pytest.approx(1.0)
        assert rep_id["channels"][ch]["model"]["two_way"] == pytest.approx(1.0)

    # Horizontally flipped images have identical histograms but much lower spatial two-way.
    h_gt = np.stack([luminance_histogram(im) for im in imgs])
    h_fl = np.stack([luminance_histogram(im) for im in flipped])
    hist_rep = evaluate_histograms(h_gt, h_fl)
    assert hist_rep["model_vw_corr"] == pytest.approx(1.0)

    rep_fl = evaluate_families(imgs, flipped, grid_size=16, n_boot=100)
    assert rep_fl["channels"]["L"]["model"]["two_way"] < 0.85


# ---------------------------------------------------------------------------
# 3. SemanticFloor, cache parameter stamping, and consistency check
# ---------------------------------------------------------------------------


def test_semantic_floor_fit_predict_save_load_and_stamp_guard(tmp_path):
    imgs = _synthetic_images(30, size=64, seed=10)
    rng = np.random.default_rng(10)
    X = rng.standard_normal((30, 8))

    floor = SemanticFloor(channels=["L", "warm"], grid_size=16, squint=0.02).fit(
        X[:20], images=imgs[:20]
    )
    masks = floor.predict_masks(X[20:])
    assert masks["L"].shape == (10, 256) and masks["L"].dtype == bool
    assert masks["warm"].shape == (10, 256) and masks["warm"].dtype == bool

    cache_path = tmp_path / "floor_cache.npz"
    floor.save(cache_path)
    loaded = SemanticFloor.load(
        cache_path,
        expected_squint=0.02,
        expected_grid_size=16,
        expected_warm_angle=WARM_ANGLE,
        expected_channels=["L", "warm"],
    )
    loaded_masks = loaded.predict_masks(X[20:])
    assert np.array_equal(masks["L"], loaded_masks["L"])
    assert np.array_equal(masks["warm"], loaded_masks["warm"])

    # Mismatched squint or grid must fail loudly instead of silently reusing cache.
    with pytest.raises(ValueError):
        SemanticFloor.load(cache_path, expected_squint=0.05)
    with pytest.raises(ValueError):
        SemanticFloor.load(cache_path, expected_grid_size=32)

    # Full ladder evaluation with floor + mean_mask runs cleanly.
    report = evaluate_families(
        imgs[20:],
        imgs[20:],
        floor_masks=masks,
        mean_masks=floor.mean_masks_,
        channels=["L", "warm"],
        grid_size=16,
        n_boot=200,
    )
    assert "floor" in report["channels"]["L"]
    assert "mean_mask" in report["channels"]["L"]
    assert report["channels"]["L"]["mean_mask"]["two_way"] == pytest.approx(0.5)
    assert report["channels"]["L"]["advantage_over_floor"]["two_way"]["diff"] > 0.0


def test_consistency_check_passes_on_smooth_images():
    imgs = _synthetic_images(10, size=64, seed=5)
    res = consistency_check(imgs, squint=0.02, channels=["L", "a", "b"], grid_size=16, n=10)
    assert res["passes"] is True
    assert res["worst"] > 0.85


# ---------------------------------------------------------------------------
# 4. Controls, box painting, and optional matplotlib visualization
# ---------------------------------------------------------------------------


def test_controls_and_box_painter():
    im = _synthetic_images(1, size=64, seed=9)[0]
    blurred = box_blur(im, 5)
    assert blurred.shape == im.shape and blurred.min() >= 0.0 and blurred.max() <= 1.0
    with pytest.raises(ValueError):
        box_blur(im, 4)

    g = retone(im, gain=1.1, offset=0.02, mode="gain")
    a = retone(im, gain=1.1, offset=0.02, mode="affine")
    assert g.shape == im.shape and a.shape == im.shape

    # Small box must sit on top of larger box.
    boxes = [
        {"category": "big", "bbox_xywh": [0, 0, 32, 32]},
        {"category": "small", "bbox_xywh": [10, 10, 8, 8]},
    ]
    cat_rgb = {"big": np.array([1.0, 0.0, 0.0]), "small": np.array([0.0, 0.0, 1.0])}
    canvas = paint_from_boxes(boxes, cat_rgb, np.array([0.5, 0.5, 0.5]), size=32)
    assert np.allclose(canvas[14, 14], [0.0, 0.0, 1.0])
    assert np.allclose(canvas[2, 2], [1.0, 0.0, 0.0])


def test_viz_plot_family_comparison(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from c_floor.viz import plot_family_comparison

    imgs = _synthetic_images(2, size=64, seed=11)
    out_png = tmp_path / "diag.png"
    fig = plot_family_comparison(
        imgs, ["original", "recon"], grid_size=16, save_path=out_png
    )
    assert out_png.exists() and out_png.stat().st_size > 0
    matplotlib.pyplot.close(fig)


# ---------------------------------------------------------------------------
# 5. LuminanceFloor (grayscale-to-colour structural floor) invariants
# ---------------------------------------------------------------------------


def test_luminance_floor_ignores_test_chroma_and_roundtrips(tmp_path):
    from skimage.color import lab2rgb

    imgs = _synthetic_images(28, size=64, seed=21)
    train_imgs, test_imgs = imgs[:20], imgs[20:]

    lf = LuminanceFloor(grid_size=8, squint=0.02, seed=0).fit(train_imgs)
    pred_orig = lf.predict_lab_grid(test_imgs)
    assert pred_orig.shape == (8, 8, 8, 3)

    # Destroy test chroma completely while preserving exact L* -> predictions must be identical.
    grey_same_L = []
    for im in test_imgs:
        lab = to_lab(im)
        lab_grey = np.zeros_like(lab)
        lab_grey[..., 0] = lab[..., 0]
        grey_same_L.append(np.clip(lab2rgb(lab_grey), 0.0, 1.0))

    pred_grey = lf.predict_lab_grid(grey_same_L)
    # Small numerical tolerance solely from lab2rgb -> rgb2lab sRGB gamut clipping on L*.
    assert float(np.abs(pred_orig[..., 1:] - pred_grey[..., 1:]).max()) < 1e-2

    masks, gaps = lf.predict_masks_and_gaps(test_imgs)
    for ch in CHANNELS:
        assert masks[ch].shape == (8, 64) and masks[ch].dtype == bool
        assert gaps[ch].shape == (8,) and np.all(np.isfinite(gaps[ch]))

    rgb_grid = lf.predict_rgb_grid(test_imgs)
    assert rgb_grid.shape == (8, 8, 8, 3) and rgb_grid.min() >= 0.0 and rgb_grid.max() <= 1.0

    # Save / load round-trip + parameter stamp guard.
    cache_path = tmp_path / "lum_floor.npz"
    lf.save(cache_path)
    loaded = LuminanceFloor.load(cache_path, expected_squint=0.02, expected_grid_size=8)
    assert np.allclose(pred_orig, loaded.predict_lab_grid(test_imgs))
    with pytest.raises(ValueError):
        LuminanceFloor.load(cache_path, expected_grid_size=16)


# ---------------------------------------------------------------------------
# 6. 11-way colour histogram & SemanticFloor palette mode (NSD-style)
# ---------------------------------------------------------------------------


def test_color_histogram_partition_and_semantic_palette_floor(tmp_path):
    from c_floor import CHROMATIC_COLS, COLOR_NAMES, color_histogram, evaluate_histograms

    # Solid primary / achromatic patches classify cleanly and sum to 1.0.
    pure_red = np.zeros((16, 16, 3), dtype=np.float64)
    pure_red[..., 0] = 0.9
    h_red = color_histogram(pure_red)
    assert h_red.shape == (11,) and np.isclose(h_red.sum(), 1.0)
    assert h_red[COLOR_NAMES.index("red")] == pytest.approx(1.0)

    pure_green = np.zeros((16, 16, 3), dtype=np.float64)
    pure_green[..., 1] = 0.8
    assert color_histogram(pure_green)[COLOR_NAMES.index("green")] == pytest.approx(1.0)

    pure_black = np.full((16, 16, 3), 0.05, dtype=np.float64)
    assert color_histogram(pure_black)[COLOR_NAMES.index("black")] == pytest.approx(1.0)

    # Synthetic 3-class dataset where class label strongly determines image palette.
    rng = np.random.default_rng(7)
    palette_rgb = [
        np.array([0.85, 0.25, 0.55]),  # pink/magenta
        np.array([0.20, 0.72, 0.25]),  # green
        np.array([0.15, 0.35, 0.85]),  # blue
    ]
    n = 36
    labels = np.arange(n) % 3
    X = np.eye(3)[labels]
    imgs = []
    for y in labels:
        noise = rng.normal(0.0, 0.03, size=(32, 32, 3))
        imgs.append(np.clip(palette_rgb[y][None, None, :] + noise, 0.0, 1.0))

    sf = SemanticFloor(channels=["a"], grid_size=8, squint=0.02, seed=0).fit(
        X[:24], images=imgs[:24]
    )
    pred_raw = sf.predict_histograms(X[24:])
    pred_norm = sf.predict_histograms(X[24:], normalize=True)
    assert pred_raw.shape == (12, 11)
    assert np.all(pred_norm >= 0.0) and np.allclose(pred_norm.sum(axis=1), 1.0)

    gt_hists = np.stack([color_histogram(im) for im in imgs[24:]])
    rep = evaluate_histograms(gt_hists, gt_hists, floor_hists=pred_raw, cols=CHROMATIC_COLS, n_boot=100)
    assert rep["floor_vw_corr"] > 0.9

    # Save / load preserves histogram weights cleanly.
    p = tmp_path / "sem_hist.npz"
    sf.save(p)
    sf2 = SemanticFloor.load(p, expected_grid_size=8, expected_channels=["a"])
    assert np.allclose(pred_raw, sf2.predict_histograms(X[24:]))


def test_top1_and_two_way_on_tied_similarity_matrices():
    from c_floor import per_image_scores, retrieval_scores

    # Entirely tied N x N similarity matrix must score chance: top1 = 1/N, two_way = 0.5.
    n = 10
    tied_mat = np.full((n, n), 0.42, dtype=np.float64)
    top1, tw = retrieval_scores(tied_mat)
    assert tw == pytest.approx(0.5)
    assert top1 == pytest.approx(1.0 / n)

    # Partial tie at the top (row 0 tied with 1 distractor -> 0.5 top-1 credit;
    # row 1 uniquely highest -> 1.0; row 2 strictly beaten -> 0.0).
    partial = np.array([
        [0.8, 0.8, 0.2],
        [0.1, 0.9, 0.3],
        [0.9, 0.5, 0.4],
    ], dtype=np.float64)
    pi = per_image_scores(partial)
    assert np.allclose(pi["top1"], [0.5, 1.0, 0.0])


# ---------------------------------------------------------------------------
# 7. v0.3 upgrades: dual-form 5-fold ridge, R² calibration guard, min_gap
# ---------------------------------------------------------------------------


def test_dual_and_primal_ridge_match_and_guard_low_r2():
    from c_floor import apply_ridge, fit_ridge
    from c_floor.floor import _fit_ridge_all_alphas

    rng = np.random.default_rng(42)
    # High-dimensional p > n exactness check against direct primal solve
    n, p, m = 30, 80, 4
    X = rng.standard_normal((n, p))
    Y = rng.standard_normal((n, m))
    alpha = 10.0
    W_dual = _fit_ridge_all_alphas(X, Y, [alpha])[alpha]
    W_primal = np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ Y)
    assert np.allclose(W_dual, W_primal, atol=1e-10)

    # Pure-noise target -> out-of-fold R² <= 0 -> calibration guard keeps scale == 1.0
    fit_noise = fit_ridge(X, Y, cv=5, calibrate_variance=True, seed=0)
    assert fit_noise["held_out_r2"] < 0.05
    assert fit_noise["variance_calibrated"] is False
    assert np.allclose(fit_noise["scale"], 1.0)

    # Strong linear signal (well-posed n > p) -> out-of-fold R² high -> calibration activates cleanly
    X_sig = rng.standard_normal((40, 6))
    W_true = rng.standard_normal((6, m))
    Y_sig = X_sig @ W_true + 0.1 * rng.standard_normal((40, m))
    fit_sig = fit_ridge(X_sig, Y_sig, cv=5, calibrate_variance=True, seed=0)
    assert fit_sig["held_out_r2"] > 0.9
    assert fit_sig["variance_calibrated"] is True
    pred = apply_ridge(fit_sig, X_sig)
    assert pred.shape == Y_sig.shape


def test_evaluate_families_min_gap_excludes_flat_images():
    imgs = _synthetic_images(8, size=64, seed=3)
    # Replace the first 3 images with completely flat neutral grey (zero chroma gap)
    flat_grey = np.full((64, 64, 3), 0.5, dtype=np.float64)
    mixed = [flat_grey, flat_grey, flat_grey] + imgs[3:]

    rep = evaluate_families(
        mixed,
        mixed,
        channels=["a", "L"],
        grid_size=16,
        min_gap={"a": 5.0},
        n_boot=100,
        seed=0,
    )
    assert rep["channels"]["a"]["n_excluded_low_gap"] == 3
    assert rep["channels"]["a"]["n_evaluated"] == 5
    assert rep["channels"]["a"]["model"]["two_way"] == pytest.approx(1.0)
    assert "gt_gap_p10" in rep["channels"]["a"]
    # L had no min_gap entry in the dict, so all 8 images stay evaluated
    assert rep["channels"]["L"]["n_evaluated"] == 8


def test_luminance_floor_paired_unstained_target_images():
    imgs = _synthetic_images(20, size=64, seed=5)
    # Build 2-D single-channel grayscale inputs paired with RGB stained targets
    unstained_2d = [
        (0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2])
        for im in imgs
    ]
    lf = LuminanceFloor(grid_size=8, squint=0.02, cv=3, seed=0).fit(
        unstained_2d[:14], target_images=imgs[:14]
    )
    pred = lf.predict_lab_grid(unstained_2d[14:])
    assert pred.shape == (6, 8, 8, 3) and np.all(np.isfinite(pred))
    with pytest.raises(ValueError):
        LuminanceFloor(grid_size=8, cv=2).fit(unstained_2d[:10], target_images=imgs[:8])


def test_lab_to_rgb_and_tint_controls():
    imgs_list = _synthetic_images(6, size=32, seed=11)
    imgs = np.stack(imgs_list, axis=0)
    # Round-trip accuracy on float sRGB
    im0 = imgs[0]
    rt = c_floor.lab_to_rgb(c_floor.to_lab(im0))
    assert rt.shape == im0.shape and rt.dtype == np.float64
    assert float(np.max(np.abs(rt - im0))) < 1e-5

    # Exact-L* grayscale: a* = b* = 0, L* preserved, single & batch match
    gr0 = c_floor.grayscale(im0)
    gr_batch = c_floor.grayscale(imgs)
    assert gr0.shape == im0.shape and gr_batch.shape == imgs.shape
    assert np.allclose(gr0, gr_batch[0])
    lab_orig = c_floor.to_lab(im0)
    lab_gr = c_floor.to_lab(gr0)
    assert float(np.max(np.abs(lab_gr[..., 0] - lab_orig[..., 0]))) < 1e-3
    assert float(np.max(np.abs(lab_gr[..., 1:3]))) < 1e-3

    # fit_mean_tint strictly on train images (accepts 4D array or list)
    ma_arr, mb_arr = c_floor.fit_mean_tint(imgs[:4])
    ma_lst, mb_lst = c_floor.fit_mean_tint(imgs_list[:4])
    assert ma_arr == pytest.approx(ma_lst) and mb_arr == pytest.approx(mb_lst)
    with pytest.raises(ValueError):
        c_floor.fit_mean_tint([])

    # mean_tint preserves L* on interior pixels and applies uniform (mean_a, mean_b)
    mid_patch = np.full((16, 16, 3), 0.55, dtype=np.float64)
    mt_mid = c_floor.mean_tint(mid_patch, 18.0, -10.0)
    lab_mt_mid = c_floor.to_lab(mt_mid)
    assert float(np.max(np.abs(lab_mt_mid[..., 0] - c_floor.to_lab(mid_patch)[..., 0]))) < 1e-3
    assert float(np.mean(lab_mt_mid[..., 1])) == pytest.approx(18.0, abs=1e-2)
    assert float(np.mean(lab_mt_mid[..., 2])) == pytest.approx(-10.0, abs=1e-2)
    assert float(np.max(np.std(lab_mt_mid[..., 1:3], axis=(0, 1)))) < 1e-4

    # Batch mean_tint matches single-image mean_tint and uint8 input
    mt_batch = c_floor.mean_tint(imgs[4:], ma_arr, mb_arr)
    mt_single_u8 = c_floor.mean_tint((imgs[4] * 255).round().astype(np.uint8), ma_arr, mb_arr)
    assert mt_batch.shape == (2, 32, 32, 3)
    assert float(np.max(np.abs(mt_batch[0] - mt_single_u8))) < 0.01

    # Near-white pixels (L* ~ 98) under H&E pink exceed the sRGB gamut and lose
    # a small amount of both L* and realised chroma, whereas grayscale stays exact.
    bright = np.full((8, 8, 3), 0.98, dtype=np.float64)
    lab_bright = c_floor.to_lab(bright)
    mt_bright = c_floor.mean_tint(bright, 18.0, -10.0)
    lab_mt_bright = c_floor.to_lab(mt_bright)
    dL_bright = float(np.mean(lab_mt_bright[..., 0] - lab_bright[..., 0]))
    c_target = float(np.hypot(18.0, -10.0))
    c_real = float(np.mean(np.hypot(lab_mt_bright[..., 1], lab_mt_bright[..., 2])))
    assert -5.0 < dL_bright < -0.5
    assert c_real < c_target - 2.0
    gr_bright = c_floor.grayscale(bright)
    assert float(np.max(np.abs(c_floor.to_lab(gr_bright)[..., 0] - lab_bright[..., 0]))) < 1e-3





