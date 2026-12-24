"""High-level evaluation pipelines for spatial family masks and colour histograms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .color import CHANNELS, WARM_ANGLE
from .families import (
    DEFAULT_GRID,
    DEFAULT_SQUINT,
    all_families,
    centroid,
    otsu_mask,
    to_common,
)
from .metrics import boot_diff, boot_mean_diff, corr_columns, iou_matrix, per_image_scores, vw_corr


def extract_family_masks(
    images: Sequence[np.ndarray],
    squint: float = DEFAULT_SQUINT,
    channels: Sequence[str] | None = None,
    grid_size: int = DEFAULT_GRID,
    warm_angle: float = WARM_ANGLE,
    strict: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Extract ``(N, grid_size**2)`` family masks and diagnostics for a batch of images."""
    ch_list = list(CHANNELS) if channels is None else list(channels)
    n = len(images)
    cells = grid_size * grid_size
    masks = {ch: np.zeros((n, cells), dtype=bool) for ch in ch_list}
    gaps = {ch: np.zeros(n, dtype=np.float64) for ch in ch_list}
    fractions = {ch: np.zeros(n, dtype=np.float64) for ch in ch_list}
    centroids = {ch: np.zeros((n, 2), dtype=np.float64) for ch in ch_list}

    for i, im in enumerate(images):
        fam = all_families(im, squint=squint, channels=ch_list, warm_angle=warm_angle)
        for ch in ch_list:
            m_full, _, gap, _ = fam[ch]
            masks[ch][i] = to_common(m_full, grid_size=grid_size, strict=strict).ravel()
            gaps[ch][i] = gap
            fractions[ch][i] = float(m_full.mean())
            centroids[ch][i] = centroid(m_full)

    return {
        "masks": masks,
        "gaps": gaps,
        "fractions": fractions,
        "centroids": centroids,
    }


def evaluate_families(
    gt_images: Sequence[np.ndarray],
    pred_images: Sequence[np.ndarray],
    *,
    floor_masks: Mapping[str, np.ndarray] | None = None,
    mean_masks: Mapping[str, np.ndarray] | None = None,
    squint: float = DEFAULT_SQUINT,
    channels: Sequence[str] | None = None,
    grid_size: int = DEFAULT_GRID,
    warm_angle: float = WARM_ANGLE,
    min_gap: float | Mapping[str, float] | None = None,
    strict: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate predicted images against ground truth across the five CIELAB axes.

    Builds the reference ladder per channel:
    ``mismatched`` -> ``mean_mask`` (optional blandness check) -> ``floor``
    (optional semantic floor) -> ``model``, with image-level bootstrap CIs on
    ``model - floor`` for both matched IoU and rank-based two-way identification.

    Pass ``min_gap`` (a scalar threshold or per-channel dict) to exclude images
    whose ground-truth Otsu split ``gap`` is below the threshold on that channel
    (useful on unimodal or low-saturation tiles where Otsu forces a noisy split).
    """
    if len(gt_images) != len(pred_images):
        raise ValueError(
            f"gt_images ({len(gt_images)}) and pred_images ({len(pred_images)}) must have equal length"
        )
    ch_list = list(CHANNELS) if channels is None else list(channels)
    n = len(gt_images)

    gt = extract_family_masks(
        gt_images,
        squint=squint,
        channels=ch_list,
        grid_size=grid_size,
        warm_angle=warm_angle,
        strict=strict,
    )
    pred = extract_family_masks(
        pred_images,
        squint=squint,
        channels=ch_list,
        grid_size=grid_size,
        warm_angle=warm_angle,
        strict=strict,
    )

    per_channel: dict[str, dict[str, Any]] = {}
    for ch in ch_list:
        gt_gaps = gt["gaps"][ch]
        if min_gap is None:
            keep = np.ones(n, dtype=bool)
        elif isinstance(min_gap, Mapping):
            keep = gt_gaps >= float(min_gap[ch]) if ch in min_gap else np.ones(n, dtype=bool)
        else:
            keep = gt_gaps >= float(min_gap)

        n_keep = int(keep.sum())
        if n_keep < 2:
            raise ValueError(
                f"channel {ch!r}: only {n_keep} of {n} images pass min_gap={min_gap!r} (need >= 2)"
            )

        gt_m = gt["masks"][ch][keep]
        pr_m = pred["masks"][ch][keep]
        S_model = iou_matrix(pr_m, gt_m)
        pi_model = per_image_scores(S_model)
        shift = np.hypot(*(pred["centroids"][ch][keep] - gt["centroids"][ch][keep]).T)
        degen_gt = int(((gt["fractions"][ch][keep] < 0.01) | (gt["fractions"][ch][keep] > 0.99)).sum())

        ch_res: dict[str, Any] = {
            "model": {
                "matched_iou_mean": float(pi_model["matched"].mean()),
                "matched_iou_median": float(np.median(pi_model["matched"])),
                "mismatched_iou_mean": float(pi_model["mismatch"].mean()),
                "mismatched_iou_median": float(np.median(pi_model["mismatch"])),
                "two_way": float(pi_model["two_way"].mean()),
                "top1": float(pi_model["top1"].mean()),
                "centroid_shift_median": float(np.median(shift)),
            },
            "n_evaluated": n_keep,
            "n_excluded_low_gap": int(n - n_keep),
            "gt_gap_median": float(np.median(gt_gaps)),
            "gt_gap_p10": float(np.percentile(gt_gaps, 10)),
            "gt_degenerate_count": degen_gt,
            "per_image": {
                "model_matched": pi_model["matched"],
                "model_mismatch": pi_model["mismatch"],
                "model_two_way": pi_model["two_way"],
                "centroid_shift": shift,
                "gt_gap": gt_gaps[keep],
            },
        }
        if ch == "L":
            ch_res["gt_flat_lit_count"] = int((gt_gaps < 15.0).sum())

        if mean_masks is not None and ch in mean_masks:
            mm = np.asarray(mean_masks[ch])
            mm_bin = mm.astype(bool) if mm.dtype == bool else otsu_mask(mm)
            const_batch = np.tile(mm_bin.ravel(), (n_keep, 1))
            pi_mean = per_image_scores(iou_matrix(const_batch, gt_m))
            ch_res["mean_mask"] = {
                "matched_iou_mean": float(pi_mean["matched"].mean()),
                "two_way": float(pi_mean["two_way"].mean()),
            }

        if floor_masks is not None and ch in floor_masks:
            fm = np.asarray(floor_masks[ch], dtype=bool).reshape(n, -1)[keep]
            pi_floor = per_image_scores(iou_matrix(fm, gt_m))
            ch_res["floor"] = {
                "matched_iou_mean": float(pi_floor["matched"].mean()),
                "matched_iou_median": float(np.median(pi_floor["matched"])),
                "two_way": float(pi_floor["two_way"].mean()),
                "top1": float(pi_floor["top1"].mean()),
            }
            ch_res["advantage_over_floor"] = {
                "matched_iou": boot_mean_diff(
                    pi_model["matched"], pi_floor["matched"], n_boot=n_boot, seed=seed
                ),
                "two_way": boot_mean_diff(
                    pi_model["two_way"], pi_floor["two_way"], n_boot=n_boot, seed=seed
                ),
            }
            ch_res["per_image"]["floor_matched"] = pi_floor["matched"]
            ch_res["per_image"]["floor_two_way"] = pi_floor["two_way"]

        per_channel[ch] = ch_res

    return {
        "n_images": int(n),
        "squint": float(squint),
        "grid_size": int(grid_size),
        "warm_angle": float(warm_angle),
        "channels": per_channel,
    }


def evaluate_histograms(
    gt_hists: np.ndarray,
    pred_hists: np.ndarray,
    *,
    floor_hists: np.ndarray | None = None,
    cols: Sequence[int] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate colour/luminance histograms via variance-weighted across-image correlation."""
    A = np.asarray(gt_hists, dtype=np.float64)
    P = np.asarray(pred_hists, dtype=np.float64)
    res: dict[str, Any] = {
        "model_vw_corr": vw_corr(A, P, cols=cols),
        "model_per_bin_r": corr_columns(A, P),
    }
    if floor_hists is not None:
        F = np.asarray(floor_hists, dtype=np.float64)
        res["floor_vw_corr"] = vw_corr(A, F, cols=cols)
        res["floor_per_bin_r"] = corr_columns(A, F)
        res["advantage_over_floor"] = boot_diff(
            A, P, F, n_boot=n_boot, cols=cols, seed=seed
        )
    return res
