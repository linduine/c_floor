"""Diagnostic plotting utilities (requires optional ``matplotlib`` dependency)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from .color import CHANNELS, WARM_ANGLE, as_float_rgb
from .families import (
    DEFAULT_GRID,
    DEFAULT_SQUINT,
    all_families,
    centroid,
    to_common,
    two_colour,
)


def plot_family_comparison(
    images: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    squint: float = DEFAULT_SQUINT,
    channels: Sequence[str] | None = None,
    warm_angle: float = WARM_ANGLE,
    grid_size: int = DEFAULT_GRID,
    strict: bool = True,
    save_path: str | os.PathLike[str] | None = None,
):
    """Render a multi-row diagnostic figure: RGB image + five CIELAB family splits.

    Row 0 is treated as the ground-truth reference; subsequent rows display
    matched IoU against row 0 on each axis alongside centroid crosshairs.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_family_comparison requires matplotlib. Install with: pip install 'c-floor[viz]'"
        ) from exc

    if len(images) != len(labels) or len(images) == 0:
        raise ValueError("images and labels must be non-empty sequences of equal length")

    ch_list = list(CHANNELS) if channels is None else list(channels)
    n_rows = len(images)
    n_cols = len(ch_list) + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.5 * n_rows))
    axes = np.atleast_2d(axes)

    ref_small: dict[str, np.ndarray] = {}
    for r, (img_raw, label) in enumerate(zip(images, labels)):
        img = as_float_rgb(img_raw)
        fam = all_families(img, squint=squint, channels=ch_list, warm_angle=warm_angle)

        ax0 = axes[r, 0]
        ax0.imshow(img)
        ax0.set_ylabel(label, fontsize=9)
        ax0.set_xticks([])
        ax0.set_yticks([])
        if r == 0:
            ax0.set_title("image", fontsize=9)

        for c, ch in enumerate(ch_list, start=1):
            mask, _, gap, _ = fam[ch]
            small = to_common(mask, grid_size=grid_size, strict=strict)
            cx, cy = centroid(mask)
            if r == 0:
                ref_small[ch] = small
                title = f"{ch} ({CHANNELS[ch]})\ngap={gap:.1f}"
            else:
                inter = int((ref_small[ch] & small).sum())
                union = int((ref_small[ch] | small).sum())
                iou = inter / max(union, 1)
                title = f"IoU={iou:.2f}  gap={gap:.1f}"

            ax = axes[r, c]
            ax.imshow(two_colour(img, mask, channel=ch, warm_angle=warm_angle))
            x_px = cx * max(mask.shape[1] - 1, 1)
            y_px = cy * max(mask.shape[0] - 1, 1)
            ax.plot(x_px, y_px, "+", color="white", ms=11, mew=2.0)
            ax.plot(x_px, y_px, "+", color="black", ms=8, mew=1.0)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    if save_path is not None:
        parent = os.path.dirname(os.fspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=160)
    return fig
