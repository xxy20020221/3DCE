from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
from PIL import Image


DEFAULT_SEGMENTATION_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "interaction": (80, 40, 20),
    "bowl": (130, 160, 200),
    "flower": (180, 24, 124),
    "background": (255, 255, 255),
}


def load_segmentation_labels(
    image_path: str | Path,
    palette: Mapping[str, Tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    palette = dict(DEFAULT_SEGMENTATION_PALETTE if palette is None else palette)
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.int16)
    color_names = list(palette.keys())
    color_values = np.asarray([palette[name] for name in color_names], dtype=np.int16)

    distances = np.abs(image[:, :, None, :] - color_values[None, None, :, :]).sum(axis=-1)
    label_indices = distances.argmin(axis=-1).astype(np.int64)

    name_to_index = {name: idx for idx, name in enumerate(color_names)}
    index_to_name = {idx: name for name, idx in name_to_index.items()}
    return label_indices, name_to_index, index_to_name


def project_world_points_to_pixels(
    points: np.ndarray,
    world_bounds: np.ndarray,
    image_size: Tuple[int, int],
    *,
    axes: Tuple[int, int] = (0, 1),
) -> np.ndarray:
    mins = world_bounds[0, list(axes)]
    maxs = world_bounds[1, list(axes)]
    spans = np.maximum(maxs - mins, 1e-8)

    normalized = (points[:, list(axes)] - mins[None]) / spans[None]
    width, height = image_size
    pixel_x = np.clip(np.round(normalized[:, 0] * (width - 1)), 0, width - 1)
    pixel_y = np.clip(np.round((1.0 - normalized[:, 1]) * (height - 1)), 0, height - 1)
    return np.stack([pixel_x, pixel_y], axis=-1).astype(np.int64)


def backproject_segmentation_to_points(
    points: np.ndarray,
    seg_labels: np.ndarray,
    world_bounds: np.ndarray,
    *,
    label_names: Mapping[str, int],
    axes: Tuple[int, int] = (0, 1),
) -> Dict[str, np.ndarray]:
    pixels = project_world_points_to_pixels(points, world_bounds, (seg_labels.shape[1], seg_labels.shape[0]), axes=axes)
    sampled = seg_labels[pixels[:, 1], pixels[:, 0]]
    return {
        name: sampled == idx
        for name, idx in label_names.items()
    }
