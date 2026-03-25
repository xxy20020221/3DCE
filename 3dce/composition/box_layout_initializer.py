from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import trimesh


@dataclass(frozen=True)
class AxisAlignedBox3D:
    name: str
    min_corner: np.ndarray
    max_corner: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return (self.min_corner + self.max_corner) / 2.0

    @property
    def extents(self) -> np.ndarray:
        return self.max_corner - self.min_corner

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "min_corner": self.min_corner.tolist(),
            "max_corner": self.max_corner.tolist(),
            "center": self.center.tolist(),
            "extents": self.extents.tolist(),
        }


@dataclass(frozen=True)
class LayoutPrior:
    pot_body: AxisAlignedBox3D
    interaction: AxisAlignedBox3D
    plant: AxisAlignedBox3D
    source_path: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_path": self.source_path,
            "pot_body": self.pot_body.to_dict(),
            "interaction": self.interaction.to_dict(),
            "plant": self.plant.to_dict(),
        }


def _world_bounds_for_geometry(scene: trimesh.Scene, geometry_name: str) -> np.ndarray:
    matching_nodes = [
        node_name
        for node_name in scene.graph.nodes_geometry
        if scene.graph.get(node_name)[1] == geometry_name
    ]
    if not matching_nodes:
        raise KeyError(f"Could not find node for geometry '{geometry_name}'.")

    transform, _ = scene.graph.get(matching_nodes[0])
    mesh = scene.geometry[geometry_name].copy()
    mesh.apply_transform(transform)
    return mesh.bounds


def _make_box(scene: trimesh.Scene, geometry_name: str, alias: str) -> AxisAlignedBox3D:
    bounds = _world_bounds_for_geometry(scene, geometry_name)
    return AxisAlignedBox3D(
        name=alias,
        min_corner=np.asarray(bounds[0], dtype=np.float64),
        max_corner=np.asarray(bounds[1], dtype=np.float64),
    )


def load_layout_prior(
    box_scene_path: str | Path,
    *,
    geometry_mapping: Dict[str, str] | None = None,
) -> LayoutPrior:
    mapping = geometry_mapping or {
        "pot_body": "geometry_0",
        "interaction": "geometry_1",
        "plant": "geometry_2",
    }

    scene = trimesh.load(str(box_scene_path), force="scene")
    if not isinstance(scene, trimesh.Scene):
        raise TypeError(f"Expected a trimesh.Scene from {box_scene_path}, got {type(scene)!r}.")

    return LayoutPrior(
        pot_body=_make_box(scene, mapping["pot_body"], "pot_body"),
        interaction=_make_box(scene, mapping["interaction"], "interaction"),
        plant=_make_box(scene, mapping["plant"], "plant"),
        source_path=str(box_scene_path),
    )


def summarize_boxes(boxes: Iterable[AxisAlignedBox3D]) -> Dict[str, Dict[str, object]]:
    return {box.name: box.to_dict() for box in boxes}
