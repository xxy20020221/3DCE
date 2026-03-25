from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import trimesh

from .box_layout_initializer import AxisAlignedBox3D, LayoutPrior


@dataclass(frozen=True)
class AssetPlacement:
    asset_name: str
    source_path: str
    target_box: str
    transform: np.ndarray
    applied_extents: np.ndarray
    aligned_bounds: np.ndarray

    def to_dict(self) -> Dict[str, object]:
        return {
            "asset_name": self.asset_name,
            "source_path": self.source_path,
            "target_box": self.target_box,
            "transform": self.transform.tolist(),
            "applied_extents": self.applied_extents.tolist(),
            "aligned_bounds": self.aligned_bounds.tolist(),
        }


@dataclass(frozen=True)
class CoarseCollageResult:
    scene: trimesh.Scene
    bowl_placement: AssetPlacement
    flower_placement: AssetPlacement
    layout_prior: LayoutPrior
    image_hints: Dict[str, str]

    def export(self, output_dir: str | Path) -> Dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        coarse_scene_path = output_path / "coarse_collage.glb"
        bowl_scene_path = output_path / "bowl_aligned.glb"
        flower_scene_path = output_path / "flower_aligned.glb"
        metadata_path = output_path / "coarse_collage.json"

        self.scene.export(coarse_scene_path)
        _scene_from_bounds(self.layout_prior.pot_body).export(output_path / "pot_box.glb")
        _scene_from_bounds(self.layout_prior.interaction).export(output_path / "interaction_box.glb")
        _scene_from_bounds(self.layout_prior.plant).export(output_path / "plant_box.glb")

        bowl_scene = trimesh.Scene()
        flower_scene = trimesh.Scene()
        for node_name in self.scene.graph.nodes_geometry:
            transform, geometry_name = self.scene.graph.get(node_name)
            mesh = self.scene.geometry[geometry_name].copy()
            mesh.apply_transform(transform)
            if geometry_name.startswith("bowl/"):
                bowl_scene.add_geometry(mesh, geom_name=geometry_name.split("/", 1)[1])
            if geometry_name.startswith("flower/"):
                flower_scene.add_geometry(mesh, geom_name=geometry_name.split("/", 1)[1])
        bowl_scene.export(bowl_scene_path)
        flower_scene.export(flower_scene_path)

        metadata = {
            "layout_prior": self.layout_prior.to_dict(),
            "placements": {
                "bowl": self.bowl_placement.to_dict(),
                "flower": self.flower_placement.to_dict(),
            },
            "image_hints": self.image_hints,
            "artifacts": {
                "coarse_scene": str(coarse_scene_path),
                "bowl_aligned": str(bowl_scene_path),
                "flower_aligned": str(flower_scene_path),
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        return {
            "coarse_scene": str(coarse_scene_path),
            "bowl_aligned": str(bowl_scene_path),
            "flower_aligned": str(flower_scene_path),
            "metadata": str(metadata_path),
        }


def _scene_from_bounds(box: AxisAlignedBox3D) -> trimesh.Scene:
    mesh = trimesh.creation.box(extents=box.extents)
    mesh.apply_translation(box.center)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name=box.name)
    return scene


def _load_scene(path: str | Path) -> trimesh.Scene:
    scene = trimesh.load(str(path), force="scene")
    if not isinstance(scene, trimesh.Scene):
        raise TypeError(f"Expected a trimesh.Scene from {path}, got {type(scene)!r}.")
    return scene


def _best_axis_permutation(source_extents: np.ndarray, target_extents: np.ndarray) -> Tuple[int, int, int]:
    source_norm = source_extents / max(np.linalg.norm(source_extents), 1e-8)
    target_norm = target_extents / max(np.linalg.norm(target_extents), 1e-8)

    best_perm = (0, 1, 2)
    best_error = float("inf")
    for perm in itertools.permutations((0, 1, 2)):
        permuted = source_norm[list(perm)]
        error = float(np.square(permuted - target_norm).sum())
        if error < best_error:
            best_error = error
            best_perm = perm
    return best_perm


def _axis_permutation_transform(perm: Tuple[int, int, int]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = 0.0
    for dst_axis, src_axis in enumerate(perm):
        transform[dst_axis, src_axis] = 1.0
    return transform


def _scale_to_box(source_extents: np.ndarray, target_extents: np.ndarray, fill_ratio: float) -> float:
    safe_source = np.maximum(source_extents, 1e-6)
    return float(np.min(target_extents / safe_source) * fill_ratio)


def _align_scene_to_box(
    scene: trimesh.Scene,
    *,
    target_box: AxisAlignedBox3D,
    fill_ratio: float,
    xy_center: np.ndarray | None = None,
    bottom_z: float | None = None,
) -> Tuple[trimesh.Scene, np.ndarray, np.ndarray]:
    source_bounds = scene.bounds
    source_extents = source_bounds[1] - source_bounds[0]

    perm = _best_axis_permutation(source_extents, target_box.extents)
    perm_transform = _axis_permutation_transform(perm)

    aligned = scene.copy()
    aligned.apply_transform(perm_transform)

    rotated_bounds = aligned.bounds
    rotated_extents = rotated_bounds[1] - rotated_bounds[0]
    uniform_scale = _scale_to_box(rotated_extents, target_box.extents, fill_ratio)
    scale_transform = np.eye(4, dtype=np.float64)
    scale_transform[:3, :3] *= uniform_scale
    aligned.apply_transform(scale_transform)

    scaled_bounds = aligned.bounds
    scaled_extents = scaled_bounds[1] - scaled_bounds[0]
    xy_target = target_box.center[:2] if xy_center is None else np.asarray(xy_center, dtype=np.float64)
    target_bottom_z = target_box.min_corner[2] if bottom_z is None else float(bottom_z)

    translation = np.array(
        [
            xy_target[0] - (scaled_bounds[0, 0] + scaled_bounds[1, 0]) / 2.0,
            xy_target[1] - (scaled_bounds[0, 1] + scaled_bounds[1, 1]) / 2.0,
            target_bottom_z - scaled_bounds[0, 2],
        ],
        dtype=np.float64,
    )
    translate_transform = np.eye(4, dtype=np.float64)
    translate_transform[:3, 3] = translation
    aligned.apply_transform(translate_transform)

    full_transform = translate_transform @ scale_transform @ perm_transform
    return aligned, full_transform, scaled_extents


def _add_scene_geometry(target: trimesh.Scene, scene: trimesh.Scene, prefix: str) -> None:
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph.get(node_name)
        target.add_geometry(
            scene.geometry[geometry_name].copy(),
            geom_name=f"{prefix}/{geometry_name}",
            node_name=f"{prefix}/{node_name}",
            transform=transform,
        )


def build_coarse_collage(
    *,
    bowl_path: str | Path,
    flower_path: str | Path,
    layout_prior: LayoutPrior,
    bowl_image_path: str | Path | None = None,
    flower_image_path: str | Path | None = None,
    combined_image_path: str | Path | None = None,
    bowl_fill_ratio: float = 0.92,
    flower_fill_ratio: float = 0.92,
) -> CoarseCollageResult:
    bowl_scene = _load_scene(bowl_path)
    flower_scene = _load_scene(flower_path)

    bowl_aligned, bowl_transform, bowl_extents = _align_scene_to_box(
        bowl_scene,
        target_box=layout_prior.pot_body,
        fill_ratio=bowl_fill_ratio,
        bottom_z=layout_prior.pot_body.min_corner[2],
    )

    flower_aligned, flower_transform, flower_extents = _align_scene_to_box(
        flower_scene,
        target_box=layout_prior.plant,
        fill_ratio=flower_fill_ratio,
        xy_center=layout_prior.interaction.center[:2],
        bottom_z=layout_prior.interaction.center[2],
    )

    coarse_scene = trimesh.Scene()
    _add_scene_geometry(coarse_scene, bowl_aligned, prefix="bowl")
    _add_scene_geometry(coarse_scene, flower_aligned, prefix="flower")

    return CoarseCollageResult(
        scene=coarse_scene,
        bowl_placement=AssetPlacement(
            asset_name="bowl",
            source_path=str(bowl_path),
            target_box=layout_prior.pot_body.name,
            transform=bowl_transform,
            applied_extents=bowl_extents,
            aligned_bounds=bowl_aligned.bounds,
        ),
        flower_placement=AssetPlacement(
            asset_name="flower",
            source_path=str(flower_path),
            target_box=layout_prior.plant.name,
            transform=flower_transform,
            applied_extents=flower_extents,
            aligned_bounds=flower_aligned.bounds,
        ),
        layout_prior=layout_prior,
        image_hints={
            "bowl_image": "" if bowl_image_path is None else str(bowl_image_path),
            "flower_image": "" if flower_image_path is None else str(flower_image_path),
            "combined_image": "" if combined_image_path is None else str(combined_image_path),
        },
    )
