from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from ..composition import LayoutPrior
from .mask_projector import backproject_segmentation_to_points, load_segmentation_labels


@dataclass
class RegionMaskSet:
    voxel_resolution: int
    latent_resolution: int
    world_bounds: np.ndarray
    bowl_voxel_mask: torch.Tensor
    flower_voxel_mask: torch.Tensor
    interaction_voxel_mask: torch.Tensor
    new_voxel_mask: torch.Tensor
    bowl_latent_mask: torch.Tensor
    flower_latent_mask: torch.Tensor
    interaction_latent_mask: torch.Tensor
    new_latent_mask: torch.Tensor
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voxel_resolution": self.voxel_resolution,
            "latent_resolution": self.latent_resolution,
            "world_bounds": self.world_bounds.tolist(),
            "bowl_voxel_mask": self.bowl_voxel_mask,
            "flower_voxel_mask": self.flower_voxel_mask,
            "interaction_voxel_mask": self.interaction_voxel_mask,
            "new_voxel_mask": self.new_voxel_mask,
            "bowl_latent_mask": self.bowl_latent_mask,
            "flower_latent_mask": self.flower_latent_mask,
            "interaction_latent_mask": self.interaction_latent_mask,
            "new_latent_mask": self.new_latent_mask,
            "metadata": self.metadata,
        }

    def save(self, output_path: str | Path) -> str:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), output_path)
        return str(output_path)


def _load_scene_mesh(path: str | Path) -> trimesh.Trimesh:
    scene = trimesh.load(str(path), force="scene")
    if isinstance(scene, trimesh.Scene):
        meshes = []
        for node_name in scene.graph.nodes_geometry:
            transform, geometry_name = scene.graph.get(node_name)
            mesh = scene.geometry[geometry_name].copy()
            mesh.apply_transform(transform)
            meshes.append(mesh)
        return trimesh.util.concatenate(meshes)
    return scene


def compute_world_bounds(scene_path: str | Path, *, margin_ratio: float = 0.08) -> np.ndarray:
    mesh = _load_scene_mesh(scene_path)
    bounds = mesh.bounds.astype(np.float64)
    extents = bounds[1] - bounds[0]
    margin = np.maximum(extents * margin_ratio, 1e-3)
    return np.stack([bounds[0] - margin, bounds[1] + margin], axis=0)


def voxel_grid_centers(world_bounds: np.ndarray, resolution: int) -> np.ndarray:
    axes = [
        np.linspace(world_bounds[0, axis], world_bounds[1, axis], resolution, dtype=np.float64)
        for axis in range(3)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return grid


def voxelize_scene_in_world(
    scene_path: str | Path,
    world_bounds: np.ndarray,
    *,
    resolution: int,
) -> torch.Tensor:
    mesh = _load_scene_mesh(scene_path)
    max_extent = float(np.max(world_bounds[1] - world_bounds[0]))
    pitch = max_extent / max(resolution - 1, 1)
    voxelized = mesh.voxelized(pitch=pitch)
    points = voxelized.points

    occupancy = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    if len(points) == 0:
        return torch.from_numpy(occupancy)

    scaled = (points - world_bounds[0][None]) / np.maximum(world_bounds[1] - world_bounds[0], 1e-8)[None]
    indices = np.round(scaled * (resolution - 1)).astype(np.int64)
    valid = np.all((indices >= 0) & (indices < resolution), axis=1)
    indices = indices[valid]
    occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0
    return torch.from_numpy(occupancy)


def _box_mask_from_layout(layout_box, centers: np.ndarray) -> torch.Tensor:
    inside = np.all(
        (centers >= layout_box.min_corner[None, None, None, :]) &
        (centers <= layout_box.max_corner[None, None, None, :]),
        axis=-1,
    )
    return torch.from_numpy(inside.astype(np.float32))


def _dilate(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    padded = mask[None, None].float()
    dilated = F.max_pool3d(padded, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return dilated[0, 0] > 0


def _downsample_mask(mask: torch.Tensor, factor: int) -> torch.Tensor:
    pooled = F.max_pool3d(mask[None, None].float(), kernel_size=factor, stride=factor)
    return (pooled[0, 0] > 0).contiguous()


def decompose_regions(
    *,
    bowl_scene_path: str | Path,
    flower_scene_path: str | Path,
    coarse_scene_path: str | Path,
    layout_prior: LayoutPrior,
    segmentation_path: str | Path,
    voxel_resolution: int = 64,
    latent_resolution: int = 16,
) -> RegionMaskSet:
    if voxel_resolution % latent_resolution != 0:
        raise ValueError("voxel_resolution must be divisible by latent_resolution.")

    world_bounds = compute_world_bounds(coarse_scene_path)
    centers = voxel_grid_centers(world_bounds, voxel_resolution)
    flat_centers = centers.reshape(-1, 3)

    bowl_occ = voxelize_scene_in_world(bowl_scene_path, world_bounds, resolution=voxel_resolution) > 0
    flower_occ = voxelize_scene_in_world(flower_scene_path, world_bounds, resolution=voxel_resolution) > 0
    coarse_occ = voxelize_scene_in_world(coarse_scene_path, world_bounds, resolution=voxel_resolution) > 0

    seg_labels, name_to_index, _ = load_segmentation_labels(segmentation_path)
    projected = backproject_segmentation_to_points(
        flat_centers,
        seg_labels,
        world_bounds,
        label_names=name_to_index,
    )
    seg_bowl = torch.from_numpy(projected["bowl"].reshape(voxel_resolution, voxel_resolution, voxel_resolution))
    seg_flower = torch.from_numpy(projected["flower"].reshape(voxel_resolution, voxel_resolution, voxel_resolution))
    seg_interaction = torch.from_numpy(projected["interaction"].reshape(voxel_resolution, voxel_resolution, voxel_resolution))

    interaction_box = _box_mask_from_layout(layout_prior.interaction, centers) > 0
    contact = _dilate(bowl_occ) & _dilate(flower_occ)
    overlap = bowl_occ & flower_occ
    coarse_support = _dilate(coarse_occ, kernel_size=5)
    interaction = interaction_box | contact | overlap | (seg_interaction & coarse_support)

    bowl_keep = bowl_occ & ~interaction & ~seg_flower
    flower_keep = flower_occ & ~interaction & ~seg_bowl
    interaction = interaction | (bowl_occ & seg_flower) | (flower_occ & seg_bowl)
    interaction = interaction & ~(bowl_keep | flower_keep)
    new_region = coarse_occ & ~(bowl_keep | flower_keep | interaction)

    factor = voxel_resolution // latent_resolution
    bowl_latent = _downsample_mask(bowl_keep, factor)
    flower_latent = _downsample_mask(flower_keep, factor)
    interaction_latent = _downsample_mask(interaction, factor)
    new_latent = _downsample_mask(new_region, factor)

    return RegionMaskSet(
        voxel_resolution=voxel_resolution,
        latent_resolution=latent_resolution,
        world_bounds=world_bounds,
        bowl_voxel_mask=bowl_keep,
        flower_voxel_mask=flower_keep,
        interaction_voxel_mask=interaction,
        new_voxel_mask=new_region,
        bowl_latent_mask=bowl_latent,
        flower_latent_mask=flower_latent,
        interaction_latent_mask=interaction_latent,
        new_latent_mask=new_latent,
        metadata={
            "segmentation_path": str(segmentation_path),
            "bowl_voxels": int(bowl_keep.sum().item()),
            "flower_voxels": int(flower_keep.sum().item()),
            "interaction_voxels": int(interaction.sum().item()),
            "new_voxels": int(new_region.sum().item()),
        },
    )
