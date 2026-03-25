from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import torch


@dataclass
class SparseStructureTrajectoryStep:
    step_index: int
    t: float
    t_next: float
    latent: torch.Tensor
    pred_x0: torch.Tensor
    pred_velocity: torch.Tensor
    self_attn_kv: Dict[str, Dict[str, torch.Tensor]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "t": self.t,
            "t_next": self.t_next,
            "latent": self.latent,
            "pred_x0": self.pred_x0,
            "pred_velocity": self.pred_velocity,
            "self_attn_kv": self.self_attn_kv,
        }


@dataclass
class SparseStructureTrajectoryCache:
    asset_name: str
    source_path: str
    image_path: str
    occupancy_grid: torch.Tensor
    encoded_latent: torch.Tensor
    final_noise: torch.Tensor
    conditioning: Dict[str, Any]
    metadata: Dict[str, Any]
    steps: List[SparseStructureTrajectoryStep]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_name": self.asset_name,
            "source_path": self.source_path,
            "image_path": self.image_path,
            "occupancy_grid": self.occupancy_grid,
            "encoded_latent": self.encoded_latent,
            "final_noise": self.final_noise,
            "conditioning": self.conditioning,
            "metadata": self.metadata,
            "steps": [step.to_dict() for step in self.steps],
        }

    def save(self, output_path: str | Path) -> str:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), output_path)
        return str(output_path)
