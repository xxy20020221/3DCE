from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch

from ..editing import (
    hard_replace_preserved_regions,
    hard_replace_self_attention_kv,
    soft_blend_interaction_kv,
    soft_blend_interaction_region,
)


@dataclass
class SparseStructureEditResult:
    edited_x0: torch.Tensor
    edited_noise: torch.Tensor
    edited_steps: List[Dict[str, Any]]
    occupancy_logits: torch.Tensor | None
    occupancy_mask: torch.Tensor | None
    metadata: Dict[str, Any]

    def save(self, output_dir: str | Path) -> Dict[str, str]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "edited_x0": self.edited_x0,
            "edited_noise": self.edited_noise,
            "edited_steps": self.edited_steps,
            "occupancy_logits": self.occupancy_logits,
            "occupancy_mask": self.occupancy_mask,
            "metadata": self.metadata,
        }
        save_path = output_dir / "structure_edit.pt"
        torch.save(payload, save_path)
        return {"structure_edit": str(save_path)}


def _load_cache(path: str | Path) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _fuse_single_latent(
    coarse: torch.Tensor,
    bowl: torch.Tensor,
    flower: torch.Tensor,
    *,
    bowl_mask: torch.Tensor,
    flower_mask: torch.Tensor,
    interaction_mask: torch.Tensor,
) -> torch.Tensor:
    edited = hard_replace_preserved_regions(
        coarse,
        bowl,
        flower,
        bowl_mask=bowl_mask,
        flower_mask=flower_mask,
    )
    edited = soft_blend_interaction_region(
        edited,
        bowl,
        flower,
        interaction_mask=interaction_mask,
    )
    return edited


def fuse_sparse_structure_caches(
    *,
    coarse_cache_path: str | Path,
    bowl_cache_path: str | Path,
    flower_cache_path: str | Path,
    region_mask_path: str | Path,
    decoder: torch.nn.Module | None = None,
    device: str | torch.device = "cpu",
) -> SparseStructureEditResult:
    coarse = _load_cache(coarse_cache_path)
    bowl = _load_cache(bowl_cache_path)
    flower = _load_cache(flower_cache_path)
    masks = _load_cache(region_mask_path)

    bowl_mask = masks["bowl_latent_mask"]
    flower_mask = masks["flower_latent_mask"]
    interaction_mask = masks["interaction_latent_mask"]

    edited_x0 = _fuse_single_latent(
        coarse["encoded_latent"],
        bowl["encoded_latent"],
        flower["encoded_latent"],
        bowl_mask=bowl_mask,
        flower_mask=flower_mask,
        interaction_mask=interaction_mask,
    )
    edited_noise = _fuse_single_latent(
        coarse["final_noise"],
        bowl["final_noise"],
        flower["final_noise"],
        bowl_mask=bowl_mask,
        flower_mask=flower_mask,
        interaction_mask=interaction_mask,
    )

    num_steps = min(len(coarse["steps"]), len(bowl["steps"]), len(flower["steps"]))
    edited_steps: List[Dict[str, Any]] = []
    for idx in range(num_steps):
        coarse_step = coarse["steps"][idx]
        bowl_step = bowl["steps"][idx]
        flower_step = flower["steps"][idx]

        fused_latent = _fuse_single_latent(
            coarse_step["latent"],
            bowl_step["latent"],
            flower_step["latent"],
            bowl_mask=bowl_mask,
            flower_mask=flower_mask,
            interaction_mask=interaction_mask,
        )
        fused_pred_x0 = _fuse_single_latent(
            coarse_step["pred_x0"],
            bowl_step["pred_x0"],
            flower_step["pred_x0"],
            bowl_mask=bowl_mask,
            flower_mask=flower_mask,
            interaction_mask=interaction_mask,
        )
        fused_kv = hard_replace_self_attention_kv(
            coarse_step["self_attn_kv"],
            bowl_step["self_attn_kv"],
            flower_step["self_attn_kv"],
            bowl_mask=bowl_mask,
            flower_mask=flower_mask,
        )
        fused_kv = soft_blend_interaction_kv(
            fused_kv,
            bowl_step["self_attn_kv"],
            flower_step["self_attn_kv"],
            interaction_mask=interaction_mask,
        )
        edited_steps.append(
            {
                "step_index": coarse_step["step_index"],
                "t": coarse_step["t"],
                "t_next": coarse_step["t_next"],
                "latent": fused_latent,
                "pred_x0": fused_pred_x0,
                "pred_velocity": coarse_step["pred_velocity"],
                "self_attn_kv": fused_kv,
            }
        )

    occupancy_logits = None
    occupancy_mask = None
    if decoder is not None:
        with torch.no_grad():
            target_device = torch.device(device)
            decoder_dtype = next(decoder.parameters()).dtype
            occupancy_logits = decoder(edited_x0.to(target_device, dtype=decoder_dtype)).detach().cpu()
            occupancy_mask = occupancy_logits > 0

    return SparseStructureEditResult(
        edited_x0=edited_x0,
        edited_noise=edited_noise,
        edited_steps=edited_steps,
        occupancy_logits=occupancy_logits,
        occupancy_mask=occupancy_mask,
        metadata={
            "num_steps": num_steps,
            "region_mask_path": str(region_mask_path),
            "coarse_cache_path": str(coarse_cache_path),
            "bowl_cache_path": str(bowl_cache_path),
            "flower_cache_path": str(flower_cache_path),
        },
    )
