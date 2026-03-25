from __future__ import annotations

from typing import Dict

import torch


def _broadcast_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return mask.to(device=target.device, dtype=target.dtype).unsqueeze(0).unsqueeze(0)


def soft_blend_interaction_region(
    coarse_latent: torch.Tensor,
    bowl_latent: torch.Tensor,
    flower_latent: torch.Tensor,
    *,
    interaction_mask: torch.Tensor,
    coarse_weight: float = 0.20,
    bowl_weight: float = 0.40,
    flower_weight: float = 0.40,
) -> torch.Tensor:
    total = coarse_weight + bowl_weight + flower_weight
    blended = (
        coarse_weight * coarse_latent +
        bowl_weight * bowl_latent.to(coarse_latent.device) +
        flower_weight * flower_latent.to(coarse_latent.device)
    ) / total
    mask = _broadcast_mask(interaction_mask, coarse_latent)
    return coarse_latent * (1.0 - mask) + blended * mask


def soft_blend_interaction_kv(
    coarse_kv: Dict[str, Dict[str, torch.Tensor]],
    bowl_kv: Dict[str, Dict[str, torch.Tensor]],
    flower_kv: Dict[str, Dict[str, torch.Tensor]],
    *,
    interaction_mask: torch.Tensor,
    coarse_weight: float = 0.20,
    bowl_weight: float = 0.40,
    flower_weight: float = 0.40,
) -> Dict[str, Dict[str, torch.Tensor]]:
    token_mask = interaction_mask.reshape(-1).bool()
    fused: Dict[str, Dict[str, torch.Tensor]] = {}
    total = coarse_weight + bowl_weight + flower_weight
    for block_name, coarse_block in coarse_kv.items():
        fused_block = {key: value.clone() for key, value in coarse_block.items()}
        if block_name in bowl_kv and block_name in flower_kv:
            for key in ("k", "v"):
                blended = (
                    coarse_weight * coarse_block[key][:, token_mask].float() +
                    bowl_weight * bowl_kv[block_name][key][:, token_mask].float() +
                    flower_weight * flower_kv[block_name][key][:, token_mask].float()
                ) / total
                fused_block[key][:, token_mask] = blended.to(fused_block[key].dtype)
        fused[block_name] = fused_block
    return fused
