from __future__ import annotations

from typing import Dict

import torch


def _broadcast_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return mask.to(device=target.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)


def hard_replace_preserved_regions(
    coarse_latent: torch.Tensor,
    bowl_latent: torch.Tensor,
    flower_latent: torch.Tensor,
    *,
    bowl_mask: torch.Tensor,
    flower_mask: torch.Tensor,
) -> torch.Tensor:
    edited = coarse_latent.clone()
    bowl_mask_ = _broadcast_mask(bowl_mask, coarse_latent)
    flower_mask_ = _broadcast_mask(flower_mask, coarse_latent)
    edited = torch.where(bowl_mask_, bowl_latent.to(edited.device), edited)
    edited = torch.where(flower_mask_, flower_latent.to(edited.device), edited)
    return edited


def hard_replace_self_attention_kv(
    coarse_kv: Dict[str, Dict[str, torch.Tensor]],
    bowl_kv: Dict[str, Dict[str, torch.Tensor]],
    flower_kv: Dict[str, Dict[str, torch.Tensor]],
    *,
    bowl_mask: torch.Tensor,
    flower_mask: torch.Tensor,
) -> Dict[str, Dict[str, torch.Tensor]]:
    token_bowl = bowl_mask.reshape(-1).bool()
    token_flower = flower_mask.reshape(-1).bool()
    fused: Dict[str, Dict[str, torch.Tensor]] = {}
    for block_name, coarse_block in coarse_kv.items():
        fused_block = {key: value.clone() for key, value in coarse_block.items()}
        if block_name in bowl_kv:
            for key in ("k", "v"):
                fused_block[key][:, token_bowl] = bowl_kv[block_name][key][:, token_bowl]
        if block_name in flower_kv:
            for key in ("k", "v"):
                fused_block[key][:, token_flower] = flower_kv[block_name][key][:, token_flower]
        fused[block_name] = fused_block
    return fused
