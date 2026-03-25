from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import trimesh
from safetensors.torch import load_file

from .trajectory_cache import SparseStructureTrajectoryCache, SparseStructureTrajectoryStep


@dataclass
class SparseStructureModelBundle:
    encoder: torch.nn.Module
    decoder: torch.nn.Module | None
    flow_model: torch.nn.Module
    sigma_min: float
    latent_resolution: int
    voxel_resolution: int


def _import_trellis_models():
    import importlib

    return importlib.import_module("trellis.models")


def _load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _instantiate_model_from_spec(spec: Dict[str, Any]) -> torch.nn.Module:
    trellis_models = _import_trellis_models()
    constructor = getattr(trellis_models, spec["name"])
    return constructor(**spec["args"])


def _resolve_model_spec(config: Dict[str, Any], key: str | None = None) -> Dict[str, Any]:
    if "name" in config and "args" in config:
        return config
    if key is None:
        raise KeyError("Expected a single-model config with 'name'/'args'.")
    return config["models"][key]


def _maybe_load_weights(model: torch.nn.Module, checkpoint_stem: str | Path | None) -> torch.nn.Module:
    if checkpoint_stem is None:
        return model

    checkpoint_stem = Path(checkpoint_stem)
    model_file = checkpoint_stem.with_suffix(".safetensors")
    if not model_file.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {model_file}")
    model.load_state_dict(load_file(str(model_file), device="cpu"))
    return model


def load_sparse_structure_models(
    *,
    encoder_config_path: str | Path,
    flow_config_path: str | Path,
    decoder_config_path: str | Path | None = None,
    encoder_checkpoint: str | Path | None = None,
    decoder_checkpoint: str | Path | None = None,
    flow_checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> SparseStructureModelBundle:
    encoder_config = _load_json(encoder_config_path)
    flow_config = _load_json(flow_config_path)
    decoder_config = _load_json(decoder_config_path) if decoder_config_path is not None else None

    encoder = _instantiate_model_from_spec(_resolve_model_spec(encoder_config, "encoder"))
    decoder = None if decoder_config is None else _instantiate_model_from_spec(_resolve_model_spec(decoder_config, "decoder"))
    flow_model = _instantiate_model_from_spec(_resolve_model_spec(flow_config, "denoiser"))

    encoder = _maybe_load_weights(encoder, encoder_checkpoint)
    if decoder is not None:
        decoder = _maybe_load_weights(decoder, decoder_checkpoint)
    flow_model = _maybe_load_weights(flow_model, flow_checkpoint)

    device = torch.device(device)
    if device.type == "cpu":
        if hasattr(encoder, "convert_to_fp32"):
            encoder.convert_to_fp32()
            if hasattr(encoder, "dtype"):
                encoder.dtype = torch.float32
            if hasattr(encoder, "use_fp16"):
                encoder.use_fp16 = False
        if decoder is not None and hasattr(decoder, "convert_to_fp32"):
            decoder.convert_to_fp32()
            if hasattr(decoder, "dtype"):
                decoder.dtype = torch.float32
            if hasattr(decoder, "use_fp16"):
                decoder.use_fp16 = False
        if hasattr(flow_model, "convert_to_fp32"):
            flow_model.convert_to_fp32()
            if hasattr(flow_model, "dtype"):
                flow_model.dtype = torch.float32
            if hasattr(flow_model, "use_fp16"):
                flow_model.use_fp16 = False
    encoder.eval().to(device)
    if decoder is not None:
        decoder.eval().to(device)
    flow_model.eval().to(device)

    sigma_min = float(flow_config.get("trainer", {}).get("args", {}).get("sigma_min", 1e-5))
    latent_resolution = int(_resolve_model_spec(flow_config, "denoiser")["args"]["resolution"])
    voxel_resolution = int(latent_resolution * 4)

    return SparseStructureModelBundle(
        encoder=encoder,
        decoder=decoder,
        flow_model=flow_model,
        sigma_min=sigma_min,
        latent_resolution=latent_resolution,
        voxel_resolution=voxel_resolution,
    )


def load_sparse_structure_decoder(
    *,
    decoder_config_path: str | Path,
    decoder_checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    decoder_config = _load_json(decoder_config_path)
    decoder = _instantiate_model_from_spec(_resolve_model_spec(decoder_config, "decoder"))
    decoder = _maybe_load_weights(decoder, decoder_checkpoint)
    device = torch.device(device)
    if device.type == "cpu" and hasattr(decoder, "convert_to_fp32"):
        decoder.convert_to_fp32()
    decoder.eval().to(device)
    return decoder


def _load_scene_or_mesh(path: str | Path) -> trimesh.Scene:
    loaded = trimesh.load(str(path), force="scene")
    if isinstance(loaded, trimesh.Scene):
        return loaded
    scene = trimesh.Scene()
    scene.add_geometry(loaded)
    return scene


def _scene_to_mesh(scene: trimesh.Scene) -> trimesh.Trimesh:
    meshes: List[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph.get(node_name)
        mesh = scene.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if not meshes:
        raise ValueError("Scene has no geometry.")
    return trimesh.util.concatenate(meshes)


def normalize_mesh(mesh: trimesh.Trimesh, scale_fill: float = 0.9) -> trimesh.Trimesh:
    normalized = mesh.copy()
    bounds = normalized.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    if max_extent <= 0:
        raise ValueError("Mesh has invalid extents for normalization.")
    normalized.apply_translation(-center)
    normalized.apply_scale(scale_fill / max_extent)
    return normalized


def voxelize_mesh(
    mesh_path: str | Path,
    *,
    resolution: int,
    scale_fill: float = 0.9,
) -> torch.Tensor:
    scene = _load_scene_or_mesh(mesh_path)
    mesh = normalize_mesh(_scene_to_mesh(scene), scale_fill=scale_fill)

    pitch = scale_fill / max(resolution - 1, 1)
    voxel_grid = mesh.voxelized(pitch=pitch)
    points = voxel_grid.points
    if len(points) == 0:
        raise ValueError(f"Voxelization produced no occupied voxels for {mesh_path}.")

    occupancy = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    scaled = ((points + 0.5) * (resolution - 1)).round().astype(np.int64)
    scaled = np.clip(scaled, 0, resolution - 1)
    occupancy[scaled[:, 0], scaled[:, 1], scaled[:, 2]] = 1.0

    return torch.from_numpy(occupancy).unsqueeze(0).unsqueeze(0)


def default_conditioning(
    flow_model: torch.nn.Module,
    *,
    batch_size: int = 1,
    num_tokens: int = 1,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    target_device = flow_model.device if hasattr(flow_model, "device") else next(flow_model.parameters()).device
    if device is not None:
        target_device = torch.device(device)
    return torch.zeros(batch_size, num_tokens, flow_model.cond_channels, device=target_device)


def encode_sparse_structure(
    encoder: torch.nn.Module,
    occupancy_grid: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        latent = encoder(occupancy_grid.float(), sample_posterior=False)
    target_dtype = next(encoder.parameters()).dtype
    return latent.to(dtype=target_dtype)


class SelfAttentionKVRecorder:
    def __init__(
        self,
        flow_model: torch.nn.Module,
        *,
        block_indices: Optional[Sequence[int]] = None,
        offload_dtype: torch.dtype = torch.float16,
    ):
        self.flow_model = flow_model
        self.block_indices = list(block_indices) if block_indices is not None else list(range(len(flow_model.blocks)))
        self.offload_dtype = offload_dtype
        self._hooks: List[Any] = []
        self._cache: Dict[str, Dict[str, torch.Tensor]] = {}

    def _capture_block(self, module: torch.nn.Module, inputs: tuple[Any, ...], block_idx: int) -> None:
        x = inputs[0]
        indices = inputs[2] if len(inputs) > 2 else None

        qkv = module.to_qkv(x)
        qkv = qkv.reshape(x.shape[0], x.shape[1], 3, module.num_heads, -1)
        q, k, v = qkv.unbind(dim=2)
        if module.use_rope:
            q, k = module.rope(q, k, indices)
        if module.qk_rms_norm:
            k = module.k_rms_norm(k)

        self._cache[f"block_{block_idx:02d}"] = {
            "k": k.detach().to("cpu", dtype=self.offload_dtype).contiguous(),
            "v": v.detach().to("cpu", dtype=self.offload_dtype).contiguous(),
        }

    def __enter__(self) -> "SelfAttentionKVRecorder":
        for block_idx in self.block_indices:
            module = self.flow_model.blocks[block_idx].self_attn
            hook = module.register_forward_pre_hook(
                lambda module, inputs, idx=block_idx: self._capture_block(module, inputs, idx)
            )
            self._hooks.append(hook)
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def clear(self) -> None:
        self._cache = {}

    def export(self) -> Dict[str, Dict[str, torch.Tensor]]:
        return dict(self._cache)


class SparseStructureInverter:
    def __init__(self, model_bundle: SparseStructureModelBundle):
        self.model_bundle = model_bundle

    @property
    def device(self) -> torch.device:
        if hasattr(self.model_bundle.flow_model, "device"):
            return self.model_bundle.flow_model.device
        return next(self.model_bundle.flow_model.parameters()).device

    def _v_to_xstart(self, x_t: torch.Tensor, t: float, pred_v: torch.Tensor) -> torch.Tensor:
        sigma_min = self.model_bundle.sigma_min
        return (1 - sigma_min) * x_t - (sigma_min + (1 - sigma_min) * t) * pred_v

    def invert_latent_trajectory(
        self,
        latent: torch.Tensor,
        *,
        cond: Optional[torch.Tensor] = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        capture_kv: bool = True,
        kv_block_indices: Optional[Sequence[int]] = None,
        store_every_step: bool = True,
    ) -> tuple[torch.Tensor, List[SparseStructureTrajectoryStep], Dict[str, Any]]:
        flow_model = self.model_bundle.flow_model
        model_dtype = next(flow_model.parameters()).dtype
        cond_tensor = cond if cond is not None else default_conditioning(flow_model, batch_size=latent.shape[0], device=self.device)
        cond_tensor = cond_tensor.to(self.device, dtype=model_dtype)

        sample = latent.to(self.device, dtype=model_dtype)
        t_seq = np.linspace(0.0, 1.0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_pairs = [(float(t_seq[i]), float(t_seq[i + 1])) for i in range(steps)]

        recorder = SelfAttentionKVRecorder(flow_model, block_indices=kv_block_indices) if capture_kv else None
        recorder_cm = recorder if recorder is not None else ExitStack()
        step_cache: List[SparseStructureTrajectoryStep] = []

        with torch.no_grad(), recorder_cm:
            for step_index, (t, t_next) in enumerate(t_pairs):
                if recorder is not None:
                    recorder.clear()
                timestep = torch.full((sample.shape[0],), 1000.0 * t, device=self.device, dtype=torch.float32)
                pred_v = flow_model(sample, timestep, cond_tensor)
                pred_x0 = self._v_to_xstart(sample, t, pred_v)
                sample = sample + (t_next - t) * pred_v

                if store_every_step:
                    step_cache.append(
                        SparseStructureTrajectoryStep(
                            step_index=step_index,
                            t=t,
                            t_next=t_next,
                            latent=sample.detach().to("cpu", dtype=torch.float16).contiguous(),
                            pred_x0=pred_x0.detach().to("cpu", dtype=torch.float16).contiguous(),
                            pred_velocity=pred_v.detach().to("cpu", dtype=torch.float16).contiguous(),
                            self_attn_kv={} if recorder is None else recorder.export(),
                        )
                    )

        return sample.detach().to("cpu", dtype=torch.float16), step_cache, {
            "steps": steps,
            "rescale_t": rescale_t,
            "sigma_min": self.model_bundle.sigma_min,
            "capture_kv": capture_kv,
            "kv_block_indices": None if kv_block_indices is None else list(kv_block_indices),
        }

    def invert_asset(
        self,
        *,
        asset_name: str,
        mesh_path: str | Path,
        image_path: str | Path | None = None,
        cond: Optional[torch.Tensor] = None,
        steps: int = 50,
        rescale_t: float = 1.0,
        capture_kv: bool = True,
        kv_block_indices: Optional[Sequence[int]] = None,
    ) -> SparseStructureTrajectoryCache:
        occupancy = voxelize_mesh(
            mesh_path,
            resolution=self.model_bundle.voxel_resolution,
        ).to(self.device)
        encoded_latent = encode_sparse_structure(self.model_bundle.encoder, occupancy)
        final_noise, step_cache, inversion_meta = self.invert_latent_trajectory(
            encoded_latent,
            cond=cond,
            steps=steps,
            rescale_t=rescale_t,
            capture_kv=capture_kv,
            kv_block_indices=kv_block_indices,
        )

        conditioning = {
            "source": "zeros" if cond is None else "provided",
            "shape": list(default_conditioning(self.model_bundle.flow_model).shape if cond is None else cond.shape),
        }

        return SparseStructureTrajectoryCache(
            asset_name=asset_name,
            source_path=str(mesh_path),
            image_path="" if image_path is None else str(image_path),
            occupancy_grid=occupancy.detach().to("cpu", dtype=torch.float16),
            encoded_latent=encoded_latent.detach().to("cpu", dtype=torch.float16),
            final_noise=final_noise,
            conditioning=conditioning,
            metadata={
                "voxel_resolution": self.model_bundle.voxel_resolution,
                "latent_resolution": self.model_bundle.latent_resolution,
                **inversion_meta,
            },
            steps=step_cache,
        )
