from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

inversion = importlib.import_module("3dce.inversion")
SparseStructureInverter = inversion.SparseStructureInverter
load_sparse_structure_models = inversion.load_sparse_structure_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Invert bowl, flower, and coarse collage into TRELLIS sparse-structure trajectories.")
    parser.add_argument("--encoder-config", type=Path, default=Path("configs/vae/ss_vae_conv3d_16l8_fp16.json"))
    parser.add_argument("--flow-config", type=Path, default=Path("configs/generation/ss_flow_img_dit_L_16l8_fp16.json"))
    parser.add_argument("--encoder-checkpoint", type=Path, default=None)
    parser.add_argument("--flow-checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--rescale-t", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage1_inversion"))
    parser.add_argument("--example-dir", type=Path, default=Path("assets/3dce_examples"))
    parser.add_argument("--coarse-scene-path", type=Path, default=Path("outputs/stage1_coarse_collage/coarse_collage.glb"))
    parser.add_argument("--aligned-bowl-path", type=Path, default=Path("outputs/stage1_coarse_collage/bowl_aligned.glb"))
    parser.add_argument("--aligned-flower-path", type=Path, default=Path("outputs/stage1_coarse_collage/flower_aligned.glb"))
    parser.add_argument("--skip-aligned-assets", action="store_true")
    parser.add_argument("--disable-kv-cache", action="store_true")
    parser.add_argument(
        "--kv-block-indices",
        type=int,
        nargs="*",
        default=None,
        help="Optional subset of flow transformer blocks to cache K/V for.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_bundle = load_sparse_structure_models(
        encoder_config_path=args.encoder_config,
        flow_config_path=args.flow_config,
        encoder_checkpoint=args.encoder_checkpoint,
        flow_checkpoint=args.flow_checkpoint,
        device=args.device,
    )
    inverter = SparseStructureInverter(model_bundle)

    assets = [
        {
            "asset_name": "bowl",
            "mesh_path": args.example_dir / "bowl.glb",
            "image_path": args.example_dir / "bowl.png",
        },
        {
            "asset_name": "flower",
            "mesh_path": args.example_dir / "flower.glb",
            "image_path": args.example_dir / "flower.png",
        },
        {
            "asset_name": "coarse_collage",
            "mesh_path": args.coarse_scene_path,
            "image_path": args.example_dir / "combined.png",
        },
    ]
    if not args.skip_aligned_assets:
        if args.aligned_bowl_path.exists():
            assets.append(
                {
                    "asset_name": "bowl_layout",
                    "mesh_path": args.aligned_bowl_path,
                    "image_path": args.example_dir / "combined.png",
                }
            )
        if args.aligned_flower_path.exists():
            assets.append(
                {
                    "asset_name": "flower_layout",
                    "mesh_path": args.aligned_flower_path,
                    "image_path": args.example_dir / "combined.png",
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "stage": "stage1_sparse_structure_inversion",
        "assets": [],
    }
    for asset in assets:
        cache = inverter.invert_asset(
            asset_name=asset["asset_name"],
            mesh_path=asset["mesh_path"],
            image_path=asset["image_path"],
            steps=args.steps,
            rescale_t=args.rescale_t,
            capture_kv=not args.disable_kv_cache,
            kv_block_indices=args.kv_block_indices,
        )
        output_path = args.output_dir / f"{asset['asset_name']}_ss_inversion.pt"
        cache.save(output_path)
        summary["assets"].append(
            {
                "asset_name": asset["asset_name"],
                "source_path": str(asset["mesh_path"]),
                "image_path": str(asset["image_path"]),
                "trajectory_path": str(output_path),
            }
        )

    summary_path = args.output_dir / "stage1_inversion_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
