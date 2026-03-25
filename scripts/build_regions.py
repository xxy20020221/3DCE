from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

composition = importlib.import_module("3dce.composition")
regions = importlib.import_module("3dce.regions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build region masks for 3DCE sparse-structure editing.")
    parser.add_argument("--coarse-dir", type=Path, default=Path("outputs/stage1_coarse_collage"))
    parser.add_argument("--segmentation-path", type=Path, default=Path("assets/3dce_examples/combined_2d_seg.png"))
    parser.add_argument("--boxes-path", type=Path, default=Path("assets/3dce_examples/bboxes_vis.glb"))
    parser.add_argument("--voxel-resolution", type=int, default=64)
    parser.add_argument("--latent-resolution", type=int, default=16)
    parser.add_argument("--output-path", type=Path, default=Path("outputs/stage3_regions/region_masks.pt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layout_prior = composition.load_layout_prior(args.boxes_path)
    mask_set = regions.decompose_regions(
        bowl_scene_path=args.coarse_dir / "bowl_aligned.glb",
        flower_scene_path=args.coarse_dir / "flower_aligned.glb",
        coarse_scene_path=args.coarse_dir / "coarse_collage.glb",
        layout_prior=layout_prior,
        segmentation_path=args.segmentation_path,
        voxel_resolution=args.voxel_resolution,
        latent_resolution=args.latent_resolution,
    )
    saved = mask_set.save(args.output_path)
    print(saved)


if __name__ == "__main__":
    main()
