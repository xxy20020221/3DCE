from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

composition = importlib.import_module("3dce.composition")
build_coarse_collage = composition.build_coarse_collage
load_layout_prior = composition.load_layout_prior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Stage-1 3D coarse collage for 3DCE.")
    parser.add_argument(
        "--example-dir",
        type=Path,
        default=Path("assets/3dce_examples"),
        help="Directory containing bowl/flower assets, rendered images, and OmniPart boxes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage1_coarse_collage"),
        help="Directory where the coarse collage artifacts will be written.",
    )
    parser.add_argument(
        "--boxes-path",
        type=Path,
        default=None,
        help="Optional explicit path to the OmniPart box visualization GLB.",
    )
    parser.add_argument(
        "--bowl-path",
        type=Path,
        default=None,
        help="Optional explicit path to the bowl 3D asset.",
    )
    parser.add_argument(
        "--flower-path",
        type=Path,
        default=None,
        help="Optional explicit path to the flower 3D asset.",
    )
    parser.add_argument(
        "--bowl-image-path",
        type=Path,
        default=None,
        help="Optional explicit path to the bowl render image.",
    )
    parser.add_argument(
        "--flower-image-path",
        type=Path,
        default=None,
        help="Optional explicit path to the flower render image.",
    )
    parser.add_argument(
        "--combined-image-path",
        type=Path,
        default=None,
        help="Optional explicit path to the combined 2D target image.",
    )
    parser.add_argument("--bowl-fill-ratio", type=float, default=0.92)
    parser.add_argument("--flower-fill-ratio", type=float, default=0.92)
    return parser.parse_args()


def _default_path(example_dir: Path, explicit_path: Path | None, filename: str) -> Path:
    return explicit_path if explicit_path is not None else example_dir / filename


def main() -> None:
    args = parse_args()

    boxes_path = _default_path(args.example_dir, args.boxes_path, "bboxes_vis.glb")
    bowl_path = _default_path(args.example_dir, args.bowl_path, "bowl.glb")
    flower_path = _default_path(args.example_dir, args.flower_path, "flower.glb")
    bowl_image_path = _default_path(args.example_dir, args.bowl_image_path, "bowl.png")
    flower_image_path = _default_path(args.example_dir, args.flower_image_path, "flower.png")
    combined_image_path = _default_path(args.example_dir, args.combined_image_path, "combined.png")

    layout_prior = load_layout_prior(boxes_path)
    result = build_coarse_collage(
        bowl_path=bowl_path,
        flower_path=flower_path,
        layout_prior=layout_prior,
        bowl_image_path=bowl_image_path,
        flower_image_path=flower_image_path,
        combined_image_path=combined_image_path,
        bowl_fill_ratio=args.bowl_fill_ratio,
        flower_fill_ratio=args.flower_fill_ratio,
    )
    artifacts = result.export(args.output_dir)

    manifest = {
        "stage": "stage1_coarse_collage",
        "inputs": {
            "boxes_path": str(boxes_path),
            "bowl_path": str(bowl_path),
            "flower_path": str(flower_path),
            "bowl_image_path": str(bowl_image_path),
            "flower_image_path": str(flower_image_path),
            "combined_image_path": str(combined_image_path),
        },
        "artifacts": artifacts,
    }
    manifest_path = args.output_dir / "stage1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({"manifest": str(manifest_path), **artifacts}, indent=2))


if __name__ == "__main__":
    main()
