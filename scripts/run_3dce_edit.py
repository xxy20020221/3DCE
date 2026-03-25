from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

inversion = importlib.import_module("3dce.inversion")
pipeline_mod = importlib.import_module("3dce.pipelines")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sparse-structure editing for 3DCE Step 4.")
    parser.add_argument("--coarse-cache", type=Path, default=Path("outputs/stage1_inversion/coarse_collage_ss_inversion.pt"))
    parser.add_argument("--bowl-cache", type=Path, default=Path("outputs/stage1_inversion/bowl_layout_ss_inversion.pt"))
    parser.add_argument("--flower-cache", type=Path, default=Path("outputs/stage1_inversion/flower_layout_ss_inversion.pt"))
    parser.add_argument("--region-mask", type=Path, default=Path("outputs/stage3_regions/region_masks.pt"))
    parser.add_argument("--decoder-config", type=Path, default=None)
    parser.add_argument("--decoder-checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage4_structure_edit"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decoder = None
    if args.decoder_config is not None:
        decoder = inversion.load_sparse_structure_decoder(
            decoder_config_path=args.decoder_config,
            decoder_checkpoint=args.decoder_checkpoint,
            device=args.device,
        )

    result = pipeline_mod.fuse_sparse_structure_caches(
        coarse_cache_path=args.coarse_cache,
        bowl_cache_path=args.bowl_cache,
        flower_cache_path=args.flower_cache,
        region_mask_path=args.region_mask,
        decoder=decoder,
        device=args.device,
    )
    artifacts = result.save(args.output_dir)
    print(artifacts["structure_edit"])


if __name__ == "__main__":
    main()
