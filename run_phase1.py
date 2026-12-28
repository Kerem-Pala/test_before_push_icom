"""Phase 1 Entry Point: Capture 1 RealSense D435 frame -> PromptDA depth repair -> Display & Save.

Usage:
    # Live RealSense D435 capture (default 848x480 @ 30fps, PromptDA ViT-S)
    python run_phase1.py

    # Use PromptDA ViT-Large for maximum metric detail
    python run_phase1.py --model vitl

    # Test full pipeline offline without a RealSense camera attached
    python run_phase1.py --offline
"""

from __future__ import annotations

import argparse
import datetime
import logging
import math
from pathlib import Path

from bin_picking.camera import OfflineSampleCamera, RealSenseD435Camera
from bin_picking.config import CameraConfig, DepthRepairConfig, PipelineConfig
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.visualization import (
    build_comparison_panel,
    save_phase1_outputs,
    show_comparison_window,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Roadmap 1 (Phase 1): Single-frame RealSense D435 capture + PromptDA depth repair."
    )
    parser.add_argument(
        "--model",
        default="vits",
        help="PromptDA model alias ('vits', 'vitl') or Hugging Face repo ID. Default: vits.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. Default: auto.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=848,
        help="RealSense stream width (Intel BKM optimal for D435: 848). Default: 848.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="RealSense stream height (Intel BKM optimal for D435: 480). Default: 480.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="RealSense stream FPS. Default: 30.",
    )
    parser.add_argument(
        "--burst-frames",
        type=int,
        default=6,
        help="Stationary temporal filter burst length. Default: 6.",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Feed unfiltered raw aligned depth into PromptDA instead of post-processed depth.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without hardware using sample RGB-D images (auto-downloaded to samples/ if missing).",
    )
    parser.add_argument(
        "--rgb-path",
        default="samples/image.jpg",
        help="RGB image path for --offline mode. Default: samples/image.jpg.",
    )
    parser.add_argument(
        "--depth-path",
        default="samples/arkit_depth.png",
        help="16-bit depth PNG path (mm) for --offline mode. Default: samples/arkit_depth.png.",
    )
    parser.add_argument(
        "--save-dir",
        default="outputs",
        help="Directory to save capture outputs (empty string to skip saving). Default: outputs.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip OpenCV visualization window (useful for headless runs).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the dummy warmup inference (faster single-shot runs; first inference "
        "timing will then include CUDA/cuDNN initialization).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    pipeline_cfg = PipelineConfig(
        camera=CameraConfig(
            width=args.width,
            height=args.height,
            fps=args.fps,
            temporal_burst_frames=args.burst_frames,
        ),
        depth_repair=DepthRepairConfig(
            model_id=args.model,
            device=args.device,
            use_filtered_prompt=not args.raw_prompt,
        ),
    )

    if args.offline:
        is_default = (args.rgb_path == "samples/image.jpg" and args.depth_path == "samples/arkit_depth.png")
        camera = OfflineSampleCamera(
            args.rgb_path,
            args.depth_path,
            auto_download_defaults=is_default,
        )
    else:
        camera = RealSenseD435Camera(pipeline_cfg.camera)

    pipeline = Roadmap1Pipeline(config=pipeline_cfg, camera=camera)
    try:
        pipeline.start(warmup_inference=not args.no_warmup)
        result = pipeline.capture_and_repair_once()
    finally:
        pipeline.stop()

    q = result.quality

    def _fmt(value: float, scale: float = 1.0, unit: str = "") -> str:
        return "n/a" if not math.isfinite(value) else f"{value * scale:.1f}{unit}"

    print("\n=== Roadmap 1 | Phase 1 Summary ===")
    print(f"Source        : {result.frame.source}")
    print(f"Resolution    : {result.frame.intrinsics.width}x{result.frame.intrinsics.height}")
    print(f"Model         : {result.repair.model_id} ({result.repair.device})")
    print(f"Inference     : {result.repair.inference_ms:.1f} ms (forward) | "
          f"{result.repair.total_ms:.1f} ms (end-to-end repair)")
    print(f"Prompt valid  : {result.repair.prompt_valid_ratio * 100:.1f}%"
          + ("" if result.repair.is_metric else "  -> NOT METRIC (monocular fallback)"))
    print(f"Raw D435 CPC  : {q.raw_cpc_ratio * 100:.1f}% (median {q.raw_median_m:.3f} m)")
    print(f"Filtered CPC  : {q.filtered_cpc_ratio * 100:.1f}%")
    print(f"Repaired CPC  : {q.repaired_cpc_ratio * 100:.1f}% (median {q.repaired_median_m:.3f} m)")
    print(f"Repair vs raw : median |err| {_fmt(q.repair_median_abs_error_m, 1000.0, ' mm')} | "
          f"inconsistent {_fmt(q.repair_inconsistent_ratio, 100.0, '%')} | "
          f"implausible-near {_fmt(q.repair_implausible_ratio, 100.0, '%')}")
    print(f"Quality Status: {q.status.value}")
    for warn in q.warnings:
        print(f"  [WARNING] {warn}")

    panel = None
    if args.save_dir or not args.no_display:
        panel = build_comparison_panel(result)

    if args.save_dir:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = save_phase1_outputs(result, Path(args.save_dir) / f"capture_{stamp}", panel=panel)
        print(f"Saved outputs : {saved_path.resolve()}")

    if not args.no_display:
        show_comparison_window(result, panel=panel)


if __name__ == "__main__":
    main()
