"""Complete Roadmap 1 Entry Point:
RealSense Capture -> PromptDA Depth Repair -> UOIS-Net-3D Segmentation
-> Direct Visibility Pick Order -> Centroid + Surface Normal 6-DoF Suction Grasp.

Usage:
    # Live RealSense capture (full Roadmap 1)
    python run_roadmap1.py

    # Offline test on saved RGB + 16-bit depth PNG (auto-downloads sample if missing)
    python run_roadmap1.py --offline

    # Offline test on a previous capture directory (e.g. outputs/capture_...)
    python run_roadmap1.py --offline --rgb-path outputs/capture_.../rgb.png --depth-path outputs/capture_.../filtered_depth_mm.png

    # Fast DSN-only segmentation (skip RGB RRN refinement) with 40 mm suction cup
    python run_roadmap1.py --no-rrn --cup-radius-mm 20
"""

from __future__ import annotations

import argparse
import datetime
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from bin_picking.camera import OfflineSampleCamera, RealSenseD435Camera
from bin_picking.config import (
    CameraConfig,
    DepthRepairConfig,
    PickOrderConfig,
    PipelineConfig,
    SegmentationConfig,
    SuctionGraspConfig,
)
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.visualization import (
    build_roadmap1_panel,
    save_roadmap1_outputs,
    show_roadmap1_window,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Complete Roadmap 1: Capture -> PromptDA -> UOIS-Net-3D -> Direct Visibility "
            "-> Centroid & Normal Suction Grasp."
        )
    )
    parser.add_argument(
        "--model",
        default="vits",
        help="PromptDA model alias ('vits', 'vitl') or Hugging Face repo ID. Default: vits.",
    )
    parser.add_argument(
        "--skip-depth-repair",
        action="store_true",
        help="Bypass PromptDA and feed filtered depth straight to UOIS-Net-3D.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device for PromptDA, UOIS-Net-3D, and visibility head. Default: auto.",
    )
    parser.add_argument(
        "--seg-backend",
        default="rfdetr_rgbd",
        choices=["rfdetr_rgbd", "dualstream_rgbd", "uois"],
        help="Phase 2A backend: 'rfdetr_rgbd' (P1), 'dualstream_rgbd' (P2), or 'uois' (MIT).",
    )
    parser.add_argument(
        "--seg-weights",
        default=None,
        help="Path to fine-tuned RF-DETR-RGBD checkpoint (.pt) for --seg-backend rfdetr_rgbd.",
    )
    parser.add_argument(
        "--rfdetr-variant",
        default="small",
        choices=["nano", "small", "medium", "large"],
        help="RF-DETR-Seg model size (default: small).",
    )
    parser.add_argument(
        "--seg-mode",
        default="rgbd_geom",
        choices=["rgb", "rgbd_rel", "rgbd_geom"],
        help="Input channels for RF-DETR-RGBD (restored automatically when --seg-weights is set). Default: rgbd_geom.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.45,
        help="Confidence threshold for RF-DETR-RGBD detections. Default: 0.45.",
    )
    parser.add_argument(
        "--tta",
        type=int,
        default=1,
        choices=[1, 2, 4],
        help="Stop-and-Shoot multi-view flip TTA (1=fast, 2=+hflip, 4=all flips w/ consensus voting).",
    )
    parser.add_argument(
        "--bg-depth",
        default=None,
        help="Path to 16-bit mm empty-pallet/conveyor reference depth PNG (0%% pallet false positives).",
    )
    parser.add_argument(
        "--save-empty-bg",
        default=None,
        help="Capture ONE empty-pallet/conveyor depth frame, save to this 16-bit PNG path, and exit.",
    )
    parser.add_argument(
        "--max-box-side-m",
        type=float,
        default=0.85,
        help="3D physical guardrail: maximum allowed carton side length in meters (rejects pallets). Default: 0.85.",
    )
    parser.add_argument(
        "--max-box-depth-m",
        type=float,
        default=2.50,
        help="3D physical guardrail: maximum working depth in meters (rejects walls/floor). Default: 2.50.",
    )
    parser.add_argument(
        "--no-physics-filter",
        action="store_true",
        help="Disable deterministic 3D physical size/depth/background guardrails.",
    )
    parser.add_argument(
        "--no-seam-split",
        action="store_true",
        help="Disable 3D depth-step seam splitter & cliff-bleed trimmer.",
    )
    parser.add_argument(
        "--uois-checkpoint-dir",
        default="checkpoints/uois",
        help="Directory holding UOIS-Net-3D checkpoints (when --seg-backend uois).",
    )
    parser.add_argument(
        "--no-rrn",
        action="store_true",
        help="Disable UOIS-Net-3D RGB Region Refinement Network (faster, depth-only DSN masks).",
    )
    parser.add_argument(
        "--visibility-weights",
        default=None,
        help="Optional path to a trained DirectVisibilityHead checkpoint (uses geometric 3D visibility if omitted).",
    )
    parser.add_argument(
        "--cup-radius-mm",
        type=float,
        default=25.0,
        help="Suction cup radius in millimeters (default: 25 mm = 50 mm cup diameter).",
    )
    parser.add_argument(
        "--max-tilt-deg",
        type=float,
        default=45.0,
        help="Maximum allowed box-surface tilt from camera axis in degrees. Default: 45.",
    )
    parser.add_argument(
        "--max-rmse-mm",
        type=float,
        default=8.0,
        help="Maximum allowed contact-patch planarity RMSE in mm. Default: 8.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=848,
        help="RealSense stream width (D435 BKM default: 848).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="RealSense stream height (D435 BKM default: 480).",
    )
    parser.add_argument("--fps", type=int, default=30, help="RealSense FPS. Default: 30.")
    parser.add_argument(
        "--burst-frames",
        type=int,
        default=6,
        help="Stationary temporal filter burst length. Default: 6.",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Feed raw aligned depth into PromptDA instead of post-processed depth.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without hardware using RGB + 16-bit depth PNG.",
    )
    parser.add_argument(
        "--rgb-path",
        default="samples/image.jpg",
        help="RGB image path for --offline mode.",
    )
    parser.add_argument(
        "--depth-path",
        default="samples/arkit_depth.png",
        help="16-bit depth PNG path (mm) for --offline mode.",
    )
    parser.add_argument(
        "--save-dir",
        default="outputs",
        help="Directory to save outputs (empty string to skip saving). Default: outputs.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip OpenCV dashboard window.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip dummy warmup inferences (faster single-shot runs).",
    )
    return parser.parse_args()


def _fmt(value: float, scale: float = 1.0, unit: str = "") -> str:
    return "n/a" if not math.isfinite(value) else f"{value * scale:.1f}{unit}"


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
        segmentation=SegmentationConfig(
            backend=args.seg_backend,
            rfdetr_variant=args.rfdetr_variant,
            rfdetr_checkpoint=args.seg_weights if args.seg_backend == "rfdetr_rgbd" else None,
            dualstream_checkpoint=args.seg_weights if args.seg_backend == "dualstream_rgbd" else None,
            geometry_mode=args.seg_mode,
            score_threshold=args.score_threshold,
            tta_views=args.tta,
            background_depth_path=args.bg_depth,
            max_box_side_m=args.max_box_side_m,
            max_box_depth_m=args.max_box_depth_m,
            enable_3d_physics_filter=not args.no_physics_filter,
            enable_seam_split=not args.no_seam_split,
            checkpoint_dir=args.uois_checkpoint_dir,
            device=args.device,
            use_rrn=not args.no_rrn,
        ),
        pick_order=PickOrderConfig(
            weights_path=args.visibility_weights,
            device=args.device,
        ),
        suction_grasp=SuctionGraspConfig(
            suction_cup_radius_m=args.cup_radius_mm / 1000.0,
            max_tilt_deg=args.max_tilt_deg,
            max_planarity_rmse_m=args.max_rmse_mm / 1000.0,
        ),
    )

    if args.offline:
        is_default = (
            args.rgb_path == "samples/image.jpg" and args.depth_path == "samples/arkit_depth.png"
        )
        camera = OfflineSampleCamera(
            args.rgb_path,
            args.depth_path,
            auto_download_defaults=is_default,
        )
    else:
        camera = RealSenseD435Camera(pipeline_cfg.camera)

    pipeline = Roadmap1Pipeline(config=pipeline_cfg, camera=camera)
    try:
        if args.save_empty_bg:
            pipeline.start(
                warmup_inference=not args.no_warmup,
                full_pipeline=False,
                skip_depth_repair=args.skip_depth_repair,
            )
            p1 = pipeline.capture_and_repair_once(skip_depth_repair=args.skip_depth_repair)
            dep = p1.repair.repaired_depth_m if p1.repair.is_metric else p1.frame.filtered_depth_m
            out_bg = Path(args.save_empty_bg)
            out_bg.parent.mkdir(parents=True, exist_ok=True)
            bg_mm = np.clip(np.round(dep * 1000.0), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(out_bg), bg_mm)
            print(f"Saved empty-pallet reference depth map ({bg_mm.shape[1]}x{bg_mm.shape[0]}) to: {out_bg.resolve()}")
            return

        pipeline.start(
            warmup_inference=not args.no_warmup,
            full_pipeline=True,
            skip_depth_repair=args.skip_depth_repair,
        )
        result = pipeline.run_once(skip_depth_repair=args.skip_depth_repair)
    finally:
        pipeline.stop()

    q = result.quality
    s = result.segmentation
    p = result.pick_order

    print("\n=== Roadmap 1 | Complete Pipeline Summary ===")
    print(f"Source        : {result.frame.source}")
    print(f"Resolution    : {result.frame.intrinsics.width}x{result.frame.intrinsics.height}")
    print(f"Phase 1 Depth : {result.repair.model_id} ({result.repair.device}) | "
          f"{result.repair.total_ms:.1f} ms | status={q.status.value}")
    print(f"  Raw CPC     : {q.raw_cpc_ratio * 100:.1f}% (med {q.raw_median_m:.3f} m) | "
          f"Repaired CPC: {q.repaired_cpc_ratio * 100:.1f}% (med {q.repaired_median_m:.3f} m)")
    print(f"  Repair check: median |err| {_fmt(q.repair_median_abs_error_m, 1000.0, ' mm')} | "
          f"inconsistent {_fmt(q.repair_inconsistent_ratio, 100.0, '%')} | "
          f"implausible-near {_fmt(q.repair_implausible_ratio, 100.0, '%')}")
    for warn in q.warnings:
        print(f"  [WARNING] {warn}")

    print(f"Phase 2A Seg  : {s.model_name} ({s.device}) | "
          f"{s.num_instances} carton(s) | {s.total_ms:.1f} ms")
    print(f"Phase 2B Rank : Direct Visibility ({p.method}) | {p.inference_ms:.1f} ms | "
          f"order={p.ranked_instance_ids}")

    print(f"Phase 3 Grasp : {len(result.suction_poses)} candidate pose(s) (centroid + PCA normal)")
    for rank_idx, pose in enumerate(result.suction_poses, start=1):
        status_tag = "GRASPABLE" if pose.is_graspable else f"REJECTED ({'; '.join(pose.rejection_reasons)})"
        m = p.metrics.get(pose.instance_id, {})
        print(
            f"  #{rank_idx} [id={pose.instance_id}] vis={pose.visibility_score:.3f} "
            f"(unocc={m.get('unoccluded_ratio', 1.0):.2f}, top={m.get('top_layer_score', 1.0):.2f}) | "
            f"xyz=({pose.position_cam_m[0]:+.3f}, {pose.position_cam_m[1]:+.3f}, {pose.position_cam_m[2]:.3f}) m | "
            f"n=({pose.normal_cam[0]:+.3f}, {pose.normal_cam[1]:+.3f}, {pose.normal_cam[2]:+.3f}) | "
            f"tilt={pose.tilt_deg:.1f} deg | rmse={pose.planarity_rmse_m * 1000:.2f} mm | "
            f"raw_cpc={pose.patch_cpc * 100:.0f}% | {status_tag}"
        )

    best = result.best_grasp
    if best is not None:
        print(
            f"\n>>> BEST PICK : id={best.instance_id} at "
            f"({best.position_cam_m[0]:+.4f}, {best.position_cam_m[1]:+.4f}, {best.position_cam_m[2]:.4f}) m, "
            f"normal=({best.normal_cam[0]:+.4f}, {best.normal_cam[1]:+.4f}, {best.normal_cam[2]:+.4f})"
        )
    else:
        print("\n>>> BEST PICK : None (no graspable carton passed all checks)")

    panel = None
    if args.save_dir or not args.no_display:
        panel = build_roadmap1_panel(result)

    if args.save_dir:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = save_roadmap1_outputs(
            result, Path(args.save_dir) / f"roadmap1_{stamp}", panel=panel
        )
        print(f"Saved outputs : {saved_path.resolve()}")

    if not args.no_display:
        show_roadmap1_window(result, panel=panel)


if __name__ == "__main__":
    main()
