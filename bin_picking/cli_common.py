"""Shared CLI helpers for ``pipeline1_rfdetr.py``, ``pipeline2_dualstream.py``, and ``pipeline3_hyperseg.py``.

Eliminates duplicated camera setup, empty-pallet background calibration, SAM 2 site capture/labeling,
and Roadmap 1 summary printing across all three encapsulated single-file pipeline entry points.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bin_picking.camera import OfflineSampleCamera, RealSenseD435Camera
from bin_picking.config import (
    CameraConfig,
    DepthRepairConfig,
    PickOrderConfig,
    PipelineConfig,
    SegmentationConfig,
    SuctionGraspConfig,
)
from bin_picking.data.sam2_autolabel import SAM2BoxLabeler, export_labeled_frames_to_coco
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.types import CameraIntrinsics, Roadmap1Output
from bin_picking.visualization import (
    build_roadmap1_panel,
    save_roadmap1_outputs,
    show_roadmap1_window,
)

logger = logging.getLogger(__name__)


def add_common_run_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared camera, PromptDA, 3D guardrails, TTA, and output flags."""
    parser.add_argument("--weights", default=None, help="Path to trained checkpoint (best.pt).")
    parser.add_argument("--score-threshold", type=float, default=0.45, help="Detection score threshold (default: 0.45).")
    parser.add_argument("--tta", type=int, default=1, choices=[1, 2, 4], help="Stop-and-Shoot flip TTA (1, 2, or 4).")
    parser.add_argument("--bg-depth", default=None, help="16-bit mm empty-pallet depth PNG (0%% pallet FPs).")
    parser.add_argument("--max-box-side-m", type=float, default=0.85, help="Max carton side in meters (default: 0.85).")
    parser.add_argument("--max-box-depth-m", type=float, default=2.50, help="Max working depth in meters (default: 2.50).")
    parser.add_argument("--no-physics-filter", action="store_true", help="Disable 3D physical guardrails.")
    parser.add_argument("--no-seam-split", action="store_true", help="Disable 3D seam splitting & rim trimming.")
    parser.add_argument("--depth-model", default="vits", help="PromptDA model ('vits' or 'vitl').")
    parser.add_argument("--skip-depth-repair", action="store_true", help="Bypass PromptDA (use filtered depth).")
    parser.add_argument("--cup-radius-mm", type=float, default=25.0, help="Suction cup radius in mm (default: 25).")
    parser.add_argument("--width", type=int, default=848, help="RealSense width (D435 BKM default: 848).")
    parser.add_argument("--height", type=int, default=480, help="RealSense height (D435 BKM default: 480).")
    parser.add_argument("--fps", type=int, default=30, help="RealSense FPS (default: 30).")
    parser.add_argument("--offline", action="store_true", help="Run without camera using RGB + depth PNG.")
    parser.add_argument("--rgb-path", default="samples/image.jpg", help="RGB path for --offline mode.")
    parser.add_argument("--depth-path", default="samples/arkit_depth.png", help="16-bit mm depth PNG for --offline.")
    parser.add_argument("--save-dir", default="outputs", help="Output folder (empty string skips saving).")
    parser.add_argument("--no-display", action="store_true", help="Skip OpenCV dashboard window.")
    parser.add_argument("--no-warmup", action="store_true", help="Skip GPU warmup inference.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device.")


def add_common_calibrate_bg_args(parser: argparse.ArgumentParser) -> None:
    """Attach flags for 1-second empty-pallet / empty-conveyor reference depth calibration."""
    parser.add_argument("--out", default="cell1_empty_bg.png", help="Output 16-bit mm PNG path.")
    parser.add_argument("--depth-model", default="vits", help="PromptDA model ('vits' or 'vitl').")
    parser.add_argument("--skip-depth-repair", action="store_true", help="Use filtered D435 depth without PromptDA.")
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--offline", action="store_true", help="Calibrate from offline RGB+depth files.")
    parser.add_argument("--rgb-path", default="samples/image.jpg")
    parser.add_argument("--depth-path", default="samples/arkit_depth.png")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])


def add_common_onboard_args(parser: argparse.ArgumentParser, default_lr: float = 5e-5) -> None:
    """Attach flags for 5-minute SAM 2 site capture/labeling + replay-buffered fine-tune."""
    parser.add_argument("--site-dir", default="data/site_onboard", help="Output COCO RGB-D site dataset dir.")
    parser.add_argument("--from-captures", default=None, help="Load existing saved capture folder(s) instead of live D435.")
    parser.add_argument("--num-frames", type=int, default=25, help="Live RealSense frames to capture (default: 25).")
    parser.add_argument("--depth-model", default="vits", help="PromptDA model ('vits' or 'vitl').")
    parser.add_argument("--sam2-model", default="small", choices=["tiny", "small", "base", "large"])
    parser.add_argument("--auto-label", action="store_true", help="Auto-propose SAM 2 masks without GUI.")
    parser.add_argument("--train", action="store_true", help="Immediately run replay-buffered fine-tune after labeling.")
    parser.add_argument("--base-checkpoint", default=None, help="Base checkpoint to adapt on-site.")
    parser.add_argument("--replay-data", default=None, help="Base synthetic/real dataset dir for 50%% replay buffer.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=default_lr)
    parser.add_argument("--out-ckpt", default="checkpoints/site_adapted", help="Adapted checkpoint directory.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])


def make_camera(args: argparse.Namespace) -> OfflineSampleCamera | RealSenseD435Camera:
    if getattr(args, "offline", False):
        is_default = (
            args.rgb_path == "samples/image.jpg" and args.depth_path == "samples/arkit_depth.png"
        )
        return OfflineSampleCamera(args.rgb_path, args.depth_path, auto_download_defaults=is_default)
    return RealSenseD435Camera(
        CameraConfig(width=args.width, height=args.height, fps=args.fps)
    )


def run_calibrate_empty_bg(args: argparse.Namespace) -> Path:
    """Capture ONE stationary empty-pallet/conveyor depth map and save as 16-bit mm PNG."""
    cfg = PipelineConfig(
        camera=CameraConfig(width=args.width, height=args.height, fps=args.fps),
        depth_repair=DepthRepairConfig(model_id=args.depth_model, device=args.device),
    )
    pipe = Roadmap1Pipeline(config=cfg, camera=make_camera(args))
    try:
        pipe.start(warmup_inference=False, full_pipeline=False, skip_depth_repair=args.skip_depth_repair)
        p1 = pipe.capture_and_repair_once(skip_depth_repair=args.skip_depth_repair)
        dep = p1.repair.repaired_depth_m if p1.repair.is_metric else p1.frame.filtered_depth_m
    finally:
        pipe.stop()

    out_bg = Path(args.out)
    out_bg.parent.mkdir(parents=True, exist_ok=True)
    bg_mm = np.clip(np.round(dep * 1000.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(out_bg), bg_mm)
    print(f"Saved empty-pallet reference depth map ({bg_mm.shape[1]}x{bg_mm.shape[0]}) to: {out_bg.resolve()}")
    return out_bg


def _load_saved_captures(root: Path) -> list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics]]:
    records: list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics]] = []
    dirs = [root] if (root / "rgb.png").is_file() else sorted(p for p in root.iterdir() if (p / "rgb.png").is_file())
    for d in dirs:
        bgr = cv2.imread(str(d / "rgb.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        depth_m: Optional[NDArray[np.float32]] = None
        for dname in ("repaired_depth_mm.png", "filtered_depth_mm.png", "raw_depth_mm.png"):
            dp = d / dname
            if dp.is_file():
                raw = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if raw is not None:
                    depth_m = raw.astype(np.float32) * 0.001
                    break
        meta_path = d / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            intr = CameraIntrinsics(**meta["intrinsics"])
        else:
            f = float(max(h, w)) * 0.95
            intr = CameraIntrinsics(w, h, f, f, w * 0.5, h * 0.5)
        records.append((rgb, depth_m, intr))
    return records


def run_sam2_site_capture_and_label(args: argparse.Namespace) -> Optional[Path]:
    """Capture live D435 frames (or load saved captures), label with Apache 2.0 SAM 2, export COCO RGB-D."""
    if args.from_captures:
        raw_frames = _load_saved_captures(Path(args.from_captures))
        if not raw_frames:
            raise RuntimeError(f"No capture folders with rgb.png found under '{args.from_captures}'.")
    else:
        cfg = PipelineConfig(
            camera=CameraConfig(),
            depth_repair=DepthRepairConfig(model_id=args.depth_model, device=args.device),
        )
        pipe = Roadmap1Pipeline(config=cfg, camera=RealSenseD435Camera(cfg.camera))
        raw_frames = []
        try:
            pipe.start(warmup_inference=True)
            for i in range(args.num_frames):
                ans = input(
                    f"[Frame {i + 1}/{args.num_frames}] Position boxes/camera, Enter to capture ('q' to stop): "
                ).strip()
                if ans.lower() == "q":
                    break
                p1 = pipe.capture_and_repair_once()
                dep = p1.repair.repaired_depth_m if p1.repair.is_metric else p1.frame.filtered_depth_m
                raw_frames.append((p1.frame.rgb, dep, p1.frame.intrinsics))
        finally:
            pipe.stop()
        if not raw_frames:
            return None

    labeler = SAM2BoxLabeler(model_id=args.sam2_model, device=args.device)
    labeler.load()
    labeled = []
    for idx, (rgb, depth_m, intr) in enumerate(raw_frames, start=1):
        logger.info("SAM 2 labeling frame %d/%d...", idx, len(raw_frames))
        if args.auto_label:
            masks = labeler.auto_propose_masks(rgb)
            labeled.append((rgb, depth_m, intr, masks))
        else:
            masks, user_quit = labeler.interactive_label_frame(rgb)
            if not user_quit:
                # Saving with 0 masks (pressing 'S') records an empty-pallet hard negative!
                labeled.append((rgb, depth_m, intr, masks))
            else:
                break

    if not labeled:
        return None
    site_root = export_labeled_frames_to_coco(args.site_dir, labeled)
    print(f"Exported {len(labeled)} SAM 2 labeled RGB-D frame(s) to: {site_root.resolve()}")
    return site_root


def execute_and_report_pipeline(
    args: argparse.Namespace,
    seg_cfg: SegmentationConfig,
    tag: str,
) -> Roadmap1Output:
    """Run full Roadmap 1 end-to-end with ``seg_cfg``, print summary, save & optionally display."""
    pipe_cfg = PipelineConfig(
        camera=CameraConfig(width=args.width, height=args.height, fps=args.fps),
        depth_repair=DepthRepairConfig(model_id=args.depth_model, device=args.device),
        segmentation=seg_cfg,
        pick_order=PickOrderConfig(device=args.device),
        suction_grasp=SuctionGraspConfig(suction_cup_radius_m=args.cup_radius_mm / 1000.0),
    )
    pipe = Roadmap1Pipeline(config=pipe_cfg, camera=make_camera(args))
    try:
        pipe.start(
            warmup_inference=not args.no_warmup,
            full_pipeline=True,
            skip_depth_repair=args.skip_depth_repair,
        )
        result = pipe.run_once(skip_depth_repair=args.skip_depth_repair)
    finally:
        pipe.stop()

    q, s, p = result.quality, result.segmentation, result.pick_order
    print(f"\n=== {tag} | Complete Pipeline Summary ===")
    print(f"Source        : {result.frame.source} ({result.frame.intrinsics.width}x{result.frame.intrinsics.height})")
    print(f"Phase 1 Depth : {result.repair.model_id} | {result.repair.total_ms:.1f} ms | status={q.status.value}")
    print(f"Phase 2A Seg  : {s.model_name} ({s.device}) | {s.num_instances} carton(s) | "
          f"inf={s.inference_ms:.1f} ms | total={s.total_ms:.1f} ms")
    print(f"Phase 2B Rank : Direct Visibility ({p.method}) | order={p.ranked_instance_ids[:8]}")
    best = result.best_grasp
    if best is not None:
        print(
            f">>> BEST PICK : id={best.instance_id} @ "
            f"({best.position_cam_m[0]:+.3f}, {best.position_cam_m[1]:+.3f}, {best.position_cam_m[2]:.3f}) m | "
            f"tilt={best.tilt_deg:.1f} deg | rmse={best.planarity_rmse_m * 1000:.2f} mm"
        )
    else:
        print(">>> BEST PICK : None (no graspable carton passed all checks)")

    panel = build_roadmap1_panel(result) if (args.save_dir or not args.no_display) else None
    if args.save_dir:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved = save_roadmap1_outputs(result, Path(args.save_dir) / f"{tag.lower()}_{stamp}", panel=panel)
        print(f"Saved outputs : {saved.resolve()}")
    if not args.no_display:
        show_roadmap1_window(result, window_name=f"{tag} Dashboard", panel=panel)
    return result
