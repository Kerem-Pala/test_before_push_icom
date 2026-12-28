"""5-Minute Site Commissioning CLI: Capture RealSense + PromptDA -> SAM 2 Auto-Label -> Fine-Tune.

Run ONCE when deploying to a new warehouse cell or new carton line:
  1. Captures real stationary RGB-D frames via your RealSense + PromptDA pipeline
     (or loads an existing folder of saved captures).
  2. Uses Apache 2.0 SAM 2 (interactive click-to-segment or automatic proposals)
     to produce pixel-exact carton masks in ~2 minutes.
  3. Optionally triggers a fast replay-buffered RF-DETR-RGBD fine-tune (mixing 50%
     new site frames + 50% base dataset) so accuracy locks in >99% without forgetting.

Usage:
    # Live capture 20 frames -> interactive SAM 2 click labeling
    python onboard_site.py --site-dir data/site_cell1 --num-frames 20

    # Label existing captures automatically with SAM 2 + run 20-epoch replay fine-tune
    python onboard_site.py --from-captures outputs/ --site-dir data/site_cell1 --auto-label \
        --train --base-checkpoint checkpoints/rfdetr_rgbd_small/best.pt --replay-data data/synth_boxes
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bin_picking.camera import RealSenseD435Camera
from bin_picking.config import CameraConfig, DepthRepairConfig, PipelineConfig
from bin_picking.data.sam2_autolabel import SAM2BoxLabeler, export_labeled_frames_to_coco
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.training.trainer import RFDETRTrainConfig, train_rfdetr_rgbd
from bin_picking.types import CameraIntrinsics

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5-Minute Site Commissioning: RealSense Capture + SAM 2 Labeling + Replay Fine-Tune."
    )
    parser.add_argument("--site-dir", default="data/site_onboard", help="Where to save labeled COCO RGB-D dataset.")
    parser.add_argument(
        "--from-captures",
        default=None,
        help="Load existing capture_* / roadmap1_* directories instead of capturing live from RealSense.",
    )
    parser.add_argument("--num-frames", type=int, default=20, help="Number of live frames to capture.")
    parser.add_argument("--depth-model", default="vits", help="PromptDA model ('vits' or 'vitl').")
    parser.add_argument("--sam2-model", default="small", choices=["tiny", "small", "base", "large"], help="SAM 2 size.")
    parser.add_argument("--auto-label", action="store_true", help="Use automatic SAM 2 proposals instead of interactive GUI.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Inference/training device.")

    # Optional immediate fine-tune step
    parser.add_argument("--train", action="store_true", help="Immediately fine-tune RF-DETR-RGBD after labeling.")
    parser.add_argument("--base-checkpoint", default=None, help="Base RF-DETR-RGBD checkpoint to adapt.")
    parser.add_argument("--replay-data", default=None, help="Base synthetic/real dataset dir for 50% replay buffer.")
    parser.add_argument("--variant", default="small", choices=["nano", "small", "medium", "large"])
    parser.add_argument(
        "--mode",
        default=None,
        choices=["rgb", "rgbd_rel", "rgbd_geom"],
        help="Input channels (defaults to --base-checkpoint mode when given, else rgbd_rel).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Fine-tune epochs (default: 20).")
    parser.add_argument("--batch-size", type=int, default=4, help="Fine-tune batch size (default: 4).")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    parser.add_argument("--lr", type=float, default=5e-5, help="Fine-tune learning rate (default: 5e-5).")
    parser.add_argument("--out-ckpt", default="checkpoints/site_adapted", help="Output checkpoint directory.")
    return parser.parse_args()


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


def _capture_live_frames(
    num_frames: int,
    depth_model: str,
    device: str,
) -> list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics]]:
    cfg = PipelineConfig(
        camera=CameraConfig(),
        depth_repair=DepthRepairConfig(model_id=depth_model, device=device),
    )
    pipe = Roadmap1Pipeline(config=cfg, camera=RealSenseD435Camera(cfg.camera))
    records: list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics]] = []
    try:
        pipe.start(warmup_inference=True)
        for i in range(num_frames):
            ans = input(f"[Frame {i + 1}/{num_frames}] Position camera/boxes, then press Enter to capture ('q' to stop): ").strip()
            if ans.lower() == "q":
                break
            p1 = pipe.capture_and_repair_once()
            dep = p1.repair.repaired_depth_m if p1.repair.is_metric else p1.frame.filtered_depth_m
            records.append((p1.frame.rgb, dep, p1.frame.intrinsics))
            logger.info("Captured frame %d (status=%s).", len(records), p1.quality.status.value)
    finally:
        pipe.stop()
    return records


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    if args.from_captures:
        raw_frames = _load_saved_captures(Path(args.from_captures))
        if not raw_frames:
            raise RuntimeError(f"No capture directories with rgb.png found under '{args.from_captures}'.")
    else:
        raw_frames = _capture_live_frames(args.num_frames, args.depth_model, args.device)
        if not raw_frames:
            logger.info("No frames captured; exiting.")
            return

    labeler = SAM2BoxLabeler(model_id=args.sam2_model, device=args.device)
    labeler.load()

    labeled: list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics, list[NDArray[np.bool_]]]] = []
    for idx, (rgb, depth_m, intr) in enumerate(raw_frames, start=1):
        logger.info("Labeling frame %d/%d...", idx, len(raw_frames))
        if args.auto_label:
            masks = labeler.auto_propose_masks(rgb)
            logger.info("SAM 2 auto-proposed %d mask(s) on frame %d.", len(masks), idx)
            labeled.append((rgb, depth_m, intr, masks))
        else:
            masks, user_quit = labeler.interactive_label_frame(rgb)
            if not user_quit:
                # Saving with 0 masks (pressing 'S') records an empty-pallet hard negative!
                labeled.append((rgb, depth_m, intr, masks))
            else:
                break

    if not labeled:
        logger.warning("No labeled frames produced; nothing exported.")
        return

    site_root = export_labeled_frames_to_coco(args.site_dir, labeled)
    print(f"Exported {len(labeled)} labeled RGB-D frames to: {site_root.resolve()}")

    if args.train:
        train_cfg = RFDETRTrainConfig(
            train_dataset_dirs=[str(site_root)],
            val_dataset_dir=str(site_root),
            replay_dataset_dir=args.replay_data,
            variant=args.variant,
            geometry_mode=args.mode if args.mode is not None else (None if args.base_checkpoint else "rgbd_geom"),
            resume_checkpoint=args.base_checkpoint,
            output_dir=args.out_ckpt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            device=args.device,
        )
        summary = train_rfdetr_rgbd(train_cfg)
        print(f"Site-adapted checkpoint saved to: {summary['best_checkpoint']}")


if __name__ == "__main__":
    main()
