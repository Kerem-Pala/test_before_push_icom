"""PIPELINE 2 (Single-File Entry Point): Commercial-Safe Dual-Stream Cross-Gated RGB-D CNN.

One clean file to train, run, site-onboard (SAM 2), or calibrate empty-pallet background
for Pipeline 2 (Decoupled ConvNeXt/ResNet34 RGB + 5-ch Pure-Geometry Pyramid + Cross-Modal
Gating + Native 480x640 Stride-4 Prototypes + Task-Aligned Anchor-Free Head):

    # 1. Train Pipeline 2 on RTX A4000 (8-ch: 3 RGB + 5 Pure-Geometry w/ 3D seam edges)
    python pipeline2_dualstream.py train --train-data data/synth_boxes_v2 --variant base --epochs 25 --out checkpoints/p2_dualstream

    # 2. Calibrate 1-second empty-pallet background depth map
    python pipeline2_dualstream.py calibrate-bg --out cell1_empty_bg.png

    # 3. 5-Minute Site Commissioning (capture D435 -> SAM 2 label -> replay fine-tune)
    python pipeline2_dualstream.py onboard --site-dir data/site_cell1 --train --base-checkpoint checkpoints/p2_dualstream/best.pt --replay-data data/synth_boxes_v2 --out-ckpt checkpoints/p2_site

    # 4. Run live D435 (or --offline) inference with 4-view TTA + 3D guardrails
    python pipeline2_dualstream.py run --weights checkpoints/p2_site/best.pt --tta 4 --bg-depth cell1_empty_bg.png
"""

from __future__ import annotations

import argparse
import logging

from bin_picking.cli_common import (
    add_common_calibrate_bg_args,
    add_common_onboard_args,
    add_common_run_args,
    execute_and_report_pipeline,
    run_calibrate_empty_bg,
    run_sam2_site_capture_and_label,
)
from bin_picking.config import SegmentationConfig
from bin_picking.pipeline2.trainer import DualStreamTrainConfig, train_dualstream_rgbd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline 2 (Dual-Stream Cross-Gated RGB-D CNN): train | run | onboard | calibrate-bg"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_tr = sub.add_parser("train", help="Train Pipeline 2 (DualStream-RGBD) on COCO / COCO-RGBD datasets.")
    p_tr.add_argument("--train-data", nargs="+", required=True, help="One or more COCO / COCO-RGBD dirs.")
    p_tr.add_argument("--val-data", default=None, help="Validation dir (defaults to first --train-data).")
    p_tr.add_argument("--replay-data", default=None, help="Optional replay buffer dir for site commissioning.")
    p_tr.add_argument("--site-ratio", type=float, default=0.50)
    p_tr.add_argument(
        "--variant",
        default="base",
        choices=["lite", "base", "large"],
        help="lite (ResNet34 ~11ms), base (ConvNeXt-Tiny ~16ms, default), large (ConvNeXt-Small).",
    )
    p_tr.add_argument(
        "--input-hw",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Native rectangular input resolution (multiples of 32; default: 480 640).",
    )
    p_tr.add_argument("--resume", default=None, help="Existing Pipeline 2 checkpoint to resume/fine-tune.")
    p_tr.add_argument("--out", default="checkpoints/p2_dualstream", help="Output checkpoint directory.")
    p_tr.add_argument("--epochs", type=int, default=25)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=8e-4)
    p_tr.add_argument("--backbone-lr-scale", type=float, default=0.25)
    p_tr.add_argument("--warmup-epochs", type=float, default=1.5)
    p_tr.add_argument("--depth-dropout", type=float, default=0.18)
    p_tr.add_argument("--rgb-dropout", type=float, default=0.12, help="Blackout RGB prob (trains lighting-proof geometry!).")
    p_tr.add_argument("--no-multi-scale", action="store_true")
    p_tr.add_argument("--eval-every", type=int, default=1)
    p_tr.add_argument("--num-workers", type=int, default=0)
    p_tr.add_argument("--no-amp", action="store_true")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_tr.add_argument("--seed", type=int, default=42)

    # --- run ---
    p_run = sub.add_parser("run", help="Run Pipeline 2 live on RealSense D435 or --offline.")
    add_common_run_args(p_run)
    p_run.add_argument("--variant", default="base", choices=["lite", "base", "large"])
    p_run.add_argument("--input-hw", type=int, nargs=2, default=None, metavar=("H", "W"))

    # --- onboard ---
    p_onb = sub.add_parser("onboard", help="5-minute site capture + SAM 2 labeling + Pipeline 2 fine-tune.")
    add_common_onboard_args(p_onb, default_lr=2e-4)
    p_onb.add_argument("--variant", default="base", choices=["lite", "base", "large"])
    p_onb.add_argument("--input-hw", type=int, nargs=2, default=None, metavar=("H", "W"))

    # --- calibrate-bg ---
    p_bg = sub.add_parser("calibrate-bg", help="Capture 1-second empty-pallet reference depth PNG.")
    add_common_calibrate_bg_args(p_bg)

    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args()

    if args.command == "train":
        ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
        cfg = DualStreamTrainConfig(
            train_dataset_dirs=args.train_data,
            val_dataset_dir=args.val_data,
            replay_dataset_dir=args.replay_data,
            replay_site_ratio=args.site_ratio,
            variant=args.variant,
            input_hw=ihw,
            resume_checkpoint=args.resume,
            output_dir=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            backbone_lr_scale=args.backbone_lr_scale,
            warmup_epochs=args.warmup_epochs,
            depth_dropout_prob=args.depth_dropout,
            rgb_dropout_prob=args.rgb_dropout,
            multi_scale=not args.no_multi_scale,
            use_amp=not args.no_amp,
            eval_every=args.eval_every,
            num_workers=args.num_workers,
            device=args.device,
            seed=args.seed,
        )
        summary = train_dualstream_rgbd(cfg)
        print(f"\n[Pipeline 2] Training Complete -> {summary['best_checkpoint']}")
        if summary["history"]:
            print(f"[Pipeline 2] Final epoch: {summary['history'][-1]}")

    elif args.command == "run":
        ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
        seg_cfg = SegmentationConfig(
            backend="dualstream_rgbd",
            dualstream_variant=args.variant,
            dualstream_checkpoint=args.weights,
            dualstream_input_hw=ihw,
            score_threshold=args.score_threshold,
            tta_views=args.tta,
            background_depth_path=args.bg_depth,
            max_box_side_m=args.max_box_side_m,
            max_box_depth_m=args.max_box_depth_m,
            enable_3d_physics_filter=not args.no_physics_filter,
            enable_seam_split=not args.no_seam_split,
            device=args.device,
        )
        execute_and_report_pipeline(args, seg_cfg, tag="Pipeline2_DualStream")

    elif args.command == "onboard":
        site_root = run_sam2_site_capture_and_label(args)
        if site_root is not None and args.train:
            ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
            summary = train_dualstream_rgbd(
                DualStreamTrainConfig(
                    train_dataset_dirs=[str(site_root)],
                    val_dataset_dir=str(site_root),
                    replay_dataset_dir=args.replay_data,
                    variant=args.variant,
                    geometry_mode=None if args.base_checkpoint else "rgbd_dual",
                    input_hw=ihw,
                    resume_checkpoint=args.base_checkpoint,
                    output_dir=args.out_ckpt,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum,
                    lr=args.lr,
                    device=args.device,
                )
            )
            print(f"\n[Pipeline 2] Site-adapted checkpoint -> {summary['best_checkpoint']}")

    elif args.command == "calibrate-bg":
        run_calibrate_empty_bg(args)


if __name__ == "__main__":
    main()
