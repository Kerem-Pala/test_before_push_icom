"""PIPELINE 1 (Single-File Entry Point): Apache 2.0 RF-DETR-RGBD (DINOv2 Transformer).

One clean file to train, run, site-onboard (SAM 2), or calibrate empty-pallet background
for Pipeline 1 without hunting across multiple scripts:

    # 1. Train Pipeline 1 on RTX A4000 (7-ch RGB + Rel-Depth + 3D Normals)
    python pipeline1_rfdetr.py train --train-data data/synth_boxes_v2 --variant small --epochs 30 --out checkpoints/p1_rfdetr

    # 2. Calibrate 1-second empty-pallet background depth map
    python pipeline1_rfdetr.py calibrate-bg --out cell1_empty_bg.png

    # 3. 5-Minute Site Commissioning (capture D435 -> SAM 2 label -> replay fine-tune)
    python pipeline1_rfdetr.py onboard --site-dir data/site_cell1 --train --base-checkpoint checkpoints/p1_rfdetr/best.pt --replay-data data/synth_boxes_v2 --out-ckpt checkpoints/p1_site

    # 4. Run live D435 (or --offline) inference with 4-view TTA + 3D guardrails
    python pipeline1_rfdetr.py run --weights checkpoints/p1_site/best.pt --tta 4 --bg-depth cell1_empty_bg.png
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
from bin_picking.training.trainer import RFDETRTrainConfig, train_rfdetr_rgbd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline 1 (Apache 2.0 RF-DETR-RGBD DINOv2): train | run | onboard | calibrate-bg"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_tr = sub.add_parser("train", help="Train Pipeline 1 (RF-DETR-RGBD) on COCO / COCO-RGBD datasets.")
    p_tr.add_argument("--train-data", nargs="+", required=True, help="One or more COCO / COCO-RGBD dirs.")
    p_tr.add_argument("--val-data", default=None, help="Validation dir (defaults to first --train-data).")
    p_tr.add_argument("--replay-data", default=None, help="Optional replay buffer dir for site commissioning.")
    p_tr.add_argument("--site-ratio", type=float, default=0.50)
    p_tr.add_argument("--variant", default="small", choices=["nano", "small", "medium", "large"])
    p_tr.add_argument("--mode", default="rgbd_geom", choices=["rgb", "rgbd_rel", "rgbd_geom"])
    p_tr.add_argument("--resolution", type=int, default=None)
    p_tr.add_argument("--resume", default=None, help="Checkpoint to resume or expand (3ch -> 4/7ch).")
    p_tr.add_argument("--out", default="checkpoints/p1_rfdetr", help="Output checkpoint directory.")
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--lr-encoder", type=float, default=None)
    p_tr.add_argument("--warmup-epochs", type=float, default=1.5)
    p_tr.add_argument("--depth-dropout", type=float, default=0.20)
    p_tr.add_argument("--rgb-dropout", type=float, default=0.08, help="Blackout RGB prob (hardens dark lighting).")
    p_tr.add_argument("--no-multi-scale", action="store_true")
    p_tr.add_argument("--eval-every", type=int, default=1)
    p_tr.add_argument("--num-workers", type=int, default=4)
    p_tr.add_argument("--no-amp", action="store_true")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_tr.add_argument("--seed", type=int, default=42)

    # --- run ---
    p_run = sub.add_parser("run", help="Run Pipeline 1 live on RealSense D435 or --offline.")
    add_common_run_args(p_run)
    p_run.add_argument("--variant", default="small", choices=["nano", "small", "medium", "large"])
    p_run.add_argument("--mode", default="rgbd_geom", choices=["rgb", "rgbd_rel", "rgbd_geom"])

    # --- onboard ---
    p_onb = sub.add_parser("onboard", help="5-minute site capture + SAM 2 labeling + Pipeline 1 fine-tune.")
    add_common_onboard_args(p_onb)
    p_onb.add_argument("--variant", default="small", choices=["nano", "small", "medium", "large"])
    p_onb.add_argument("--mode", default=None, choices=["rgb", "rgbd_rel", "rgbd_geom"])

    # --- calibrate-bg ---
    p_bg = sub.add_parser("calibrate-bg", help="Capture 1-second empty-pallet reference depth PNG.")
    add_common_calibrate_bg_args(p_bg)

    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args()

    if args.command == "train":
        cfg = RFDETRTrainConfig(
            train_dataset_dirs=args.train_data,
            val_dataset_dir=args.val_data,
            replay_dataset_dir=args.replay_data,
            replay_site_ratio=args.site_ratio,
            variant=args.variant,
            geometry_mode=args.mode,
            resolution=args.resolution,
            resume_checkpoint=args.resume,
            output_dir=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            lr_encoder=args.lr_encoder,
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
        summary = train_rfdetr_rgbd(cfg)
        print(f"\n[Pipeline 1] Training Complete -> {summary['best_checkpoint']}")
        if summary["history"]:
            print(f"[Pipeline 1] Final epoch: {summary['history'][-1]}")

    elif args.command == "run":
        seg_cfg = SegmentationConfig(
            backend="rfdetr_rgbd",
            rfdetr_variant=args.variant,
            rfdetr_checkpoint=args.weights,
            geometry_mode=args.mode,
            score_threshold=args.score_threshold,
            tta_views=args.tta,
            background_depth_path=args.bg_depth,
            max_box_side_m=args.max_box_side_m,
            max_box_depth_m=args.max_box_depth_m,
            enable_3d_physics_filter=not args.no_physics_filter,
            enable_seam_split=not args.no_seam_split,
            device=args.device,
        )
        execute_and_report_pipeline(args, seg_cfg, tag="Pipeline1_RFDETR")

    elif args.command == "onboard":
        site_root = run_sam2_site_capture_and_label(args)
        if site_root is not None and args.train:
            summary = train_rfdetr_rgbd(
                RFDETRTrainConfig(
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
            )
            print(f"\n[Pipeline 1] Site-adapted checkpoint -> {summary['best_checkpoint']}")

    elif args.command == "calibrate-bg":
        run_calibrate_empty_bg(args)


if __name__ == "__main__":
    main()
