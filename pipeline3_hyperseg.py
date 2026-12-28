"""PIPELINE 3 (Single-File Entry Point): Ultra-Fast Commercial-Safe HyperSeg-RGBD.

Built for MAXIMUM SPEED + MAXIMUM ACCURACY (ResNet + 5-ch Geometry + deploy-folded RepPAN +
AIFI Global Transformer + DFL Boxes + Stage-2 Cascade Box Refiner + Stride-2/4 3D-Guided Mask Head,
100% BSD-3 + Own IP — zero AGPL):

    # 1. Train Pipeline 3 on RTX A4000 (8-ch: 3 RGB + 5 Pure-3D Geometry)
    python pipeline3_hyperseg.py train --train-data data/synth_boxes --variant base --epochs 35 --out checkpoints/p3_hyperseg

    # 2. Maximum-FPS segmentation-only live/offline run (skips PromptDA & pickup stages!)
    python pipeline3_hyperseg.py run --weights checkpoints/p3_hyperseg/best.pt --fast-seg

    # 3. Full Roadmap 1 run with 3D guardrails & optional empty-pallet calibration
    python pipeline3_hyperseg.py calibrate-bg --out cell1_empty_bg.png
    python pipeline3_hyperseg.py run --weights checkpoints/p3_hyperseg/best.pt --bg-depth cell1_empty_bg.png

    # 4. 5-Minute Site Commissioning (capture D435 -> SAM 2 label -> replay fine-tune)
    python pipeline3_hyperseg.py onboard --site-dir data/site_cell1 --train --base-checkpoint checkpoints/p3_hyperseg/best.pt --replay-data data/synth_boxes --out-ckpt checkpoints/p3_site
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from bin_picking.cli_common import (
    add_common_calibrate_bg_args,
    add_common_onboard_args,
    add_common_run_args,
    execute_and_report_pipeline,
    make_camera,
    run_calibrate_empty_bg,
    run_sam2_site_capture_and_label,
)
from bin_picking.config import SegmentationConfig
from bin_picking.pipeline3.segmenter import HyperSegRGBDSegmenter
from bin_picking.pipeline3.trainer import HyperSegTrainConfig, train_hyperseg_rgbd
from bin_picking.types import DepthRepairResult
from bin_picking.visualization import render_segmentation_overlay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline 3 (HyperSeg-RGBD: Fast Cascade Hybrid + 5ch 3D Geom + AIFI): train | run | onboard | calibrate-bg"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_tr = sub.add_parser("train", help="Train Pipeline 3 (HyperSeg-RGBD) on COCO / COCO-RGBD datasets.")
    p_tr.add_argument("--train-data", nargs="+", required=True, help="One or more COCO / COCO-RGBD dirs.")
    p_tr.add_argument("--val-data", default=None, help="Validation dir (defaults to first --train-data).")
    p_tr.add_argument("--replay-data", default=None, help="Optional replay buffer dir for site commissioning.")
    p_tr.add_argument("--site-ratio", type=float, default=0.50)
    p_tr.add_argument(
        "--variant",
        default="base",
        choices=["turbo", "base", "pro"],
        help="turbo (ResNet18 ~7-8ms), base (ResNet34 ~10-12ms, default), pro (ResNet34 @ 640x480).",
    )
    p_tr.add_argument(
        "--input-hw",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Native rectangular input resolution (multiples of 32; default: 384 512).",
    )
    p_tr.add_argument("--resume", default=None, help="Existing Pipeline 3 checkpoint to resume/fine-tune.")
    p_tr.add_argument("--out", default="checkpoints/p3_hyperseg", help="Output checkpoint directory.")
    p_tr.add_argument("--epochs", type=int, default=35)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=8e-4)
    p_tr.add_argument("--backbone-lr-scale", type=float, default=0.25)
    p_tr.add_argument("--warmup-epochs", type=float, default=1.5)
    p_tr.add_argument("--depth-dropout", type=float, default=0.18)
    p_tr.add_argument("--rgb-dropout", type=float, default=0.15, help="Blackout RGB prob (hardens dark lighting).")
    p_tr.add_argument("--no-multi-scale", action="store_true")
    p_tr.add_argument("--eval-every", type=int, default=1)
    p_tr.add_argument("--num-workers", type=int, default=0)
    p_tr.add_argument("--no-amp", action="store_true")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_tr.add_argument("--seed", type=int, default=42)

    # --- run ---
    p_run = sub.add_parser("run", help="Run Pipeline 3 live on RealSense D435 or --offline.")
    add_common_run_args(p_run)
    p_run.add_argument("--variant", default="base", choices=["turbo", "base", "pro"])
    p_run.add_argument("--input-hw", type=int, nargs=2, default=None, metavar=("H", "W"))
    p_run.add_argument(
        "--fast-seg",
        action="store_true",
        help="Max-speed segmentation-only mode (bypasses PromptDA & pickup stages; pure filtered D435 -> HyperSeg!).",
    )

    # --- onboard ---
    p_onb = sub.add_parser("onboard", help="5-minute site capture + SAM 2 labeling + Pipeline 3 fine-tune.")
    add_common_onboard_args(p_onb, default_lr=2e-4)
    p_onb.add_argument("--variant", default="base", choices=["turbo", "base", "pro"])
    p_onb.add_argument("--input-hw", type=int, nargs=2, default=None, metavar=("H", "W"))

    # --- calibrate-bg ---
    p_bg = sub.add_parser("calibrate-bg", help="Capture 1-second empty-pallet reference depth PNG.")
    add_common_calibrate_bg_args(p_bg)

    return parser


def _run_fast_seg_only(args: argparse.Namespace, seg_cfg: SegmentationConfig) -> None:
    """Blistering-fast segmentation-only execution (skips PromptDA, visibility, and suction stages)."""
    cam = make_camera(args)
    seg = HyperSegRGBDSegmenter(seg_cfg)
    cam.start()
    try:
        if not args.no_warmup:
            seg.warmup((args.height, args.width))
        frame = cam.capture_frame()
    finally:
        cam.stop()

    depth_passthrough = DepthRepairResult(
        repaired_depth_m=frame.filtered_depth_m,
        model_id="filtered_passthrough",
        device=seg.device,
        inference_ms=0.0,
        total_ms=0.0,
        is_metric=True,
        prompt_valid_ratio=float((frame.filtered_depth_m > 0.0).mean()),
    )
    res = seg.segment(frame, depth_passthrough)
    print(
        f"\n[Pipeline 3 FAST-SEG] {res.num_instances} carton(s) detected | "
        f"model={res.model_name} | GPU inf={res.inference_ms:.2f} ms ({1000.0/max(res.inference_ms,1e-3):.1f} FPS) | "
        f"total={res.total_ms:.1f} ms"
    )
    vis = render_segmentation_overlay(frame.rgb, res, pick_order=None)
    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_dir / "hyperseg_fast_seg.png"
        cv2.imwrite(str(out_img), vis)
        print(f"Saved overlay -> {out_img.resolve()}")
    if not args.no_display:
        cv2.imshow("Pipeline 3 (HyperSeg-RGBD) Fast Segmentation", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args()

    if args.command == "train":
        ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
        cfg = HyperSegTrainConfig(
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
        summary = train_hyperseg_rgbd(cfg)
        print(f"\n[Pipeline 3] Training Complete -> {summary['best_checkpoint']}")
        if summary["history"]:
            print(f"[Pipeline 3] Final epoch: {summary['history'][-1]}")

    elif args.command == "run":
        ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
        seg_cfg = SegmentationConfig(
            backend="hyperseg_rgbd",
            hyperseg_variant=args.variant,
            hyperseg_checkpoint=args.weights,
            hyperseg_input_hw=ihw,
            score_threshold=args.score_threshold,
            tta_views=args.tta,
            background_depth_path=args.bg_depth,
            max_box_side_m=args.max_box_side_m,
            max_box_depth_m=args.max_box_depth_m,
            enable_3d_physics_filter=not args.no_physics_filter,
            enable_seam_split=not args.no_seam_split,
            device=args.device,
        )
        if args.fast_seg:
            _run_fast_seg_only(args, seg_cfg)
        else:
            execute_and_report_pipeline(args, seg_cfg, tag="Pipeline3_HyperSeg")

    elif args.command == "onboard":
        site_root = run_sam2_site_capture_and_label(args)
        if site_root is not None and args.train:
            ihw = (int(args.input_hw[0]), int(args.input_hw[1])) if args.input_hw else None
            summary = train_hyperseg_rgbd(
                HyperSegTrainConfig(
                    train_dataset_dirs=[str(site_root)],
                    val_dataset_dir=str(site_root),
                    replay_dataset_dir=args.replay_data,
                    variant=args.variant,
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
            print(f"\n[Pipeline 3] Site-adapted checkpoint -> {summary['best_checkpoint']}")

    elif args.command == "calibrate-bg":
        run_calibrate_empty_bg(args)


if __name__ == "__main__":
    main()
