"""Train Apache 2.0 RF-DETR-RGBD carton instance segmentation (RTX A4000 / RTX 3060 / CPU).

Examples:
    # Stage 1 (optional): Pretrain 3-ch RGB on CC-BY-4.0 Roboflow cardboard datasets
    python train_rfdetr_rgbd.py --train-data data/roboflow_cartons --mode rgb --variant small --epochs 30 --out checkpoints/stage1_rgb

    # Stage 2: Train 4-ch RGB-D (or 7-ch RGB-D+Normals) on synthetic + real RGB-D data
    # (automatically zero-init expands a Stage 1 3-ch checkpoint if --resume is passed!)
    python train_rfdetr_rgbd.py --train-data data/synth_boxes --mode rgbd_rel --variant small --epochs 40 --batch-size 8 --out checkpoints/rfdetr_rgbd_small

    # Stage 3: 5-minute Site Commissioning fine-tune with 50% base replay buffer (no forgetting)
    python train_rfdetr_rgbd.py --train-data data/site_cell1 --replay-data data/synth_boxes --resume checkpoints/rfdetr_rgbd_small/best.pt --epochs 20 --lr 5e-5 --out checkpoints/site_cell1
"""

from __future__ import annotations

import argparse
import logging

from bin_picking.training.trainer import RFDETRTrainConfig, train_rfdetr_rgbd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Apache 2.0 RF-DETR-Seg with distance-invariant RGB-D / Geometry fusion."
    )
    parser.add_argument(
        "--train-data",
        nargs="+",
        required=True,
        help="One or more COCO / COCO-RGBD dataset directories (merged for training).",
    )
    parser.add_argument(
        "--val-data",
        default=None,
        help="Validation dataset directory (defaults to val split of first --train-data).",
    )
    parser.add_argument(
        "--replay-data",
        default=None,
        help="Optional base dataset directory used as replay buffer during site commissioning.",
    )
    parser.add_argument(
        "--site-ratio",
        type=float,
        default=0.50,
        help="Fraction of batches sampled from --train-data when --replay-data is set. Default: 0.50.",
    )
    parser.add_argument(
        "--variant",
        default="small",
        choices=["nano", "small", "medium", "large"],
        help="Apache 2.0 RF-DETR-Seg size (nano=312px, small=384px, medium=432px, large=504px). Default: small.",
    )
    parser.add_argument(
        "--mode",
        default="rgbd_geom",
        choices=["rgb", "rgbd_rel", "rgbd_geom"],
        help="Input channels: rgb (3ch), rgbd_rel (4ch RGB+rel-depth), rgbd_geom (7ch RGB+rel-depth+normals, default).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Override square input resolution (must be divisible by patch_size * num_windows).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to an existing RF-DETR-RGBD checkpoint (supports 3ch -> 4ch/7ch transfer).",
    )
    parser.add_argument("--out", default="checkpoints/rfdetr_rgbd", help="Output checkpoint directory.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs. Default: 30.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Micro-batch size (8 for RTX A4000 16GB, 4 for RTX 3060 6GB). Default: 8.",
    )
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps. Default: 2.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base head/neck learning rate. Default: 1e-4.")
    parser.add_argument(
        "--lr-encoder",
        type=float,
        default=None,
        help="DINOv2 top-layer LR (official RF-DETR default: 1.5 * lr with layer decay 0.8).",
    )
    parser.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=None,
        help="Optional multiplier for lr-encoder (leave unset for official 1.5x RF-DETR layer-decay recipe).",
    )
    parser.add_argument("--warmup-epochs", type=float, default=1.5, help="Linear warmup epochs. Default: 1.5.")
    parser.add_argument("--depth-dropout", type=float, default=0.20, help="Random depth dropout prob. Default: 0.20.")
    parser.add_argument("--no-multi-scale", action="store_true", help="Disable per-batch multi-scale training.")
    parser.add_argument("--eval-every", type=int, default=1, help="Validate every N epochs.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 safest on Windows).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Training device.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision (bf16/fp16).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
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
        backbone_lr_scale=args.backbone_lr_scale,
        warmup_epochs=args.warmup_epochs,
        depth_dropout_prob=args.depth_dropout,
        multi_scale=not args.no_multi_scale,
        use_amp=not args.no_amp,
        eval_every=args.eval_every,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
    )
    summary = train_rfdetr_rgbd(cfg)
    print("\n=== RF-DETR-RGBD Training Complete ===")
    print(f"Best checkpoint : {summary['best_checkpoint']}")
    if summary["history"]:
        last = summary["history"][-1]
        print(f"Final epoch     : {last}")


if __name__ == "__main__":
    main()
