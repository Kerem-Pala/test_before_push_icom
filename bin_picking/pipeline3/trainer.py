"""Pure-PyTorch Trainer for Pipeline 3 (``HyperSegRGBDNet``: Cascade Hybrid RGB-D Net).

Trains on the unified ``RGBDCocoDataset`` + ``MixedReplayDataset`` with:
- Dual Modality Dropout (15% RGB-blackout + 18% depth dropout -> lighting-proof 3D geometry!)
- Differential AdamW LR: pretrained ResNet backbone body at ``0.25x lr``, while zero-init 8-ch
  ``backbone.conv1`` + ``geom_side`` + ``RepPAN`` + ``AIFI`` + ``DFL`` + ``CascadeBoxMaskHead``
  train at full ``lr = 8e-4``!
- Rectangular multi-scale training (preserves native D435 aspect ratio)
- Ampere ``bfloat16`` AMP + EMA + Cosine warmup + exact COCO Box/Mask mAP50, mAP50-95, and
  ``Empty-BG FP/img`` validation metrics.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from bin_picking.data.coco_rgbd import (
    MixedReplayDataset,
    RGBDCocoDataset,
    collate_rfdetr_batch,
    dataloader_worker_init,
    evaluate_instance_segmentation,
)
from bin_picking.pipeline2.trainer import (
    _cxcywh_norm_to_xyxy_px,
    _resize_batch_rect_multiscale,
    _update_ema,
)
from bin_picking.pipeline3.loss import HyperSegLoss
from bin_picking.pipeline3.model import (
    HyperSegRGBDNet,
    build_hyperseg_model,
    decode_hyperseg_outputs,
    save_hyperseg_checkpoint,
)
from bin_picking.utils import make_progress_bar, preferred_amp_dtype, resolve_torch_device

logger = logging.getLogger(__name__)


@dataclass
class HyperSegTrainConfig:
    """Hyperparameters for Pipeline 3 HyperSeg-RGBD training & site commissioning."""

    train_dataset_dirs: list[str]
    val_dataset_dir: Optional[str] = None
    replay_dataset_dir: Optional[str] = None
    replay_site_ratio: float = 0.50

    variant: str = "base"  # "turbo" (ResNet18 ~7ms), "base" (ResNet34 ~10ms), "pro" (ResNet34 @ 640x480)
    geometry_mode: Optional[str] = "rgbd_dual"  # 8ch: 3 RGB + 5 Geometry (rel_depth, nx, ny, nz, 3d_edge)
    input_hw: Optional[tuple[int, int]] = None  # None -> variant default
    num_classes: int = 1
    rel_depth_clip_m: float = 0.15

    resume_checkpoint: Optional[str] = None
    pretrained_backbone: bool = True

    output_dir: str = "checkpoints/p3_hyperseg"
    epochs: int = 30
    batch_size: int = 8  # Fits RTX A4000 16GB easily; use 4-8 on RTX 3060 6GB
    grad_accum_steps: int = 2
    lr: float = 8e-4
    backbone_lr_scale: float = 0.25  # Pretrained ResNet body @ 2e-4; 8ch stem & fresh Cascade/RepPAN @ 8e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.5
    grad_clip_norm: float = 10.0
    ema_decay: float = 0.993
    multi_scale: bool = True
    augment_train: bool = True
    depth_dropout_prob: float = 0.18
    rgb_dropout_prob: float = 0.15  # 15% RGB blackout forces razor-sharp dark-light 3D segmentation!
    use_amp: bool = True
    eval_every: int = 1
    score_threshold_eval: float = 0.05
    box_nms_iou_eval: float = 0.55
    num_workers: int = 4
    device: str = "auto"
    seed: int = 42


def _build_p3_param_groups(
    model: HyperSegRGBDNet,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Keep zero-init 8-ch stem (backbone.conv1) at FULL lr so depth/normal weights learn fast!
        is_pretrained_body = name.startswith("backbone.") and not name.startswith("backbone.conv1")
        p_lr = lr * backbone_lr_scale if is_pretrained_body else lr
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or "bn" in name.lower()
            or "norm" in name.lower()
            or "rbr_id" in name.lower()
        )
        p_wd = 0.0 if no_decay else weight_decay
        groups.setdefault((p_lr, p_wd), []).append(param)
    return [{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in groups.items()]


@torch.inference_mode()
def evaluate_hyperseg_on_loader(
    model: HyperSegRGBDNet,
    val_loader: DataLoader,
    device: str,
    amp_dtype: Optional[torch.dtype],
    score_threshold: float = 0.05,
    box_nms_iou: float = 0.55,
) -> dict[str, float]:
    """Run validation and compute exact COCO Box/Mask mAP50, mAP50-95, and Empty-BG FP/img."""
    was_training = model.training
    model.eval()
    preds_all: list[dict[str, Any]] = []
    gts_all: list[dict[str, Any]] = []

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )

    val_pbar = make_progress_bar(val_loader, desc="  [P3] Val", unit="batch", leave=False)
    for images, targets in val_pbar:
        images = images.to(device, non_blocking=True)
        ih, iw = int(images.shape[-2]), int(images.shape[-1])
        with amp_ctx:
            outputs = model(images, return_aux=False)
            results = decode_hyperseg_outputs(
                outputs,
                target_sizes_hw=[(ih, iw)] * images.shape[0],
                model=model,
                score_threshold=score_threshold,
                box_nms_iou=box_nms_iou,
            )
        for res_dict, tgt in zip(results, targets):
            preds_all.append(
                {
                    "boxes": res_dict["boxes"].detach().float().cpu().numpy(),
                    "masks": res_dict["masks"].detach().cpu().numpy().astype(bool),
                    "scores": res_dict["scores"].detach().float().cpu().numpy(),
                    "labels": res_dict["labels"].detach().cpu().numpy(),
                }
            )
            gts_all.append(
                {
                    "boxes": _cxcywh_norm_to_xyxy_px(tgt["boxes"].numpy(), ih, iw),
                    "masks": tgt["masks"].numpy().astype(bool),
                    "labels": tgt["labels"].numpy(),
                }
            )

    val_pbar.close()
    if was_training:
        model.train()

    metrics = evaluate_instance_segmentation(preds_all, gts_all)
    empty_fp_counts = [
        int(np.count_nonzero(p["scores"] >= 0.45))
        for p, g in zip(preds_all, gts_all)
        if g["boxes"].shape[0] == 0
    ]
    if empty_fp_counts:
        metrics["empty_bg_fp_per_img"] = float(np.mean(empty_fp_counts))
    return metrics


def train_hyperseg_rgbd(cfg: HyperSegTrainConfig) -> dict[str, Any]:
    """Run complete Pipeline 3 HyperSeg-RGBD training or site commissioning."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = resolve_torch_device(cfg.device, component="HyperSeg-RGBD Trainer", log_selection=True)
    amp_dtype = preferred_amp_dtype(device) if cfg.use_amp else None
    use_grad_scaler = amp_dtype == torch.float16

    model, meta = build_hyperseg_model(
        variant=cfg.variant,
        geometry_mode=cfg.geometry_mode,
        num_classes=cfg.num_classes,
        input_hw=cfg.input_hw,
        device=device,
        checkpoint_path=cfg.resume_checkpoint,
        pretrained_backbone=cfg.pretrained_backbone,
        rel_depth_clip_m=cfg.rel_depth_clip_m,
        deploy=False,
    )
    ih, iw = int(meta["input_hw"][0]), int(meta["input_hw"][1])
    geom_mode = str(meta["geometry_mode"])

    criterion = HyperSegLoss().to(device)
    eff_rgb_drop = cfg.rgb_dropout_prob if geom_mode != "rgb" else 0.0

    primary_sets = [
        RGBDCocoDataset(
            d,
            split="train",
            resolution=(ih, iw),
            geometry_mode=geom_mode,
            rel_depth_clip_m=cfg.rel_depth_clip_m,
            augment=cfg.augment_train,
            depth_dropout_prob=cfg.depth_dropout_prob,
            rgb_dropout_prob=eff_rgb_drop,
            single_class=(cfg.num_classes == 1),
            seed=cfg.seed,
        )
        for d in cfg.train_dataset_dirs
    ]
    primary_ds: Dataset = primary_sets[0] if len(primary_sets) == 1 else ConcatDataset(primary_sets)

    if cfg.replay_dataset_dir:
        replay_ds = RGBDCocoDataset(
            cfg.replay_dataset_dir,
            split="train",
            resolution=(ih, iw),
            geometry_mode=geom_mode,
            rel_depth_clip_m=cfg.rel_depth_clip_m,
            augment=cfg.augment_train,
            depth_dropout_prob=cfg.depth_dropout_prob,
            rgb_dropout_prob=eff_rgb_drop,
            single_class=(cfg.num_classes == 1),
            seed=cfg.seed + 101,
        )
        train_ds: Dataset = MixedReplayDataset(
            site_dataset=primary_ds,
            replay_dataset=replay_ds,
            site_ratio=cfg.replay_site_ratio,
        )
        logger.info(
            "Pipeline 3 Replay buffer active: %d site + %d replay frames (site_ratio=%.2f, %d steps/epoch).",
            len(primary_ds),
            len(replay_ds),
            cfg.replay_site_ratio,
            len(train_ds),
        )
    else:
        train_ds = primary_ds

    val_dir = cfg.val_dataset_dir or cfg.train_dataset_dirs[0]
    val_ds: Optional[RGBDCocoDataset] = None
    try:
        val_ds = RGBDCocoDataset(
            val_dir,
            split="val",
            resolution=(ih, iw),
            geometry_mode=geom_mode,
            rel_depth_clip_m=cfg.rel_depth_clip_m,
            augment=False,
            single_class=(cfg.num_classes == 1),
        )
    except FileNotFoundError:
        logger.warning("No 'val' split found under '%s'; skipping validation mAP.", val_dir)

    pin = device.startswith("cuda")
    train_workers = max(0, int(cfg.num_workers)) if len(train_ds) >= 64 else 0
    val_workers = (
        max(0, min(int(cfg.num_workers), 4))
        if (val_ds is not None and len(val_ds) >= 64)
        else 0
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, max(1, len(train_ds))),
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin,
        collate_fn=collate_rfdetr_batch,
        drop_last=False,
        persistent_workers=(train_workers > 0),
        prefetch_factor=(2 if train_workers > 0 else None),
        worker_init_fn=(dataloader_worker_init if train_workers > 0 else None),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(cfg.batch_size, max(1, len(val_ds))),
            shuffle=False,
            num_workers=val_workers,
            pin_memory=pin,
            collate_fn=collate_rfdetr_batch,
            persistent_workers=(val_workers > 0),
            prefetch_factor=(2 if val_workers > 0 else None),
            worker_init_fn=(dataloader_worker_init if val_workers > 0 else None),
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    param_groups = _build_p3_param_groups(model, cfg.lr, cfg.backbone_lr_scale, cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    ms_candidates = sorted(
        {
            (
                max(256, int(round(ih * sc / 32.0)) * 32),
                max(256, int(round(iw * sc / 32.0)) * 32),
            )
            for sc in (0.80, 0.90, 1.00, 1.07)
        }
    )
    ms_rng = np.random.default_rng(cfg.seed + 888)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps)))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(round(cfg.warmup_epochs * steps_per_epoch))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema_model = copy.deepcopy(model).eval() if cfg.ema_decay > 0.0 else None

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history: list[dict[str, Any]] = []
    global_step = 0

    logger.info(
        "Starting Pipeline 3 HyperSeg-RGBD training | variant=%s mode=%s (%dx%d, multi_scale=%s) | "
        "lr=%.1e (bb=%.1e) | rgb_drop=%.2f dep_drop=%.2f | device=%s amp=%s | train=%d val=%d epochs=%d batch=%dx%d",
        meta["variant"],
        geom_mode,
        iw,
        ih,
        ms_candidates if cfg.multi_scale else False,
        cfg.lr,
        cfg.lr * cfg.backbone_lr_scale,
        eff_rgb_drop,
        cfg.depth_dropout_prob,
        device,
        amp_dtype,
        len(train_ds),
        len(val_ds) if val_ds is not None else 0,
        cfg.epochs,
        cfg.batch_size,
        cfg.grad_accum_steps,
    )

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_parts = {"cls": 0.0, "box": 0.0, "mask": 0.0, "aux": 0.0}
        n_batches = 0
        accum = max(1, cfg.grad_accum_steps)
        pbar = make_progress_bar(
            train_loader,
            desc=f"[P3] Epoch {epoch:02d}/{cfg.epochs:02d}",
            unit="batch",
            leave=False,
        )

        for b_idx, (images, targets) in enumerate(pbar):
            images = images.to(device, non_blocking=pin)
            targets_dev = [{k: v.to(device, non_blocking=pin) for k, v in t.items()} for t in targets]

            if cfg.multi_scale and len(ms_candidates) > 1:
                pick_hw = ms_candidates[int(ms_rng.integers(0, len(ms_candidates)))]
                images, targets_dev = _resize_batch_rect_multiscale(images, targets_dev, pick_hw)

            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(images, return_aux=True)
                loss_dict = criterion(outputs, targets_dev, model=model)
                loss = loss_dict["total"]

            if not torch.isfinite(loss):
                logger.warning("Non-finite loss at epoch %d batch %d; skipping batch.", epoch, b_idx)
                optimizer.zero_grad(set_to_none=True)
                continue

            window_start = (b_idx // accum) * accum
            denom = min(accum, len(train_loader) - window_start)
            scaled_loss = loss / float(denom)

            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(loss.detach().item())
            running_parts["cls"] += float(loss_dict["loss_cls"].item())
            running_parts["box"] += float(loss_dict["loss_box"].item())
            running_parts["mask"] += float(loss_dict["loss_mask"].item())
            running_parts["aux"] += float(loss_dict["loss_aux_fg"].item() + loss_dict["loss_aux_edge"].item())
            n_batches += 1

            is_step = ((b_idx + 1) % accum == 0) or ((b_idx + 1) == len(train_loader))
            if is_step:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                if cfg.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if ema_model is not None:
                    eff_decay = min(cfg.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    _update_ema(ema_model, model, eff_decay)

            pbar.set_postfix(
                loss=f"{running_loss / max(1, n_batches):.3f}",
                lr=f"{max(g['lr'] for g in optimizer.param_groups):.1e}",
                refresh=False,
            )

        pbar.close()

        avg_loss = running_loss / max(1, n_batches)
        ep_sec = time.perf_counter() - t_ep
        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": float(max(g["lr"] for g in optimizer.param_groups)),
            "seconds": round(ep_sec, 2),
        }

        eval_model = ema_model if (ema_model is not None and global_step >= 10) else model
        if val_loader is not None and (epoch % max(1, cfg.eval_every) == 0 or epoch == cfg.epochs):
            metrics = evaluate_hyperseg_on_loader(
                eval_model,
                val_loader,
                device=device,
                amp_dtype=amp_dtype,
                score_threshold=cfg.score_threshold_eval,
                box_nms_iou=cfg.box_nms_iou_eval,
            )
            ep_rec.update({k: round(v, 4) for k, v in metrics.items()})
            score = 0.7 * metrics["mask_map50_95"] + 0.3 * metrics["mask_map50"]
            if score >= best_score:
                best_score = score
                save_hyperseg_checkpoint(
                    out_dir / "best.pt",
                    eval_model,
                    meta,
                    extra={"epoch": epoch, "metrics": metrics},
                )
            bg_fp_str = (
                f" | Empty-BG FP/img={metrics['empty_bg_fp_per_img']:.2f}"
                if "empty_bg_fp_per_img" in metrics
                else ""
            )
            logger.info(
                "Epoch %03d/%03d (%.1fs) | loss=%.4f (cls=%.2f box=%.2f msk=%.2f aux=%.2f) | "
                "Box mAP50=%.2f%% (50-95=%.2f%%) | Mask mAP50=%.2f%% | Mask mAP50-95=%.2f%%%s",
                epoch,
                cfg.epochs,
                ep_sec,
                avg_loss,
                running_parts["cls"] / max(1, n_batches),
                running_parts["box"] / max(1, n_batches),
                running_parts["mask"] / max(1, n_batches),
                running_parts["aux"] / max(1, n_batches),
                metrics["box_map50"] * 100.0,
                metrics["box_map50_95"] * 100.0,
                metrics["mask_map50"] * 100.0,
                metrics["mask_map50_95"] * 100.0,
                bg_fp_str,
            )
        else:
            logger.info(
                "Epoch %03d/%03d (%.1fs) | loss=%.4f (cls=%.2f box=%.2f msk=%.2f aux=%.2f)",
                epoch,
                cfg.epochs,
                ep_sec,
                avg_loss,
                running_parts["cls"] / max(1, n_batches),
                running_parts["box"] / max(1, n_batches),
                running_parts["mask"] / max(1, n_batches),
                running_parts["aux"] / max(1, n_batches),
            )

        save_hyperseg_checkpoint(out_dir / "last.pt", eval_model, meta, extra={"epoch": epoch})
        if val_loader is None:
            save_hyperseg_checkpoint(out_dir / "best.pt", eval_model, meta, extra={"epoch": epoch})
        history.append(ep_rec)

    summary = {
        "config": asdict(cfg),
        "meta": meta,
        "best_checkpoint": str((out_dir / "best.pt").resolve()),
        "last_checkpoint": str((out_dir / "last.pt").resolve()),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
