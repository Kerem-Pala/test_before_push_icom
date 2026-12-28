"""Pure-PyTorch Apache 2.0 RF-DETR-RGBD trainer (RTX A4000 / RTX 3060 / CPU).

Uses ``rfdetr``'s exact ``SetCriterion`` (Hungarian matching + IA-BCE + L1 + GIoU +
Point-Sampled Mask BCE + Mask Dice + auxiliary & encoder losses) without requiring
``pytorch-lightning`` or ``rfdetr[train]`` (avoiding numpy 2.x / opencv-headless conflicts).

Supports all 3 stages of the zero-domain-shift training recipe:
  - Stage 1: RGB-only pretraining on Roboflow / OpenImages CC-BY-4.0 datasets (``geometry_mode="rgb"``)
  - Stage 2: RGB-D training on synthetic + real RGB-D datasets (``geometry_mode="rgbd_rel"`` or ``"rgbd_geom"``),
             seamlessly expanding a Stage 1 3-ch checkpoint via zero-init extra channels
  - Stage 3: 5-minute Site Commissioning fine-tune mixing on-site captures + replay buffer
             (``replay_dataset_dir`` + ``site_ratio``) so zero catastrophic forgetting occurs.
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
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from bin_picking.data.coco_rgbd import (
    MixedReplayDataset,
    RGBDCocoDataset,
    collate_rfdetr_batch,
    dataloader_worker_init,
    evaluate_instance_segmentation,
)
from bin_picking.stages.rfdetr_rgbd import (
    build_rfdetr_rgbd_model,
    save_rfdetr_rgbd_checkpoint,
)
from bin_picking.utils import make_progress_bar, preferred_amp_dtype, resolve_torch_device

logger = logging.getLogger(__name__)


@dataclass
class RFDETRTrainConfig:
    """Hyperparameters for RF-DETR-RGBD training & site commissioning."""

    train_dataset_dirs: list[str]
    val_dataset_dir: Optional[str] = None
    replay_dataset_dir: Optional[str] = None
    replay_site_ratio: float = 0.50

    variant: str = "small"  # "nano" (312px), "small" (384px), "medium" (432px), "large" (504px)
    geometry_mode: Optional[str] = "rgbd_geom"  # None -> inherit from resume_checkpoint; else "rgb"/"rgbd_rel"/"rgbd_geom"
    resolution: Optional[int] = None  # None -> variant default
    num_classes: int = 1
    rel_depth_clip_m: float = 0.15

    resume_checkpoint: Optional[str] = None  # Start from Stage 1/2 checkpoint instead of COCO
    load_coco_pretrain: bool = True

    output_dir: str = "checkpoints/rfdetr_rgbd"
    epochs: int = 30
    batch_size: int = 8  # Fits RTX A4000 16GB easily for small@384; use 4 on RTX 3060 6GB
    grad_accum_steps: int = 2
    lr: float = 1e-4
    # Official RF-DETR recipe uses lr_encoder = 1.5x lr with ViT layer decay (0.8) instead of freezing DINOv2!
    lr_encoder: Optional[float] = None  # None -> 1.5 * lr (or lr * backbone_lr_scale if set)
    backbone_lr_scale: Optional[float] = None  # Optional override multiplier for lr_encoder
    lr_vit_layer_decay: float = 0.8
    lr_component_decay: float = 0.7
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.5
    grad_clip_norm: float = 0.1
    ema_decay: float = 0.993
    multi_scale: bool = True  # Per-batch multi-scale training (official RF-DETR recipe)
    augment_train: bool = True
    depth_dropout_prob: float = 0.20  # High dropout lets RGB-only real datasets + noisy depth fuse cleanly
    rgb_dropout_prob: float = 0.08  # Hardens 7-ch RF-DETR against dim/blackout warehouse lighting!
    use_amp: bool = True
    eval_every: int = 1
    score_threshold_eval: float = 0.05
    num_workers: int = 4
    device: str = "auto"
    seed: int = 42


def _build_param_groups(
    model: nn.Module,
    model_config: Any,
    lr: float,
    lr_encoder: float,
    lr_vit_layer_decay: float,
    lr_component_decay: float,
    weight_decay: float,
    in_channels: int,
) -> list[dict[str, Any]]:
    """Build official RF-DETR layer-wise DINOv2 + component LR parameter groups.

    Matches Roboflow's official ``SegmentationTrainConfig`` (``lr=1e-4``,
    ``lr_encoder=1.5e-4``, ``lr_vit_layer_decay=0.8``, ``lr_component_decay=0.7``)
    without importing ``pytorch_lightning``, AND keeps the newly expanded RGB-D
    ``patch_embeddings.projection`` at full ``max(lr, lr_encoder)`` so zero-init
    depth/normal channels learn rapidly from epoch 1.
    """
    backbone = model.backbone[0]  # type: ignore[index]
    lr_args = SimpleNamespace(
        lr=lr,
        lr_encoder=lr_encoder,
        lr_vit_layer_decay=lr_vit_layer_decay,
        lr_component_decay=lr_component_decay,
        weight_decay=weight_decay,
        out_feature_indexes=getattr(model_config, "out_feature_indexes", [3, 6, 9, 12]),
    )
    backbone_pairs: dict[str, dict[str, Any]] = {}
    if hasattr(backbone, "get_named_param_lr_pairs"):
        backbone_pairs = backbone.get_named_param_lr_pairs(lr_args, prefix="backbone.0")

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    stem_lr = max(lr, lr_encoder)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_rgbd_stem = in_channels > 3 and ("patch_embeddings.projection" in name)
        if is_rgbd_stem:
            p_lr = stem_lr
            p_wd = 0.0 if (param.ndim <= 1 or name.endswith(".bias")) else weight_decay
        elif name in backbone_pairs:
            p_lr = float(backbone_pairs[name]["lr"])
            p_wd = float(backbone_pairs[name].get("weight_decay", weight_decay))
        elif "transformer.decoder" in name:
            p_lr = lr * lr_component_decay
            p_wd = 0.0 if (param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()) else weight_decay
        else:
            p_lr = lr
            p_wd = (
                0.0
                if (
                    param.ndim <= 1
                    or name.endswith(".bias")
                    or "norm" in name.lower()
                    or "embed" in name.lower()
                    or "token" in name.lower()
                )
                else weight_decay
            )
        groups.setdefault((p_lr, p_wd), []).append(param)

    return [{"params": params, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), params in groups.items()]


def _resize_batch_multiscale(
    images: torch.Tensor,
    targets: list[dict[str, torch.Tensor]],
    new_res: int,
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Resize a training batch cleanly to ``new_res x new_res`` for multi-scale training."""
    if int(images.shape[-1]) == new_res:
        return images, targets
    images_rs = F.interpolate(images, size=(new_res, new_res), mode="bilinear", align_corners=False)
    # Re-normalize surface normal unit vectors on 7-channel RGB-D+Normals inputs where non-zero
    if images_rs.shape[1] == 7:
        normals = images_rs[:, 4:7]
        n_norm = normals.norm(dim=1, keepdim=True)
        images_rs = torch.cat(
            [
                images_rs[:, :4],
                torch.where(n_norm > 0.2, normals / n_norm.clamp_min(1e-6), torch.zeros_like(normals)),
            ],
            dim=1,
        )
    new_targets: list[dict[str, torch.Tensor]] = []
    sz_t = torch.tensor([new_res, new_res], dtype=torch.int64, device=images.device)
    for t in targets:
        nt = dict(t)
        m = t["masks"]
        if m.shape[0] > 0:
            nt["masks"] = (
                F.interpolate(m.unsqueeze(1).float(), size=(new_res, new_res), mode="nearest")
                .squeeze(1)
                .bool()
            )
        else:
            nt["masks"] = torch.zeros((0, new_res, new_res), dtype=torch.bool, device=images.device)
        nt["orig_size"] = sz_t
        nt["size"] = sz_t
        new_targets.append(nt)
    return images_rs, new_targets


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


def _cxcywh_norm_to_xyxy_px(boxes: NDArray[np.float32], res: int) -> NDArray[np.float32]:
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    cx, cy, w, h = boxes[:, 0] * res, boxes[:, 1] * res, boxes[:, 2] * res, boxes[:, 3] * res
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1).astype(np.float32)


@torch.inference_mode()
def evaluate_model_on_loader(
    model: nn.Module,
    postprocess: Any,
    val_loader: DataLoader,
    device: str,
    amp_dtype: Optional[torch.dtype],
    score_threshold: float = 0.05,
    num_fg_classes: int = 1,
) -> dict[str, float]:
    """Run validation and compute exact COCO Box/Mask mAP50 and mAP50-95."""
    was_training = model.training
    model.eval()
    preds_all: list[dict[str, Any]] = []
    gts_all: list[dict[str, Any]] = []

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )

    val_pbar = make_progress_bar(val_loader, desc="  [P1] Val", unit="batch", leave=False)
    for images, targets in val_pbar:
        images = images.to(device, non_blocking=True)
        res = int(images.shape[-1])
        target_sizes = torch.tensor(
            [[res, res]] * images.shape[0], dtype=torch.long, device=device
        )
        with amp_ctx:
            outputs = model(images)
        results = postprocess(outputs, target_sizes, score_threshold=score_threshold)

        for res_dict, tgt in zip(results, targets):
            scores = res_dict["scores"].detach().float().cpu().numpy()
            labels = res_dict["labels"].detach().cpu().numpy()
            boxes = res_dict["boxes"].detach().float().cpu().numpy()
            masks = res_dict["masks"].detach().cpu().numpy()
            if masks.ndim == 4:
                masks = masks[:, 0, :, :]

            keep = labels < num_fg_classes
            preds_all.append(
                {
                    "boxes": boxes[keep],
                    "masks": masks[keep].astype(bool),
                    "scores": scores[keep],
                    "labels": labels[keep],
                }
            )
            gts_all.append(
                {
                    "boxes": _cxcywh_norm_to_xyxy_px(tgt["boxes"].numpy(), res),
                    "masks": tgt["masks"].numpy().astype(bool),
                    "labels": tgt["labels"].numpy(),
                }
            )

    val_pbar.close()
    if was_training:
        model.train()
    metrics = evaluate_instance_segmentation(preds_all, gts_all)
    # Track false positives on hard-negative empty-pallet validation scenes (target: 0.0!)
    empty_fp_counts = [
        int(np.count_nonzero(p["scores"] >= 0.45))
        for p, g in zip(preds_all, gts_all)
        if g["boxes"].shape[0] == 0
    ]
    if empty_fp_counts:
        metrics["empty_bg_fp_per_img"] = float(np.mean(empty_fp_counts))
    return metrics


def train_rfdetr_rgbd(cfg: RFDETRTrainConfig) -> dict[str, Any]:
    """Run complete RF-DETR-RGBD training / site-commissioning and return training summary."""
    from rfdetr.config import SegmentationTrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = resolve_torch_device(cfg.device, component="RF-DETR-RGBD Trainer", log_selection=True)
    amp_dtype = preferred_amp_dtype(device) if cfg.use_amp else None
    use_grad_scaler = amp_dtype == torch.float16

    model, postprocess, model_config, meta = build_rfdetr_rgbd_model(
        variant=cfg.variant,
        geometry_mode=cfg.geometry_mode,
        num_classes=cfg.num_classes,
        resolution=cfg.resolution,
        device=device,
        checkpoint_path=cfg.resume_checkpoint,
        load_coco_pretrain=cfg.load_coco_pretrain,
        rel_depth_clip_m=cfg.rel_depth_clip_m,
    )
    res = int(meta["resolution"])
    geom_mode = str(meta["geometry_mode"])

    # Build rfdetr's exact Hungarian + IA-BCE + L1 + GIoU + Point-Sampled Mask BCE/Dice criterion
    rf_train_cfg = SegmentationTrainConfig(
        dataset_dir=".",
        output_dir=cfg.output_dir,
    )
    model_config_dev = model_config.model_copy(update={"device": device})
    criterion, _ = build_criterion_from_config(model_config_dev, rf_train_cfg)
    criterion = criterion.to(device)

    # Assemble training dataset(s) + optional replay buffer for site commissioning
    eff_rgb_drop = cfg.rgb_dropout_prob if geom_mode != "rgb" else 0.0
    primary_sets = [
        RGBDCocoDataset(
            d,
            split="train",
            resolution=res,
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
            resolution=res,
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
            "Replay buffer active: %d site frames + %d replay frames (site_ratio=%.2f, %d steps/epoch).",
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
            resolution=res,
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

    eff_lr_encoder = (
        float(cfg.lr_encoder)
        if cfg.lr_encoder is not None
        else (
            float(cfg.lr * cfg.backbone_lr_scale)
            if cfg.backbone_lr_scale is not None
            else float(cfg.lr * 1.5)
        )
    )
    param_groups = _build_param_groups(
        model,
        model_config,
        lr=cfg.lr,
        lr_encoder=eff_lr_encoder,
        lr_vit_layer_decay=cfg.lr_vit_layer_decay,
        lr_component_decay=cfg.lr_component_decay,
        weight_decay=cfg.weight_decay,
        in_channels=int(meta["in_channels"]),
    )
    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    # Multi-scale candidate resolutions (exact multiples of patch_size * num_windows)
    ms_divisor = int(model_config.patch_size) * int(model_config.num_windows)
    ms_sizes = sorted(
        {
            s
            for s in (res - 2 * ms_divisor, res - ms_divisor, res, res + ms_divisor, res + 2 * ms_divisor)
            if s >= max(240, res - 2 * ms_divisor)
        }
    )
    ms_rng = np.random.default_rng(cfg.seed + 777)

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
        "Starting RF-DETR-RGBD training | variant=%s mode=%s (%dch @ %dpx, multi_scale=%s) | "
        "lr=%.1e lr_enc=%.1e (vit_decay=%.2f) | device=%s amp=%s | train=%d val=%d epochs=%d batch=%dx%d",
        meta["variant"],
        geom_mode,
        meta["in_channels"],
        res,
        ms_sizes if cfg.multi_scale else False,
        cfg.lr,
        eff_lr_encoder,
        cfg.lr_vit_layer_decay,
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
        criterion.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        n_batches = 0
        accum = max(1, cfg.grad_accum_steps)
        pbar = make_progress_bar(
            train_loader,
            desc=f"[P1] Epoch {epoch:02d}/{cfg.epochs:02d}",
            unit="batch",
            leave=False,
        )

        for b_idx, (images, targets) in enumerate(pbar):
            images = images.to(device, non_blocking=pin)
            targets_dev = [{k: v.to(device, non_blocking=pin) for k, v in t.items()} for t in targets]

            if cfg.multi_scale and len(ms_sizes) > 1:
                batch_res = int(ms_sizes[int(ms_rng.integers(0, len(ms_sizes)))])
                images, targets_dev = _resize_batch_multiscale(images, targets_dev, batch_res)

            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(images)
                loss_dict = criterion(outputs, targets_dev)
                weight_dict = criterion.weight_dict
                loss = sum(
                    loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict
                )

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
                    # Ramp EMA decay smoothly during early steps so short runs track weights cleanly
                    eff_decay = min(cfg.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    _update_ema(ema_model, model, eff_decay)

            pbar.set_postfix(
                loss=f"{running_loss / max(1, n_batches):.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                refresh=False,
            )

        pbar.close()

        avg_loss = running_loss / max(1, n_batches)
        ep_sec = time.perf_counter() - t_ep
        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": round(ep_sec, 2),
        }

        eval_model = ema_model if (ema_model is not None and global_step >= 10) else model
        if val_loader is not None and (epoch % max(1, cfg.eval_every) == 0 or epoch == cfg.epochs):
            metrics = evaluate_model_on_loader(
                eval_model,
                postprocess,
                val_loader,
                device=device,
                amp_dtype=amp_dtype,
                score_threshold=cfg.score_threshold_eval,
                num_fg_classes=cfg.num_classes,
            )
            ep_rec.update({k: round(v, 4) for k, v in metrics.items()})
            score = 0.7 * metrics["mask_map50_95"] + 0.3 * metrics["mask_map50"]
            if score >= best_score:
                best_score = score
                save_rfdetr_rgbd_checkpoint(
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
                "Epoch %03d/%03d (%.1fs) | loss=%.4f | Box mAP50=%.2f%% | "
                "Mask mAP50=%.2f%% | Mask mAP50-95=%.2f%%%s",
                epoch,
                cfg.epochs,
                ep_sec,
                avg_loss,
                metrics["box_map50"] * 100.0,
                metrics["mask_map50"] * 100.0,
                metrics["mask_map50_95"] * 100.0,
                bg_fp_str,
            )
        else:
            logger.info("Epoch %03d/%03d (%.1fs) | loss=%.4f", epoch, cfg.epochs, ep_sec, avg_loss)

        save_rfdetr_rgbd_checkpoint(out_dir / "last.pt", eval_model, meta, extra={"epoch": epoch})
        if val_loader is None:
            save_rfdetr_rgbd_checkpoint(out_dir / "best.pt", eval_model, meta, extra={"epoch": epoch})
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
