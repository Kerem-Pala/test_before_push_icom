"""Head-to-Head Comparer: Pipeline 1 (RF-DETR-RGBD) vs Pipeline 2 (DualStream-RGBD) vs Pipeline 3 (HyperSeg-RGBD).

Runs 2 or all 3 pipelines on the exact same validation dataset and/or exact same RealSense D435
frame to produce:
  1. Quantitative side-by-side table & JSON report:
     - Box mAP50, Mask mAP50, Mask mAP50-95 (exact COCO 101-point)
     - Empty-Pallet Background FP/img (target: 0.00!)
     - Harsh Low-Light / Blackout Resilience (Mask mAP50 at 12% brightness!)
     - Warmed-up GPU Latency (ms) & Throughput (FPS)
     - Model Parameters (M) & Checkpoint Size (MB)
  2. Side-by-side high-res visual comparison dashboard PNG showing each pipeline's
     segmentation masks, Direct Visibility pick order (#1..#N), and 6-DoF suction grasps.

Usage:
    # 3-way quantitative + visual comparison on a COCO RGB-D validation dataset
    python compare_pipelines.py --p1-ckpt checkpoints/p1_base/best.pt --p2-ckpt checkpoints/p2_base/best.pt --p3-ckpt checkpoints/p3_base/best.pt --val-data data/synth_boxes --out outputs/compare
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from bin_picking.camera import OfflineSampleCamera, RealSenseD435Camera
from bin_picking.config import (
    CameraConfig,
    DepthRepairConfig,
    PickOrderConfig,
    PipelineConfig,
    SegmentationConfig,
    SuctionGraspConfig,
)
from bin_picking.data.coco_rgbd import (
    RGBDCocoDataset,
    collate_rfdetr_batch,
    evaluate_instance_segmentation,
)
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.pipeline2.model import build_dualstream_model, decode_dualstream_outputs
from bin_picking.pipeline2.trainer import _cxcywh_norm_to_xyxy_px as _p2_cxcywh_to_xyxy
from bin_picking.pipeline3.model import build_hyperseg_model, decode_hyperseg_outputs
from bin_picking.stages.rfdetr_rgbd import build_rfdetr_rgbd_model
from bin_picking.training.trainer import _cxcywh_norm_to_xyxy_px as _p1_cxcywh_to_xyxy
from bin_picking.types import RGBDFrame
from bin_picking.utils import preferred_amp_dtype, resolve_torch_device
from bin_picking.visualization import (
    _add_label,
    render_grasp_overlay,
    render_segmentation_overlay,
)

logger = logging.getLogger(__name__)


def _count_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def _ckpt_size_mb(path: str | Path) -> float:
    p = Path(path)
    return p.stat().st_size / (1024.0 * 1024.0) if p.is_file() else 0.0


@torch.inference_mode()
def _benchmark_pipeline1(
    ckpt_path: str,
    val_dir: str,
    device: str,
    amp_dtype: Optional[torch.dtype],
    batch_size: int = 4,
    score_thr: float = 0.05,
    test_dark: bool = True,
) -> dict[str, Any]:
    model, postprocess, _, meta = build_rfdetr_rgbd_model(
        geometry_mode=None, device=device, checkpoint_path=ckpt_path, load_coco_pretrain=False
    )
    model.eval()
    res = int(meta["resolution"])
    geom_mode = str(meta["geometry_mode"])
    in_ch = int(meta["in_channels"])

    val_ds = RGBDCocoDataset(
        val_dir,
        split="val",
        resolution=res,
        geometry_mode=geom_mode,
        rel_depth_clip_m=float(meta.get("rel_depth_clip_m", 0.15)),
        augment=False,
        single_class=(int(meta.get("num_classes", 1)) == 1),
    )
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False, collate_fn=collate_rfdetr_batch)

    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()

    # Warmed-up single-frame latency benchmark
    dummy = torch.zeros((1, in_ch, res, res), device=device)
    for _ in range(5):
        with amp_ctx:
            _ = model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    n_runs = 20
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with amp_ctx:
            _ = model(dummy)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    def _run_eval(dark_scale: Optional[float] = None) -> dict[str, float]:
        preds_all, gts_all = [], []
        num_fg = int(meta.get("num_classes", 1))
        for images, targets in val_loader:
            images = images.to(device)
            if dark_scale is not None:
                # Dim RGB channels in standardized space toward near-blackout lighting
                images = images.clone()
                images[:, :3] = images[:, :3] * dark_scale - 1.6 * (1.0 - dark_scale)
            target_sizes = torch.tensor([[res, res]] * images.shape[0], dtype=torch.long, device=device)
            with amp_ctx:
                out = model(images)
            results = postprocess(out, target_sizes, score_threshold=score_thr)
            for rd, tgt in zip(results, targets):
                sc = rd["scores"].detach().float().cpu().numpy()
                lb = rd["labels"].detach().cpu().numpy()
                bx = rd["boxes"].detach().float().cpu().numpy()
                mk = rd["masks"].detach().cpu().numpy()
                if mk.ndim == 4:
                    mk = mk[:, 0, :, :]
                keep = lb < num_fg
                preds_all.append({"boxes": bx[keep], "masks": mk[keep].astype(bool), "scores": sc[keep], "labels": lb[keep]})
                gts_all.append({
                    "boxes": _p1_cxcywh_to_xyxy(tgt["boxes"].numpy(), res),
                    "masks": tgt["masks"].numpy().astype(bool),
                    "labels": tgt["labels"].numpy(),
                })
        m = evaluate_instance_segmentation(preds_all, gts_all)
        empty_fps = [int(np.count_nonzero(p["scores"] >= 0.45)) for p, g in zip(preds_all, gts_all) if g["boxes"].shape[0] == 0]
        if empty_fps:
            m["empty_bg_fp_per_img"] = float(np.mean(empty_fps))
        return m

    clean_m = _run_eval(dark_scale=None)
    dark_m = _run_eval(dark_scale=0.12) if test_dark else {}

    return {
        "name": f"Pipeline 1 (RF-DETR-{meta['variant']}-{geom_mode})",
        "input_shape": f"{in_ch}ch @ {res}x{res}",
        "params_m": round(_count_params_m(model), 2),
        "ckpt_mb": round(_ckpt_size_mb(ckpt_path), 1),
        "latency_ms": round(lat_ms, 2),
        "fps": round(1000.0 / max(lat_ms, 1e-3), 1),
        "box_map50": round(clean_m["box_map50"] * 100.0, 2),
        "mask_map50": round(clean_m["mask_map50"] * 100.0, 2),
        "mask_map50_95": round(clean_m["mask_map50_95"] * 100.0, 2),
        "dark_mask_map50": round(dark_m.get("mask_map50", 0.0) * 100.0, 2) if dark_m else None,
        "empty_bg_fp_per_img": round(clean_m["empty_bg_fp_per_img"], 3) if "empty_bg_fp_per_img" in clean_m else None,
    }


@torch.inference_mode()
def _benchmark_pipeline2(
    ckpt_path: str,
    val_dir: str,
    device: str,
    amp_dtype: Optional[torch.dtype],
    batch_size: int = 4,
    score_thr: float = 0.05,
    test_dark: bool = True,
) -> dict[str, Any]:
    model, meta = build_dualstream_model(
        geometry_mode=None, device=device, checkpoint_path=ckpt_path, pretrained_backbone=False
    )
    model.eval()
    ih, iw = int(meta["input_hw"][0]), int(meta["input_hw"][1])
    geom_mode = str(meta["geometry_mode"])
    in_ch = 8 if geom_mode == "rgbd_dual" else 7

    val_ds = RGBDCocoDataset(
        val_dir,
        split="val",
        resolution=(ih, iw),
        geometry_mode=geom_mode,
        rel_depth_clip_m=float(meta.get("rel_depth_clip_m", 0.15)),
        augment=False,
        single_class=(int(meta.get("num_classes", 1)) == 1),
    )
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False, collate_fn=collate_rfdetr_batch)

    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()

    # Warmed-up single-frame latency benchmark (includes 12-box 64x64 RoI Mask Head for honest timing!)
    dummy = torch.zeros((1, in_ch, ih, iw), device=device)
    dummy_rois = torch.tensor(
        [[0.0, iw * 0.1, ih * 0.1, iw * 0.4, ih * 0.4]] * 12, device=device, dtype=torch.float32
    )
    for _ in range(5):
        with amp_ctx:
            o = model(dummy, return_aux=False)
            _ = model.mask_head.predict_roi_masks(o["mask_feat"], dummy_rois, rel_depth_p4=o.get("rel_depth_p4"))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    n_runs = 20
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with amp_ctx:
            o = model(dummy, return_aux=False)
            _ = model.mask_head.predict_roi_masks(o["mask_feat"], dummy_rois, rel_depth_p4=o.get("rel_depth_p4"))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    def _run_eval(dark_scale: Optional[float] = None) -> dict[str, float]:
        preds_all, gts_all = [], []
        for images, targets in val_loader:
            images = images.to(device)
            if dark_scale is not None:
                images = images.clone()
                images[:, :3] = images[:, :3] * dark_scale - 1.6 * (1.0 - dark_scale)
            with amp_ctx:
                out = model(images, return_aux=False)
            results = decode_dualstream_outputs(
                out, target_sizes_hw=[(ih, iw)] * images.shape[0], model=model, score_threshold=score_thr
            )
            for rd, tgt in zip(results, targets):
                preds_all.append({
                    "boxes": rd["boxes"].detach().float().cpu().numpy(),
                    "masks": rd["masks"].detach().cpu().numpy().astype(bool),
                    "scores": rd["scores"].detach().float().cpu().numpy(),
                    "labels": rd["labels"].detach().cpu().numpy(),
                })
                gts_all.append({
                    "boxes": _p2_cxcywh_to_xyxy(tgt["boxes"].numpy(), ih, iw),
                    "masks": tgt["masks"].numpy().astype(bool),
                    "labels": tgt["labels"].numpy(),
                })
        m = evaluate_instance_segmentation(preds_all, gts_all)
        empty_fps = [int(np.count_nonzero(p["scores"] >= 0.45)) for p, g in zip(preds_all, gts_all) if g["boxes"].shape[0] == 0]
        if empty_fps:
            m["empty_bg_fp_per_img"] = float(np.mean(empty_fps))
        return m

    clean_m = _run_eval(dark_scale=None)
    dark_m = _run_eval(dark_scale=0.12) if test_dark else {}

    return {
        "name": f"Pipeline 2 (DualStream-{meta['variant']}-{geom_mode})",
        "input_shape": f"{in_ch}ch @ {iw}x{ih}",
        "params_m": round(_count_params_m(model), 2),
        "ckpt_mb": round(_ckpt_size_mb(ckpt_path), 1),
        "latency_ms": round(lat_ms, 2),
        "fps": round(1000.0 / max(lat_ms, 1e-3), 1),
        "box_map50": round(clean_m["box_map50"] * 100.0, 2),
        "mask_map50": round(clean_m["mask_map50"] * 100.0, 2),
        "mask_map50_95": round(clean_m["mask_map50_95"] * 100.0, 2),
        "dark_mask_map50": round(dark_m.get("mask_map50", 0.0) * 100.0, 2) if dark_m else None,
        "empty_bg_fp_per_img": round(clean_m["empty_bg_fp_per_img"], 3) if "empty_bg_fp_per_img" in clean_m else None,
    }


@torch.inference_mode()
def _benchmark_pipeline3(
    ckpt_path: str,
    val_dir: str,
    device: str,
    amp_dtype: Optional[torch.dtype],
    batch_size: int = 4,
    score_thr: float = 0.05,
    test_dark: bool = True,
) -> dict[str, Any]:
    # Deploy-folded Conv+BN & RepConvBlock + FP16 Tensor Cores for true production inference timing!
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    p3_amp = torch.float16 if (device.startswith("cuda") and amp_dtype is not None) else amp_dtype
    model, meta = build_hyperseg_model(
        geometry_mode=None, device=device, checkpoint_path=ckpt_path, pretrained_backbone=False, deploy=True
    )
    model.eval()
    ih, iw = int(meta["input_hw"][0]), int(meta["input_hw"][1])
    geom_mode = str(meta["geometry_mode"])
    in_ch = 8 if geom_mode == "rgbd_dual" else 7

    val_ds = RGBDCocoDataset(
        val_dir,
        split="val",
        resolution=(ih, iw),
        geometry_mode=geom_mode,
        rel_depth_clip_m=float(meta.get("rel_depth_clip_m", 0.15)),
        augment=False,
        single_class=(int(meta.get("num_classes", 1)) == 1),
    )
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False, collate_fn=collate_rfdetr_batch)
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=p3_amp) if p3_amp is not None else contextlib.nullcontext()

    # Warmed-up single-frame latency benchmark (includes 12-box Stage-2 Cascade Box + Stride-2/4 Mask Head!)
    dummy = torch.zeros((1, in_ch, ih, iw), device=device)
    dummy_rois = torch.tensor([[0.0, iw * 0.1, ih * 0.1, iw * 0.4, ih * 0.4]] * 12, device=device, dtype=torch.float32)
    for _ in range(8):
        with amp_ctx:
            o = model(dummy, return_aux=False)
            rb, _ = model.cascade_head.refine_boxes(o["feat_s4"], o["rel_depth_p4"], dummy_rois, (ih, iw))
            _ = model.cascade_head.predict_roi_masks(o["feat_s4"], o["feat_s2"], o["rel_depth_p4"], dummy_rois, orig_boxes=rb)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    n_runs = 30
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with amp_ctx:
            o = model(dummy, return_aux=False)
            rb, _ = model.cascade_head.refine_boxes(o["feat_s4"], o["rel_depth_p4"], dummy_rois, (ih, iw))
            _ = model.cascade_head.predict_roi_masks(o["feat_s4"], o["feat_s2"], o["rel_depth_p4"], dummy_rois, orig_boxes=rb)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    def _run_eval(dark_scale: Optional[float] = None) -> dict[str, float]:
        preds_all, gts_all = [], []
        for images, targets in val_loader:
            images = images.to(device)
            if dark_scale is not None:
                images = images.clone()
                images[:, :3] = images[:, :3] * dark_scale - 1.6 * (1.0 - dark_scale)
            with amp_ctx:
                out = model(images, return_aux=False)
                results = decode_hyperseg_outputs(
                    out, target_sizes_hw=[(ih, iw)] * images.shape[0], model=model, score_threshold=score_thr
                )
            for rd, tgt in zip(results, targets):
                preds_all.append({
                    "boxes": rd["boxes"].detach().float().cpu().numpy(),
                    "masks": rd["masks"].detach().cpu().numpy().astype(bool),
                    "scores": rd["scores"].detach().float().cpu().numpy(),
                    "labels": rd["labels"].detach().cpu().numpy(),
                })
                gts_all.append({
                    "boxes": _p2_cxcywh_to_xyxy(tgt["boxes"].numpy(), ih, iw),
                    "masks": tgt["masks"].numpy().astype(bool),
                    "labels": tgt["labels"].numpy(),
                })
        m = evaluate_instance_segmentation(preds_all, gts_all)
        empty_fps = [int(np.count_nonzero(p["scores"] >= 0.45)) for p, g in zip(preds_all, gts_all) if g["boxes"].shape[0] == 0]
        if empty_fps:
            m["empty_bg_fp_per_img"] = float(np.mean(empty_fps))
        return m

    clean_m = _run_eval(dark_scale=None)
    dark_m = _run_eval(dark_scale=0.12) if test_dark else {}

    return {
        "name": f"Pipeline 3 (HyperSeg-{meta['variant']}-{geom_mode})",
        "input_shape": f"{in_ch}ch @ {iw}x{ih}",
        "params_m": round(_count_params_m(model), 2),
        "ckpt_mb": round(_ckpt_size_mb(ckpt_path), 1),
        "latency_ms": round(lat_ms, 2),
        "fps": round(1000.0 / max(lat_ms, 1e-3), 1),
        "box_map50": round(clean_m["box_map50"] * 100.0, 2),
        "mask_map50": round(clean_m["mask_map50"] * 100.0, 2),
        "mask_map50_95": round(clean_m["mask_map50_95"] * 100.0, 2),
        "dark_mask_map50": round(dark_m.get("mask_map50", 0.0) * 100.0, 2) if dark_m else None,
        "empty_bg_fp_per_img": round(clean_m["empty_bg_fp_per_img"], 3) if "empty_bg_fp_per_img" in clean_m else None,
    }


def _load_visual_frame(args: argparse.Namespace) -> Optional[RGBDFrame]:
    if args.live:
        cam = RealSenseD435Camera(CameraConfig(width=848, height=480, fps=30))
        cam.start()
        try:
            return cam.capture_frame()
        finally:
            cam.stop()

    if args.rgb_path and args.depth_path:
        cam = OfflineSampleCamera(args.rgb_path, args.depth_path, auto_download_defaults=False)
        cam.start()
        try:
            return cam.capture_frame()
        finally:
            cam.stop()

    # Auto-pick the richest multi-box image from --val-data for visual comparison
    if args.val_data:
        ds = RGBDCocoDataset(args.val_data, split="val", resolution=384, geometry_mode="rgb", augment=False)
        ranked = sorted(
            ds.images,
            key=lambda info: len(ds.anns_by_image.get(int(info["id"]), [])),
            reverse=True,
        )
        for info in ranked:
            if not ds.anns_by_image.get(int(info["id"])):
                continue
            rgb_p = ds._resolve_file(str(info["file_name"]))
            bgr = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            intr = ds._parse_intrinsics(info, h, w)
            dep = np.zeros((h, w), dtype=np.float32)
            if info.get("depth_file"):
                dp = ds._resolve_file(str(info["depth_file"]))
                d_raw = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if d_raw is not None:
                    dep = d_raw.astype(np.float32) * np.float32(info.get("depth_scale", 0.001))
            return RGBDFrame(rgb=rgb, raw_depth_m=dep, filtered_depth_m=dep, intrinsics=intr, timestamp_s=0.0, source=f"val:{rgb_p.name}")
    return None


def _run_visual_comparison(
    frame: RGBDFrame,
    p1_ckpt: Optional[str],
    p2_ckpt: Optional[str],
    p3_ckpt: Optional[str],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    base_kwargs = dict(
        score_threshold=args.score_threshold,
        tta_views=args.tta,
        background_depth_path=args.bg_depth,
        enable_seam_split=True,
        trim_deeper_bleed=True,
        enable_3d_physics_filter=True,
        device=args.device,
    )
    specs: list[tuple[str, str, SegmentationConfig]] = []
    if p1_ckpt:
        specs.append(
            ("pipeline1", "PIPELINE 1 (RF-DETR-RGBD)", SegmentationConfig(backend="rfdetr_rgbd", rfdetr_checkpoint=p1_ckpt, **base_kwargs))
        )
    if p2_ckpt:
        specs.append(
            ("pipeline2", "PIPELINE 2 (DualStream-RGBD)", SegmentationConfig(backend="dualstream_rgbd", dualstream_checkpoint=p2_ckpt, **base_kwargs))
        )
    if p3_ckpt:
        specs.append(
            ("pipeline3", "PIPELINE 3 (HyperSeg-RGBD)", SegmentationConfig(backend="hyperseg_rgbd", hyperseg_checkpoint=p3_ckpt, **base_kwargs))
        )

    def _row_for(out: Any, title: str) -> np.ndarray:
        seg_vis = render_segmentation_overlay(out.frame.rgb, out.segmentation, out.pick_order)
        grasp_vis = render_grasp_overlay(out.frame.rgb, out.frame.intrinsics, out.suction_poses, segmentation=out.segmentation)
        best = out.best_grasp
        best_txt = (
            f"BEST id={best.instance_id} z={best.position_cam_m[2]:.2f}m tilt={best.tilt_deg:.1f}deg rmse={best.planarity_rmse_m*1000:.1f}mm"
            if best is not None
            else "BEST: None"
        )
        left = _add_label(
            seg_vis,
            f"{title} | {out.segmentation.num_instances} boxes ({out.segmentation.inference_ms:.1f} ms inf / {out.segmentation.total_ms:.1f} ms total)",
            f"Model: {out.segmentation.model_name} | TTA={args.tta}",
        )
        right = _add_label(grasp_vis, f"{title} | Suction Centroid + 3D Normal", best_txt)
        return np.hstack([left, right])

    rows_img: list[np.ndarray] = []
    vis_summary: dict[str, Any] = {"frame_source": frame.source}
    for key, title, seg_cfg in specs:
        pipe = Roadmap1Pipeline(
            config=PipelineConfig(
                depth_repair=DepthRepairConfig(device=args.device),
                segmentation=seg_cfg,
                pick_order=PickOrderConfig(device=args.device),
                suction_grasp=SuctionGraspConfig(),
            )
        )
        pipe.warmup(run_inference=True, full_pipeline=True, skip_depth_repair=args.skip_depth_repair)
        out = pipe.process_frame(frame, skip_depth_repair=args.skip_depth_repair)
        rows_img.append(_row_for(out, title))
        vis_summary[f"{key}_boxes"] = out.segmentation.num_instances
        vis_summary[f"{key}_inf_ms"] = round(out.segmentation.inference_ms, 2)
        vis_summary[f"{key}_total_ms"] = round(out.segmentation.total_ms, 1)
        vis_summary[f"{key}_best_z_m"] = round(float(out.best_grasp.position_cam_m[2]), 4) if out.best_grasp else None
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    grid = np.vstack(rows_img)
    max_h = 1480.0 if len(rows_img) >= 3 else 1020.0
    scale = min(1.0, 1680.0 / grid.shape[1], max_h / grid.shape[0])
    if scale < 1.0:
        grid = cv2.resize(grid, (int(grid.shape[1] * scale), int(grid.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    dash_path = out_dir / "pipeline_comparison_dashboard.png"
    cv2.imwrite(str(dash_path), grid)

    if not args.no_display:
        cv2.imshow("Head-to-Head Pipeline Comparison", grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    vis_summary["dashboard_path"] = str(dash_path.resolve())
    return vis_summary


def _print_table(results: list[tuple[str, dict[str, Any]]]) -> None:
    def _win(k: str, higher_better: bool = True) -> str:
        vals = [(label, r.get(k)) for label, r in results if r.get(k) is not None]
        if len(vals) < 2:
            return "-"
        best_v = max(v for _, v in vals) if higher_better else min(v for _, v in vals)
        winners = [lbl for lbl, v in vals if abs(float(v) - float(best_v)) < 1e-4]
        return "TIE" if len(winners) == len(vals) else "/".join(winners)

    metric_specs: list[tuple[str, str, Optional[bool], str]] = [
        ("Architecture", "name", None, "{}"),
        ("Input Tensor", "input_shape", None, "{}"),
        ("Box mAP50 (%)", "box_map50", True, "{:.2f}"),
        ("Mask mAP50 (%)", "mask_map50", True, "{:.2f}"),
        ("Mask mAP50-95 (%)", "mask_map50_95", True, "{:.2f}"),
        ("Dark-Light Mask mAP50 (%)", "dark_mask_map50", True, "{}"),
        ("Empty-Pallet BG FP/img", "empty_bg_fp_per_img", False, "{}"),
        ("Warmed GPU Latency (ms)", "latency_ms", False, "{:.2f}"),
        ("Throughput (FPS)", "fps", True, "{:.1f}"),
        ("Parameters (M)", "params_m", False, "{:.2f}"),
        ("Checkpoint Size (MB)", "ckpt_mb", False, "{:.1f}"),
    ]

    col_w = 24
    sep_len = 27 + len(results) * (col_w + 3) + 16
    print("\n" + "=" * sep_len)
    hdr = f"{'METRIC':<27}" + "".join(f" | {lbl:<{col_w}}" for lbl, _ in results) + " | WINNER"
    print(hdr)
    print("-" * sep_len)
    for title, key, hb, fmt in metric_specs:
        cells = []
        for _, r in results:
            val = r.get(key)
            txt = "-" if val is None else fmt.format(val)
            cells.append(f" | {txt[:col_w]:<{col_w}}")
        w_str = "-" if hb is None else _win(key, hb)
        print(f"{title:<27}" + "".join(cells) + f" | {w_str}")
    print("=" * sep_len)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Head-to-Head Comparer: Pipeline 1 vs Pipeline 2 vs Pipeline 3.")
    parser.add_argument("--p1-ckpt", default=None, help="Trained Pipeline 1 checkpoint (best.pt).")
    parser.add_argument("--p2-ckpt", default=None, help="Trained Pipeline 2 checkpoint (best.pt).")
    parser.add_argument("--p3-ckpt", default=None, help="Trained Pipeline 3 (HyperSeg-RGBD) checkpoint (best.pt).")
    parser.add_argument("--val-data", default=None, help="COCO RGB-D validation dataset dir for exact mAP benchmark.")
    parser.add_argument("--rgb-path", default=None, help="Optional specific RGB image for visual comparison.")
    parser.add_argument("--depth-path", default=None, help="Optional 16-bit mm depth PNG for visual comparison.")
    parser.add_argument("--live", action="store_true", help="Capture 1 live RealSense D435 frame for visual comparison.")
    parser.add_argument("--bg-depth", default=None, help="Optional empty-pallet reference depth PNG.")
    parser.add_argument("--tta", type=int, default=1, choices=[1, 2, 4], help="TTA views for visual E2E run.")
    parser.add_argument("--score-threshold", type=float, default=0.40, help="Score threshold for visual E2E run.")
    parser.add_argument("--skip-depth-repair", action="store_true", help="Bypass PromptDA in visual E2E run.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default="outputs/pipeline_compare", help="Directory for report JSON & visual dashboard.")
    parser.add_argument("--no-display", action="store_true", help="Skip OpenCV popup window.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    if not any((args.p1_ckpt, args.p2_ckpt, args.p3_ckpt)):
        raise SystemExit("Error: provide at least one checkpoint (--p1-ckpt, --p2-ckpt, and/or --p3-ckpt).")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_torch_device(args.device, component="Pipeline Comparer", log_selection=True)
    amp_dtype = preferred_amp_dtype(device)
    report: dict[str, Any] = {"device": device, "amp_dtype": str(amp_dtype)}

    if args.val_data:
        val_check = RGBDCocoDataset(args.val_data, split="val", resolution=384, geometry_mode="rgb", augment=False)
        n_val_boxes = sum(len(val_check.anns_by_image.get(int(im["id"]), [])) for im in val_check.images)
        if n_val_boxes < 10:
            logger.warning(
                "Validation split '%s/val' only contains %d GT box(es) across %d image(s) — "
                "mAP scores may appear artificially high (use >=20 val boxes for reliable benchmarking).",
                args.val_data,
                n_val_boxes,
                len(val_check.images),
            )
        bench_rows: list[tuple[str, dict[str, Any]]] = []
        bench_dict: dict[str, Any] = {}
        if args.p1_ckpt:
            p1_res = _benchmark_pipeline1(args.p1_ckpt, args.val_data, device, amp_dtype, batch_size=args.batch_size)
            bench_rows.append(("P1 (RF-DETR)", p1_res))
            bench_dict["pipeline1"] = p1_res
        if args.p2_ckpt:
            p2_res = _benchmark_pipeline2(args.p2_ckpt, args.val_data, device, amp_dtype, batch_size=args.batch_size)
            bench_rows.append(("P2 (DualStream)", p2_res))
            bench_dict["pipeline2"] = p2_res
        if args.p3_ckpt:
            p3_res = _benchmark_pipeline3(args.p3_ckpt, args.val_data, device, amp_dtype, batch_size=args.batch_size)
            bench_rows.append(("P3 (HyperSeg)", p3_res))
            bench_dict["pipeline3"] = p3_res
        _print_table(bench_rows)
        report["dataset_benchmark"] = bench_dict

    frame = _load_visual_frame(args)
    if frame is not None:
        vis_res = _run_visual_comparison(frame, args.p1_ckpt, args.p2_ckpt, args.p3_ckpt, args, out_dir)
        report["visual_comparison"] = vis_res
        print(f"\nVisual Comparison ({vis_res['frame_source']}):")
        for k, lbl in (("pipeline1", "Pipeline 1"), ("pipeline2", "Pipeline 2"), ("pipeline3", "Pipeline 3")):
            if f"{k}_boxes" in vis_res:
                print(
                    f"  {lbl} -> {vis_res[f'{k}_boxes']} box(es) | inf={vis_res[f'{k}_inf_ms']} ms / "
                    f"total={vis_res[f'{k}_total_ms']} ms (best z={vis_res[f'{k}_best_z_m']} m)"
                )
        print(f"  Dashboard  -> {vis_res['dashboard_path']}")

    report_path = out_dir / "comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved JSON report : {report_path.resolve()}")


if __name__ == "__main__":
    main()
