"""Shared RGB-D mask post-processing, batched TTA helpers, and 3D factory guardrails.

Single source of truth shared across Pipeline 1 (``RFDETRRGBDSegmenter``),
Pipeline 2 (``DualStreamRGBDSegmenter``), and Pipeline 3 (``HyperSegRGBDSegmenter``)
so all three pipelines receive identical, zero-duplication TTA consensus (supporting
both boolean and soft-probability masks), Mask-NMS, interior pinhole/spur cleanup,
depth-consistent overlap resolution, 3D seam/ramp splitting, and deterministic 3D
physical carton guardrails.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from bin_picking.config import SegmentationConfig
from bin_picking.stages.rgbd_geometry import (
    filter_masks_by_3d_physics,
    split_masks_by_3d_seams,
)
from bin_picking.types import CameraIntrinsics
from bin_picking.utils import remap_instance_mask, valid_depth_mask


def mask_iou_nms(
    masks: NDArray[np.bool_],
    scores: NDArray[np.float32],
    iou_threshold: float,
) -> list[int]:
    """Greedy mask-level NMS returning indices sorted by descending confidence score."""
    n = masks.shape[0]
    if n == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    flat = masks.reshape(n, -1)
    areas = flat.sum(axis=1).astype(np.float32)
    kept: list[int] = []
    for idx in order:
        i = int(idx)
        if areas[i] <= 0:
            continue
        m_i = flat[i]
        duplicate = False
        for k in kept:
            inter = float(np.count_nonzero(m_i & flat[k]))
            if inter <= 0.0:
                continue
            union = float(areas[i] + areas[k] - inter)
            if union > 0.0 and (inter / union) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(i)
    return kept


def build_tta_batch(
    tensor_bchw: torch.Tensor,
    tta_views: int,
) -> tuple[torch.Tensor, list[tuple[bool, bool]]]:
    """Build a batched multi-view flip TTA tensor with exact 3D surface-normal sign flips.

    Supports 3-ch (RGB), 4-ch (RGB+rel_depth), 7-ch (RGB+rel_depth+normals), and
    8-ch (RGB+rel_depth+normals+geom_edge). Horizontal flips negate ``nx`` (channel 4);
    vertical flips negate ``ny`` (channel 5).
    """
    if tta_views not in (1, 2, 4):
        raise ValueError(f"tta_views must be 1, 2, or 4; got {tta_views}.")
    has_normals = int(tensor_bchw.shape[1]) >= 7
    views: list[torch.Tensor] = [tensor_bchw]
    flip_specs: list[tuple[bool, bool]] = [(False, False)]

    if tta_views >= 2:
        hf = torch.flip(tensor_bchw, dims=[3]).clone()
        if has_normals:
            hf[:, 4] = -hf[:, 4]
        views.append(hf)
        flip_specs.append((True, False))

    if tta_views == 4:
        vf = torch.flip(tensor_bchw, dims=[2]).clone()
        if has_normals:
            vf[:, 5] = -vf[:, 5]
        hvf = torch.flip(tensor_bchw, dims=[2, 3]).clone()
        if has_normals:
            hvf[:, 4] = -hvf[:, 4]
            hvf[:, 5] = -hvf[:, 5]
        views.extend([vf, hvf])
        flip_specs.extend([(False, True), (True, True)])

    return torch.cat(views, dim=0), flip_specs


def fuse_tta_predictions(
    view_masks: list[NDArray[Any]],
    view_scores: list[NDArray[np.float32]],
    iou_match_thresh: float = 0.50,
    min_votes: int = 1,
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    """Fuse multi-view Stop-and-Shoot TTA masks via confidence-weighted IoU consensus.

    Accepts EITHER hard boolean masks (Pipeline 1) OR continuous ``float32 [0, 1]``
    probability maps (Pipeline 2) for smoother sub-pixel edge consensus.
    """
    candidates: list[tuple[float, int, NDArray[np.bool_], NDArray[np.float32]]] = []
    for v_idx, (ms, scs) in enumerate(zip(view_masks, view_scores)):
        for m, sc in zip(ms, scs):
            m_bool = (m >= 0.5) if m.dtype != np.bool_ else m
            if np.any(m_bool):
                m_f = m.astype(np.float32, copy=False) if m.dtype != np.bool_ else m_bool.astype(np.float32)
                candidates.append((float(sc), v_idx, m_bool, m_f))
    if not candidates:
        h, w = (
            (view_masks[0].shape[1], view_masks[0].shape[2])
            if view_masks and view_masks[0].ndim == 3
            else (0, 0)
        )
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

    candidates.sort(key=lambda item: -item[0])
    clusters: list[dict[str, Any]] = []
    for sc, v_idx, m_bool, m_f in candidates:
        area = float(np.count_nonzero(m_bool))
        best_c: Optional[dict[str, Any]] = None
        best_iou = iou_match_thresh
        for cl in clusters:
            if v_idx in cl["views"]:
                continue
            inter = float(np.count_nonzero(m_bool & cl["rep"]))
            if inter <= 0.0:
                continue
            union = area + cl["rep_area"] - inter
            iou = inter / max(union, 1e-6)
            if iou >= best_iou:
                best_iou = iou
                best_c = cl
        if best_c is not None:
            best_c["accum"] += m_f * sc
            best_c["wsum"] += sc
            best_c["views"].add(v_idx)
            best_c["scores"].append(sc)
        else:
            clusters.append(
                {
                    "rep": m_bool,
                    "rep_area": area,
                    "accum": m_f * sc,
                    "wsum": sc,
                    "views": {v_idx},
                    "scores": [sc],
                }
            )

    fused_masks: list[NDArray[np.bool_]] = []
    fused_scores: list[float] = []
    for cl in clusters:
        if len(cl["views"]) < min_votes:
            continue
        m_fused = cl["accum"] >= (0.5 * cl["wsum"])
        if np.any(m_fused):
            fused_masks.append(m_fused)
            fused_scores.append(float(np.mean(cl["scores"])))

    if not fused_masks:
        h, w = candidates[0][2].shape
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)
    return np.stack(fused_masks, axis=0), np.asarray(fused_scores, dtype=np.float32)


def _clean_single_mask(mask: NDArray[np.bool_], min_pixels: int) -> NDArray[np.bool_]:
    """Remove tiny disconnected noise fragments and fill tiny interior pinholes (e.g., tape glitches)."""
    m_u8 = mask.astype(np.uint8)
    total_px = int(np.count_nonzero(m_u8))
    if total_px < min_pixels:
        return np.zeros_like(mask, dtype=bool)

    # 1. Drop tiny disconnected floating fragments (< max(4% of mask, min_pixels//2))
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    if num_cc > 2:
        keep_floor = max(min_pixels // 2, int(0.04 * total_px))
        keep_mask = np.zeros_like(mask, dtype=bool)
        for c in range(1, num_cc):
            if int(stats[c, cv2.CC_STAT_AREA]) >= keep_floor:
                keep_mask |= labels == c
        if np.any(keep_mask):
            m_u8 = keep_mask.astype(np.uint8)

    # 2. Fill tiny interior holes (<= max(150 px, 2% of mask area)) via tight ROI flood/CC
    ys, xs = np.nonzero(m_u8)
    if ys.size == 0:
        return np.zeros_like(mask, dtype=bool)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    pad_roi = np.pad(m_u8[y0 : y1 + 1, x0 : x1 + 1], 1, mode="constant", constant_values=0)
    inv = (pad_roi == 0).astype(np.uint8)
    n_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_h > 2:
        bg_label = int(h_labels[0, 0])
        max_hole = max(150, int(0.02 * ys.size))
        for hc in range(1, n_h):
            if hc != bg_label and int(h_stats[hc, cv2.CC_STAT_AREA]) <= max_hole:
                pad_roi[h_labels == hc] = 1
        out = np.zeros_like(mask, dtype=bool)
        out[y0 : y1 + 1, x0 : x1 + 1] = pad_roi[1:-1, 1:-1] > 0
        return out
    return m_u8 > 0


def _core_median_depth(
    mask: NDArray[np.bool_],
    depth_src: NDArray[np.float32],
    valid_depth: NDArray[np.bool_],
) -> float:
    """Compute robust interior-core median depth so boundary bleed cannot bias a box's height."""
    m_u8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 3)
    dmax = float(dist.max())
    core = (dist >= (0.35 * dmax)) & valid_depth if dmax > 4.0 else (mask & valid_depth)
    z_vals = depth_src[core]
    if z_vals.size >= 15:
        return float(np.median(z_vals))
    z_all = depth_src[mask & valid_depth]
    return float(np.median(z_all)) if z_all.size > 0 else float("inf")


def finalize_carton_instance_mask(
    masks: NDArray[np.bool_],
    scores: NDArray[np.float32],
    depth_src: NDArray[np.float32],
    intrinsics: CameraIntrinsics,
    config: SegmentationConfig,
    *,
    background_depth_m: Optional[NDArray[np.float32]] = None,
    apply_physics_filter: bool = True,
) -> tuple[NDArray[np.int32], int]:
    """Run shared Mask-NMS -> pinhole cleanup -> depth-consistent painting -> 3D seam/ramp split -> 3D physics."""
    orig_h, orig_w = depth_src.shape[:2]
    kept_indices = mask_iou_nms(masks, scores, iou_threshold=config.mask_nms_iou)
    valid_d = valid_depth_mask(depth_src, 0.05, 10.0)

    entries: list[tuple[float, float, NDArray[np.bool_]]] = []
    for idx in kept_indices:
        m = _clean_single_mask(masks[idx], min_pixels=config.min_pixels_thresh)
        if int(np.count_nonzero(m)) < config.min_pixels_thresh:
            continue
        core_z = _core_median_depth(m, depth_src, valid_d)
        entries.append((core_z, float(scores[idx]), m))

    # Paint farther -> closer, resolving multi-layer overlap pixels by 3D depth consistency!
    # Prevents a closer box's stray bleed peninsula from overwriting a deeper box whose depth matches!
    entries.sort(key=lambda item: (-item[0], item[1]))
    raw_inst = np.zeros((orig_h, orig_w), dtype=np.int32)
    z_lookup: dict[int, float] = {}
    depth_layer_tol = max(0.02, config.seam_split_depth_step_m)

    for new_id, (new_z, _, m) in enumerate(entries, start=1):
        z_lookup[new_id] = new_z
        empty_px = m & (raw_inst == 0)
        raw_inst[empty_px] = new_id

        overlap = m & (raw_inst > 0) & (raw_inst != new_id)
        if np.any(overlap):
            if np.isfinite(new_z):
                ov_ys, ov_xs = np.nonzero(overlap)
                prev_ids = raw_inst[ov_ys, ov_xs]
                for pid in np.unique(prev_ids):
                    pid_i = int(pid)
                    prev_z = z_lookup.get(pid_i, float("inf"))
                    sel = prev_ids == pid_i
                    py, px = ov_ys[sel], ov_xs[sel]
                    if np.isfinite(prev_z) and abs(prev_z - new_z) >= depth_layer_tol:
                        # Different depth layers: assign each pixel to whichever box's 3D depth it matches!
                        vd = valid_d[py, px]
                        dz_new = np.abs(depth_src[py, px] - new_z)
                        dz_prev = np.abs(depth_src[py, px] - prev_z)
                        take_new = np.where(vd, dz_new <= dz_prev, True)
                        raw_inst[py[take_new], px[take_new]] = new_id
                    else:
                        # Same layer: closer / higher-score box wins
                        raw_inst[py, px] = new_id
            else:
                raw_inst[overlap] = new_id

    if config.enable_seam_split:
        instance_mask, num_instances = split_masks_by_3d_seams(
            raw_inst,
            depth_src,
            depth_step_m=config.seam_split_depth_step_m,
            min_split_pixels=max(100, config.min_pixels_thresh),
            trim_deeper_bleed=config.trim_deeper_bleed,
        )
    else:
        instance_mask, num_instances = remap_instance_mask(
            raw_inst, min_id=1, min_pixels=config.min_pixels_thresh
        )

    if apply_physics_filter and config.enable_3d_physics_filter:
        instance_mask, num_instances, _ = filter_masks_by_3d_physics(
            instance_mask,
            depth_src,
            intrinsics,
            min_box_depth_m=config.min_box_depth_m,
            max_box_depth_m=config.max_box_depth_m,
            min_box_side_m=config.min_box_side_m,
            max_box_side_m=config.max_box_side_m,
            min_box_area_m2=config.min_box_area_m2,
            max_box_area_m2=config.max_box_area_m2,
            max_mask_depth_iqr_m=config.max_mask_depth_iqr_m,
            min_local_elevation_m=config.min_local_elevation_m,
            background_depth_m=background_depth_m,
            bg_height_margin_m=config.bg_height_margin_m,
            roi_polygon_norm=config.roi_polygon_norm,
        )

    return instance_mask, num_instances
