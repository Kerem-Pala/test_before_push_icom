"""Phase 2B: Direct Visibility Head pick-order selector for stacked cartons.

Follows the direct scalar visibility-ratio paradigm (Zhao et al., "Object Visibility
Estimation for Pick-Order Reasoning in Robotic Bin Picking") without heavy amodal
shape completion:

1. Out-of-the-box geometric mode (``mode="auto"`` without checkpoint, or ``mode="geometric"``):
   Computes a physically grounded visibility score ``v_i in [0, 1]`` directly from
   the segmented 3D metric depth:
   - Local 3D boundary occlusion test (does any neighboring carton sit closer along the
     shared boundary seam?)
   - Top-layer elevation score (highest along robot base +Z when ``robot_pose_base_T_ee``
     and ``hand_eye_ee_T_cam`` are given, otherwise closest to the overhead camera)
   - Mask convexity/solidity (unoccluded cardboard top faces are convex/rectangular)
   - Image-border truncation margin (prefers fully in-frame cartons)
2. Learned neural head mode (``weights_path`` provided):
   Runs the lightweight ``DirectVisibilityHead`` PyTorch regression MLP over
   masked-pooled segmentation features (``SegmentationResult.feature_map``) + geometric
   descriptors to predict the scalar visibility ratio directly. Never runs on uninitialized weights.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from bin_picking.config import PickOrderConfig
from bin_picking.stages.pick_order import PickOrderSelector
from bin_picking.types import DepthRepairResult, PickOrderResult, RGBDFrame, SegmentationResult
from bin_picking.utils import (
    compute_base_T_cam,
    load_torch_checkpoint,
    resolve_torch_device,
    select_metric_depth,
    valid_depth_mask,
)

logger = logging.getLogger(__name__)

_SENTINEL_DEPTH = np.float32(1e6)
_NUM_GEOM_FEATURES = 6


class DirectVisibilityHead(nn.Module):
    """Lightweight neural visibility-ratio regression head attached to segmentation features.

    Takes masked average + max pooled features from a segmentation feature map
    (``2 * feature_dim``) concatenated with 6 geometric descriptors and predicts a
    single scalar visibility ratio in ``[0, 1]``.
    """

    def __init__(self, feature_dim: int = 64, geom_dim: int = _NUM_GEOM_FEATURES, hidden_dim: int = 64) -> None:
        super().__init__()
        in_dim = 2 * feature_dim + geom_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _compute_boundary_unoccluded_ratio(
    inst_mask: NDArray[np.int32],
    depth_m: NDArray[np.float32],
    valid_depth: NDArray[np.bool_],
    inst_id: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    dilation_px: int,
    depth_margin_m: float,
) -> float:
    """Fraction of instance ``inst_id``'s boundary NOT occluded by a closer neighboring carton."""
    h, w = inst_mask.shape
    pad = max(2, dilation_px)
    cy0 = max(0, y0 - pad)
    cy1 = min(h, y1 + pad + 1)
    cx0 = max(0, x0 - pad)
    cx1 = min(w, x1 + pad + 1)

    inst_crop = inst_mask[cy0:cy1, cx0:cx1]
    depth_crop = depth_m[cy0:cy1, cx0:cx1]
    valid_crop = valid_depth[cy0:cy1, cx0:cx1]

    m = inst_crop == inst_id
    # 1-pixel inner boundary of this carton (borderValue=0 so frame-edge pixels stay boundary)
    k3 = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(m.astype(np.uint8), k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    boundary = m & ~eroded
    boundary_valid = boundary & valid_crop
    n_boundary = int(np.count_nonzero(boundary_valid))
    if n_boundary == 0:
        return 1.0

    # Local minimum depth of *other* cartons inside a (2*pad+1) neighborhood
    other_valid = (inst_crop > 0) & (~m) & valid_crop
    if not np.any(other_valid):
        return 1.0

    other_depth = np.where(other_valid, depth_crop, _SENTINEL_DEPTH).astype(np.float32)
    ksize = 2 * pad + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    min_other_depth = cv2.erode(other_depth, kernel)

    occluded = min_other_depth[boundary_valid] < (depth_crop[boundary_valid] - depth_margin_m)
    return float(1.0 - np.mean(occluded))


def _compute_solidity_and_fov(
    inst_mask: NDArray[np.int32],
    inst_id: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    border_px: int = 2,
) -> tuple[float, float]:
    """Compute mask convexity (area / convex_hull_area) and non-border boundary fraction."""
    h, w = inst_mask.shape
    m_crop = (inst_mask[y0 : y1 + 1, x0 : x1 + 1] == inst_id).astype(np.uint8)
    area = float(np.count_nonzero(m_crop))
    if area <= 0.0:
        return 0.0, 0.0

    contours, _ = cv2.findContours(m_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        solidity = 1.0
    else:
        all_pts = np.vstack(contours)
        hull = cv2.convexHull(all_pts)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(np.clip(area / hull_area, 0.0, 1.0)) if hull_area > 1e-6 else 1.0

    # Fraction of perimeter pixels that stay away from the image frame boundary
    # (borderValue=0 is critical: default BORDER_CONSTANT fills with 255 on uint8, hiding edge pixels!)
    k3 = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(m_crop, k3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    boundary = (m_crop > 0) & ~(eroded > 0)
    by, bx = np.nonzero(boundary)
    if by.size == 0:
        return solidity, 1.0
    gy = by + y0
    gx = bx + x0
    on_border = (gy < border_px) | (gy >= h - border_px) | (gx < border_px) | (gx >= w - border_px)
    fov_score = float(1.0 - np.mean(on_border))
    return solidity, fov_score


class DirectVisibilityPickOrder(PickOrderSelector):
    """Phase 2B pick-order ranker using 3D geometric visibility or a trained DirectVisibilityHead."""

    def __init__(self, config: Optional[PickOrderConfig] = None) -> None:
        self.config = config or PickOrderConfig()
        self.device = resolve_torch_device(self.config.device, component="DirectVisibilityHead")
        self._head: Optional[DirectVisibilityHead] = None

    @property
    def uses_neural_head(self) -> bool:
        return self.config.mode == "neural" or (
            self.config.mode == "auto" and self.config.weights_path is not None
        )

    def load(self) -> None:
        if not self.uses_neural_head:
            return
        if self._head is not None:
            return
        if not self.config.weights_path:
            raise ValueError(
                "PickOrderConfig.mode='neural' requires a trained weights_path. "
                "Use mode='auto' or 'geometric' when no trained visibility head checkpoint exists."
            )
        wpath = Path(self.config.weights_path)
        ckpt = load_torch_checkpoint(wpath, self.device)

        feature_dim = int(ckpt.get("feature_dim", 64)) if isinstance(ckpt, dict) else 64
        hidden_dim = int(ckpt.get("hidden_dim", 64)) if isinstance(ckpt, dict) else 64
        state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt

        head = DirectVisibilityHead(feature_dim=feature_dim, hidden_dim=hidden_dim)
        head.load_state_dict(state, strict=True)
        self._head = head.to(self.device).eval()
        logger.info("Loaded DirectVisibilityHead from %s on %s.", wpath, self.device)

    def rank(
        self,
        frame: RGBDFrame,
        depth: DepthRepairResult,
        segmentation: SegmentationResult,
    ) -> PickOrderResult:
        t0 = time.perf_counter()
        self.load()

        inst_mask = segmentation.instance_mask
        h, w = inst_mask.shape
        total_pixels = float(h * w)

        depth_m = select_metric_depth(frame, depth)
        valid_depth = valid_depth_mask(
            depth_m, self.config.min_valid_depth_m, self.config.max_valid_depth_m
        )
        base_T_cam = compute_base_T_cam(frame.robot_pose_base_T_ee, self.config.hand_eye_ee_T_cam)
        intr = frame.intrinsics

        raw_ids = [int(i) for i in np.unique(inst_mask) if i > 0]
        if not raw_ids:
            return PickOrderResult(
                ranked_instance_ids=[],
                visibility_scores={},
                method="neural" if self._head is not None else "geometric",
                metrics={},
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Pass 1: extract per-instance geometry & occlusion stats
        per_inst: dict[int, dict[str, float]] = {}
        elevations: dict[int, float] = {}
        bboxes: dict[int, tuple[int, int, int, int]] = {}

        for inst_id in raw_ids:
            ys, xs = np.nonzero(inst_mask == inst_id)
            area_px = int(ys.size)
            if area_px < self.config.min_instance_pixels:
                continue

            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            bboxes[inst_id] = (y0, y1, x0, x1)

            valid_here = valid_depth[ys, xs]
            if np.any(valid_here):
                zs = depth_m[ys[valid_here], xs[valid_here]]
                median_depth_m = float(np.median(zs))
                if base_T_cam is not None:
                    # Transform valid pixels into robot base {B} and take median +Z height
                    us = xs[valid_here].astype(np.float64)
                    vs = ys[valid_here].astype(np.float64)
                    z64 = zs.astype(np.float64)
                    xc = (us - intr.cx) * z64 / intr.fx
                    yc = (vs - intr.cy) * z64 / intr.fy
                    # Only Z row of base_T_cam is needed for elevation
                    r2 = base_T_cam[2, :3]
                    z_base = r2[0] * xc + r2[1] * yc + r2[2] * z64 + base_T_cam[2, 3]
                    elevation = float(np.median(z_base))
                else:
                    # Overhead / eye-in-hand looking down: smaller depth = higher top layer
                    elevation = -median_depth_m
            else:
                median_depth_m = float("nan")
                elevation = float("-inf")

            unoccluded = _compute_boundary_unoccluded_ratio(
                inst_mask=inst_mask,
                depth_m=depth_m,
                valid_depth=valid_depth,
                inst_id=inst_id,
                y0=y0,
                y1=y1,
                x0=x0,
                x1=x1,
                dilation_px=self.config.boundary_dilation_px,
                depth_margin_m=self.config.depth_occlusion_margin_m,
            )
            solidity, fov_score = _compute_solidity_and_fov(inst_mask, inst_id, y0, y1, x0, x1)

            elevations[inst_id] = elevation
            per_inst[inst_id] = {
                "unoccluded_ratio": unoccluded,
                "solidity": solidity,
                "fov_score": fov_score,
                "median_depth_m": median_depth_m,
                "elevation": elevation,
                "area_px": float(area_px),
                "area_ratio": area_px / max(1.0, total_pixels),
            }

        if not per_inst:
            return PickOrderResult(
                ranked_instance_ids=[],
                visibility_scores={},
                method="neural" if self._head is not None else "geometric",
                metrics={},
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Pass 2: normalize top-layer elevation across all valid instances
        finite_elevs = [e for e in elevations.values() if np.isfinite(e)]
        if finite_elevs:
            e_max = max(finite_elevs)
            e_min = min(finite_elevs)
            span = e_max - e_min
        else:
            e_max = e_min = span = 0.0

        band = max(0.0, self.config.top_layer_band_m)
        for inst_id, m in per_inst.items():
            e = m["elevation"]
            if not np.isfinite(e):
                top_score = 0.0
            elif span <= band or (e_max - e) <= band:
                top_score = 1.0
            else:
                denom = max(1e-6, span - band)
                top_score = float(np.clip(1.0 - (e_max - e - band) / denom, 0.0, 1.0))
            m["top_layer_score"] = top_score

        # Pass 3: compute visibility score (neural DirectVisibilityHead or geometric formula)
        scores: dict[int, float] = {}
        method = "geometric"
        if self._head is not None and segmentation.feature_map is not None:
            method = "neural"
            feats_t = torch.from_numpy(segmentation.feature_map).to(
                device=self.device, dtype=torch.float32
            )  # (C, Hf, Wf)
            _, hf, wf = feats_t.shape
            mask_resized = (
                cv2.resize(inst_mask, (wf, hf), interpolation=cv2.INTER_NEAREST)
                if (hf, wf) != (h, w)
                else inst_mask
            )
            mask_t = torch.from_numpy(mask_resized).to(device=self.device)

            batch_vecs = []
            ordered_ids = list(per_inst.keys())
            for inst_id in ordered_ids:
                m = per_inst[inst_id]
                sel = mask_t == inst_id
                if torch.any(sel):
                    pix = feats_t[:, sel]  # (C, K)
                    pooled = torch.cat([pix.mean(dim=1), pix.max(dim=1).values], dim=0)
                else:
                    pooled = torch.zeros(2 * feats_t.shape[0], device=self.device)
                geom = torch.tensor(
                    [
                        m["unoccluded_ratio"],
                        m["top_layer_score"],
                        m["solidity"],
                        m["fov_score"],
                        m["area_ratio"],
                        m["median_depth_m"] if np.isfinite(m["median_depth_m"]) else 0.0,
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
                batch_vecs.append(torch.cat([pooled, geom], dim=0))

            with torch.inference_mode():
                preds = self._head(torch.stack(batch_vecs, dim=0)).cpu().numpy()
            for inst_id, pred in zip(ordered_ids, preds):
                scores[inst_id] = float(np.clip(pred, 0.0, 1.0))
        else:
            if self._head is not None and segmentation.feature_map is None:
                logger.warning(
                    "Neural DirectVisibilityHead loaded but SegmentationResult.feature_map is "
                    "None; falling back to geometric visibility."
                )
            w_sum = (
                self.config.weight_unoccluded
                + self.config.weight_top_layer
                + self.config.weight_solidity
                + self.config.weight_fov_margin
            )
            w_sum = w_sum if w_sum > 0 else 1.0
            for inst_id, m in per_inst.items():
                score = (
                    self.config.weight_unoccluded * m["unoccluded_ratio"]
                    + self.config.weight_top_layer * m["top_layer_score"]
                    + self.config.weight_solidity * m["solidity"]
                    + self.config.weight_fov_margin * m["fov_score"]
                ) / w_sum
                scores[inst_id] = float(np.clip(score, 0.0, 1.0))

        # Rank from highest visibility/top-layer score to lowest
        ranked_ids = sorted(
            per_inst.keys(),
            key=lambda iid: (
                scores[iid],
                per_inst[iid]["unoccluded_ratio"],
                per_inst[iid]["top_layer_score"],
                per_inst[iid]["area_px"],
            ),
            reverse=True,
        )

        return PickOrderResult(
            ranked_instance_ids=ranked_ids,
            visibility_scores=scores,
            method=method,
            metrics=per_inst,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )
