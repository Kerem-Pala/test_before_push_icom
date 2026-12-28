"""Pipeline 2 Loss: Task-Aligned Assignment + Varifocal + CIoU + Boundary-Weighted Masks + Aux Seam.

Designed specifically to outperform DETR on short-budget convergence (10-15 epochs) and
outperform standard YOLO-seg on Mask mAP50-95 and zero-false-positive empty-pallet accuracy:
- **Task-Aligned Assigner (TAL)**: assigns top-k spatially aligned anchors per box (10x denser
  positive gradients than 1-to-1 Hungarian matching).
- **Varifocal Classification Loss (VFL)**: aligns confidence scores directly with exact box CIoU
  while applying gamma=2 focal hard-negative suppression on all background/wooden-pallet anchors
  (including 0-box empty-pallet hard-negative images!).
- **CIoU Box Loss**: exact aspect-ratio & center-distance alignment.
- **Boundary-Weighted Box-Cropped Mask BCE + Soft Dice Loss**: 2.5x extra supervision weight on
  carton perimeter pixels at high-res stride-4 resolution.
- **Stride-4 Auxiliary Foreground + Per-Instance Seam Boundary Loss**: directly supervises every
  pixel to reject wooden pallets/clutter and sharpen flush inter-box seams from Epoch 1.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align as tv_roi_align


def _pairwise_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between ``boxes1 (N, 4)`` and ``boxes2 (M, 4)`` in xyxy format."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_min(0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_min(0.0)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp_min(1e-7)


def _elementwise_ciou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Element-wise Complete-IoU in ``[-1, 1]`` for matched xyxy box pairs ``(K, 4)``."""
    px1, py1, px2, py2 = pred.unbind(-1)
    gx1, gy1, gx2, gy2 = target.unbind(-1)

    pw = (px2 - px1).clamp_min(1e-6)
    ph = (py2 - py1).clamp_min(1e-6)
    gw = (gx2 - gx1).clamp_min(1e-6)
    gh = (gy2 - gy1).clamp_min(1e-6)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
    union = pw * ph + gw * gh - inter
    iou = inter / union.clamp_min(1e-7)

    # Center distance & enclosing diagonal
    cx_p, cy_p = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    cx_g, cy_g = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    rho2 = (cx_p - cx_g).pow(2) + (cy_p - cy_g).pow(2)

    cw = (torch.maximum(px2, gx2) - torch.minimum(px1, gx1)).clamp_min(1e-6)
    ch = (torch.maximum(py2, gy2) - torch.minimum(py1, gy1)).clamp_min(1e-6)
    c2 = (cw.pow(2) + ch.pow(2)).clamp_min(1e-7)

    v = (4.0 / (math.pi * math.pi)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v).clamp_min(1e-6)
    return iou - (rho2 / c2 + alpha * v)


def _cxcywh_norm_to_xyxy_px(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if boxes.shape[0] == 0:
        return torch.zeros((0, 4), device=boxes.device, dtype=torch.float32)
    cx, cy, bw, bh = boxes[:, 0] * w, boxes[:, 1] * h, boxes[:, 2] * w, boxes[:, 3] * h
    return torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)


def _morph_boundary(masks_f: torch.Tensor) -> torch.Tensor:
    """Compute crisp 3x3 morphological perimeter of binary mask tensor ``(N, 1, H, W)``."""
    dil = F.max_pool2d(masks_f, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-masks_f, kernel_size=3, stride=1, padding=1)
    return (dil - ero).clamp(0.0, 1.0)


@torch.no_grad()
def _task_aligned_assign(
    pred_scores: torch.Tensor,  # (A, C)
    pred_boxes: torch.Tensor,  # (A, 4) xyxy px
    anchors: torch.Tensor,  # (A, 2) xy px
    gt_boxes: torch.Tensor,  # (G, 4) xyxy px
    gt_labels: torch.Tensor,  # (G,)
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 2.0,
    gt_masks: torch.Tensor | None = None,  # Optional (G, H, W) bool visible masks
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign top-k aligned anchors to each GT box (handles G=0 empty scenes & nested stacks).

    When ``gt_masks`` is provided, candidate anchors for each GT box are restricted to its
    *visible* mask pixels whenever at least one anchor center lands on the mask — preventing
    an upper box sitting centered on a larger lower box from stealing all positive anchors
    of the lower box!

    Returns:
      - ``fg_mask (A,) bool``: which anchors are positive
      - ``assigned_gt_idx (A,) int64``: index into GT boxes for each positive anchor
      - ``target_scores (A, C) float32``: soft quality classification targets in ``[0, 1]``
    """
    num_anchors, num_classes = pred_scores.shape
    device = pred_scores.device
    fg_mask = torch.zeros(num_anchors, dtype=torch.bool, device=device)
    assigned_gt = torch.zeros(num_anchors, dtype=torch.long, device=device)
    target_scores = torch.zeros((num_anchors, num_classes), dtype=torch.float32, device=device)

    num_gt = gt_boxes.shape[0]
    if num_gt == 0:
        return fg_mask, assigned_gt, target_scores

    # 1. Check which anchor centers lie inside each GT box (and strictly on its visible mask when available)
    ax = anchors[:, 0].unsqueeze(0)  # (1, A)
    ay = anchors[:, 1].unsqueeze(0)
    in_gt = (
        (ax >= gt_boxes[:, 0:1])
        & (ax <= gt_boxes[:, 2:3])
        & (ay >= gt_boxes[:, 1:2])
        & (ay <= gt_boxes[:, 3:4])
    )
    if gt_masks is not None and gt_masks.shape[0] == num_gt and gt_masks.ndim == 3:
        mh, mw = int(gt_masks.shape[1]), int(gt_masks.shape[2])
        if mh > 0 and mw > 0:
            ax_i = anchors[:, 0].long().clamp(0, mw - 1)
            ay_i = anchors[:, 1].long().clamp(0, mh - 1)
            in_vis = gt_masks[:, ay_i, ax_i].bool()  # (G, A)
            has_vis = in_vis.any(dim=1, keepdim=True)
            in_gt = torch.where(has_vis, in_gt & in_vis, in_gt)
    # Fallback for ultra-tiny boxes with 0 anchor centers strictly inside: pick nearest center
    empty_gt = ~in_gt.any(dim=1)
    if torch.any(empty_gt):
        gt_cx = 0.5 * (gt_boxes[empty_gt, 0:1] + gt_boxes[empty_gt, 2:3])
        gt_cy = 0.5 * (gt_boxes[empty_gt, 1:2] + gt_boxes[empty_gt, 3:4])
        dist2 = (ax - gt_cx).pow(2) + (ay - gt_cy).pow(2)
        nearest = dist2.argmin(dim=1)
        in_gt[empty_gt, nearest] = True

    # 2. Alignment metric: score^alpha * iou^beta
    ious = _pairwise_box_iou(gt_boxes, pred_boxes).clamp_min(0.0)  # (G, A)
    cls_idx = gt_labels.clamp(0, num_classes - 1)
    gt_cls_scores = pred_scores[:, cls_idx].T.clamp(1e-6, 1.0)  # (G, A)
    align_metric = gt_cls_scores.pow(alpha) * (ious.pow(beta) + 1e-6)
    align_metric = torch.where(in_gt, align_metric, torch.full_like(align_metric, -1.0))

    # 3. Select top-k anchors per GT box
    k = min(topk, num_anchors)
    topk_vals, topk_idx = torch.topk(align_metric, k=k, dim=1)
    selected = torch.zeros((num_gt, num_anchors), dtype=torch.bool, device=device)
    selected.scatter_(1, topk_idx, topk_vals > 0.0)

    # 4. Resolve conflicts: if an anchor matches >1 GT, assign to the GT with highest IoU
    if num_gt > 1:
        multi = selected.sum(dim=0) > 1
        if torch.any(multi):
            iou_masked = torch.where(selected[:, multi], ious[:, multi], torch.full_like(ious[:, multi], -1.0))
            best_gt = iou_masked.argmax(dim=0)
            selected[:, multi] = False
            selected[best_gt, multi] = True

    fg_mask = selected.any(dim=0)
    if not torch.any(fg_mask):
        return fg_mask, assigned_gt, target_scores

    assigned_gt = selected.float().argmax(dim=0)

    # 5. Smooth spatially coherent IoU quality target per positive anchor (RTMDet / GFL style):
    # Neighboring anchors inside the same box get smooth IoU targets (0.75, 0.72, 0.68...)
    # instead of sharp 0.75-vs-0.05 cliffs that fight 3x3 convolutional smoothness!
    pos_a = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
    pos_g = assigned_gt[pos_a]
    pos_c = cls_idx[pos_g]
    pos_iou = ious[pos_g, pos_a].clamp(0.15, 1.0)
    # Rescale mildly so the best anchor for each GT always reaches >= 0.85 confidence during warm start
    max_iou_per_gt = (ious * selected.float()).amax(dim=1).clamp_min(1e-4)
    boost = (0.85 / max_iou_per_gt[pos_g]).clamp(1.0, 2.0)
    target_scores[pos_a, pos_c] = (pos_iou * boost).clamp(0.20, 1.0)
    return fg_mask, assigned_gt, target_scores


class DualStreamSegLoss(nn.Module):
    """Multi-task training loss for Pipeline 2 ``DualStreamRGBDNet``."""

    def __init__(
        self,
        cls_weight: float = 3.0,
        box_weight: float = 7.5,
        mask_weight: float = 5.0,
        aux_fg_weight: float = 1.5,
        aux_edge_weight: float = 1.2,
        tal_topk: int = 10,
        max_mask_pos_per_img: int = 64,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.mask_weight = mask_weight
        self.aux_fg_weight = aux_fg_weight
        self.aux_edge_weight = aux_edge_weight
        self.tal_topk = tal_topk
        self.max_mask_pos_per_img = max_mask_pos_per_img

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        model: Any = None,
    ) -> dict[str, torch.Tensor]:
        assert model is not None, "DualStreamSegLoss.forward requires model (for mask_head.predict_roi_masks)."
        cls_logits = outputs["cls_logits"].float()  # (B, A, C)
        pred_boxes = outputs["pred_boxes"].float()  # (B, A, 4)
        mask_feat = outputs["mask_feat"]  # (B, C+2, ph, pw)
        anchors = outputs["anchors"].float()  # (A, 2)

        in_h, in_w = int(outputs["input_hw"][0].item()), int(outputs["input_hw"][1].item())
        bsz = cls_logits.shape[0]
        ph, pw = int(mask_feat.shape[-2]), int(mask_feat.shape[-1])
        device = cls_logits.device

        pred_scores_det = torch.sigmoid(cls_logits.detach())
        pred_boxes_det = pred_boxes.detach()

        target_scores_all = torch.zeros_like(cls_logits)
        box_losses: list[torch.Tensor] = []
        total_pos_weight = torch.tensor(0.0, device=device)

        aux_fg_targets = torch.zeros((bsz, 1, ph, pw), device=device, dtype=torch.float32)
        aux_edge_targets = torch.zeros((bsz, 1, ph, pw), device=device, dtype=torch.float32)

        # Collect RoI boxes + neighbor-box spillover masks for Guided 64x64 Nonlinear Mask Head!
        roi_list: list[torch.Tensor] = []
        roi_orig_list: list[torch.Tensor] = []
        roi_gt_masks_64: list[torch.Tensor] = []
        roi_other_masks_64: list[torch.Tensor] = []

        for b in range(bsz):
            tgt = targets[b]
            gt_boxes = _cxcywh_norm_to_xyxy_px(tgt["boxes"].float(), in_h, in_w)
            gt_labels = tgt["labels"].long()
            gt_masks = tgt["masks"]  # (G, in_h, in_w) bool

            if gt_masks.shape[0] > 0:
                gt_m_p4 = (
                    F.interpolate(gt_masks.unsqueeze(1).float(), size=(ph, pw), mode="nearest")
                    if gt_masks.shape[-2:] != (ph, pw)
                    else gt_masks.unsqueeze(1).float()
                )
                aux_fg_targets[b] = gt_m_p4.amax(dim=0)
                aux_edge_targets[b] = _morph_boundary(gt_m_p4).amax(dim=0)

            fg_mask, assigned_gt, t_scores = _task_aligned_assign(
                pred_scores_det[b],
                pred_boxes_det[b],
                anchors,
                gt_boxes,
                gt_labels,
                topk=self.tal_topk,
                gt_masks=gt_masks,
            )
            target_scores_all[b] = t_scores
            pos_w_sum = t_scores.sum()
            total_pos_weight = total_pos_weight + pos_w_sum

            if torch.any(fg_mask):
                pos_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
                pos_gt_idx = assigned_gt[pos_idx]
                pos_weights = t_scores[pos_idx].amax(dim=-1).clamp_min(1e-4)
                ciou = _elementwise_ciou(pred_boxes[b][pos_idx], gt_boxes[pos_gt_idx])
                box_losses.append(((1.0 - ciou) * pos_weights).sum())

            # Build jittered GT RoIs + exact neighbor-carton masks (3x spillover penalty!)
            num_gt = gt_boxes.shape[0]
            if num_gt > 0 and gt_masks.shape[0] == num_gt:
                gt_m_full = gt_masks.unsqueeze(1).float()  # (G, 1, in_h, in_w)
                # For every carton g, other_m_full[g] = 1 strictly on OTHER cartons in the scene!
                union_sum = gt_m_full.sum(dim=0, keepdim=True)
                other_m_full = ((union_sum - gt_m_full) > 0.5).float()
                for jitter_scale in (0.0, 0.06):
                    if jitter_scale > 0.0:
                        bw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_min(4.0)
                        bh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp_min(4.0)
                        noise = (torch.rand((num_gt, 4), device=device) * 2.0 - 1.0) * jitter_scale
                        j_boxes = torch.stack(
                            [
                                (gt_boxes[:, 0] + noise[:, 0] * bw).clamp(0.0, float(in_w - 2)),
                                (gt_boxes[:, 1] + noise[:, 1] * bh).clamp(0.0, float(in_h - 2)),
                                (gt_boxes[:, 2] + noise[:, 2] * bw).clamp(2.0, float(in_w)),
                                (gt_boxes[:, 3] + noise[:, 3] * bh).clamp(2.0, float(in_h)),
                            ],
                            dim=-1,
                        )
                        j_boxes[:, 2] = torch.maximum(j_boxes[:, 2], j_boxes[:, 0] + 4.0)
                        j_boxes[:, 3] = torch.maximum(j_boxes[:, 3], j_boxes[:, 1] + 4.0)
                    else:
                        j_boxes = gt_boxes
                    exp_j = model.mask_head.expand_boxes(j_boxes, in_h, in_w)
                    b_col = torch.full((num_gt, 1), float(b), device=device, dtype=torch.float32)
                    roi_list.append(torch.cat([b_col, exp_j], dim=1))
                    roi_orig_list.append(j_boxes)
                    idx_col = torch.arange(num_gt, device=device, dtype=torch.float32).unsqueeze(1)
                    gt_rois_local = torch.cat([idx_col, exp_j], dim=1)
                    cropped_gt = tv_roi_align(
                        gt_m_full, gt_rois_local, output_size=(64, 64), spatial_scale=1.0, sampling_ratio=2, aligned=True
                    )
                    cropped_other = tv_roi_align(
                        other_m_full, gt_rois_local, output_size=(64, 64), spatial_scale=1.0, sampling_ratio=2, aligned=True
                    )
                    roi_gt_masks_64.append((cropped_gt >= 0.5).float())
                    roi_other_masks_64.append((cropped_other >= 0.5).float())

        # 1. Quality Focal Loss (QFL) across ALL anchors (smooth on 0-box empty pallets!)
        normalizer = total_pos_weight.clamp_min(4.0)
        pred_prob = torch.sigmoid(cls_logits)
        qfl_weight = torch.abs(target_scores_all - pred_prob).pow(2.0)
        bce_cls = F.binary_cross_entropy_with_logits(cls_logits, target_scores_all, reduction="none")
        loss_cls = (bce_cls * qfl_weight).sum() / normalizer

        # 2. CIoU Box Loss
        loss_box = (
            torch.stack(box_losses).sum() / normalizer if box_losses else cls_logits.sum() * 0.0
        )

        # 3. Boundary + Neighbor-Spillover Weighted 64x64 Guided RoI Mask BCE + Soft Dice Loss
        if roi_list:
            rois_all = torch.cat(roi_list, dim=0)
            orig_all = torch.cat(roi_orig_list, dim=0)
            gt_64_all = torch.cat(roi_gt_masks_64, dim=0)
            other_64_all = torch.cat(roi_other_masks_64, dim=0)
            if rois_all.shape[0] > self.max_mask_pos_per_img * bsz:
                perm = torch.randperm(rois_all.shape[0], device=device)[: self.max_mask_pos_per_img * bsz]
                rois_all = rois_all[perm]
                orig_all = orig_all[perm]
                gt_64_all = gt_64_all[perm]
                other_64_all = other_64_all[perm]

            pred_64 = model.mask_head.predict_roi_masks(
                mask_feat, rois_all, rel_depth_p4=outputs.get("rel_depth_p4"), orig_boxes=orig_all
            ).float()
            bdr_64 = _morph_boundary(gt_64_all)
            # 2.5x weight on target carton perimeter + 3.0x penalty on spilling onto touching neighbor cartons!
            pix_w = 1.0 + 1.5 * bdr_64 + 2.0 * other_64_all
            bce_64 = F.binary_cross_entropy_with_logits(pred_64, gt_64_all, reduction="none")
            loss_m_bce = (bce_64 * pix_w).sum(dim=(1, 2, 3)) / pix_w.sum(dim=(1, 2, 3)).clamp_min(1.0)

            prob_64 = torch.sigmoid(pred_64)
            inter = (prob_64 * gt_64_all).sum(dim=(1, 2, 3))
            denom = prob_64.sum(dim=(1, 2, 3)) + gt_64_all.sum(dim=(1, 2, 3))
            loss_m_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            loss_mask = (loss_m_bce + loss_m_dice).mean()
        else:
            # Keep graph connected cleanly on all-empty batches
            loss_mask = mask_feat.sum() * 0.0

        # 4. Auxiliary Stride-4 Foreground & Per-Instance Seam Edge losses
        loss_aux_fg = cls_logits.sum() * 0.0
        loss_aux_edge = cls_logits.sum() * 0.0
        if "aux_fg_logits" in outputs and "aux_edge_logits" in outputs:
            fg_log = outputs["aux_fg_logits"].float()
            fg_bce = F.binary_cross_entropy_with_logits(fg_log, aux_fg_targets)
            fg_prob = torch.sigmoid(fg_log)
            fg_inter = (fg_prob * aux_fg_targets).sum(dim=(1, 2, 3))
            fg_dice = 1.0 - (2.0 * fg_inter + 1.0) / (
                fg_prob.sum(dim=(1, 2, 3)) + aux_fg_targets.sum(dim=(1, 2, 3)) + 1.0
            )
            loss_aux_fg = fg_bce + fg_dice.mean()

            edge_log = outputs["aux_edge_logits"].float()
            loss_aux_edge = F.binary_cross_entropy_with_logits(
                edge_log, aux_edge_targets, pos_weight=torch.tensor([6.0], device=device)
            )

        total = (
            self.cls_weight * loss_cls
            + self.box_weight * loss_box
            + self.mask_weight * loss_mask
            + self.aux_fg_weight * loss_aux_fg
            + self.aux_edge_weight * loss_aux_edge
        )
        return {
            "total": total,
            "loss_cls": loss_cls.detach(),
            "loss_box": loss_box.detach(),
            "loss_mask": loss_mask.detach(),
            "loss_aux_fg": loss_aux_fg.detach(),
            "loss_aux_edge": loss_aux_edge.detach(),
        }
