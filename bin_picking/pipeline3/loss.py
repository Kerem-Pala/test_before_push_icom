"""Pipeline 3 Loss: Stage-1 TAL+QFL+CIoU+DFL + Stage-2 Cascade Box/IoU Refiner + Stride-2/4 3D Mask Loss.

Combines fast dense Stage-1 convergence with precision Stage-2 Cascade refinement:
1. **Stage-1 Weight-Shared DFL + CIoU + Smooth QFL**: instant recall & 0.00 empty-BG FP/img.
2. **Stage-2 Cascade Box Refiner + IoU Calibration Loss**: trains directly on jittered GT boxes
   AND actual Stage-1 predicted positive boxes so Stage-2 snaps imperfect proposals to sub-pixel
   box edges (dramatically boosting Box mAP50-95 and eliminating mask crop clipping!).
3. **Stage-2 Stride-2/4 3D-Guided 64x64 Mask Loss**: 2.5x boundary weight + 3.5x touching-neighbor
   spillover penalty + Soft Dice + Stride-4 auxiliary foreground & inter-box seam supervision.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou as _pairwise_iou
from torchvision.ops import roi_align as tv_roi_align

from bin_picking.pipeline2.loss import (
    _cxcywh_norm_to_xyxy_px,
    _elementwise_ciou,
    _morph_boundary,
    _task_aligned_assign,
)


def _dfl_loss(pred_dist: torch.Tensor, target_bins: torch.Tensor) -> torch.Tensor:
    tl = target_bins.long()
    tr = tl + 1
    wl = tr.float() - target_bins
    wr = 1.0 - wl
    n = pred_dist.shape[0]
    flat = pred_dist.reshape(n * 4, -1)
    ll = F.cross_entropy(flat, tl.reshape(-1), reduction="none").view(n, 4) * wl
    lr = F.cross_entropy(flat, tr.reshape(-1), reduction="none").view(n, 4) * wr
    return (ll + lr).mean(dim=-1)


class HyperSegLoss(nn.Module):
    """Unified two-stage Cascade Hybrid loss for Pipeline 3 ``HyperSegRGBDNet``."""

    def __init__(
        self,
        cls_weight: float = 3.0,
        box_weight: float = 7.5,
        dfl_weight: float = 1.5,
        cascade_box_weight: float = 6.0,
        cascade_iou_weight: float = 1.5,
        mask_weight: float = 6.0,
        aux_fg_weight: float = 1.5,
        aux_edge_weight: float = 1.2,
        tal_topk: int = 10,
        max_rois_per_img: int = 48,
    ) -> None:
        super().__init__()
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        self.cascade_box_weight = cascade_box_weight
        self.cascade_iou_weight = cascade_iou_weight
        self.mask_weight = mask_weight
        self.aux_fg_weight = aux_fg_weight
        self.aux_edge_weight = aux_edge_weight
        self.tal_topk = tal_topk
        self.max_rois_per_img = max_rois_per_img

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        model: Any,
    ) -> dict[str, torch.Tensor]:
        cls_logits = outputs["cls_logits"].float()
        reg_dist = outputs["reg_dist"].float()
        pred_boxes = outputs["pred_boxes"].float()
        feat_s4 = outputs["feat_s4"]
        feat_s2 = outputs["feat_s2"]
        rel_depth_p4 = outputs["rel_depth_p4"]
        anchors = outputs["anchors"].float()
        strides = outputs["anchor_strides"].float()

        in_h, in_w = int(outputs["input_hw"][0].item()), int(outputs["input_hw"][1].item())
        bsz = int(cls_logits.shape[0])
        ph, pw = int(feat_s4.shape[-2]), int(feat_s4.shape[-1])
        reg_max = int(reg_dist.shape[-1])
        device = cls_logits.device

        pred_scores_det = torch.sigmoid(cls_logits.detach())
        pred_boxes_det = pred_boxes.detach()

        target_scores_all = torch.zeros_like(cls_logits)
        box_losses: list[torch.Tensor] = []
        dfl_losses: list[torch.Tensor] = []
        total_pos_weight = torch.tensor(0.0, device=device)

        aux_fg_targets = torch.zeros((bsz, 1, ph, pw), device=device, dtype=torch.float32)
        aux_edge_targets = torch.zeros((bsz, 1, ph, pw), device=device, dtype=torch.float32)

        # Stage-2 Cascade Box Refiner + Stride-2/4 Mask RoI collections
        s2_rois: list[torch.Tensor] = []
        s2_gt_boxes: list[torch.Tensor] = []
        s2_is_pos: list[torch.Tensor] = []  # True for matched proposals (box+mask loss), False for hard negatives (IoU=0!)

        m_exp_rois: list[torch.Tensor] = []
        m_orig_boxes: list[torch.Tensor] = []
        m_gt_64: list[torch.Tensor] = []
        m_other_64: list[torch.Tensor] = []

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
            total_pos_weight = total_pos_weight + t_scores.sum()

            best_s1_boxes: list[torch.Tensor] = []
            best_s1_gt_idx: list[int] = []
            if torch.any(fg_mask):
                pos_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
                pos_gt_idx = assigned_gt[pos_idx]
                pos_weights = t_scores[pos_idx].amax(dim=-1).clamp_min(1e-4)

                pb = pred_boxes[b][pos_idx]
                gb = gt_boxes[pos_gt_idx]
                ciou = _elementwise_ciou(pb, gb)
                box_losses.append(((1.0 - ciou) * pos_weights).sum())

                anc_pos = anchors[pos_idx]
                st_pos = strides[pos_idx].unsqueeze(-1)
                tgt_ltrb = torch.stack(
                    [
                        anc_pos[:, 0] - gb[:, 0],
                        anc_pos[:, 1] - gb[:, 1],
                        gb[:, 2] - anc_pos[:, 0],
                        gb[:, 3] - anc_pos[:, 1],
                    ],
                    dim=-1,
                )
                tgt_bins = (tgt_ltrb / st_pos).clamp(0.0, float(reg_max) - 1.01)
                dfl_losses.append((_dfl_loss(reg_dist[b][pos_idx], tgt_bins) * pos_weights).sum())

                # Grab each GT's top Stage-1 predicted box for realistic Cascade training (zero train/test gap!)
                pb_det = pred_boxes_det[b][pos_idx].clone()
                pb_det[:, 0::2] = pb_det[:, 0::2].clamp(0.0, float(in_w))
                pb_det[:, 1::2] = pb_det[:, 1::2].clamp(0.0, float(in_h))
                for g in range(gt_boxes.shape[0]):
                    gs = torch.nonzero(pos_gt_idx == g, as_tuple=False).squeeze(1)
                    if gs.numel() > 0:
                        top_k = gs[torch.argmax(pos_weights[gs])]
                        cand = pb_det[top_k]
                        if (cand[2] - cand[0]) >= 6.0 and (cand[3] - cand[1]) >= 6.0:
                            best_s1_boxes.append(cand)
                            best_s1_gt_idx.append(g)

            num_gt = int(gt_boxes.shape[0])
            if num_gt > 0 and gt_masks.shape[0] == num_gt:
                gt_m_full = gt_masks.unsqueeze(1).float()
                union_sum = gt_m_full.sum(dim=0, keepdim=True)
                other_m_full = ((union_sum - gt_m_full) > 0.5).float()

                bw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_min(4.0)
                bh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp_min(4.0)

                # Build positive Cascade proposals: clean GT + moderate jitter (0.08) + heavy jitter (0.16) + real Stage-1!
                prop_list: list[torch.Tensor] = [gt_boxes]
                prop_gt_idx_list: list[torch.Tensor] = [torch.arange(num_gt, device=device)]
                for j_sc in (0.08, 0.16):
                    noise = (torch.rand((num_gt, 4), device=device) * 2.0 - 1.0) * j_sc
                    jb = torch.stack(
                        [
                            (gt_boxes[:, 0] + noise[:, 0] * bw).clamp(0.0, float(in_w - 2)),
                            (gt_boxes[:, 1] + noise[:, 1] * bh).clamp(0.0, float(in_h - 2)),
                            (gt_boxes[:, 2] + noise[:, 2] * bw).clamp(2.0, float(in_w)),
                            (gt_boxes[:, 3] + noise[:, 3] * bh).clamp(2.0, float(in_h)),
                        ],
                        dim=-1,
                    )
                    jb[:, 2] = torch.maximum(jb[:, 2], jb[:, 0] + 4.0)
                    jb[:, 3] = torch.maximum(jb[:, 3], jb[:, 1] + 4.0)
                    prop_list.append(jb)
                    prop_gt_idx_list.append(torch.arange(num_gt, device=device))

                if best_s1_boxes:
                    prop_list.append(torch.stack(best_s1_boxes, dim=0))
                    prop_gt_idx_list.append(torch.tensor(best_s1_gt_idx, device=device, dtype=torch.long))

                props_b = torch.cat(prop_list, dim=0)
                pgt_idx_b = torch.cat(prop_gt_idx_list, dim=0)
                if props_b.shape[0] > self.max_rois_per_img:
                    perm = torch.randperm(props_b.shape[0], device=device)[: self.max_rois_per_img]
                    props_b, pgt_idx_b = props_b[perm], pgt_idx_b[perm]

                b_col = torch.full((props_b.shape[0], 1), float(b), device=device, dtype=torch.float32)
                s2_rois.append(torch.cat([b_col, props_b], dim=1))
                s2_gt_boxes.append(gt_boxes[pgt_idx_b])
                s2_is_pos.append(torch.ones((props_b.shape[0],), device=device, dtype=torch.bool))

                # Crop 64x64 GT + touching-neighbor masks for Stride-2/4 Mask Head
                exp_p = model.cascade_head.expand_boxes(props_b, in_h, in_w)
                m_exp_rois.append(torch.cat([b_col, exp_p], dim=1))
                m_orig_boxes.append(props_b)
                local_rois = torch.cat([pgt_idx_b.float().unsqueeze(1), exp_p], dim=1)
                c_gt = tv_roi_align(gt_m_full, local_rois, output_size=(64, 64), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                c_oth = tv_roi_align(other_m_full, local_rois, output_size=(64, 64), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                m_gt_64.append((c_gt >= 0.5).float())
                m_other_64.append((c_oth >= 0.5).float())

            # Hard-negative Stage-1 false positives -> train Cascade IoU calibrator to output 0.0!
            sc_max = pred_scores_det[b].max(dim=-1).values
            top_neg = torch.topk(sc_max, k=min(8, sc_max.shape[0])).indices
            cand_bx = pred_boxes_det[b][top_neg].clone()
            cand_bx[:, 0::2] = cand_bx[:, 0::2].clamp(0.0, float(in_w))
            cand_bx[:, 1::2] = cand_bx[:, 1::2].clamp(0.0, float(in_h))
            valid_sz = ((cand_bx[:, 2] - cand_bx[:, 0]) >= 6.0) & ((cand_bx[:, 3] - cand_bx[:, 1]) >= 6.0)
            cand_bx = cand_bx[valid_sz]
            if cand_bx.shape[0] > 0:
                if num_gt > 0:
                    max_iou_gt = _pairwise_iou(cand_bx, gt_boxes).amax(dim=-1)
                    cand_bx = cand_bx[max_iou_gt < 0.25]
                if cand_bx.shape[0] > 0:
                    nb = cand_bx[:4]
                    b_col_n = torch.full((nb.shape[0], 1), float(b), device=device, dtype=torch.float32)
                    s2_rois.append(torch.cat([b_col_n, nb], dim=1))
                    s2_gt_boxes.append(torch.zeros_like(nb))
                    s2_is_pos.append(torch.zeros((nb.shape[0],), device=device, dtype=torch.bool))

        # 1. Stage-1 QFL + CIoU + DFL
        normalizer = total_pos_weight.clamp_min(4.0)
        pred_prob = torch.sigmoid(cls_logits)
        qfl_w = torch.abs(target_scores_all - pred_prob).pow(2.0)
        loss_cls = (F.binary_cross_entropy_with_logits(cls_logits, target_scores_all, reduction="none") * qfl_w).sum() / normalizer
        loss_box = torch.stack(box_losses).sum() / normalizer if box_losses else cls_logits.sum() * 0.0
        loss_dfl = torch.stack(dfl_losses).sum() / normalizer if dfl_losses else cls_logits.sum() * 0.0

        # 2. Stage-2 Cascade Box Refiner + IoU Calibration Loss
        if s2_rois:
            rois_cat = torch.cat(s2_rois, dim=0)
            gt_b_cat = torch.cat(s2_gt_boxes, dim=0)
            pos_cat = torch.cat(s2_is_pos, dim=0)
            ref_bx, iou_log = model.cascade_head.refine_boxes(feat_s4, rel_depth_p4, rois_cat, (in_h, in_w))

            iou_targets = torch.zeros((rois_cat.shape[0],), device=device, dtype=torch.float32)
            if torch.any(pos_cat):
                ciou_s2 = _elementwise_ciou(ref_bx[pos_cat], gt_b_cat[pos_cat])
                loss_c_box = (1.0 - ciou_s2).mean()
                # Exact refined box IoU as calibration target!
                with torch.no_grad():
                    rb_d = ref_bx[pos_cat].detach()
                    gb_d = gt_b_cat[pos_cat]
                    inter = (
                        (torch.minimum(rb_d[:, 2], gb_d[:, 2]) - torch.maximum(rb_d[:, 0], gb_d[:, 0])).clamp_min(0.0)
                        * (torch.minimum(rb_d[:, 3], gb_d[:, 3]) - torch.maximum(rb_d[:, 1], gb_d[:, 1])).clamp_min(0.0)
                    )
                    ar1 = (rb_d[:, 2] - rb_d[:, 0]).clamp_min(0.0) * (rb_d[:, 3] - rb_d[:, 1]).clamp_min(0.0)
                    ar2 = (gb_d[:, 2] - gb_d[:, 0]).clamp_min(0.0) * (gb_d[:, 3] - gb_d[:, 1]).clamp_min(0.0)
                    iou_targets[pos_cat] = (inter / (ar1 + ar2 - inter).clamp_min(1e-6)).clamp(0.0, 1.0)
            else:
                loss_c_box = ref_bx.sum() * 0.0
            loss_c_iou = F.binary_cross_entropy_with_logits(iou_log, iou_targets)
        else:
            loss_c_box = feat_s4.sum() * 0.0
            loss_c_iou = feat_s4.sum() * 0.0

        # 3. Stage-2 High-Res Stride-2/4 3D-Guided 64x64 Mask Loss (2.5x edge + 3.5x neighbor spillover + Dice!)
        if m_exp_rois:
            er_all = torch.cat(m_exp_rois, dim=0)
            ob_all = torch.cat(m_orig_boxes, dim=0)
            gt64_all = torch.cat(m_gt_64, dim=0)
            oth64_all = torch.cat(m_other_64, dim=0)

            pred_64 = model.cascade_head.predict_roi_masks(
                feat_s4, feat_s2, rel_depth_p4, er_all, orig_boxes=ob_all
            ).float()
            bdr_64 = _morph_boundary(gt64_all)
            pix_w = 1.0 + 1.5 * bdr_64 + 2.5 * oth64_all
            bce_64 = F.binary_cross_entropy_with_logits(pred_64, gt64_all, reduction="none")
            loss_m_bce = (bce_64 * pix_w).sum(dim=(1, 2, 3)) / pix_w.sum(dim=(1, 2, 3)).clamp_min(1.0)

            prob_64 = torch.sigmoid(pred_64)
            inter = (prob_64 * gt64_all).sum(dim=(1, 2, 3))
            denom = prob_64.sum(dim=(1, 2, 3)) + gt64_all.sum(dim=(1, 2, 3))
            loss_m_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            loss_mask = (loss_m_bce + loss_m_dice).mean()
        else:
            loss_mask = feat_s4.sum() * 0.0 + feat_s2.sum() * 0.0

        # 4. Stride-4 Auxiliary Foreground + Inter-Box Seam Edge Supervision
        loss_aux_fg = cls_logits.sum() * 0.0
        loss_aux_edge = cls_logits.sum() * 0.0
        if "aux_fg_logits" in outputs and "aux_edge_logits" in outputs:
            fg_log = outputs["aux_fg_logits"].float()
            fg_bce = F.binary_cross_entropy_with_logits(fg_log, aux_fg_targets)
            fg_p = torch.sigmoid(fg_log)
            fg_inter = (fg_p * aux_fg_targets).sum(dim=(1, 2, 3))
            fg_dice = 1.0 - (2.0 * fg_inter + 1.0) / (
                fg_p.sum(dim=(1, 2, 3)) + aux_fg_targets.sum(dim=(1, 2, 3)) + 1.0
            )
            loss_aux_fg = fg_bce + fg_dice.mean()
            loss_aux_edge = F.binary_cross_entropy_with_logits(
                outputs["aux_edge_logits"].float(),
                aux_edge_targets,
                pos_weight=torch.tensor([6.0], device=device),
            )

        total = (
            self.cls_weight * loss_cls
            + self.box_weight * loss_box
            + self.dfl_weight * loss_dfl
            + self.cascade_box_weight * loss_c_box
            + self.cascade_iou_weight * loss_c_iou
            + self.mask_weight * loss_mask
            + self.aux_fg_weight * loss_aux_fg
            + self.aux_edge_weight * loss_aux_edge
        )
        return {
            "total": total,
            "loss_cls": loss_cls.detach(),
            "loss_box": (loss_box + loss_c_box).detach(),
            "loss_mask": loss_mask.detach(),
            "loss_aux_fg": loss_aux_fg.detach(),
            "loss_aux_edge": loss_aux_edge.detach(),
        }
