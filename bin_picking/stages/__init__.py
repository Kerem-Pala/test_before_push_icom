"""Roadmap 1 Phase 2 & Phase 3 stages (RF-DETR-RGBD, Direct Visibility, Suction Grasp)."""

from bin_picking.stages.direct_visibility import DirectVisibilityHead, DirectVisibilityPickOrder
from bin_picking.stages.pick_order import PickOrderResult, PickOrderSelector
from bin_picking.stages.rfdetr_rgbd import RFDETRRGBDSegmenter, build_rfdetr_rgbd_model
from bin_picking.stages.rgbd_geometry import build_rgbd_tensor, split_masks_by_3d_seams
from bin_picking.stages.segmentation import ClassAgnosticSegmenter, SegmentationResult
from bin_picking.stages.suction_grasp import (
    CentroidNormalSuctionSynthesizer,
    SuctionGraspSynthesizer,
    SuctionPose,
)

__all__ = [
    "CentroidNormalSuctionSynthesizer",
    "ClassAgnosticSegmenter",
    "DirectVisibilityHead",
    "DirectVisibilityPickOrder",
    "PickOrderResult",
    "PickOrderSelector",
    "RFDETRRGBDSegmenter",
    "SegmentationResult",
    "SuctionGraspSynthesizer",
    "SuctionPose",
    "build_rfdetr_rgbd_model",
    "build_rgbd_tensor",
    "split_masks_by_3d_seams",
]
