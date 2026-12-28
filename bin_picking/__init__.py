"""Roadmap 1: Windows-native, commercially safe industrial bin-picking framework."""

from bin_picking.config import (
    CameraConfig,
    DepthRepairConfig,
    PickOrderConfig,
    PipelineConfig,
    QualityGateConfig,
    SegmentationConfig,
    SuctionGraspConfig,
)
from bin_picking.pipeline import Roadmap1Pipeline
from bin_picking.stages import (
    CentroidNormalSuctionSynthesizer,
    ClassAgnosticSegmenter,
    DirectVisibilityHead,
    DirectVisibilityPickOrder,
    PickOrderSelector,
    RFDETRRGBDSegmenter,
    SuctionGraspSynthesizer,
    UOISNet3DSegmenter,
)
from bin_picking.types import (
    CameraIntrinsics,
    DepthQualityReport,
    DepthRepairResult,
    Phase1Output,
    PickOrderResult,
    PipelineStatus,
    RGBDFrame,
    Roadmap1Output,
    SegmentationResult,
    SuctionPose,
)

__all__ = [
    "CameraConfig",
    "CameraIntrinsics",
    "CentroidNormalSuctionSynthesizer",
    "ClassAgnosticSegmenter",
    "DepthQualityReport",
    "DepthRepairConfig",
    "DepthRepairResult",
    "DirectVisibilityHead",
    "DirectVisibilityPickOrder",
    "Phase1Output",
    "PickOrderConfig",
    "PickOrderResult",
    "PickOrderSelector",
    "PipelineConfig",
    "PipelineStatus",
    "QualityGateConfig",
    "RFDETRRGBDSegmenter",
    "RGBDFrame",
    "Roadmap1Output",
    "Roadmap1Pipeline",
    "SegmentationConfig",
    "SegmentationResult",
    "SuctionGraspConfig",
    "SuctionGraspSynthesizer",
    "SuctionPose",
    "UOISNet3DSegmenter",
]
