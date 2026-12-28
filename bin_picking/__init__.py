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
from bin_picking.pipeline2.segmenter import DualStreamRGBDSegmenter
from bin_picking.pipeline3.segmenter import HyperSegRGBDSegmenter
from bin_picking.stages import (
    CentroidNormalSuctionSynthesizer,
    ClassAgnosticSegmenter,
    DirectVisibilityHead,
    DirectVisibilityPickOrder,
    PickOrderSelector,
    RFDETRRGBDSegmenter,
    SuctionGraspSynthesizer,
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
    "DualStreamRGBDSegmenter",
    "HyperSegRGBDSegmenter",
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
]
