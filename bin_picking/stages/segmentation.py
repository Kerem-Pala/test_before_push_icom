"""Phase 2A interface: RGB-D carton instance segmentation (RF-DETR / DualStream / HyperSeg)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from bin_picking.types import DepthRepairResult, RGBDFrame, SegmentationResult

__all__ = ["ClassAgnosticSegmenter", "SegmentationResult"]


class ClassAgnosticSegmenter(ABC):
    """Base interface for Phase 2 Windows-native RGB-D instance segmentation."""

    def load(self) -> None:
        """Load model weights onto the target device (no-op for stateless segmenters)."""

    def warmup(self, image_hw: tuple[int, int] = (480, 640)) -> None:
        """Load weights and prime the device so the first real frame is fast."""
        self.load()

    @abstractmethod
    def segment(self, frame: RGBDFrame, depth: DepthRepairResult) -> SegmentationResult:
        """Separate touching unseen cartons using RGB + repaired metric depth."""
