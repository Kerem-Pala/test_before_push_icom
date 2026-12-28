"""Phase 2B interface: Top-layer pick-order selection (Direct Visibility Head)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from bin_picking.types import DepthRepairResult, PickOrderResult, RGBDFrame, SegmentationResult

__all__ = ["PickOrderResult", "PickOrderSelector"]


class PickOrderSelector(ABC):
    """Base interface for Phase 2 lightweight visibility-based pick ordering."""

    def load(self) -> None:
        """Load optional learned visibility head weights (no-op for geometric mode)."""

    @abstractmethod
    def rank(
        self,
        frame: RGBDFrame,
        depth: DepthRepairResult,
        segmentation: SegmentationResult,
    ) -> PickOrderResult:
        """Rank segmented cartons so the robot only picks unobstructed top items."""
