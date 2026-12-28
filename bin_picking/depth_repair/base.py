"""Abstract interface for neural depth repair models (Roadmap 1 Stage 1)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from bin_picking.types import DepthRepairResult, RGBDFrame


class DepthRepairModel(ABC):
    """Base interface allowing seamless swap between PromptDA, C-Fast-FS, and LingBot-Depth."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights onto the target device."""

    def warmup(self, image_hw: tuple[int, int] = (480, 640)) -> None:
        """Load weights and prime the device so the first real frame is fast.

        Default implementation only loads weights; override to run a dummy inference.
        """
        self.load()

    @abstractmethod
    def repair(self, frame: RGBDFrame) -> DepthRepairResult:
        """Produce a dense, smooth metric depth map (meters) from an RGB-D frame."""
