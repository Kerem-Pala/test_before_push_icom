"""Abstract interface for RGB-D cameras used in the bin-picking pipeline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Optional, Type

from bin_picking.types import CameraIntrinsics, RGBDFrame


class DepthCamera(ABC):
    """Base interface for eye-in-hand RGB-D capture devices."""

    @abstractmethod
    def start(self) -> None:
        """Initialize the camera stream and apply hardware configuration."""

    @abstractmethod
    def capture_frame(self) -> RGBDFrame:
        """Capture one stationary RGB-D frame (Stop-and-Shoot)."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the camera stream and release hardware resources."""

    @property
    def intrinsics(self) -> Optional[CameraIntrinsics]:
        """Aligned-frame intrinsics once known (after start()), else None."""
        return None

    def __enter__(self) -> DepthCamera:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.stop()
