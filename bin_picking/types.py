"""Core data structures shared across Roadmap 1 pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from numpy.typing import NDArray


class PipelineStatus(str, Enum):
    """High-level status flags aligned with the eye-in-hand quality gate spec."""

    OK = "OK"
    REPAIRED_FROM_LOW_CPC = "REPAIRED_FROM_LOW_CPC"
    DEPTH_INVALID_TOO_CLOSE_OR_GLOSSY = "DEPTH_INVALID_TOO_CLOSE_OR_GLOSSY"
    # Repaired depth disagrees with the raw sensor where the sensor was valid
    DEPTH_REPAIR_INCONSISTENT = "DEPTH_REPAIR_INCONSISTENT"
    # No usable prompt: output is relative (monocular) depth, NOT meters
    DEPTH_NOT_METRIC = "DEPTH_NOT_METRIC"


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics for the aligned RGB-D frame."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001  # meters per raw uint16 unit

    def as_matrix(self) -> NDArray[np.float64]:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass
class RGBDFrame:
    """Single stationary RGB-D capture from the eye-in-hand camera."""

    rgb: NDArray[np.uint8]  # (H, W, 3) uint8 RGB
    raw_depth_m: NDArray[np.float32]  # (H, W) float32 meters (unfilled aligned depth, 0 = void)
    filtered_depth_m: NDArray[np.float32]  # (H, W) float32 meters (post-processed & aligned)
    intrinsics: CameraIntrinsics
    timestamp_s: float
    source: str = "realsense_d435"
    robot_pose_base_T_ee: Optional[NDArray[np.float64]] = None  # (4, 4) optional for Phase 2-3


@dataclass
class DepthQualityReport:
    """Contact-patch completeness (CPC) and range diagnostics."""

    # CPC = fraction of ROI pixels (whole frame if no ROI) that are finite and inside
    # (min_valid_depth_m, max_valid_depth_m), in [0, 1]
    raw_cpc_ratio: float
    filtered_cpc_ratio: float
    repaired_cpc_ratio: float
    raw_min_m: float
    raw_median_m: float
    raw_max_m: float
    repaired_min_m: float
    repaired_median_m: float
    repaired_max_m: float
    status: PipelineStatus
    # Agreement between repaired depth and raw sensor depth on raw-valid pixels
    # (NaN when there were too few raw pixels to judge)
    repair_median_abs_error_m: float = float("nan")
    repair_inconsistent_ratio: float = float("nan")
    # Fraction of repaired pixels implausibly closer than anything the sensor saw
    repair_implausible_ratio: float = float("nan")
    warnings: list[str] = field(default_factory=list)


@dataclass
class DepthRepairResult:
    """Output of the neural depth repair stage (PromptDA / future C-Fast-FS)."""

    repaired_depth_m: NDArray[np.float32]  # (H, W) float32 meters (relative if not is_metric)
    model_id: str
    device: str
    inference_ms: float  # Model forward pass only
    total_ms: float = 0.0  # Prompt prep + preprocessing + forward + postprocessing
    is_metric: bool = True  # False when no valid prompt existed (monocular fallback)
    prompt_valid_ratio: float = 1.0  # Fraction of real sensor pixels in the prompt


@dataclass
class Phase1Output:
    """Complete bundle produced by Phase 1 (Capture -> Depth Repair -> Quality Gate)."""

    frame: RGBDFrame
    repair: DepthRepairResult
    quality: DepthQualityReport


@dataclass
class SegmentationResult:
    """Phase 2A output: instance mask where 0 = background and 1..N = individual carton IDs."""

    instance_mask: NDArray[np.int32]  # (H, W) int32
    num_instances: int
    foreground_mask: Optional[NDArray[np.uint8]] = None  # (H, W) 0=bg, 1=table, 2=objects
    initial_mask: Optional[NDArray[np.int32]] = None  # (H, W) pre-RRN DSN instance mask
    dsn_features: Optional[NDArray[np.float32]] = None  # Optional (C, H', W') frozen DSN features
    inference_ms: float = 0.0
    total_ms: float = 0.0
    device: str = "cpu"
    model_name: str = "uois_net_3d"


@dataclass
class PickOrderResult:
    """Phase 2B output: ranked instance IDs ordered from safest top-layer carton to bottom."""

    ranked_instance_ids: list[int]
    visibility_scores: dict[int, float]
    method: str = "geometric"  # "geometric" or "neural"
    metrics: dict[int, dict[str, float]] = field(default_factory=dict)
    inference_ms: float = 0.0


@dataclass
class SuctionPose:
    """Phase 3 output: 6-DoF suction cup pose in camera frame {C} (and optionally base {B}).

    Camera frame {C} follows standard optical convention: +X right, +Y down, +Z forward.
    ``normal_cam`` is a unit vector pointing *toward* the camera (typically normal_cam[2] < 0).
    ``pose_cam_T_grasp`` aligns +Z_grasp = -normal_cam (suction approach direction into box).
    """

    instance_id: int
    position_cam_m: NDArray[np.float64]  # (3,) xyz in meters
    normal_cam: NDArray[np.float64]  # (3,) unit surface normal pointing toward camera
    planarity_rmse_m: float
    patch_cpc: float
    pixel_uv: tuple[float, float] = (0.0, 0.0)
    patch_radius_px: float = 0.0
    visibility_score: float = 1.0
    tilt_deg: float = 0.0
    pose_cam_T_grasp: Optional[NDArray[np.float64]] = None  # (4, 4) in camera frame {C}
    pose_base_T_grasp: Optional[NDArray[np.float64]] = None  # (4, 4) in robot base frame {B}
    is_graspable: bool = True
    rejection_reasons: list[str] = field(default_factory=list)


@dataclass
class Roadmap1Output:
    """Complete end-to-end bundle produced by Roadmap 1 (Phases 1 -> 2 -> 3)."""

    frame: RGBDFrame
    repair: DepthRepairResult
    quality: DepthQualityReport
    segmentation: SegmentationResult
    pick_order: PickOrderResult
    suction_poses: list[SuctionPose]

    @property
    def best_grasp(self) -> Optional[SuctionPose]:
        """Return the highest-ranked graspable suction pose, or None if none pass checks."""
        for pose in self.suction_poses:
            if pose.is_graspable:
                return pose
        return None
