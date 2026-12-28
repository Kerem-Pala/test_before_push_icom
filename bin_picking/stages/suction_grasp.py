"""Phase 3: 6-DoF Centroid + Surface Normal suction grasp synthesis.

Designed for decently stacked cardboard cartons (no heavy Seg2Grasp RANSAC required):
for each carton in pick-order priority, computes a collision-safe interior centroid,
fits the local top-face surface normal via outlier-trimmed PCA, constructs a clean
right-handed 6-DoF suction pose aligned with the box's major axis, and gates on
planarity, tilt, clearance, and contact-patch completeness (CPC).
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bin_picking.config import SuctionGraspConfig
from bin_picking.types import (
    CameraIntrinsics,
    DepthRepairResult,
    PickOrderResult,
    RGBDFrame,
    SegmentationResult,
    SuctionPose,
)
from bin_picking.utils import compute_base_T_cam, select_metric_depth, valid_depth_mask

logger = logging.getLogger(__name__)

__all__ = [
    "CentroidNormalSuctionSynthesizer",
    "SuctionGraspSynthesizer",
    "SuctionPose",
]


class SuctionGraspSynthesizer(ABC):
    """Base interface for Phase 3 6-DoF suction pose synthesis."""

    @abstractmethod
    def synthesize(
        self,
        frame: RGBDFrame,
        depth: DepthRepairResult,
        segmentation: SegmentationResult,
        pick_order: PickOrderResult,
    ) -> list[SuctionPose]:
        """Compute ranked 6-DoF suction poses with contact-patch quality gating."""


def _find_safe_centroid(
    mask_crop_u8: NDArray[np.uint8],
    cup_radius_px: float,
) -> tuple[float, float, float]:
    """Return ``(local_u, local_v, inscribed_radius_px)`` safely inside the carton mask.

    Prefers the true geometric centroid (balanced center-of-mass lift) whenever it
    clears the mask edges; snaps into the safe interior or pole of inaccessibility
    for concave/occluded masks so the suction cup never lands on an edge.
    """
    dist = cv2.distanceTransform(mask_crop_u8, cv2.DIST_L2, 5)
    max_dist = float(dist.max())

    ys, xs = np.nonzero(mask_crop_u8)
    mean_u = float(np.mean(xs))
    mean_v = float(np.mean(ys))

    h, w = mask_crop_u8.shape
    iu = int(np.clip(round(mean_u), 0, w - 1))
    iv = int(np.clip(round(mean_v), 0, h - 1))
    safe_margin = min(cup_radius_px, max_dist * 0.85)

    if mask_crop_u8[iv, iu] > 0 and float(dist[iv, iu]) >= safe_margin:
        return mean_u, mean_v, max_dist

    # Try the interior core that clears the suction cup radius
    safe_core = dist >= max(cup_radius_px, 1.0)
    if np.any(safe_core):
        sy, sx = np.nonzero(safe_core)
        core_u = float(np.mean(sx))
        core_v = float(np.mean(sy))
        ciu = int(np.clip(round(core_u), 0, w - 1))
        civ = int(np.clip(round(core_v), 0, h - 1))
        if safe_core[civ, ciu]:
            return core_u, core_v, max_dist
        # Core itself is concave: pick core pixel closest to the geometric centroid
        d2 = (sx - mean_u) ** 2 + (sy - mean_v) ** 2
        best = int(np.argmin(d2))
        return float(sx[best]), float(sy[best]), max_dist

    # Box is narrower than 2 * cup_radius: pick pole of inaccessibility (max clearance)
    peak_idx = int(np.argmax(dist))
    pv, pu = divmod(peak_idx, w)
    return float(pu), float(pv), max_dist


def _box_major_axis_2d(mask_crop_u8: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Estimate the box's 2D major axis direction [dx, dy, 0] in image plane via minAreaRect."""
    contours, _ = cv2.findContours(mask_crop_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pts = np.vstack(contours)
    (_, (rw, rh), angle_deg) = cv2.minAreaRect(pts)
    rad = math.radians(angle_deg)
    # OpenCV minAreaRect angle corresponds to the 'width' edge
    if rh > rw:
        rad += math.pi / 2.0
    vec = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
    # Canonicalize sign so +X_grasp points broadly toward camera +X (reduces wrist flips)
    if vec[0] < 0.0 or (abs(vec[0]) < 1e-6 and vec[1] < 0.0):
        vec = -vec
    return vec


def _build_pose_matrix(
    position_cam_m: NDArray[np.float64],
    normal_cam: NDArray[np.float64],
    major_axis_hint: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build a right-handed 4x4 grasp pose matrix ``cam_T_grasp`` (det(R) = +1).

    Convention:
    - Origin at ``position_cam_m`` on the carton top face.
    - ``+Z_grasp = -normal_cam`` (suction cup approach axis pointing into the carton).
    - ``+X_grasp`` aligned with the box's major axis projected onto the contact plane.
    - ``+Y_grasp = cross(Z_grasp, X_grasp)``.
    """
    z_axis = -normal_cam / max(1e-12, float(np.linalg.norm(normal_cam)))

    x_proj = major_axis_hint - float(np.dot(major_axis_hint, z_axis)) * z_axis
    x_norm = float(np.linalg.norm(x_proj))
    if x_norm < 1e-6:
        fallback = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(z_axis[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        x_proj = fallback - float(np.dot(fallback, z_axis)) * z_axis
        x_norm = float(np.linalg.norm(x_proj))
    x_axis = x_proj / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(1e-12, float(np.linalg.norm(y_axis)))

    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = position_cam_m
    return pose


def _fit_trimmed_plane(
    points: NDArray[np.float64],
    outlier_thresh_m: float,
    min_points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Closed-form PCA plane fit with one outlier-trimming pass.

    Returns ``(plane_center, unit_normal)`` where ``unit_normal`` points toward the camera.
    """
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    normal = vt[2]

    residuals = (points - center) @ normal
    inliers = np.abs(residuals) <= outlier_thresh_m
    n_inliers = int(np.count_nonzero(inliers))
    if min_points <= n_inliers < points.shape[0]:
        pts_in = points[inliers]
        center = pts_in.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_in - center, full_matrices=False)
        normal = vt[2]

    norm_len = float(np.linalg.norm(normal))
    if norm_len < 1e-12:
        normal = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        normal = normal / norm_len

    # Orient surface normal toward camera origin (viewing ray from point to camera is -center)
    if float(np.dot(normal, -center)) < 0.0:
        normal = -normal
    return center, normal


def _backproject_pixels(
    us: NDArray[np.float64],
    vs: NDArray[np.float64],
    zs: NDArray[np.float64],
    intr: CameraIntrinsics,
) -> NDArray[np.float64]:
    """Back-project pixels to standard camera optical frame {C} (+X right, +Y down, +Z forward)."""
    xs = (us - intr.cx) * zs / intr.fx
    ys = (vs - intr.cy) * zs / intr.fy
    return np.column_stack((xs, ys, zs))


class CentroidNormalSuctionSynthesizer(SuctionGraspSynthesizer):
    """Phase 3 suction pose synthesizer using interior centroid + local PCA surface normal."""

    def __init__(self, config: Optional[SuctionGraspConfig] = None) -> None:
        self.config = config or SuctionGraspConfig()

    def synthesize(
        self,
        frame: RGBDFrame,
        depth: DepthRepairResult,
        segmentation: SegmentationResult,
        pick_order: PickOrderResult,
    ) -> list[SuctionPose]:
        if self.config.require_metric_depth and not depth.is_metric:
            logger.warning(
                "Depth repair output is NOT metric (monocular fallback); refusing to synthesize "
                "3D suction poses."
            )
            return []

        if not pick_order.ranked_instance_ids:
            return []

        depth_m = select_metric_depth(frame, depth)
        raw_m = frame.raw_depth_m
        inst_mask = segmentation.instance_mask
        intr = frame.intrinsics
        base_T_cam = compute_base_T_cam(frame.robot_pose_base_T_ee, self.config.hand_eye_ee_T_cam)

        valid_rep = valid_depth_mask(
            depth_m, self.config.min_valid_depth_m, self.config.max_valid_depth_m
        )
        valid_raw = valid_depth_mask(
            raw_m, self.config.min_valid_depth_m, self.config.max_valid_depth_m
        )

        poses: list[SuctionPose] = []
        for inst_id in pick_order.ranked_instance_ids:
            pose = self._synthesize_single(
                inst_id=inst_id,
                inst_mask=inst_mask,
                depth_m=depth_m,
                valid_rep=valid_rep,
                valid_raw=valid_raw,
                intr=intr,
                visibility_score=pick_order.visibility_scores.get(inst_id, 0.0),
                base_T_cam=base_T_cam,
            )
            if pose is not None:
                poses.append(pose)

        return poses

    def _synthesize_single(
        self,
        inst_id: int,
        inst_mask: NDArray[np.int32],
        depth_m: NDArray[np.float32],
        valid_rep: NDArray[np.bool_],
        valid_raw: NDArray[np.bool_],
        intr: CameraIntrinsics,
        visibility_score: float,
        base_T_cam: Optional[NDArray[np.float64]],
    ) -> Optional[SuctionPose]:
        ys, xs = np.nonzero(inst_mask == inst_id)
        if ys.size == 0:
            return None

        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())

        mask_crop = inst_mask[y0 : y1 + 1, x0 : x1 + 1] == inst_id
        depth_crop = depth_m[y0 : y1 + 1, x0 : x1 + 1]
        vrep_crop = valid_rep[y0 : y1 + 1, x0 : x1 + 1]
        vraw_crop = valid_raw[y0 : y1 + 1, x0 : x1 + 1]

        mask_valid = mask_crop & vrep_crop
        if int(np.count_nonzero(mask_valid)) < self.config.min_patch_points:
            return None

        z_med = float(np.median(depth_crop[mask_valid]))
        px_per_m = 0.5 * (intr.fx + intr.fy) / max(z_med, 1e-3)
        cup_radius_px = self.config.suction_cup_radius_m * px_per_m

        mask_u8 = mask_crop.astype(np.uint8)
        local_u, local_v, max_dist_px = _find_safe_centroid(mask_u8, cup_radius_px)
        global_u = local_u + x0
        global_v = local_v + y0
        inscribed_radius_m = max_dist_px / max(px_per_m, 1e-6)

        # Local contact patch around the safe centroid for surface normal fitting
        patch_r_m = max(
            self.config.suction_cup_radius_m * self.config.patch_radius_scale,
            self.config.min_patch_radius_m,
        )
        patch_r_px = max(3.0, patch_r_m * px_per_m)

        ch, cw = mask_crop.shape
        yy, xx = np.indices((ch, cw), dtype=np.float32)
        dist2 = (xx - local_u) ** 2 + (yy - local_v) ** 2

        patch_mask = mask_valid & (dist2 <= patch_r_px * patch_r_px)
        # If box is tiny and circular patch has too few points, widen to the whole mask
        if int(np.count_nonzero(patch_mask)) < self.config.min_patch_points:
            patch_mask = mask_valid

        py, px = np.nonzero(patch_mask)
        if py.size < self.config.min_patch_points:
            return None

        pts = _backproject_pixels(
            us=(px + x0).astype(np.float64),
            vs=(py + y0).astype(np.float64),
            zs=depth_crop[py, px].astype(np.float64),
            intr=intr,
        )
        plane_center, normal_cam = _fit_trimmed_plane(
            pts,
            outlier_thresh_m=self.config.outlier_thresh_m,
            min_points=self.config.min_patch_points,
        )

        # Intersect the centroid pixel ray with the fitted top plane so the 3D grasp point
        # sits cleanly on the carton surface directly at (global_u, global_v)
        ray = np.array(
            [(global_u - intr.cx) / intr.fx, (global_v - intr.cy) / intr.fy, 1.0],
            dtype=np.float64,
        )
        denom = float(np.dot(ray, normal_cam))
        if abs(denom) > 1e-6:
            t_hit = float(np.dot(plane_center, normal_cam)) / denom
            if self.config.min_valid_depth_m < t_hit < self.config.max_valid_depth_m:
                position_cam_m = t_hit * ray
            else:
                position_cam_m = plane_center
        else:
            position_cam_m = plane_center

        # Planarity RMSE over the contact patch
        residuals = (pts - position_cam_m) @ normal_cam
        planarity_rmse_m = float(np.sqrt(np.mean(residuals * residuals)))

        # Raw sensor CPC and repaired-depth coverage under the actual suction cup footprint
        cup_r_eff = max(cup_radius_px, 3.0)
        cup_footprint = mask_crop & (dist2 <= cup_r_eff * cup_r_eff)
        n_cup = int(np.count_nonzero(cup_footprint))
        patch_cpc = float(np.count_nonzero(cup_footprint & vraw_crop)) / n_cup if n_cup > 0 else 0.0
        repaired_cup_cpc = (
            float(np.count_nonzero(cup_footprint & vrep_crop)) / n_cup if n_cup > 0 else 0.0
        )

        # Tilt relative to camera optical axis (-Z_cam points straight back at camera)
        cos_tilt = float(np.clip(-normal_cam[2], -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))

        # Construct 6-DoF grasp pose matrices
        major_axis = _box_major_axis_2d(mask_u8)
        pose_cam = _build_pose_matrix(position_cam_m, normal_cam, major_axis)
        pose_base = (base_T_cam @ pose_cam) if base_T_cam is not None else None

        # Contact-patch quality gating
        reasons: list[str] = []
        if repaired_cup_cpc < self.config.min_repaired_patch_cpc:
            reasons.append(
                f"incomplete repaired contact patch ({repaired_cup_cpc * 100:.1f}% < "
                f"{self.config.min_repaired_patch_cpc * 100:.0f}%)"
            )
        if planarity_rmse_m > self.config.max_planarity_rmse_m:
            reasons.append(
                f"non-planar patch (RMSE {planarity_rmse_m * 1000:.1f} mm > "
                f"{self.config.max_planarity_rmse_m * 1000:.1f} mm)"
            )
        if tilt_deg > self.config.max_tilt_deg:
            reasons.append(
                f"excessive surface tilt ({tilt_deg:.1f} deg > {self.config.max_tilt_deg:.1f} deg)"
            )
        min_req_radius = self.config.suction_cup_radius_m * self.config.min_clearance_ratio
        if inscribed_radius_m < min_req_radius:
            reasons.append(
                f"insufficient suction clearance (inscribed R={inscribed_radius_m * 1000:.1f} mm < "
                f"{min_req_radius * 1000:.1f} mm)"
            )
        if self.config.min_patch_cpc > 0.0 and patch_cpc < self.config.min_patch_cpc:
            reasons.append(
                f"low raw contact-patch CPC ({patch_cpc * 100:.1f}% < "
                f"{self.config.min_patch_cpc * 100:.0f}%)"
            )

        return SuctionPose(
            instance_id=inst_id,
            position_cam_m=position_cam_m,
            normal_cam=normal_cam,
            planarity_rmse_m=planarity_rmse_m,
            patch_cpc=patch_cpc,
            pixel_uv=(global_u, global_v),
            patch_radius_px=float(cup_radius_px),
            visibility_score=visibility_score,
            tilt_deg=tilt_deg,
            pose_cam_T_grasp=pose_cam,
            pose_base_T_grasp=pose_base,
            is_graspable=(len(reasons) == 0),
            rejection_reasons=reasons,
        )
