"""Task-relevant depth quality checks (CPC, repair consistency, D435 sweet spot, status flags)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from bin_picking.config import QualityGateConfig
from bin_picking.types import DepthQualityReport, DepthRepairResult, PipelineStatus, RGBDFrame
from bin_picking.utils import valid_depth_mask


def _in_range_mask(
    depth_m: NDArray[np.float32], min_valid: float, max_valid: float
) -> NDArray[np.bool_]:
    return valid_depth_mask(depth_m, min_valid, max_valid)


def _check_roi(roi_mask: Optional[NDArray[np.bool_]], shape: tuple[int, ...], name: str) -> None:
    if roi_mask is not None and roi_mask.shape != shape:
        raise ValueError(
            f"roi_mask shape {roi_mask.shape} does not match {name} shape {shape}."
        )


def _valid_stats(
    depth_m: NDArray[np.float32],
    min_valid: float,
    max_valid: float,
    roi_mask: Optional[NDArray[np.bool_]] = None,
) -> tuple[float, float, float, float]:
    """Return (cpc_ratio, min_m, median_m, max_m) for in-range pixels inside the ROI."""
    valid_mask = _in_range_mask(depth_m, min_valid, max_valid)
    if roi_mask is not None:
        roi_count = int(np.count_nonzero(roi_mask))
        if roi_count == 0:
            return 0.0, 0.0, 0.0, 0.0
        valid_mask = valid_mask & roi_mask
        cpc = float(np.count_nonzero(valid_mask)) / roi_count
    else:
        cpc = float(np.mean(valid_mask))
    if not np.any(valid_mask):
        return 0.0, 0.0, 0.0, 0.0
    vals = depth_m[valid_mask]
    return cpc, float(np.min(vals)), float(np.median(vals)), float(np.max(vals))


def _repair_consistency(
    raw_m: NDArray[np.float32],
    repaired_m: NDArray[np.float32],
    cfg: QualityGateConfig,
    roi_mask: Optional[NDArray[np.bool_]],
) -> tuple[float, float]:
    """Compare repaired depth against real sensor readings where the sensor was valid.

    Returns (median_abs_error_m, inconsistent_ratio), or (nan, nan) if not enough
    raw pixels exist to judge.
    """
    if raw_m.shape != repaired_m.shape:
        return float("nan"), float("nan")
    mask = _in_range_mask(raw_m, cfg.min_valid_depth_m, cfg.max_valid_depth_m)
    mask &= np.isfinite(repaired_m)
    if roi_mask is not None:
        mask &= roi_mask
    if int(np.count_nonzero(mask)) < cfg.min_consistency_pixels:
        return float("nan"), float("nan")
    raw_vals = raw_m[mask]
    err = np.abs(repaired_m[mask] - raw_vals)
    tol = cfg.consistency_abs_tol_m + cfg.consistency_rel_tol * raw_vals
    return float(np.median(err)), float(np.mean(err > tol))


def _repair_implausible_ratio(
    raw_m: NDArray[np.float32],
    repaired_m: NDArray[np.float32],
    cfg: QualityGateConfig,
    roi_mask: Optional[NDArray[np.bool_]],
) -> float:
    """Fraction of repaired pixels that are non-positive or closer than the sensor's
    nearest reliable reading (1st percentile) minus a margin.

    Catches hallucinated near-depth inside raw voids, where the consistency check
    has no ground truth. Returns nan if too few raw pixels exist.
    """
    if raw_m.shape != repaired_m.shape:
        return float("nan")
    raw_mask = _in_range_mask(raw_m, cfg.min_valid_depth_m, cfg.max_valid_depth_m)
    if roi_mask is not None:
        raw_mask &= roi_mask
    if int(np.count_nonzero(raw_mask)) < cfg.min_consistency_pixels:
        return float("nan")
    near_limit = float(np.percentile(raw_m[raw_mask], 1)) - cfg.implausible_near_margin_m
    rep = repaired_m if roi_mask is None else repaired_m[roi_mask]
    with np.errstate(invalid="ignore"):
        # Only positive depth readings closer than near_limit are hallucinated near-depth;
        # voids (0) are already tracked by repaired_cpc_ratio.
        implausible = np.isfinite(rep) & (rep > 0.0) & (rep < near_limit)
    return float(np.mean(implausible))


def evaluate_depth_quality(
    frame: RGBDFrame,
    repair: DepthRepairResult,
    config: QualityGateConfig | None = None,
    roi_mask: Optional[NDArray[np.bool_]] = None,
) -> DepthQualityReport:
    """Evaluate raw vs. repaired depth integrity and produce an explicit status flag.

    Follows PDF Section 5 (Active Retreat / NBV Fallback):
    - Never silently discard frames/targets with low CPC (<30%).
    - Report explicit status flags plus actionable camera-range warnings.

    Args:
        roi_mask: Optional (H, W) bool mask of the contact patch / target region
            (e.g. a Phase 2 instance mask). Without it, statistics cover the whole
            frame including background.

    Note: a neural repair always returns a dense map, so repaired CPC alone cannot
    reveal hallucinated depth. The gate therefore also checks that the repaired
    depth agrees with the raw sensor wherever the sensor produced a reading.
    """
    cfg = config or QualityGateConfig()
    _check_roi(roi_mask, frame.raw_depth_m.shape, "raw_depth_m")

    raw_cpc, raw_min, raw_med, raw_max = _valid_stats(
        frame.raw_depth_m, cfg.min_valid_depth_m, cfg.max_valid_depth_m, roi_mask
    )
    filt_roi = roi_mask if (roi_mask is not None and roi_mask.shape == frame.filtered_depth_m.shape) else None
    filt_cpc, _, _, _ = _valid_stats(
        frame.filtered_depth_m, cfg.min_valid_depth_m, cfg.max_valid_depth_m, filt_roi
    )
    _check_roi(roi_mask, repair.repaired_depth_m.shape, "repaired_depth_m")
    rep_cpc, rep_min, rep_med, rep_max = _valid_stats(
        repair.repaired_depth_m, cfg.min_valid_depth_m, cfg.max_valid_depth_m, roi_mask
    )

    warnings: list[str] = []
    med_abs_err, inconsistent_ratio = float("nan"), float("nan")
    implausible_ratio = float("nan")

    if raw_cpc < cfg.min_valid_cpc_ratio:
        warnings.append(
            f"Raw D435 valid pixel ratio (CPC={raw_cpc * 100:.1f}%) is below "
            f"{cfg.min_valid_cpc_ratio * 100:.0f}% threshold."
        )

    if not repair.is_metric:
        status = PipelineStatus.DEPTH_NOT_METRIC
        warnings.append(
            f"PromptDA had no usable depth prompt ({repair.prompt_valid_ratio * 100:.2f}% valid); "
            "output is relative depth, NOT meters. Do not use it for grasping. "
            "Trigger Active Retreat (15-25 cm) or Next-Best-View tilt (15-20 deg)."
        )
    else:
        med_abs_err, inconsistent_ratio = _repair_consistency(
            frame.raw_depth_m, repair.repaired_depth_m, cfg, roi_mask
        )
        implausible_ratio = _repair_implausible_ratio(
            frame.raw_depth_m, repair.repaired_depth_m, cfg, roi_mask
        )

        # Prefer the real sensor median for range advice; fall back to repaired depth
        if raw_cpc >= cfg.min_valid_cpc_ratio:
            range_med, range_src = raw_med, "raw"
        else:
            range_med, range_src = rep_med, "repaired"
        if 0.0 < range_med < cfg.min_safe_distance_m:
            warnings.append(
                f"Median distance ({range_med * 100:.1f} cm, {range_src}) is under D435's "
                f"{cfg.min_safe_distance_m * 100:.0f} cm optical focus limit; consider retracting "
                f"arm 15-25 cm or tilting 15-20 deg."
            )
        elif range_med > cfg.ideal_max_distance_m:
            warnings.append(
                f"Median distance ({range_med * 100:.1f} cm, {range_src}) is above the ideal "
                f"55-{cfg.ideal_max_distance_m * 100:.0f} cm global scanning band "
                f"(higher Z^2 RMS noise)."
            )

        inconsistent = (
            np.isfinite(inconsistent_ratio) and inconsistent_ratio > cfg.max_inconsistent_ratio
        )
        implausible = (
            np.isfinite(implausible_ratio) and implausible_ratio > cfg.max_implausible_ratio
        )
        if rep_cpc < cfg.min_valid_cpc_ratio:
            status = PipelineStatus.DEPTH_INVALID_TOO_CLOSE_OR_GLOSSY
            warnings.append(
                f"Only {rep_cpc * 100:.1f}% of repaired depth is inside the valid "
                f"{cfg.min_valid_depth_m:.2f}-{cfg.max_valid_depth_m:.2f} m range. Trigger Active "
                "Retreat (15-25 cm) or Next-Best-View tilt (15-20 deg)."
            )
        elif inconsistent or implausible:
            status = PipelineStatus.DEPTH_REPAIR_INCONSISTENT
            if inconsistent:
                warnings.append(
                    f"Repaired depth disagrees with raw sensor depth on {inconsistent_ratio * 100:.1f}% "
                    f"of raw-valid pixels (median |error| {med_abs_err * 1000:.1f} mm, threshold "
                    f"{cfg.max_inconsistent_ratio * 100:.0f}%). Repair may be hallucinating."
                )
            if implausible:
                warnings.append(
                    f"{implausible_ratio * 100:.1f}% of repaired pixels are closer than anything the "
                    f"sensor measured (threshold {cfg.max_implausible_ratio * 100:.0f}%). Possible "
                    "hallucinated near-depth in sensor voids, or an object below the D435 Min-Z "
                    "(retract 15-25 cm)."
                )
        elif raw_cpc < cfg.min_valid_cpc_ratio:
            status = PipelineStatus.REPAIRED_FROM_LOW_CPC
        else:
            status = PipelineStatus.OK

    return DepthQualityReport(
        raw_cpc_ratio=raw_cpc,
        filtered_cpc_ratio=filt_cpc,
        repaired_cpc_ratio=rep_cpc,
        raw_min_m=raw_min,
        raw_median_m=raw_med,
        raw_max_m=raw_max,
        repaired_min_m=rep_min,
        repaired_median_m=rep_med,
        repaired_max_m=rep_max,
        status=status,
        repair_median_abs_error_m=med_abs_err,
        repair_inconsistent_ratio=inconsistent_ratio,
        repair_implausible_ratio=implausible_ratio,
        warnings=warnings,
    )
