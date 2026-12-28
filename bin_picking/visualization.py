"""Visualization and artifact saving utilities for Phase 1 & full Roadmap 1 inspection."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bin_picking.types import (
    CameraIntrinsics,
    Phase1Output,
    PickOrderResult,
    Roadmap1Output,
    SegmentationResult,
    SuctionPose,
)


def colorize_depth(
    depth_m: NDArray[np.float32],
    vmin: float | None = None,
    vmax: float | None = None,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> NDArray[np.uint8]:
    """Convert a metric depth map (meters) to a BGR visualization image.

    Zero / non-finite pixels (e.g., raw D435 dropouts) are rendered pure black
    so voids are visually obvious when comparing raw vs. PromptDA output.
    """
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    if not np.any(valid):
        return np.zeros((depth_m.shape[0], depth_m.shape[1], 3), dtype=np.uint8)

    if vmin is None:
        vmin = float(np.percentile(depth_m[valid], 2))
    if vmax is None:
        vmax = float(np.percentile(depth_m[valid], 98))
    if vmax <= vmin:
        vmax = vmin + 1e-3

    # Invert so closer surfaces appear brighter/warmer (standard depth-map convention)
    norm = np.clip((vmax - depth_m) / (vmax - vmin), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    bgr[~valid] = 0
    return bgr


def _add_label(img_bgr: NDArray[np.uint8], title: str, subtitle: str = "") -> NDArray[np.uint8]:
    out = img_bgr.copy()
    bar_h = 46 if subtitle else 28
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], bar_h), (18, 28, 36), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    cv2.putText(
        out,
        title,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            out,
            subtitle,
            (10, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (120, 235, 190),
            1,
            cv2.LINE_AA,
        )
    return out


def _distinct_bgr_palette(num_colors: int) -> list[tuple[int, int, int]]:
    """Generate visually distinct BGR colors using golden-ratio hue spacing (no matplotlib)."""
    colors: list[tuple[int, int, int]] = []
    for i in range(max(1, num_colors)):
        hue = int(((i * 0.618033988749895) % 1.0) * 179.0)
        sat = 210 if (i % 2 == 0) else 175
        val = 245 if (i % 3 != 2) else 205
        hsv = np.array([[[hue, sat, val]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colors


def _project_point_3d(
    pt_cam_m: NDArray[np.float64], intr: CameraIntrinsics
) -> Optional[tuple[int, int]]:
    z = float(pt_cam_m[2])
    if z <= 1e-4 or not math.isfinite(z):
        return None
    u = int(round(float(pt_cam_m[0]) * intr.fx / z + intr.cx))
    v = int(round(float(pt_cam_m[1]) * intr.fy / z + intr.cy))
    return (u, v)


def _draw_badge(
    img_bgr: NDArray[np.uint8],
    text: str,
    org: tuple[int, int],
    bg_color: tuple[int, int, int] = (20, 30, 40),
    fg_color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.48,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    h, w = img_bgr.shape[:2]
    x = max(2, min(w - tw - 8, org[0]))
    y = max(th + 6, min(h - baseline - 4, org[1]))
    cv2.rectangle(img_bgr, (x - 3, y - th - 4), (x + tw + 3, y + baseline + 2), bg_color, -1)
    cv2.putText(img_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_color, 1, cv2.LINE_AA)


def render_segmentation_overlay(
    rgb: NDArray[np.uint8],
    segmentation: SegmentationResult,
    pick_order: Optional[PickOrderResult] = None,
) -> NDArray[np.uint8]:
    """Render UOIS-Net-3D instance masks, contours, and Direct Visibility pick-order ranks."""
    base_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = segmentation.instance_mask
    ids = [int(i) for i in np.unique(mask) if i > 0]
    if not ids:
        return base_bgr

    palette = _distinct_bgr_palette(len(ids))
    color_layer = base_bgr.copy()

    rank_lookup: dict[int, int] = {}
    if pick_order is not None:
        rank_lookup = {iid: idx for idx, iid in enumerate(pick_order.ranked_instance_ids, start=1)}

    for idx, inst_id in enumerate(ids):
        m = mask == inst_id
        color_layer[m] = palette[idx]

    out = cv2.addWeighted(base_bgr, 0.52, color_layer, 0.48, 0.0)

    for inst_id in ids:
        m_u8 = (mask == inst_id).astype(np.uint8)
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        is_top1 = rank_lookup.get(inst_id) == 1
        border_col = (0, 255, 255) if is_top1 else (255, 255, 255)
        cv2.drawContours(out, contours, -1, border_col, 2 if is_top1 else 1, cv2.LINE_AA)

        # Place label at interior pole of inaccessibility so it stays inside the box
        dist = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
        peak_idx = int(np.argmax(dist))
        cy, cx = divmod(peak_idx, mask.shape[1])

        if pick_order is not None and inst_id in rank_lookup:
            r = rank_lookup[inst_id]
            vis = pick_order.visibility_scores.get(inst_id, 0.0)
            label = f"#{r} v={vis:.2f}"
            bg = (0, 120, 40) if r == 1 else (25, 35, 45)
        else:
            label = f"id={inst_id}"
            bg = (25, 35, 45)
        _draw_badge(out, label, (cx - 28, cy), bg_color=bg, scale=0.44)

    return out


def render_grasp_overlay(
    rgb: NDArray[np.uint8],
    intrinsics: CameraIntrinsics,
    suction_poses: list[SuctionPose],
    segmentation: Optional[SegmentationResult] = None,
    normal_length_m: float = 0.08,
) -> NDArray[np.uint8]:
    """Render suction cup footprints, centroids, and projected 3D surface normals on RGB."""
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if segmentation is not None:
        mask = segmentation.instance_mask
        for inst_id in np.unique(mask):
            if inst_id <= 0:
                continue
            contours, _ = cv2.findContours(
                (mask == inst_id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(out, contours, -1, (180, 200, 210), 1, cv2.LINE_AA)

    first_graspable_id = next((p.instance_id for p in suction_poses if p.is_graspable), None)

    for rank_idx, pose in enumerate(suction_poses, start=1):
        cu, cv_y = int(round(pose.pixel_uv[0])), int(round(pose.pixel_uv[1]))
        radius_px = max(5, int(round(pose.patch_radius_px)))
        is_best = pose.instance_id == first_graspable_id

        if is_best:
            ring_col = (0, 235, 90)
            thick = 3
        elif pose.is_graspable:
            ring_col = (60, 210, 240)
            thick = 2
        else:
            ring_col = (40, 70, 245)
            thick = 2

        cv2.circle(out, (cu, cv_y), radius_px, ring_col, thick, cv2.LINE_AA)
        if is_best:
            cv2.circle(out, (cu, cv_y), radius_px + 4, (0, 255, 255), 1, cv2.LINE_AA)

        # Draw centroid crosshair
        cv2.drawMarker(
            out,
            (cu, cv_y),
            ring_col,
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=2,
            line_type=cv2.LINE_AA,
        )

        # Draw local 6-DoF axes for the best pick (X=red, Y=green, normal=cyan)
        if is_best and pose.pose_cam_T_grasp is not None:
            axis_len = normal_length_m * 0.75
            x_tip = _project_point_3d(
                pose.position_cam_m + axis_len * pose.pose_cam_T_grasp[:3, 0], intrinsics
            )
            y_tip = _project_point_3d(
                pose.position_cam_m + axis_len * pose.pose_cam_T_grasp[:3, 1], intrinsics
            )
            if x_tip is not None:
                cv2.line(out, (cu, cv_y), x_tip, (50, 60, 255), 2, cv2.LINE_AA)
            if y_tip is not None:
                cv2.line(out, (cu, cv_y), y_tip, (50, 230, 80), 2, cv2.LINE_AA)

        # Draw projected 3D surface normal pointing toward camera
        tip_3d = pose.position_cam_m + normal_length_m * pose.normal_cam
        tip_2d = _project_point_3d(tip_3d, intrinsics)
        if tip_2d is not None:
            arrow_col = (255, 245, 50) if pose.is_graspable else (40, 70, 245)
            cv2.arrowedLine(
                out, (cu, cv_y), tip_2d, arrow_col, 2, cv2.LINE_AA, tipLength=0.25
            )

        tag = (
            f"#{rank_idx} BEST z={pose.position_cam_m[2]:.2f}m"
            if is_best
            else f"#{rank_idx} {'OK' if pose.is_graspable else 'SKIP'} z={pose.position_cam_m[2]:.2f}m"
        )
        bg = (0, 120, 40) if is_best else ((25, 45, 55) if pose.is_graspable else (30, 30, 140))
        _draw_badge(out, tag, (cu + radius_px + 4, cv_y - 4), bg_color=bg, scale=0.45)

    return out


def build_comparison_panel(output: Phase1Output) -> NDArray[np.uint8]:
    """Build a 3-panel BGR image: RGB | Raw D435 Depth | PromptDA Repaired Depth."""
    rgb_bgr = cv2.cvtColor(output.frame.rgb, cv2.COLOR_RGB2BGR)
    raw_d = output.frame.raw_depth_m
    rep_d = output.repair.repaired_depth_m

    # Shared depth range so raw & repaired colors are directly comparable
    rep_valid = rep_d[np.isfinite(rep_d) & (rep_d > 0.0)]
    if rep_valid.size > 0:
        vmin = float(np.percentile(rep_valid, 2))
        vmax = float(np.percentile(rep_valid, 98))
    else:
        vmin, vmax = 0.2, 2.0

    raw_vis = colorize_depth(raw_d, vmin=vmin, vmax=vmax)
    rep_vis = colorize_depth(rep_d, vmin=vmin, vmax=vmax)

    q = output.quality
    p1 = _add_label(
        rgb_bgr,
        f"RGB ({output.frame.intrinsics.width}x{output.frame.intrinsics.height})",
        f"Source: {output.frame.source}",
    )
    p2 = _add_label(
        raw_vis,
        "Raw D435 Depth (black = void)",
        f"CPC: {q.raw_cpc_ratio * 100:.1f}% | Med: {q.raw_median_m:.3f}m",
    )
    p3 = _add_label(
        rep_vis,
        f"PromptDA Repaired ({output.repair.inference_ms:.1f} ms on {output.repair.device})"
        + ("" if output.repair.is_metric else " [RELATIVE, NOT METERS]"),
        f"CPC: {q.repaired_cpc_ratio * 100:.1f}% | Med: {q.repaired_median_m:.3f}m | {q.status.value}",
    )

    panel = np.hstack([p1, p2, p3])

    # Scale down slightly if wider than 1920px so it fits comfortably on 1080p monitors
    max_width = 1800
    if panel.shape[1] > max_width:
        scale = max_width / panel.shape[1]
        panel = cv2.resize(
            panel,
            (int(panel.shape[1] * scale), int(panel.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return panel


def build_roadmap1_panel(output: Roadmap1Output) -> NDArray[np.uint8]:
    """Build a 2x2 Roadmap 1 dashboard:
    Top    : RGB + Suction Grasps & Normals | UOIS-Net-3D Cartons + Direct Visibility Rank
    Bottom : Raw Depth (black = void)       | PromptDA Repaired Depth
    """
    raw_d = output.frame.raw_depth_m
    rep_d = output.repair.repaired_depth_m
    rep_valid = rep_d[np.isfinite(rep_d) & (rep_d > 0.0)]
    if rep_valid.size > 0:
        vmin = float(np.percentile(rep_valid, 2))
        vmax = float(np.percentile(rep_valid, 98))
    else:
        vmin, vmax = 0.2, 2.0

    grasp_vis = render_grasp_overlay(
        output.frame.rgb,
        output.frame.intrinsics,
        output.suction_poses,
        segmentation=output.segmentation,
    )
    seg_vis = render_segmentation_overlay(
        output.frame.rgb,
        output.segmentation,
        pick_order=output.pick_order,
    )
    raw_vis = colorize_depth(raw_d, vmin=vmin, vmax=vmax)
    rep_vis = colorize_depth(rep_d, vmin=vmin, vmax=vmax)

    best = output.best_grasp
    if best is not None:
        best_sub = (
            f"Best: id={best.instance_id} | xyz=({best.position_cam_m[0]:+.2f},"
            f"{best.position_cam_m[1]:+.2f},{best.position_cam_m[2]:.2f})m | "
            f"tilt={best.tilt_deg:.1f}deg | rmse={best.planarity_rmse_m * 1000:.1f}mm"
        )
    else:
        best_sub = f"No graspable carton found ({len(output.suction_poses)} candidates evaluated)"

    q = output.quality
    s = output.segmentation
    p = output.pick_order

    tl = _add_label(grasp_vis, "Phase 3: Suction Centroid + Surface Normals", best_sub)
    tr = _add_label(
        seg_vis,
        f"Phase 2: {s.model_name} ({s.num_instances} cartons, {s.total_ms:.0f} ms)",
        f"Visibility ({p.method}, {p.inference_ms:.1f} ms) | Top order: {p.ranked_instance_ids[:5]}",
    )
    bl = _add_label(
        raw_vis,
        f"Raw Depth ({output.frame.source})",
        f"CPC: {q.raw_cpc_ratio * 100:.1f}% | Med: {q.raw_median_m:.3f}m",
    )
    br = _add_label(
        rep_vis,
        f"Phase 1: {output.repair.model_id.split('/')[-1]} ({output.repair.total_ms:.0f} ms)",
        f"CPC: {q.repaired_cpc_ratio * 100:.1f}% | Med: {q.repaired_median_m:.3f}m | {q.status.value}",
    )

    grid = np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])

    max_width = 1600
    max_height = 960
    scale = min(1.0, max_width / grid.shape[1], max_height / grid.shape[0])
    if scale < 1.0:
        grid = cv2.resize(
            grid,
            (int(grid.shape[1] * scale), int(grid.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return grid


def _round_or_none(value: float, ndigits: int = 4) -> Optional[float]:
    """Round for JSON; NaN/inf become null (json.dumps would emit invalid 'NaN')."""
    return round(value, ndigits) if math.isfinite(value) else None


def _phase1_metadata_dict(output: Phase1Output | Roadmap1Output) -> dict:
    q = output.quality
    return {
        "source": output.frame.source,
        "timestamp_s": output.frame.timestamp_s,
        "intrinsics": asdict(output.frame.intrinsics),
        "depth_repair": {
            "model_id": output.repair.model_id,
            "device": output.repair.device,
            "inference_ms": round(output.repair.inference_ms, 2),
            "total_ms": round(output.repair.total_ms, 2),
            "is_metric": output.repair.is_metric,
            "prompt_valid_ratio": round(output.repair.prompt_valid_ratio, 4),
        },
        "quality": {
            "raw_cpc_ratio": round(q.raw_cpc_ratio, 4),
            "filtered_cpc_ratio": round(q.filtered_cpc_ratio, 4),
            "repaired_cpc_ratio": round(q.repaired_cpc_ratio, 4),
            "raw_min_m": round(q.raw_min_m, 4),
            "raw_median_m": round(q.raw_median_m, 4),
            "raw_max_m": round(q.raw_max_m, 4),
            "repaired_min_m": round(q.repaired_min_m, 4),
            "repaired_median_m": round(q.repaired_median_m, 4),
            "repaired_max_m": round(q.repaired_max_m, 4),
            "repair_median_abs_error_m": _round_or_none(q.repair_median_abs_error_m),
            "repair_inconsistent_ratio": _round_or_none(q.repair_inconsistent_ratio),
            "repair_implausible_ratio": _round_or_none(q.repair_implausible_ratio),
            "status": q.status.value,
            "warnings": q.warnings,
        },
    }


def _save_base_images(output: Phase1Output | Roadmap1Output, out_path: Path) -> None:
    rgb_bgr = cv2.cvtColor(output.frame.rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path / "rgb.png"), rgb_bgr)

    raw_mm = np.clip(np.round(output.frame.raw_depth_m * 1000.0), 0, 65535).astype(np.uint16)
    filt_mm = np.clip(np.round(output.frame.filtered_depth_m * 1000.0), 0, 65535).astype(np.uint16)
    rep_mm = np.clip(np.round(output.repair.repaired_depth_m * 1000.0), 0, 65535).astype(np.uint16)

    cv2.imwrite(str(out_path / "raw_depth_mm.png"), raw_mm)
    cv2.imwrite(str(out_path / "filtered_depth_mm.png"), filt_mm)
    cv2.imwrite(str(out_path / "repaired_depth_mm.png"), rep_mm)
    cv2.imwrite(
        str(out_path / "repaired_depth_color.png"),
        colorize_depth(output.repair.repaired_depth_m),
    )


def save_phase1_outputs(
    output: Phase1Output,
    output_dir: str | Path,
    panel: Optional[NDArray[np.uint8]] = None,
) -> Path:
    """Save RGB, 16-bit metric depths (mm), colorized depth, comparison panel, and metadata.

    Pass a prebuilt ``panel`` (from ``build_comparison_panel``) to avoid rebuilding it.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _save_base_images(output, out_path)

    if panel is None:
        panel = build_comparison_panel(output)
    cv2.imwrite(str(out_path / "comparison.png"), panel)

    metadata = _phase1_metadata_dict(output)
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path


def save_roadmap1_outputs(
    output: Roadmap1Output,
    output_dir: str | Path,
    panel: Optional[NDArray[np.uint8]] = None,
) -> Path:
    """Save all Phase 1-3 images, instance masks, overlays, dashboard, and full JSON metadata."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _save_base_images(output, out_path)

    cv2.imwrite(
        str(out_path / "instance_mask.png"),
        np.clip(output.segmentation.instance_mask, 0, 65535).astype(np.uint16),
    )
    cv2.imwrite(
        str(out_path / "segmentation_overlay.png"),
        render_segmentation_overlay(output.frame.rgb, output.segmentation, output.pick_order),
    )
    cv2.imwrite(
        str(out_path / "grasps_overlay.png"),
        render_grasp_overlay(
            output.frame.rgb,
            output.frame.intrinsics,
            output.suction_poses,
            segmentation=output.segmentation,
        ),
    )
    if panel is None:
        panel = build_roadmap1_panel(output)
    cv2.imwrite(str(out_path / "roadmap1_dashboard.png"), panel)

    metadata = _phase1_metadata_dict(output)
    metadata["segmentation"] = {
        "model_name": output.segmentation.model_name,
        "device": output.segmentation.device,
        "num_instances": output.segmentation.num_instances,
        "inference_ms": round(output.segmentation.inference_ms, 2),
        "total_ms": round(output.segmentation.total_ms, 2),
    }
    metadata["pick_order"] = {
        "method": output.pick_order.method,
        "inference_ms": round(output.pick_order.inference_ms, 2),
        "ranked_instance_ids": output.pick_order.ranked_instance_ids,
        "visibility_scores": {
            str(k): round(v, 4) for k, v in output.pick_order.visibility_scores.items()
        },
        "metrics": {
            str(k): {mk: _round_or_none(mv, 4) for mk, mv in m.items()}
            for k, m in output.pick_order.metrics.items()
        },
    }
    metadata["suction_poses"] = [
        {
            "rank": idx,
            "instance_id": p.instance_id,
            "is_graspable": p.is_graspable,
            "rejection_reasons": p.rejection_reasons,
            "visibility_score": round(p.visibility_score, 4),
            "pixel_uv": [round(p.pixel_uv[0], 2), round(p.pixel_uv[1], 2)],
            "position_cam_m": [round(float(v), 5) for v in p.position_cam_m],
            "normal_cam": [round(float(v), 5) for v in p.normal_cam],
            "tilt_deg": round(p.tilt_deg, 2),
            "planarity_rmse_m": round(p.planarity_rmse_m, 5),
            "patch_cpc": round(p.patch_cpc, 4),
            "pose_cam_T_grasp": (
                [[round(float(c), 6) for c in row] for row in p.pose_cam_T_grasp]
                if p.pose_cam_T_grasp is not None
                else None
            ),
            "pose_base_T_grasp": (
                [[round(float(c), 6) for c in row] for row in p.pose_base_T_grasp]
                if p.pose_base_T_grasp is not None
                else None
            ),
        }
        for idx, p in enumerate(output.suction_poses, start=1)
    ]
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path


def show_comparison_window(
    output: Phase1Output,
    window_name: str = "Roadmap 1 - Phase 1 (PromptDA)",
    panel: Optional[NDArray[np.uint8]] = None,
) -> None:
    """Display the 3-panel Phase 1 comparison window until any key is pressed."""
    if panel is None:
        panel = build_comparison_panel(output)
    cv2.imshow(window_name, panel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def show_roadmap1_window(
    output: Roadmap1Output,
    window_name: str = "Roadmap 1 - Complete Pipeline (PromptDA + Segmentation + Visibility + Suction)",
    panel: Optional[NDArray[np.uint8]] = None,
) -> None:
    """Display the 2x2 Roadmap 1 dashboard until any key is pressed."""
    if panel is None:
        panel = build_roadmap1_panel(output)
    cv2.imshow(window_name, panel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
