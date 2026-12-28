"""Distance-invariant RGB-D geometric features, 3D seam/rim refinement, and factory guardrails.

Single source of truth shared between training (``RGBDCocoDataset``) and live
inference (``RFDETRRGBDSegmenter``) so train/inference preprocessing stays
byte-for-byte identical.

Supported ``geometry_mode`` values:
- ``"rgb"``       : 3 channels — ImageNet-normalized RGB.
- ``"rgbd_rel"``  : 4 channels — RGB + multi-scale distance-invariant relative height.
- ``"rgbd_geom"`` : 7 channels — RGB + multi-scale relative height + 3D surface normals ``(nx, ny, nz)``.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional, Sequence

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from bin_picking.types import CameraIntrinsics
from bin_picking.utils import remap_instance_mask, standardize_rgb_imagenet, valid_depth_mask

logger = logging.getLogger(__name__)

GeometryMode = Literal["rgb", "rgbd_rel", "rgbd_geom", "rgbd_dual"]

GEOMETRY_MODE_CHANNELS: dict[str, int] = {
    "rgb": 3,
    "rgbd_rel": 4,
    "rgbd_geom": 7,
    "rgbd_dual": 8,  # 3 RGB + 5 Pure-Geometry (rel_depth, nx, ny, nz, 3D seam/edge magnitude)
}


def channels_for_geometry_mode(mode: str) -> int:
    if mode not in GEOMETRY_MODE_CHANNELS:
        raise ValueError(
            f"Unknown geometry_mode {mode!r}; expected one of {sorted(GEOMETRY_MODE_CHANNELS)}."
        )
    return GEOMETRY_MODE_CHANNELS[mode]


def resize_depth_valid(
    depth_m: NDArray[np.float32],
    target_wh: tuple[int, int],
    min_valid_m: float = 0.05,
    max_valid_m: float = 10.0,
) -> NDArray[np.float32]:
    """Resize a metric depth map without bleeding invalid zeros into valid pixels."""
    tw, th = target_wh
    h, w = depth_m.shape[:2]
    if (h, w) == (th, tw):
        return depth_m.astype(np.float32, copy=False)

    valid = valid_depth_mask(depth_m, min_valid_m, max_valid_m).astype(np.float32)
    z_clean = np.where(valid > 0.0, depth_m, 0.0).astype(np.float32)
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR
    num = cv2.resize(z_clean, (tw, th), interpolation=interp)
    den = cv2.resize(valid, (tw, th), interpolation=interp)
    out = np.zeros_like(num, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-4)
    return out


def _normalized_gaussian_depth(
    z_clean: NDArray[np.float32],
    valid_f: NDArray[np.float32],
    sigma: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    h, w = z_clean.shape[:2]
    # Only downsample wide background blurs (sigma >= 16, e.g. sigma=77 -> 615x615 kernel).
    # Keep fine crevice blurs (sigma ~8) at full resolution so 2-6mm flush carton seams stay exact.
    scale = 4 if (sigma >= 16.0 and min(h, w) >= 128) else 1
    if scale > 1:
        sw = max(16, w // scale)
        sh = max(16, h // scale)
        sx = sigma * (sw / float(w))
        sy = sigma * (sh / float(h))
        z_s = cv2.resize(z_clean, (sw, sh), interpolation=cv2.INTER_AREA)
        v_s = cv2.resize(valid_f, (sw, sh), interpolation=cv2.INTER_AREA)
        num_s = cv2.GaussianBlur(z_s, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)
        den_s = cv2.GaussianBlur(v_s, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)
        num = cv2.resize(num_s, (w, h), interpolation=cv2.INTER_LINEAR)
        den = cv2.resize(den_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        num = cv2.GaussianBlur(z_clean, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        den = cv2.GaussianBlur(valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    out = np.zeros_like(z_clean)
    np.divide(num, den, out=out, where=den > 1e-5)
    return out, den


def compute_local_relative_depth(
    depth_m: NDArray[np.float32],
    clip_m: float = 0.15,
    min_valid_m: float = 0.05,
    max_valid_m: float = 10.0,
    blur_sigma_frac: float = 0.20,
) -> NDArray[np.float32]:
    """Compute distance-invariant multi-scale relative height feature in ``[-1, +1]``.

    Combines:
    1. Wide normalized Gaussian local background + 88th-percentile scene background anchor
       (so even wall-to-wall top-layer boxes filling 80% of the FOV keep a strong positive
       elevation signal, while an empty floor stays near ``0.0``).
    2. Fine-scale crevice highlight (sharpens subtle 2-6 mm flush seams between touching cartons).
    3. Exact global shift invariance: adding any constant ``+dZ`` (changing camera mounting height)
       leaves every term mathematically unchanged.
    4. Void pixels (``depth <= 0``) never bleed into neighbors and map cleanly to ``0.0``.
    """
    h, w = depth_m.shape[:2]
    valid = valid_depth_mask(depth_m, min_valid_m, max_valid_m)
    if not np.any(valid):
        return np.zeros((h, w), dtype=np.float32)

    valid_f = valid.astype(np.float32)
    z_clean = np.where(valid, depth_m, 0.0).astype(np.float32)
    # 88th percentile tracks the floor/pallet/lower-layer even when boxes cover 80% of the frame;
    # 10th percentile tracks the topmost carton layer so dynamic range adapts to tall conveyors/stacks
    # while staying 100% invariant to any global camera height shift (+dZ cancels in all differences!).
    sub_v = valid[::2, ::2]
    d_sub = depth_m[::2, ::2][sub_v] if np.any(sub_v) else depth_m[valid]
    z_fg_p10, z_scene_bg = (np.float32(v) for v in np.percentile(d_sub, [10.0, 88.0]))

    sigma_wide = max(12.0, float(min(h, w)) * blur_sigma_frac)
    z_local, den_wide = _normalized_gaussian_depth(z_clean, valid_f, sigma_wide)

    sigma_fine = max(2.5, float(min(h, w)) * 0.022)
    z_fine, den_fine = _normalized_gaussian_depth(z_clean, valid_f, sigma_fine)

    # Smooth non-saturating multi-scale tanh keeps small 2-15cm steps crisp WITHOUT clipping
    # multi-layer stacks (+20..100cm above floor) to the same +1.0 value, so an upper carton
    # and a larger lower carton beneath it always retain distinct, strictly monotonic heights.
    scene_span = max(0.0, float(z_scene_bg - z_fg_p10))
    scale_global = np.float32(max(clip_m * 2.2, 0.35, scene_span * 0.70))
    scale_local = np.float32(max(clip_m * 0.67, 0.10))
    global_rel = np.tanh((z_scene_bg - z_clean) / scale_global)
    local_rel = np.tanh((z_local - z_clean) / scale_local)
    fine_seam = np.clip((z_fine - z_clean) / np.float32(0.025), -1.0, 1.0)

    good = valid & (den_wide > 1e-5) & (den_fine > 1e-5)
    rel = np.where(
        good,
        np.clip(0.45 * global_rel + 0.40 * local_rel + 0.15 * fine_seam, -1.0, 1.0),
        0.0,
    )
    return rel.astype(np.float32)


def compute_surface_normals_map(
    depth_m: NDArray[np.float32],
    intrinsics: Optional[CameraIntrinsics] = None,
    min_valid_m: float = 0.05,
    max_valid_m: float = 10.0,
) -> NDArray[np.float32]:
    """Compute dense camera-facing unit surface normals ``(H, W, 3)`` in ``[-1, +1]``.

    Camera frame ``{C}``: ``+X`` right, ``+Y`` down, ``+Z`` forward; normals point toward
    the camera (``nz <= 0``). 100% lighting-invariant and distance-invariant.
    """
    h, w = depth_m.shape[:2]
    valid = valid_depth_mask(depth_m, min_valid_m, max_valid_m)
    if not np.any(valid):
        return np.zeros((h, w, 3), dtype=np.float32)

    if intrinsics is not None and intrinsics.width > 0 and intrinsics.height > 0:
        sx = w / float(intrinsics.width)
        sy = h / float(intrinsics.height)
        fx = float(intrinsics.fx) * sx
        fy = float(intrinsics.fy) * sy
        cx = float(intrinsics.cx) * sx
        cy = float(intrinsics.cy) * sy
    else:
        fx = fy = float(max(h, w))
        cx, cy = w * 0.5, h * 0.5

    z = np.where(valid, depth_m, 0.0).astype(np.float32)
    u_vec = (np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(max(fx, 1e-3))
    v_vec = (np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(max(fy, 1e-3))
    x = z * u_vec[None, :]
    y = z * v_vec[:, None]

    dx_u = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    dy_u = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    dz_u = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3)

    dx_v = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    dy_v = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    dz_v = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3)

    nx = dy_v * dz_u - dz_v * dy_u
    ny = dz_v * dx_u - dx_v * dz_u
    nz = dx_v * dy_u - dy_v * dx_u

    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    valid_3x3 = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    good = valid_3x3 & (norm > 1e-8)

    out = np.zeros((h, w, 3), dtype=np.float32)
    inv_n = np.zeros_like(norm)
    np.divide(1.0, norm, out=inv_n, where=good)
    out[..., 0] = nx * inv_n
    out[..., 1] = ny * inv_n
    out[..., 2] = nz * inv_n

    dot_view = -(out[..., 0] * x + out[..., 1] * y + out[..., 2] * z)
    flip = good & (dot_view < 0.0)
    out[flip] *= -1.0
    out[~good] = 0.0
    return out


def compute_3d_geom_edge_map(
    depth_m: NDArray[np.float32],
    normals: NDArray[np.float32],
    depth_scale_m: float = 0.03,
    min_valid_m: float = 0.05,
    max_valid_m: float = 10.0,
) -> NDArray[np.float32]:
    """Compute lighting-invariant & distance-invariant 3D crease/step edge strength in ``[0, 1]``.

    Combines:
    - Depth discontinuity gradient ``|nabla Z|`` (sharp steps between stacked layers & pallet edges)
    - Surface-normal discontinuity ``||nabla n||`` (bevel creases between flush-touching cartons
      at the exact same height, plus carton-top-to-side-wall corners!).
    Adding any constant depth shift ``+dZ`` leaves both terms mathematically unchanged.
    """
    h, w = depth_m.shape[:2]
    valid = valid_depth_mask(depth_m, min_valid_m, max_valid_m)
    if not np.any(valid):
        return np.zeros((h, w), dtype=np.float32)

    valid_3x3 = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    z_clean = np.where(valid, depth_m, 0.0).astype(np.float32)

    # Depth step magnitude (normalized by depth_scale_m, 100% invariant to +dZ shift)
    dz_x = cv2.Sobel(z_clean, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.25)
    dz_y = cv2.Sobel(z_clean, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.25)
    z_edge = np.sqrt(dz_x * dz_x + dz_y * dz_y) / np.float32(max(depth_scale_m, 1e-4))

    # Surface-normal curl/discontinuity magnitude (highlights flush box bevel seams & 90-deg corners)
    n_edge_sq = np.zeros((h, w), dtype=np.float32)
    for c in range(3):
        nc = normals[..., c]
        gx = cv2.Sobel(nc, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.25)
        gy = cv2.Sobel(nc, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.25)
        n_edge_sq += gx * gx + gy * gy
    n_edge = np.sqrt(n_edge_sq) / np.float32(0.65)

    edge = np.clip(np.maximum(z_edge, n_edge), 0.0, 1.0)
    return np.where(valid_3x3, edge, 0.0).astype(np.float32)


def build_rgbd_tensor(
    rgb: NDArray[np.uint8],
    depth_m: Optional[NDArray[np.float32]],
    intrinsics: Optional[CameraIntrinsics],
    target_hw: tuple[int, int],
    mode: str = "rgbd_rel",
    rel_depth_clip_m: float = 0.15,
    drop_depth: bool = False,
) -> torch.Tensor:
    """Build a ``(C, H_t, W_t)`` float32 model input tensor for Pipelines 1, 2 & 3."""
    th, tw = target_hw
    channels = channels_for_geometry_mode(mode)

    rgb_res = (
        cv2.resize(
            rgb,
            (tw, th),
            interpolation=cv2.INTER_AREA if (tw < rgb.shape[1] or th < rgb.shape[0]) else cv2.INTER_LINEAR,
        )
        if rgb.shape[:2] != (th, tw)
        else rgb
    )
    rgb_norm = standardize_rgb_imagenet(rgb_res)

    if channels == 3:
        return torch.from_numpy(np.ascontiguousarray(rgb_norm.transpose(2, 0, 1)))

    out = np.zeros((channels, th, tw), dtype=np.float32)
    out[:3] = rgb_norm.transpose(2, 0, 1)

    if depth_m is None or drop_depth:
        return torch.from_numpy(out)

    depth_res = resize_depth_valid(depth_m, (tw, th))
    out[3] = compute_local_relative_depth(depth_res, clip_m=rel_depth_clip_m)

    if channels >= 7:
        normals = compute_surface_normals_map(depth_res, intrinsics=intrinsics)
        out[4:7] = normals.transpose(2, 0, 1)
        if channels == 8:
            out[7] = compute_3d_geom_edge_map(depth_res, normals)

    return torch.from_numpy(out)


def split_masks_by_3d_seams(
    instance_mask: NDArray[np.int32],
    depth_m: Optional[NDArray[np.float32]],
    depth_step_m: float = 0.025,
    min_split_pixels: int = 200,
    trim_deeper_bleed: bool = True,
    min_valid_m: float = 0.10,
    max_valid_m: float = 5.0,
) -> tuple[NDArray[np.int32], int]:
    """Zero-training 3D guard: split merged layers AND trim deeper background/pallet rim bleed.

    Inside each predicted instance mask:
    1. Detects sharp 4-neighbor depth cliffs (``|dZ| > depth_step_m``). Continuous box top +
       side walls have no cliff and stay 100% intact.
    2. If ``>= 2`` large sub-regions (``>= min_split_pixels``) differ in median depth by
       ``>= depth_step_m``, splits them into separate carton IDs.
    3. When ``trim_deeper_bleed=True``, drops small boundary slivers separated by a depth cliff
       that lie deeper than the primary carton component (removes mask spillover onto wooden
       pallets, lower layers, or concrete floors without ever clipping real box walls).
    """
    if depth_m is None or depth_m.shape != instance_mask.shape[:2]:
        return remap_instance_mask(instance_mask, min_id=1)

    valid = valid_depth_mask(depth_m, min_valid_m, max_valid_m)
    if not np.any(valid):
        return remap_instance_mask(instance_mask, min_id=1)

    h, w = instance_mask.shape
    out = np.zeros((h, w), dtype=np.int32)
    next_id = 1

    for inst_id in np.unique(instance_mask):
        if inst_id <= 0:
            continue
        ys, xs = np.nonzero(instance_mask == inst_id)
        if ys.size < min_split_pixels:
            out[ys, xs] = next_id
            next_id += 1
            continue

        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        m = instance_mask[y0 : y1 + 1, x0 : x1 + 1] == inst_id
        d = depth_m[y0 : y1 + 1, x0 : x1 + 1]
        v = valid[y0 : y1 + 1, x0 : x1 + 1] & m

        if int(np.count_nonzero(v)) < min_split_pixels:
            out[ys, xs] = next_id
            next_id += 1
            continue

        # Detect depth discontinuities strictly inside the valid mask:
        # 1) 1-px razor cliffs (> depth_step_m, e.g. 2.5 cm)
        # 2) 3-px span ramps (> 1.8 * depth_step_m, e.g. 4.5 cm) — catches PromptDA's 3-4 px
        #    smoothed layer edges (e.g. 8 cm step -> 4.8-6.0 cm/3px) while preserving 30-deg
        #    tilted tops (~2 mm/3px) AND foreshortened vertical box front walls (~3.6 cm/3px)!
        ramp_step_m = depth_step_m * 1.8
        seam = np.zeros_like(m, dtype=bool)
        if m.shape[1] > 1:
            pair_x = v[:, :-1] & v[:, 1:]
            jump_x = pair_x & (np.abs(d[:, 1:] - d[:, :-1]) > depth_step_m)
            seam[:, :-1] |= jump_x
            seam[:, 1:] |= jump_x
        if m.shape[0] > 1:
            pair_y = v[:-1, :] & v[1:, :]
            jump_y = pair_y & (np.abs(d[1:, :] - d[:-1, :]) > depth_step_m)
            seam[:-1, :] |= jump_y
            seam[1:, :] |= jump_y
        if m.shape[1] > 3:
            pair_x3 = v[:, :-3] & v[:, 3:]
            jump_x3 = pair_x3 & (np.abs(d[:, 3:] - d[:, :-3]) > ramp_step_m)
            seam[:, 1:-2] |= jump_x3
            seam[:, 2:-1] |= jump_x3
        if m.shape[0] > 3:
            pair_y3 = v[:-3, :] & v[3:, :]
            jump_y3 = pair_y3 & (np.abs(d[3:, :] - d[:-3, :]) > ramp_step_m)
            seam[1:-2, :] |= jump_y3
            seam[2:-1, :] |= jump_y3

        interior = v & ~seam
        num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
            interior.astype(np.uint8), connectivity=4
        )
        big_ccs = [
            c for c in range(1, num_cc) if int(stats[c, cv2.CC_STAT_AREA]) >= min_split_pixels
        ]
        if not big_ccs:
            out[ys, xs] = next_id
            next_id += 1
            continue

        # Merge big components whose median depths are within depth_step_m (same physical layer)
        cc_medians = {c: float(np.median(d[cc_labels == c])) for c in big_ccs}
        big_ccs.sort(key=lambda c: cc_medians[c])
        groups: list[list[int]] = []
        group_meds: list[float] = []
        for c in big_ccs:
            med = cc_medians[c]
            if groups and abs(med - group_meds[-1]) < depth_step_m:
                groups[-1].append(c)
            else:
                groups.append([c])
                group_meds.append(med)

        # Single physical layer: optionally trim small cliff/ramp bleed slivers onto pallet or adjacent layer
        if len(groups) == 1:
            if trim_deeper_bleed and num_cc > 2:
                dom_med = group_meds[0]
                bleed = np.zeros_like(m, dtype=bool)
                for c in range(1, num_cc):
                    if c in groups[0]:
                        continue
                    c_mask = cc_labels == c
                    c_med = float(np.median(d[c_mask]))
                    # Trim BOTH deeper pallet/lower-box bleed AND closer upper-box rim bleed
                    if abs(c_med - dom_med) > depth_step_m:
                        bleed |= c_mask
                if np.any(bleed):
                    # Only trim seam ramp pixels bordering the removed bleed component (never punch internal slits!)
                    bleed_border = cv2.dilate(bleed.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
                    seam_off = seam & bleed_border & v & (np.abs(d - dom_med) > depth_step_m)
                    cleaned = m & ~bleed & ~seam_off
                    if int(np.count_nonzero(cleaned)) >= min_split_pixels:
                        cy, cx = np.nonzero(cleaned)
                        out[cy + y0, cx + x0] = next_id
                        next_id += 1
                        continue
            out[ys, xs] = next_id
            next_id += 1
            continue

        # Multi-layer merged mask: assign seam / void pixels to closest valid layer group
        ch, cw = m.shape
        best_dist = np.full((ch, cw), np.inf, dtype=np.float32)
        best_gid = np.zeros((ch, cw), dtype=np.int32)
        for g_idx, cc_list in enumerate(groups, start=1):
            g_mask = np.isin(cc_labels, cc_list)
            dist = cv2.distanceTransform((~g_mask).astype(np.uint8), cv2.DIST_L2, 3)
            closer = m & (dist < best_dist)
            best_dist[closer] = dist[closer]
            best_gid[closer] = g_idx

        for g_idx in range(1, len(groups) + 1):
            sub = best_gid == g_idx
            if trim_deeper_bleed:
                g_med = group_meds[g_idx - 1]
                in_group = np.isin(cc_labels, groups[g_idx - 1])
                sub &= ~(v & (seam | ~in_group) & (np.abs(d - g_med) > depth_step_m))
            if int(np.count_nonzero(sub)) >= min_split_pixels:
                sy, sx = np.nonzero(sub)
                out[sy + y0, sx + x0] = next_id
                next_id += 1

    return remap_instance_mask(out, min_id=1)


def _align_background_depth_to_frame(
    depth_m: NDArray[np.float32],
    valid: NDArray[np.bool_],
    bg_resized: NDArray[np.float32],
    bg_valid: NDArray[np.bool_],
    instance_mask: NDArray[np.int32],
    inlier_tol_m: float = 0.035,
) -> tuple[Optional[NDArray[np.float32]], float]:
    """Auto-align a recorded empty-background depth map to the live camera height.

    If the camera height changes by ``dZ`` relative to when ``calibrate-bg`` was recorded,
    raw subtraction ``bg - depth`` breaks (wiping out real boxes when higher, or passing
    empty floor when lower). This estimates ``dZ`` robustly via mode consensus over
    unmasked background pixels and safely disables subtraction if the camera pose/tilt
    changed so much that the recorded 2D depth map no longer matches.
    """
    mut_all = valid & bg_valid
    n_mut_all = int(np.count_nonzero(mut_all))
    if n_mut_all < 100:
        return None, 0.0

    bg_cand = (instance_mask == 0) & mut_all
    n_bg = int(np.count_nonzero(bg_cand))
    bg_frac = n_bg / float(n_mut_all)

    # Guard against narrow <15% unmasked slivers between wall-to-wall boxes that sit at box-top
    # depth rather than true floor depth: only trust a <15% unmasked sliver if it is strictly
    # deeper than the masked boxes.
    trust_bg_cand = bg_frac >= 0.15 and n_bg >= 500
    if not trust_bg_cand and bg_frac >= 0.05 and n_bg >= 300:
        fg_cand = (instance_mask > 0) & mut_all
        if int(np.count_nonzero(fg_cand)) >= 100:
            bg_z_p75 = float(np.percentile(depth_m[bg_cand], 75.0))
            fg_z_med = float(np.median(depth_m[fg_cand]))
            if (bg_z_p75 - fg_z_med) >= 0.03:
                trust_bg_cand = True

    if trust_bg_cand:
        diff_bg = depth_m[bg_cand] - bg_resized[bg_cand]
        # Subsample up to 4,000 points for sub-millisecond robust consensus
        if diff_bg.size > 4000:
            diff_bg = diff_bg[:: max(1, diff_bg.size // 4000)]

        # Evaluate candidate quantiles and pick the shift with maximum inlier consensus
        # (ignores both missed boxes at diff < dZ and pallet-edge parallax at diff > dZ).
        candidates = np.percentile(diff_bg, [40.0, 55.0, 70.0, 80.0, 90.0])
        best_dz = 0.0
        best_inliers = -1
        best_mask = None
        for cand in candidates:
            inl = np.abs(diff_bg - cand) <= inlier_tol_m
            cnt = int(np.count_nonzero(inl))
            if cnt > best_inliers:
                best_inliers = cnt
                best_dz = float(cand)
                best_mask = inl

        inlier_ratio = best_inliers / float(diff_bg.size)
        if best_mask is not None and best_inliers > 0:
            best_dz = float(np.median(diff_bg[best_mask]))

        if inlier_ratio >= 0.45:
            if abs(best_dz) >= 0.02:
                logger.info(
                    "Auto-aligned bg-depth to live camera height shift dZ=%+.3fm (inliers=%.0f%%).",
                    best_dz,
                    inlier_ratio * 100.0,
                )
            return bg_resized + np.float32(best_dz), best_dz

        # Background geometry doesn't match (camera tilted or moved laterally)
        if abs(best_dz) > 0.04 or inlier_ratio < 0.30:
            logger.warning(
                "bg-depth pose/geometry mismatch (dZ=%+.3fm, inliers=%.0f%%); "
                "bypassing bg-depth subtraction so real boxes are not rejected.",
                best_dz,
                inlier_ratio * 100.0,
            )
            return None, 0.0
        return bg_resized, 0.0

    # Wall-to-wall coverage (<5% unmasked background): cannot measure height shift directly.
    # If live depth is deeper than recorded bg, the camera definitely moved higher -> bypass safely.
    diff_all = depth_m[mut_all] - bg_resized[mut_all]
    if diff_all.size > 4000:
        diff_all = diff_all[:: max(1, diff_all.size // 4000)]
    med_all = float(np.median(diff_all))
    if med_all > 0.04:
        logger.warning(
            "Wall-to-wall boxes with camera higher than recorded bg-depth (median diff=%+.3fm); "
            "bypassing bg-depth subtraction for this frame.",
            med_all,
        )
        return None, 0.0
    return bg_resized, 0.0


def _reject_flat_background_masks(
    instance_mask: NDArray[np.int32],
    depth_m: NDArray[np.float32],
    valid: NDArray[np.bool_],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_local_elevation_m: float = 0.015,
    min_ring_px: int = 150,
) -> tuple[NDArray[np.int32], list[str]]:
    """Height- and tilt-invariant 3D guardrail rejecting flat tables, floors & taped sheets.

    Fits each mask's own 3D plane ``z = a*x + b*y + c`` and measures whether the surrounding
    unmasked surface drops behind (deeper than) that plane. Real cartons rise >= 2-40 cm
    above their supporting table/conveyor/pallet; flat tables, floors, and taped paper lie
    coplanar with their surroundings (~0 mm step) regardless of camera height or tilt.
    Runs up to 3 passes so adjacent coplanar false-positive halves of the same table are both
    cleared, while skipping masks completely surrounded by other detected boxes (< min_ring_px).
    """
    h, w = instance_mask.shape
    # Interior margin avoids RealSense stereo left/right dead-zone border artifacts
    mx = max(12, int(round(0.055 * w)))
    my = max(10, int(round(0.035 * h)))
    interior = np.zeros((h, w), dtype=bool)
    if (h - 2 * my) > 16 and (w - 2 * mx) > 16:
        interior[my : h - my, mx : w - mx] = True
    else:
        interior[:, :] = True

    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))

    cur = instance_mask.copy()
    planes: dict[int, tuple[NDArray[np.float32], NDArray[np.bool_]]] = {}
    for iid in np.unique(cur):
        if iid <= 0:
            continue
        m = cur == iid
        ys, xs = np.nonzero(m & valid)
        if ys.size < 30:
            continue
        stride = max(1, ys.size // 1500)
        z = depth_m[ys[::stride], xs[::stride]]
        x = (xs[::stride].astype(np.float32) - np.float32(cx)) * z / np.float32(fx)
        y = (ys[::stride].astype(np.float32) - np.float32(cy)) * z / np.float32(fy)
        a_mat = np.column_stack([x, y, np.ones_like(z)])
        coef, *_ = np.linalg.lstsq(a_mat, z, rcond=None)
        m_u8 = m.astype(np.uint8)
        ring = (cv2.dilate(m_u8, k_out) > 0) & (cv2.dilate(m_u8, k_in) == 0)
        planes[int(iid)] = (coef.astype(np.float32), ring)

    rejections: list[str] = []
    for _ in range(3):
        removed_any = False
        for iid in list(planes.keys()):
            coef, ring = planes[iid]
            ring_bg = ring & (cur == 0) & valid & interior
            n_bg = int(np.count_nonzero(ring_bg))
            if n_bg < min_ring_px:
                continue
            ry, rx = np.nonzero(ring_bg)
            rz = depth_m[ry, rx]
            rx3 = (rx.astype(np.float32) - np.float32(cx)) * rz / np.float32(fx)
            ry3 = (ry.astype(np.float32) - np.float32(cy)) * rz / np.float32(fy)
            pred_z = coef[0] * rx3 + coef[1] * ry3 + coef[2]
            res = rz - pred_z  # > 0 means surrounding unmasked surface lies deeper than mask plane
            p85 = float(np.percentile(res, 85.0))
            if p85 < min_local_elevation_m:
                cur[cur == iid] = 0
                del planes[iid]
                rejections.append(
                    f"id={iid}: flat on background surface (local 3D elevation {p85:+.3f}m < {min_local_elevation_m:.3f}m)"
                )
                removed_any = True
        if not removed_any:
            break

    return cur, rejections


def filter_masks_by_3d_physics(
    instance_mask: NDArray[np.int32],
    depth_m: Optional[NDArray[np.float32]],
    intrinsics: CameraIntrinsics,
    *,
    min_box_depth_m: float = 0.20,
    max_box_depth_m: float = 2.50,
    min_box_side_m: float = 0.06,
    max_box_side_m: float = 0.85,
    min_box_area_m2: float = 0.004,
    max_box_area_m2: float = 0.65,
    max_mask_depth_iqr_m: float = 0.35,
    min_valid_depth_ratio: float = 0.35,
    min_local_elevation_m: float = 0.015,
    background_depth_m: Optional[NDArray[np.float32]] = None,
    bg_height_margin_m: float = 0.025,
    min_above_bg_ratio: float = 0.45,
    roi_polygon_norm: Optional[Sequence[tuple[float, float]]] = None,
) -> tuple[NDArray[np.int32], int, list[str]]:
    """Deterministic factory 3D physical guardrail rejecting pallets, floors, walls & clutter.

    Operates strictly on metric 3D geometry (zero training required):
    - **Empty-cell / pallet depth subtraction** (when ``background_depth_m`` is provided):
      rejects any mask not rising at least ``bg_height_margin_m`` (2.5 cm) above the recorded
      empty pallet/conveyor/floor depth map.
    - **2D pallet station ROI polygon** (when ``roi_polygon_norm`` is provided): ignores any
      object outside the designated depalletizing cell.
    - **Working depth band**: rejects far walls / ceiling / near lens noise.
    - **Metric 3D box extents**: computes oriented PCA width & length in meters from the 3D
      point cloud — immediately blocks an entire 1.2 m wooden pallet, floor slab, thin slat,
      or tiny label/noise patch.
    - **Solid-surface check**: rejects masks with low valid depth or huge depth bimodality
      (typical of slatted wooden pallets or hollow racks).

    Returns ``(filtered_mask_i32, num_instances, rejection_log)``.
    """
    if depth_m is None or depth_m.shape != instance_mask.shape[:2]:
        remapped, n = remap_instance_mask(instance_mask, min_id=1)
        return remapped, n, []

    h, w = instance_mask.shape
    valid = valid_depth_mask(depth_m, 0.05, 10.0)

    # Prepare optional empty-cell / pallet background depth reference (height-shift invariant!)
    bg_resized: Optional[NDArray[np.float32]] = None
    bg_valid: Optional[NDArray[np.bool_]] = None
    if background_depth_m is not None:
        bg_raw = (
            resize_depth_valid(background_depth_m, (w, h))
            if background_depth_m.shape != (h, w)
            else background_depth_m.astype(np.float32, copy=False)
        )
        bg_valid_raw = valid_depth_mask(bg_raw, 0.05, 10.0)
        bg_aligned, _ = _align_background_depth_to_frame(
            depth_m, valid, bg_raw, bg_valid_raw, instance_mask
        )
        if bg_aligned is not None:
            bg_resized = bg_aligned
            bg_valid = bg_valid_raw

    # Prepare optional 2D ROI polygon mask
    roi_mask: Optional[NDArray[np.bool_]] = None
    if roi_polygon_norm is not None and len(roi_polygon_norm) >= 3:
        pts = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in roi_polygon_norm],
            dtype=np.int32,
        )
        poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly, [pts], 1)
        roi_mask = poly > 0

    fx = float(intrinsics.fx) if intrinsics.fx > 1.0 else float(max(h, w))
    fy = float(intrinsics.fy) if intrinsics.fy > 1.0 else float(max(h, w))
    cx = float(intrinsics.cx)
    cy = float(intrinsics.cy)

    out = np.zeros((h, w), dtype=np.int32)
    rejections: list[str] = []
    next_id = 1

    for inst_id in np.unique(instance_mask):
        if inst_id <= 0:
            continue
        m = instance_mask == inst_id
        total_px = int(np.count_nonzero(m))
        if total_px == 0:
            continue

        ys, xs = np.nonzero(m)

        # 1. Optional 2D Pallet Station ROI gate
        if roi_mask is not None:
            in_roi_ratio = float(np.count_nonzero(roi_mask[ys, xs])) / float(total_px)
            if in_roi_ratio < 0.50:
                rejections.append(f"id={inst_id}: outside 2D pallet ROI ({in_roi_ratio:.0%} inside)")
                continue

        # 2. Valid depth coverage gate
        v_sel = valid[ys, xs]
        n_valid = int(np.count_nonzero(v_sel))
        valid_ratio = n_valid / float(total_px)
        if valid_ratio < min_valid_depth_ratio or n_valid < 25:
            rejections.append(f"id={inst_id}: low valid depth ratio ({valid_ratio:.0%})")
            continue

        vy, vx = ys[v_sel], xs[v_sel]
        vz = depth_m[vy, vx]
        med_z = float(np.median(vz))

        # 3. Working depth band gate
        if med_z < min_box_depth_m or med_z > max_box_depth_m:
            rejections.append(
                f"id={inst_id}: depth {med_z:.2f}m outside [{min_box_depth_m:.2f}, {max_box_depth_m:.2f}]m"
            )
            continue

        # 4. Empty-cell / wooden pallet background depth subtraction gate
        if bg_resized is not None and bg_valid is not None:
            mut = bg_valid[vy, vx]
            if int(np.count_nonzero(mut)) >= 20:
                dz_above = bg_resized[vy[mut], vx[mut]] - vz[mut]
                above_ratio = float(np.mean(dz_above >= bg_height_margin_m))
                if above_ratio < min_above_bg_ratio:
                    rejections.append(
                        f"id={inst_id}: lies on empty-pallet/background surface ({above_ratio:.0%} raised)"
                    )
                    continue

        # 5. Solid-surface depth spread check (rejects slatted pallets / hollow clutter)
        p10, p90 = np.percentile(vz, [10.0, 90.0])
        depth_span = float(p90 - p10)
        if depth_span > max_mask_depth_iqr_m:
            rejections.append(
                f"id={inst_id}: non-solid depth spread {depth_span:.3f}m > {max_mask_depth_iqr_m:.3f}m"
            )
            continue

        # 6. Metric 3D oriented size & projected area gate
        area_m2 = float(total_px) * (med_z * med_z) / (fx * fy)
        if area_m2 < min_box_area_m2 or area_m2 > max_box_area_m2:
            rejections.append(
                f"id={inst_id}: metric area {area_m2:.4f}m^2 outside [{min_box_area_m2:.4f}, {max_box_area_m2:.4f}]m^2"
            )
            continue

        # Subsample up to 2,000 points for sub-millisecond 3D PCA oriented extent computation
        stride = max(1, n_valid // 2000)
        sx_pts = (vx[::stride].astype(np.float32) - np.float32(cx)) * vz[::stride] / np.float32(fx)
        sy_pts = (vy[::stride].astype(np.float32) - np.float32(cy)) * vz[::stride] / np.float32(fy)
        sz_pts = vz[::stride].astype(np.float32)
        pts3d = np.column_stack([sx_pts, sy_pts, sz_pts])
        centered = pts3d - pts3d.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(1, pts3d.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Top 2 principal axes span the box face (even when tilted relative to camera!)
        proj = centered @ eigvecs[:, -2:]
        lo = np.percentile(proj, 2.0, axis=0)
        hi = np.percentile(proj, 98.0, axis=0)
        extents = np.sort(hi - lo)  # [minor, major]
        minor_m, major_m = float(extents[0]), float(extents[1])

        if minor_m < min_box_side_m or major_m > max_box_side_m:
            rejections.append(
                f"id={inst_id}: 3D size {minor_m:.2f}x{major_m:.2f}m outside [{min_box_side_m:.2f}, {max_box_side_m:.2f}]m"
            )
            continue

        out[m] = next_id
        next_id += 1

    # 7. Height- & tilt-invariant local 3D elevation check (rejects flat tables/floors/paper
    # even without --bg-depth and on brand-new unseen surfaces at any camera height!)
    if min_local_elevation_m > 0.0 and next_id > 1:
        out_elev, elev_rejs = _reject_flat_background_masks(
            out,
            depth_m,
            valid,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            min_local_elevation_m=min_local_elevation_m,
        )
        if elev_rejs:
            rejections.extend(elev_rejs)
            out, final_n = remap_instance_mask(out_elev, min_id=1)
        else:
            final_n = next_id - 1
    else:
        final_n = next_id - 1

    if rejections:
        logger.info("3D physical guardrails rejected %d non-carton mask(s): %s", len(rejections), "; ".join(rejections))
    return out, final_n, rejections
