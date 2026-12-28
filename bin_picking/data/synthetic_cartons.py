"""Factory-Grade Procedural 3D RGB-D Stacked Cardboard Box Generator (100% Commercial-Safe Own IP).

Renders perspective-correct 3D multi-layer cardboard box stacks designed specifically to
eliminate real-world factory sim-to-real domain shift:
- **True 3D wooden EUR/US pallets, plastic pallets (CHEP/PECO/HDPE), and steel roller
  conveyors** with exact metric height (14.4 cm), real inter-slat gaps showing the concrete
  floor underneath, and wood-grain colors overlapping kraft cardboard (explicitly labeled
  ``background = 0`` so the detector NEVER mistakes pallets for boxes!).
- **3D hard-negative industrial distractors** around the pallet (open-top ribbed plastic totes,
  racking uprights, guard rails, wood planks, robot-arm occluder edges) plus **empty-pallet
  negative scenes (0 boxes)** to train DETR queries to output zero false positives.
- **Wide stack & framing diversity**: single isolated box on a huge pallet, half-picked
  L-shapes, tight flush multi-layer stacks (1-4 layers, 1-8 mm seams), rotated conveyor boxes,
  mixed-size cartons, and edge-cropped close-up views (0.50-1.55 m).
- **True 3D ray-traced directional cast shadows** (upper boxes onto lower boxes & pallet,
  pallet onto concrete floor) + extreme factory lighting (dim warehouse, harsh LED glare
  hotspots, warm sodium / cool fluorescent casts, specular tape reflections).
- **Rich carton textures**: kraft/white/gray/colored/printed retail cartons, corrugated flutes,
  H-tape/clear/tan/fragile tape, polypropylene strapping bands, barcodes, shipping labels, and
  handling icons.
- **RealSense D435 + PromptDA depth physics**: Z^2 active-IR noise, stereo edge-occlusion
  dropouts, glossy-tape dropouts, and subtle PromptDA edge-smoothing simulation.
- Optional real warehouse background photo injection (``bg_image_dir``).

Runs purely on NumPy + OpenCV with zero external 3D engine installation required.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bin_picking.data.coco_rgbd import mask_to_coco_polygons, save_coco_dataset
from bin_picking.types import CameraIntrinsics

logger = logging.getLogger(__name__)


@dataclass
class SyntheticCartonConfig:
    """Controls geometry, camera viewpoints, hard negatives, and factory randomization."""

    width: int = 848  # Matches Intel D435 BKM default (848x480); also supports 640x480
    height: int = 480
    fx: float = 605.0
    fy: float = 605.0
    min_cam_height_m: float = 0.38
    max_cam_height_m: float = 1.45
    max_cam_tilt_deg: float = 18.0
    min_layers: int = 1
    max_layers: int = 4
    min_visible_pixels: int = 420
    min_visible_ratio: float = 0.10
    empty_scene_prob: float = 0.08  # Hard-negative scenes with 3D pallet/clutter & 0 boxes
    distractor_prob: float = 0.70  # Add 3D totes/rails/posts around pallet as background
    cast_shadows: bool = True  # Ray-box 3D cast shadows across boxes, pallet, and floor
    simulate_realsense_noise: bool = True
    bg_image_dir: Optional[str] = None  # Optional folder of real warehouse background photos
    seed: int = 42


@dataclass
class _Solid3D:
    """Any oriented 3D cuboid in the scene (carton if ``inst_id > 0``, else background/pallet)."""

    inst_id: int  # >0 = annotated carton, 0 = background (pallet, tote wall, rail, post)
    center_w: NDArray[np.float64]  # (3,) world xyz (m)
    size_lwh: tuple[float, float, float]  # (dx, dy, dz) in meters
    yaw_rad: float
    kind: str  # "carton", "wood_slat", "plastic_pallet", "metal_rail", "tote_wall", "distractor"
    base_color_rgb: tuple[int, int, int]
    has_tape: bool = False
    has_label: bool = False
    has_side_label: bool = False
    has_straps: bool = False
    has_print: bool = False
    tape_gloss: float = 0.5
    casts_shadow: bool = True


# Local unit-cube face definitions: (4 CCW corners in [-0.5, 0.5]^3, outward normal, is_top)
_CUBE_FACE_SPECS = [
    (
        np.array([[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
        np.array([0.0, 0.0, 1.0]),
        True,
    ),
    (
        np.array([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
        np.array([0.0, -1.0, 0.0]),
        False,
    ),
    (
        np.array([[0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
        np.array([0.0, 1.0, 0.0]),
        False,
    ),
    (
        np.array([[-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]]),
        np.array([-1.0, 0.0, 0.0]),
        False,
    ),
    (
        np.array([[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]]),
        np.array([1.0, 0.0, 0.0]),
        False,
    ),
]


def _rot_z(yaw: float) -> NDArray[np.float64]:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _sample_camera_extrinsics(
    rng: np.random.Generator,
    look_at_xy: tuple[float, float],
    look_at_z: float,
    cfg: SyntheticCartonConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build ``cam_T_world`` (world -> camera optical frame: +X right, +Y down, +Z forward)."""
    cam_h = float(rng.uniform(cfg.min_cam_height_m, cfg.max_cam_height_m))
    # Bias heavily toward near-90deg top-down robot poses (75% within 0-6 deg, 25% up to max_cam_tilt_deg)
    near_nadir_max = min(6.0, float(cfg.max_cam_tilt_deg))
    if rng.random() < 0.75 or cfg.max_cam_tilt_deg <= near_nadir_max:
        tilt_deg = float(rng.uniform(0.0, near_nadir_max))
    else:
        tilt_deg = float(rng.uniform(near_nadir_max, cfg.max_cam_tilt_deg))
    tilt = math.radians(tilt_deg)
    azim = float(rng.uniform(0.0, 2.0 * math.pi))
    roll = float(rng.uniform(0.0, 2.0 * math.pi))

    # Allow larger XY look-at offsets so border-cropped boxes and pallet edges appear often
    off_scale = 0.24 if rng.random() < 0.35 else 0.10
    target = np.array(
        [
            look_at_xy[0] + float(rng.uniform(-off_scale, off_scale)),
            look_at_xy[1] + float(rng.uniform(-off_scale, off_scale)),
            look_at_z,
        ],
        dtype=np.float64,
    )
    horiz = cam_h * math.tan(tilt)
    cam_pos = np.array(
        [target[0] + horiz * math.cos(azim), target[1] + horiz * math.sin(azim), look_at_z + cam_h],
        dtype=np.float64,
    )

    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)

    ref_up = np.array([math.cos(roll), math.sin(roll), 0.0], dtype=np.float64)
    x_cam = np.cross(ref_up, z_cam)
    if np.linalg.norm(x_cam) < 1e-6:
        x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam)

    rot = np.vstack([x_cam, y_cam, z_cam])
    cam_T_world = np.eye(4, dtype=np.float64)
    cam_T_world[:3, :3] = rot
    cam_T_world[:3, 3] = -rot @ cam_pos
    return cam_T_world, cam_pos


def _sample_cardboard_color(rng: np.random.Generator) -> tuple[int, int, int]:
    style = rng.random()
    if style < 0.56:
        # Classic brown kraft corrugated cardboard (wide warm/cool range)
        r = int(rng.integers(120, 212))
        g = int(np.clip(r - rng.integers(18, 50), 65, 190))
        b = int(np.clip(g - rng.integers(18, 52), 38, 150))
        return (r, g, b)
    if style < 0.76:
        # Off-white / bleached shipping cartons
        v = int(rng.integers(190, 245))
        return (
            int(np.clip(v + rng.integers(-10, 10), 0, 255)),
            int(np.clip(v + rng.integers(-10, 10), 0, 255)),
            int(np.clip(v + rng.integers(-14, 8), 0, 255)),
        )
    if style < 0.89:
        # Gray / dark charcoal recycled cartons
        v = int(rng.integers(55, 145))
        return (v, int(np.clip(v + rng.integers(-8, 8), 0, 255)), int(np.clip(v - rng.integers(0, 14), 0, 255)))
    # Colored / branded retail cartons (blue, red, green, ochre)
    palettes = [
        (int(rng.integers(40, 95)), int(rng.integers(75, 140)), int(rng.integers(135, 215))),
        (int(rng.integers(150, 215)), int(rng.integers(45, 95)), int(rng.integers(40, 85))),
        (int(rng.integers(50, 100)), int(rng.integers(120, 175)), int(rng.integers(60, 110))),
        (int(rng.integers(180, 225)), int(rng.integers(145, 195)), int(rng.integers(55, 105))),
    ]
    return palettes[int(rng.integers(0, len(palettes)))]


def _sample_wood_color(rng: np.random.Generator) -> tuple[int, int, int]:
    """Wooden pallet hues intentionally spanning fresh pine to kraft-like aged brown & weathered gray."""
    style = rng.random()
    if style < 0.65:
        # Aged brown/tan pine (intentionally close to kraft cardboard so geometry/slats MUST be learned!)
        r = int(rng.integers(115, 200))
        g = int(np.clip(r - rng.integers(15, 42), 70, 175))
        b = int(np.clip(g - rng.integers(20, 48), 42, 135))
        return (r, g, b)
    if style < 0.85:
        # Weathered gray/dirty warehouse pallet wood
        v = int(rng.integers(80, 140))
        return (v + int(rng.integers(-6, 12)), v, v - int(rng.integers(4, 16)))
    # Dark wet / oil-stained timber
    r = int(rng.integers(65, 110))
    return (r, int(r * 0.82), int(r * 0.65))


def _make_face_texture(
    solid: _Solid3D,
    is_top: bool,
    rng: np.random.Generator,
    tex_w: int = 192,
    tex_h: int = 144,
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Generate realistic textures for cartons, wooden pallet slats, plastic pallets, totes & rails."""
    base = np.array(solid.base_color_rgb, dtype=np.float32)
    tex = np.broadcast_to(base, (tex_h, tex_w, 3)).copy()
    tape_mask = np.zeros((tex_h, tex_w), dtype=bool)

    if solid.kind == "wood_slat":
        # Longitudinal wood grain streaks, knots, nail heads, and rough plank weathering
        y_coord = np.linspace(0.0, float(rng.uniform(4.0, 12.0)), tex_h, dtype=np.float32)[:, None]
        x_coord = np.linspace(0.0, float(rng.uniform(1.0, 3.0)), tex_w, dtype=np.float32)[None, :]
        grain = (
            np.sin(y_coord * 3.5 + 0.8 * np.sin(x_coord * 2.5)) * 12.0
            + np.sin(y_coord * 9.0 + x_coord) * 5.0
        )
        speckle = rng.normal(0.0, 6.5, size=(tex_h, tex_w)).astype(np.float32)
        tex = np.clip(tex + (grain + speckle)[..., None], 0.0, 255.0)
        tex[:3, :] *= 0.72
        tex[-3:, :] *= 0.72
        tex_u8 = tex.astype(np.uint8)
        # Occasional dark wood knot or stamped EUR/EPAL stencil / nail heads
        for _ in range(int(rng.integers(1, 4))):
            kx = int(rng.integers(12, tex_w - 12))
            ky = int(rng.integers(10, tex_h - 10))
            cv2.ellipse(
                tex_u8,
                (kx, ky),
                (int(rng.integers(5, 14)), int(rng.integers(2, 6))),
                float(rng.uniform(-15, 15)),
                0,
                360,
                (max(20, solid.base_color_rgb[0] - 55), max(15, solid.base_color_rgb[1] - 50), max(10, solid.base_color_rgb[2] - 42)),
                -1,
            )
        # Nail dots near board ends
        for nx_pos in (10, tex_w // 2, tex_w - 10):
            for ny_pos in (tex_h // 3, (2 * tex_h) // 3):
                cv2.circle(tex_u8, (nx_pos, ny_pos), 2, (42, 40, 38), -1)
        return tex_u8, tape_mask

    if solid.kind == "plastic_pallet":
        # Molded grid perforations / anti-slip ribs on industrial plastic pallets
        tex += rng.normal(0.0, 3.5, size=(tex_h, tex_w, 1)).astype(np.float32)
        tex_u8 = np.clip(tex, 0.0, 255.0).astype(np.uint8)
        step = int(rng.integers(14, 24))
        dark = tuple(max(10, int(c * 0.55)) for c in solid.base_color_rgb)
        for gy in range(8, tex_h - 8, step):
            for gx in range(8, tex_w - 8, step):
                cv2.rectangle(tex_u8, (gx, gy), (gx + step // 2, gy + step // 2), dark, -1)
        return tex_u8, tape_mask

    if solid.kind == "smooth_table":
        # Smooth matte workbench / packing table (light-gray, white, laminate, charcoal)
        # Occasionally includes a flat taped paper/checkerboard sheet (background=0!)
        tex += rng.normal(0.0, 2.5, size=(tex_h, tex_w, 1)).astype(np.float32)
        tex_u8 = np.clip(tex, 0.0, 255.0).astype(np.uint8)
        if is_top and rng.random() < 0.35:
            pw = int(rng.integers(24, 52))
            ph = int(rng.integers(24, 48))
            px0 = int(rng.integers(12, max(13, tex_w - pw - 12)))
            py0 = int(rng.integers(12, max(13, tex_h - ph - 12)))
            paper_col = (int(rng.integers(215, 246)),) * 3
            cv2.rectangle(tex_u8, (px0, py0), (px0 + pw, py0 + ph), paper_col, -1)
            if rng.random() < 0.55:
                # Subtle calibration grid / printed markings on flat paper sheet
                sq = max(4, min(pw, ph) // 6)
                for gy in range(py0 + 4, py0 + ph - sq, sq):
                    for gx in range(px0 + 4, px0 + pw - sq, sq):
                        if ((gx + gy) // sq) % 2 == 0:
                            cv2.rectangle(tex_u8, (gx, gy), (gx + sq - 1, gy + sq - 1), (35, 35, 38), -1)
        return tex_u8, tape_mask

    if solid.kind in ("metal_rail", "tote_wall", "distractor"):
        # Brushed steel / ribbed industrial tote / safety stripe texture
        tex += rng.normal(0.0, 4.0, size=(tex_h, tex_w, 1)).astype(np.float32)
        tex_u8 = np.clip(tex, 0.0, 255.0).astype(np.uint8)
        if solid.kind == "tote_wall":
            # Vertical reinforcement ribs along plastic tote walls
            rib_col = tuple(max(10, int(c * 0.72)) for c in solid.base_color_rgb)
            for rx in range(12, tex_w - 6, 18):
                cv2.rectangle(tex_u8, (rx, 4), (rx + 5, tex_h - 4), rib_col, -1)
        elif solid.kind == "metal_rail":
            # Metallic sheen gradient
            grad = np.linspace(0.80, 1.20, tex_h, dtype=np.float32)[:, None, None]
            tex_u8 = np.clip(tex_u8.astype(np.float32) * grad, 0, 255).astype(np.uint8)
        return tex_u8, tape_mask

    # --- Cardboard Carton Texture ---
    speckle = rng.normal(0.0, 6.0, size=(tex_h, tex_w, 1)).astype(np.float32)
    rib_freq = float(rng.uniform(0.32, 0.80))
    ribs = (np.sin(np.arange(tex_h, dtype=np.float32) * rib_freq) * 3.2)[:, None, None]
    tex = np.clip(tex + speckle + ribs, 0.0, 255.0)

    # Edge bevel darkening (real corrugated folds catch shadows along box edges)
    border = int(rng.integers(3, 6))
    tex[:border, :] *= 0.82
    tex[-border:, :] *= 0.82
    tex[:, :border] *= 0.82
    tex[:, -border:] *= 0.82
    tex_u8 = tex.astype(np.uint8)

    if is_top:
        # Center flap seam (sometimes subtle 2-3 px gap)
        mid_y = tex_h // 2 + int(rng.integers(-4, 5))
        seam_thick = int(rng.integers(1, 4))
        cv2.line(tex_u8, (0, mid_y), (tex_w - 1, mid_y), (34, 28, 22), seam_thick)

        # Optional printed brand banner / shipping graphics (keeps model invariant to logos!)
        if solid.has_print:
            ink_choices = [(25, 25, 28), (150, 28, 28), (24, 55, 130), (20, 95, 45)]
            ink = ink_choices[int(rng.integers(0, len(ink_choices)))]
            by = int(rng.integers(10, max(12, mid_y - 26))) if rng.random() < 0.5 else int(rng.integers(mid_y + 12, tex_h - 24))
            bx = int(rng.integers(12, tex_w // 3))
            bw_p = int(rng.integers(40, max(45, tex_w - bx - 14)))
            cv2.rectangle(tex_u8, (bx, by), (bx + bw_p, min(tex_h - 6, by + int(rng.integers(10, 20)))), ink, -1 if rng.random() < 0.5 else 2)
            # Handling icons in corner (up arrows / fragile square)
            ix = tex_w - 30
            iy = 12
            cv2.rectangle(tex_u8, (ix, iy), (ix + 18, iy + 18), ink, 1)
            cv2.line(tex_u8, (ix + 6, iy + 15), (ix + 6, iy + 4), ink, 1)
            cv2.line(tex_u8, (ix + 12, iy + 15), (ix + 12, iy + 4), ink, 1)

        # Packing tape (center seam + optional H-tape across side edges)
        if solid.has_tape:
            tape_half = int(rng.integers(9, 19))
            y0 = max(0, mid_y - tape_half)
            y1 = min(tex_h, mid_y + tape_half)
            tape_mask[y0:y1, :] = True
            tape_style = rng.random()

            def _paint_tape_region(region: NDArray[np.uint8]) -> NDArray[np.uint8]:
                if tape_style < 0.48:
                    # Clear shiny tape: specular gloss highlight + faint edges
                    hl = int(round(solid.tape_gloss * 60))
                    return np.clip(region.astype(np.int32) + hl, 0, 255).astype(np.uint8)
                if tape_style < 0.78:
                    # Tan acrylic packing tape
                    tcol = np.array([176, 138, 92], dtype=np.float32)
                    return np.clip(0.30 * region.astype(np.float32) + 0.70 * tcol, 0, 255).astype(np.uint8)
                if tape_style < 0.92:
                    # White vinyl tape
                    return np.clip(0.20 * region.astype(np.float32) + 0.80 * 240.0, 0, 255).astype(np.uint8)
                # Red/white FRAGILE branded tape
                return np.clip(0.25 * region.astype(np.float32) + 0.75 * np.array([215, 45, 40], dtype=np.float32), 0, 255).astype(np.uint8)

            tex_u8[y0:y1, :] = _paint_tape_region(tex_u8[y0:y1, :])
            # H-taping along left & right edges (35% of taped boxes)
            if rng.random() < 0.35:
                ew = int(rng.integers(8, 15))
                tex_u8[:, :ew] = _paint_tape_region(tex_u8[:, :ew])
                tex_u8[:, -ew:] = _paint_tape_region(tex_u8[:, -ew:])
                tape_mask[:, :ew] = True
                tape_mask[:, -ew:] = True

        # Polypropylene strapping bands (teaches model NOT to split box along white/black straps!)
        if solid.has_straps:
            strap_col = [(242, 242, 240), (30, 32, 36), (225, 195, 40)][int(rng.integers(0, 3))]
            for frac in (0.28, 0.72):
                sx = int(tex_w * frac)
                cv2.rectangle(tex_u8, (sx - 2, 0), (sx + 2, tex_h - 1), strap_col, -1)

        # Printed shipping label & barcode
        if solid.has_label:
            lw = int(rng.integers(34, 74))
            lh = int(rng.integers(24, 50))
            lx = int(rng.integers(8, max(9, tex_w - lw - 8)))
            ly = int(rng.integers(8, max(9, tex_h - lh - 8)))
            cv2.rectangle(tex_u8, (lx, ly), (lx + lw, ly + lh), (242, 240, 236), -1)
            cv2.rectangle(tex_u8, (lx, ly), (lx + lw, ly + lh), (85, 85, 85), 1)
            bx = lx + 5
            while bx < lx + lw - 6:
                bw_bar = int(rng.integers(1, 4))
                cv2.rectangle(tex_u8, (bx, ly + lh // 2), (bx + bw_bar, ly + lh - 4), (22, 22, 22), -1)
                bx += bw_bar + int(rng.integers(2, 5))
            for row in range(2):
                ty = ly + 6 + row * 6
                if ty < ly + lh // 2 - 2:
                    cv2.line(tex_u8, (lx + 5, ty), (lx + lw - int(rng.integers(8, 22)), ty), (42, 42, 42), 1)
    else:
        if solid.has_straps:
            strap_col = [(242, 242, 240), (30, 32, 36)][int(rng.integers(0, 2))]
            for frac in (0.28, 0.72):
                sx = int(tex_w * frac)
                cv2.rectangle(tex_u8, (sx - 2, 0), (sx + 2, tex_h - 1), strap_col, -1)
        if solid.has_side_label:
            lx = int(rng.integers(14, tex_w - 54))
            ly = int(rng.integers(14, tex_h - 38))
            cv2.rectangle(tex_u8, (lx, ly), (lx + 40, ly + 24), (236, 234, 228), -1)
            cv2.line(tex_u8, (lx + 4, ly + 8), (lx + 34, ly + 8), (35, 35, 35), 2)
            cv2.line(tex_u8, (lx + 4, ly + 16), (lx + 26, ly + 16), (35, 35, 35), 1)

    return tex_u8, tape_mask


def _build_support_structure(
    rng: np.random.Generator,
) -> tuple[list[_Solid3D], float, float, float]:
    """Generate a true 3D pallet or conveyor support structure (all ``inst_id = 0``).

    Returns ``(solids, support_top_z_m, pallet_length_x_m, pallet_width_y_m)``.
    """
    choice = rng.random()
    pallet_yaw = float(rng.uniform(-0.12, 0.12))
    rz = _rot_z(pallet_yaw)

    def _placed(cx_l: float, cy_l: float, cz_l: float, lwh: tuple[float, float, float], kind: str, col: tuple[int, int, int]) -> _Solid3D:
        pos = rz @ np.array([cx_l, cy_l, cz_l], dtype=np.float64)
        return _Solid3D(
            inst_id=0,
            center_w=pos,
            size_lwh=lwh,
            yaw_rad=pallet_yaw,
            kind=kind,
            base_color_rgb=col,
        )

    if choice < 0.44:
        # True 3D EUR/EPAL or US wooden pallet (real 3D slats + gaps to concrete floor below!)
        px = float(rng.choice([1.20, 1.10, 1.00]))
        py = float(rng.choice([0.80, 0.90, 1.00]))
        pallet_h = float(rng.uniform(0.125, 0.155))
        deck_h = 0.022
        block_h = pallet_h - deck_h
        wood_base = _sample_wood_color(rng)

        solids: list[_Solid3D] = []
        # 3 longitudinal stringer runners underneath (visible through inter-slat gaps!)
        for sy in (-py * 0.43, 0.0, py * 0.43):
            c_var = tuple(int(np.clip(c + rng.integers(-14, 15), 25, 235)) for c in wood_base)
            solids.append(_placed(0.0, sy, block_h * 0.5, (px * 0.98, 0.095, block_h), "wood_slat", c_var))  # type: ignore[arg-type]

        # 5 to 7 top deck planks with realistic 3-6 cm gaps revealing floor/stringers beneath
        n_slats = int(rng.integers(5, 8))
        slat_pitch = py / float(n_slats)
        slat_w = slat_pitch * float(rng.uniform(0.68, 0.84))
        for i in range(n_slats):
            sy = -py * 0.5 + (i + 0.5) * slat_pitch
            c_var = tuple(int(np.clip(c + rng.integers(-18, 19), 25, 240)) for c in wood_base)
            solids.append(
                _placed(0.0, sy, pallet_h - deck_h * 0.5, (px, slat_w, deck_h), "wood_slat", c_var)  # type: ignore[arg-type]
            )
        return solids, pallet_h, px, py

    if choice < 0.62:
        # True 3D plastic industrial pallet (CHEP blue / PECO red / dark HDPE gray-black)
        px = float(rng.choice([1.20, 1.05]))
        py = float(rng.choice([0.80, 0.95]))
        pallet_h = float(rng.uniform(0.13, 0.155))
        palette = [(32, 74, 155), (165, 38, 36), (48, 52, 58), (38, 115, 72)]
        col = palette[int(rng.integers(0, len(palette)))]
        solids = [
            _placed(0.0, 0.0, pallet_h - 0.020, (px, py, 0.040), "plastic_pallet", col),
            _placed(-px * 0.43, 0.0, (pallet_h - 0.040) * 0.5, (0.12, py * 0.96, pallet_h - 0.040), "plastic_pallet", col),
            _placed(px * 0.43, 0.0, (pallet_h - 0.040) * 0.5, (0.12, py * 0.96, pallet_h - 0.040), "plastic_pallet", col),
        ]
        return solids, pallet_h, px, py

    if choice < 0.78:
        # Steel roller conveyor deck with elevated side guide rails (huge real-world distractor!)
        px = 1.25
        py = float(rng.uniform(0.68, 0.88))
        conv_h = float(rng.uniform(0.08, 0.14))
        steel = (int(rng.integers(125, 175)),) * 3
        rail_col = [(55, 62, 70), (210, 170, 35), (45, 95, 145)][int(rng.integers(0, 3))]
        solids = []
        n_rollers = int(rng.integers(9, 13))
        r_pitch = px / float(n_rollers)
        for i in range(n_rollers):
            rx = -px * 0.5 + (i + 0.5) * r_pitch
            solids.append(_placed(rx, 0.0, conv_h - 0.022, (r_pitch * 0.65, py - 0.08, 0.044), "metal_rail", steel))
        # Left & right raised conveyor frame rails (higher than roller surface!)
        rail_h = conv_h + float(rng.uniform(0.03, 0.07))
        for sy in (-py * 0.5, py * 0.5):
            solids.append(_placed(0.0, sy, rail_h * 0.5, (px + 0.06, 0.045, rail_h), "metal_rail", rail_col))
        return solids, conv_h, px - 0.10, py - 0.12

    if choice < 0.94:
        # Smooth flat packing table / workbench (teaches models NOT to mask smooth tables/papers as cartons!)
        px = float(rng.uniform(1.10, 1.55))
        py = float(rng.uniform(0.72, 1.05))
        table_h = float(rng.uniform(0.25, 0.45))
        table_palette = [
            (182, 188, 194),  # cool light gray lab table
            (215, 218, 220),  # matte off-white workbench
            (156, 162, 168),  # medium steel-gray table
            (196, 184, 166),  # beige laminate desk
            (132, 108, 84),   # smooth wood-veneer bench
            (68, 72, 78),     # dark ESD workbench mat
        ]
        base_col = table_palette[int(rng.integers(0, len(table_palette)))]
        col = tuple(int(np.clip(c + rng.integers(-12, 13), 25, 240)) for c in base_col)
        solids = [_placed(0.0, 0.0, table_h - 0.020, (px, py, 0.040), "smooth_table", col)]  # type: ignore[arg-type]
        return solids, table_h, px - 0.08, py - 0.08

    # Bare concrete/metal floor (Z = 0)
    return [], 0.0, 1.05, 0.85


def _build_hard_negative_distractors(
    rng: np.random.Generator,
    pallet_px: float,
    pallet_py: float,
    support_z: float,
    empty_scene: bool,
) -> list[_Solid3D]:
    """Generate realistic 3D factory clutter (totes, planks, rack posts, occluders) with ``inst_id=0``."""
    distractors: list[_Solid3D] = []
    n_items = int(rng.integers(2, 5)) if empty_scene else int(rng.integers(1, 3))

    for _ in range(n_items):
        dtype = rng.random()
        # Place beside the pallet (or occasionally directly on an empty pallet!)
        side = int(rng.integers(0, 4))
        if empty_scene and rng.random() < 0.35:
            cx = float(rng.uniform(-pallet_px * 0.30, pallet_px * 0.30))
            cy = float(rng.uniform(-pallet_py * 0.30, pallet_py * 0.30))
            base_z = support_z
        elif side == 0:
            cx = pallet_px * 0.5 + float(rng.uniform(0.14, 0.32))
            cy = float(rng.uniform(-pallet_py * 0.45, pallet_py * 0.45))
            base_z = 0.0
        elif side == 1:
            cx = -pallet_px * 0.5 - float(rng.uniform(0.14, 0.32))
            cy = float(rng.uniform(-pallet_py * 0.45, pallet_py * 0.45))
            base_z = 0.0
        elif side == 2:
            cx = float(rng.uniform(-pallet_px * 0.45, pallet_px * 0.45))
            cy = pallet_py * 0.5 + float(rng.uniform(0.14, 0.30))
            base_z = 0.0
        else:
            cx = float(rng.uniform(-pallet_px * 0.45, pallet_px * 0.45))
            cy = -pallet_py * 0.5 - float(rng.uniform(0.14, 0.30))
            base_z = 0.0

        yaw = float(rng.uniform(-0.35, 0.35))
        if dtype < 0.42:
            # Open-top ribbed industrial plastic tote (4 thin walls + deep floor = hollow!)
            tl = float(rng.uniform(0.32, 0.50))
            tw = float(rng.uniform(0.24, 0.38))
            th = float(rng.uniform(0.14, 0.24))
            wt = 0.018
            tote_col = [(38, 88, 168), (95, 102, 110), (42, 128, 72), (52, 54, 58)][int(rng.integers(0, 4))]
            rz = _rot_z(yaw)
            origin = np.array([cx, cy, base_z], dtype=np.float64)
            parts = [
                (0.0, 0.0, 0.012, (tl, tw, 0.024)),  # tote bottom
                (0.0, -tw * 0.5 + wt * 0.5, th * 0.5, (tl, wt, th)),
                (0.0, tw * 0.5 - wt * 0.5, th * 0.5, (tl, wt, th)),
                (-tl * 0.5 + wt * 0.5, 0.0, th * 0.5, (wt, tw - 2 * wt, th)),
                (tl * 0.5 - wt * 0.5, 0.0, th * 0.5, (wt, tw - 2 * wt, th)),
            ]
            for ox, oy, oz, lwh in parts:
                distractors.append(
                    _Solid3D(
                        inst_id=0,
                        center_w=origin + rz @ np.array([ox, oy, oz]),
                        size_lwh=lwh,
                        yaw_rad=yaw,
                        kind="tote_wall",
                        base_color_rgb=tote_col,
                    )
                )
        elif dtype < 0.72:
            # Loose wooden board / spare pallet slat / dunnage plank
            wood_col = _sample_wood_color(rng)
            pl = float(rng.uniform(0.45, 0.90))
            pw = float(rng.uniform(0.07, 0.13))
            ph = float(rng.uniform(0.02, 0.04))
            distractors.append(
                _Solid3D(
                    inst_id=0,
                    center_w=np.array([cx, cy, base_z + ph * 0.5]),
                    size_lwh=(pl, pw, ph),
                    yaw_rad=yaw,
                    kind="wood_slat",
                    base_color_rgb=wood_col,
                )
            )
        else:
            # Warehouse metal racking upright / safety bollard / guard rail
            col = [(220, 175, 28), (205, 58, 36), (62, 68, 76), (38, 86, 150)][int(rng.integers(0, 4))]
            bh = float(rng.uniform(0.35, 0.65))
            distractors.append(
                _Solid3D(
                    inst_id=0,
                    center_w=np.array([cx, cy, base_z + bh * 0.5]),
                    size_lwh=(float(rng.uniform(0.06, 0.11)), float(rng.uniform(0.06, 0.11)), bh),
                    yaw_rad=yaw,
                    kind="metal_rail",
                    base_color_rgb=col,
                )
            )
    return distractors


def _generate_carton_stack(
    rng: np.random.Generator,
    cfg: SyntheticCartonConfig,
    support_z: float,
    pallet_px: float,
    pallet_py: float,
) -> list[_Solid3D]:
    """Generate diverse physically valid carton arrangements resting cleanly on ``support_z``."""
    topology = rng.random()
    uniform_sku = rng.random() < 0.55
    base_color = _sample_cardboard_color(rng)

    def _make_carton(
        cid: int,
        cx: float,
        cy: float,
        z_bot: float,
        lwh: tuple[float, float, float],
        yaw: float,
    ) -> _Solid3D:
        color = (
            tuple(int(np.clip(c + rng.integers(-12, 13), 25, 248)) for c in base_color)
            if uniform_sku
            else _sample_cardboard_color(rng)
        )
        return _Solid3D(
            inst_id=cid,
            center_w=np.array([cx, cy, z_bot + lwh[2] * 0.5], dtype=np.float64),
            size_lwh=lwh,
            yaw_rad=yaw,
            kind="carton",
            base_color_rgb=color,  # type: ignore[arg-type]
            has_tape=rng.random() < 0.78,
            has_label=rng.random() < 0.68,
            has_side_label=rng.random() < 0.45,
            has_straps=rng.random() < 0.22,
            has_print=rng.random() < 0.40,
            tape_gloss=float(rng.uniform(0.25, 0.98)),
        )

    boxes: list[_Solid3D] = []
    box_id = 1

    # --- Topology 1 (18%): Sparse / single / partially depalletized cartons on exposed pallet/table ---
    # Crucial for real factories: teaches model to find 1-4 boxes while IGNORING pallets/tables!
    if topology < 0.18:
        n_boxes = int(rng.integers(1, 5))
        placed_xyr: list[tuple[float, float, float]] = []
        for _ in range(n_boxes * 6):
            if len(boxes) >= n_boxes:
                break
            bw = float(rng.uniform(0.16, 0.44))
            bl = float(rng.uniform(0.14, 0.38))
            bh = float(rng.uniform(0.07, 0.24))
            rad = 0.5 * math.hypot(bw, bl) + 0.01
            lim_x = max(0.04, pallet_px * 0.46 - bw * 0.5)
            lim_y = max(0.04, pallet_py * 0.46 - bl * 0.5)
            cx = float(rng.uniform(-lim_x, lim_x))
            cy = float(rng.uniform(-lim_y, lim_y))
            if any(math.hypot(cx - ox, cy - oy) < (rad + orad) for ox, oy, orad in placed_xyr):
                continue
            yaw = float(rng.uniform(-0.60, 0.60))
            boxes.append(_make_carton(box_id, cx, cy, support_z, (bw, bl, bh), yaw))
            placed_xyr.append((cx, cy, rad))
            box_id += 1
            # Frequently stack a smaller box centered or offset on top (creates visible rim below!)
            if rng.random() < 0.45 and len(boxes) < n_boxes + 2:
                ubw = bw * float(rng.uniform(0.42, 0.86))
                ubl = bl * float(rng.uniform(0.42, 0.86))
                ubh = float(rng.uniform(0.07, 0.20))
                max_ox = max(0.01, (bw - ubw) * 0.40)
                max_oy = max(0.01, (bl - ubl) * 0.40)
                boxes.append(
                    _make_carton(
                        box_id,
                        cx + float(rng.uniform(-max_ox, max_ox)),
                        cy + float(rng.uniform(-max_oy, max_oy)),
                        support_z + bh,
                        (ubw, ubl, ubh),
                        yaw + float(rng.uniform(-0.35, 0.35)),
                    )
                )
                box_id += 1
        return boxes

    # --- Topology 2 (30%): Nested / Pyramid / Bridging Multi-Layer Stacks (Near-90deg Top-Down!) ---
    # Explicitly teaches ALL 3 pipelines to detect a larger bottom carton even when a smaller top
    # carton covers its center (hollow-ring, U-shape, L-shape, or bridging across 2 lower cartons).
    if topology < 0.48:
        if rng.random() < 0.65:
            # Sub-mode A: Concentric or offset nested pyramid stacks (1-3 base cartons)
            n_bases = int(rng.integers(1, 4))
            placed_xyr = []
            for _ in range(n_bases * 8):
                if len(placed_xyr) >= n_bases:
                    break
                bw = float(rng.uniform(0.28, min(0.54, pallet_px * 0.72)))
                bl = float(rng.uniform(0.24, min(0.46, pallet_py * 0.72)))
                bh = float(rng.uniform(0.09, 0.22))
                rad = 0.5 * math.hypot(bw, bl) + 0.008
                lim_x = max(0.02, pallet_px * 0.45 - bw * 0.5)
                lim_y = max(0.02, pallet_py * 0.45 - bl * 0.5)
                cx = 0.0 if (n_bases == 1 and rng.random() < 0.6) else float(rng.uniform(-lim_x, lim_x))
                cy = 0.0 if (n_bases == 1 and rng.random() < 0.6) else float(rng.uniform(-lim_y, lim_y))
                if any(math.hypot(cx - ox, cy - oy) < (rad + orad) for ox, oy, orad in placed_xyr):
                    continue
                yaw = float(rng.uniform(-0.35, 0.35))
                boxes.append(_make_carton(box_id, cx, cy, support_z, (bw, bl, bh), yaw))
                placed_xyr.append((cx, cy, rad))
                box_id += 1

                # Tier 2: smaller carton centered (hollow frame/ring) OR offset (L/U-shape) on top!
                ubw = bw * float(rng.uniform(0.40, 0.78))
                ubl = bl * float(rng.uniform(0.40, 0.78))
                ubh = float(rng.uniform(0.08, 0.20))
                if rng.random() < 0.55:
                    # Centered on bottom box (exact match to 153620 & 153714!)
                    ox = float(rng.uniform(-0.02, 0.02))
                    oy = float(rng.uniform(-0.02, 0.02))
                else:
                    # Offset toward one edge/corner (creates L-shape or U-shape bottom box!)
                    ox = float(rng.uniform(-(bw - ubw) * 0.45, (bw - ubw) * 0.45))
                    oy = float(rng.uniform(-(bl - ubl) * 0.45, (bl - ubl) * 0.45))
                rz_b = _rot_z(yaw)
                w_off = rz_b @ np.array([ox, oy, 0.0])
                t2_cx, t2_cy = cx + float(w_off[0]), cy + float(w_off[1])
                t2_yaw = yaw + (0.0 if rng.random() < 0.5 else float(rng.uniform(-0.45, 0.45)))
                boxes.append(_make_carton(box_id, t2_cx, t2_cy, support_z + bh, (ubw, ubl, ubh), t2_yaw))
                box_id += 1

                # Optional Tier 3 pyramid box (30% chance when tier 2 is large enough)
                if rng.random() < 0.30 and ubw >= 0.20 and ubl >= 0.18:
                    t3_w = ubw * float(rng.uniform(0.48, 0.76))
                    t3_l = ubl * float(rng.uniform(0.48, 0.76))
                    t3_h = float(rng.uniform(0.07, 0.15))
                    boxes.append(
                        _make_carton(
                            box_id,
                            t2_cx + float(rng.uniform(-0.02, 0.02)),
                            t2_cy + float(rng.uniform(-0.02, 0.02)),
                            support_z + bh + ubh,
                            (t3_w, t3_l, t3_h),
                            t2_yaw + float(rng.uniform(-0.25, 0.25)),
                        )
                    )
                    box_id += 1
            return boxes

        # Sub-mode B: Bridging stack (upper box straddles 2 adjacent equal-height bottom boxes!)
        b_h = float(rng.uniform(0.10, 0.20))
        bw = float(rng.uniform(0.20, 0.34))
        bl = float(rng.uniform(0.20, 0.34))
        gap_b = float(rng.uniform(0.002, 0.020))
        stack_yaw = float(rng.uniform(-0.25, 0.25))
        rz_s = _rot_z(stack_yaw)
        cols_b = int(rng.choice([2, 3]))
        rows_b = int(rng.choice([1, 2]))
        base_centers: list[tuple[float, float]] = []
        tot_x = cols_b * bw + (cols_b - 1) * gap_b
        tot_y = rows_b * bl + (rows_b - 1) * gap_b
        for ci in range(cols_b):
            for ri in range(rows_b):
                lx = -tot_x * 0.5 + (ci + 0.5) * bw + ci * gap_b
                ly = -tot_y * 0.5 + (ri + 0.5) * bl + ri * gap_b
                w_xy = rz_s @ np.array([lx, ly, 0.0])
                boxes.append(_make_carton(box_id, float(w_xy[0]), float(w_xy[1]), support_z, (bw, bl, b_h), stack_yaw))
                base_centers.append((lx, ly))
                box_id += 1
        # Place 1-2 upper cartons bridging across pairs of lower cartons
        n_bridge = 1 if len(base_centers) <= 2 else int(rng.integers(1, 3))
        for _ in range(n_bridge):
            idx_a = int(rng.integers(0, len(base_centers)))
            idx_b = (idx_a + 1) % len(base_centers)
            mx = 0.5 * (base_centers[idx_a][0] + base_centers[idx_b][0]) + float(rng.uniform(-0.03, 0.03))
            my = 0.5 * (base_centers[idx_a][1] + base_centers[idx_b][1]) + float(rng.uniform(-0.03, 0.03))
            w_m = rz_s @ np.array([mx, my, 0.0])
            ubw = bw * float(rng.uniform(0.65, 1.15))
            ubl = bl * float(rng.uniform(0.60, 0.95))
            ubh = float(rng.uniform(0.08, 0.18))
            boxes.append(
                _make_carton(
                    box_id,
                    float(w_m[0]),
                    float(w_m[1]),
                    support_z + b_h,
                    (ubw, ubl, ubh),
                    stack_yaw + float(rng.uniform(-0.30, 0.30)),
                )
            )
            box_id += 1
        return boxes

    # --- Topology 3 (52%): Structured 1-to-4 layer palletized grid (full or half-picked) ---
    num_layers = int(rng.integers(cfg.min_layers, cfg.max_layers + 1))
    cols = int(rng.integers(2, 5))
    rows = int(rng.integers(2, 4))
    gap = float(rng.uniform(0.001, 0.018))

    max_col_w = max(0.14, (pallet_px * 0.94 - gap * (cols - 1)) / cols)
    max_row_l = max(0.12, (pallet_py * 0.94 - gap * (rows - 1)) / rows)
    hi_l = min(0.36, max_col_w)
    lo_l = min(hi_l * 0.92, max(0.13, hi_l * 0.65))
    hi_w = min(0.30, max_row_l)
    lo_w = min(hi_w * 0.92, max(0.11, hi_w * 0.65))
    sku_l = float(rng.uniform(lo_l, hi_l))
    sku_w = float(rng.uniform(lo_w, hi_w))
    sku_h = float(rng.uniform(0.08, 0.19))

    stack_yaw = float(rng.uniform(-0.12, 0.12))
    rz_stack = _rot_z(stack_yaw)
    prev_layer_cells: list[tuple[float, float, float, float, float]] = []

    # Half-picked pallet mask (removes 15-45% of cells to simulate mid-depalletizing)
    partial_drop = float(rng.uniform(0.15, 0.45)) if rng.random() < 0.35 else 0.08

    for layer in range(num_layers):
        cur_cells: list[tuple[float, float, float, float, float]] = []
        if layer == 0:
            col_widths = [
                sku_l if uniform_sku else float(rng.uniform(min(hi_l * 0.90, max(0.12, hi_l * 0.60)), hi_l))
                for _ in range(cols)
            ]
            row_heights = [
                sku_w if uniform_sku else float(rng.uniform(min(hi_w * 0.90, max(0.10, hi_w * 0.60)), hi_w))
                for _ in range(rows)
            ]
            total_x = sum(col_widths) + gap * (cols - 1)
            total_y = sum(row_heights) + gap * (rows - 1)
            x_cursor = -total_x * 0.5
            for bw in col_widths:
                y_cursor = -total_y * 0.5
                for bl in row_heights:
                    if cols * rows >= 4 and rng.random() < partial_drop:
                        y_cursor += bl + gap
                        continue
                    lx = x_cursor + bw * 0.5 + float(rng.uniform(-0.005, 0.005))
                    ly = y_cursor + bl * 0.5 + float(rng.uniform(-0.005, 0.005))
                    bh = sku_h if uniform_sku else float(rng.uniform(0.08, 0.19))
                    w_xy = rz_stack @ np.array([lx, ly, 0.0])
                    boxes.append(
                        _make_carton(
                            box_id,
                            float(w_xy[0]),
                            float(w_xy[1]),
                            support_z,
                            (bw, bl, bh),
                            stack_yaw + float(rng.uniform(-0.06, 0.06)),
                        )
                    )
                    cur_cells.append((float(w_xy[0]), float(w_xy[1]), bw, bl, support_z + bh))
                    box_id += 1
                    y_cursor += bl + gap
                x_cursor += bw + gap
        else:
            if not prev_layer_cells:
                break
            keep_prob = float(rng.uniform(0.30, 0.85))
            for cx, cy, bw, bl, z_sup in prev_layer_cells:
                if rng.random() > keep_prob:
                    continue
                ubw = bw * float(rng.uniform(0.90, 1.00) if uniform_sku else rng.uniform(0.50, 1.00))
                ubl = bl * float(rng.uniform(0.90, 1.00) if uniform_sku else rng.uniform(0.50, 1.00))
                ubh = sku_h if uniform_sku else float(rng.uniform(0.08, 0.17))
                ox = float(rng.uniform(-0.016, 0.016))
                oy = float(rng.uniform(-0.016, 0.016))
                boxes.append(
                    _make_carton(
                        box_id,
                        cx + ox,
                        cy + oy,
                        z_sup,
                        (ubw, ubl, ubh),
                        stack_yaw + float(rng.uniform(-0.10, 0.10)),
                    )
                )
                cur_cells.append((cx + ox, cy + oy, ubw, ubl, z_sup + ubh))
                box_id += 1

        prev_layer_cells = cur_cells
        if not cur_cells:
            break

    return boxes


def _render_floor_background(
    h: int,
    w: int,
    intr: CameraIntrinsics,
    cam_T_world: NDArray[np.float64],
    rng: np.random.Generator,
    bg_photos: Optional[list[Path]] = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Ray-plane intersection for world warehouse floor ``Z_w = 0`` (exact metric depth)."""
    rot = cam_T_world[:3, :3]
    t_vec = cam_T_world[:3, 3]
    cam_pos_w = -rot.T @ t_vec

    v, u = np.indices((h, w), dtype=np.float32)
    rx = (u - np.float32(intr.cx)) / np.float32(intr.fx)
    ry = (v - np.float32(intr.cy)) / np.float32(intr.fy)
    rz = np.ones_like(rx)

    r_inv = rot.T.astype(np.float32)
    dz_w = r_inv[2, 0] * rx + r_inv[2, 1] * ry + r_inv[2, 2] * rz
    dx_w = r_inv[0, 0] * rx + r_inv[0, 1] * ry + r_inv[0, 2] * rz
    dy_w = r_inv[1, 0] * rx + r_inv[1, 1] * ry + r_inv[1, 2] * rz

    t_hit = np.where(dz_w < -1e-4, -np.float32(cam_pos_w[2]) / np.minimum(dz_w, -1e-4), 4.0)
    z_buf = np.clip(t_hit, 0.15, 5.5).astype(np.float32)

    if bg_photos and rng.random() < 0.65:
        bg_path = bg_photos[int(rng.integers(0, len(bg_photos)))]
        bgr = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb_bg = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            return rgb_bg, z_buf

    wx = np.float32(cam_pos_w[0]) + t_hit * dx_w
    wy = np.float32(cam_pos_w[1]) + t_hit * dy_w

    # Realistic industrial warehouse concrete / epoxy / safety-line floor
    base_rgb = rng.integers(32, 135, size=(1, 1, 3)).astype(np.float32)
    # Slight cool concrete or epoxy tint
    if rng.random() < 0.6:
        gray = float(rng.uniform(42, 128))
        base_rgb = np.array([[[gray + rng.uniform(-6, 6), gray + rng.uniform(-6, 6), gray + rng.uniform(-4, 10)]]], dtype=np.float32)
    rgb = np.broadcast_to(base_rgb, (h, w, 3)).copy()

    # Concrete expansion joints / tiles
    tile = float(rng.uniform(0.45, 0.90))
    seam = (np.abs(((wx + 2.0) % tile) - tile * 0.5) < 0.008) | (
        np.abs(((wy + 2.0) % tile) - tile * 0.5) < 0.008
    )
    rgb[seam] *= 0.62

    # Painted yellow or white safety bay boundary lines around the pallet zone (common factory distractor!)
    if rng.random() < 0.55:
        bay_x = float(rng.uniform(0.55, 0.85))
        bay_y = float(rng.uniform(0.45, 0.70))
        on_line = (
            ((np.abs(np.abs(wx) - bay_x) < 0.035) & (np.abs(wy) < bay_y + 0.035))
            | ((np.abs(np.abs(wy) - bay_y) < 0.035) & (np.abs(wx) < bay_x + 0.035))
        )
        line_col = (
            np.array([215, 178, 36], dtype=np.float32)
            if rng.random() < 0.75
            else np.array([220, 222, 224], dtype=np.float32)
        )
        rgb[on_line] = 0.25 * rgb[on_line] + 0.75 * line_col

    # Low-frequency floor grime / scuff variation + fine grain
    low_noise = cv2.resize(
        rng.normal(0.0, 14.0, size=(max(4, h // 24), max(4, w // 24))).astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    fine_noise = rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
    rgb = np.clip(rgb + low_noise[..., None] + fine_noise, 0.0, 255.0).astype(np.uint8)
    return rgb, z_buf


def _apply_3d_cast_shadows(
    rgb: NDArray[np.uint8],
    z_buf: NDArray[np.float32],
    intr: CameraIntrinsics,
    cam_T_world: NDArray[np.float64],
    light_dir_w: NDArray[np.float64],
    solids: list[_Solid3D],
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Compute true 3D directional cast shadows at 1/3 resolution using ray-OBB intersection."""
    h, w = z_buf.shape
    sh, sw = max(32, h // 3), max(32, w // 3)
    z_small = cv2.resize(z_buf, (sw, sh), interpolation=cv2.INTER_NEAREST)

    rot = cam_T_world[:3, :3].astype(np.float32)
    t_vec = cam_T_world[:3, 3].astype(np.float32)
    r_inv = rot.T

    v, u = np.indices((sh, sw), dtype=np.float32)
    sx, sy = float(sw) / float(w), float(sh) / float(h)
    xc = (u - np.float32(intr.cx * sx)) * z_small / np.float32(intr.fx * sx)
    yc = (v - np.float32(intr.cy * sy)) * z_small / np.float32(intr.fy * sy)
    zc = z_small

    # World coordinates of every visible surface pixel
    px = r_inv[0, 0] * (xc - t_vec[0]) + r_inv[0, 1] * (yc - t_vec[1]) + r_inv[0, 2] * (zc - t_vec[2])
    py = r_inv[1, 0] * (xc - t_vec[0]) + r_inv[1, 1] * (yc - t_vec[1]) + r_inv[1, 2] * (zc - t_vec[2])
    pz = r_inv[2, 0] * (xc - t_vec[0]) + r_inv[2, 1] * (yc - t_vec[1]) + r_inv[2, 2] * (zc - t_vec[2])

    ld = light_dir_w.astype(np.float32)
    # Slight ray offset along light direction avoids self-shadow acne
    ox = px + ld[0] * np.float32(0.008)
    oy = py + ld[1] * np.float32(0.008)
    oz = pz + ld[2] * np.float32(0.008)

    in_shadow = np.zeros((sh, sw), dtype=bool)
    for solid in solids:
        if not solid.casts_shadow:
            continue
        cx, cy, cz = solid.center_w.astype(np.float32)
        hx, hy, hz = (
            np.float32(solid.size_lwh[0] * 0.5),
            np.float32(solid.size_lwh[1] * 0.5),
            np.float32(solid.size_lwh[2] * 0.5),
        )
        # Skip pixels already above the top of this box
        if not np.any(oz < (cz + hz)):
            continue
        c_y = np.float32(math.cos(-solid.yaw_rad))
        s_y = np.float32(math.sin(-solid.yaw_rad))
        dx_0, dy_0, dz_0 = ox - cx, oy - cy, oz - cz
        # Transform ray origin and light direction into box local frame
        lox = c_y * dx_0 - s_y * dy_0
        loy = s_y * dx_0 + c_y * dy_0
        loz = dz_0
        ldx = c_y * ld[0] - s_y * ld[1]
        ldy = s_y * ld[0] + c_y * ld[1]
        ldz = ld[2]

        # Slab intersection along X, Y, Z
        tmin = np.full((sh, sw), 0.0, dtype=np.float32)
        tmax = np.full((sh, sw), 5.0, dtype=np.float32)
        hit = np.ones((sh, sw), dtype=bool)
        for lo, ldi, h_ext in ((lox, ldx, hx), (loy, ldy, hy), (loz, ldz, hz)):
            if abs(float(ldi)) < 1e-6:
                hit &= np.abs(lo) <= h_ext
            else:
                inv_d = np.float32(1.0 / float(ldi))
                t1 = (-h_ext - lo) * inv_d
                t2 = (h_ext - lo) * inv_d
                tmin = np.maximum(tmin, np.minimum(t1, t2))
                tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit &= (tmax >= tmin) & (tmax > 0.0)
        in_shadow |= hit

    if not np.any(in_shadow):
        return rgb

    # Soft penumbra shadow darkening
    penumbra_k = int(rng.choice([5, 9, 13]))
    shadow_soft = cv2.GaussianBlur(in_shadow.astype(np.float32), (penumbra_k, penumbra_k), 0)
    shadow_full = cv2.resize(shadow_soft, (w, h), interpolation=cv2.INTER_LINEAR)
    strength = float(rng.uniform(0.32, 0.68))  # Up to 68% darker in harsh industrial shadows
    factor = 1.0 - strength * shadow_full
    return np.clip(rgb.astype(np.float32) * factor[..., None], 0.0, 255.0).astype(np.uint8)


def _apply_factory_lighting_effects(
    rgb: NDArray[np.uint8],
    tape_global: NDArray[np.bool_],
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Simulate real warehouse bad lighting: dim exposure, uneven LED spots, glare & color casts."""
    img = rgb.astype(np.float32)
    h, w = img.shape[:2]

    # 1. Uneven spatial overhead lighting / vignette gradient
    if rng.random() < 0.70:
        yy, xx = np.indices((h, w), dtype=np.float32)
        cx_l = float(rng.uniform(-0.15 * w, 1.15 * w))
        cy_l = float(rng.uniform(-0.15 * h, 1.15 * h))
        rad = float(rng.uniform(0.45, 1.25)) * max(h, w)
        dist2 = ((xx - cx_l) ** 2 + (yy - cy_l) ** 2) / max(rad * rad, 1.0)
        falloff = float(rng.uniform(0.18, 0.55))
        illum = np.clip(1.12 - falloff * dist2, 0.35, 1.25)
        img *= illum[..., None]

    # 2. Extreme lighting regime (dim warehouse OR harsh bright overexposure OR color temperature)
    regime = rng.random()
    if regime < 0.22:
        # Bad low-light dim warehouse + higher camera ISO grain
        img *= float(rng.uniform(0.38, 0.68))
        img += rng.normal(0.0, float(rng.uniform(4.0, 10.0)), size=img.shape).astype(np.float32)
    elif regime < 0.38:
        # Harsh bright factory LED / daylight washout
        img = img * float(rng.uniform(1.18, 1.48)) + float(rng.uniform(5.0, 22.0))
    elif regime < 0.58:
        # Warm sodium-vapor or cool blue-white fluorescent industrial color cast
        cast = (
            np.array([1.14, 1.00, 0.78], dtype=np.float32)
            if rng.random() < 0.5
            else np.array([0.86, 0.98, 1.14], dtype=np.float32)
        )
        img *= cast[None, None, :]

    # 3. Localized specular glare hotspot on shiny packing tape
    if np.any(tape_global) and rng.random() < 0.50:
        ys, xs = np.nonzero(tape_global)
        pick = int(rng.integers(0, ys.size))
        gy, gx = float(ys[pick]), float(xs[pick])
        yy, xx = np.indices((h, w), dtype=np.float32)
        sigma = float(rng.uniform(14.0, 42.0))
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma))
        boost = float(rng.uniform(75.0, 165.0))
        mask_f = cv2.GaussianBlur(tape_global.astype(np.float32), (7, 7), 0)
        img += (glare * (0.25 + 0.75 * mask_f) * boost)[..., None]

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def render_synthetic_carton_scene(
    cfg: Optional[SyntheticCartonConfig] = None,
    rng: Optional[np.random.Generator] = None,
    bg_photos: Optional[list[Path]] = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.int32], CameraIntrinsics]:
    """Render one perspective-correct 3D RGB-D factory scene with pallets, clutter & cartons.

    Returns ``(rgb_u8, depth_m_f32, instance_mask_i32, intrinsics)`` where ``instance_mask``
    has ``0 = background`` (floor, 3D wooden/plastic pallet, conveyor, totes, clutter) and
    contiguous ``1..N`` IDs strictly for sufficiently visible cardboard boxes.
    """
    cfg = cfg or SyntheticCartonConfig()
    rng = rng if rng is not None else np.random.default_rng(cfg.seed)
    h, w = cfg.height, cfg.width
    intr = CameraIntrinsics(
        width=w, height=h, fx=cfg.fx, fy=cfg.fy, cx=w * 0.5, cy=h * 0.5, depth_scale=0.001
    )

    is_empty = rng.random() < cfg.empty_scene_prob
    support_solids, support_z, pallet_px, pallet_py = _build_support_structure(rng)
    distractors = (
        _build_hard_negative_distractors(rng, pallet_px, pallet_py, support_z, empty_scene=is_empty)
        if (is_empty or rng.random() < cfg.distractor_prob)
        else []
    )
    cartons = (
        []
        if is_empty
        else _generate_carton_stack(rng, cfg, support_z=support_z, pallet_px=pallet_px, pallet_py=pallet_py)
    )

    all_solids = support_solids + distractors + cartons
    if cartons:
        max_z = max(b.center_w[2] + b.size_lwh[2] * 0.5 for b in cartons)
        mean_xy = (
            float(np.mean([b.center_w[0] for b in cartons])),
            float(np.mean([b.center_w[1] for b in cartons])),
        )
        look_z = support_z + (max_z - support_z) * 0.55
    else:
        mean_xy = (0.0, 0.0)
        look_z = support_z

    cam_T_world, cam_pos_w = _sample_camera_extrinsics(rng, look_at_xy=mean_xy, look_at_z=look_z, cfg=cfg)
    rot_cw = cam_T_world[:3, :3]
    t_cw = cam_T_world[:3, 3]

    # Directional overhead factory light (stronger angle -> clear cast shadows)
    light_dir_w = np.array(
        [float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85)), float(rng.uniform(0.85, 1.35))],
        dtype=np.float64,
    )
    light_dir_w /= np.linalg.norm(light_dir_w)

    rgb, z_buf = _render_floor_background(h, w, intr, cam_T_world, rng, bg_photos=bg_photos)
    inst_mask = np.zeros((h, w), dtype=np.int32)
    tape_global = np.zeros((h, w), dtype=bool)
    unoccluded_area: dict[int, int] = {}

    for solid in all_solids:
        rz_s = _rot_z(solid.yaw_rad)
        scale = np.array(solid.size_lwh, dtype=np.float64)
        is_carton = solid.inst_id > 0
        box_proj_pixels = np.zeros((h, w), dtype=bool) if is_carton else None

        for local_verts, local_n, is_top in _CUBE_FACE_SPECS:
            n_w = rz_s @ local_n
            verts_w = (local_verts * scale) @ rz_s.T + solid.center_w
            face_center_w = verts_w.mean(axis=0)
            if float(np.dot(n_w, cam_pos_w - face_center_w)) <= 1e-4:
                continue

            verts_c = verts_w @ rot_cw.T + t_cw
            if np.any(verts_c[:, 2] <= 0.12):
                continue

            u_c = verts_c[:, 0] * intr.fx / verts_c[:, 2] + intr.cx
            v_c = verts_c[:, 1] * intr.fy / verts_c[:, 2] + intr.cy
            dst_quad = np.column_stack([u_c, v_c]).astype(np.float32)

            x0 = max(0, int(math.floor(float(dst_quad[:, 0].min()))))
            x1 = min(w - 1, int(math.ceil(float(dst_quad[:, 0].max()))))
            y0 = max(0, int(math.floor(float(dst_quad[:, 1].min()))))
            y1 = min(h - 1, int(math.ceil(float(dst_quad[:, 1].max()))))
            if x1 <= x0 + 1 or y1 <= y0 + 1:
                continue

            cw_box, ch_box = x1 - x0 + 1, y1 - y0 + 1
            local_quad = dst_quad - np.array([[x0, y0]], dtype=np.float32)
            poly_mask = np.zeros((ch_box, cw_box), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, np.round(local_quad).astype(np.int32), 1)
            fmask = poly_mask > 0
            if not np.any(fmask):
                continue

            n_c = rot_cw @ n_w
            d_c = float(np.dot(n_c, verts_c[0]))
            yy, xx = np.indices((ch_box, cw_box), dtype=np.float32)
            ray_x = (xx + np.float32(x0 - intr.cx)) / np.float32(intr.fx)
            ray_y = (yy + np.float32(y0 - intr.cy)) / np.float32(intr.fy)
            denom = np.float32(n_c[0]) * ray_x + np.float32(n_c[1]) * ray_y + np.float32(n_c[2])
            valid_ray = fmask & (np.abs(denom) > 1e-5)
            z_face = np.full((ch_box, cw_box), np.inf, dtype=np.float32)
            z_face[valid_ray] = np.float32(d_c) / denom[valid_ray]
            valid_ray &= z_face > 0.12

            if box_proj_pixels is not None:
                box_proj_pixels[y0 : y1 + 1, x0 : x1 + 1] |= valid_ray

            z_roi = z_buf[y0 : y1 + 1, x0 : x1 + 1]
            closer = valid_ray & (z_face < z_roi)
            if not np.any(closer):
                continue

            tex_rgb, tex_tape = _make_face_texture(solid, is_top=is_top, rng=rng)
            th, tw = tex_rgb.shape[:2]
            src_quad = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src_quad, local_quad)
            warped_rgb = cv2.warpPerspective(tex_rgb, H_mat, (cw_box, ch_box), flags=cv2.INTER_LINEAR)

            ndotl = max(0.0, float(np.dot(n_w, light_dir_w)))
            shade = np.float32(0.38 + 0.62 * ndotl)
            shaded = np.clip(warped_rgb.astype(np.float32) * shade, 0.0, 255.0).astype(np.uint8)

            z_roi[closer] = z_face[closer]
            rgb_roi = rgb[y0 : y1 + 1, x0 : x1 + 1]
            rgb_roi[closer] = shaded[closer]
            inst_roi = inst_mask[y0 : y1 + 1, x0 : x1 + 1]
            inst_roi[closer] = solid.inst_id

            if is_carton and np.any(tex_tape):
                warped_tape = (
                    cv2.warpPerspective(
                        tex_tape.astype(np.uint8), H_mat, (cw_box, ch_box), flags=cv2.INTER_NEAREST
                    )
                    > 0
                )
                tape_roi = tape_global[y0 : y1 + 1, x0 : x1 + 1]
                tape_roi[closer] = warped_tape[closer]

        if box_proj_pixels is not None:
            unoccluded_area[solid.inst_id] = int(np.count_nonzero(box_proj_pixels))

    # True 3D directional cast shadows across boxes, pallet deck, and warehouse floor
    if cfg.cast_shadows and all_solids:
        rgb = _apply_3d_cast_shadows(rgb, z_buf, intr, cam_T_world, light_dir_w, all_solids, rng)

    # Ambient-occlusion crevice darkening along inter-box and depth boundaries
    edges = np.zeros((h, w), dtype=bool)
    edges[:, :-1] |= inst_mask[:, :-1] != inst_mask[:, 1:]
    edges[:-1, :] |= inst_mask[:-1, :] != inst_mask[1:, :]
    seam_blur = cv2.GaussianBlur(edges.astype(np.float32), (5, 5), 1.0)
    rgb = np.clip(rgb.astype(np.float32) * (1.0 - 0.34 * seam_blur[..., None]), 0.0, 255.0).astype(
        np.uint8
    )

    # Bad factory lighting / uneven LED / specular tape glare / low-light noise
    rgb = _apply_factory_lighting_effects(rgb, tape_global, rng)

    # Realistic RealSense D435 + PromptDA depth physics
    depth_m = z_buf.copy()
    if cfg.simulate_realsense_noise:
        # Subtle edge smoothing mimicking PromptDA repair (on 50% of scenes)
        if rng.random() < 0.50:
            depth_m = cv2.GaussianBlur(depth_m, (3, 3), 0.7)
        # Active-IR stereo Z^2 RMS noise
        z_noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * (0.0014 * depth_m * depth_m)
        depth_m = np.maximum(0.10, depth_m + z_noise)
        # Simulated stereo occlusion-shadow dropout along steep depth cliffs (like D435 baseline shadow)
        if rng.random() < 0.45:
            dz_x = np.abs(np.diff(depth_m, axis=1, prepend=depth_m[:, :1]))
            cliff = dz_x > 0.045
            cliff_dil = cv2.dilate(cliff.astype(np.uint8), np.ones((1, 4), dtype=np.uint8)) > 0
            depth_m[cliff_dil & (rng.random((h, w)) < 0.35)] = 0.0
        # Glossy packing tape dropouts
        if np.any(tape_global) and rng.random() < 0.40:
            drop = tape_global & (rng.random((h, w)) < 0.18)
            depth_m[drop] = 0.0

    # Keep only cartons with sufficient visible pixels & visible fraction, remapped to contiguous 1..N
    clean_inst = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    for carton in cartons:
        m = inst_mask == carton.inst_id
        vis_px = int(np.count_nonzero(m))
        total_px = max(1, unoccluded_area.get(carton.inst_id, vis_px))
        if vis_px >= cfg.min_visible_pixels and (vis_px / float(total_px)) >= cfg.min_visible_ratio:
            clean_inst[m] = next_id
            next_id += 1

    return rgb, depth_m.astype(np.float32), clean_inst, intr


def _collect_bg_photos(bg_image_dir: Optional[str]) -> Optional[list[Path]]:
    if not bg_image_dir:
        return None
    root = Path(bg_image_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"bg_image_dir '{bg_image_dir}' does not exist.")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not paths:
        logger.warning("No background images found in '%s'; using procedural floors.", bg_image_dir)
        return None
    logger.info("Loaded %d real background photos from '%s'.", len(paths), bg_image_dir)
    return paths


def _render_and_save_one(
    args_tuple: tuple[int, str, SyntheticCartonConfig, int, Optional[list[str]]],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Worker-safe helper rendering and writing one synthetic RGB-D scene."""
    idx, split_dir_str, cfg, scene_seed, bg_strs = args_tuple
    split_dir = Path(split_dir_str)
    bg_photos = [Path(p) for p in bg_strs] if bg_strs else None
    rng = np.random.default_rng(scene_seed)

    rgb, depth_m, inst_mask, intr = render_synthetic_carton_scene(
        cfg=cfg, rng=rng, bg_photos=bg_photos
    )
    stem = f"{idx:06d}"
    rgb_rel = f"images/{stem}.jpg"
    dep_rel = f"depth/{stem}.png"

    cv2.imwrite(
        str(split_dir / rgb_rel),
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 94],
    )
    depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(split_dir / dep_rel), depth_mm)

    img_id = idx + 1
    img_entry: dict[str, Any] = {
        "id": img_id,
        "file_name": rgb_rel,
        "depth_file": dep_rel,
        "depth_scale": 0.001,
        "width": intr.width,
        "height": intr.height,
        "intrinsics": asdict(intr),
    }
    anns: list[dict[str, Any]] = []
    ids = [int(i) for i in np.unique(inst_mask) if i > 0]
    for inst_id in ids:
        polys, bbox_xywh, area = mask_to_coco_polygons(inst_mask == inst_id)
        if not polys:
            continue
        anns.append(
            {
                "image_id": img_id,
                "category_id": 1,
                "segmentation": polys,
                "bbox": bbox_xywh,
                "area": area,
                "iscrowd": 0,
            }
        )
    return img_entry, anns, (len(ids) == 0)


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_train: int = 500,
    num_val: int = 100,
    config: Optional[SyntheticCartonConfig] = None,
    workers: int = 1,
) -> Path:
    """Generate a complete COCO RGB-D factory stacked cardboard box dataset (train + val splits).

    Set ``workers > 1`` (e.g. ``workers=6``) for parallel multi-core rendering (~6x faster).
    """
    from concurrent.futures import ProcessPoolExecutor

    cfg = config or SyntheticCartonConfig()
    out_root = Path(output_dir)
    bg_photos = _collect_bg_photos(cfg.bg_image_dir)
    bg_strs = [str(p) for p in bg_photos] if bg_photos else None
    master_rng = np.random.default_rng(cfg.seed)

    for split_name, count in (("train", num_train), ("val", num_val)):
        if count <= 0:
            continue
        split_dir = out_root / split_name
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "depth").mkdir(parents=True, exist_ok=True)

        scene_seeds = master_rng.integers(0, 2**31 - 1, size=count).tolist()
        tasks = [
            (idx, str(split_dir), cfg, int(scene_seeds[idx]), bg_strs)
            for idx in range(count)
        ]

        if workers > 1 and count >= 8:
            with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                results = list(pool.map(_render_and_save_one, tasks, chunksize=max(1, count // (workers * 8))))
        else:
            results = [_render_and_save_one(t) for t in tasks]

        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1
        n_empty = 0
        for img_entry, anns, is_empty in results:
            images.append(img_entry)
            if is_empty:
                n_empty += 1
            for ann in anns:
                ann["id"] = ann_id
                annotations.append(ann)
                ann_id += 1

        save_coco_dataset(split_dir / "_annotations.coco.json", images, annotations)
        logger.info(
            "Generated synthetic split '%s': %d images (%d hard-negative empty), %d carton masks -> %s",
            split_name,
            len(images),
            n_empty,
            len(annotations),
            split_dir,
        )

    return out_root
