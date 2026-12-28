"""Unified COCO RGB / RGB-D dataset loader, synchronized augmentations, replay buffer & exact mAP.

Supports BOTH:
- Standard 2D RGB COCO datasets (e.g. Roboflow Universe CC-BY-4.0 cardboard exports, OpenImages)
- Extended RGB-D COCO datasets where each ``images`` entry optionally contains:
    ``"depth_file"`` (relative path to 16-bit depth PNG in mm),
    ``"depth_scale"`` (default 0.001),
    ``"intrinsics"`` (``{"fx", "fy", "cx", "cy", "width", "height"}``).

Zero ``pycocotools`` dependency required: polygon rasterization, contour export, and
COCO 101-point Box/Mask mAP50 & mAP50-95 evaluation are implemented cleanly in NumPy/OpenCV.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from bin_picking.stages.rgbd_geometry import build_rgbd_tensor, resize_depth_valid
from bin_picking.types import CameraIntrinsics


# ---------------------------------------------------------------------------
# COCO Polygon / Mask I/O (zero pycocotools dependency)
# ---------------------------------------------------------------------------


def mask_to_coco_polygons(
    mask: NDArray[np.bool_] | NDArray[np.uint8],
    approx_eps: float = 1.0,
) -> tuple[list[list[float]], list[float], float]:
    """Convert a binary instance mask ``(H, W)`` into ``(polygons, bbox_xywh, area)``."""
    m_u8 = (mask > 0).astype(np.uint8)
    area = float(np.count_nonzero(m_u8))
    if area <= 0.0:
        return [], [0.0, 0.0, 0.0, 0.0], 0.0

    ys, xs = np.nonzero(m_u8)
    x0, y0 = float(xs.min()), float(ys.min())
    x1, y1 = float(xs.max()), float(ys.max())
    bbox_xywh = [x0, y0, max(1.0, x1 - x0 + 1.0), max(1.0, y1 - y0 + 1.0)]

    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 4.0:
            continue
        if approx_eps > 0.0:
            cnt = cv2.approxPolyDP(cnt, approx_eps, closed=True)
        pts = cnt.reshape(-1, 2)
        if pts.shape[0] >= 3:
            polygons.append([float(v) for v in pts.ravel()])
    return polygons, bbox_xywh, area


def coco_segmentation_to_mask(segmentation: Any, height: int, width: int) -> NDArray[np.bool_]:
    """Decode COCO polygon list or RLE dict into a ``(H, W)`` boolean mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not segmentation:
        return mask.astype(bool)

    if isinstance(segmentation, list):
        for poly in segmentation:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            pts_i = np.round(pts).astype(np.int32)
            cv2.fillPoly(mask, [pts_i], 1)
        return mask > 0

    if isinstance(segmentation, dict) and "counts" in segmentation:
        counts = segmentation["counts"]
        if isinstance(counts, list):
            # Uncompressed RLE (column-major / Fortran order per COCO spec)
            flat = np.zeros(height * width, dtype=np.uint8)
            pos = 0
            val = 0
            for run in counts:
                if run > 0:
                    flat[pos : pos + run] = val
                pos += run
                val = 1 - val
            return flat.reshape((height, width), order="F") > 0
        # Compressed RLE string (only present in some external datasets)
        try:
            from pycocotools import mask as coco_mask  # type: ignore[import-untyped]

            return coco_mask.decode(segmentation).astype(bool)
        except ImportError as exc:
            raise ImportError(
                "Dataset uses compressed COCO RLE masks; install pycocotools to decode them."
            ) from exc

    return mask > 0


def find_coco_json(dataset_dir: str | Path, split: Optional[str] = None) -> tuple[Path, Path]:
    """Locate ``(annotations_json_path, image_root_dir)`` for standard COCO or Roboflow layouts."""
    root = Path(dataset_dir)
    if root.is_file() and root.suffix.lower() == ".json":
        return root, root.parent

    candidates: list[Path] = []
    if split:
        candidates.extend(
            [
                root / split / "_annotations.coco.json",
                root / split / "annotations.json",
                root / "annotations" / f"instances_{split}.json",
                root / f"{split}.json",
            ]
        )
    candidates.extend(
        [
            root / "_annotations.coco.json",
            root / "annotations.json",
            root / "annotations" / "instances_train.json",
        ]
    )
    for json_path in candidates:
        if json_path.is_file():
            img_root = json_path.parent
            if (img_root / "images").is_dir() and not any(
                (img_root / ext).exists() for ext in ("000000.png", "000000.jpg")
            ):
                # Keep json_path.parent as base so relative paths like "images/0001.png" resolve cleanly
                pass
            return json_path, img_root

    raise FileNotFoundError(
        f"Could not locate a COCO annotations JSON under '{root}' (split={split!r})."
    )


def save_coco_dataset(
    json_path: str | Path,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    categories: Optional[list[dict[str, Any]]] = None,
) -> Path:
    """Atomically write a COCO-format (optionally RGB-D) JSON file."""
    out = Path(json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if categories is None:
        categories = [{"id": 1, "name": "carton", "supercategory": "box"}]
    payload = {
        "info": {"description": "bin_picking Roadmap 1 COCO RGB-D dataset", "version": "1.0"},
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------
# Synchronized RGB-D + Domain-Randomization Augmentations
# ---------------------------------------------------------------------------


_U8_RAMP_F32 = np.arange(256, dtype=np.float32)
_U8_IDENTITY = np.arange(256, dtype=np.uint8)


def _apply_photometric_jitter(rgb: NDArray[np.uint8], rng: np.random.Generator) -> NDArray[np.uint8]:
    """Aggressive factory lighting, gamma, color-temp, shadow, glare & blur randomization."""
    # 1-3. Fuse gamma + brightness/contrast + per-channel white-balance into a single SIMD uint8 LUT
    curve = _U8_RAMP_F32
    if rng.random() < 0.70:
        gamma = float(rng.uniform(0.55, 1.85))
        curve = 255.0 * np.power(curve * (1.0 / 255.0), gamma)

    alpha = float(rng.uniform(0.58, 1.45))
    beta = float(rng.uniform(-32.0, 32.0))
    curve = np.clip(curve * alpha + beta, 0.0, 255.0)

    gains = rng.uniform(0.84, 1.16, size=(3,)).astype(np.float32)
    lut = np.clip(np.rint(curve[:, None] * gains[None, :]), 0.0, 255.0).astype(np.uint8)
    img_u8 = cv2.LUT(rgb, lut.reshape(1, 256, 3))

    # 4. HSV saturation & mild hue shift via uint8 LUT (avoids float32 full-image round-trip)
    if rng.random() < 0.75:
        hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)
        dh = int(round(float(rng.uniform(-14.0, 14.0))))
        s_scale = float(rng.uniform(0.50, 1.45))
        h_lut = ((np.arange(256, dtype=np.int32) + dh) % 180).astype(np.uint8)
        s_lut = np.clip(np.rint(_U8_RAMP_F32 * s_scale), 0.0, 255.0).astype(np.uint8)
        hsv_lut = np.stack([h_lut, s_lut, _U8_IDENTITY], axis=-1).reshape(1, 256, 3)
        img_u8 = cv2.cvtColor(cv2.LUT(hsv, hsv_lut), cv2.COLOR_HSV2RGB)

    do_shadow = rng.random() < 0.55
    do_glare = rng.random() < 0.30
    do_blur = rng.random() < 0.25
    do_noise = rng.random() < 0.40

    if not (do_shadow or do_glare or do_noise):
        if do_blur:
            k = int(rng.choice([3, 5]))
            img_u8 = cv2.GaussianBlur(img_u8, (k, k), 0)
        return img_u8

    img = img_u8.astype(np.float32)
    h, w = img.shape[:2]

    # 5. Random harsh directional shadow (1D broadcast at half-res + linear upsample, <0.001 diff)
    if do_shadow:
        x1, y1 = float(rng.integers(0, w)), float(rng.integers(0, h))
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        softness = float(rng.uniform(4.0, 40.0))
        darkness = float(rng.uniform(0.35, 0.82))
        sh, sw = max(32, h // 2), max(32, w // 2)
        sx_scale = float(w) / float(sw)
        sy_scale = float(h) / float(sh)
        inv_soft = np.float32(-1.0 / softness)
        dx = ((np.arange(sw, dtype=np.float32) + 0.5) * sx_scale - np.float32(x1)) * np.float32(math.cos(angle))
        dy = ((np.arange(sh, dtype=np.float32) + 0.5) * sy_scale - np.float32(y1)) * np.float32(math.sin(angle))
        signed = np.clip((dy[:, None] + dx[None, :]) * inv_soft, -40.0, 40.0)
        shadow_s = np.float32(darkness) + np.float32(1.0 - darkness) / (np.float32(1.0) + np.exp(signed))
        factor = cv2.resize(shadow_s, (w, h), interpolation=cv2.INTER_LINEAR)
        img *= factor[..., None]

    # 6. Random localized overhead LED glare (exact separable 1D Gaussian outer product)
    if do_glare:
        gx = float(rng.uniform(0.0, w))
        gy = float(rng.uniform(0.0, h))
        sigma = float(rng.uniform(0.05, 0.18)) * max(h, w)
        inv_2s2 = np.float32(-1.0 / max(2.0 * sigma * sigma, 1.0))
        amp = np.float32(rng.uniform(45.0, 130.0))
        gx_1d = np.exp(((np.arange(w, dtype=np.float32) - np.float32(gx)) ** 2) * inv_2s2)
        gy_1d = np.exp(((np.arange(h, dtype=np.float32) - np.float32(gy)) ** 2) * inv_2s2) * amp
        img += (gy_1d[:, None] * gx_1d[None, :])[..., None]

    # 7. Mild sensor blur or Gaussian ISO noise (direct float32 RNG avoids float64 allocation)
    if do_blur:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if do_noise:
        sigma = np.float32(rng.uniform(2.0, 11.0))
        img += rng.standard_normal(size=img.shape, dtype=np.float32) * sigma

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _apply_depth_jitter(depth_m: NDArray[np.float32], rng: np.random.Generator) -> NDArray[np.float32]:
    """Distance-shift, PromptDA edge-smoothing, stereo Z^2 noise, and shiny-tape dropout randomization."""
    d = depth_m.copy()
    valid = np.isfinite(d) & (d > 0.05) & (d < 8.0)
    if not np.any(valid):
        return d

    # Global mounting-height shift (enforces exact distance invariance!)
    z_shift = float(rng.uniform(-0.25, 0.55))
    min_v = float(d[valid].min())
    if min_v + z_shift < 0.20:
        z_shift = max(0.0, 0.20 - min_v)
    d[valid] += np.float32(z_shift)

    # Mild validity-preserving depth blur simulating PromptDA smooth depth boundaries
    if rng.random() < 0.35:
        vf = valid.astype(np.float32)
        zc = np.where(valid, d, 0.0).astype(np.float32)
        num = cv2.GaussianBlur(zc, (3, 3), 0.7)
        den = cv2.GaussianBlur(vf, (3, 3), 0.7)
        sm = np.zeros_like(d)
        np.divide(num, den, out=sm, where=den > 1e-4)
        d[valid] = sm[valid]

    # Simulated RealSense active-IR stereo Z^2 noise (direct float32 RNG)
    if rng.random() < 0.75:
        noise_scale = np.float32(rng.uniform(0.0005, 0.0032))
        noise = rng.standard_normal(size=d.shape, dtype=np.float32) * (noise_scale * d * d)
        d[valid] = np.maximum(np.float32(0.05), d[valid] + noise[valid])

    # Random small void patches (simulates glossy packing tape & stereo occlusion dropouts)
    if rng.random() < 0.35:
        h, w = d.shape
        for _ in range(int(rng.integers(1, 5))):
            rw = int(rng.integers(max(4, w // 40), max(8, w // 10)))
            rh = int(rng.integers(max(4, h // 40), max(8, h // 10)))
            x0 = int(rng.integers(0, max(1, w - rw)))
            y0 = int(rng.integers(0, max(1, h - rh)))
            d[y0 : y0 + rh, x0 : x0 + rw] = 0.0

    return d


def _apply_geometric_augment(
    rgb: NDArray[np.uint8],
    depth_m: Optional[NDArray[np.float32]],
    masks: NDArray[np.bool_],
    intrinsics: CameraIntrinsics,
    rng: np.random.Generator,
    allow_vertical_flip: bool = True,
    allow_rot90: bool = True,
    crop_prob: float = 0.65,
) -> tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], NDArray[np.bool_], CameraIntrinsics]:
    """Apply synchronized geometric transforms to RGB, Depth, Masks, and CameraIntrinsics."""
    h, w = rgb.shape[:2]
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy

    # 1. Random horizontal flip
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[:, ::-1])
        if masks.shape[0] > 0:
            masks = np.ascontiguousarray(masks[:, :, ::-1])
        cx = (w - 1.0) - cx

    # 2. Random vertical flip (valid for overhead palletizing!)
    if allow_vertical_flip and rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[::-1, :])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[::-1, :])
        if masks.shape[0] > 0:
            masks = np.ascontiguousarray(masks[:, ::-1, :])
        cy = (h - 1.0) - cy

    # 3. Random 90-degree rotations (k in {0, 1, 2, 3} counter-clockwise)
    if allow_rot90:
        k = int(rng.integers(0, 4))
        if k > 0:
            rgb = np.ascontiguousarray(np.rot90(rgb, k, axes=(0, 1)))
            if depth_m is not None:
                depth_m = np.ascontiguousarray(np.rot90(depth_m, k, axes=(0, 1)))
            if masks.shape[0] > 0:
                masks = np.ascontiguousarray(np.rot90(masks, k, axes=(1, 2)))
            for _ in range(k):
                # 90 deg CCW: (u, v) -> (v, W - 1 - u)
                new_cx = cy
                new_cy = (w - 1.0) - cx
                cx, cy = new_cx, new_cy
                fx, fy = fy, fx
                h, w = w, h

    # 4. Random zoom/crop with independent aspect-ratio jitter (covers 4:3 640x480 & 16:9 848x480/1280x720!)
    if rng.random() < crop_prob and h >= 64 and w >= 64:
        scale_h = float(rng.uniform(0.68, 1.0))
        scale_w = float(rng.uniform(0.68, 1.0))
        ch = max(32, int(round(h * scale_h)))
        cw = max(32, int(round(w * scale_w)))
        # Keep crop aspect ratio realistic for industrial cameras (0.70 .. 2.0)
        ar = cw / max(1.0, float(ch))
        if ar > 2.0:
            cw = max(32, int(round(ch * 2.0)))
        elif ar < 0.70:
            ch = max(32, int(round(cw / 0.70)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        rgb = np.ascontiguousarray(rgb[y0 : y0 + ch, x0 : x0 + cw])
        if depth_m is not None:
            depth_m = np.ascontiguousarray(depth_m[y0 : y0 + ch, x0 : x0 + cw])
        if masks.shape[0] > 0:
            masks = np.ascontiguousarray(masks[:, y0 : y0 + ch, x0 : x0 + cw])
        cx -= float(x0)
        cy -= float(y0)
        h, w = ch, cw

    new_intr = CameraIntrinsics(
        width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, depth_scale=intrinsics.depth_scale
    )
    return rgb, depth_m, masks, new_intr


# ---------------------------------------------------------------------------
# Unified PyTorch Dataset + Replay Buffer
# ---------------------------------------------------------------------------


class RGBDCocoDataset(Dataset):
    """Unified RGB / RGB-D COCO instance segmentation dataset for RF-DETR-RGBD.

    Always derives normalized ``cxcywh`` boxes directly from the final resized masks
    so boxes and masks can NEVER drift out of alignment after augmentations.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: Optional[str] = None,
        resolution: int | tuple[int, int] = 384,
        geometry_mode: str = "rgbd_rel",
        rel_depth_clip_m: float = 0.15,
        augment: bool = False,
        depth_dropout_prob: float = 0.15,
        rgb_dropout_prob: float = 0.0,
        single_class: bool = True,
        min_mask_pixels: int = 16,
        seed: int = 42,
    ) -> None:
        self.json_path, self.img_root = find_coco_json(dataset_dir, split=split)
        if isinstance(resolution, (tuple, list)):
            self.target_hw = (int(resolution[0]), int(resolution[1]))
        else:
            self.target_hw = (int(resolution), int(resolution))
        self.resolution = self.target_hw[0]
        self.geometry_mode = geometry_mode
        self.rel_depth_clip_m = float(rel_depth_clip_m)
        self.augment = bool(augment)
        self.depth_dropout_prob = float(depth_dropout_prob)
        self.rgb_dropout_prob = float(rgb_dropout_prob)
        self.single_class = bool(single_class)
        self.min_mask_pixels = int(min_mask_pixels)
        self._seed = int(seed)

        coco = json.loads(self.json_path.read_text(encoding="utf-8"))
        self.images: list[dict[str, Any]] = list(coco.get("images", []))
        self.categories: list[dict[str, Any]] = list(coco.get("categories", []))

        # Map external COCO category_ids to contiguous 0-indexed class IDs
        sorted_cats = sorted(self.categories, key=lambda c: int(c["id"]))
        self.cat_id_to_idx: dict[int, int] = {
            int(c["id"]): (0 if self.single_class else idx) for idx, c in enumerate(sorted_cats)
        }
        self.anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            self.anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def _resolve_file(self, rel_path: str) -> Path:
        p = self.img_root / rel_path
        if p.is_file():
            return p
        alt = self.img_root / "images" / Path(rel_path).name
        if alt.is_file():
            return alt
        raise FileNotFoundError(f"Image/depth file '{rel_path}' not found under '{self.img_root}'.")

    def _parse_intrinsics(self, info: dict[str, Any], h: int, w: int) -> CameraIntrinsics:
        intr = info.get("intrinsics")
        if isinstance(intr, dict):
            return CameraIntrinsics(
                width=int(intr.get("width", w)),
                height=int(intr.get("height", h)),
                fx=float(intr["fx"]),
                fy=float(intr["fy"]),
                cx=float(intr["cx"]),
                cy=float(intr["cy"]),
                depth_scale=float(intr.get("depth_scale", info.get("depth_scale", 0.001))),
            )
        f = float(max(h, w)) * 0.95
        return CameraIntrinsics(
            width=w, height=h, fx=f, fy=f, cx=w * 0.5, cy=h * 0.5, depth_scale=0.001
        )

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        info = self.images[idx]
        img_id = int(info["id"])
        rgb_path = self._resolve_file(str(info["file_name"]))
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        depth_m: Optional[NDArray[np.float32]] = None
        if info.get("depth_file"):
            dpath = self._resolve_file(str(info["depth_file"]))
            d_raw = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                d_scale = float(info.get("depth_scale", 0.001))
                depth_m = d_raw.astype(np.float32) * np.float32(d_scale)
                if depth_m.shape[:2] != (orig_h, orig_w):
                    depth_m = resize_depth_valid(depth_m, (orig_w, orig_h))

        intr = self._parse_intrinsics(info, orig_h, orig_w)

        # Decode ground-truth masks and class labels
        anns = self.anns_by_image.get(img_id, [])
        mask_list: list[NDArray[np.bool_]] = []
        label_list: list[int] = []
        for ann in anns:
            m = coco_segmentation_to_mask(ann.get("segmentation"), orig_h, orig_w)
            if not np.any(m):
                # Fallback to bbox if an RGB dataset entry only had a bbox
                bbox = ann.get("bbox")
                if bbox and len(bbox) == 4:
                    bx, by, bw, bh = bbox
                    x0 = max(0, int(round(bx)))
                    y0 = max(0, int(round(by)))
                    x1 = min(orig_w, int(round(bx + bw)))
                    y1 = min(orig_h, int(round(by + bh)))
                    if x1 > x0 and y1 > y0:
                        m[y0:y1, x0:x1] = True
            if int(np.count_nonzero(m)) >= self.min_mask_pixels:
                mask_list.append(m)
                cid = int(ann.get("category_id", 1))
                label_list.append(0 if self.single_class else self.cat_id_to_idx.get(cid, 0))

        masks_np = (
            np.stack(mask_list, axis=0)
            if mask_list
            else np.zeros((0, orig_h, orig_w), dtype=bool)
        )
        labels_np = np.asarray(label_list, dtype=np.int64)

        drop_depth = False
        drop_rgb = False
        if self.augment:
            rng = np.random.default_rng()
            rgb, depth_m, masks_np, intr = _apply_geometric_augment(
                rgb, depth_m, masks_np, intr, rng
            )
            rgb = _apply_photometric_jitter(rgb, rng)
            if depth_m is not None:
                if rng.random() < self.depth_dropout_prob:
                    drop_depth = True
                else:
                    depth_m = _apply_depth_jitter(depth_m, rng)
                    if self.rgb_dropout_prob > 0.0 and rng.random() < self.rgb_dropout_prob:
                        # Force geometry stream to stay fully accurate in near-blackout lighting!
                        drop_rgb = True

        # Build exact (C, th, tw) input tensor using the shared geometry pipeline
        th, tw = self.target_hw
        image_t = build_rgbd_tensor(
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intr,
            target_hw=(th, tw),
            mode=self.geometry_mode,
            rel_depth_clip_m=self.rel_depth_clip_m,
            drop_depth=drop_depth,
        )
        if drop_rgb and image_t.shape[0] > 3:
            # Simulate total warehouse blackout / extreme glare blinding RGB while geometry stays intact
            image_t[:3].zero_()

        # Resize masks to (th, tw) and derive pixel-exact normalized cxcywh boxes
        kept_masks: list[NDArray[np.bool_]] = []
        kept_boxes: list[list[float]] = []
        kept_labels: list[int] = []
        for i in range(masks_np.shape[0]):
            m_src = masks_np[i]
            m_res = (
                cv2.resize(m_src.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                if m_src.shape != (th, tw)
                else m_src
            )
            ys, xs = np.nonzero(m_res)
            if ys.size < self.min_mask_pixels:
                continue
            x0, x1 = float(xs.min()), float(xs.max() + 1)
            y0, y1 = float(ys.min()), float(ys.max() + 1)
            bw = (x1 - x0) / float(tw)
            bh = (y1 - y0) / float(th)
            if bw <= 1e-4 or bh <= 1e-4:
                continue
            cx = (x0 + x1) * 0.5 / float(tw)
            cy = (y0 + y1) * 0.5 / float(th)
            kept_masks.append(m_res)
            kept_boxes.append([cx, cy, bw, bh])
            kept_labels.append(int(labels_np[i]))

        if kept_masks:
            masks_t = torch.from_numpy(np.ascontiguousarray(np.stack(kept_masks, axis=0))).bool()
            boxes_t = torch.tensor(kept_boxes, dtype=torch.float32)
            labels_t = torch.tensor(kept_labels, dtype=torch.int64)
        else:
            masks_t = torch.zeros((0, th, tw), dtype=torch.bool)
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "labels": labels_t,
            "boxes": boxes_t,
            "masks": masks_t,
            "orig_size": torch.tensor([th, tw], dtype=torch.int64),
            "size": torch.tensor([th, tw], dtype=torch.int64),
        }
        return image_t, target


class MixedReplayDataset(Dataset):
    """Mixes a small on-site commissioning dataset with a base replay dataset.

    Prevents catastrophic forgetting during 5-minute site fine-tuning by sampling
    ``site_ratio`` (default 50%) from the site dataset and ``1 - site_ratio`` from
    the replay buffer on every epoch.
    """

    def __init__(
        self,
        site_dataset: Dataset,
        replay_dataset: Dataset,
        site_ratio: float = 0.5,
        epoch_length: Optional[int] = None,
    ) -> None:
        if len(site_dataset) == 0 or len(replay_dataset) == 0:
            raise ValueError("Both site_dataset and replay_dataset must be non-empty.")
        self.site_dataset = site_dataset
        self.replay_dataset = replay_dataset
        self.site_ratio = float(np.clip(site_ratio, 0.05, 0.95))
        self.epoch_length = int(
            epoch_length if epoch_length is not None else max(len(site_dataset) * 4, 64)
        )

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, idx: int) -> Any:
        rng = np.random.default_rng()
        if rng.random() < self.site_ratio:
            return self.site_dataset[int(rng.integers(0, len(self.site_dataset)))]
        return self.replay_dataset[int(rng.integers(0, len(self.replay_dataset)))]


def dataloader_worker_init(worker_id: int) -> None:
    """Prevent OpenCV / PyTorch CPU thread oversubscription inside DataLoader workers."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def collate_rfdetr_batch(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Collate fixed-resolution ``(C, H, W)`` tensors and per-image target dicts."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


# ---------------------------------------------------------------------------
# Exact COCO-style 101-point Instance Segmentation mAP Evaluator
# ---------------------------------------------------------------------------


def _box_iou_matrix(boxes_a: NDArray[np.float32], boxes_b: NDArray[np.float32]) -> NDArray[np.float32]:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)


def _mask_iou_matrix(masks_a: NDArray[np.bool_], masks_b: NDArray[np.bool_]) -> NDArray[np.float32]:
    na, nb = masks_a.shape[0], masks_b.shape[0]
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float32)
    fa = masks_a.reshape(na, -1).astype(np.float32)
    fb = masks_b.reshape(nb, -1).astype(np.float32)
    inter = fa @ fb.T
    union = fa.sum(axis=1, keepdims=True) + fb.sum(axis=1, keepdims=True).T - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)


def _compute_coco_ap(
    iou_per_image: list[NDArray[np.float32]],
    scores_per_image: list[NDArray[np.float32]],
    gt_counts: list[int],
    iou_thresholds: NDArray[np.float32],
) -> tuple[float, float]:
    """Compute exact COCO 101-point AP50 and AP50-95 across a dataset."""
    total_gt = int(sum(gt_counts))
    if total_gt == 0:
        return 0.0, 0.0

    # Collect per-threshold (score, is_tp) records across all images
    all_scores: list[NDArray[np.float32]] = []
    tps_by_thr: list[list[NDArray[np.float32]]] = [[] for _ in iou_thresholds]

    for iou_mat, scores, n_gt in zip(iou_per_image, scores_per_image, gt_counts):
        n_pred = scores.shape[0]
        if n_pred == 0:
            continue
        order = np.argsort(-scores, kind="stable")
        s_sorted = scores[order]
        all_scores.append(s_sorted)

        if n_gt == 0:
            zeros = np.zeros(n_pred, dtype=np.float32)
            for t_idx in range(len(iou_thresholds)):
                tps_by_thr[t_idx].append(zeros)
            continue

        iou_sorted = iou_mat[order]
        for t_idx, thr in enumerate(iou_thresholds):
            matched_gt = np.zeros(n_gt, dtype=bool)
            tp = np.zeros(n_pred, dtype=np.float32)
            for p_idx in range(n_pred):
                row = iou_sorted[p_idx]
                best_g = -1
                best_iou = float(thr) - 1e-9
                for g_idx in range(n_gt):
                    if not matched_gt[g_idx] and float(row[g_idx]) >= best_iou:
                        best_iou = float(row[g_idx])
                        best_g = g_idx
                if best_g >= 0:
                    matched_gt[best_g] = True
                    tp[p_idx] = 1.0
            tps_by_thr[t_idx].append(tp)

    if not all_scores:
        return 0.0, 0.0

    cat_scores = np.concatenate(all_scores)
    global_order = np.argsort(-cat_scores, kind="stable")
    recall_grid = np.linspace(0.0, 1.0, 101, dtype=np.float32)

    aps: list[float] = []
    for t_idx in range(len(iou_thresholds)):
        tp = np.concatenate(tps_by_thr[t_idx])[global_order]
        fp = 1.0 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

        # Precision envelope (monotonically non-increasing from right to left)
        for i in range(precisions.shape[0] - 2, -1, -1):
            if precisions[i] < precisions[i + 1]:
                precisions[i] = precisions[i + 1]

        # 101-point COCO interpolation
        inds = np.searchsorted(recalls, recall_grid, side="left")
        interp = np.zeros_like(recall_grid)
        valid_i = inds < precisions.shape[0]
        interp[valid_i] = precisions[inds[valid_i]]
        aps.append(float(np.mean(interp)))

    return aps[0], float(np.mean(aps))


def evaluate_instance_segmentation(
    predictions: list[dict[str, NDArray[Any]]],
    ground_truths: list[dict[str, NDArray[Any]]],
) -> dict[str, float]:
    """Compute Box mAP50, Box mAP50-95, Mask mAP50, and Mask mAP50-95.

    Each prediction dict has ``boxes`` ``(P, 4) xyxy``, ``masks`` ``(P, H, W) bool``,
    ``scores`` ``(P,)``, ``labels`` ``(P,)``.
    Each ground-truth dict has ``boxes`` ``(G, 4) xyxy``, ``masks`` ``(G, H, W) bool``,
    ``labels`` ``(G,)``.
    """
    iou_thresholds = np.linspace(0.50, 0.95, 10, dtype=np.float32)

    all_classes: set[int] = set()
    for gt in ground_truths:
        all_classes.update(int(c) for c in np.unique(gt["labels"]))
    if not all_classes:
        return {"box_map50": 0.0, "box_map50_95": 0.0, "mask_map50": 0.0, "mask_map50_95": 0.0}

    b50_list, b95_list, m50_list, m95_list = [], [], [], []
    for cls_id in sorted(all_classes):
        box_ious, mask_ious, cls_scores, cls_gts = [], [], [], []
        for pred, gt in zip(predictions, ground_truths):
            p_sel = pred["labels"] == cls_id
            g_sel = gt["labels"] == cls_id
            p_boxes = pred["boxes"][p_sel].astype(np.float32)
            p_masks = pred["masks"][p_sel].astype(bool)
            p_scores = pred["scores"][p_sel].astype(np.float32)
            g_boxes = gt["boxes"][g_sel].astype(np.float32)
            g_masks = gt["masks"][g_sel].astype(bool)

            box_ious.append(_box_iou_matrix(p_boxes, g_boxes))
            mask_ious.append(_mask_iou_matrix(p_masks, g_masks))
            cls_scores.append(p_scores)
            cls_gts.append(int(g_boxes.shape[0]))

        b50, b95 = _compute_coco_ap(box_ious, cls_scores, cls_gts, iou_thresholds)
        m50, m95 = _compute_coco_ap(mask_ious, cls_scores, cls_gts, iou_thresholds)
        b50_list.append(b50)
        b95_list.append(b95)
        m50_list.append(m50)
        m95_list.append(m95)

    return {
        "box_map50": float(np.mean(b50_list)),
        "box_map50_95": float(np.mean(b95_list)),
        "mask_map50": float(np.mean(m50_list)),
        "mask_map50_95": float(np.mean(m95_list)),
    }
