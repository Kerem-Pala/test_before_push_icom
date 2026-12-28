"""Apache 2.0 SAM 2 interactive & automatic carton auto-labeler (via Hugging Face transformers).

Uses ``transformers.Sam2Model`` + ``Sam2Processor`` (e.g. ``facebook/sam2.1-hiera-small`` or
``facebook/sam2.1-hiera-tiny``, Apache 2.0) so no custom Windows C++/CUDA compilation is needed.
Caches image embeddings once per frame so interactive click refinement runs in milliseconds.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from bin_picking.data.coco_rgbd import mask_to_coco_polygons, save_coco_dataset
from bin_picking.stages.mask_postprocess import mask_iou_nms as _mask_iou_nms
from bin_picking.types import CameraIntrinsics
from bin_picking.utils import resolve_torch_device

logger = logging.getLogger(__name__)

SAM2_ALIASES: dict[str, str] = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}


class SAM2BoxLabeler:
    """Fast Apache 2.0 SAM 2 labeler with per-frame image-embedding caching."""

    def __init__(
        self,
        model_id: str = "small",
        device: str = "auto",
    ) -> None:
        self.model_id = SAM2_ALIASES.get(model_id.lower(), model_id)
        self.device = resolve_torch_device(device, component="SAM2")
        self._model: Any = None
        self._processor: Any = None
        self._cached_embeddings: Any = None
        self._cached_original_sizes: Any = None
        self._cached_hw: tuple[int, int] = (0, 0)

    def load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        logger.info("Loading SAM 2 '%s' on %s...", self.model_id, self.device)
        self._processor = Sam2Processor.from_pretrained(self.model_id)
        self._model = Sam2Model.from_pretrained(self.model_id).to(self.device).eval()
        logger.info("SAM 2 ready on %s.", self.device)

    def set_image(self, rgb: NDArray[np.uint8]) -> None:
        """Encode one RGB frame once and cache embeddings for instant point/box prompts."""
        self.load()
        pil = Image.fromarray(rgb, mode="RGB")
        inputs = self._processor(images=pil, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            self._cached_embeddings = self._model.get_image_embeddings(pixel_values)
        self._cached_original_sizes = inputs["original_sizes"]
        self._cached_hw = (rgb.shape[0], rgb.shape[1])

    def predict_from_points(
        self,
        points_xy: list[tuple[float, float]],
        point_labels: list[int],
        multimask_output: bool = True,
        mask_index: Optional[int] = None,
    ) -> tuple[NDArray[np.bool_], float]:
        """Predict a binary mask ``(H, W)`` for the cached image from click prompts.

        ``point_labels`` uses ``1`` for foreground (on the box) and ``0`` for background.
        Pass ``mask_index`` (0=part, 1=medium, 2=whole) to override highest-IoU selection.
        Returns ``(best_mask_bool, best_iou_score)``.
        """
        if self._cached_embeddings is None:
            raise RuntimeError("Call set_image(rgb) before predict_from_points().")
        if not points_xy:
            return np.zeros(self._cached_hw, dtype=bool), 0.0

        # Shape required by Sam2Processor: [batch=1, num_objects=1, num_points, 2]
        pts = [[[[float(x), float(y)] for x, y in points_xy]]]
        lbls = [[[int(v) for v in point_labels]]]

        prompt_inputs = self._processor(
            input_points=pts,
            input_labels=lbls,
            original_sizes=self._cached_original_sizes,
            return_tensors="pt",
        )
        input_points = prompt_inputs["input_points"].to(self.device)
        input_labels = prompt_inputs["input_labels"].to(self.device)

        with torch.inference_mode():
            outputs = self._model(
                image_embeddings=self._cached_embeddings,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=multimask_output,
            )

        masks_list = self._processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            self._cached_original_sizes,
            binarize=True,
        )
        # masks_list[0] has shape (num_objects=1, num_masks, H, W)
        cand_masks = masks_list[0][0].numpy().astype(bool)
        iou_scores = outputs.iou_scores.detach().float().cpu().numpy().reshape(-1)
        if mask_index is not None and 0 <= mask_index < cand_masks.shape[0]:
            best_idx = mask_index
        else:
            best_idx = int(np.argmax(iou_scores))
        return cand_masks[best_idx], float(iou_scores[best_idx])

    def predict_from_box(
        self,
        box_xyxy: tuple[float, float, float, float],
        multimask_output: bool = False,
    ) -> tuple[NDArray[np.bool_], float]:
        """Predict/refine a binary mask from an ``(x0, y0, x1, y1)`` bounding box."""
        if self._cached_embeddings is None:
            raise RuntimeError("Call set_image(rgb) before predict_from_box().")

        boxes = [[[float(c) for c in box_xyxy]]]
        prompt_inputs = self._processor(
            input_boxes=boxes,
            original_sizes=self._cached_original_sizes,
            return_tensors="pt",
        )
        input_boxes = prompt_inputs["input_boxes"].to(self.device)

        with torch.inference_mode():
            outputs = self._model(
                image_embeddings=self._cached_embeddings,
                input_boxes=input_boxes,
                multimask_output=multimask_output,
            )

        masks_list = self._processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            self._cached_original_sizes,
            binarize=True,
        )
        cand_masks = masks_list[0][0].numpy().astype(bool)
        iou_scores = outputs.iou_scores.detach().float().cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(iou_scores))
        return cand_masks[best_idx], float(iou_scores[best_idx])

    def auto_propose_masks(
        self,
        rgb: NDArray[np.uint8],
        grid_points_per_side: int = 6,
        min_iou: float = 0.78,
        min_area_frac: float = 0.008,
        max_area_frac: float = 0.45,
        nms_iou: float = 0.65,
    ) -> list[NDArray[np.bool_]]:
        """Generate deduplicated candidate carton masks using a uniform point grid."""
        self.set_image(rgb)
        h, w = rgb.shape[:2]
        total_px = float(h * w)
        min_px = int(total_px * min_area_frac)
        max_px = int(total_px * max_area_frac)

        xs = np.linspace(w * 0.08, w * 0.92, max(2, grid_points_per_side))
        ys = np.linspace(h * 0.08, h * 0.92, max(2, grid_points_per_side))

        masks: list[NDArray[np.bool_]] = []
        scores: list[float] = []
        for y in ys:
            for x in xs:
                mask, iou = self.predict_from_points([(float(x), float(y))], [1], multimask_output=True)
                area = int(np.count_nonzero(mask))
                if iou >= min_iou and min_px <= area <= max_px:
                    masks.append(mask)
                    scores.append(iou)

        if not masks:
            return []
        masks_arr = np.stack(masks, axis=0)
        scores_arr = np.asarray(scores, dtype=np.float32)
        keep = _mask_iou_nms(masks_arr, scores_arr, iou_threshold=nms_iou)
        return [masks_arr[i] for i in keep]

    def interactive_label_frame(
        self,
        rgb: NDArray[np.uint8],
        initial_masks: Optional[list[NDArray[np.bool_]]] = None,
        window_name: str = "SAM 2 Carton Labeler | L-Click:+ R-Click:- Enter:Add A:Auto Z:Undo S:Save Q:Quit",
    ) -> tuple[list[NDArray[np.bool_]], bool]:
        """Interactive OpenCV click-to-segment labeling UI for fast site onboarding.

        Returns ``(accepted_masks, user_quit)``.
        """
        self.set_image(rgb)
        base_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        accepted: list[NDArray[np.bool_]] = [m.copy() for m in (initial_masks or [])]
        cur_points: list[tuple[float, float]] = []
        cur_labels: list[int] = []
        cur_mask: Optional[NDArray[np.bool_]] = None
        cur_iou: float = 0.0
        granularity_idx: Optional[int] = None  # None=auto, 0=part, 1=medium, 2=whole

        def _refresh() -> None:
            nonlocal cur_mask, cur_iou
            if cur_points:
                cur_mask, cur_iou = self.predict_from_points(
                    cur_points, cur_labels, mask_index=granularity_idx
                )

        def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                cur_points.append((float(x), float(y)))
                cur_labels.append(1)
                _refresh()
            elif event == cv2.EVENT_RBUTTONDOWN:
                cur_points.append((float(x), float(y)))
                cur_labels.append(0)
                _refresh()

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, _on_mouse)

        user_quit = False
        try:
            while True:
                vis = base_bgr.copy()
                # Draw accepted masks in green
                for idx, m in enumerate(accepted, start=1):
                    vis[m] = (0.55 * vis[m] + 0.45 * np.array([40, 210, 80])).astype(np.uint8)
                    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, cnts, -1, (0, 255, 100), 2)
                    ys, xs = np.nonzero(m)
                    if ys.size > 0:
                        cv2.putText(
                            vis,
                            f"#{idx}",
                            (int(xs.mean()), int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                # Draw active preview mask in cyan
                if cur_mask is not None and np.any(cur_mask):
                    vis[cur_mask] = (
                        0.45 * vis[cur_mask] + 0.55 * np.array([255, 220, 40])
                    ).astype(np.uint8)
                for (px, py), lbl in zip(cur_points, cur_labels):
                    col = (0, 255, 0) if lbl == 1 else (0, 0, 255)
                    cv2.circle(vis, (int(px), int(py)), 6, col, -1)
                    cv2.circle(vis, (int(px), int(py)), 7, (255, 255, 255), 1)

                status = (
                    f"Accepted: {len(accepted)} | IoU: {cur_iou:.2f} | "
                    "[Enter]=Add [M]=Size [A]=Auto [C]=Clear [Z]=Undo [S]=Save [Q]=Quit"
                )
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (18, 28, 36), -1)
                cv2.putText(vis, status, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.imshow(window_name, vis)
                key = cv2.waitKey(30) & 0xFF
                if key in (13, 32):  # Enter or Space: accept preview mask
                    if cur_mask is not None and np.any(cur_mask):
                        accepted.append(cur_mask.copy())
                        cur_points.clear()
                        cur_labels.clear()
                        cur_mask = None
                        cur_iou = 0.0
                        granularity_idx = None
                elif key in (ord("m"), ord("M")):
                    # Cycle auto -> 0 (part) -> 1 (medium) -> 2 (whole) -> auto
                    granularity_idx = 0 if granularity_idx is None else (None if granularity_idx == 2 else granularity_idx + 1)
                    _refresh()
                elif key in (ord("c"), ord("C")):
                    cur_points.clear()
                    cur_labels.clear()
                    cur_mask = None
                    cur_iou = 0.0
                elif key in (ord("z"), ord("Z")):
                    if accepted:
                        accepted.pop()
                elif key in (ord("a"), ord("A")):
                    accepted = self.auto_propose_masks(rgb)
                elif key in (ord("s"), ord("S")):
                    if cur_mask is not None and np.any(cur_mask):
                        accepted.append(cur_mask.copy())
                    break
                elif key in (ord("q"), ord("Q"), 27):
                    user_quit = True
                    break
        finally:
            cv2.destroyWindow(window_name)

        return accepted, user_quit


def export_labeled_frames_to_coco(
    output_dir: str | Path,
    labeled_frames: list[tuple[NDArray[np.uint8], Optional[NDArray[np.float32]], CameraIntrinsics, list[NDArray[np.bool_]]]],
    val_fraction: float = 0.2,
) -> Path:
    """Save labeled ``(rgb, depth_m, intrinsics, masks)`` records into train/val COCO RGB-D layout."""
    out_root = Path(output_dir)
    n = len(labeled_frames)
    if n == 0:
        raise ValueError("No labeled frames to export.")

    n_val = max(1, int(round(n * val_fraction))) if n >= 4 else 0
    if n_val > 0:
        # Evenly interleaved val selection so early/late lighting & empty-pallet frames appear in BOTH splits
        val_indices = {int(round((i + 0.5) * n / n_val)) % n for i in range(n_val)}
        train_recs = [r for i, r in enumerate(labeled_frames) if i not in val_indices]
        val_recs = [r for i, r in enumerate(labeled_frames) if i in val_indices]
        splits = [("train", train_recs), ("val", val_recs)]
    else:
        splits = [("train", labeled_frames)]

    for split_name, records in splits:
        split_dir = out_root / split_name
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "depth").mkdir(parents=True, exist_ok=True)
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1

        for idx, (rgb, depth_m, intr, masks) in enumerate(records, start=1):
            stem = f"{idx - 1:06d}"
            rgb_rel = f"images/{stem}.png"
            cv2.imwrite(str(split_dir / rgb_rel), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            img_entry: dict[str, Any] = {
                "id": idx,
                "file_name": rgb_rel,
                "width": intr.width,
                "height": intr.height,
                "intrinsics": asdict(intr),
            }
            if depth_m is not None:
                dep_rel = f"depth/{stem}.png"
                dep_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
                cv2.imwrite(str(split_dir / dep_rel), dep_mm)
                img_entry["depth_file"] = dep_rel
                img_entry["depth_scale"] = 0.001

            images.append(img_entry)
            for m in masks:
                polys, bbox_xywh, area = mask_to_coco_polygons(m)
                if not polys:
                    continue
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": 1,
                        "segmentation": polys,
                        "bbox": bbox_xywh,
                        "area": area,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        save_coco_dataset(split_dir / "_annotations.coco.json", images, annotations)
        logger.info("Exported %s split: %d images, %d masks -> %s", split_name, len(images), len(annotations), split_dir)

    return out_root
