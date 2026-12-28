"""PromptDA (Apache 2.0) depth repair wrapper using Hugging Face transformers."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from bin_picking.config import DepthRepairConfig
from bin_picking.depth_repair.base import DepthRepairModel
from bin_picking.types import CameraIntrinsics, DepthRepairResult, RGBDFrame
from bin_picking.utils import resolve_torch_device

logger = logging.getLogger(__name__)

MODEL_ALIASES: dict[str, str] = {
    "vits": "depth-anything/prompt-depth-anything-vits-hf",
    "vitl": "depth-anything/prompt-depth-anything-vitl-hf",
}


def resolve_model_id(name_or_id: str) -> str:
    return MODEL_ALIASES.get(name_or_id.lower(), name_or_id)


def _masked_resize(
    depth: NDArray[np.float32], valid: NDArray[np.bool_], size_wh: tuple[int, int]
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Downsample depth averaging only valid pixels (voids never pull values toward 0)."""
    weight = valid.astype(np.float32)
    num = cv2.resize(depth * weight, size_wh, interpolation=cv2.INTER_AREA)
    den = cv2.resize(weight, size_wh, interpolation=cv2.INTER_AREA)
    out_valid = den > 1e-6
    out = np.zeros_like(num, dtype=np.float32)
    np.divide(num, den, out=out, where=out_valid)
    return out, out_valid


def fill_depth_holes(depth: NDArray[np.float32], valid: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Fill invalid pixels with a smooth pull-push interpolation of surrounding valid depth.

    Valid pixels are returned unchanged. Runs in O(N) via an image pyramid, so it
    handles arbitrarily large voids without iterative dilation.
    """
    if not np.any(valid):
        raise ValueError("Cannot fill depth holes: no valid pixels.")
    if np.all(valid):
        return depth.astype(np.float32, copy=True)

    levels: list[tuple[NDArray[np.float32], NDArray[np.bool_]]] = []
    d = np.where(valid, depth, 0.0).astype(np.float32)
    v = valid.astype(bool)
    while True:
        levels.append((d, v))
        h, w = d.shape
        if np.all(v) or (h == 1 and w == 1):
            break
        d, v = _masked_resize(d, v, (max(1, (w + 1) // 2), max(1, (h + 1) // 2)))

    filled = levels[-1][0]
    for d_lvl, v_lvl in reversed(levels[:-1]):
        h, w = d_lvl.shape
        up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
        filled = np.where(v_lvl, d_lvl, up).astype(np.float32)
    return filled


def prepare_prompt_depth(
    depth_m: NDArray[np.float32],
    min_depth_m: float,
    max_depth_m: float,
    long_side: Optional[int],
) -> tuple[Optional[NDArray[np.float32]], float]:
    """Turn sensor depth (meters, 0 = void) into a dense PromptDA prompt.

    PromptDA min/max-normalizes the prompt over *all* pixels and has no validity
    mask, so a 0 is read as a surface at 0 m. This function therefore:
      1. treats non-finite / too-close readings as voids,
      2. clips far readings to ``max_depth_m`` (far stays far, never becomes 0),
      3. downsamples with validity-aware averaging to the LiDAR-like prompt size,
      4. fills the remaining voids from surrounding valid depth.

    Returns ``(prompt_m, valid_ratio)``; ``prompt_m`` is None if no valid pixel exists.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d >= min_depth_m)
    valid_ratio = float(np.mean(valid)) if valid.size else 0.0
    if not np.any(valid):
        return None, 0.0

    d = np.where(valid, np.minimum(d, max_depth_m), 0.0).astype(np.float32)

    h, w = d.shape
    if long_side and max(h, w) > long_side:
        scale = long_side / float(max(h, w))
        size_wh = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        d, valid = _masked_resize(d, valid, size_wh)

    return fill_depth_holes(d, valid), valid_ratio


class PromptDADepthRepair(DepthRepairModel):
    """Windows-native PromptDA inference via Hugging Face transformers.

    Converts RealSense D435 depth (meters) to a dense, low-resolution 16-bit
    millimeter prompt for PromptDepthAnythingImageProcessor
    (prompt_scale_to_meter=0.001) and returns a full-resolution metric depth map
    in meters.
    """

    def __init__(self, config: Optional[DepthRepairConfig] = None) -> None:
        self.config = config or DepthRepairConfig()
        self.model_id = resolve_model_id(self.config.model_id)
        self.device = resolve_torch_device(
            self.config.device, component="PromptDA", log_selection=True
        )
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        logger.info("Loading PromptDA model '%s' on %s...", self.model_id, self.device)
        dtype = (
            torch.float16
            if (self.device == "cuda" and self.config.use_fp16_on_cuda)
            else torch.float32
        )
        if self.device == "cuda":
            # Input size is fixed per camera profile -> let cuDNN pick the fastest kernels
            torch.backends.cudnn.benchmark = True
        import transformers
        from packaging.version import Version

        # transformers >= 4.56 renamed `torch_dtype` to `dtype`
        dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = (
            AutoModelForDepthEstimation.from_pretrained(self.model_id, **{dtype_kw: dtype})
            .to(self.device)
            .eval()
        )
        logger.info("PromptDA ready on %s.", self.device)

    def warmup(self, image_hw: tuple[int, int] = (480, 640)) -> None:
        """Load weights AND run one dummy inference (CUDA context, cuDNN autotune)."""
        self.load()
        h, w = image_hw
        t0 = time.perf_counter()
        # Non-constant prompt: PromptDA divides by (max - min) of the prompt
        dummy_depth = np.tile(np.linspace(0.5, 1.5, w, dtype=np.float32), (h, 1))
        dummy = RGBDFrame(
            rgb=np.zeros((h, w, 3), dtype=np.uint8),
            raw_depth_m=dummy_depth,
            filtered_depth_m=dummy_depth,
            intrinsics=CameraIntrinsics(
                width=w, height=h, fx=float(w), fy=float(w), cx=w / 2.0, cy=h / 2.0
            ),
            timestamp_s=0.0,
            source="warmup",
        )
        self.repair(dummy)
        logger.info("PromptDA warmup inference done (%dx%d) in %.0f ms.", w, h,
                    (time.perf_counter() - t0) * 1000.0)

    def repair(self, frame: RGBDFrame) -> DepthRepairResult:
        if self._model is None or self._processor is None:
            self.load()

        t_total = time.perf_counter()
        rgb_pil = Image.fromarray(frame.rgb, mode="RGB")

        # Choose filtered depth (denoised) or raw aligned depth as prompt
        source_m = frame.filtered_depth_m if self.config.use_filtered_prompt else frame.raw_depth_m
        prompt_m, prompt_valid_ratio = prepare_prompt_depth(
            source_m,
            min_depth_m=self.config.min_depth_m,
            max_depth_m=self.config.max_depth_m,
            long_side=self.config.prompt_long_side,
        )

        is_metric = prompt_m is not None and prompt_valid_ratio >= self.config.min_prompt_valid_ratio
        prompt_pil: Optional[Image.Image] = None
        if is_metric and prompt_m is not None:
            # Encode in uint16 millimeters (matches ARKit / HF default prompt_scale_to_meter=0.001).
            # The prompt is dense here, so no pixel is 0 (= "0 m") anymore.
            prompt_mm = np.clip(np.round(prompt_m * 1000.0), 1, 65535).astype(np.uint16)
            if prompt_mm.max() == prompt_mm.min():
                # PromptDA normalizes by (max - min); avoid 0/0 on a perfectly flat prompt
                v0 = int(prompt_mm.flat[0])
                prompt_mm.flat[0] = v0 + 1 if v0 < 65535 else v0 - 1
            prompt_pil = Image.fromarray(prompt_mm)
        else:
            logger.warning(
                "Prompt depth has only %.2f%% valid pixels (< %.2f%%); running PromptDA in "
                "monocular mode. Output is RELATIVE depth, not meters.",
                prompt_valid_ratio * 100.0,
                self.config.min_prompt_valid_ratio * 100.0,
            )

        inputs = self._processor(
            images=rgb_pil,
            prompt_depth=prompt_pil,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device=self.device, dtype=self._model.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            outputs = self._model(**inputs)

        if self.device == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        h, w = frame.rgb.shape[:2]
        post_processed = self._processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(h, w)],
        )
        repaired_depth_m = (
            post_processed[0]["predicted_depth"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        # The head can extrapolate slightly below 0 at borders; non-positive depth is
        # physically impossible -> mark as void (0), matching the sensor convention.
        repaired_depth_m[~(repaired_depth_m > 0.0)] = 0.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return DepthRepairResult(
            repaired_depth_m=repaired_depth_m,
            model_id=self.model_id,
            device=self.device,
            inference_ms=inference_ms,
            total_ms=total_ms,
            is_metric=is_metric,
            prompt_valid_ratio=prompt_valid_ratio,
        )
