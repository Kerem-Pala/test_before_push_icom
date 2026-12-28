"""Phase 2A: Apache 2.0 RF-DETR-Seg with distance-invariant RGB-D / Geometry fusion.

Builds directly on Roboflow's Apache 2.0 ``rfdetr`` package (``RFDETRSegNano``,
``RFDETRSegSmall``, ``RFDETRSegMedium``, ``RFDETRSegLarge`` — DINOv2 backbone):
- Expands the DINOv2 patch-embedding convolution from 3 channels (RGB) to 4 channels
  (RGB + local relative depth) or 7 channels (RGB + local relative depth + 3D normals)
  with zero-initialized geometric weights so epoch 0 preserves 100% of pretrained DINOv2
  representations.
- Shared model builder ``build_rfdetr_rgbd_model()`` is used identically by both live
  inference (``RFDETRRGBDSegmenter``) and training (``train_rfdetr_rgbd.py``).
- Self-contained checkpoints record variant, resolution, channel count, and geometry mode
  so training on an RTX A4000 and deploying on an RTX 3060 never suffer config skew.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from bin_picking.config import SegmentationConfig
from bin_picking.stages.mask_postprocess import (
    build_tta_batch,
    finalize_carton_instance_mask,
    fuse_tta_predictions,
    mask_iou_nms as _mask_iou_nms,
)
from bin_picking.stages.rgbd_geometry import (
    build_rgbd_tensor,
    channels_for_geometry_mode,
)
from bin_picking.stages.segmentation import ClassAgnosticSegmenter
from bin_picking.types import DepthRepairResult, RGBDFrame, SegmentationResult
from bin_picking.utils import (
    load_torch_checkpoint,
    preferred_amp_dtype,
    resolve_torch_device,
    select_metric_depth,
    strip_module_prefix,
)

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT = "bin_picking_rfdetr_rgbd_v1"

VARIANT_NAMES = ("nano", "small", "medium", "large")


def _get_variant_class(variant: str) -> Any:
    try:
        from rfdetr import (
            RFDETRSegLarge,
            RFDETRSegMedium,
            RFDETRSegNano,
            RFDETRSegSmall,
        )
    except ImportError as exc:
        raise ImportError(
            "rfdetr is not installed. Install core dependencies with: "
            "pip install -r requirements.txt"
        ) from exc

    mapping = {
        "nano": RFDETRSegNano,
        "small": RFDETRSegSmall,
        "medium": RFDETRSegMedium,
        "large": RFDETRSegLarge,
    }
    key = variant.lower()
    if key not in mapping:
        raise ValueError(f"Unknown RF-DETR-Seg variant {variant!r}; expected one of {VARIANT_NAMES}.")
    return mapping[key]


def adapt_patch_embeddings_zero_init(nn_model: nn.Module, in_channels: int) -> None:
    """Expand DINOv2 patch_embeddings.projection from 3 -> ``in_channels`` with zero-init extra weights.

    Unlike naive channel tiling, keeping ``weight[:, :3]`` untouched and setting
    ``weight[:, 3:] = 0`` guarantees identical pretrained DINOv2 activations at epoch 0
    (and whenever depth is dropped out on RGB-only datasets) while allowing gradients to
    learn geometric boundary/height/normal filters smoothly.
    """
    if in_channels < 3:
        raise ValueError(f"in_channels must be >= 3, got {in_channels}.")

    backbone = nn_model.backbone[0]  # type: ignore[index]
    dino = backbone.encoder
    patch_embeddings = dino.encoder.embeddings.patch_embeddings
    old_proj: nn.Conv2d = patch_embeddings.projection
    if old_proj.in_channels == in_channels:
        patch_embeddings.num_channels = in_channels
        if hasattr(dino.encoder, "config"):
            dino.encoder.config.num_channels = in_channels
        return

    new_proj = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        dilation=old_proj.dilation,
        groups=old_proj.groups,
        bias=(old_proj.bias is not None),
        device=old_proj.weight.device,
        dtype=old_proj.weight.dtype,
    )
    with torch.no_grad():
        new_proj.weight.zero_()
        copy_c = min(old_proj.in_channels, in_channels)
        new_proj.weight[:, :copy_c].copy_(old_proj.weight[:, :copy_c])
        if old_proj.bias is not None and new_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)

    new_proj.weight.requires_grad = old_proj.weight.requires_grad
    if new_proj.bias is not None and old_proj.bias is not None:
        new_proj.bias.requires_grad = old_proj.bias.requires_grad

    patch_embeddings.projection = new_proj
    patch_embeddings.num_channels = in_channels
    if hasattr(dino.encoder, "config"):
        dino.encoder.config.num_channels = in_channels


def _validate_resolution(resolution: int, model_config: Any) -> int:
    divisor = int(model_config.patch_size) * int(model_config.num_windows)
    if resolution <= 0 or resolution % divisor != 0:
        raise ValueError(
            f"resolution={resolution} must be a positive multiple of "
            f"patch_size * num_windows = {model_config.patch_size} * {model_config.num_windows} = {divisor}."
        )
    return resolution


def build_rfdetr_rgbd_model(
    variant: str = "small",
    geometry_mode: Optional[str] = "rgbd_rel",
    num_classes: int = 1,
    resolution: Optional[int] = None,
    device: str = "cpu",
    checkpoint_path: Optional[str | Path] = None,
    load_coco_pretrain: bool = True,
    rel_depth_clip_m: float = 0.15,
) -> tuple[nn.Module, Any, Any, dict[str, Any]]:
    """Build an Apache 2.0 RF-DETR-Seg ``LWDETR`` model + ``PostProcess`` for RGB or RGB-D.

    Single builder shared by training and inference.
    - If ``checkpoint_path`` points to a saved ``bin_picking_rfdetr_rgbd_v1`` checkpoint,
      architecture metadata (variant, geometry_mode, resolution, num_classes) is restored
      automatically from the checkpoint unless overridden intentionally (with clean stem
      expansion supported when loading a 3-ch Stage 1 checkpoint into a 4/7-ch Stage 2 run!).
    - Otherwise builds from official Apache 2.0 COCO pretrained RF-DETR-Seg weights (or
      randomly initialized if ``load_coco_pretrain=False``).

    Returns ``(lwdetr_model, postprocess, model_config, meta)``.
    """
    ckpt: Optional[dict[str, Any]] = None
    ckpt_meta: dict[str, Any] = {}
    if checkpoint_path is not None:
        raw = load_torch_checkpoint(checkpoint_path, device="cpu")
        if isinstance(raw, dict) and "model" in raw:
            ckpt = raw
            ckpt_meta = dict(raw.get("meta", {}))
        else:
            ckpt = {"model": raw}

    # Inherit variant / geometry_mode / resolution / num_classes from checkpoint metadata when present
    eff_variant = str(ckpt_meta.get("variant", variant))
    eff_geometry_mode = str(geometry_mode if geometry_mode is not None else ckpt_meta.get("geometry_mode", "rgbd_rel"))
    eff_num_classes = int(ckpt_meta.get("num_classes", num_classes))
    eff_rel_clip = float(ckpt_meta.get("rel_depth_clip_m", rel_depth_clip_m))
    target_channels = channels_for_geometry_mode(eff_geometry_mode)

    variant_cls = _get_variant_class(eff_variant)
    init_kwargs: dict[str, Any] = {"device": "cpu"}
    if resolution is not None:
        init_kwargs["resolution"] = int(resolution)
    elif "resolution" in ckpt_meta:
        init_kwargs["resolution"] = int(ckpt_meta["resolution"])

    # When loading our own full checkpoint, skip downloading COCO weights unnecessarily
    if ckpt is not None or not load_coco_pretrain:
        init_kwargs["pretrain_weights"] = None

    if ckpt is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wrapper = variant_cls(**init_kwargs)
    else:
        wrapper = variant_cls(**init_kwargs)
    model_config = wrapper.model_config
    eff_resolution = _validate_resolution(int(model_config.resolution), model_config)
    lwdetr: nn.Module = wrapper.model.model
    postprocess = wrapper.model.postprocess

    # Resize classification head to (eff_num_classes + 1) when fine-tuning or loading custom ckpt
    target_head_rows = eff_num_classes + 1
    current_head_rows = int(lwdetr.class_embed.out_features)  # type: ignore[attr-defined]
    if current_head_rows != target_head_rows:
        if ckpt is None and load_coco_pretrain and current_head_rows > target_head_rows:
            # Row 0 of COCO-pretrained RF-DETR is unused background; rows 1..N are foreground
            # object detectors. Initializing new foreground rows from the normalized mean of COCO
            # foreground rows preserves pretrained class-agnostic objectness for two-stage proposals,
            # and setting a single-class foreground prior bias (~0.10 for 1 class instead of 0.01
            # meant for 90 rare COCO classes) prevents slow IA-BCE warm-start!
            fg_prior = min(0.10, 0.5 / max(1, eff_num_classes))
            fg_bias_val = -float(np.log((1.0 - fg_prior) / fg_prior))

            def _collapse_coco_linear(lin: nn.Linear) -> None:
                fg_rows = lin.weight.detach()[1:]
                fg_mean = fg_rows.mean(dim=0, keepdim=True)
                # Preserve typical row norm so averaging 90 classes doesn't shrink logits by ~10x
                target_norm = fg_rows.norm(dim=1).mean()
                mean_norm = fg_mean.norm().clamp_min(1e-6)
                fg_w = fg_mean * (target_norm / mean_norm) * 0.5
                bg_w = lin.weight.detach()[0:1]
                bg_b = lin.bias.detach()[0:1] if lin.bias is not None else None
                with torch.no_grad():
                    lin.weight[:eff_num_classes].copy_(fg_w.expand(eff_num_classes, -1))
                    lin.weight[eff_num_classes].copy_(bg_w[0])
                    if lin.bias is not None and bg_b is not None:
                        lin.bias[:eff_num_classes].fill_(fg_bias_val)
                        lin.bias[eff_num_classes].copy_(bg_b[0])

            _collapse_coco_linear(lwdetr.class_embed)  # type: ignore[arg-type]
            if getattr(lwdetr, "two_stage", False) and lwdetr.transformer.enc_out_class_embed is not None:  # type: ignore[attr-defined]
                for enc_cls in lwdetr.transformer.enc_out_class_embed:  # type: ignore[attr-defined]
                    _collapse_coco_linear(enc_cls)
        lwdetr.reinitialize_detection_head(target_head_rows)  # type: ignore[attr-defined]

    if ckpt is not None:
        state = strip_module_prefix(ckpt["model"])
        # Detect checkpoint input channels from stem weight so Stage-1 (3-ch) -> Stage-2 (4/7-ch)
        # transfer works seamlessly!
        stem_key = next((k for k in state if k.endswith("patch_embeddings.projection.weight")), None)
        ckpt_channels = int(state[stem_key].shape[1]) if stem_key is not None else 3

        if ckpt_channels == target_channels:
            adapt_patch_embeddings_zero_init(lwdetr, target_channels)
            lwdetr.load_state_dict(state, strict=True)
        elif ckpt_channels == 3 and target_channels > 3:
            # Stage 1 RGB checkpoint -> expand to Stage 2 RGB-D with zero-init extra channels
            lwdetr.load_state_dict(state, strict=True)
            adapt_patch_embeddings_zero_init(lwdetr, target_channels)
            logger.info(
                "Loaded 3-channel checkpoint '%s' and zero-init expanded stem to %d channels (%s).",
                checkpoint_path,
                target_channels,
                eff_geometry_mode,
            )
        else:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' has {ckpt_channels} input channels, incompatible "
                f"with requested geometry_mode='{eff_geometry_mode}' ({target_channels} channels)."
            )
    else:
        adapt_patch_embeddings_zero_init(lwdetr, target_channels)

    # Update model_config.num_classes so build_criterion_from_config matches the resized head
    model_config = model_config.model_copy(
        update={"num_classes": eff_num_classes, "resolution": eff_resolution}
    )

    lwdetr = lwdetr.to(device)
    meta = {
        "format": CHECKPOINT_FORMAT,
        "variant": eff_variant,
        "geometry_mode": eff_geometry_mode,
        "in_channels": target_channels,
        "resolution": eff_resolution,
        "num_classes": eff_num_classes,
        "class_names": ckpt_meta.get("class_names", ["carton"] if eff_num_classes == 1 else []),
        "rel_depth_clip_m": eff_rel_clip,
    }
    return lwdetr, postprocess, model_config, meta


def save_rfdetr_rgbd_checkpoint(
    path: str | Path,
    model: nn.Module,
    meta: dict[str, Any],
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Save a self-contained RF-DETR-RGBD checkpoint (atomic write)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": dict(meta),
    }
    if extra:
        payload.update(extra)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return out_path


# Backward-compatible alias for any callers importing _fuse_tta_predictions directly
_fuse_tta_predictions = fuse_tta_predictions


class RFDETRRGBDSegmenter(ClassAgnosticSegmenter):
    """Phase 2A carton instance segmenter powered by Apache 2.0 RF-DETR-Seg + RGB-D fusion."""

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self.config = config or SegmentationConfig()
        self.device = resolve_torch_device(self.config.device, component="RF-DETR-RGBD")
        self._model: Optional[nn.Module] = None
        self._postprocess: Any = None
        self._meta: dict[str, Any] = {}
        self._amp_dtype = preferred_amp_dtype(self.device) if self.config.use_amp_on_cuda else None
        self._is_coco_zero_shot: bool = False
        self._background_depth_m: Optional[NDArray[np.float32]] = None

    def set_background_depth(self, depth_m: Optional[NDArray[np.float32]]) -> None:
        """Register an empty-pallet / empty-conveyor reference depth map in meters."""
        self._background_depth_m = depth_m.astype(np.float32, copy=True) if depth_m is not None else None

    def load(self) -> None:
        if self._model is not None:
            return

        if self.config.background_depth_path and self._background_depth_m is None:
            bg_p = Path(self.config.background_depth_path)
            raw_bg = cv2.imread(str(bg_p), cv2.IMREAD_UNCHANGED)
            if raw_bg is None:
                raise FileNotFoundError(f"Failed to read background_depth_path: '{bg_p}'")
            self._background_depth_m = raw_bg.astype(np.float32) * np.float32(0.001)
            logger.info("Loaded empty-pallet reference depth map '%s' (%dx%d).", bg_p, raw_bg.shape[1], raw_bg.shape[0])

        ckpt_path = self.config.rfdetr_checkpoint
        if ckpt_path is not None:
            geom_mode: Optional[str] = None  # Auto-inherit geometry_mode/variant/classes from checkpoint
            num_classes = 1
            self._is_coco_zero_shot = False
        else:
            # Zero-shot COCO fallback (3-ch RGB only — warn user clearly to train for >99% boxes!)
            geom_mode = "rgb"
            num_classes = 90
            self._is_coco_zero_shot = True
            logger.warning(
                "No fine-tuned rfdetr_checkpoint supplied; loading COCO-pretrained RFDETRSeg-%s "
                "(3-ch RGB). Train on stacked boxes with train_rfdetr_rgbd.py for >99%% carton accuracy.",
                self.config.rfdetr_variant,
            )

        if self.device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True

        model, postprocess, _, meta = build_rfdetr_rgbd_model(
            variant=self.config.rfdetr_variant,
            geometry_mode=geom_mode,
            num_classes=num_classes,
            resolution=self.config.rfdetr_resolution,
            device=self.device,
            checkpoint_path=ckpt_path,
            load_coco_pretrain=(ckpt_path is None),
            rel_depth_clip_m=self.config.rel_depth_clip_m,
        )
        self._model = model.eval()
        self._postprocess = postprocess
        self._meta = meta
        logger.info(
            "RF-DETR-Seg (%s, %s, %dch @ %dpx) ready on %s (amp=%s).",
            meta["variant"],
            meta["geometry_mode"],
            meta["in_channels"],
            meta["resolution"],
            self.device,
            self._amp_dtype,
        )

    def warmup(self, image_hw: tuple[int, int] = (480, 640)) -> None:
        self.load()
        assert self._model is not None
        res = int(self._meta["resolution"])
        in_ch = int(self._meta["in_channels"])
        bs = max(1, int(self.config.tta_views))
        t0 = time.perf_counter()
        dummy = torch.zeros((bs, in_ch, res, res), dtype=torch.float32, device=self.device)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
            if self._amp_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            self._model(dummy)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        logger.info(
            "RF-DETR-RGBD warmup done (%dch %dx%d) in %.0f ms.",
            in_ch,
            res,
            res,
            (time.perf_counter() - t0) * 1000.0,
        )

    def segment(self, frame: RGBDFrame, depth: DepthRepairResult) -> SegmentationResult:
        self.load()
        assert self._model is not None and self._postprocess is not None

        t_total = time.perf_counter()
        orig_h, orig_w = frame.rgb.shape[:2]
        res = int(self._meta["resolution"])
        geom_mode = str(self._meta["geometry_mode"])
        rel_clip = float(self._meta.get("rel_depth_clip_m", self.config.rel_depth_clip_m))

        depth_src = select_metric_depth(
            frame,
            depth,
            use_repaired=self.config.use_repaired_depth,
            warn_on_fallback=True,
            caller="RF-DETR-RGBD",
        )
        tensor_chw = build_rgbd_tensor(
            rgb=frame.rgb,
            depth_m=depth_src if geom_mode != "rgb" else None,
            intrinsics=frame.intrinsics,
            target_hw=(res, res),
            mode=geom_mode,
            rel_depth_clip_m=rel_clip,
        ).unsqueeze(0).to(self.device)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t_inf = time.perf_counter()

        tta_n = int(self.config.tta_views)
        batch_in, flip_specs = build_tta_batch(tensor_chw, tta_n)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
            if self._amp_dtype is not None
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            outputs = self._model(batch_in)
        target_sizes = torch.tensor(
            [[orig_h, orig_w]] * len(flip_specs), dtype=torch.long, device=self.device
        )
        view_thr = (
            max(0.15, self.config.score_threshold * 0.80)
            if tta_n == 4
            else self.config.score_threshold
        )
        res_list = self._postprocess(outputs, target_sizes, score_threshold=view_thr)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_inf) * 1000.0

        view_masks_all: list[NDArray[np.bool_]] = []
        view_scores_all: list[NDArray[np.float32]] = []
        for res_dict, (is_hf, is_vf) in zip(res_list, flip_specs):
            v_scores = res_dict["scores"].detach().float().cpu().numpy()
            v_labels = res_dict["labels"].detach().cpu().numpy()
            v_masks = res_dict["masks"].detach().cpu().numpy()
            if v_masks.ndim == 4:
                v_masks = v_masks[:, 0, :, :]
            if not self._is_coco_zero_shot:
                num_fg = int(self._meta.get("num_classes", 1))
                keep_cls = v_labels < num_fg
                v_scores = v_scores[keep_cls]
                v_masks = v_masks[keep_cls]
            if v_masks.shape[0] > 0:
                if is_vf:
                    v_masks = v_masks[:, ::-1, :]
                if is_hf:
                    v_masks = v_masks[:, :, ::-1]
            view_masks_all.append(np.ascontiguousarray(v_masks.astype(bool)))
            view_scores_all.append(v_scores.astype(np.float32))

        if tta_n == 1:
            masks, scores = view_masks_all[0], view_scores_all[0]
        else:
            min_votes = (
                int(self.config.tta_min_votes)
                if self.config.tta_min_votes is not None
                else (2 if tta_n == 4 else 1)
            )
            masks, scores = fuse_tta_predictions(
                view_masks_all, view_scores_all, iou_match_thresh=0.50, min_votes=min_votes
            )
            keep_thr = scores >= self.config.score_threshold
            masks, scores = masks[keep_thr], scores[keep_thr]

        instance_mask, num_instances = finalize_carton_instance_mask(
            masks,
            scores,
            depth_src,
            frame.intrinsics,
            self.config,
            background_depth_m=self._background_depth_m,
            apply_physics_filter=not self._is_coco_zero_shot,
        )

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return SegmentationResult(
            instance_mask=instance_mask,
            num_instances=num_instances,
            inference_ms=inference_ms,
            total_ms=total_ms,
            device=self.device,
            model_name=f"rfdetr_seg_{self._meta['variant']}_{geom_mode}",
        )
