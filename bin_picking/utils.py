"""Shared utilities used across Roadmap 1 stages (single source of truth, zero duplication)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from bin_picking.types import DepthRepairResult, RGBDFrame

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resolve_torch_device(device_spec: str, component: str = "", log_selection: bool = False) -> str:
    """Resolve ``'auto' | 'cuda' | 'cpu' | 'cuda:N'`` to an active PyTorch device string."""
    cuda_ok = torch.cuda.is_available()
    tag = f" for {component}" if component else ""
    if device_spec == "auto":
        if cuda_ok:
            if log_selection:
                logger.info(
                    "Using CUDA GPU%s: %s (torch %s, CUDA %s)",
                    tag,
                    torch.cuda.get_device_name(0),
                    torch.__version__,
                    torch.version.cuda,
                )
            return "cuda"
        if log_selection:
            logger.warning(
                "CUDA is not available%s (torch=%s, built_with_cuda=%s). Falling back to CPU.",
                tag,
                torch.__version__,
                torch.version.cuda,
            )
        return "cpu"
    if device_spec.startswith("cuda") and not cuda_ok:
        raise RuntimeError(
            f"CUDA GPU was explicitly requested{tag} ('{device_spec}'), but "
            f"torch.cuda.is_available() is False (torch={torch.__version__}, "
            f"built_with_cuda={torch.version.cuda}). Check 'nvidia-smi' and match your "
            f"PyTorch CUDA build to your NVIDIA driver."
        )
    return device_spec


def preferred_amp_dtype(device: str) -> Optional[torch.dtype]:
    """Return optimal autocast dtype for ``device`` (bf16 on Ampere+ sm_80, fp16 on older CUDA, None on CPU)."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def load_torch_checkpoint(path: str | Path, device: str = "cpu") -> Any:
    """Load a PyTorch checkpoint safely on PyTorch 2.6+ (tries weights_only=True first)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    try:
        return torch.load(p, map_location=device, weights_only=True)
    except Exception:
        return torch.load(p, map_location=device, weights_only=False)


def strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip leading ``module.`` prefix left by ``nn.DataParallel`` / DDP checkpoints."""
    if any(k.startswith("module.") for k in state_dict):
        return {k.removeprefix("module."): v for k, v in state_dict.items()}
    return state_dict


def valid_depth_mask(
    depth_m: NDArray[np.float32],
    min_valid_m: float,
    max_valid_m: float,
) -> NDArray[np.bool_]:
    """Return boolean mask of finite depth pixels strictly inside ``(min_valid_m, max_valid_m)``."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(depth_m) & (depth_m > min_valid_m) & (depth_m < max_valid_m)


def select_metric_depth(
    frame: RGBDFrame,
    depth: DepthRepairResult,
    use_repaired: bool = True,
    warn_on_fallback: bool = False,
    caller: str = "",
) -> NDArray[np.float32]:
    """Choose repaired metric depth when valid, otherwise fall back safely to filtered sensor depth."""
    if use_repaired and depth.is_metric:
        return depth.repaired_depth_m
    if use_repaired and not depth.is_metric and warn_on_fallback:
        who = f" into {caller}" if caller else ""
        logger.warning(
            "Repaired depth is NOT metric (monocular fallback); feeding filtered sensor depth%s.",
            who,
        )
    return frame.filtered_depth_m


def compute_base_T_cam(
    robot_pose_base_T_ee: Optional[NDArray[np.float64]],
    hand_eye_ee_T_cam: Optional[Sequence[Sequence[float]] | NDArray[np.float64]],
) -> Optional[NDArray[np.float64]]:
    """Compose ``base_T_cam = base_T_ee @ ee_T_cam`` when both transforms are provided."""
    if robot_pose_base_T_ee is None or hand_eye_ee_T_cam is None:
        return None
    ee_T_cam = np.asarray(hand_eye_ee_T_cam, dtype=np.float64)
    if ee_T_cam.shape != (4, 4):
        raise ValueError(f"hand_eye_ee_T_cam must be 4x4, got {ee_T_cam.shape}")
    base_T_ee = np.asarray(robot_pose_base_T_ee, dtype=np.float64)
    if base_T_ee.shape != (4, 4):
        raise ValueError(f"robot_pose_base_T_ee must be 4x4, got {base_T_ee.shape}")
    return base_T_ee @ ee_T_cam


def standardize_rgb_imagenet(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Convert uint8 RGB ``(H, W, 3)`` to ImageNet-normalized float32 ``(H, W, 3)``."""
    return (rgb.astype(np.float32) * np.float32(1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD


def remap_instance_mask(
    mask_hw: NDArray[np.int32],
    min_id: int = 1,
    min_pixels: int = 0,
) -> tuple[NDArray[np.int32], int]:
    """Remap arbitrary positive instance labels to contiguous ``1..N`` (``0`` = background)."""
    out = np.zeros_like(mask_hw, dtype=np.int32)
    next_id = 1
    for old_id in np.unique(mask_hw):
        if int(old_id) < min_id:
            continue
        m = mask_hw == old_id
        if min_pixels > 0 and int(np.count_nonzero(m)) < min_pixels:
            continue
        out[m] = next_id
        next_id += 1
    return out, next_id - 1


class _NoOpProgressBar:
    """Minimal fallback iterable when ``tqdm`` is unavailable."""

    def __init__(self, iterable: Any) -> None:
        self._iterable = iterable

    def __iter__(self) -> Any:
        return iter(self._iterable)

    def set_postfix(self, *args: Any, **kwargs: Any) -> None:
        pass

    def close(self) -> None:
        pass


def make_progress_bar(
    iterable: Any,
    desc: str = "",
    unit: str = "batch",
    leave: bool = False,
) -> Any:
    """Wrap an iterable in a live ``tqdm`` progress bar with graceful fallback."""
    try:
        from tqdm import tqdm

        return tqdm(
            iterable,
            desc=desc,
            unit=unit,
            dynamic_ncols=True,
            leave=leave,
            mininterval=0.25,
        )
    except ImportError:
        return _NoOpProgressBar(iterable)
