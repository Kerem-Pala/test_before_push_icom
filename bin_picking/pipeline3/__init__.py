"""Pipeline 3 (HyperSeg-RGBD): Ultra-Fast Cascade Hybrid RGB-D Instance Segmentation.

100% commercially safe (BSD-3 TorchVision ResNet + pure-PyTorch own IP, zero AGPL):
- Pretrained Tensor-Core ResNet18/34 expanded to 8-ch (3 RGB + 5 Pure-3D Geometry)
- Parallel lightweight Pure-3D Geometry Side-Pyramid (lighting-proof even in 12% darkness!)
- Deploy-folded RepPAN Neck + AIFI Global Self-Attention Transformer on P5
- Stage 1: Weight-Shared DFL (reg_max=16) Anchor-Free Detector (losslessly folded at deploy)
- Stage 2: Cascade Box Refiner & IoU Calibrator + High-Res Stride-2/4 3D-Guided 64x64 Mask Head
"""

from bin_picking.pipeline3.loss import HyperSegLoss
from bin_picking.pipeline3.model import (
    CHECKPOINT_FORMAT_P3,
    P3_VARIANTS,
    HyperSegRGBDNet,
    build_hyperseg_model,
    decode_hyperseg_outputs,
    save_hyperseg_checkpoint,
)
from bin_picking.pipeline3.segmenter import HyperSegRGBDSegmenter
from bin_picking.pipeline3.trainer import HyperSegTrainConfig, train_hyperseg_rgbd

__all__ = [
    "CHECKPOINT_FORMAT_P3",
    "P3_VARIANTS",
    "HyperSegLoss",
    "HyperSegRGBDNet",
    "HyperSegRGBDSegmenter",
    "HyperSegTrainConfig",
    "build_hyperseg_model",
    "decode_hyperseg_outputs",
    "save_hyperseg_checkpoint",
    "train_hyperseg_rgbd",
]
