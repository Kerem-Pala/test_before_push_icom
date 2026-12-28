"""Pipeline 2: Commercial-Safe Dual-Stream Cross-Gated RGB-D Instance Segmentation.

Pure-PyTorch, 100% commercial-safe (BSD-3-Clause / MIT / own IP — zero AGPL):
- Decoupled RGB Backbone (ConvNeXt-Tiny / ConvNeXt-Small / ResNet34) + dedicated
  5-channel Pure-Geometry Encoder (relative height + 3D surface normals + 3D seam edges)
- Bidirectional Cross-Modal Confidence Gating at all 4 pyramid scales (C2..C5)
- Native rectangular resolution (e.g. 480x640 / 480x832 — zero aspect-ratio distortion!)
- Bi-directional PAFPN + Stride-4 high-res prototype masks + aux foreground/seam supervision
- Task-Aligned Anchor-Free head (fast 10-15 epoch convergence, ~10-20 ms RTX 3060 latency).
"""

from bin_picking.pipeline2.model import (
    CHECKPOINT_FORMAT_P2,
    P2_VARIANTS,
    DualStreamRGBDNet,
    build_dualstream_model,
    save_dualstream_checkpoint,
)
from bin_picking.pipeline2.segmenter import DualStreamRGBDSegmenter
from bin_picking.pipeline2.trainer import DualStreamTrainConfig, train_dualstream_rgbd

__all__ = [
    "CHECKPOINT_FORMAT_P2",
    "P2_VARIANTS",
    "DualStreamRGBDNet",
    "DualStreamRGBDSegmenter",
    "DualStreamTrainConfig",
    "build_dualstream_model",
    "save_dualstream_checkpoint",
    "train_dualstream_rgbd",
]
