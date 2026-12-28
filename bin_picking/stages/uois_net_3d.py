"""Phase 2A: Windows-native PyTorch UOIS-Net-3D class-agnostic RGB-D segmentation.

Architecture and pretrained checkpoints follow:
    Christopher Xie, Yu Xiang, Arsalan Mousavian, Dieter Fox,
    "Unseen Object Instance Segmentation for Robotic Environments",
    IEEE Transactions on Robotics (T-RO), 2021 (MIT License, chrisdxie/uois).

Key engineering improvements over the upstream reference code:
- Runs cleanly on Windows + PyTorch 2.x (CPU or CUDA) without nn.DataParallel wrapper overhead.
- Auto-downloads the official MIT checkpoint tarball if missing (atomic download + safe extract).
- Fixes upstream bugs: Mean Shift label indexing, multinomial zero-sum crash, empty RRN crop NaN
  sort corruption, and deprecated torch.nn.functional.upsample_* calls.
- Replaces O(N * M * 3) distance broadcasts and O(N * M^2) seed selection with fused torch.cdist
  and O(N * M) running-min seed selection.
- Preserves UOIS-Net-3D's exact left-handed XYZ optical convention (+X right, +Y up, +Z forward)
  internally while outputting contiguous 1..N instance masks aligned to RGBDFrame.
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from bin_picking.config import SegmentationConfig
from bin_picking.stages.segmentation import ClassAgnosticSegmenter
from bin_picking.types import CameraIntrinsics, DepthRepairResult, RGBDFrame, SegmentationResult
from bin_picking.utils import (
    load_torch_checkpoint,
    remap_instance_mask,
    resolve_torch_device,
    select_metric_depth,
    standardize_rgb_imagenet,
    strip_module_prefix,
)

logger = logging.getLogger(__name__)

# Official MIT-licensed UOIS-Net-3D pretrained weights archive from chrisdxie/uois README
UOIS_WEIGHTS_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1nbYuSjx7kukRPG7i-zq9G6ZBHcS2yhFs&export=download&confirm=t"
)

BACKGROUND_LABEL = 0
TABLE_LABEL = 1
OBJECTS_LABEL = 2


# ---------------------------------------------------------------------------
# UOIS-Net-3D PyTorch architecture (exact module names for checkpoint compat)
# ---------------------------------------------------------------------------


class Conv2d_GN_ReLU(nn.Module):
    """Conv2d + GroupNorm + ReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int,
        ksize: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        padding = 0 if ksize < 2 else ksize // 2
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=ksize, stride=stride, padding=padding, bias=False
        )
        self.gn1 = nn.GroupNorm(num_groups, out_channels)
        self.relu1 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu1(self.gn1(self.conv1(x)))


class Conv2d_GN_ReLUx2(nn.Module):
    """Two stacked Conv2d_GN_ReLU blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int,
        ksize: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.layer1 = Conv2d_GN_ReLU(in_channels, out_channels, num_groups, ksize=ksize, stride=stride)
        self.layer2 = Conv2d_GN_ReLU(out_channels, out_channels, num_groups, ksize=ksize, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.layer1(x))


class ESPModule(nn.Module):
    """Efficient Spatial Pyramid module with GroupNorm + ReLU (used in DSN)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int,
        ksize: int = 1,
        add: bool = True,
    ) -> None:
        super().__init__()
        n = int(out_channels / 5)
        n1 = out_channels - 4 * n

        c1_padding = 0 if ksize < 2 else ksize // 2
        self.conv1 = nn.Conv2d(
            in_channels, n, kernel_size=ksize, stride=1, padding=c1_padding, bias=False
        )
        self.dilated1 = nn.Conv2d(n, n1, kernel_size=3, stride=1, padding=1, bias=False, dilation=1)
        self.dilated2 = nn.Conv2d(n, n, kernel_size=3, stride=1, padding=2, bias=False, dilation=2)
        self.dilated4 = nn.Conv2d(n, n, kernel_size=3, stride=1, padding=4, bias=False, dilation=4)
        self.dilated8 = nn.Conv2d(n, n, kernel_size=3, stride=1, padding=8, bias=False, dilation=8)
        self.dilated16 = nn.Conv2d(n, n, kernel_size=3, stride=1, padding=16, bias=False, dilation=16)

        self.gn = nn.GroupNorm(num_groups, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.add = add

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.conv1(x)
        d1 = self.dilated1(reduced)
        d2 = self.dilated2(reduced)
        d4 = self.dilated4(reduced)
        d8 = self.dilated8(reduced)
        d16 = self.dilated16(reduced)

        # Hierarchical Feature Fusion for de-gridding
        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16

        combine = torch.cat([d1, add1, add2, add3, add4], dim=1)
        if self.add:
            combine = x + combine
        return self.relu(self.gn(combine))


class Upsample_Concat_Conv2d_GN_ReLU(nn.Module):
    """Single-branch U-Net upsampling + skip concat block."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int) -> None:
        super().__init__()
        self.channel_reduction_layer = Conv2d_GN_ReLU(in_channels, in_channels // 2, num_groups)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_gn_relu = Conv2d_GN_ReLU(in_channels, out_channels, num_groups)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.upsample(self.channel_reduction_layer(x1))
        return self.conv_gn_relu(torch.cat([x1, x2], dim=1))


class Upsample_Concat_Conv2d_GN_ReLU_Multi_Branch(nn.Module):
    """Multi-encoder U-Net upsampling + skip concat block (used in RRN)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int,
        num_encoders: int,
    ) -> None:
        super().__init__()
        self.channel_reduction_layer = Conv2d_GN_ReLU(in_channels, in_channels // 2, num_groups)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_gn_relu = Conv2d_GN_ReLU(
            int(in_channels // 2 * (num_encoders + 1)), out_channels, num_groups
        )

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        x = self.upsample(self.channel_reduction_layer(x))
        return self.conv_gn_relu(torch.cat([x, *skips], dim=1))


class UNet_Encoder(nn.Module):
    """U-Net encoder used in RRN (4-channel RGB + initial mask input)."""

    def __init__(self, input_channels: int, feature_dim: int) -> None:
        super().__init__()
        fd = feature_dim
        self.layer1 = Conv2d_GN_ReLUx2(input_channels, fd, fd)
        self.layer2 = Conv2d_GN_ReLUx2(fd, fd * 2, fd)
        self.layer3 = Conv2d_GN_ReLUx2(fd * 2, fd * 4, fd)
        self.layer4 = Conv2d_GN_ReLUx2(fd * 4, fd * 8, fd)
        self.last_layer = Conv2d_GN_ReLU(fd * 8, fd * 16, fd)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x1 = self.layer1(images)
        x2 = self.layer2(F.max_pool2d(x1, 2, stride=2))
        x3 = self.layer3(F.max_pool2d(x2, 2, stride=2))
        x4 = self.layer4(F.max_pool2d(x3, 2, stride=2))
        x5 = self.last_layer(F.max_pool2d(x4, 2, stride=2))
        return x5, [x1, x2, x3, x4]


class UNet_Decoder(nn.Module):
    """U-Net decoder used in RRN."""

    def __init__(self, num_encoders: int, feature_dim: int) -> None:
        super().__init__()
        fd = feature_dim
        ne = num_encoders
        self.fuse_layer = Conv2d_GN_ReLU(fd * 16 * ne, fd * 16, fd, ksize=1)
        self.layer1 = Upsample_Concat_Conv2d_GN_ReLU_Multi_Branch(fd * 16, fd * 8, fd, ne)
        self.layer2 = Upsample_Concat_Conv2d_GN_ReLU_Multi_Branch(fd * 8, fd * 4, fd, ne)
        self.layer3 = Upsample_Concat_Conv2d_GN_ReLU_Multi_Branch(fd * 4, fd * 2, fd, ne)
        self.layer4 = Upsample_Concat_Conv2d_GN_ReLU_Multi_Branch(fd * 2, fd, fd, ne)
        self.layer5 = Conv2d_GN_ReLU(fd, fd, fd)
        self.last_conv = nn.Conv2d(fd, fd, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(
        self, encoder_list: list[tuple[torch.Tensor, list[torch.Tensor]]]
    ) -> torch.Tensor:
        out = self.fuse_layer(torch.cat([x[0] for x in encoder_list], dim=1))
        out = self.layer1(out, [x[1][3] for x in encoder_list])
        out = self.layer2(out, [x[1][2] for x in encoder_list])
        out = self.layer3(out, [x[1][1] for x in encoder_list])
        out = self.layer4(out, [x[1][0] for x in encoder_list])
        out = self.layer5(out)
        return self.last_conv(out)


class UNetESP_Encoder(nn.Module):
    """U-Net + ESP encoder used in DSN (3-channel organized XYZ input)."""

    def __init__(self, input_channels: int, feature_dim: int) -> None:
        super().__init__()
        fd = feature_dim
        self.layer1 = Conv2d_GN_ReLUx2(input_channels, fd, fd)
        self.layer2 = Conv2d_GN_ReLUx2(fd, fd * 2, fd)
        self.layer3a = Conv2d_GN_ReLU(fd * 2, fd * 4, fd)
        self.layer3b = ESPModule(fd * 4, fd * 4, fd, ksize=3)
        self.layer4a = Conv2d_GN_ReLU(fd * 4, fd * 8, fd)
        self.layer4b = ESPModule(fd * 8, fd * 8, fd, ksize=3)
        self.last_layer = Conv2d_GN_ReLU(fd * 8, fd * 16, fd)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x1 = self.layer1(images)
        x2 = self.layer2(F.max_pool2d(x1, 2, stride=2))
        x3 = self.layer3b(self.layer3a(F.max_pool2d(x2, 2, stride=2)))
        x4 = self.layer4b(self.layer4a(F.max_pool2d(x3, 2, stride=2)))
        x5 = self.last_layer(F.max_pool2d(x4, 2, stride=2))
        return x5, [x1, x2, x3, x4]


class UNetESP_Decoder(nn.Module):
    """U-Net + ESP decoder used in DSN."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        fd = feature_dim
        self.fuse_layer = ESPModule(fd * 16, fd * 16, fd, ksize=1)
        self.layer1 = Upsample_Concat_Conv2d_GN_ReLU(fd * 16, fd * 8, fd)
        self.layer2 = Upsample_Concat_Conv2d_GN_ReLU(fd * 8, fd * 4, fd)
        self.layer3 = Upsample_Concat_Conv2d_GN_ReLU(fd * 4, fd * 2, fd)
        self.layer4 = Upsample_Concat_Conv2d_GN_ReLU(fd * 2, fd, fd)
        self.layer5 = Conv2d_GN_ReLU(fd, fd, fd)
        self.last_conv = nn.Conv2d(fd, fd, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(
        self, encoder_outputs: tuple[torch.Tensor, list[torch.Tensor]]
    ) -> torch.Tensor:
        out = self.fuse_layer(encoder_outputs[0])
        out = self.layer1(out, encoder_outputs[1][3])
        out = self.layer2(out, encoder_outputs[1][2])
        out = self.layer3(out, encoder_outputs[1][1])
        out = self.layer4(out, encoder_outputs[1][0])
        out = self.layer5(out)
        return self.last_conv(out)


class DepthSeedingNetwork(nn.Module):
    """UOIS-Net-3D Stage 1: Depth Seeding Network (DSN)."""

    def __init__(self, feature_dim: int = 64) -> None:
        super().__init__()
        self.encoder = UNetESP_Encoder(input_channels=3, feature_dim=feature_dim)
        self.decoder = UNetESP_Decoder(feature_dim=feature_dim)
        self.fg_module = nn.Conv2d(feature_dim, 3, kernel_size=1, stride=1, padding=0, bias=False)
        self.cd_module = nn.Conv2d(feature_dim, 3, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(
        self, xyz_img: torch.Tensor, return_features: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.decoder(self.encoder(xyz_img))
        fg_logits = self.fg_module(features)
        center_offsets = self.cd_module(features)
        if return_features:
            return fg_logits, center_offsets, features
        return fg_logits, center_offsets


class RegionRefinementNetwork(nn.Module):
    """UOIS-Net-3D Stage 2: RGB Region Refinement Network (RRN)."""

    def __init__(self, feature_dim: int = 64) -> None:
        super().__init__()
        self.encoder = UNet_Encoder(input_channels=4, feature_dim=feature_dim)
        self.decoder = UNet_Decoder(num_encoders=1, feature_dim=feature_dim)
        self.fg_module = nn.Conv2d(feature_dim, 1, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, rgb: torch.Tensor, initial_masks: torch.Tensor) -> torch.Tensor:
        net_in = torch.cat([rgb, initial_masks.unsqueeze(1)], dim=1)
        features = self.decoder([self.encoder(net_in)])
        return self.fg_module(features)[:, 0, :, :]


# ---------------------------------------------------------------------------
# Fast, bug-fixed 3D Gaussian Mean Shift clustering
# ---------------------------------------------------------------------------


def _select_smart_seeds(
    sub_x: torch.Tensor,
    num_seeds: int,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """O(N * M) farthest-weighted seed selection (k-means++ style) without multinomial crashes."""
    n, d = sub_x.shape
    m = min(num_seeds, n)
    seeds = torch.empty((m, d), dtype=sub_x.dtype, device=sub_x.device)

    first_idx = int(torch.randint(0, n, (1,), generator=generator).item())
    seeds[0] = sub_x[first_idx]
    min_dist = torch.cdist(sub_x, seeds[0:1]).squeeze(1)

    chosen = 1
    for i in range(1, m):
        total = float(min_dist.sum().item())
        if not np.isfinite(total) or total <= 1e-12:
            # All remaining points coincide with already-selected seeds
            break
        # Sampling on CPU when generator is CPU-bound avoids CUDA RNG device mismatch
        probs = min_dist.detach().cpu() if (generator is not None and sub_x.is_cuda) else min_dist
        idx = int(torch.multinomial(probs, 1, generator=generator).item())
        seeds[i] = sub_x[idx]
        d_new = torch.cdist(sub_x, seeds[i : i + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
        chosen += 1

    return seeds[:chosen]


def _connected_components_seeds(z: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Exact connected components on converged seeds Z (m x 3), returning contiguous 0..K-1 IDs."""
    m = z.shape[0]
    if m == 0:
        return torch.empty((0,), dtype=torch.long, device=z.device)
    adj = (torch.cdist(z, z) <= epsilon).cpu().numpy()
    labels = np.full(m, -1, dtype=np.int64)
    cluster_id = 0
    for i in range(m):
        if labels[i] != -1:
            continue
        stack = [i]
        labels[i] = cluster_id
        while stack:
            cur = stack.pop()
            neighbors = np.flatnonzero(adj[cur] & (labels == -1))
            if neighbors.size > 0:
                labels[neighbors] = cluster_id
                stack.extend(neighbors.tolist())
        cluster_id += 1
    return torch.from_numpy(labels).to(device=z.device, dtype=torch.long)


def gaussian_mean_shift_3d(
    points: torch.Tensor,
    sigma: float = 0.02,
    epsilon: float = 0.05,
    num_seeds: int = 200,
    max_iters: int = 10,
    subsample_factor: int = 5,
    random_seed: Optional[int] = 0,
    assign_chunk: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fast 3D Gaussian Mean Shift on foreground predicted 3D centers (N x 3).

    Returns ``(cluster_labels [N], cluster_centers [K, 3])`` with contiguous labels 0..K-1.
    """
    n = points.shape[0]
    if n == 0:
        return (
            torch.empty((0,), dtype=torch.long, device=points.device),
            torch.empty((0, 3), dtype=points.dtype, device=points.device),
        )

    step = max(1, min(subsample_factor, n))
    sub_x = points[::step]

    generator: Optional[torch.Generator] = None
    if random_seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(random_seed)

    seeds = _select_smart_seeds(sub_x, num_seeds=num_seeds, generator=generator)

    inv_two_sigma2 = -0.5 / (sigma * sigma)
    for _ in range(max_iters):
        d = torch.cdist(seeds, sub_x)  # (M, N_sub)
        w = torch.exp(inv_two_sigma2 * (d * d))
        q = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        seeds = q @ sub_x

    seed_labels = _connected_components_seeds(seeds, epsilon=epsilon)

    # Assign all foreground pixels to their nearest converged seed (chunked for low peak RAM)
    closest_seed = torch.empty((n,), dtype=torch.long, device=points.device)
    for start in range(0, n, assign_chunk):
        end = min(start + assign_chunk, n)
        closest_seed[start:end] = torch.argmin(torch.cdist(points[start:end], seeds), dim=1)
    cluster_labels = seed_labels[closest_seed]

    # Compute cluster centers cleanly using the actual label value (fixes upstream == i bug)
    uniq_labels = torch.unique(seed_labels)
    centers = torch.empty((uniq_labels.shape[0], 3), dtype=points.dtype, device=points.device)
    for idx, lbl in enumerate(uniq_labels):
        centers[idx] = seeds[seed_labels == lbl].mean(dim=0)

    return cluster_labels, centers


# ---------------------------------------------------------------------------
# Helpers: coordinates, checkpoint loading & safe tarball extraction
# ---------------------------------------------------------------------------


def compute_uois_xyz(depth_m: NDArray[np.float32], intrinsics: CameraIntrinsics) -> NDArray[np.float32]:
    """Compute organized 3D point cloud in UOIS-Net-3D's exact left-handed optical frame.

    UOIS-Net-3D was trained with +X right, +Y UP, +Z forward (see chrisdxie/uois utilities.py).
    Invalid/non-positive depth pixels are set to (0, 0, 0).
    """
    h, w = depth_m.shape
    v, u = np.indices((h, w), dtype=np.float32)
    z = np.where(np.isfinite(depth_m) & (depth_m > 0.0), depth_m, 0.0).astype(np.float32)
    x = (u - np.float32(intrinsics.cx)) * z / np.float32(intrinsics.fx)
    y = (np.float32(intrinsics.cy) - v) * z / np.float32(intrinsics.fy)
    return np.stack([x, y, z], axis=-1)


def standardize_rgb(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """ImageNet RGB standardization expected by UOIS-Net-3D RRN."""
    return standardize_rgb_imagenet(rgb)


def _load_checkpoint_state(path: Path, device: str) -> dict[str, Any]:
    ckpt = load_torch_checkpoint(path, device)
    state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
    return strip_module_prefix(state)


def _find_checkpoint(checkpoint_dir: Path, filename_or_path: str) -> Optional[Path]:
    candidate = Path(filename_or_path)
    if candidate.is_file():
        return candidate
    direct = checkpoint_dir / candidate.name
    if direct.is_file():
        return direct
    if checkpoint_dir.is_dir():
        for match in checkpoint_dir.rglob(candidate.name):
            if match.is_file():
                return match
    return None


def _download_uois_weights(checkpoint_dir: Path) -> None:
    """Download and safely extract the official MIT UOIS-Net-3D checkpoints."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = checkpoint_dir / "UOIS_Net_3D_models.tar.gz.tmp"
    logger.info("Downloading official UOIS-Net-3D weights (~242 MB) to %s...", checkpoint_dir)
    try:
        req = urllib.request.Request(UOIS_WEIGHTS_URL, headers={"User-Agent": "bin-picking/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_archive, "wb") as dst:
            shutil.copyfileobj(resp, dst, length=1024 * 1024)

        with tarfile.open(tmp_archive, "r:gz") as tar:
            extracted = 0
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if not name.endswith(".pth"):
                    continue
                target = (checkpoint_dir / name).resolve()
                if checkpoint_dir.resolve() not in target.parents:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                with src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                extracted += 1
                logger.info("Extracted UOIS-Net-3D checkpoint: %s", target)
        if extracted == 0:
            raise RuntimeError(
                "Downloaded UOIS archive contained no .pth checkpoint files. "
                "Check the download link or place checkpoints manually in "
                f"'{checkpoint_dir}'."
            )
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink(missing_ok=True)


def _largest_connected_component(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    num_comp, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=4
    )
    if num_comp <= 1:
        return mask
    largest_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_id


# ---------------------------------------------------------------------------
# Public ClassAgnosticSegmenter implementation
# ---------------------------------------------------------------------------


class UOISNet3DSegmenter(ClassAgnosticSegmenter):
    """Phase 2A class-agnostic RGB-D carton segmenter using UOIS-Net-3D."""

    def __init__(
        self,
        config: Optional[SegmentationConfig] = None,
        export_dsn_features: bool = False,
    ) -> None:
        self.config = config or SegmentationConfig()
        self.export_dsn_features = export_dsn_features
        self.device = resolve_torch_device(self.config.device, component="UOIS-Net-3D")
        self._dsn: Optional[DepthSeedingNetwork] = None
        self._rrn: Optional[RegionRefinementNetwork] = None
        self._final_close_morphology: bool = False

    def _ensure_checkpoints(self) -> tuple[Path, Optional[Path]]:
        ckpt_dir = Path(self.config.checkpoint_dir)
        dsn_path = _find_checkpoint(ckpt_dir, self.config.dsn_checkpoint)
        rrn_path = (
            _find_checkpoint(ckpt_dir, self.config.rrn_checkpoint) if self.config.use_rrn else None
        )

        missing = (dsn_path is None) or (self.config.use_rrn and rrn_path is None)
        if missing and self.config.auto_download:
            _download_uois_weights(ckpt_dir)
            dsn_path = _find_checkpoint(ckpt_dir, self.config.dsn_checkpoint)
            rrn_path = (
                _find_checkpoint(ckpt_dir, self.config.rrn_checkpoint)
                if self.config.use_rrn
                else None
            )

        if dsn_path is None:
            raise FileNotFoundError(
                f"UOIS-Net-3D DSN checkpoint '{self.config.dsn_checkpoint}' not found in '{ckpt_dir}'."
            )
        if self.config.use_rrn and rrn_path is None:
            raise FileNotFoundError(
                f"UOIS-Net-3D RRN checkpoint '{self.config.rrn_checkpoint}' not found in '{ckpt_dir}'."
            )
        return dsn_path, rrn_path

    def load(self) -> None:
        if self._dsn is not None and (not self.config.use_rrn or self._rrn is not None):
            return

        dsn_path, rrn_path = self._ensure_checkpoints()
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True

        logger.info("Loading UOIS-Net-3D DSN from %s on %s...", dsn_path, self.device)
        dsn = DepthSeedingNetwork(feature_dim=self.config.feature_dim)
        dsn.load_state_dict(_load_checkpoint_state(dsn_path, self.device), strict=True)
        self._dsn = dsn.to(self.device).eval()

        if self.config.use_rrn and rrn_path is not None:
            logger.info("Loading UOIS-Net-3D RRN from %s on %s...", rrn_path, self.device)
            rrn = RegionRefinementNetwork(feature_dim=self.config.feature_dim)
            rrn.load_state_dict(_load_checkpoint_state(rrn_path, self.device), strict=True)
            self._rrn = rrn.to(self.device).eval()
            if self.config.final_close_morphology is None:
                self._final_close_morphology = "TableTop_v5" in rrn_path.name
            else:
                self._final_close_morphology = self.config.final_close_morphology
        else:
            self._rrn = None
            self._final_close_morphology = bool(self.config.final_close_morphology)

        logger.info("UOIS-Net-3D ready on %s (RRN=%s).", self.device, self._rrn is not None)

    def warmup(self, image_hw: tuple[int, int] = (480, 640)) -> None:
        self.load()
        assert self._dsn is not None
        h, w = self._compute_working_hw(image_hw[0], image_hw[1])
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        t0 = time.perf_counter()
        with torch.inference_mode():
            dummy_xyz = torch.zeros((1, 3, h + pad_h, w + pad_w), device=self.device)
            self._dsn(dummy_xyz)
            if self._rrn is not None:
                s = self.config.rrn_input_size
                self._rrn(
                    torch.zeros((1, 3, s, s), device=self.device),
                    torch.zeros((1, s, s), device=self.device),
                )
        if self.device == "cuda":
            torch.cuda.synchronize()
        logger.info(
            "UOIS-Net-3D warmup done (%dx%d) in %.0f ms.",
            w + pad_w,
            h + pad_h,
            (time.perf_counter() - t0) * 1000.0,
        )

    def _compute_working_hw(self, orig_h: int, orig_w: int) -> tuple[int, int]:
        target_h = self.config.processing_height
        if target_h is None or orig_h == target_h:
            return orig_h, orig_w
        # Only scale down/up if aspect-preserved height differs meaningfully from target_h
        scale = target_h / float(orig_h)
        new_h = max(16, int(round(orig_h * scale / 16.0)) * 16)
        new_w = max(16, int(round(orig_w * scale / 16.0)) * 16)
        return new_h, new_w

    def _prepare_inputs(
        self,
        rgb: NDArray[np.uint8],
        depth_m: NDArray[np.float32],
        intrinsics: CameraIntrinsics,
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32], CameraIntrinsics, float]:
        orig_h, orig_w = rgb.shape[:2]
        work_h, work_w = self._compute_working_hw(orig_h, orig_w)
        if (work_h, work_w) == (orig_h, orig_w):
            return rgb, depth_m, intrinsics, 1.0

        sx = work_w / float(orig_w)
        sy = work_h / float(orig_h)
        rgb_small = cv2.resize(
            rgb,
            (work_w, work_h),
            interpolation=cv2.INTER_AREA if sx < 1.0 else cv2.INTER_LINEAR,
        )
        # Preserve invalid zeros cleanly when resizing depth
        valid = (np.isfinite(depth_m) & (depth_m > 0.0)).astype(np.float32)
        if sx < 1.0:
            num = cv2.resize(np.where(valid > 0, depth_m, 0.0).astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_AREA)
            den = cv2.resize(valid, (work_w, work_h), interpolation=cv2.INTER_AREA)
            depth_small = np.zeros_like(num, dtype=np.float32)
            np.divide(num, den, out=depth_small, where=den > 1e-6)
        else:
            depth_small = cv2.resize(depth_m, (work_w, work_h), interpolation=cv2.INTER_NEAREST)

        scaled_intr = CameraIntrinsics(
            width=work_w,
            height=work_h,
            fx=intrinsics.fx * sx,
            fy=intrinsics.fy * sy,
            cx=intrinsics.cx * sx,
            cy=intrinsics.cy * sy,
            depth_scale=intrinsics.depth_scale,
        )
        return rgb_small, depth_small, scaled_intr, sx * sy

    def _cluster_dsn_output(
        self,
        xyz_chw: torch.Tensor,
        offsets_chw: torch.Tensor,
        fg_mask_hw: torch.Tensor,
        min_pixels: int,
    ) -> torch.Tensor:
        """Cluster foreground predicted 3D centers into initial instance IDs {0, 2, 3, ...}."""
        obj_mask = fg_mask_hw == OBJECTS_LABEL
        if not torch.any(obj_mask) and self.config.fallback_include_table_if_empty:
            logger.warning(
                "UOIS DSN detected 0 object pixels; falling back to clustering table+object pixels."
            )
            obj_mask = (fg_mask_hw >= TABLE_LABEL) & (xyz_chw[2] > 0.0)

        h, w = fg_mask_hw.shape
        clustered = torch.zeros((h, w), dtype=torch.long, device=xyz_chw.device)
        if not torch.any(obj_mask):
            return clustered

        predicted_centers = (xyz_chw + offsets_chw).permute(1, 2, 0)  # (H, W, 3)
        fg_centers = predicted_centers[obj_mask]

        raw_labels, _ = gaussian_mean_shift_3d(
            fg_centers,
            sigma=self.config.sigma,
            epsilon=self.config.epsilon,
            num_seeds=self.config.num_seeds,
            max_iters=self.config.max_gms_iters,
            subsample_factor=self.config.subsample_factor,
            random_seed=self.config.random_seed,
        )

        # Filter tiny clusters and assign contiguous IDs starting at OBJECTS_LABEL (2)
        uniq, counts = torch.unique(raw_labels, return_counts=True)
        keep = uniq[counts >= min_pixels]
        if keep.numel() == 0:
            return clustered

        remap = torch.zeros(int(uniq.max().item()) + 1, dtype=torch.long, device=xyz_chw.device)
        remap[keep] = torch.arange(
            OBJECTS_LABEL, OBJECTS_LABEL + keep.numel(), dtype=torch.long, device=xyz_chw.device
        )
        clustered[obj_mask] = remap[raw_labels]
        return clustered

    def _apply_morphology(self, mask_hw: NDArray[np.int32], largest_cc: bool) -> NDArray[np.int32]:
        out = mask_hw.copy()
        obj_ids = np.unique(out)
        obj_ids = obj_ids[obj_ids >= OBJECTS_LABEL]
        if obj_ids.size == 0:
            return out

        if self.config.use_open_close_morphology and self.config.open_close_ksize > 1:
            k = self.config.open_close_ksize
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            for obj_id in obj_ids:
                m = out == obj_id
                opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, kernel)
                closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
                out[m] = 0
                out[closed > 0] = obj_id

        if largest_cc and self.config.use_largest_connected_component:
            for obj_id in np.unique(out):
                if obj_id < OBJECTS_LABEL:
                    continue
                m = out == obj_id
                lcc = _largest_connected_component(m)
                out[m] = 0
                out[lcc] = obj_id

        return out

    def _refine_with_rrn(
        self,
        rgb_chw: torch.Tensor,
        xyz_chw: torch.Tensor,
        initial_mask_hw: NDArray[np.int32],
        min_pixels: int,
    ) -> NDArray[np.int32]:
        assert self._rrn is not None
        h, w = initial_mask_hw.shape
        mask_ids = [int(i) for i in np.unique(initial_mask_hw) if i >= OBJECTS_LABEL]
        if not mask_ids:
            return np.zeros((h, w), dtype=np.int32)

        s = self.config.rrn_input_size
        rgb_crops = torch.empty((len(mask_ids), 3, s, s), dtype=torch.float32, device=self.device)
        mask_crops = torch.empty((len(mask_ids), s, s), dtype=torch.float32, device=self.device)
        crop_boxes: list[tuple[int, int, int, int, int]] = []  # (mask_id, x0, y0, x1, y1)

        initial_t = torch.from_numpy(initial_mask_hw).to(device=self.device)
        for idx, mid in enumerate(mask_ids):
            m = (initial_t == mid).float()
            nz = torch.nonzero(m, as_tuple=False)
            y0 = int(nz[:, 0].min().item())
            y1 = int(nz[:, 0].max().item())
            x0 = int(nz[:, 1].min().item())
            x1 = int(nz[:, 1].max().item())

            x_pad = int(round((x1 - x0) * self.config.padding_percentage))
            y_pad = int(round((y1 - y0) * self.config.padding_percentage))
            x0 = max(x0 - x_pad, 0)
            x1 = min(x1 + x_pad, w - 1)
            y0 = max(y0 - y_pad, 0)
            y1 = min(y1 + y_pad, h - 1)
            crop_boxes.append((mid, x0, y0, x1, y1))

            rgb_crop = rgb_chw[:, y0 : y1 + 1, x0 : x1 + 1].unsqueeze(0)
            mask_crop = m[y0 : y1 + 1, x0 : x1 + 1].unsqueeze(0).unsqueeze(0)
            rgb_crops[idx] = F.interpolate(rgb_crop, size=(s, s), mode="bilinear", align_corners=False)[0]
            mask_crops[idx] = F.interpolate(mask_crop, size=(s, s), mode="nearest")[0, 0]

        # Run RRN in batches
        refined_crops = torch.empty((len(mask_ids), s, s), dtype=torch.bool, device=self.device)
        bs = max(1, self.config.rrn_batch_size)
        for start in range(0, len(mask_ids), bs):
            end = min(start + bs, len(mask_ids))
            logits = self._rrn(rgb_crops[start:end], mask_crops[start:end])
            refined_crops[start:end] = torch.sigmoid(logits) > self.config.rrn_threshold

        # Resize each crop ONCE, compute positive mean depth, and paint far-to-near
        z_map = xyz_chw[2].detach().cpu().numpy()
        resized_entries: list[tuple[float, int, int, int, int, int, NDArray[np.bool_]]] = []
        for idx, (mid, x0, y0, x1, y1) in enumerate(crop_boxes):
            crop_h = y1 - y0 + 1
            crop_w = x1 - x0 + 1
            m_up = (
                F.interpolate(
                    refined_crops[idx].float().unsqueeze(0).unsqueeze(0),
                    size=(crop_h, crop_w),
                    mode="nearest",
                )[0, 0]
                .bool()
                .cpu()
                .numpy()
            )
            if not np.any(m_up):
                continue
            z_patch = z_map[y0 : y1 + 1, x0 : x1 + 1][m_up]
            z_pos = z_patch[z_patch > 0.0]
            avg_z = float(np.mean(z_pos)) if z_pos.size > 0 else float("inf")
            resized_entries.append((avg_z, mid, x0, y0, x1, y1, m_up))

        # Farther masks painted first so closer top-layer boxes cleanly win overlapping boundaries
        resized_entries.sort(key=lambda item: item[0], reverse=True)
        refined = np.zeros((h, w), dtype=np.int32)
        for _, mid, x0, y0, x1, y1, m_up in resized_entries:
            refined[y0 : y1 + 1, x0 : x1 + 1][m_up] = mid

        if self._final_close_morphology:
            refined = self._apply_morphology(refined, largest_cc=False)

        # Drop masks that shrank below min_pixels after RRN / overlap painting
        cleaned = np.zeros_like(refined)
        next_id = OBJECTS_LABEL
        for mid in np.unique(refined):
            if mid < OBJECTS_LABEL:
                continue
            m = refined == mid
            if int(np.count_nonzero(m)) >= min_pixels:
                cleaned[m] = next_id
                next_id += 1
        return cleaned

    @staticmethod
    def _remap_contiguous_1_to_n(mask_hw: NDArray[np.int32]) -> tuple[NDArray[np.int32], int]:
        """Remap UOIS labels {0, 2, 3, ...} to standard Roadmap 1 contract {0, 1, ..., N}."""
        return remap_instance_mask(mask_hw, min_id=OBJECTS_LABEL)

    def segment(self, frame: RGBDFrame, depth: DepthRepairResult) -> SegmentationResult:
        self.load()
        assert self._dsn is not None

        t_total = time.perf_counter()
        orig_h, orig_w = frame.rgb.shape[:2]

        depth_src = select_metric_depth(
            frame,
            depth,
            use_repaired=self.config.use_repaired_depth,
            warn_on_fallback=True,
            caller="UOIS-Net-3D",
        )

        rgb_work, depth_work, intr_work, area_scale = self._prepare_inputs(
            frame.rgb, depth_src, frame.intrinsics
        )
        work_h, work_w = rgb_work.shape[:2]
        min_pixels = max(25, int(round(self.config.min_pixels_thresh * min(1.0, area_scale))))

        # Compute left-handed XYZ and standardized RGB
        xyz_np = compute_uois_xyz(depth_work, intr_work)  # (H, W, 3)
        rgb_std = standardize_rgb(rgb_work)  # (H, W, 3)

        xyz_chw = torch.from_numpy(xyz_np).permute(2, 0, 1).to(device=self.device, dtype=torch.float32)
        rgb_chw = torch.from_numpy(rgb_std).permute(2, 0, 1).to(device=self.device, dtype=torch.float32)

        # Pad to multiple of 16 if working size isn't already divisible by 16
        pad_h = (16 - work_h % 16) % 16
        pad_w = (16 - work_w % 16) % 16
        xyz_in = F.pad(xyz_chw.unsqueeze(0), (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else xyz_chw.unsqueeze(0)

        if self.device == "cuda":
            torch.cuda.synchronize()
        t_inf = time.perf_counter()

        dsn_features_np: Optional[NDArray[np.float32]] = None
        with torch.inference_mode():
            if self.export_dsn_features:
                fg_logits, center_offsets, feats = self._dsn(xyz_in, return_features=True)
                dsn_features_np = feats[0, :, :work_h, :work_w].detach().float().cpu().numpy()
            else:
                fg_logits, center_offsets = self._dsn(xyz_in, return_features=False)

            fg_logits = fg_logits[0, :, :work_h, :work_w]
            center_offsets = center_offsets[0, :, :work_h, :work_w]
            fg_mask_t = torch.argmax(fg_logits, dim=0)

            initial_t = self._cluster_dsn_output(xyz_chw, center_offsets, fg_mask_t, min_pixels)
            initial_np = initial_t.cpu().numpy().astype(np.int32)
            initial_imp = self._apply_morphology(initial_np, largest_cc=True)

            if self._rrn is not None:
                final_work = self._refine_with_rrn(rgb_chw, xyz_chw, initial_imp, min_pixels)
            else:
                final_work = initial_imp

        if self.device == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_inf) * 1000.0

        fg_work = fg_mask_t.cpu().numpy().astype(np.uint8)

        # Resize masks back to original frame resolution before final 1..N remapping
        if (work_h, work_w) != (orig_h, orig_w):
            final_orig = cv2.resize(
                final_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(np.int32)
            init_orig = cv2.resize(
                initial_imp, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(np.int32)
            foreground_mask = cv2.resize(
                fg_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
        else:
            final_orig = final_work
            init_orig = initial_imp
            foreground_mask = fg_work

        instance_mask, num_instances = self._remap_contiguous_1_to_n(final_orig)
        initial_mask, _ = self._remap_contiguous_1_to_n(init_orig)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return SegmentationResult(
            instance_mask=instance_mask,
            num_instances=num_instances,
            foreground_mask=foreground_mask,
            initial_mask=initial_mask,
            dsn_features=dsn_features_np,
            inference_ms=inference_ms,
            total_ms=total_ms,
            device=self.device,
            model_name="uois_net_3d",
        )
