# Industrial Bin Picking — Roadmap 1 (Windows-Native)

Modular Python framework implementing **Roadmap 1** for eye-in-hand Intel RealSense D400-series bin picking on **Windows 11 + NVIDIA CUDA**, using commercially safe open licenses and zero Detectron2 / MinkowskiEngine dependencies.

## Features (Complete Roadmap 1 — Phases 1, 2 & 3)

### Phase 1 — Capture, Depth Repair & Quality Gate

1. **Eye-in-Hand RealSense Capture (`bin_picking/camera/realsense_d435.py`)**
   - Implements Intel BKM **Stop-and-Shoot** capture (`848×480 @ 30 fps` default on USB 3.x, `Disparity Shift = 0`, active IR projector `150 mW`, `Gain = 16` — fixed gain with manual exposure, or AE gain ceiling with auto-exposure on FW ≥ 5.13).
   - Keeps the stream running between captures (warm-up once), drains frames queued while the robot was moving, then runs the burst — per-pick cost is only flush + burst.
   - Instantiates a **fresh Temporal Filter** per stationary burst (prevents motion ghosting between robot poses) and runs `Disparity → Spatial (delta=6) → Temporal → Depth → Hole Filling (nearest)` **before** `rs.align(rs.stream.color)`.
   - **Automatic USB 2.x adaptation (`auto_adapt_usb2=True`)**: detects USB 2.1 links (e.g., bench testing on D415/D435) and automatically selects compatible stream profiles (`640×480 @ 15 fps`), scales warm-up & burst lengths, and raises timeouts.
   - Preserves both unfilled aligned `raw_depth_m` (for true sensor CPC) and post-processed `filtered_depth_m`.
   - Includes `OfflineSampleCamera` (`--offline`) for hardware-free testing.

2. **PromptDA Neural Depth Repair (`bin_picking/depth_repair/promptda_hf.py`)**
   - Windows-native Hugging Face `transformers` wrapper (`depth-anything/prompt-depth-anything-vits-hf` / `vitl-hf`, **Apache 2.0**).
   - Builds a **dense, low-res prompt** (256 px long side, like the LiDAR prompts PromptDA was trained on): PromptDA has no validity mask and reads `0` as "0 m", so voids are filled from surrounding valid depth and far readings are clipped (never zeroed). Output is full-resolution metric depth in meters.
   - If no usable prompt exists, the output is flagged `is_metric=False` (relative depth) instead of being reported as meters.
   - Built behind `DepthRepairModel` so swapping to `C-Fast-FoundationStereo` or `LingBot-Depth` later requires no pipeline changes.

3. **Depth Quality Gate (`bin_picking/quality/depth_metrics.py`)**
   - Computes raw, filtered, and repaired **Contact Patch Completeness (CPC)** (fraction of pixels inside `0.15–4.0 m`, over an optional `roi_mask` or the whole frame) and checks the D435 optical sweet spot (`55–85 cm`, warning `< 50 cm`).
   - Checks **repair consistency** & **near-depth plausibility**: repaired depth must agree with raw sensor depth wherever the sensor was valid and must not hallucinate closer surfaces inside voids.
   - Emits explicit status flags (`OK`, `REPAIRED_FROM_LOW_CPC`, `DEPTH_INVALID_TOO_CLOSE_OR_GLOSSY`, `DEPTH_REPAIR_INCONSISTENT`, `DEPTH_NOT_METRIC`) instead of silently dropping frames.

### Phase 2 — Three Commercial-Safe Carton Segmentation Pipelines & Pick Ordering

4. **Pipeline 1 (`pipeline1_rfdetr.py`) — Apache 2.0 RF-DETR-RGBD (DINOv2 Transformer)**
   - Built on Roboflow's **Apache 2.0** `RF-DETR-Seg` (`nano`/`small`/`medium`/`large`) with 7-channel distance-invariant fusion (`rgbd_geom`: RGB + 88th-percentile multi-scale relative height + 3D surface normals), RGB-blackout dropout (`--rgb-dropout 0.08`), official layer-wise ViT LR decay (`lr_encoder=1.5e-4`, decay `0.8`), and per-batch multi-scale training.
   - See [PIPELINE1_REPORT.md](PIPELINE1_REPORT.md) for architecture details and benchmark trade-offs.

5. **Pipeline 2 (`pipeline2_dualstream.py`) — Commercial-Safe Dual-Stream Cross-Gated RGB-D + Guided 64×64 RoI MaskNet**
   - Decoupled **TorchVision BSD-3** `ConvNeXt-Tiny/Small` (or `ResNet34`) RGB backbone + dedicated **5-channel Pure-3D Geometry Pyramid** (`[rel_depth, nx, ny, nz, 3d_geom_edge]`) fused at all 4 scales via **Bidirectional Cross-Modal Confidence Gating (`CrossModalGate`)**.
   - Native rectangular input (`512×384` / `640×480` — zero square squash!), **Guided Stride-4 `64×64` Nonlinear RoI-Aligned Mask Head** (with Target-Box Prior, RoI-Centered Relative Depth, and 3× neighbor-spillover loss), auxiliary foreground & per-instance seam supervision, and **Dual Modality Dropout** (12% RGB blackout + 18% depth dropout) for extreme factory low-light/glare immunity.
   - See [PIPELINE2_REPORT.md](PIPELINE2_REPORT.md) for head-to-head GPU benchmarks vs. Pipeline 1 and screenshot models.

6. **Pipeline 3 (`pipeline3_hyperseg.py`) — Ultra-Fast Cascade Hybrid `HyperSeg-RGBD` (Max Speed + Accuracy Rival)**
   - **100% BSD-3 + Own IP** (zero AGPL, zero `rfdetr` dependency): cuDNN Tensor-Core `ResNet18` (`turbo`) / `ResNet34` (`base`/`pro`) expanded to 8-ch + lightweight **5-ch Pure-3D Geometry Side-Pyramid** + deploy-folded **`RepPAN` + `AIFI` Global Transformer** + **Weight-Shared DFL Stage-1** + **Stage-2 Cascade Box Refiner & Stride-2/4 3D-Guided `64×64` Mask Head** (handles occluded L-shaped lower cartons and hits `85.9%` Dark-Light Mask mAP50!).
   - Losslessly folds every ResNet/RepConv/Head BatchNorm via `switch_to_deploy()` (`~1e-6` parity) for `16–21 ms` FP16 inference on RTX 3060 (`~7–12 ms` on RTX A4000) and supports `--fast-seg` for pure max-FPS segmentation without pickup overhead.
   - See [PIPELINE3_REPORT.md](PIPELINE3_REPORT.md) for 3-way GPU benchmarks against Pipelines 1 & 2 and SOTA models.

7. **Shared Factory 3D Guardrails, Synthetic 3D Generator & 3-Way Head-to-Head Comparer**
   - `bin_picking/stages/mask_postprocess.py` & `rgbd_geometry.py`: Zero-duplication batched 2/4-view Stop-and-Shoot TTA (`--tta 4` with exact `nx`/`ny` normal flips and soft-probability consensus), depth-consistent overlap arbitration, 3D cliff & 3-px PromptDA ramp trimming, deterministic metric 3D PCA box-size/depth guardrails, and 1-second empty-pallet depth subtraction (`calibrate-bg` / `--bg-depth`).
   - `generate_synthetic_boxes.py`: Multi-worker (`--workers`) 3D RGB-D factory generator with **true 3D wooden EUR/US pallets, plastic pallets, roller conveyors, 3D hard-negative distractors (totes, planks, rack posts), empty-pallet negative scenes, and 3D ray-traced cast shadows**.
   - `compare_pipelines.py`: Side-by-side 2-way or 3-way head-to-head evaluator (Box/Mask mAP50, Mask mAP50-95, Dark-Light Mask mAP50, Empty-Pallet BG FP/img, GPU Latency/FPS, JSON report + visual comparison dashboard).

8. **Direct Visibility Head Pick Ordering (`bin_picking/stages/direct_visibility.py`)**
   - Ranks cartons from safest unobstructed top-layer box to bottom using scalar visibility scores $v_i \in [0, 1]$ (no heavy amodal shape completion).
   - **Zero-training 3D geometric mode (default):** combines local 3D boundary occlusion (checks if any neighboring carton sits closer along the shared seam), top-layer elevation (uses base `+Z` when `robot_pose_base_T_ee` + `hand_eye_ee_T_cam` are given, else overhead camera depth), mask solidity/convexity, and FOV border margin.
   - **Learned neural head (`DirectVisibilityHead`):** optional lightweight PyTorch MLP over pooled segmentation features (`SegmentationResult.feature_map`) + geometric descriptors when a trained `weights_path` is provided.

### Phase 3 — Centroid + Surface Normal 6-DoF Suction Grasp Synthesis

9. **Centroid & Normal Suction Synthesizer (`bin_picking/stages/suction_grasp.py`)**
   - Tailored for neatly stacked cardboard cartons (fast, deterministic, no heavy Seg2Grasp RANSAC needed).
   - Places the suction point at the carton's interior geometric centroid (snapping smoothly into the distance-transform safe core if concave/occluded).
   - Estimates the top-face surface normal via outlier-trimmed local PCA over the contact patch, oriented toward the camera, and builds a full right-handed `4×4` pose `pose_cam_T_grasp` (`+Z` approach into box, `+X` aligned with box major axis) plus `pose_base_T_grasp` when hand-eye + robot pose are supplied.
   - Gates every candidate on repaired patch coverage, planarity RMSE, surface tilt, suction cup clearance, and optional raw patch CPC.

10. **Visualization & Export (`bin_picking/visualization.py`)**
   - Phase 1: 3-panel OpenCV comparison (`RGB | Raw Depth | PromptDA Repaired Depth`).
   - Full Roadmap 1: 2×2 dashboard (`Suction Grasps & 3D Normals | Segmentation + Visibility Rank | Raw Depth | Repaired Depth`), plus 16-bit depth/instance PNGs and complete JSON `metadata.json`.

---

## Project Structure (Clean Human-Friendly Layout)

```text
.
├── pipeline1_rfdetr.py            # [PIPELINE 1] Single-file CLI: train | run | onboard | calibrate-bg
├── pipeline2_dualstream.py        # [PIPELINE 2] Single-file CLI: train | run | onboard | calibrate-bg
├── pipeline3_hyperseg.py          # [PIPELINE 3] Ultra-Fast Cascade Hybrid CLI: train | run (--fast-seg) | onboard | calibrate-bg
├── compare_pipelines.py           # [COMPARER]   2-Way or 3-Way mAP, Dark-Light, Latency & Visual Dashboard
├── generate_synthetic_boxes.py    # [DATA GEN]   Multi-worker 3D Factory RGB-D Generator (pallets+shadows)
├── PIPELINE1_REPORT.md            # Engineering report: Pipeline 1 fixes, strengths & weaknesses
├── PIPELINE2_REPORT.md            # Engineering report: Pipeline 2 vs Pipeline 1 & SOTA benchmarks
├── PIPELINE3_REPORT.md            # Engineering report: Pipeline 3 (HyperSeg-RGBD) 3-way speed & accuracy benchmarks
│
├── bin_picking/
│   ├── config.py                  # Dataclass configs for Phase 1, Pipelines 1-3, PickOrder & Grasp
│   ├── types.py                   # Strongly typed NDArray dataclasses & PipelineStatus enum
│   ├── pipeline.py                # Roadmap1Pipeline orchestrator (swappable Phase 2A backend)
│   ├── cli_common.py              # Shared CLI helpers for pipeline1_rfdetr, pipeline2_dualstream & pipeline3_hyperseg
│   ├── utils.py                   # Shared device, checkpoint, depth-mask & Hand-Eye utilities
│   ├── visualization.py           # Comparison & 2x2 dashboard viewer + artifact exporter
│   ├── camera/                    # RealSenseD435Camera (Stop-and-Shoot) & OfflineSampleCamera
│   ├── depth_repair/              # PromptDA (Apache 2.0) metric depth repair
│   ├── quality/                   # CPC, consistency & near-plausibility quality gate
│   ├── data/
│   │   ├── coco_rgbd.py           # Unified RGB / RGB-D COCO loader, modality dropout, replay & exact mAP
│   │   ├── synthetic_cartons.py   # Factory 3D RGB-D generator (3D pallets, clutter, shadows, empty scenes)
│   │   └── sam2_autolabel.py      # Apache 2.0 SAM 2 interactive & automatic carton labeler
│   ├── training/
│   │   └── trainer.py             # Pipeline 1 trainer (official RF-DETR layer-wise ViT LR + multi-scale)
│   ├── pipeline2/                 # Pipeline 2 encapsulated package (100% Commercial-Safe Pure PyTorch)
│   │   ├── model.py               # DualStreamRGBDNet (ConvNeXt/ResNet + 5ch Geom + CrossModalGate + Guided 64x64 RoI)
│   │   ├── loss.py                # TAL + Smooth QFL + CIoU + Neighbor-Spillover 64x64 RoI Mask + Aux Seam
│   │   ├── segmenter.py           # DualStreamRGBDSegmenter (drop-in Phase 2A backend)
│   │   └── trainer.py             # Pipeline 2 trainer (dual modality dropout + rect multi-scale + replay)
│   ├── pipeline3/                 # Pipeline 3 encapsulated package (Ultra-Fast Cascade Hybrid, 100% BSD-3/Own IP)
│   │   ├── model.py               # HyperSegRGBDNet (ResNet + 5ch Geom + RepPAN + AIFI + DFL + Stage-2 Cascade + Stride-2/4 Mask)
│   │   ├── loss.py                # Stage-1 TAL+QFL+DFL + Stage-2 Cascade Box/IoU + Stride-2/4 Neighbor-Spillover Mask
│   │   ├── segmenter.py           # HyperSegRGBDSegmenter (auto deploy-folded FP16 Tensor-Core inference)
│   │   └── trainer.py             # Pipeline 3 trainer (15% RGB blackout + 18% depth dropout + rect multi-scale)
│   └── stages/
│       ├── segmentation.py        # Phase 2A interface: ClassAgnosticSegmenter
│       ├── rgbd_geometry.py       # Distance-invariant rel-depth/normals/3D-edges + seam split + 3D guardrails
│       ├── mask_postprocess.py    # Shared batched TTA consensus, Mask-NMS & 3D physical filtering
│       ├── rfdetr_rgbd.py         # Pipeline 1 backend: Apache 2.0 RF-DETR-Seg RGB-D
│       ├── pick_order.py          # Phase 2B interface: PickOrderSelector
│       ├── direct_visibility.py   # Phase 2B: Direct Visibility Head (3D geometric + optional neural MLP)
│       └── suction_grasp.py       # Phase 3: Centroid + PCA Surface Normal 6-DoF suction grasps
│
├── run_phase1.py                  # Phase 1 standalone hardware diagnostic (D435 + PromptDA + Quality Gate)
├── requirements.txt               # Core dependencies (Training PC & Offline Inference, Windows/Linux)
├── requirements-camera.txt        # Core + Intel RealSense SDK (pyrealsense2) for live D435 machines
├── pyproject.toml                 # Package & linter configuration (extras: [camera], [dev])
└── pyrightconfig.json             # BasedPyright / Pyright type-checking settings
```

---

## Installation (Clean Cross-Machine Setup)

Works cleanly on both **Windows 10/11** and **Linux** (RTX A4000 training PC & RTX 3060 deployment laptop) with zero C++ build-tool compilation.

### 1. Create a Python 3.11 environment

```powershell
conda create -n binpicking python=3.11 -y
conda activate binpicking
```

*(Or with standard `venv`: `python -m venv .venv` → Windows: `.venv\Scripts\Activate.ps1`, Linux: `source .venv/bin/activate`)*

### 2. Install PyTorch with CUDA FIRST (GPU machines)

Check your NVIDIA driver's supported CUDA version with `nvidia-smi`, then install the matching wheel **before** installing `requirements*.txt` so `pip` does not pull CPU-only PyTorch:

```powershell
# CUDA 12.4 (RTX 30xx / RTX A4000 / RTX 40xx, driver >= 550.54)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# OR CUDA 12.6 (newer drivers / Blackwell)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# OR CUDA 11.8 (older NVIDIA drivers >= 452.39)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

*(Skip step 2 for CPU-only testing.)*

### 3. Install project dependencies

```powershell
# On a Training PC / headless GPU server (no RealSense camera needed):
pip install -r requirements.txt

# On a Live RealSense D435 / D415 machine (adds pyrealsense2):
pip install -r requirements-camera.txt
```

*(Editable package install also supported: `pip install -e .` or `pip install -e ".[camera]"`.)*

Verify GPU & core imports:
```powershell
python -c "import torch, transformers, rfdetr, cv2, bin_picking; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), '| transformers:', transformers.__version__)"
```

---

## Quickstart: Train & Deploy From Scratch

### 1. Generate Procedural 3D Factory Training Data (100% Commercial IP)
```powershell
python generate_synthetic_boxes.py --num-train 5000 --num-val 500 --workers 8 --out data/synth_boxes
```

### 2. Train All 3 Pipelines on RTX A4000
```powershell
# Pipeline 1: Apache 2.0 RF-DETR-RGBD (7-ch RGB + Rel-Depth + 3D Normals + RGB-dropout)
python pipeline1_rfdetr.py train --train-data data/synth_boxes --variant small --epochs 35 --batch-size 8 --grad-accum 2 --out checkpoints/p1_base

# Pipeline 2: DualStream Cross-Gated RGB-D (8-ch + Guided 64x64 RoI MaskNet)
python pipeline2_dualstream.py train --train-data data/synth_boxes --variant base --epochs 40 --batch-size 8 --grad-accum 2 --out checkpoints/p2_base

# Pipeline 3: Ultra-Fast Cascade Hybrid HyperSeg-RGBD (turbo=ResNet18, base=ResNet34, pro=640x480)
python pipeline3_hyperseg.py train --train-data data/synth_boxes --variant base --epochs 40 --batch-size 8 --grad-accum 2 --out checkpoints/p3_base
```

### 3. 3-Way Head-to-Head Benchmark
```powershell
python compare_pipelines.py --p1-ckpt checkpoints/p1_base/best.pt --p2-ckpt checkpoints/p2_base/best.pt --p3-ckpt checkpoints/p3_base/best.pt --val-data data/synth_boxes --tta 4 --out outputs/compare_3way
```

### 4. On-Site Factory Commissioning & Live Deployment (RealSense D435)
```powershell
# 1-second empty-pallet reference depth calibration (eliminates pallet false positives)
python pipeline1_rfdetr.py calibrate-bg --out cell1_empty_bg.png

# 5-minute SAM 2 site capture + 50% replay-buffered fine-tune (works for all 3 pipelines)
python pipeline1_rfdetr.py onboard --site-dir data/site_cell1 --num-frames 30 --train --base-checkpoint checkpoints/p1_base/best.pt --replay-data data/synth_boxes --out-ckpt checkpoints/p1_site
python pipeline2_dualstream.py onboard --site-dir data/site_cell1 --num-frames 30 --train --base-checkpoint checkpoints/p2_base/best.pt --replay-data data/synth_boxes --out-ckpt checkpoints/p2_site
python pipeline3_hyperseg.py onboard --site-dir data/site_cell1 --num-frames 30 --train --base-checkpoint checkpoints/p3_base/best.pt --replay-data data/synth_boxes --out-ckpt checkpoints/p3_site

# Live D435 inference with 4-view TTA + 3D physical guardrails (or max-FPS --fast-seg on Pipeline 3)
python pipeline1_rfdetr.py run --weights checkpoints/p1_site/best.pt --tta 4 --bg-depth cell1_empty_bg.png
python pipeline2_dualstream.py run --weights checkpoints/p2_site/best.pt --tta 4 --bg-depth cell1_empty_bg.png
python pipeline3_hyperseg.py run --weights checkpoints/p3_site/best.pt --fast-seg
```

### Phase 1 Hardware Diagnostic Only
```powershell
# Phase 1 only (RealSense D435 Capture -> PromptDA Depth Repair -> Quality Gate)
python run_phase1.py
```

### Multi-pose use (production)
```python
from bin_picking import PipelineConfig, Roadmap1Pipeline

with Roadmap1Pipeline(PipelineConfig()) as pipe:   # camera + models start once
    pipe.warmup(full_pipeline=True)
    for pose in poses:
        robot.move_and_wait(pose)                  # robot must be stationary
        result = pipe.run_once()                   # flush + burst + depth + seg + rank + grasp
        if result.best_grasp is not None:
            print(result.best_grasp.position_cam_m, result.best_grasp.normal_cam)
```

---

## Roadmap Status

- [x] **Phase 1:** Eye-in-Hand RealSense D435 Stop-and-Shoot capture + PromptDA depth repair + CPC/consistency quality gate
- [x] **Phase 2:** Three commercial-safe RGB-D carton segmentation pipelines (**Pipeline 1: RF-DETR-RGBD**, **Pipeline 2: DualStream-RGBD**, **Pipeline 3: HyperSeg-RGBD**) + shared 3D guardrails & **Direct Visibility Head** pick-order selection
- [x] **Phase 3:** Centroid + PCA surface normal 6-DoF suction grasp synthesis + contact-patch quality gating + optional Hand-Eye (`base_T_ee @ ee_T_cam`) transform
