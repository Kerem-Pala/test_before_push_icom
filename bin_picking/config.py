"""Configuration dataclasses implementing Intel D435 BKM & Roadmap 1 defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CameraConfig:
    """Eye-in-Hand Intel RealSense D435 Stop-and-Shoot configuration.

    Defaults follow Intel BKM & Roadmap 1:
    - 848x480 @ 30 fps (optimal balance of Min-Z ~17.7 cm and 0.90 mm RMS @ 0.5 m)
    - Disparity Shift = 0 for global 55-85 cm scanning
    - Gain = 16 (minimum electronic noise): fixed gain in manual-exposure mode, or
      used as the auto-exposure gain ceiling when auto-exposure is active
    - IR projector active (150 mW nominal)
    - Stationary burst temporal filtering (reset per capture) + spatial (delta 4-8)
      + hole filling BEFORE rs.align(rs.stream.color)
    - Pipeline is kept streaming between captures; stale frames queued while the
      robot was moving are flushed before every Stop-and-Shoot burst
    """

    width: int = 848
    height: int = 480
    color_width: Optional[int] = None  # Defaults to width if None
    color_height: Optional[int] = None  # Defaults to height if None
    fps: int = 30
    serial_number: Optional[str] = None

    # Stop-and-Shoot exposure & stabilization
    auto_adapt_usb2: bool = True  # Auto-adjust resolution, FPS, burst & warmup on USB 2.x links
    warmup_frames: int = 20  # Wait for auto-exposure stabilization once, at stream start
    settle_frames: int = 2  # Frames discarded after flushing the queue (motion-blur guard)
    temporal_burst_frames: int = 6  # Fresh temporal filter burst while stationary
    frame_timeout_ms: int = 5000

    # Sensor tuning (PDF Section 3 & 4)
    # Manual exposure: fixed gain. Auto exposure: AE gain ceiling (needs FW >= 5.13).
    depth_gain: float = 16.0
    depth_exposure_us: Optional[float] = None  # None -> keep auto-exposure active
    enable_ir_projector: bool = True
    laser_power_mw: float = 150.0  # Nominal 150 mW for non-patterned boxes / low light
    disparity_shift: int = 0  # 0 for global 55-85 cm scan; >0 only for 20-35 cm stop
    depth_units_m: Optional[float] = None  # None -> default 1 mm; set 0.0001 (100 um) for close range

    # Post-processing filters (applied BEFORE rs.align)
    enable_spatial_filter: bool = True
    spatial_magnitude: float = 2.0
    spatial_smooth_alpha: float = 0.5
    spatial_smooth_delta: float = 6.0  # PDF spec: delta = 4-8
    enable_temporal_filter: bool = True
    temporal_smooth_alpha: float = 0.4
    temporal_smooth_delta: float = 20.0
    enable_hole_filling: bool = True
    # 0 = fill from left, 1 = farthest from around, 2 = nearest from around.
    # Nearest is the collision-conservative choice: voids at carton edges are filled
    # with the closer surface instead of making edges look deeper than they are.
    hole_filling_mode: int = 2


@dataclass
class DepthRepairConfig:
    """Configuration for PromptDA (Apache 2.0, Hugging Face transformers)."""

    model_id: str = "depth-anything/prompt-depth-anything-vits-hf"
    device: str = "auto"  # "auto", "cuda", or "cpu"
    use_filtered_prompt: bool = True  # Use post-processed D435 depth as prompt
    use_fp16_on_cuda: bool = False  # Keep fp32 by default for metric accuracy stability
    # PromptDA has no validity mask: every prompt pixel is treated as a real
    # measurement (0 = "0 m"). Voids are therefore filled before inference.
    min_depth_m: float = 0.10  # Readings below this are sensor noise -> treated as voids
    max_depth_m: float = 5.0  # Far readings are clipped (not zeroed) to this value
    # PromptDA was trained with low-res LiDAR prompts (256x192). The prompt is
    # downsampled with validity-aware averaging to this long side (None = keep size).
    prompt_long_side: Optional[int] = 256
    # Minimum fraction of valid prompt pixels required for a metric repair.
    min_prompt_valid_ratio: float = 0.01


@dataclass
class QualityGateConfig:
    """Thresholds for Contact Patch Completeness (CPC) and D435 optical sweet spot."""

    min_valid_cpc_ratio: float = 0.30  # PDF spec: <30% triggers neural repair / NBV warning
    min_safe_distance_m: float = 0.50  # D435 lens focus sweet spot starts at 50 cm
    ideal_max_distance_m: float = 0.85  # Recommended global scan ceiling (55-85 cm)
    min_valid_depth_m: float = 0.15
    max_valid_depth_m: float = 4.00

    # Repair consistency vs. raw sensor measurements (detects hallucinated depth).
    # A pixel is inconsistent if |repaired - raw| > abs_tol + rel_tol * raw.
    consistency_abs_tol_m: float = 0.02
    consistency_rel_tol: float = 0.03
    max_inconsistent_ratio: float = 0.20
    min_consistency_pixels: int = 500  # Skip the check when too few raw pixels exist
    # Plausibility inside raw voids (where consistency cannot be measured): repaired
    # pixels closer than (raw 1st percentile - margin) are treated as hallucinated.
    implausible_near_margin_m: float = 0.10
    max_implausible_ratio: float = 0.05


@dataclass
class SegmentationConfig:
    """Configuration for Phase 2A carton instance segmentation.

    Supports three commercially safe backends (select via ``backend``):
    - ``"rfdetr_rgbd"`` (Pipeline 1, Apache 2.0): Fine-tuned RF-DETR-Seg (DINOv2)
      with distance-invariant RGB-D / surface-normal fusion + 3D guardrails.
    - ``"dualstream_rgbd"`` (Pipeline 2, BSD-3/MIT/Own IP): Dual-Stream Cross-Gated
      ConvNeXt/ResNet34 RGB + 5-ch Pure-Geometry Multi-Scale Prototype Segmenter.
    - ``"uois"`` (MIT): Zero-shot UOIS-Net-3D (DSN + Mean-Shift + RRN).
    """

    backend: str = "rfdetr_rgbd"  # "rfdetr_rgbd" (P1), "dualstream_rgbd" (P2), or "uois"

    # --- Pipeline 2 Dual-Stream Cross-Gated RGB-D settings ---
    dualstream_variant: str = "base"  # "lite" (ResNet34 ~11ms), "base" (ConvNeXt-Tiny ~16ms), "large" (ConvNeXt-Small)
    dualstream_checkpoint: Optional[str] = None  # Path to trained Pipeline 2 best.pt
    dualstream_input_hw: Optional[tuple[int, int]] = None  # None -> checkpoint / default (480, 640)
    dualstream_box_nms_iou: float = 0.55  # Box-level NMS threshold before Mask-NMS

    # --- Apache 2.0 RF-DETR-RGBD settings ---
    rfdetr_variant: str = "small"  # "nano" (312px), "small" (384px), "medium" (432px), "large" (504px)
    rfdetr_checkpoint: Optional[str] = None  # Path to trained best.pt (None -> COCO zero-shot fallback)
    rfdetr_resolution: Optional[int] = None  # None -> variant default
    geometry_mode: str = "rgbd_geom"  # "rgb" (3ch), "rgbd_rel" (4ch), "rgbd_geom" (7ch, recommended)
    rel_depth_clip_m: float = 0.15  # Clip range for distance-invariant local relative depth
    score_threshold: float = 0.45  # Confidence threshold for keeping detections
    mask_nms_iou: float = 0.65  # Deduplicate overlapping query masks
    use_amp_on_cuda: bool = True  # Use bf16/fp16 autocast on RTX 3060 / A4000
    tta_views: int = 1  # Stop-and-Shoot multi-view TTA: 1 (fast), 2 (+hflip), or 4 (all flips)
    tta_min_votes: Optional[int] = None  # None -> 1 for <=2 views, 2 for 4 views (kills background FPs)

    # --- Zero-training 3D Seam Splitting, Rim Trimming & Factory Physical Guardrails ---
    enable_seam_split: bool = True  # Split merged stacked layers with > 2.5 cm internal step
    trim_deeper_bleed: bool = True  # Strip mask rim bleeding across depth cliffs onto pallet/floor
    seam_split_depth_step_m: float = 0.025  # Depth cliff threshold (2.5 cm)
    enable_3d_physics_filter: bool = True  # Reject pallets, walls, floors & clutter by 3D physics
    min_box_depth_m: float = 0.20  # Reject camera-lens noise closer than 20 cm
    max_box_depth_m: float = 2.50  # Reject far warehouse walls / background beyond 2.5 m
    min_box_side_m: float = 0.06  # Reject thin slats, rails, and labels (< 6 cm)
    max_box_side_m: float = 0.85  # Reject full wooden pallets / floor slabs (> 85 cm)
    min_box_area_m2: float = 0.004  # Reject tiny fragments (< 40 cm^2)
    max_box_area_m2: float = 0.65  # Reject pallet-sized / floor-sized regions (> 0.65 m^2)
    max_mask_depth_iqr_m: float = 0.35  # Reject slatted pallets / hollow clutter with wide depth spread
    background_depth_path: Optional[str] = None  # Optional 16-bit mm PNG of empty pallet/conveyor
    bg_height_margin_m: float = 0.025  # Mask must rise >= 2.5 cm above recorded empty-pallet depth
    roi_polygon_norm: Optional[list[tuple[float, float]]] = None  # Optional normalized 2D pallet ROI

    # --- MIT UOIS-Net-3D settings (used when backend="uois") ---
    checkpoint_dir: str = "checkpoints/uois"
    dsn_checkpoint: str = "DepthSeedingNetwork_3D_TOD_checkpoint.pth"
    rrn_checkpoint: str = "RRN_OID_checkpoint.pth"
    auto_download: bool = True  # Download official MIT weights archive if missing
    device: str = "auto"  # "auto", "cuda", or "cpu"
    feature_dim: int = 64  # Must match official checkpoints (64)

    # Working resolution: UOIS-Net-3D was trained at 480x640 with 4x 2x2 pooling (stride 16).
    # Standard RealSense 640x480 & 848x480 run at native resolution (no scaling).
    processing_height: Optional[int] = 480
    use_repaired_depth: bool = True  # Feed PromptDA repaired depth (falls back to filtered if False)
    use_rrn: bool = True  # Run RGB Region Refinement Network on DSN crops

    # DSN 3D Mean-Shift clustering parameters (chrisdxie/uois defaults)
    max_gms_iters: int = 10
    epsilon: float = 0.05  # Connected-component merge distance in meters (5 cm)
    sigma: float = 0.02  # Gaussian bandwidth in meters (2 cm)
    num_seeds: int = 200
    subsample_factor: int = 5
    min_pixels_thresh: int = 500  # Minimum object area at processing resolution
    random_seed: Optional[int] = 0  # Deterministic seed selection (None for stochastic)

    # Initial Mask Processor (IMP) & RRN crop refinement parameters
    padding_percentage: float = 0.25
    rrn_input_size: int = 224
    rrn_threshold: float = 0.5
    rrn_batch_size: int = 20
    use_open_close_morphology: bool = True
    open_close_ksize: int = 9
    use_largest_connected_component: bool = True
    final_close_morphology: Optional[bool] = None  # None -> auto ('TableTop_v5' in rrn_checkpoint)

    # Cardboard pallet fallback: if DSN classifies a wall-to-wall box layer as table
    # and finds 0 object pixels, optionally cluster table+object pixels above min_depth.
    fallback_include_table_if_empty: bool = False


@dataclass
class PickOrderConfig:
    """Configuration for Phase 2B: Direct Visibility Head pick-order selection."""

    # "auto": uses neural DirectVisibilityHead if weights_path is set, else geometric 3D visibility.
    # "geometric": zero-training 3D boundary occlusion + top-layer + solidity estimator.
    # "neural": requires weights_path to a trained DirectVisibilityHead checkpoint.
    mode: str = "auto"
    weights_path: Optional[str] = None
    device: str = "auto"

    # 3D boundary occlusion test (carton j occludes carton i if z_j < z_i - margin)
    depth_occlusion_margin_m: float = 0.015  # 1.5 cm step indicates overlapping box
    boundary_dilation_px: int = 5  # Exterior neighborhood width around each mask boundary
    top_layer_band_m: float = 0.03  # Boxes within 3 cm of the topmost depth tie on layer height

    # Score weights (normalized internally)
    weight_unoccluded: float = 0.45  # Primary: unpinned / unoccluded boundary fraction
    weight_top_layer: float = 0.35  # Top-layer preference for neatly stacked boxes
    weight_solidity: float = 0.15  # Rectangularity/convexity of the exposed box face
    weight_fov_margin: float = 0.05  # Soft preference against image-border-truncated boxes

    min_valid_depth_m: float = 0.15
    max_valid_depth_m: float = 4.00
    min_instance_pixels: int = 200  # Ignore tiny spurious masks when ranking
    # Optional 4x4 homogeneous transform ee_T_cam (camera frame in end-effector frame)
    # Used together with frame.robot_pose_base_T_ee to rank top layer by true base +Z height.
    hand_eye_ee_T_cam: Optional[list[list[float]]] = None


@dataclass
class SuctionGraspConfig:
    """Configuration for Phase 3: Centroid + Surface Normal suction grasp synthesis.

    Designed for decently stacked cardboard cartons (no heavy Seg2Grasp RANSAC needed):
    finds a collision-safe interior centroid on each top face, estimates the surface
    normal via outlier-trimmed local PCA, and checks planarity + raw contact-patch CPC.
    """

    suction_cup_radius_m: float = 0.025  # 50 mm diameter suction cup (25 mm radius)
    patch_radius_scale: float = 1.4  # Normal-fitting patch = 1.4x cup radius (capped inside mask)
    min_patch_radius_m: float = 0.020  # Minimum 20 mm radius for stable normal PCA
    min_patch_points: int = 30  # Minimum 3D points required in the contact patch
    outlier_thresh_m: float = 0.015  # Drop points > 15 mm from initial plane before refit

    # Contact-patch quality gates
    max_planarity_rmse_m: float = 0.008  # 8 mm RMS flatness threshold for vacuum seal
    # Optional hard floor on *raw* D435 CPC under the suction cup (0.0 allows PromptDA-repaired
    # glossy/tape patches to pass while still reporting raw patch_cpc on every SuctionPose).
    min_patch_cpc: float = 0.0
    min_repaired_patch_cpc: float = 0.85  # Repaired depth must cover >=85% of cup footprint
    max_tilt_deg: float = 45.0  # Reject steep side walls (0 deg = facing camera)
    min_clearance_ratio: float = 0.70  # Inscribed mask radius >= 0.7 * cup radius
    min_valid_depth_m: float = 0.15
    max_valid_depth_m: float = 4.00
    require_metric_depth: bool = True  # Refuse grasping if PromptDA fell back to relative depth

    # Optional 4x4 homogeneous transform ee_T_cam for computing pose_base_T_grasp
    hand_eye_ee_T_cam: Optional[list[list[float]]] = None


@dataclass
class PipelineConfig:
    """Top-level Roadmap 1 configuration (Phase 1 + Phase 2 + Phase 3)."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    depth_repair: DepthRepairConfig = field(default_factory=DepthRepairConfig)
    quality_gate: QualityGateConfig = field(default_factory=QualityGateConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    pick_order: PickOrderConfig = field(default_factory=PickOrderConfig)
    suction_grasp: SuctionGraspConfig = field(default_factory=SuctionGraspConfig)
