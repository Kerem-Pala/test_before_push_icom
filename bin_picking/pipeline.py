"""Roadmap 1 Production Pipeline orchestrator (Phase 1 + Phase 2 + Phase 3)."""

from __future__ import annotations

import logging
from types import TracebackType
from typing import Optional, Type

from bin_picking.camera.base import DepthCamera
from bin_picking.camera.realsense_d435 import RealSenseD435Camera
from bin_picking.config import PipelineConfig
from bin_picking.depth_repair.base import DepthRepairModel
from bin_picking.depth_repair.promptda_hf import PromptDADepthRepair
from bin_picking.quality.depth_metrics import evaluate_depth_quality
from bin_picking.stages.direct_visibility import DirectVisibilityPickOrder
from bin_picking.stages.pick_order import PickOrderSelector
from bin_picking.stages.rfdetr_rgbd import RFDETRRGBDSegmenter
from bin_picking.stages.segmentation import ClassAgnosticSegmenter
from bin_picking.stages.suction_grasp import (
    CentroidNormalSuctionSynthesizer,
    SuctionGraspSynthesizer,
)
from bin_picking.stages.uois_net_3d import UOISNet3DSegmenter
from bin_picking.types import DepthRepairResult, Phase1Output, RGBDFrame, Roadmap1Output

logger = logging.getLogger(__name__)

_DEFAULT_WARMUP_HW = (480, 640)


class Roadmap1Pipeline:
    """Windows-native complete Roadmap 1 bin-picking pipeline.

    Stages:
        Phase 1  : RealSense Stop-and-Shoot Capture -> PromptDA Depth Repair -> Quality Gate
        Phase 2A : UOIS-Net-3D Class-Agnostic RGB-D Instance Segmentation
        Phase 2B : Direct Visibility Head Top-Layer Pick-Order Selection
        Phase 3  : Centroid + Surface Normal 6-DoF Suction Grasp Synthesis

    The camera stream and neural models stay alive between captures, so per-pick cost
    is only the stale-frame flush, stationary burst, and inference. Use as a context
    manager (or call ``start()``/``stop()``)::

        with Roadmap1Pipeline(cfg) as pipe:
            for pose in poses:
                robot.move_and_wait(pose)
                result = pipe.run_once()
                if result.best_grasp is not None:
                    robot.pick(result.best_grasp)
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        camera: Optional[DepthCamera] = None,
        depth_repair: Optional[DepthRepairModel] = None,
        segmenter: Optional[ClassAgnosticSegmenter] = None,
        pick_order: Optional[PickOrderSelector] = None,
        grasp_synthesizer: Optional[SuctionGraspSynthesizer] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.camera = camera or RealSenseD435Camera(self.config.camera)
        self.depth_repair = depth_repair or PromptDADepthRepair(self.config.depth_repair)

        # Phase 2 & 3 stages (instantiated lazily on run_once() so Phase-1-only runs
        # never trigger UOIS-Net-3D checkpoint download/loading)
        self.segmenter = segmenter
        self.pick_order = pick_order
        self.grasp_synthesizer = grasp_synthesizer

        self._camera_started = False
        self._phase1_warmed_up = False
        self._full_warmed_up = False

    def _ensure_full_stages(self) -> None:
        if self.pick_order is None:
            self.pick_order = DirectVisibilityPickOrder(self.config.pick_order)
        if self.segmenter is None:
            backend = self.config.segmentation.backend.lower()
            if backend == "rfdetr_rgbd":
                self.segmenter = RFDETRRGBDSegmenter(self.config.segmentation)
            elif backend == "dualstream_rgbd":
                from bin_picking.pipeline2.segmenter import DualStreamRGBDSegmenter

                self.segmenter = DualStreamRGBDSegmenter(self.config.segmentation)
            elif backend == "uois":
                need_features = bool(getattr(self.pick_order, "uses_neural_head", False))
                self.segmenter = UOISNet3DSegmenter(
                    self.config.segmentation,
                    export_dsn_features=need_features,
                )
            else:
                raise ValueError(
                    f"Unknown segmentation backend {backend!r}; expected 'rfdetr_rgbd', 'dualstream_rgbd', or 'uois'."
                )
        if self.grasp_synthesizer is None:
            self.grasp_synthesizer = CentroidNormalSuctionSynthesizer(self.config.suction_grasp)

    def start(
        self,
        warmup_inference: bool = True,
        full_pipeline: bool = False,
        skip_depth_repair: bool = False,
    ) -> None:
        """Start the camera stream (once) and prime active neural models."""
        if not self._camera_started:
            self.camera.start()
            self._camera_started = True
        self.warmup(
            run_inference=warmup_inference,
            full_pipeline=full_pipeline,
            skip_depth_repair=skip_depth_repair,
        )

    def warmup(
        self,
        run_inference: bool = True,
        full_pipeline: bool = False,
        skip_depth_repair: bool = False,
    ) -> None:
        """Preload weights and (optionally) run a dummy inference at the camera's frame size
        so the first real frame does not pay CUDA init / cuDNN autotune costs."""
        intr = self.camera.intrinsics
        image_hw = (intr.height, intr.width) if intr is not None else _DEFAULT_WARMUP_HW

        if not skip_depth_repair and not self._phase1_warmed_up:
            if run_inference:
                self.depth_repair.warmup(image_hw)
                self._phase1_warmed_up = True
            else:
                self.depth_repair.load()

        if full_pipeline and not self._full_warmed_up:
            self._ensure_full_stages()
            assert self.segmenter is not None and self.pick_order is not None
            if run_inference:
                self.segmenter.warmup(image_hw)
                self.pick_order.load()
                self._full_warmed_up = True
            else:
                self.segmenter.load()
                self.pick_order.load()

    def stop(self) -> None:
        """Stop the camera stream and release the device."""
        if self._camera_started:
            try:
                self.camera.stop()
            finally:
                self._camera_started = False

    def __enter__(self) -> Roadmap1Pipeline:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.stop()

    def capture_and_repair_once(self, skip_depth_repair: bool = False) -> Phase1Output:
        """Run Phase 1 end-to-end for a single stationary frame.

        Starts the camera lazily if needed and leaves it streaming for the next call;
        call ``stop()`` (or use the pipeline as a context manager) when finished.
        """
        if not self._camera_started:
            self.camera.start()
            self._camera_started = True
        frame = self.camera.capture_frame()
        if skip_depth_repair:
            repair = DepthRepairResult(
                repaired_depth_m=frame.filtered_depth_m.copy(),
                model_id="bypass(filtered_depth)",
                device="cpu",
                inference_ms=0.0,
                total_ms=0.0,
                is_metric=True,
                prompt_valid_ratio=1.0,
            )
        else:
            self.depth_repair.load()
            repair = self.depth_repair.repair(frame)
        quality = evaluate_depth_quality(frame, repair, self.config.quality_gate)
        return Phase1Output(frame=frame, repair=repair, quality=quality)

    def process_frame(self, frame: RGBDFrame, skip_depth_repair: bool = False) -> Roadmap1Output:
        """Run complete Roadmap 1 (Phases 1 -> 2 -> 3) on an already-captured RGBDFrame."""
        self._ensure_full_stages()
        assert self.segmenter is not None
        assert self.pick_order is not None
        assert self.grasp_synthesizer is not None

        if skip_depth_repair:
            repair = DepthRepairResult(
                repaired_depth_m=frame.filtered_depth_m.copy(),
                model_id="bypass(filtered_depth)",
                device="cpu",
                inference_ms=0.0,
                total_ms=0.0,
                is_metric=True,
                prompt_valid_ratio=float((frame.filtered_depth_m > 0.0).mean()),
            )
        else:
            self.depth_repair.load()
            repair = self.depth_repair.repair(frame)

        quality = evaluate_depth_quality(frame, repair, self.config.quality_gate)
        segmentation = self.segmenter.segment(frame, repair)
        pick_order = self.pick_order.rank(frame, repair, segmentation)
        suction_poses = self.grasp_synthesizer.synthesize(frame, repair, segmentation, pick_order)

        return Roadmap1Output(
            frame=frame,
            repair=repair,
            quality=quality,
            segmentation=segmentation,
            pick_order=pick_order,
            suction_poses=suction_poses,
        )

    def run_once(self, skip_depth_repair: bool = False) -> Roadmap1Output:
        """Capture one stationary frame and execute complete Roadmap 1 (Phases 1 -> 2 -> 3)."""
        if not self._camera_started:
            self.camera.start()
            self._camera_started = True
        frame = self.camera.capture_frame()
        return self.process_frame(frame, skip_depth_repair=skip_depth_repair)
