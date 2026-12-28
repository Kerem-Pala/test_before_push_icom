"""Intel RealSense D435 Eye-in-Hand Stop-and-Shoot capture implementation."""

from __future__ import annotations

import logging
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from bin_picking.camera.base import DepthCamera
from bin_picking.config import CameraConfig
from bin_picking.types import CameraIntrinsics, RGBDFrame

logger = logging.getLogger(__name__)


class RealSenseD435Camera(DepthCamera):
    """Eye-in-Hand Intel RealSense D435 capture following Intel BKM & Roadmap 1.

    Key hardware disciplines implemented:
    1. 848x480 @ 30 fps default (Intel optimal point for Min-Z and RMS noise).
    2. Stop-and-Shoot capture: the stream stays running between poses; queued
       frames are flushed and a fresh Temporal Filter is instantiated per
       stationary burst to avoid motion ghosting between robot poses.
    3. Post-processing filters (Disparity -> Spatial [delta 4-8] -> Temporal ->
       Depth -> Hole Filling) executed BEFORE rs.align(rs.stream.color).
    4. Active IR projector (150 mW nominal), low gain (16: fixed in manual exposure,
       AE gain ceiling in auto exposure), and Disparity Shift = 0.
    """

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self._rs: Any = None
        self._pipeline: Any = None
        self._profile: Any = None
        self._align: Any = None
        self._depth_scale: float = 0.001
        self._intrinsics: Optional[CameraIntrinsics] = None
        self._started: bool = False
        self._device_name: str = "RealSense"
        self._serial: Optional[str] = self.config.serial_number
        self._usb_type: str = "Unknown"
        self._is_usb2: bool = False
        self._effective_fps: int = self.config.fps
        self._effective_burst_frames: int = self.config.temporal_burst_frames
        self._effective_timeout_ms: int = self.config.frame_timeout_ms

    @property
    def intrinsics(self) -> Optional[CameraIntrinsics]:
        return self._intrinsics

    @property
    def is_started(self) -> bool:
        return self._started

    def start(self) -> None:
        if self._started:
            return

        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ImportError(
                "pyrealsense2 is not installed. Install it in your active environment "
                "with: pip install pyrealsense2"
            ) from exc

        self._rs = rs
        self._select_device()

        self._pipeline = rs.pipeline()
        rs_cfg, chosen_profile = self._resolve_stream_config()

        self._profile = self._pipeline.start(rs_cfg)
        try:
            self._finish_start(chosen_profile)
        except BaseException:
            # Never leave the device streaming (and locked) after a failed start
            try:
                self._pipeline.stop()
            except Exception as stop_exc:  # pragma: no cover - best effort cleanup
                logger.debug("Pipeline stop after failed start raised: %s", stop_exc)
            self._pipeline = None
            self._profile = None
            raise

    def _finish_start(self, chosen_profile: str) -> None:
        rs = self._rs
        self._align = rs.align(rs.stream.color)

        device = self._profile.get_device()
        self._configure_sensors(device)

        depth_sensor = device.first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_stream = self._profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self._intrinsics = CameraIntrinsics(
            width=intr.width,
            height=intr.height,
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.ppx),
            cy=float(intr.ppy),
            depth_scale=self._depth_scale,
        )

        self._effective_fps = int(depth_stream.fps())
        if self._is_usb2 and self.config.auto_adapt_usb2:
            # Scale warmup & burst to stay snappy at lower USB 2.x frame rates (6-15 fps)
            effective_warmup = max(6, min(self.config.warmup_frames, int(round(self._effective_fps * 0.6))))
            self._effective_burst_frames = max(3, min(self.config.temporal_burst_frames, 4))
            self._effective_timeout_ms = max(self.config.frame_timeout_ms, 8000)
            logger.info(
                "USB %s auto-adaptation active | warmup=%d frames | burst=%d frames | timeout=%d ms",
                self._usb_type,
                effective_warmup,
                self._effective_burst_frames,
                self._effective_timeout_ms,
            )
        else:
            effective_warmup = max(0, self.config.warmup_frames)
            self._effective_burst_frames = max(1, self.config.temporal_burst_frames)
            self._effective_timeout_ms = self.config.frame_timeout_ms

        # Let auto-exposure / IR projector stabilize while stationary (once per stream start;
        # the pipeline then keeps streaming between captures so AE stays converged)
        for _ in range(effective_warmup):
            self._pipeline.wait_for_frames(self._effective_timeout_ms)

        self._started = True
        logger.info(
            "RealSense started | %s (USB %s) | Depth: %dx%d@%dfps | Color: %dx%d@%dfps | depth_scale=%.6f m | (%s)",
            self._device_name,
            self._usb_type,
            depth_stream.width(),
            depth_stream.height(),
            depth_stream.fps(),
            intr.width,
            intr.height,
            color_stream.fps(),
            self._depth_scale,
            chosen_profile,
        )

    def _select_device(self) -> None:
        """Pick the target device, pin its serial so the pipeline opens the same one, and log it."""
        rs = self._rs
        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) == 0:
            raise RuntimeError(
                "No Intel RealSense device detected. Check USB connection and Windows Device Manager."
            )

        dev = devices[0]
        if self.config.serial_number:
            matched = [
                d
                for d in devices
                if d.supports(rs.camera_info.serial_number)
                and d.get_info(rs.camera_info.serial_number) == self.config.serial_number
            ]
            if not matched:
                raise RuntimeError(
                    f"RealSense serial '{self.config.serial_number}' not found among connected devices."
                )
            dev = matched[0]
        elif len(devices) > 1:
            logger.warning(
                "%d RealSense devices connected and no serial_number configured; using the first one.",
                len(devices),
            )

        name = dev.get_info(rs.camera_info.name) if dev.supports(rs.camera_info.name) else "Unknown"
        serial = (
            dev.get_info(rs.camera_info.serial_number)
            if dev.supports(rs.camera_info.serial_number)
            else "Unknown"
        )
        usb_type = (
            dev.get_info(rs.camera_info.usb_type_descriptor)
            if dev.supports(rs.camera_info.usb_type_descriptor)
            else "Unknown"
        )
        fw = (
            dev.get_info(rs.camera_info.firmware_version)
            if dev.supports(rs.camera_info.firmware_version)
            else "Unknown"
        )
        self._device_name = str(name)
        self._serial = str(serial) if serial != "Unknown" else self.config.serial_number
        self._usb_type = str(usb_type)
        self._is_usb2 = self._usb_type.startswith("2.")

        logger.info("Detected %s (S/N: %s, FW: %s, USB: %s)", name, serial, fw, usb_type)
        if self._is_usb2:
            logger.warning(
                "RealSense is connected over USB %s (not USB 3.x). %s",
                usb_type,
                "Auto-adapting stream profile, warmup, and burst settings for USB 2.x."
                if self.config.auto_adapt_usb2
                else "USB 2.x auto-adaptation is disabled; trying requested profile first.",
            )

    def _resolve_stream_config(self) -> tuple[Any, str]:
        """Select optimal stream profile, automatically adapting when on USB 2.x."""
        rs = self._rs
        cw = self.config.color_width or self.config.width
        ch = self.config.color_height or self.config.height
        fps = self.config.fps

        # (depth_w, depth_h, color_w, color_h, fps, label)
        if self._is_usb2 and self.config.auto_adapt_usb2:
            # Prefer highest-quality USB 2.x profiles directly (D415 / D435)
            candidates: list[tuple[int, int, int, int, int, str]] = [
                (640, 480, 640, 480, 15, "USB 2.x optimal 640x480 @15fps"),
                (480, 270, 640, 480, 15, "USB 2.x 480x270(D)/640x480(C) @15fps"),
                (424, 240, 424, 240, 30, "USB 2.x 424x240 @30fps"),
                (424, 240, 424, 240, 15, "USB 2.x 424x240 @15fps"),
                (640, 480, 640, 480, 6, "USB 2.x low-bandwidth 640x480 @6fps"),
            ]
        else:
            candidates = [
                (self.config.width, self.config.height, cw, ch, fps, "requested"),
                (self.config.width, self.config.height, 640, 480, fps, "optimal-depth + 640x480 color"),
                (self.config.width, self.config.height, 640, 480, 15, "optimal-depth + 640x480 @15fps"),
                (640, 480, 640, 480, 30, "640x480 @30fps fallback"),
                (640, 480, 640, 480, 15, "USB 2.x 640x480 @15fps fallback"),
                (424, 240, 424, 240, 30, "USB 2.x 424x240 @30fps fallback"),
                (424, 240, 424, 240, 15, "USB 2.x 424x240 @15fps fallback"),
            ]

        wrapper = rs.pipeline_wrapper(self._pipeline)
        seen: set[tuple[int, int, int, int, int]] = set()

        for dw, dh, col_w, col_h, f, label in candidates:
            key = (dw, dh, col_w, col_h, f)
            if key in seen:
                continue
            seen.add(key)

            cfg = rs.config()
            if self._serial:
                cfg.enable_device(self._serial)
            cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, f)
            cfg.enable_stream(rs.stream.color, col_w, col_h, rs.format.rgb8, f)

            if cfg.can_resolve(wrapper):
                if self._is_usb2 and self.config.auto_adapt_usb2:
                    logger.info(
                        "USB %s profile selected: '%s' (%dx%d(D) / %dx%d(C) @ %dfps).",
                        self._usb_type,
                        label,
                        dw,
                        dh,
                        col_w,
                        col_h,
                        f,
                    )
                elif label != "requested":
                    logger.warning(
                        "Requested %dx%d(D)/%dx%d(C)@%dfps not supported on current USB link; "
                        "using fallback '%s' (%dx%d(D)/%dx%d(C)@%dfps).",
                        self.config.width,
                        self.config.height,
                        cw,
                        ch,
                        fps,
                        label,
                        dw,
                        dh,
                        col_w,
                        col_h,
                        f,
                    )
                return cfg, label

        # Last resort: let librealsense auto-select default resolution/fps with z16 + rgb8
        auto_cfg = rs.config()
        if self._serial:
            auto_cfg.enable_device(self._serial)
        auto_cfg.enable_stream(rs.stream.depth, rs.format.z16)
        auto_cfg.enable_stream(rs.stream.color, rs.format.rgb8)
        if auto_cfg.can_resolve(wrapper):
            logger.warning("Using librealsense auto-selected default Depth + Color stream profiles.")
            return auto_cfg, "auto-default"

        raise RuntimeError(
            "Could not resolve any Depth + Color stream profile on the connected RealSense device. "
            "Make sure Intel RealSense Viewer or another app is not holding the camera, "
            "and check USB connection."
        )

    def _safe_set_option(self, sensor: Any, option: Any, value: float, name: str) -> bool:
        if option is None or not sensor.supports(option):
            logger.debug("Sensor does not support option '%s'; skipping.", name)
            return False
        try:
            opt_range = sensor.get_option_range(option)
            clamped = max(opt_range.min, min(opt_range.max, float(value)))
            sensor.set_option(option, clamped)
            return True
        except Exception as exc:
            logger.warning("Could not set sensor option '%s' to %s: %s", name, value, exc)
            return False

    def _configure_sensors(self, device: Any) -> None:
        rs = self._rs
        depth_sensor = device.first_depth_sensor()

        # IR projector (150 mW nominal for non-patterned cartons & low-light bins)
        self._safe_set_option(
            depth_sensor,
            rs.option.emitter_enabled,
            1.0 if self.config.enable_ir_projector else 0.0,
            "emitter_enabled",
        )
        if self.config.enable_ir_projector:
            self._safe_set_option(
                depth_sensor,
                rs.option.laser_power,
                self.config.laser_power_mw,
                "laser_power",
            )

        # Exposure & Gain (PDF Section 4: Gain = 16 minimizes electronic noise)
        if self.config.depth_exposure_us is not None:
            self._safe_set_option(depth_sensor, rs.option.enable_auto_exposure, 0.0, "auto_exposure")
            self._safe_set_option(depth_sensor, rs.option.gain, self.config.depth_gain, "gain")
            self._safe_set_option(
                depth_sensor,
                rs.option.exposure,
                self.config.depth_exposure_us,
                "exposure",
            )
        else:
            self._safe_set_option(depth_sensor, rs.option.enable_auto_exposure, 1.0, "auto_exposure")
            # With AE active the firmware controls gain, so a plain gain write is ignored.
            # Cap AE gain instead (FW >= 5.13 / librealsense >= 2.50) to keep noise low.
            toggle_opt = getattr(rs.option, "auto_gain_limit_toggle", None)
            limit_opt = getattr(rs.option, "auto_gain_limit", None)
            if toggle_opt is not None:
                self._safe_set_option(depth_sensor, toggle_opt, 1.0, "auto_gain_limit_toggle")
            if self._safe_set_option(depth_sensor, limit_opt, self.config.depth_gain, "auto_gain_limit"):
                logger.info("Auto-exposure active; AE gain capped at %.0f.", self.config.depth_gain)
            else:
                logger.warning(
                    "Auto-exposure active and this device/firmware cannot cap AE gain; "
                    "depth_gain=%.0f is NOT applied. Set depth_exposure_us for fixed gain.",
                    self.config.depth_gain,
                )

        # Optional sub-mm depth units (e.g., 100 um for dedicated close-range verification)
        if self.config.depth_units_m is not None:
            self._safe_set_option(
                depth_sensor,
                rs.option.depth_units,
                self.config.depth_units_m,
                "depth_units",
            )

        # Disparity Shift via Advanced Mode (PDF Section 3: Shift = 0 for global scan)
        try:
            adv_mode = rs.rs400_advanced_mode(device)
            if adv_mode.is_enabled():
                depth_table = adv_mode.get_depth_table()
                depth_table.disparityShift = int(self.config.disparity_shift)
                adv_mode.set_depth_table(depth_table)
                logger.info("Set D4xx disparityShift=%d", depth_table.disparityShift)
            elif self.config.disparity_shift != 0:
                logger.warning(
                    "disparity_shift=%d requested but Advanced Mode is disabled on this device; "
                    "shift NOT applied (enable Advanced Mode in RealSense Viewer once).",
                    self.config.disparity_shift,
                )
        except Exception as exc:
            log = logger.warning if self.config.disparity_shift != 0 else logger.debug
            log("Advanced mode disparityShift not modified: %s", exc)

    def _build_fresh_filters(self) -> dict[str, Any]:
        """Instantiate fresh post-processing filters per stationary capture burst.

        Resetting temporal filter history on every Stop-and-Shoot capture prevents
        ghosting from previous robot arm poses.
        """
        rs = self._rs
        filters: dict[str, Any] = {
            "depth_to_disparity": rs.disparity_transform(True),
            "disparity_to_depth": rs.disparity_transform(False),
            "spatial": None,
            "temporal": None,
            "hole_filling": None,
        }

        if self.config.enable_spatial_filter:
            spatial = rs.spatial_filter()
            spatial.set_option(rs.option.filter_magnitude, self.config.spatial_magnitude)
            spatial.set_option(rs.option.filter_smooth_alpha, self.config.spatial_smooth_alpha)
            spatial.set_option(rs.option.filter_smooth_delta, self.config.spatial_smooth_delta)
            filters["spatial"] = spatial

        if self.config.enable_temporal_filter:
            temporal = rs.temporal_filter()
            temporal.set_option(rs.option.filter_smooth_alpha, self.config.temporal_smooth_alpha)
            temporal.set_option(rs.option.filter_smooth_delta, self.config.temporal_smooth_delta)
            filters["temporal"] = temporal

        if self.config.enable_hole_filling:
            hole_filling = rs.hole_filling_filter(self.config.hole_filling_mode)
            filters["hole_filling"] = hole_filling

        return filters

    def _apply_filters(self, frame_obj: Any, filters: dict[str, Any]) -> Any:
        out = frame_obj
        use_disparity = (filters["spatial"] is not None) or (filters["temporal"] is not None)

        if use_disparity:
            out = filters["depth_to_disparity"].process(out)
        if filters["spatial"] is not None:
            out = filters["spatial"].process(out)
        if filters["temporal"] is not None:
            out = filters["temporal"].process(out)
        if use_disparity:
            out = filters["disparity_to_depth"].process(out)
        if filters["hole_filling"] is not None:
            out = filters["hole_filling"].process(out)
        return out

    def _flush_stale_frames(self) -> None:
        """Drop frames queued while the robot was moving, then skip settle frames.

        The pipeline keeps streaming between captures, so its queue can hold frames
        exposed during arm motion. Draining it guarantees the burst only contains
        frames exposed after the robot stopped.
        """
        for _ in range(64):  # bounded: the pipeline queue is small
            if not self._pipeline.poll_for_frames():
                break
        for _ in range(max(0, self.config.settle_frames)):
            self._pipeline.wait_for_frames(self._effective_timeout_ms)

    def capture_frame(self) -> RGBDFrame:
        """Capture one stationary RGB-D frame with Stop-and-Shoot burst filtering.

        Call only after the robot has stopped. The stream stays running afterwards;
        call ``stop()`` (or leave the context manager) when done.
        """
        if not self._started:
            self.start()

        self._flush_stale_frames()

        burst_count = max(1, self._effective_burst_frames if self.config.enable_temporal_filter else 1)
        filters = self._build_fresh_filters()

        last_raw_frameset = None
        last_filtered_obj = None

        for _ in range(burst_count):
            frameset = self._pipeline.wait_for_frames(self._effective_timeout_ms)
            if not frameset.get_depth_frame() or not frameset.get_color_frame():
                continue
            last_raw_frameset = frameset
            last_filtered_obj = self._apply_filters(frameset, filters)

        if last_raw_frameset is None or last_filtered_obj is None:
            raise RuntimeError("Failed to capture valid RGB-D frames from RealSense D435.")

        # 1) Raw aligned depth (unfilled) for true sensor CPC (raw_depth > 0) diagnostics
        raw_aligned = self._align.process(last_raw_frameset)
        raw_depth_frame = raw_aligned.get_depth_frame()
        color_frame = raw_aligned.get_color_frame()

        rgb = np.asanyarray(color_frame.get_data()).copy()
        raw_depth_m = (np.asanyarray(raw_depth_frame.get_data()).astype(np.float32) * self._depth_scale)

        # 2) Post-processed depth aligned AFTER filtering (prevents alignment aliasing)
        if last_filtered_obj.is_frameset():
            filtered_aligned = self._align.process(last_filtered_obj.as_frameset())
            filtered_depth_frame = filtered_aligned.get_depth_frame()
            filtered_depth_m = (
                np.asanyarray(filtered_depth_frame.get_data()).astype(np.float32) * self._depth_scale
            )
        else:
            # Safe fallback if a pyrealsense2 wheel returns a standalone depth_frame
            logger.warning(
                "Filter chain returned single depth_frame instead of frameset; "
                "falling back to post-align filtering."
            )
            fallback_filters = self._build_fresh_filters()
            filtered_depth_frame = self._apply_filters(raw_depth_frame, fallback_filters)
            filtered_depth_m = (
                np.asanyarray(filtered_depth_frame.get_data()).astype(np.float32) * self._depth_scale
            )

        assert self._intrinsics is not None
        return RGBDFrame(
            rgb=rgb,
            raw_depth_m=raw_depth_m,
            filtered_depth_m=filtered_depth_m,
            intrinsics=self._intrinsics,
            timestamp_s=time.time(),
            source=f"{self._device_name} (USB {self._usb_type})",
        )

    def stop(self) -> None:
        if self._started and self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._started = False
                self._pipeline = None
                self._profile = None
                logger.info("RealSense pipeline stopped.")


DEFAULT_SAMPLE_RGB_URL = (
    "https://raw.githubusercontent.com/DepthAnything/PromptDA/main/assets/example_images/image.jpg"
)
DEFAULT_SAMPLE_DEPTH_URL = (
    "https://raw.githubusercontent.com/DepthAnything/PromptDA/main/assets/example_images/arkit_depth.png"
)


class OfflineSampleCamera(DepthCamera):
    """Loads a saved RGB + 16-bit depth image pair for hardware-free pipeline testing.

    If default sample files are missing, downloads them automatically once into `samples/`.
    """

    def __init__(
        self,
        rgb_path: str | Path,
        depth_path: str | Path,
        depth_scale: float = 0.001,
        auto_download_defaults: bool = True,
    ) -> None:
        self.rgb_path = Path(rgb_path)
        self.depth_path = Path(depth_path)
        self.depth_scale = depth_scale
        self.auto_download_defaults = auto_download_defaults
        self._intrinsics: Optional[CameraIntrinsics] = None

    @property
    def intrinsics(self) -> Optional[CameraIntrinsics]:
        return self._intrinsics

    def _make_intrinsics(self, w: int, h: int) -> CameraIntrinsics:
        return CameraIntrinsics(
            width=w,
            height=h,
            fx=float(w * 0.53),
            fy=float(w * 0.53),
            cx=float(w / 2.0),
            cy=float(h / 2.0),
            depth_scale=self.depth_scale,
        )

    @staticmethod
    def _download_file(url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading sample file to %s...", dest)
        urllib.request.urlretrieve(url, dest)

    def start(self) -> None:
        if not self.rgb_path.exists():
            if self.auto_download_defaults:
                self._download_file(DEFAULT_SAMPLE_RGB_URL, self.rgb_path)
            else:
                raise FileNotFoundError(f"Offline RGB image not found: {self.rgb_path}")
        if not self.depth_path.exists():
            if self.auto_download_defaults:
                self._download_file(DEFAULT_SAMPLE_DEPTH_URL, self.depth_path)
            else:
                raise FileNotFoundError(f"Offline depth image not found: {self.depth_path}")
        with Image.open(self.rgb_path) as img:  # lazy: reads header only
            w, h = img.size
        self._intrinsics = self._make_intrinsics(w, h)

    def capture_frame(self) -> RGBDFrame:
        rgb = np.asarray(Image.open(self.rgb_path).convert("RGB"), dtype=np.uint8)
        depth_raw = np.asarray(Image.open(self.depth_path), dtype=np.float32) * self.depth_scale
        h, w = rgb.shape[:2]

        # Upsample low-res prompt depth (e.g. ARKit 192x256) so every map in RGBDFrame is
        # pixel-aligned (H, W). Nearest keeps real measurements; PromptDA's prompt prep
        # downsamples it back to LiDAR resolution with validity-aware averaging.
        if depth_raw.shape[:2] != (h, w):
            import cv2

            depth_aligned = cv2.resize(depth_raw, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            depth_aligned = depth_raw

        intrinsics = self._make_intrinsics(w, h)
        self._intrinsics = intrinsics
        depth_aligned = depth_aligned.astype(np.float32)
        return RGBDFrame(
            rgb=rgb,
            raw_depth_m=depth_aligned,
            filtered_depth_m=depth_aligned.copy(),
            intrinsics=intrinsics,
            timestamp_s=time.time(),
            source=f"offline:{self.rgb_path.name}",
        )

    def stop(self) -> None:
        return None
