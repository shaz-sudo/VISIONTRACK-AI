"""
video_processor.py
Unified frame processing pipeline for VISIONTRACK AI.

Connects:
  OpenCV Capture (webcam / uploaded video)
    -> YOLOv8 ObjectDetector
    -> SORT ObjectTracker (with trails + colors)
    -> ZoneMonitor (polygon ROI alerts)
    -> LineCounter (bi-directional virtual line counting)
    -> OpenCV Renderer (boxes, labels, confidence, trails, ROI, line, HUD)
    -> AnalyticsEngine (real-time FPS & statistics)
    -> Optional VideoWriter export (output/processed_videos/)

Handles invalid video files, missing webcams, codec fallbacks, and clean
resource release safely on Windows.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from analytics import AnalyticsEngine
from config import (
    DEFAULT_ZONE_PRESET,
    PROCESSED_VIDEOS_DIR,
    ZONE_PRESETS,
)
from detector import Detection, ObjectDetector
from line_counter import LineCounter, LineCrossingEvent
from tracker import ObjectTracker, TrackedObject
from utils import (
    clamp_bbox,
    draw_corner_box,
    draw_hud_overlay,
    draw_label_pill,
    draw_restricted_zone,
    draw_trail,
    draw_virtual_line,
    format_object_label,
    generate_timestamped_filename,
)
from zone_monitor import ZoneEvent, ZoneMonitor


@dataclass
class FrameResult:
    """Complete output of processing a single video or webcam frame."""

    annotated_frame: np.ndarray
    detections: List[Detection]
    tracked_objects: List[TrackedObject]
    zone_events: List[ZoneEvent]
    line_events: List[LineCrossingEvent]
    fps: float
    frame_index: int
    width: int
    height: int


@dataclass
class VideoMetadata:
    """Metadata extracted from an opened video file."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float


def get_video_metadata(video_path: Path) -> VideoMetadata:
    """
    Validate a video file and return its dimensions, FPS, and length.
    Raises ValueError if the video cannot be opened or contains no frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file: '{video_path.name}'.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0 or fps > 240.0:
        fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Confirm at least one readable frame
    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None or first_frame.size == 0:
        raise ValueError(
            f"Video file '{video_path.name}' appears corrupted or contains no readable frames."
        )

    if width <= 0 or height <= 0:
        height, width = first_frame.shape[:2]

    duration = (frame_count / fps) if frame_count > 0 and fps > 0 else 0.0
    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration,
    )


def open_webcam_capture(camera_index: int = 0) -> cv2.VideoCapture:
    """
    Open a webcam device reliably on Windows (tries DirectShow first,
    then falls back to the default OpenCV backend).
    """
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(int(camera_index))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not access webcam device #{camera_index}. "
            "Check that a camera is connected and not in use by another app."
        )

    # Reduce internal buffer lag for fresher real-time frames
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def create_video_writer(
    width: int,
    height: int,
    fps: float,
    prefix: str = "visiontrack_processed",
) -> Tuple[Optional[cv2.VideoWriter], Optional[Path]]:
    """
    Create an OpenCV VideoWriter in output/processed_videos/ with codec fallback.
    Tries 'mp4v' (.mp4), then 'XVID' (.avi). Returns (writer, output_path).
    """
    PROCESSED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    safe_fps = float(fps) if fps and 1.0 <= fps <= 120.0 else 25.0
    safe_size = (max(2, int(width)), max(2, int(height)))

    candidates = [
        ("mp4v", ".mp4"),
        ("XVID", ".avi"),
    ]
    for codec, ext in candidates:
        out_path = PROCESSED_VIDEOS_DIR / generate_timestamped_filename(prefix, ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, safe_size)
        if writer.isOpened():
            return writer, out_path
        writer.release()

    return None, None


class VideoProcessor:
    """
    Coordinates detection, tracking, monitoring, annotation, and analytics
    for both live webcam frames and uploaded video files.
    """

    def __init__(
        self,
        detector: ObjectDetector,
        settings: Dict,
        analytics: Optional[AnalyticsEngine] = None,
    ) -> None:
        self.detector = detector
        self.settings = dict(settings)
        self.analytics = analytics if analytics is not None else AnalyticsEngine()

        self.tracker = ObjectTracker(
            max_age=int(settings.get("sort_max_age", 20)),
            min_hits=int(settings.get("sort_min_hits", 3)),
            iou_threshold=float(settings.get("sort_iou_threshold", 0.3)),
            trail_length=int(settings.get("trail_length", 30)),
            class_names=detector.class_names,
        )
        self.zone_monitor = ZoneMonitor(
            norm_polygon=settings.get("zone_points", ZONE_PRESETS[DEFAULT_ZONE_PRESET]),
            enabled=bool(settings.get("zone_enabled", False)),
        )
        self.line_counter = LineCounter(
            norm_start=tuple(settings.get("line_start", (0.05, 0.50))),
            norm_end=tuple(settings.get("line_end", (0.95, 0.50))),
            enabled=bool(settings.get("line_enabled", False)),
        )

        self._last_frame_time: Optional[float] = None
        self._smoothed_fps: float = 0.0
        self.frame_index: int = 0

    def reset(self, reset_analytics: bool = True) -> None:
        """Reset tracking, zone alerts, line counters, timing, and optionally analytics."""
        self.tracker.reset()
        self.zone_monitor.reset()
        self.line_counter.reset()
        self._last_frame_time = None
        self._smoothed_fps = 0.0
        self.frame_index = 0
        if reset_analytics:
            self.analytics.reset()

    def apply_settings(self, settings: Dict) -> None:
        """Apply updated user settings cleanly without reloading YOLO weights."""
        self.settings = dict(settings)
        self.detector.update_config(
            confidence=float(settings.get("confidence", 0.35)),
            iou_threshold=float(settings.get("nms_iou", 0.45)),
            allowed_classes=settings.get("selected_classes", []),
            device=settings.get("device", "auto"),
        )
        self.tracker.set_trail_length(int(settings.get("trail_length", 30)))
        self.tracker.sort.max_age = max(1, int(settings.get("sort_max_age", 20)))
        self.tracker.sort.min_hits = max(1, int(settings.get("sort_min_hits", 3)))
        self.tracker.sort.iou_threshold = float(settings.get("sort_iou_threshold", 0.3))

        zone_points = settings.get("zone_points")
        if zone_points and len(zone_points) >= 3:
            self.zone_monitor.set_polygon(zone_points)
        self.zone_monitor.set_enabled(bool(settings.get("zone_enabled", False)))

        line_start = settings.get("line_start")
        line_end = settings.get("line_end")
        if line_start and line_end:
            self.line_counter.set_line(tuple(line_start), tuple(line_end))
        self.line_counter.set_enabled(bool(settings.get("line_enabled", False)))

    def _compute_fps(self, processing_start: float) -> float:
        """Compute actual processing FPS using monotonic high-resolution timer."""
        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
        else:
            dt = now - processing_start
        self._last_frame_time = now

        instant_fps = (1.0 / dt) if dt > 1e-6 else 0.0
        if self._smoothed_fps <= 0.0:
            self._smoothed_fps = instant_fps
        else:
            # Light exponential smoothing keeps readout steady without hiding drops
            self._smoothed_fps = 0.8 * self._smoothed_fps + 0.2 * instant_fps
        return self._smoothed_fps

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        source_label: str = "Video",
    ) -> FrameResult:
        """
        Run the complete detection -> tracking -> monitoring -> annotation
        pipeline on a single BGR frame.
        """
        start_t = time.perf_counter()
        self.frame_index += 1
        height, width = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()

        # 1. YOLO object detection
        detections, sort_dets, class_ids = self.detector.detect(frame_bgr)

        # 2. SORT multi-object tracking
        tracked_objects = self.tracker.update(
            detections=sort_dets,
            class_ids=class_ids,
            class_names=self.detector.class_names,
        )

        # 3. Restricted Zone & Virtual Line monitors
        zone_events = self.zone_monitor.update(
            tracked_objects, width, height, self.frame_index
        )
        line_events = self.line_counter.update(
            tracked_objects, width, height, self.frame_index
        )

        # 4. Draw zone and line layers underneath object overlays
        if self.zone_monitor.enabled or bool(self.settings.get("show_zone", False)):
            zone_px = self.zone_monitor.get_pixel_polygon(width, height)
            draw_restricted_zone(
                annotated,
                zone_px,
                has_alert=self.zone_monitor.alert_active,
                inside_count=len(self.zone_monitor.active_inside_ids),
            )

        if self.line_counter.enabled or bool(self.settings.get("show_line", False)):
            line_a, line_b = self.line_counter.get_pixel_line(width, height)
            draw_virtual_line(
                annotated,
                line_a,
                line_b,
                total_crossings=self.line_counter.total_count,
                in_count=self.line_counter.in_count,
                out_count=self.line_counter.out_count,
            )

        # 5. Draw tracked objects (trails, bounding boxes, IDs, labels, confidence)
        show_boxes = bool(self.settings.get("show_boxes", True))
        show_labels = bool(self.settings.get("show_labels", True))
        show_conf = bool(self.settings.get("show_confidence", True))
        show_ids = bool(self.settings.get("show_ids", True))
        show_trails = bool(self.settings.get("show_trails", True))

        for obj in tracked_objects:
            if show_trails and len(obj.trail) >= 2:
                draw_trail(annotated, obj.trail, obj.color_bgr)

            x1, y1, x2, y2 = clamp_bbox(obj.bbox, width, height)
            box_color = (
                (68, 68, 255)
                if obj.track_id in self.zone_monitor.active_inside_ids
                else obj.color_bgr
            )

            if show_boxes:
                draw_corner_box(annotated, (x1, y1, x2, y2), box_color, thickness=2)

            label_text = format_object_label(
                class_name=obj.class_name,
                track_id=obj.track_id,
                confidence=obj.confidence,
                show_label=show_labels,
                show_id=show_ids,
                show_confidence=show_conf,
            )
            if label_text:
                draw_label_pill(annotated, label_text, (x1, y1), box_color)

        # 6. Compute actual FPS & update analytics engine
        fps = self._compute_fps(start_t)
        self.analytics.update(
            detections=detections,
            tracked_objects=tracked_objects,
            fps=fps,
            frame_width=width,
            frame_height=height,
            zone_summary=self.zone_monitor.get_summary(),
            line_summary=self.line_counter.get_summary(),
            track_history=self.tracker.get_track_history(),
            source_label=source_label,
        )

        # 7. Draw HUD telemetry overlay
        if bool(self.settings.get("show_hud", True)):
            draw_hud_overlay(
                annotated,
                fps=fps,
                active_count=len(tracked_objects),
                unique_count=self.tracker.get_total_unique_count(),
                frame_index=self.frame_index,
                has_zone_alert=self.zone_monitor.alert_active,
            )

        return FrameResult(
            annotated_frame=annotated,
            detections=detections,
            tracked_objects=tracked_objects,
            zone_events=zone_events,
            line_events=line_events,
            fps=fps,
            frame_index=self.frame_index,
            width=width,
            height=height,
        )
