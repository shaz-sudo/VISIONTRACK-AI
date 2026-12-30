"""
tracker.py
High-level object tracking wrapper around SORT.

Adds application-level features on top of sort.py:
- Class label and confidence preservation per tracking ID
- Consistent unique color assignment per tracking ID
- Bounded movement trail history (collections.deque)
- First/last seen frame metadata and track summaries
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    COCO_CLASSES,
    DEFAULT_SORT_IOU_THRESHOLD,
    DEFAULT_SORT_MAX_AGE,
    DEFAULT_SORT_MIN_HITS,
    DEFAULT_TRAIL_LENGTH,
)
from sort import Sort
from utils import bbox_center, get_color_for_id


@dataclass
class TrackedObject:
    """Structured snapshot of a single tracked object in the current frame."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    center: Tuple[int, int]
    class_id: int
    class_name: str
    confidence: float
    color_bgr: Tuple[int, int, int]
    trail: List[Tuple[int, int]] = field(default_factory=list)


class ObjectTracker:
    """
    Wraps the SORT tracker to maintain object metadata, colors, and
    movement trails across video frames.
    """

    def __init__(
        self,
        max_age: int = DEFAULT_SORT_MAX_AGE,
        min_hits: int = DEFAULT_SORT_MIN_HITS,
        iou_threshold: float = DEFAULT_SORT_IOU_THRESHOLD,
        trail_length: int = DEFAULT_TRAIL_LENGTH,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.sort = Sort(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
        )
        self.trail_length = max(2, int(trail_length))
        self.class_names: Dict[int, str] = (
            dict(class_names)
            if class_names is not None
            else {idx: name for idx, name in enumerate(COCO_CLASSES)}
        )

        # Per-track persistent state
        self.trails: Dict[int, Deque[Tuple[int, int]]] = {}
        self.track_colors: Dict[int, Tuple[int, int, int]] = {}
        self.track_info: Dict[int, Dict] = {}
        self.frame_index: int = 0

    def reset(self) -> None:
        """Reset SORT state, trails, colors, and track history."""
        self.sort.reset()
        self.trails.clear()
        self.track_colors.clear()
        self.track_info.clear()
        self.frame_index = 0

    def set_trail_length(self, trail_length: int) -> None:
        """Update maximum movement trail length dynamically."""
        new_len = max(2, int(trail_length))
        if new_len != self.trail_length:
            self.trail_length = new_len
            for tid, dq in list(self.trails.items()):
                self.trails[tid] = deque(dq, maxlen=new_len)

    def _resolve_class_name(self, class_id: int) -> str:
        """Map integer class ID to readable COCO category name."""
        return self.class_names.get(class_id, f"class_{class_id}" if class_id >= 0 else "object")

    def update(
        self,
        detections: Optional[np.ndarray] = None,
        class_ids: Optional[Sequence[int]] = None,
        class_names: Optional[Dict[int, str]] = None,
    ) -> List[TrackedObject]:
        """
        Advance tracking by one frame using YOLO detections.

        Args:
            detections:  (N, 5) numpy array [x1, y1, x2, y2, confidence]
            class_ids:   Optional sequence of N integer class IDs
            class_names: Optional override dict mapping class_id -> name

        Returns:
            List of confirmed TrackedObject instances visible in this frame.
        """
        if class_names:
            self.class_names.update(class_names)

        self.frame_index += 1
        raw_tracks = self.sort.update(detections, class_ids=class_ids)

        active_objects: List[TrackedObject] = []
        active_ids = set()

        for row in raw_tracks:
            x1, y1, x2, y2, tid_f = row
            track_id = int(tid_f)
            active_ids.add(track_id)

            cls_id, conf = self.sort.get_tracker_metadata(track_id)
            cls_name = self._resolve_class_name(cls_id)
            center = bbox_center((x1, y1, x2, y2))

            # Consistent color per ID
            if track_id not in self.track_colors:
                self.track_colors[track_id] = get_color_for_id(track_id)
            color = self.track_colors[track_id]

            # Update movement trail
            if track_id not in self.trails:
                self.trails[track_id] = deque(maxlen=self.trail_length)
            self.trails[track_id].append(center)

            # Update persistent tracking history
            if track_id not in self.track_info:
                self.track_info[track_id] = {
                    "track_id": track_id,
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "first_frame": self.frame_index,
                    "last_frame": self.frame_index,
                    "frames_seen": 1,
                    "max_confidence": conf,
                    "color_bgr": color,
                }
            else:
                info = self.track_info[track_id]
                info["last_frame"] = self.frame_index
                info["frames_seen"] += 1
                if conf > info["max_confidence"]:
                    info["max_confidence"] = conf
                if cls_id >= 0:
                    info["class_id"] = cls_id
                    info["class_name"] = cls_name

            active_objects.append(
                TrackedObject(
                    track_id=track_id,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    center=center,
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    color_bgr=color,
                    trail=list(self.trails[track_id]),
                )
            )

        # Clean up trails for tracks that SORT has permanently dropped
        alive_sort_ids = {t.id for t in self.sort.trackers}
        for tid in list(self.trails.keys()):
            if tid not in alive_sort_ids and tid not in active_ids:
                del self.trails[tid]

        return active_objects

    def get_total_unique_count(self) -> int:
        """Return total number of unique confirmed objects ever tracked."""
        return len(self.track_info)

    def get_track_history(self) -> List[Dict]:
        """Return metadata records for all confirmed tracks seen so far."""
        return list(self.track_info.values())
