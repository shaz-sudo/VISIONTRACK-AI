"""
zone_monitor.py
Configurable polygon Restricted Zone (Region of Interest) monitor.

Features:
- Accepts normalized polygon vertices (0.0–1.0) so rules stay valid across
  any webcam or video resolution.
- Uses OpenCV pointPolygonTest for exact polygon containment checks.
- Tracks each object ID's inside/outside state to emit accurate ENTER and EXIT
  events without spamming duplicate alerts on consecutive frames.
- Maintains live occupancy, cumulative entry/exit totals, and alert log.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np

from config import ZONE_PRESETS
from tracker import TrackedObject
from utils import normalized_to_pixel_points


@dataclass
class ZoneEvent:
    """Represents a single restricted zone entry or exit event."""

    event_type: str  # "ENTER" or "EXIT"
    track_id: int
    class_name: str
    frame_index: int
    timestamp: str


class ZoneMonitor:
    """Monitors tracked objects entering and leaving a polygon ROI."""

    def __init__(
        self,
        norm_polygon: Sequence[Tuple[float, float]] = ZONE_PRESETS["Center Box"],
        enabled: bool = False,
        max_events: int = 200,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.norm_polygon: List[Tuple[float, float]] = list(norm_polygon)
        self.entry_count: int = 0
        self.exit_count: int = 0

        # Track ID -> last known state ("inside" boolean)
        self._inside_state: Dict[int, bool] = {}
        # Track ID -> last known class name (used when emitting EXIT for lost tracks)
        self._last_seen_class: Dict[int, str] = {}
        # Currently visible object IDs inside the zone
        self.active_inside_ids: Set[int] = set()
        # Most recent alerts/events (newest first when queried)
        self.events: Deque[ZoneEvent] = deque(maxlen=max_events)
        self.alert_active: bool = False

    def set_polygon(self, norm_polygon: Sequence[Tuple[float, float]]) -> None:
        """Update the restricted zone vertices (requires at least 3 points)."""
        if len(norm_polygon) >= 3:
            self.norm_polygon = [
                (max(0.0, min(1.0, float(x))), max(0.0, min(1.0, float(y))))
                for x, y in norm_polygon
            ]

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable zone intrusion monitoring."""
        self.enabled = bool(enabled)
        if not self.enabled:
            self.alert_active = False

    def reset(self) -> None:
        """Clear all zone event counts, states, and alert history."""
        self.entry_count = 0
        self.exit_count = 0
        self._inside_state.clear()
        self._last_seen_class.clear()
        self.active_inside_ids.clear()
        self.events.clear()
        self.alert_active = False

    def get_pixel_polygon(self, frame_width: int, frame_height: int) -> List[Tuple[int, int]]:
        """Convert the normalized ROI polygon into integer pixel coordinates."""
        return normalized_to_pixel_points(self.norm_polygon, frame_width, frame_height)

    def contains_point(
        self,
        point: Tuple[int, int],
        pixel_polygon: Sequence[Tuple[int, int]],
    ) -> bool:
        """Return True if pixel point lies inside or on the boundary of the polygon."""
        if len(pixel_polygon) < 3:
            return False
        contour = np.array(pixel_polygon, dtype=np.int32).reshape((-1, 1, 2))
        distance = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
        return distance >= 0.0

    def update(
        self,
        tracked_objects: Sequence[TrackedObject],
        frame_width: int,
        frame_height: int,
        frame_index: int,
    ) -> List[ZoneEvent]:
        """
        Evaluate all currently tracked objects against the restricted zone.

        Returns:
            List of new ZoneEvent objects generated on this frame.
        """
        new_events: List[ZoneEvent] = []
        if not self.enabled or len(self.norm_polygon) < 3:
            self.active_inside_ids.clear()
            self.alert_active = False
            return new_events

        pixel_polygon = self.get_pixel_polygon(frame_width, frame_height)
        current_inside: Set[int] = set()
        now_str = datetime.now().strftime("%H:%M:%S")

        for obj in tracked_objects:
            tid = obj.track_id
            self._last_seen_class[tid] = obj.class_name
            is_inside = self.contains_point(obj.center, pixel_polygon)
            was_inside = self._inside_state.get(tid, False)

            if is_inside:
                current_inside.add(tid)

            if is_inside and not was_inside:
                self.entry_count += 1
                event = ZoneEvent(
                    event_type="ENTER",
                    track_id=tid,
                    class_name=obj.class_name,
                    frame_index=frame_index,
                    timestamp=now_str,
                )
                self.events.append(event)
                new_events.append(event)
            elif not is_inside and was_inside:
                self.exit_count += 1
                event = ZoneEvent(
                    event_type="EXIT",
                    track_id=tid,
                    class_name=obj.class_name,
                    frame_index=frame_index,
                    timestamp=now_str,
                )
                self.events.append(event)
                new_events.append(event)

            self._inside_state[tid] = is_inside

        self.active_inside_ids = current_inside
        self.alert_active = len(current_inside) > 0
        return new_events

    def get_summary(self) -> Dict:
        """Return a serializable summary dictionary for the analytics dashboard."""
        return {
            "enabled": self.enabled,
            "entry_count": self.entry_count,
            "exit_count": self.exit_count,
            "current_inside": len(self.active_inside_ids),
            "alert_active": self.alert_active,
            "inside_ids": sorted(self.active_inside_ids),
            "recent_events": [
                {
                    "Time": ev.timestamp,
                    "Event": ev.event_type,
                    "Track ID": ev.track_id,
                    "Class": ev.class_name.capitalize(),
                    "Frame": ev.frame_index,
                }
                for ev in reversed(list(self.events))
            ],
        }
