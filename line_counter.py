"""
line_counter.py
Virtual Line Crossing Counter using exact geometric orientation tests.

Features:
- Accepts normalized line endpoints (0.0–1.0) that adapt to any resolution.
- Detects crossings using previous -> current center movement segments.
- Counts both directions separately (A->B and B->A).
- Uses segment-intersection geometry plus per-track cooldown to prevent
  duplicate counting from bounding-box jitter along the line.
- Maintains a structured log of crossing events and per-category totals.
"""

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from config import DEFAULT_LINE_COOLDOWN_FRAMES, DEFAULT_LINE_END, DEFAULT_LINE_START
from tracker import TrackedObject
from utils import normalized_to_pixel_points


@dataclass
class LineCrossingEvent:
    """Represents a single verified virtual line crossing."""

    direction: str  # "A->B" or "B->A"
    track_id: int
    class_name: str
    frame_index: int
    timestamp: str


def _cross_product(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    px: float,
    py: float,
) -> float:
    """Signed 2D cross product (B - A) x (P - A). Determines which side P lies on."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Return True if closed line segment p1-p2 intersects segment q1-q2."""
    d1 = _cross_product(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    d2 = _cross_product(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    d3 = _cross_product(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    d4 = _cross_product(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    def _on_segment(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
        )

    if d1 == 0 and _on_segment(q1, q2, p1):
        return True
    if d2 == 0 and _on_segment(q1, q2, p2):
        return True
    if d3 == 0 and _on_segment(p1, p2, q1):
        return True
    if d4 == 0 and _on_segment(p1, p2, q2):
        return True
    return False


class LineCounter:
    """Counts tracked objects crossing a configurable virtual line in both directions."""

    def __init__(
        self,
        norm_start: Tuple[float, float] = DEFAULT_LINE_START,
        norm_end: Tuple[float, float] = DEFAULT_LINE_END,
        enabled: bool = False,
        cooldown_frames: int = DEFAULT_LINE_COOLDOWN_FRAMES,
        max_events: int = 200,
    ) -> None:
        self.norm_start: Tuple[float, float] = norm_start
        self.norm_end: Tuple[float, float] = norm_end
        self.enabled: bool = bool(enabled)
        self.cooldown_frames: int = max(1, int(cooldown_frames))

        self.in_count: int = 0   # A->B crossings
        self.out_count: int = 0  # B->A crossings
        self.category_counts: Counter = Counter()

        # Per-track previous center and cooldown tracking
        self._prev_centers: Dict[int, Tuple[int, int]] = {}
        self._last_crossing_frame: Dict[int, int] = {}
        self._last_crossing_dir: Dict[int, str] = {}
        self.events: Deque[LineCrossingEvent] = deque(maxlen=max_events)

    @property
    def total_count(self) -> int:
        """Total crossings in both directions."""
        return self.in_count + self.out_count

    def set_line(
        self,
        norm_start: Tuple[float, float],
        norm_end: Tuple[float, float],
    ) -> None:
        """Update normalized start and end points of the virtual line."""
        self.norm_start = (
            max(0.0, min(1.0, float(norm_start[0]))),
            max(0.0, min(1.0, float(norm_start[1]))),
        )
        self.norm_end = (
            max(0.0, min(1.0, float(norm_end[0]))),
            max(0.0, min(1.0, float(norm_end[1]))),
        )

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable virtual line crossing counting."""
        self.enabled = bool(enabled)

    def reset(self) -> None:
        """Reset crossing counters, track history, and event log."""
        self.in_count = 0
        self.out_count = 0
        self.category_counts.clear()
        self._prev_centers.clear()
        self._last_crossing_frame.clear()
        self._last_crossing_dir.clear()
        self.events.clear()

    def get_pixel_line(
        self,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Convert normalized line endpoints to integer pixel coordinates."""
        pts = normalized_to_pixel_points(
            [self.norm_start, self.norm_end], frame_width, frame_height
        )
        return pts[0], pts[1]

    def update(
        self,
        tracked_objects: Sequence[TrackedObject],
        frame_width: int,
        frame_height: int,
        frame_index: int,
    ) -> List[LineCrossingEvent]:
        """
        Check whether any tracked objects crossed the virtual line between
        their previous frame center and current frame center.

        Returns:
            List of newly detected LineCrossingEvent objects.
        """
        new_events: List[LineCrossingEvent] = []
        if not self.enabled:
            return new_events

        line_a, line_b = self.get_pixel_line(frame_width, frame_height)
        now_str = datetime.now().strftime("%H:%M:%S")

        for obj in tracked_objects:
            tid = obj.track_id
            curr = obj.center
            prev = self._prev_centers.get(tid)
            self._prev_centers[tid] = curr

            if prev is None or prev == curr:
                continue

            if not _segments_intersect(prev, curr, line_a, line_b):
                continue

            side_prev = _cross_product(
                line_a[0], line_a[1], line_b[0], line_b[1], prev[0], prev[1]
            )
            side_curr = _cross_product(
                line_a[0], line_a[1], line_b[0], line_b[1], curr[0], curr[1]
            )

            # Ignore pure tangential touches that do not flip sides
            if side_prev == 0 and side_curr == 0:
                continue
            if (side_prev > 0 and side_curr > 0) or (side_prev < 0 and side_curr < 0):
                continue

            direction: Optional[str] = None
            if side_prev <= 0 and side_curr > 0:
                direction = "A->B"
            elif side_prev >= 0 and side_curr < 0:
                direction = "B->A"

            if direction is None:
                continue

            # Debounce: ignore repeated same-direction jitter within cooldown window
            last_frame = self._last_crossing_frame.get(tid, -10**9)
            last_dir = self._last_crossing_dir.get(tid)
            if (frame_index - last_frame) < self.cooldown_frames and last_dir == direction:
                continue
            if (frame_index - last_frame) < max(3, self.cooldown_frames // 2):
                continue

            self._last_crossing_frame[tid] = frame_index
            self._last_crossing_dir[tid] = direction

            if direction == "A->B":
                self.in_count += 1
            else:
                self.out_count += 1
            self.category_counts[obj.class_name] += 1

            event = LineCrossingEvent(
                direction=direction,
                track_id=tid,
                class_name=obj.class_name,
                frame_index=frame_index,
                timestamp=now_str,
            )
            self.events.append(event)
            new_events.append(event)

        return new_events

    def get_summary(self) -> Dict:
        """Return serializable crossing statistics for the analytics dashboard."""
        return {
            "enabled": self.enabled,
            "total": self.total_count,
            "a_to_b": self.in_count,
            "b_to_a": self.out_count,
            "by_category": dict(self.category_counts),
            "recent_events": [
                {
                    "Time": ev.timestamp,
                    "Direction": ev.direction,
                    "Track ID": ev.track_id,
                    "Class": ev.class_name.capitalize(),
                    "Frame": ev.frame_index,
                }
                for ev in reversed(list(self.events))
            ],
        }
