"""
analytics.py
Real-time Analytics Engine & Plotly Visualization Builders for VISIONTRACK AI.

Tracks genuine runtime statistics from the detector, SORT tracker,
restricted zone monitor, and virtual line counter:
- Currently visible object counts by category (live snapshot)
- Cumulative unique tracked objects by category (ID-deduplicated)
- Total detection count across all processed frames
- Processing FPS & frame-by-frame activity history
- Zone entry/exit and line crossing metrics
- Interactive dark-themed Plotly chart builders
"""

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from detector import Detection
from tracker import TrackedObject


# Dark dashboard Plotly theme tokens
_PLOT_BG = "rgba(17, 24, 39, 0.0)"
_PAPER_BG = "rgba(17, 24, 39, 0.0)"
_GRID_COLOR = "rgba(148, 163, 184, 0.14)"
_TEXT_COLOR = "#e2e8f0"
_ACCENT_COLORS = [
    "#38bdf8", "#34d399", "#fb7185", "#a78bfa",
    "#fbbf24", "#22d3ee", "#f472b6", "#fb923c",
    "#4ade80", "#60a5fa",
]


class AnalyticsEngine:
    """Collects, aggregates, and exports detection & tracking analytics."""

    def __init__(self, max_history: int = 1200) -> None:
        self.max_history = max(100, int(max_history))
        self.reset()

    def reset(self) -> None:
        """Reset all metrics and time-series buffers to zero."""
        self.frames_processed: int = 0
        self.total_detections: int = 0
        self.current_active_count: int = 0
        self.current_fps: float = 0.0
        self.average_fps: float = 0.0
        self._fps_sum: float = 0.0
        self._fps_samples: int = 0

        self.resolution: Tuple[int, int] = (0, 0)  # (width, height)
        self.source_label: str = "Idle"

        # Current frame counts by class (recomputed every frame)
        self.current_counts_by_class: Counter = Counter()

        # Cumulative unique tracked object IDs per class (ID-deduplicated)
        self.unique_ids_seen: set = set()
        self.unique_id_to_class: Dict[int, str] = {}

        # Cumulative detection occurrences per class (across all frames)
        self.total_detections_by_class: Counter = Counter()

        # Bounded time-series history for interactive Plotly charts
        self.frame_history: Deque[Dict] = deque(maxlen=self.max_history)

        # Latest snapshots of advanced monitors and track history
        self.zone_summary: Dict = {
            "enabled": False,
            "entry_count": 0,
            "exit_count": 0,
            "current_inside": 0,
            "alert_active": False,
            "inside_ids": [],
            "recent_events": [],
        }
        self.line_summary: Dict = {
            "enabled": False,
            "total": 0,
            "a_to_b": 0,
            "b_to_a": 0,
            "by_category": {},
            "recent_events": [],
        }
        self.track_history: List[Dict] = []

    def update(
        self,
        detections: Sequence[Detection],
        tracked_objects: Sequence[TrackedObject],
        fps: float,
        frame_width: int,
        frame_height: int,
        zone_summary: Optional[Dict] = None,
        line_summary: Optional[Dict] = None,
        track_history: Optional[List[Dict]] = None,
        source_label: Optional[str] = None,
    ) -> None:
        """Record real metrics for one processed video/webcam frame."""
        self.frames_processed += 1
        self.resolution = (int(frame_width), int(frame_height))
        if source_label:
            self.source_label = source_label

        # Live FPS & running average FPS
        fps_val = max(0.0, float(fps))
        self.current_fps = fps_val
        if fps_val > 0.0:
            self._fps_sum += fps_val
            self._fps_samples += 1
            self.average_fps = self._fps_sum / self._fps_samples

        # Raw detector counts
        det_count = len(detections)
        self.total_detections += det_count
        for det in detections:
            self.total_detections_by_class[det.class_name] += 1

        # Currently visible tracked objects (live snapshot)
        self.current_counts_by_class = Counter()
        self.current_active_count = len(tracked_objects)
        for obj in tracked_objects:
            self.current_counts_by_class[obj.class_name] += 1
            self.unique_ids_seen.add(obj.track_id)
            if obj.class_id >= 0 or obj.track_id not in self.unique_id_to_class:
                self.unique_id_to_class[obj.track_id] = obj.class_name

        # Append time-series record
        self.frame_history.append(
            {
                "frame": self.frames_processed,
                "active_objects": self.current_active_count,
                "detections": det_count,
                "unique_total": len(self.unique_ids_seen),
                "fps": round(fps_val, 2),
            }
        )

        if zone_summary is not None:
            self.zone_summary = zone_summary
        if line_summary is not None:
            self.line_summary = line_summary
        if track_history is not None:
            self.track_history = track_history

    def get_unique_counts_by_class(self) -> Dict[str, int]:
        """Return cumulative unique tracked object count grouped by category."""
        counts = Counter(self.unique_id_to_class.values())
        return dict(counts.most_common())

    def get_current_counts_by_class(self) -> Dict[str, int]:
        """Return currently visible object count grouped by category."""
        return dict(self.current_counts_by_class.most_common())

    def get_total_unique_objects(self) -> int:
        """Return total distinct confirmed object IDs observed."""
        return len(self.unique_ids_seen)

    def get_summary(self) -> Dict:
        """Return a complete snapshot dictionary of analytics metrics."""
        return {
            "frames_processed": self.frames_processed,
            "total_detections": self.total_detections,
            "total_unique_objects": self.get_total_unique_objects(),
            "current_active_count": self.current_active_count,
            "current_fps": round(self.current_fps, 1),
            "average_fps": round(self.average_fps, 1),
            "resolution": f"{self.resolution[0]}x{self.resolution[1]}"
            if self.resolution[0] > 0
            else "N/A",
            "source_label": self.source_label,
            "current_counts_by_class": self.get_current_counts_by_class(),
            "unique_counts_by_class": self.get_unique_counts_by_class(),
            "total_detections_by_class": dict(self.total_detections_by_class.most_common()),
            "zone_summary": self.zone_summary,
            "line_summary": self.line_summary,
        }

    def get_history_dataframe(self) -> pd.DataFrame:
        """Return time-series frame metrics as a pandas DataFrame."""
        if not self.frame_history:
            return pd.DataFrame(
                columns=["frame", "active_objects", "detections", "unique_total", "fps"]
            )
        return pd.DataFrame(list(self.frame_history))

    def get_track_history_dataframe(self) -> pd.DataFrame:
        """Return formatted per-ID tracking history as a pandas DataFrame."""
        if not self.track_history:
            return pd.DataFrame(
                columns=[
                    "Track ID",
                    "Category",
                    "First Frame",
                    "Last Frame",
                    "Frames Seen",
                    "Peak Confidence",
                ]
            )

        rows = [
            {
                "Track ID": item["track_id"],
                "Category": str(item["class_name"]).capitalize(),
                "First Frame": item["first_frame"],
                "Last Frame": item["last_frame"],
                "Frames Seen": item["frames_seen"],
                "Peak Confidence": f"{round(item['max_confidence'] * 100)}%",
            }
            for item in sorted(self.track_history, key=lambda x: x["track_id"])
        ]
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotly Interactive Chart Builders
# ---------------------------------------------------------------------------
def _apply_dark_layout(fig, title: str, height: int = 320):
    """Apply consistent VISIONTRACK AI dark styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_TEXT_COLOR), x=0.02),
        height=height,
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font=dict(color=_TEXT_COLOR, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=40, r=20, t=48, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
        yaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
    )
    return fig


def build_category_distribution_chart(unique_counts: Dict[str, int]):
    """Build an interactive Plotly bar chart of unique tracked objects by category."""
    import plotly.graph_objects as go  # noqa: PLC0415

    if not unique_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No tracked objects recorded yet",
            showarrow=False,
            font=dict(size=13, color="#94a3b8"),
        )
        return _apply_dark_layout(fig, "Unique Objects by Category")

    labels = [k.capitalize() for k in unique_counts.keys()]
    values = list(unique_counts.values())
    colors = [_ACCENT_COLORS[i % len(_ACCENT_COLORS)] for i in range(len(labels))]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors, line=dict(width=0)),
                text=values,
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Unique Objects: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(yaxis_title="Unique Tracked Count", xaxis_title="Category")
    return _apply_dark_layout(fig, "Unique Objects by Category")


def build_category_donut_chart(unique_counts: Dict[str, int]):
    """Build an interactive Plotly donut chart showing category share."""
    import plotly.graph_objects as go  # noqa: PLC0415

    if not unique_counts:
        fig = go.Figure()
        fig.add_annotation(
            text="No category data yet",
            showarrow=False,
            font=dict(size=13, color="#94a3b8"),
        )
        return _apply_dark_layout(fig, "Category Share")

    labels = [k.capitalize() for k in unique_counts.keys()]
    values = list(unique_counts.values())
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=_ACCENT_COLORS),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Count: %{value} (%{percent})<extra></extra>",
            )
        ]
    )
    return _apply_dark_layout(fig, "Category Share")


def build_activity_timeline_chart(history_df: pd.DataFrame):
    """Build an interactive Plotly line chart of detections and active tracks over time."""
    import plotly.graph_objects as go  # noqa: PLC0415

    fig = go.Figure()
    if history_df.empty:
        fig.add_annotation(
            text="Process a webcam stream or video to populate activity timeline",
            showarrow=False,
            font=dict(size=13, color="#94a3b8"),
        )
        return _apply_dark_layout(fig, "Detection & Tracking Activity Over Time")

    fig.add_trace(
        go.Scatter(
            x=history_df["frame"],
            y=history_df["detections"],
            mode="lines",
            name="Detections",
            line=dict(color="#38bdf8", width=2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["frame"],
            y=history_df["active_objects"],
            mode="lines",
            name="Active Tracked IDs",
            line=dict(color="#34d399", width=2),
        )
    )
    fig.update_layout(xaxis_title="Frame Number", yaxis_title="Count")
    return _apply_dark_layout(fig, "Detection & Tracking Activity Over Time")


def build_fps_chart(history_df: pd.DataFrame):
    """Build an interactive Plotly line chart showing real processing FPS over time."""
    import plotly.graph_objects as go  # noqa: PLC0415

    fig = go.Figure()
    if history_df.empty:
        fig.add_annotation(
            text="No FPS telemetry available yet",
            showarrow=False,
            font=dict(size=13, color="#94a3b8"),
        )
        return _apply_dark_layout(fig, "Processing FPS Over Time", height=280)

    fig.add_trace(
        go.Scatter(
            x=history_df["frame"],
            y=history_df["fps"],
            mode="lines",
            name="FPS",
            line=dict(color="#fbbf24", width=2),
            fill="tozeroy",
            fillcolor="rgba(251, 191, 36, 0.10)",
        )
    )
    fig.update_layout(xaxis_title="Frame Number", yaxis_title="FPS")
    return _apply_dark_layout(fig, "Processing FPS Over Time", height=280)


def build_zone_line_comparison_chart(zone_summary: Dict, line_summary: Dict):
    """Build a compact grouped summary chart for zone entries/exits and line crossings."""
    import plotly.graph_objects as go  # noqa: PLC0415

    categories = ["Zone Entries", "Zone Exits", "Line A->B", "Line B->A"]
    values = [
        int(zone_summary.get("entry_count", 0)),
        int(zone_summary.get("exit_count", 0)),
        int(line_summary.get("a_to_b", 0)),
        int(line_summary.get("b_to_a", 0)),
    ]
    colors = ["#fb7185", "#fb923c", "#38bdf8", "#a78bfa"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=values,
                marker=dict(color=colors),
                text=values,
                textposition="outside",
            )
        ]
    )
    fig.update_layout(yaxis_title="Event Count")
    return _apply_dark_layout(fig, "Zone & Line Crossing Events", height=280)
