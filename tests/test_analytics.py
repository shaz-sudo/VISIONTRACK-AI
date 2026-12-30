"""
tests/test_analytics.py
Unit tests for analytics counting, restricted zone entry/exit alerts,
virtual line crossing detection (both directions & deduplication),
and Plotly chart generation.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analytics import (
    AnalyticsEngine,
    build_activity_timeline_chart,
    build_category_distribution_chart,
    build_category_donut_chart,
    build_fps_chart,
    build_zone_line_comparison_chart,
)
from detector import Detection
from line_counter import LineCounter
from tracker import TrackedObject
from zone_monitor import ZoneMonitor


def _make_obj(track_id: int, cx: int, cy: int, cls_name: str = "person") -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        bbox=(cx - 20, cy - 30, cx + 20, cy + 30),
        center=(cx, cy),
        class_id=0 if cls_name == "person" else 2,
        class_name=cls_name,
        confidence=0.9,
        color_bgr=(255, 166, 0),
        trail=[(cx, cy)],
    )


def test_zone_monitor_entry_and_exit_events():
    # Center square zone from (0.25, 0.25) to (0.75, 0.75) on a 400x400 frame -> [100..300]
    zone = ZoneMonitor(
        norm_polygon=[(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)],
        enabled=True,
    )

    # Frame 1: Outside
    ev1 = zone.update([_make_obj(1, 50, 200)], 400, 400, frame_index=1)
    assert ev1 == []
    assert zone.alert_active is False

    # Frame 2: Enters zone
    ev2 = zone.update([_make_obj(1, 200, 200)], 400, 400, frame_index=2)
    assert len(ev2) == 1
    assert ev2[0].event_type == "ENTER"
    assert ev2[0].track_id == 1
    assert zone.entry_count == 1
    assert zone.alert_active is True

    # Frame 3: Still inside (must NOT duplicate ENTER)
    ev3 = zone.update([_make_obj(1, 220, 220)], 400, 400, frame_index=3)
    assert ev3 == []
    assert zone.entry_count == 1

    # Frame 4: Exits zone
    ev4 = zone.update([_make_obj(1, 360, 200)], 400, 400, frame_index=4)
    assert len(ev4) == 1
    assert ev4[0].event_type == "EXIT"
    assert zone.exit_count == 1
    assert zone.alert_active is False


def test_line_counter_both_directions_and_no_double_counting():
    # Horizontal line across y=200 on 400x400 frame
    counter = LineCounter(
        norm_start=(0.0, 0.5),
        norm_end=(1.0, 0.5),
        enabled=True,
        cooldown_frames=10,
    )

    # Track 1 moves downward across the line (A->B)
    counter.update([_make_obj(1, 150, 170)], 400, 400, frame_index=1)
    ev_cross = counter.update([_make_obj(1, 150, 230)], 400, 400, frame_index=2)
    assert len(ev_cross) == 1
    assert ev_cross[0].direction == "A->B"
    assert counter.in_count == 1
    assert counter.total_count == 1

    # Jitter back across within cooldown frames -> must NOT double-count
    ev_jitter = counter.update([_make_obj(1, 150, 190)], 400, 400, frame_index=3)
    assert ev_jitter == []
    assert counter.total_count == 1

    # Track 2 moves upward across the line (B->A)
    counter.update([_make_obj(2, 260, 240, "car")], 400, 400, frame_index=4)
    ev_up = counter.update([_make_obj(2, 260, 160, "car")], 400, 400, frame_index=5)
    assert len(ev_up) == 1
    assert ev_up[0].direction == "B->A"
    assert counter.out_count == 1
    assert counter.total_count == 2
    assert counter.category_counts["person"] == 1
    assert counter.category_counts["car"] == 1


def test_analytics_engine_live_vs_cumulative_and_charts():
    engine = AnalyticsEngine()

    # Frame 1: 2 people, 1 car
    dets_f1 = [
        Detection((10, 10, 50, 80), 0.9, 0, "person"),
        Detection((60, 10, 100, 80), 0.85, 0, "person"),
        Detection((200, 100, 300, 160), 0.92, 2, "car"),
    ]
    tracks_f1 = [
        _make_obj(1, 30, 45, "person"),
        _make_obj(2, 80, 45, "person"),
        _make_obj(3, 250, 130, "car"),
    ]
    engine.update(dets_f1, tracks_f1, fps=24.0, frame_width=640, frame_height=480)

    # Frame 2: only 1 person (ID 1) and 1 new car (ID 4) visible
    dets_f2 = [
        Detection((12, 10, 52, 80), 0.91, 0, "person"),
        Detection((220, 100, 320, 160), 0.89, 2, "car"),
    ]
    tracks_f2 = [
        _make_obj(1, 32, 45, "person"),
        _make_obj(4, 270, 130, "car"),
    ]
    engine.update(dets_f2, tracks_f2, fps=26.0, frame_width=640, frame_height=480)

    summary = engine.get_summary()
    assert summary["frames_processed"] == 2
    assert summary["total_detections"] == 5
    assert summary["current_active_count"] == 2
    assert summary["total_unique_objects"] == 4
    assert summary["current_counts_by_class"] == {"person": 1, "car": 1}
    assert summary["unique_counts_by_class"] == {"person": 2, "car": 2}
    assert summary["average_fps"] == 25.0
    assert summary["resolution"] == "640x480"

    hist_df = engine.get_history_dataframe()
    assert len(hist_df) == 2

    # Ensure Plotly builders produce figures cleanly
    assert build_category_distribution_chart(summary["unique_counts_by_class"]).data
    assert build_category_donut_chart(summary["unique_counts_by_class"]).data
    assert build_activity_timeline_chart(hist_df).data
    assert build_fps_chart(hist_df).data
    assert build_zone_line_comparison_chart(
        summary["zone_summary"], summary["line_summary"]
    ).data
