"""
tests/test_tracker.py
Unit tests for the SORT algorithm (Kalman Filter + Hungarian assignment)
and the high-level ObjectTracker wrapper (IDs, colors, movement trails).
Note: Synthetic trajectories are used strictly to test tracking math.
"""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sort import Sort, convert_bbox_to_z, convert_x_to_bbox, iou_batch
from tracker import ObjectTracker
from utils import get_color_for_id


def test_iou_batch_accuracy():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float64)

    iou = iou_batch(a, b)
    assert iou.shape == (2, 2)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 50.0 / 150.0)
    assert np.isclose(iou[1, 0], 0.0)


def test_bbox_kalman_conversion_roundtrip():
    bbox = np.array([100.0, 50.0, 220.0, 170.0])
    z = convert_bbox_to_z(bbox)
    restored = convert_x_to_bbox(z)[0]
    assert np.allclose(bbox, restored, atol=1e-4)


def test_sort_assigns_and_maintains_consistent_ids():
    tracker = Sort(max_age=5, min_hits=2, iou_threshold=0.3)

    # Two separate objects moving steadily to the right across 8 frames
    ids_obj_a = []
    ids_obj_b = []
    for step in range(8):
        shift = step * 8
        dets = np.array(
            [
                [10 + shift, 20, 70 + shift, 120, 0.9],
                [250 + shift, 200, 330 + shift, 280, 0.85],
            ],
            dtype=np.float64,
        )
        tracks = tracker.update(dets, class_ids=[0, 2])
        assert len(tracks) == 2

        # Identify tracks by vertical position (top vs bottom)
        sorted_tracks = tracks[tracks[:, 1].argsort()]
        ids_obj_a.append(int(sorted_tracks[0, 4]))
        ids_obj_b.append(int(sorted_tracks[1, 4]))

    assert len(set(ids_obj_a)) == 1
    assert len(set(ids_obj_b)) == 1
    assert ids_obj_a[0] != ids_obj_b[0]


def test_sort_recovers_after_temporary_missed_detection():
    tracker = Sort(max_age=5, min_hits=1, iou_threshold=0.3)

    # Establish track across 4 frames with rightward motion
    initial_id = None
    for step in range(4):
        shift = step * 5
        dets = np.array([[50 + shift, 50, 110 + shift, 130, 0.95]])
        tracks = tracker.update(dets, class_ids=[0])
        assert len(tracks) == 1
        initial_id = int(tracks[0, 4])

    # Drop detection for 2 frames (object temporarily occluded)
    assert tracker.update(np.empty((0, 5))).shape == (0, 5)
    assert tracker.update(np.empty((0, 5))).shape == (0, 5)

    # Re-detect near predicted location
    shift = 6 * 5
    dets_reappear = np.array([[50 + shift, 50, 110 + shift, 130, 0.93]])
    tracks = tracker.update(dets_reappear, class_ids=[0])
    assert len(tracks) == 1
    assert int(tracks[0, 4]) == initial_id


def test_sort_expires_track_after_max_age():
    tracker = Sort(max_age=3, min_hits=1, iou_threshold=0.3)
    dets = np.array([[20, 20, 80, 80, 0.9]])
    first_id = int(tracker.update(dets)[0, 4])

    # Miss more than max_age frames
    for _ in range(5):
        tracker.update(np.empty((0, 5)))

    assert len(tracker.trackers) == 0

    # New detection gets a brand-new ID
    new_id = int(tracker.update(dets)[0, 4])
    assert new_id != first_id


def test_object_tracker_trails_colors_and_metadata():
    obj_tracker = ObjectTracker(max_age=5, min_hits=1, iou_threshold=0.3, trail_length=4)

    for step in range(6):
        shift = step * 6
        dets = np.array([[100 + shift, 100, 160 + shift, 200, 0.88]])
        tracked = obj_tracker.update(dets, class_ids=[0])
        assert len(tracked) == 1
        t = tracked[0]
        assert t.class_name == "person"
        assert t.color_bgr == get_color_for_id(t.track_id)
        # Trail length must be capped at trail_length=4
        assert len(t.trail) <= 4

    assert len(tracked[0].trail) == 4
    assert obj_tracker.get_total_unique_count() == 1
    history = obj_tracker.get_track_history()
    assert len(history) == 1
    assert history[0]["frames_seen"] == 6
