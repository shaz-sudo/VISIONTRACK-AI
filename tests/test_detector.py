"""
tests/test_detector.py
Unit tests for detector output parsing, filtering, and error handling.
Note: Synthetic bounding-box arrays are used strictly to test parsing logic
and error paths without asserting fake model detections.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import COCO_CLASSES
from detector import Detection, DetectorError, ObjectDetector, parse_yolo_boxes
from utils import format_object_label, is_valid_video_extension


def _class_map():
    return {i: name for i, name in enumerate(COCO_CLASSES)}


def test_parse_yolo_boxes_filters_by_confidence():
    boxes = np.array(
        [
            [10, 20, 100, 200],
            [30, 40, 150, 220],
            [50, 60, 180, 240],
        ],
        dtype=np.float32,
    )
    confs = np.array([0.92, 0.25, 0.65], dtype=np.float32)
    cls_ids = np.array([0, 2, 2], dtype=int)  # person, car, car

    dets, sort_arr, filtered_ids = parse_yolo_boxes(
        boxes, confs, cls_ids, _class_map(), confidence_threshold=0.50
    )

    assert len(dets) == 2
    assert isinstance(dets[0], Detection)
    assert dets[0].class_name == "person"
    assert dets[1].class_name == "car"
    assert sort_arr.shape == (2, 5)
    assert filtered_ids == [0, 2]
    assert np.isclose(sort_arr[0, 4], 0.92, atol=1e-4)


def test_parse_yolo_boxes_filters_by_allowed_classes():
    boxes = np.array(
        [
            [10, 10, 60, 80],
            [100, 100, 200, 180],
            [250, 50, 320, 140],
        ],
        dtype=np.float32,
    )
    confs = np.array([0.88, 0.91, 0.85], dtype=np.float32)
    cls_ids = np.array([0, 2, 67], dtype=int)  # person, car, cell phone

    dets, sort_arr, filtered_ids = parse_yolo_boxes(
        boxes,
        confs,
        cls_ids,
        _class_map(),
        confidence_threshold=0.30,
        allowed_class_names=["person", "cell phone"],
    )

    assert [d.class_name for d in dets] == ["person", "cell phone"]
    assert filtered_ids == [0, 67]
    assert sort_arr.shape == (2, 5)


def test_parse_yolo_boxes_handles_empty_and_degenerate_boxes():
    empty_dets, empty_arr, empty_ids = parse_yolo_boxes(
        np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int), _class_map()
    )
    assert empty_dets == []
    assert empty_arr.shape == (0, 5)
    assert empty_ids == []

    # Invalid zero-width box should be skipped
    bad_boxes = np.array([[50, 50, 50, 120], [10, 20, 40, 80]], dtype=np.float32)
    bad_confs = np.array([0.9, 0.8], dtype=np.float32)
    bad_cls = np.array([0, 0], dtype=int)

    dets, sort_arr, _ = parse_yolo_boxes(bad_boxes, bad_confs, bad_cls, _class_map())
    assert len(dets) == 1
    assert sort_arr.shape == (1, 5)


def test_missing_model_file_raises_detector_error(tmp_path):
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(DetectorError):
        ObjectDetector(model_path=missing, auto_download=False)


def test_format_object_label_and_video_extension_validation():
    assert format_object_label("person", 1, 0.94) == "Person | ID: 1 | 94%"
    assert format_object_label("car", 7, 0.81, show_confidence=False) == "Car | ID: 7"
    assert format_object_label("bus", 3, 0.72, show_label=False, show_id=False) == "72%"

    assert is_valid_video_extension("traffic.mp4") is True
    assert is_valid_video_extension("clip.AVI") is True
    assert is_valid_video_extension("demo.mov") is True
    assert is_valid_video_extension("notes.txt") is False
    assert is_valid_video_extension("photo.png") is False
