"""
sort.py
SORT: Simple Online and Realtime Tracking

A clean, self-contained, production-ready implementation of the SORT algorithm
(Bewley et al., 2016) using:
  1. A 7-state constant-velocity Kalman Filter:
       x = [u, v, s, r, u', v', s']^T
     where:
       (u, v) = bounding box center coordinates
       s      = bounding box scale (area = w * h)
       r      = bounding box aspect ratio (w / h), assumed constant
       (u', v', s') = velocities of center and scale
  2. Pairwise IoU (Intersection over Union) cost matrix between detections
     and predicted tracker bounding boxes.
  3. Hungarian Algorithm (scipy.optimize.linear_sum_assignment) for optimal
     one-to-one data association.

Implemented purely with NumPy and SciPy (no external filterpy dependency).
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """
    Compute vectorized pairwise IoU between two sets of boxes in
    [x1, y1, x2, y2] format.

    Args:
        bb_test: Array of shape (N, 4) — current frame detections.
        bb_gt:   Array of shape (M, 4) — predicted tracker boxes.

    Returns:
        IoU matrix of shape (N, M) with values in [0.0, 1.0].
    """
    if bb_test.size == 0 or bb_gt.size == 0:
        return np.zeros((bb_test.shape[0], bb_gt.shape[0]), dtype=np.float64)

    bb_gt = np.expand_dims(bb_gt, 0)     # (1, M, 4)
    bb_test = np.expand_dims(bb_test, 1)  # (N, 1, 4)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter_area = inter_w * inter_h

    area_test = np.maximum(0.0, bb_test[..., 2] - bb_test[..., 0]) * np.maximum(
        0.0, bb_test[..., 3] - bb_test[..., 1]
    )
    area_gt = np.maximum(0.0, bb_gt[..., 2] - bb_gt[..., 0]) * np.maximum(
        0.0, bb_gt[..., 3] - bb_gt[..., 1]
    )

    union = area_test + area_gt - inter_area
    return np.where(union > 0.0, inter_area / union, 0.0)


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """
    Convert bounding box [x1, y1, x2, y2] to Kalman measurement vector
    z = [u, v, s, r]^T (center x, center y, area, aspect ratio).
    """
    w = max(1e-6, float(bbox[2] - bbox[0]))
    h = max(1e-6, float(bbox[3] - bbox[1]))
    u = float(bbox[0]) + w * 0.5
    v = float(bbox[1]) + h * 0.5
    s = w * h
    r = w / h
    return np.array([[u], [v], [s], [r]], dtype=np.float64)


def convert_x_to_bbox(x: np.ndarray, score: Optional[float] = None) -> np.ndarray:
    """
    Convert Kalman state vector [u, v, s, r, ...] back to [x1, y1, x2, y2]
    (or [x1, y1, x2, y2, score] when score is provided).
    """
    s = max(1e-6, float(x[2, 0]))
    r = max(1e-6, float(x[3, 0]))
    w = np.sqrt(s * r)
    h = s / w
    u = float(x[0, 0])
    v = float(x[1, 0])

    bbox = [u - w * 0.5, v - h * 0.5, u + w * 0.5, v + h * 0.5]
    if score is None:
        return np.array([bbox], dtype=np.float64)
    return np.array([bbox + [score]], dtype=np.float64)


class ConstantVelocityKalmanFilter:
    """
    Linear Kalman Filter implementing the constant-velocity motion model
    used in SORT (dim_x=7, dim_z=4).
    """

    def __init__(self) -> None:
        # State vector: [u, v, s, r, u', v', s']^T
        self.x = np.zeros((7, 1), dtype=np.float64)

        # State transition matrix F (dt = 1 frame)
        self.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )

        # Measurement matrix H (we observe [u, v, s, r])
        self.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=np.float64,
        )

        # Measurement noise covariance R (higher uncertainty on scale & ratio)
        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        # State estimate covariance P (high initial uncertainty for velocities)
        self.P = np.eye(7, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 1000.0

        # Process noise covariance Q
        self.Q = np.eye(7, dtype=np.float64)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01

        self._I = np.eye(7, dtype=np.float64)

    def predict(self) -> None:
        """Predict next state and covariance using the motion model."""
        # Guard against negative scale (area) during fast shrinking predictions
        if (self.x[6, 0] + self.x[2, 0]) <= 0.0:
            self.x[6, 0] = 0.0

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        """Correct state estimate with a new bounding box measurement z."""
        y = z - (self.H @ self.x)                      # Innovation
        S = self.H @ self.P @ self.H.T + self.R        # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.pinv(S)      # Kalman gain
        self.x = self.x + (K @ y)

        # Joseph form keeps covariance matrix numerically symmetric & PSD
        I_KH = self._I - (K @ self.H)
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T


class KalmanBoxTracker:
    """Represents the internal state of an individual tracked object."""

    def __init__(
        self,
        bbox: np.ndarray,
        track_id: int,
        class_id: int = -1,
        confidence: float = 0.0,
    ) -> None:
        self.kf = ConstantVelocityKalmanFilter()
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        self.id: int = track_id
        self.class_id: int = int(class_id)
        self.confidence: float = float(confidence)
        self.time_since_update: int = 0
        self.hits: int = 1
        self.hit_streak: int = 1
        self.age: int = 0
        self.history: List[np.ndarray] = []

    def update(
        self,
        bbox: np.ndarray,
        class_id: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> None:
        """Update tracker state with an associated detection."""
        self.time_since_update = 0
        self.history.clear()
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

        if class_id is not None:
            self.class_id = int(class_id)
        if confidence is not None:
            self.confidence = float(confidence)

    def predict(self) -> np.ndarray:
        """Advance state estimate by one frame and return predicted bbox."""
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        predicted = convert_x_to_bbox(self.kf.x)
        self.history.append(predicted)
        return predicted

    def get_state(self) -> np.ndarray:
        """Return current estimated bounding box as shape (1, 4)."""
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Match current frame detections to predicted tracker boxes using the
    Hungarian algorithm on the negative IoU cost matrix.

    Returns:
        matches:             (K, 2) array of [detection_idx, tracker_idx] pairs
        unmatched_detections: (U,) array of detection indices
        unmatched_trackers:   (V,) array of tracker indices
    """
    num_dets = len(detections)
    num_trks = len(trackers)

    if num_trks == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(num_dets, dtype=int),
            np.empty((0,), dtype=int),
        )
    if num_dets == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(num_trks, dtype=int),
        )

    iou_matrix = iou_batch(detections[:, :4], trackers[:, :4])

    # Solve optimal linear assignment maximizing total IoU
    det_indices, trk_indices = linear_sum_assignment(-iou_matrix)
    matched_indices = np.column_stack((det_indices, trk_indices))

    unmatched_detections = [d for d in range(num_dets) if d not in matched_indices[:, 0]]
    unmatched_trackers = [t for t in range(num_trks) if t not in matched_indices[:, 1]]

    # Filter out weak associations below iou_threshold
    matches: List[np.ndarray] = []
    for d, t in matched_indices:
        if iou_matrix[d, t] < iou_threshold:
            unmatched_detections.append(int(d))
            unmatched_trackers.append(int(t))
        else:
            matches.append(np.array([[d, t]], dtype=int))

    if matches:
        matches_arr = np.vstack(matches)
    else:
        matches_arr = np.empty((0, 2), dtype=int)

    return (
        matches_arr,
        np.array(unmatched_detections, dtype=int),
        np.array(unmatched_trackers, dtype=int),
    )


class Sort:
    """
    Main SORT multi-object tracker.

    Usage:
        tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
        tracks = tracker.update(detections)
    where `detections` is an (N, 5) array [[x1, y1, x2, y2, score], ...].
    """

    def __init__(
        self,
        max_age: int = 20,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max(1, int(max_age))
        self.min_hits = max(1, int(min_hits))
        self.iou_threshold = float(iou_threshold)
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count: int = 0
        self._next_id: int = 1  # Instance-scoped IDs (safe across multiple trackers)

    def reset(self) -> None:
        """Clear all active tracks and reset ID counter."""
        self.trackers.clear()
        self.frame_count = 0
        self._next_id = 1

    def update(
        self,
        dets: Optional[np.ndarray] = None,
        class_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """
        Update tracker state with current frame detections.

        Must be called once for every frame (even when there are zero
        detections) so Kalman predictions and aging remain accurate.

        Args:
            dets:      Optional (N, 5) array of [x1, y1, x2, y2, score].
            class_ids: Optional length-N sequence of integer COCO class IDs
                       aligned with `dets` to preserve class metadata per ID.

        Returns:
            (M, 5) numpy array of active confirmed tracks:
            [[x1, y1, x2, y2, track_id], ...]
        """
        self.frame_count += 1

        if dets is None or len(dets) == 0:
            dets_arr = np.empty((0, 5), dtype=np.float64)
        else:
            dets_arr = np.asarray(dets, dtype=np.float64)
            if dets_arr.ndim == 1:
                dets_arr = dets_arr.reshape(1, -1)

        # 1. Predict next state for all existing trackers
        trks = np.zeros((len(self.trackers), 5), dtype=np.float64)
        to_del: List[int] = []
        for t_idx, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t_idx] = [pos[0], pos[1], pos[2], pos[3], 0.0]
            if np.any(np.isnan(pos)):
                to_del.append(t_idx)

        for t_idx in reversed(to_del):
            self.trackers.pop(t_idx)
        if to_del:
            trks = np.delete(trks, to_del, axis=0)

        # 2. Match detections to predicted tracker boxes
        matched, unmatched_dets, _ = associate_detections_to_trackers(
            dets_arr, trks, self.iou_threshold
        )

        # 3. Update matched trackers with assigned detections
        for d_idx, t_idx in matched:
            cls_id = int(class_ids[d_idx]) if class_ids is not None else None
            conf = float(dets_arr[d_idx, 4]) if dets_arr.shape[1] >= 5 else None
            self.trackers[t_idx].update(dets_arr[d_idx, :4], class_id=cls_id, confidence=conf)

        # 4. Spawn new trackers for unmatched detections
        for d_idx in unmatched_dets:
            cls_id = int(class_ids[d_idx]) if class_ids is not None else -1
            conf = float(dets_arr[d_idx, 4]) if dets_arr.shape[1] >= 5 else 0.0
            new_trk = KalmanBoxTracker(
                dets_arr[d_idx, :4],
                track_id=self._next_id,
                class_id=cls_id,
                confidence=conf,
            )
            self._next_id += 1
            self.trackers.append(new_trk)

        # 5. Collect confirmed tracks and prune expired ones
        outputs: List[np.ndarray] = []
        for idx in range(len(self.trackers) - 1, -1, -1):
            trk = self.trackers[idx]
            is_confirmed = (
                trk.time_since_update < 1
                and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)
            )
            if is_confirmed:
                bbox = trk.get_state()[0]
                outputs.append(np.array([bbox[0], bbox[1], bbox[2], bbox[3], trk.id]))

            if trk.time_since_update > self.max_age:
                self.trackers.pop(idx)

        if outputs:
            return np.vstack(outputs)
        return np.empty((0, 5), dtype=np.float64)

    def get_tracker_metadata(self, track_id: int) -> Tuple[int, float]:
        """Return (class_id, confidence) stored for an active track ID."""
        for trk in self.trackers:
            if trk.id == track_id:
                return (trk.class_id, trk.confidence)
        return (-1, 0.0)
