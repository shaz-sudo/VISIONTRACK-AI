"""
detector.py
Real YOLOv8 Object Detector using the Ultralytics library.

Features:
- Lazy/single-instance model loading with safe path resolution
- Automatic CPU inference with optional CUDA GPU acceleration
- Adjustable confidence threshold, NMS IoU threshold, and class filtering
- Clean structured output (Detection dataclass + NumPy arrays for SORT)
- Explicit, informative error handling for missing model weights or packages
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    COCO_CLASSES,
    DEFAULT_CONFIDENCE,
    DEFAULT_DEVICE,
    DEFAULT_MODEL_PATH,
    DEFAULT_NMS_IOU,
    MODELS_DIR,
)
from utils import detect_available_device


class DetectorError(RuntimeError):
    """Raised when the YOLO detector cannot be loaded or run."""


@dataclass
class Detection:
    """Single object detection emitted by YOLOv8."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str


def parse_yolo_boxes(
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    class_ids: np.ndarray,
    class_names: Dict[int, str],
    confidence_threshold: float = DEFAULT_CONFIDENCE,
    allowed_class_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Detection], np.ndarray, List[int]]:
    """
    Filter raw detection arrays and convert them into structured Detection
    objects plus the (N, 5) NumPy array expected by SORT.

    Keeping this helper separate makes detection filtering and output
    formatting cleanly unit-testable without needing GPU/model weights.
    """
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return [], np.empty((0, 5), dtype=np.float64), []

    allowed_set = (
        {name.strip().lower() for name in allowed_class_names if name.strip()}
        if allowed_class_names
        else None
    )

    detections: List[Detection] = []
    sort_rows: List[List[float]] = []
    filtered_class_ids: List[int] = []

    for i in range(len(boxes_xyxy)):
        conf = float(confidences[i])
        if conf < confidence_threshold:
            continue

        cls_id = int(class_ids[i])
        cls_name = class_names.get(cls_id, f"class_{cls_id}")

        if allowed_set is not None and cls_name.lower() not in allowed_set:
            continue

        x1, y1, x2, y2 = (float(v) for v in boxes_xyxy[i][:4])
        if x2 <= x1 or y2 <= y1:
            continue

        detections.append(
            Detection(
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                class_id=cls_id,
                class_name=cls_name,
            )
        )
        sort_rows.append([x1, y1, x2, y2, conf])
        filtered_class_ids.append(cls_id)

    sort_array = (
        np.array(sort_rows, dtype=np.float64)
        if sort_rows
        else np.empty((0, 5), dtype=np.float64)
    )
    return detections, sort_array, filtered_class_ids


class ObjectDetector:
    """
    Wraps an Ultralytics YOLOv8 model for real-time frame-by-frame detection.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        confidence: float = DEFAULT_CONFIDENCE,
        iou_threshold: float = DEFAULT_NMS_IOU,
        device: str = DEFAULT_DEVICE,
        allowed_classes: Optional[Sequence[str]] = None,
        auto_download: bool = False,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        self.device_preference = device
        self.device = detect_available_device(device)
        self.allowed_classes = list(allowed_classes) if allowed_classes else []
        self.auto_download = auto_download

        self.model = None
        self.class_names: Dict[int, str] = {i: name for i, name in enumerate(COCO_CLASSES)}
        self._load_model()

    def _resolve_model_location(self) -> Path:
        """
        Resolve model path inside models/ if only a filename was passed,
        and verify that weights exist locally (unless auto_download is True).
        """
        candidate = self.model_path
        if not candidate.is_absolute() and not candidate.exists():
            in_models = MODELS_DIR / candidate.name
            if in_models.exists():
                candidate = in_models

        if not candidate.exists() and not self.auto_download:
            raise DetectorError(
                f"YOLO model file not found at '{candidate}'. "
                f"Download '{candidate.name}' into '{MODELS_DIR}' "
                "or enable auto-download before starting detection."
            )
        return candidate

    def _load_model(self) -> None:
        """Verify weights path, import Ultralytics, and load YOLOv8 onto the chosen device."""
        # Resolve and validate local model file first for fast, clear error feedback
        resolved_path = self._resolve_model_location()

        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise DetectorError(
                "The 'ultralytics' package is not installed. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc
        except Exception as exc:
            raise DetectorError(
                f"Failed to import 'ultralytics': {exc}"
            ) from exc

        try:
            # Ensure target directory exists when auto-downloading weights
            if not resolved_path.exists():
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                target = MODELS_DIR / resolved_path.name
            else:
                target = resolved_path

            self.model = YOLO(str(target))
            if hasattr(self.model, "names") and isinstance(self.model.names, dict):
                self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
        except Exception as exc:
            raise DetectorError(
                f"Failed to load YOLO model '{resolved_path}': {exc}"
            ) from exc

    def update_config(
        self,
        confidence: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        allowed_classes: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        """Dynamically adjust inference thresholds without reloading weights."""
        if confidence is not None:
            self.confidence = float(max(0.05, min(0.95, confidence)))
        if iou_threshold is not None:
            self.iou_threshold = float(max(0.10, min(0.95, iou_threshold)))
        if allowed_classes is not None:
            self.allowed_classes = list(allowed_classes)
        if device is not None and device != self.device_preference:
            self.device_preference = device
            self.device = detect_available_device(device)

    def detect(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[Detection], np.ndarray, List[int]]:
        """
        Run YOLOv8 inference on a single BGR OpenCV frame.

        Returns:
            detections:    List of Detection dataclasses
            sort_dets:     (N, 5) float64 numpy array [[x1, y1, x2, y2, score], ...]
            class_ids:     List of N integer COCO class IDs aligned with sort_dets
        """
        if self.model is None:
            raise DetectorError("YOLO model is not loaded.")
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return [], np.empty((0, 5), dtype=np.float64), []

        try:
            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectorError(f"YOLO inference failed: {exc}") from exc

        if not results:
            return [], np.empty((0, 5), dtype=np.float64), []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return [], np.empty((0, 5), dtype=np.float64), []

        boxes_xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        return parse_yolo_boxes(
            boxes_xyxy=boxes_xyxy,
            confidences=confidences,
            class_ids=class_ids,
            class_names=self.class_names,
            confidence_threshold=self.confidence,
            allowed_class_names=self.allowed_classes or None,
        )

    def get_model_info(self) -> Dict[str, str]:
        """Return concise metadata about the active detector."""
        return {
            "model": self.model_path.name,
            "path": str(self.model_path),
            "device": self.device.upper(),
            "classes": str(len(self.class_names)),
        }
