"""
config.py
Central configuration for VISIONTRACK AI – Object Detection and Tracking System.

Contains directory paths, default detection/tracking hyperparameters,
COCO class metadata, overlay defaults, and restricted zone / virtual line
presets (stored in normalized 0.0–1.0 coordinates so they scale cleanly
to any webcam or video resolution).
"""

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODELS_DIR: Path = BASE_DIR / "models"
ASSETS_DIR: Path = BASE_DIR / "assets"
VIDEOS_DIR: Path = BASE_DIR / "videos"
DATA_DIR: Path = BASE_DIR / "data"
HISTORY_DB_PATH: Path = DATA_DIR / "visiontrack_history.db"
OUTPUT_DIR: Path = BASE_DIR / "output"
SCREENSHOTS_DIR: Path = OUTPUT_DIR / "screenshots"
PROCESSED_VIDEOS_DIR: Path = OUTPUT_DIR / "processed_videos"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"

DEFAULT_MODEL_NAME: str = "yolov8n.pt"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / DEFAULT_MODEL_NAME

# Available YOLO model choices shown in the Settings UI
AVAILABLE_MODELS: List[str] = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        MODELS_DIR,
        ASSETS_DIR,
        VIDEOS_DIR,
        DATA_DIR,
        OUTPUT_DIR,
        SCREENSHOTS_DIR,
        PROCESSED_VIDEOS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_NAME: str = "VISIONTRACK AI"
APP_SUBTITLE: str = "Intelligent Object Detection & Tracking System"
APP_VERSION: str = "1.0.0"

SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov")

# ---------------------------------------------------------------------------
# Default Detection & Tracking Parameters
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE: float = 0.35
DEFAULT_NMS_IOU: float = 0.45
DEFAULT_DEVICE: str = "auto"  # "auto" | "cpu" | "cuda"

# SORT tracking parameters
DEFAULT_SORT_MAX_AGE: int = 20       # Frames to keep alive without detection
DEFAULT_SORT_MIN_HITS: int = 3       # Consecutive hits before confirming a track
DEFAULT_SORT_IOU_THRESHOLD: float = 0.3

# Visual overlay defaults
DEFAULT_SHOW_BOXES: bool = True
DEFAULT_SHOW_LABELS: bool = True
DEFAULT_SHOW_CONFIDENCE: bool = True
DEFAULT_SHOW_IDS: bool = True
DEFAULT_SHOW_TRAILS: bool = True
DEFAULT_TRAIL_LENGTH: int = 30
DEFAULT_SHOW_ZONE: bool = False
DEFAULT_SHOW_LINE: bool = False
DEFAULT_SHOW_HUD: bool = True

# ---------------------------------------------------------------------------
# Normalized Geometry Defaults (0.0 – 1.0 of frame width/height)
# ---------------------------------------------------------------------------
DEFAULT_ZONE_PRESET: str = "Center Box"
ZONE_PRESETS: Dict[str, List[Tuple[float, float]]] = {
    "Center Box": [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)],
    "Left Half": [(0.05, 0.08), (0.48, 0.08), (0.48, 0.92), (0.05, 0.92)],
    "Right Half": [(0.52, 0.08), (0.95, 0.08), (0.95, 0.92), (0.52, 0.92)],
    "Bottom Area": [(0.05, 0.55), (0.95, 0.55), (0.95, 0.95), (0.05, 0.95)],
    "Entrance Trapezoid": [(0.30, 0.35), (0.70, 0.35), (0.90, 0.92), (0.10, 0.92)],
}

DEFAULT_LINE_START: Tuple[float, float] = (0.05, 0.50)
DEFAULT_LINE_END: Tuple[float, float] = (0.95, 0.50)
DEFAULT_LINE_COOLDOWN_FRAMES: int = 12

# ---------------------------------------------------------------------------
# COCO Class List (80 standard classes used by YOLOv8 pretrained weights)
# ---------------------------------------------------------------------------
COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# Commonly monitored classes displayed first in UI filters
PRIORITY_CLASSES: List[str] = [
    "person", "car", "bus", "truck", "bicycle", "motorcycle",
    "chair", "laptop", "cell phone", "bottle", "backpack", "cup",
]

# Default color palette (BGR tuples for OpenCV) used as vibrant track colors
TRACK_COLOR_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (255, 166, 0),    # Cyan-Blue
    (99, 219, 52),    # Vivid Green
    (112, 89, 255),   # Coral Red
    (255, 119, 178),  # Soft Purple
    (0, 214, 255),    # Amber Yellow
    (255, 229, 0),    # Electric Cyan
    (180, 105, 255),  # Hot Pink
    (80, 175, 255),   # Warm Orange
    (130, 255, 180),  # Mint
    (255, 144, 30),   # Dodger Blue
    (147, 20, 255),   # Deep Magenta
    (0, 252, 124),    # Lawn Green
]

# Default session settings dictionary
def get_default_settings() -> Dict:
    """Return a fresh copy of default application settings."""
    return {
        "model_name": DEFAULT_MODEL_NAME,
        "confidence": DEFAULT_CONFIDENCE,
        "nms_iou": DEFAULT_NMS_IOU,
        "device": DEFAULT_DEVICE,
        "selected_classes": [],  # Empty list means "detect all COCO classes"
        "sort_max_age": DEFAULT_SORT_MAX_AGE,
        "sort_min_hits": DEFAULT_SORT_MIN_HITS,
        "sort_iou_threshold": DEFAULT_SORT_IOU_THRESHOLD,
        "show_boxes": DEFAULT_SHOW_BOXES,
        "show_labels": DEFAULT_SHOW_LABELS,
        "show_confidence": DEFAULT_SHOW_CONFIDENCE,
        "show_ids": DEFAULT_SHOW_IDS,
        "show_trails": DEFAULT_SHOW_TRAILS,
        "trail_length": DEFAULT_TRAIL_LENGTH,
        "show_zone": DEFAULT_SHOW_ZONE,
        "zone_enabled": DEFAULT_SHOW_ZONE,
        "zone_preset": DEFAULT_ZONE_PRESET,
        "zone_points": list(ZONE_PRESETS[DEFAULT_ZONE_PRESET]),
        "show_line": DEFAULT_SHOW_LINE,
        "line_enabled": DEFAULT_SHOW_LINE,
        "line_orientation": "Horizontal",
        "line_position": 0.50,
        "line_start": DEFAULT_LINE_START,
        "line_end": DEFAULT_LINE_END,
        "show_hud": DEFAULT_SHOW_HUD,
        "export_video": False,
        "keep_original_video": False,
        "camera_index": 0,
    }
