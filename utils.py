"""
utils.py
Utility helpers for VISIONTRACK AI:
- Deterministic ID-to-color mapping
- OpenCV annotation helpers (boxes, labels, trails, zone, virtual line, HUD)
- File validation, timestamped naming, screenshot saving
- Safe BGR/RGB conversion and CUDA availability detection
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import colorsys
import math

import cv2
import numpy as np

from config import (
    SCREENSHOTS_DIR,
    SUPPORTED_VIDEO_EXTENSIONS,
    TRACK_COLOR_PALETTE_BGR,
)


def get_color_for_id(track_id: int) -> Tuple[int, int, int]:
    """
    Generate a consistent, visually distinct BGR color for a given tracking ID.
    Uses the curated palette first, then golden-angle HSV spacing so even
    hundreds of unique IDs keep crisp, distinct colors.
    """
    if track_id < 0:
        return (200, 200, 200)

    palette_size = len(TRACK_COLOR_PALETTE_BGR)
    if track_id < palette_size:
        return TRACK_COLOR_PALETTE_BGR[track_id]

    # Golden angle hue spacing for distinct colors beyond the palette
    hue = (track_id * 0.618033988749895) % 1.0
    sat = 0.78
    val = 0.96
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (int(b * 255), int(g * 255), int(r * 255))


def bgr_to_hex(color_bgr: Tuple[int, int, int]) -> str:
    """Convert an OpenCV BGR tuple to a CSS hex color string."""
    b, g, r = color_bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image array to RGB for Streamlit/Pillow display."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def normalized_to_pixel_points(
    norm_points: Sequence[Tuple[float, float]],
    width: int,
    height: int,
) -> List[Tuple[int, int]]:
    """Convert normalized (0.0–1.0) coordinates to clamped integer pixel coords."""
    points: List[Tuple[int, int]] = []
    for nx, ny in norm_points:
        px = int(max(0, min(width - 1, round(nx * width))))
        py = int(max(0, min(height - 1, round(ny * height))))
        points.append((px, py))
    return points


def format_object_label(
    class_name: str,
    track_id: int,
    confidence: float,
    show_label: bool = True,
    show_id: bool = True,
    show_confidence: bool = True,
) -> str:
    """Build a readable overlay label such as 'Person | ID: 1 | 94%'."""
    parts: List[str] = []
    if show_label:
        parts.append(class_name.capitalize())
    if show_id:
        parts.append(f"ID: {track_id}")
    if show_confidence:
        pct = int(round(max(0.0, min(1.0, confidence)) * 100))
        parts.append(f"{pct}%")
    return " | ".join(parts)


def draw_label_pill(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    font_scale: float = 0.52,
    thickness: int = 1,
) -> None:
    """Draw a high-contrast rounded-feel label tag above or inside a bounding box."""
    if not text:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    h, w = frame.shape[:2]

    pad_x, pad_y = 6, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    # Keep pill inside frame bounds
    top_y = y - box_h
    if top_y < 0:
        top_y = y + 2
    left_x = max(0, min(w - box_w - 1, x))
    right_x = min(w - 1, left_x + box_w)
    bottom_y = min(h - 1, top_y + box_h)

    cv2.rectangle(frame, (left_x, top_y), (right_x, bottom_y), bg_color, -1)

    # Pick dark or light text depending on background luminance
    b, g, r = bg_color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    text_color = (15, 18, 25) if luminance > 155 else (255, 255, 255)

    cv2.putText(
        frame,
        text,
        (left_x + pad_x, bottom_y - baseline - pad_y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_corner_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_ratio: float = 0.18,
) -> None:
    """Draw a clean bounding box with crisp highlighted corner brackets."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cl = max(8, int(min(bw, bh) * corner_ratio))
    ct = thickness + 1

    # Top-left
    cv2.line(frame, (x1, y1), (x1 + cl, y1), color, ct, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + cl), color, ct, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - cl, y1), color, ct, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + cl), color, ct, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + cl, y2), color, ct, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - cl), color, ct, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - cl, y2), color, ct, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - cl), color, ct, cv2.LINE_AA)


def draw_trail(
    frame: np.ndarray,
    points: Sequence[Tuple[int, int]],
    color: Tuple[int, int, int],
    max_thickness: int = 3,
) -> None:
    """Draw a tapering movement trail connecting past object center points."""
    n = len(points)
    if n < 2:
        return

    for i in range(1, n):
        # Gradually thicken the trail toward the most recent point
        ratio = i / float(n)
        thickness = max(1, int(math.ceil(ratio * max_thickness)))
        cv2.line(frame, points[i - 1], points[i], color, thickness, cv2.LINE_AA)

    cv2.circle(frame, points[-1], 4, color, -1, cv2.LINE_AA)


def draw_restricted_zone(
    frame: np.ndarray,
    pixel_points: Sequence[Tuple[int, int]],
    has_alert: bool = False,
    inside_count: int = 0,
    label: str = "RESTRICTED ZONE",
) -> None:
    """Render a semi-transparent polygon ROI overlay onto the frame."""
    if len(pixel_points) < 3:
        return

    pts = np.array(pixel_points, dtype=np.int32).reshape((-1, 1, 2))
    color = (68, 68, 255) if has_alert else (0, 185, 255)  # Red on alert, amber otherwise

    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    alpha = 0.22 if has_alert else 0.12
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    badge_text = f"{label} ({inside_count})" if inside_count > 0 else label
    anchor = (pixel_points[0][0], max(24, pixel_points[0][1] - 4))
    draw_label_pill(frame, badge_text, anchor, color, font_scale=0.48, thickness=1)


def draw_virtual_line(
    frame: np.ndarray,
    start: Tuple[int, int],
    end: Tuple[int, int],
    total_crossings: int = 0,
    in_count: int = 0,
    out_count: int = 0,
    color: Tuple[int, int, int] = (255, 220, 40),
) -> None:
    """Render the virtual counting line with endpoint markers and crossing stats."""
    cv2.line(frame, start, end, color, 2, cv2.LINE_AA)
    cv2.circle(frame, start, 6, color, -1, cv2.LINE_AA)
    cv2.circle(frame, end, 6, color, -1, cv2.LINE_AA)

    mid_x = (start[0] + end[0]) // 2
    mid_y = (start[1] + end[1]) // 2
    badge = f"LINE | Total: {total_crossings} (A->B: {in_count}, B->A: {out_count})"
    draw_label_pill(frame, badge, (mid_x - 100, max(24, mid_y - 10)), color, font_scale=0.46)


def draw_hud_overlay(
    frame: np.ndarray,
    fps: float,
    active_count: int,
    unique_count: int,
    frame_index: int,
    has_zone_alert: bool = False,
) -> None:
    """Render a compact, translucent telemetry bar in the top-left corner."""
    h, w = frame.shape[:2]
    panel_w = min(w - 20, 430)
    panel_h = 34 if not has_zone_alert else 58

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (15, 20, 30), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (70, 95, 130), 1)

    hud_text = (
        f"FPS: {fps:5.1f}  |  Active: {active_count}  |  "
        f"Unique: {unique_count}  |  Frame: {frame_index}"
    )
    cv2.putText(
        frame,
        hud_text,
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 240, 255),
        1,
        cv2.LINE_AA,
    )

    if has_zone_alert:
        cv2.putText(
            frame,
            "ALERT: OBJECT INSIDE RESTRICTED ZONE",
            (20, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (85, 85, 255),
            1,
            cv2.LINE_AA,
        )


def is_valid_video_extension(filename: str) -> bool:
    """Check whether a filename has one of the supported video extensions."""
    return Path(filename).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def generate_timestamped_filename(prefix: str, extension: str) -> str:
    """Generate a sortable timestamped filename such as capture_20261225_230501.png."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    ext = extension if extension.startswith(".") else f".{extension}"
    return f"{prefix}_{stamp}{ext}"


def save_screenshot(frame_bgr: np.ndarray, prefix: str = "visiontrack") -> Path:
    """Save a BGR frame as a PNG screenshot in output/screenshots/ and return its path."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = SCREENSHOTS_DIR / generate_timestamped_filename(prefix, ".png")
    success = cv2.imwrite(str(path), frame_bgr)
    if not success:
        raise IOError(f"Failed to write screenshot to {path}")
    return path


def frame_to_png_bytes(frame_bgr: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image into PNG bytes for Streamlit downloads."""
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise ValueError("Could not encode frame to PNG bytes.")
    return buf.tobytes()


def detect_available_device(preference: str = "auto") -> str:
    """
    Determine the inference device ('cpu' or 'cuda') safely.
    Works cleanly even if torch is not installed yet or has no CUDA GPU.
    """
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"

    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    except Exception:
        return "cpu"


def get_system_hardware_info() -> Dict[str, str]:
    """Return a friendly summary of the runtime compute environment."""
    info = {"device": "CPU", "cuda": "Unavailable", "torch": "Not installed"}
    try:
        import torch  # noqa: PLC0415

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda"] = torch.cuda.get_device_name(0)
            info["device"] = "CUDA GPU"
    except Exception:
        pass
    return info


def clamp_bbox(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Clamp floating-point [x1, y1, x2, y2] coordinates inside image bounds."""
    x1 = int(max(0, min(width - 1, round(bbox[0]))))
    y1 = int(max(0, min(height - 1, round(bbox[1]))))
    x2 = int(max(0, min(width - 1, round(bbox[2]))))
    y2 = int(max(0, min(height - 1, round(bbox[3]))))
    return (x1, y1, x2, y2)


def bbox_center(bbox: Sequence[float]) -> Tuple[int, int]:
    """Return integer (cx, cy) center point of a [x1, y1, x2, y2] bounding box."""
    cx = int(round((bbox[0] + bbox[2]) * 0.5))
    cy = int(round((bbox[1] + bbox[3]) * 0.5))
    return (cx, cy)


def list_saved_files(directory: Path, extensions: Iterable[str]) -> List[Path]:
    """Return saved files in a directory matching extensions, newest first."""
    if not directory.exists():
        return []
    ext_set = {e.lower() for e in extensions}
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in ext_set
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
