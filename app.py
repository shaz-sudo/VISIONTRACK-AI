"""
app.py
VISIONTRACK AI – Intelligent Object Detection & Tracking System
CodeAlpha Internship – Task 4

Minimal, light-themed Streamlit dashboard (Warm Ivory, Soft Sage & Forest Green)
integrating:
- Real YOLOv8n object detection (Ultralytics)
- Real SORT multi-object tracking (Kalman Filter + Hungarian Algorithm)
- Live webcam detection & uploaded video analysis (MP4 / AVI / MOV)
- Unique tracking IDs, consistent colors, confidence scores & movement trails
- Configurable polygon restricted zone (ROI) entry/exit alerts
- Configurable bi-directional virtual line crossing counter
- Real-time analytics dashboard with green-themed Plotly charts
- Screenshot capture & processed video export
"""

from datetime import datetime
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from analytics import (
    AnalyticsEngine,
    build_activity_timeline_chart,
    build_category_distribution_chart,
    build_category_donut_chart,
    build_fps_chart,
    build_zone_line_comparison_chart,
)
from config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    AVAILABLE_MODELS,
    COCO_CLASSES,
    DEFAULT_MODEL_NAME,
    DEFAULT_ZONE_PRESET,
    HISTORY_DB_PATH,
    MODELS_DIR,
    PRIORITY_CLASSES,
    PROCESSED_VIDEOS_DIR,
    SCREENSHOTS_DIR,
    STYLES_PATH,
    SUPPORTED_VIDEO_EXTENSIONS,
    VIDEOS_DIR,
    ZONE_PRESETS,
    ensure_directories,
    get_default_settings,
)
from detector import DetectorError, ObjectDetector
from history_db import (
    HistoryDB,
    generate_session_id,
    to_relative_storage_path,
)
from storage_manager import (
    cleanup_temp_uploads,
    delete_files_bulk,
    format_bytes,
    get_storage_usage,
    list_managed_files,
    resolve_relative_path,
    safe_delete_file,
)
from utils import (
    bgr_to_rgb,
    frame_to_png_bytes,
    get_system_hardware_info,
    is_valid_video_extension,
    list_saved_files,
    normalized_to_pixel_points,
    save_screenshot,
)
from video_processor import (
    VideoMetadata,
    VideoProcessor,
    create_video_writer,
    get_video_metadata,
    open_webcam_capture,
)


# ---------------------------------------------------------------------------
# Design Palette Constants (Soft Sage Green + Forest Green + Warm Ivory)
# ---------------------------------------------------------------------------
PALETTE_FOREST = "#365B43"
PALETTE_MUTED = "#648568"
PALETTE_SAGE = "#A8BEA3"
PALETTE_GREY_GREEN = "#748174"
PALETTE_PALE_SAGE = "#DDE8D9"
PALETTE_HEADING = "#28372E"
PALETTE_BORDER = "#DCE4D9"
PALETTE_CHART_SERIES = [
    "#365B43",  # Forest green
    "#648568",  # Muted green
    "#8BA688",  # Medium sage
    "#A8BEA3",  # Sage green
    "#748174",  # Muted grey-green
    "#4B6D54",  # Moss green
    "#B9CCB5",  # Soft sage
    "#556B5D",  # Slate green
]

# Minimal inline SVG line icons (no emojis)
_SVG_LOGO = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="3"></circle>'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"></path>'
    '<path d="M17 3h2a2 2 0 0 1 2 2v2"></path>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"></path>'
    '<path d="M7 21H5a2 2 0 0 1-2-2v-2"></path></svg>'
)
_SVG_CAMERA = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#365B43" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5"></path>'
    '<rect x="2" y="6" width="14" height="12" rx="2"></rect></svg>'
)
_SVG_VIDEO = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#365B43" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<rect width="18" height="18" x="3" y="3" rx="2"></rect>'
    '<path d="m10 8 6 4-6 4Z"></path></svg>'
)
_SVG_CHART = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#365B43" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 3v16a2 2 0 0 0 2 2h16"></path>'
    '<path d="M18 17V9"></path><path d="M13 17V5"></path><path d="M8 17v-3"></path></svg>'
)
_SVG_HISTORY = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#365B43" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path>'
    '<path d="M3 3v5h5"></path><path d="M12 7v5l4 2"></path></svg>'
)


# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} – Object Detection & Tracking",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_custom_css() -> None:
    """Inject assets/styles.css into the Streamlit page."""
    if STYLES_PATH.exists():
        css = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _style_chart_sage(fig, height: Optional[int] = None, trace_colors: Optional[List[str]] = None):
    """
    Restyle a Plotly figure returned by analytics.py into the light
    Warm Ivory / Soft Sage / Forest Green product palette without
    modifying backend analytics logic.
    """
    layout_kwargs = dict(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            color=PALETTE_HEADING,
            family="DM Sans, Segoe UI, system-ui, sans-serif",
            size=12,
        ),
        title=dict(font=dict(size=14, color=PALETTE_HEADING), x=0.02),
        margin=dict(l=46, r=20, t=50, b=42),
        xaxis=dict(
            gridcolor="#EDF1EB",
            zerolinecolor=PALETTE_BORDER,
            linecolor=PALETTE_BORDER,
            tickfont=dict(color=PALETTE_GREY_GREEN, size=11),
            title_font=dict(color=PALETTE_GREY_GREEN, size=11),
        ),
        yaxis=dict(
            gridcolor="#EDF1EB",
            zerolinecolor=PALETTE_BORDER,
            linecolor=PALETTE_BORDER,
            tickfont=dict(color=PALETTE_GREY_GREEN, size=11),
            title_font=dict(color=PALETTE_GREY_GREEN, size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color=PALETTE_GREY_GREEN),
        ),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)

    palette = trace_colors or PALETTE_CHART_SERIES
    for idx, trace in enumerate(fig.data):
        color = palette[idx % len(palette)]
        t_type = getattr(trace, "type", "")
        if t_type == "bar":
            n_pts = len(trace.x) if trace.x is not None else 1
            bar_colors = [palette[i % len(palette)] for i in range(max(1, n_pts))]
            trace.update(
                marker=dict(color=bar_colors, line=dict(width=0)),
                textfont=dict(color=PALETTE_HEADING, size=11),
            )
        elif t_type == "pie":
            trace.update(
                marker=dict(colors=palette, line=dict(color="#FFFFFF", width=2)),
                textfont=dict(color=PALETTE_HEADING, size=11),
            )
        elif t_type == "scatter":
            fill_rgba = (
                "rgba(100, 133, 104, 0.14)"
                if idx == 0
                else "rgba(168, 190, 163, 0.14)"
            )
            update_kw = dict(line=dict(color=color, width=2))
            if getattr(trace, "fill", None):
                update_kw["fillcolor"] = fill_rgba
            trace.update(**update_kw)

    return fig


# ---------------------------------------------------------------------------
# Cached Model Loading & Session State Management
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_yolo_detector(model_name: str, device_pref: str) -> ObjectDetector:
    """
    Load a YOLOv8 model once and cache it across Streamlit reruns.
    Raises DetectorError with actionable guidance if weights are missing.
    """
    model_path = MODELS_DIR / model_name
    return ObjectDetector(
        model_path=model_path,
        device=device_pref,
        auto_download=False,
    )


def init_session_state() -> None:
    """Initialize all persistent Streamlit session state keys cleanly."""
    ensure_directories()

    if "page" not in st.session_state:
        st.session_state.page = "Home Dashboard"
    if "settings" not in st.session_state:
        st.session_state.settings = get_default_settings()
    if "analytics" not in st.session_state:
        st.session_state.analytics = AnalyticsEngine()
    if "processor" not in st.session_state:
        st.session_state.processor = None
    if "processor_model_key" not in st.session_state:
        st.session_state.processor_model_key = None
    if "history_db" not in st.session_state:
        st.session_state.history_db = HistoryDB(HISTORY_DB_PATH)

    # Live webcam state
    if "webcam_active" not in st.session_state:
        st.session_state.webcam_active = False
    if "webcam_session_id" not in st.session_state:
        st.session_state.webcam_session_id = None
    if "webcam_started_at" not in st.session_state:
        st.session_state.webcam_started_at = None
    if "webcam_start_ts" not in st.session_state:
        st.session_state.webcam_start_ts = None

    # Video analysis state
    if "video_state" not in st.session_state:
        st.session_state.video_state = "idle"  # idle | running | paused | finished | stopped
    if "video_session_id" not in st.session_state:
        st.session_state.video_session_id = None
    if "video_started_at" not in st.session_state:
        st.session_state.video_started_at = None
    if "video_start_ts" not in st.session_state:
        st.session_state.video_start_ts = None
    if "video_frames_written" not in st.session_state:
        st.session_state.video_frames_written = 0
    if "uploaded_video_path" not in st.session_state:
        st.session_state.uploaded_video_path = None
    if "uploaded_video_name" not in st.session_state:
        st.session_state.uploaded_video_name = None
    if "video_metadata" not in st.session_state:
        st.session_state.video_metadata = None
    if "video_frame_pos" not in st.session_state:
        st.session_state.video_frame_pos = 0
    if "video_writer" not in st.session_state:
        st.session_state.video_writer = None
    if "processed_video_path" not in st.session_state:
        st.session_state.processed_video_path = None
    if "last_cleanup_notice" not in st.session_state:
        st.session_state.last_cleanup_notice = None

    # Latest captured frame (for screenshots & previews across reruns)
    if "last_annotated_frame" not in st.session_state:
        st.session_state.last_annotated_frame = None
    if "last_screenshot_path" not in st.session_state:
        st.session_state.last_screenshot_path = None
    if "last_screenshot_bytes" not in st.session_state:
        st.session_state.last_screenshot_bytes = None
    if "last_error" not in st.session_state:
        st.session_state.last_error = None


def _get_history_db() -> HistoryDB:
    """Return the active HistoryDB instance."""
    if "history_db" not in st.session_state or st.session_state.history_db is None:
        st.session_state.history_db = HistoryDB(HISTORY_DB_PATH)
    return st.session_state.history_db


def _persist_active_webcam_session(status: str, error_message: Optional[str] = None) -> None:
    """Create or update the SQLite record for the current webcam session."""
    sid = st.session_state.get("webcam_session_id")
    started_at = st.session_state.get("webcam_started_at")
    start_ts = st.session_state.get("webcam_start_ts")
    if not sid or not started_at:
        return

    duration = max(0.0, time.perf_counter() - float(start_ts)) if start_ts else 0.0
    settings = st.session_state.settings
    summary = st.session_state.analytics.get_summary()
    try:
        _get_history_db().record_session_from_summary(
            session_id=sid,
            input_type="webcam",
            source_name=f"Webcam #{int(settings.get('camera_index', 0))}",
            started_at=started_at,
            duration_seconds=duration,
            status=status,
            summary=summary,
            model_name=settings.get("model_name", DEFAULT_MODEL_NAME),
            exported_video_path=None,  # Never auto-record webcam footage
            error_message=error_message,
        )
    except Exception:
        pass


def _finalize_webcam_session(status: str = "stopped", error_message: Optional[str] = None) -> None:
    """Persist final webcam session state and clear active session tracking ID."""
    _persist_active_webcam_session(status=status, error_message=error_message)
    if status != "running":
        st.session_state.webcam_session_id = None
        st.session_state.webcam_started_at = None
        st.session_state.webcam_start_ts = None


def _persist_active_video_session(
    status: str,
    error_message: Optional[str] = None,
    exported_video_override: Optional[str] = None,
) -> None:
    """Create or update the SQLite record for the current video analysis session."""
    sid = st.session_state.get("video_session_id")
    started_at = st.session_state.get("video_started_at")
    start_ts = st.session_state.get("video_start_ts")
    if not sid or not started_at:
        return

    duration = max(0.0, time.perf_counter() - float(start_ts)) if start_ts else 0.0
    settings = st.session_state.settings
    summary = st.session_state.analytics.get_summary()
    export_abs = exported_video_override if exported_video_override is not None else st.session_state.get("processed_video_path")
    export_rel = to_relative_storage_path(export_abs) if export_abs else None

    try:
        _get_history_db().record_session_from_summary(
            session_id=sid,
            input_type="video",
            source_name=st.session_state.get("uploaded_video_name") or "Uploaded Video",
            started_at=started_at,
            duration_seconds=duration,
            status=status,
            summary=summary,
            model_name=settings.get("model_name", DEFAULT_MODEL_NAME),
            exported_video_path=export_rel,
            error_message=error_message,
        )
    except Exception:
        pass


def _cleanup_original_upload_if_unneeded() -> None:
    """
    Delete the temporary uploaded original video from videos/ unless the user
    explicitly enabled 'Keep Original Video'.
    """
    if bool(st.session_state.settings.get("keep_original_video", False)):
        return
    up_path = st.session_state.get("uploaded_video_path")
    if not up_path:
        return
    ok, _ = safe_delete_file(up_path, allowed_dirs=(VIDEOS_DIR,))
    st.session_state.uploaded_video_path = None
    if ok:
        st.session_state.last_cleanup_notice = "Original uploaded video was automatically removed after processing."


def release_video_writer() -> None:
    """Safely finalize and release any open VideoWriter handle."""
    writer = st.session_state.get("video_writer")
    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass
        st.session_state.video_writer = None


def ensure_processor() -> Optional[VideoProcessor]:
    """
    Return the active VideoProcessor synced to current settings, loading
    the YOLO model only when needed. Displays a clean error message on failure.
    """
    settings = st.session_state.settings
    model_name = settings.get("model_name", DEFAULT_MODEL_NAME)
    device_pref = settings.get("device", "auto")
    key = f"{model_name}::{device_pref}"

    if st.session_state.processor is not None and st.session_state.processor_model_key == key:
        st.session_state.processor.apply_settings(settings)
        return st.session_state.processor

    try:
        with st.spinner(f"Loading {model_name} ({device_pref.upper()})..."):
            detector = load_yolo_detector(model_name, device_pref)
        processor = VideoProcessor(
            detector=detector,
            settings=settings,
            analytics=st.session_state.analytics,
        )
        st.session_state.processor = processor
        st.session_state.processor_model_key = key
        st.session_state.last_error = None
        return processor
    except DetectorError as exc:
        st.session_state.last_error = str(exc)
        st.error(f"Detector Error: {exc}")
        st.info(
            "Ensure dependencies are installed (`pip install -r requirements.txt`) "
            f"and `{model_name}` exists inside `{MODELS_DIR}`."
        )
        return None


# ---------------------------------------------------------------------------
# Reusable UI Helpers
# ---------------------------------------------------------------------------
def render_page_header(title: str, description: str, badge_html: str = "") -> None:
    """Render a consistent minimal page header."""
    st.markdown(
        f"""
        <div class="vt-page-header">
            <div>
                <h2 class="vt-page-title">{title}</h2>
                <p class="vt-page-desc">{description}</p>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_class: str = "",
) -> None:
    """Render a clean white KPI card."""
    st.markdown(
        f"""
        <div class="vt-kpi-card">
            <div class="vt-kpi-label">{label}</div>
            <div class="vt-kpi-value {accent_class}">{value}</div>
            <div class="vt-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(label: str, style: str = "idle") -> str:
    """Return subtle HTML status pill ('live', 'paused', 'alert', or 'idle')."""
    css_map = {
        "live": "vt-pill-live",
        "paused": "vt-pill-paused",
        "alert": "vt-pill-alert",
        "idle": "vt-pill-idle",
    }
    cls = css_map.get(style, "vt-pill-idle")
    return f'<span class="vt-status-pill {cls}"><span class="vt-pill-dot"></span>{label}</span>'


def render_category_chips_html(counts: Dict[str, int], empty_text: str = "None detected") -> str:
    """Render compact class-count chips as HTML."""
    if not counts:
        return f'<div class="vt-kpi-sub" style="margin-top:0.25rem;">{empty_text}</div>'
    chips = "".join(
        f'<span class="vt-counter-chip">{cls.capitalize()} <strong>{cnt}</strong></span>'
        for cls, cnt in counts.items()
    )
    return f'<div class="vt-counter-grid">{chips}</div>'


def render_screenshot_action(
    prefix: str,
    key_suffix: str,
    session_id: Optional[str] = None,
) -> None:
    """Render Capture Screenshot + Download PNG buttons, linking captures to the session."""
    frame = st.session_state.last_annotated_frame
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Capture Frame",
            icon=":material/photo_camera:",
            key=f"btn_snap_{key_suffix}",
            disabled=frame is None,
            width="stretch",
        ):
            try:
                path = save_screenshot(frame, prefix=prefix)
                st.session_state.last_screenshot_path = str(path)
                st.session_state.last_screenshot_bytes = frame_to_png_bytes(frame)
                # Associate screenshot with the active/recent processing session if available
                if session_id:
                    rel_path = to_relative_storage_path(path)
                    if rel_path:
                        try:
                            db = _get_history_db()
                            if db.get_session(session_id) is None:
                                if prefix == "webcam":
                                    _persist_active_webcam_session(status="stopped")
                                else:
                                    _persist_active_video_session(status="stopped")
                            db.add_screenshot(session_id, rel_path)
                        except Exception:
                            pass
                st.success(f"Saved {path.name}")
            except Exception as exc:
                st.error(f"Could not save screenshot: {exc}")

    with c2:
        png_bytes = st.session_state.last_screenshot_bytes
        if png_bytes is not None:
            fname = Path(st.session_state.last_screenshot_path or "screenshot.png").name
            st.download_button(
                "Download PNG",
                icon=":material/download:",
                data=png_bytes,
                file_name=fname,
                mime="image/png",
                key=f"btn_dl_snap_{key_suffix}",
                width="stretch",
            )
        else:
            st.button(
                "Download PNG",
                icon=":material/download:",
                disabled=True,
                key=f"btn_dl_disabled_{key_suffix}",
                width="stretch",
            )


def render_sidebar() -> str:
    """Render pale-sage navigation sidebar with branding and compact system info."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="vt-brand">
                <div class="vt-brand-row">
                    <div class="vt-brand-mark">{_SVG_LOGO}</div>
                    <div class="vt-brand-title">{APP_NAME}</div>
                </div>
                <div class="vt-brand-sub">{APP_SUBTITLE}</div>
            </div>
            <div class="vt-nav-label">Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = [
            ("Home Dashboard", ":material/home:"),
            ("Live Detection", ":material/videocam:"),
            ("Video Analysis", ":material/video_file:"),
            ("Analytics Dashboard", ":material/bar_chart:"),
            ("Processing History", ":material/history:"),
            ("Settings", ":material/settings:"),
        ]

        for page_name, icon in nav_items:
            is_active = st.session_state.page == page_name
            if st.button(
                page_name,
                icon=icon,
                type="primary" if is_active else "secondary",
                key=f"nav_btn_{page_name.replace(' ', '_').lower()}",
                width="stretch",
            ):
                if page_name != st.session_state.page:
                    # Release webcam and finalize history cleanly when navigating away
                    if st.session_state.page == "Live Detection" and st.session_state.webcam_active:
                        st.session_state.webcam_active = False
                        _finalize_webcam_session(status="stopped")
                    st.session_state.page = page_name
                    st.rerun()

        st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

        settings = st.session_state.settings
        hw = get_system_hardware_info()
        model_exists = (MODELS_DIR / settings["model_name"]).exists()
        model_status_txt = "Available" if model_exists else "Missing"
        model_status_cls = "vt-sys-ok" if model_exists else "vt-sys-warn"
        zone_txt = "Active" if settings.get("zone_enabled", False) else "Off"
        zone_cls = "vt-sys-ok" if settings.get("zone_enabled", False) else ""

        st.markdown(
            f"""
            <div class="vt-sys-panel">
                <div class="vt-sys-title">System Information</div>
                <div class="vt-sys-row">
                    <span class="vt-sys-key">Model</span>
                    <span class="vt-sys-val {model_status_cls}">{model_status_txt}</span>
                </div>
                <div class="vt-sys-row">
                    <span class="vt-sys-key">Weights</span>
                    <span class="vt-sys-val">{settings['model_name']}</span>
                </div>
                <div class="vt-sys-row">
                    <span class="vt-sys-key">Device</span>
                    <span class="vt-sys-val">{hw['device']}</span>
                </div>
                <div class="vt-sys-row">
                    <span class="vt-sys-key">Confidence</span>
                    <span class="vt-sys-val">{int(settings['confidence'] * 100)}%</span>
                </div>
                <div class="vt-sys-row">
                    <span class="vt-sys-key">Restricted Zone</span>
                    <span class="vt-sys-val {zone_cls}">{zone_txt}</span>
                </div>
            </div>
            <div class="vt-sidebar-footer">
                CodeAlpha Internship &middot; Task 4 &middot; v{APP_VERSION}
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.page


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
def render_home_page() -> None:
    """Render a calm, compact product landing dashboard."""
    summary = st.session_state.analytics.get_summary()
    settings = st.session_state.settings
    hw = get_system_hardware_info()
    model_path = MODELS_DIR / settings["model_name"]
    model_ready = model_path.exists()

    if st.session_state.webcam_active:
        sys_status_text, sys_status_style = "Webcam Live", "live"
    elif st.session_state.video_state == "running":
        sys_status_text, sys_status_style = "Processing Video", "live"
    elif model_ready:
        sys_status_text, sys_status_style = "Ready", "live"
    else:
        sys_status_text, sys_status_style = "Model Missing", "paused"

    st.markdown(
        f"""
        <div class="vt-home-intro">
            <div class="vt-home-kicker">CodeAlpha Internship &middot; Task 4 &middot; Computer Vision</div>
            <h1 class="vt-home-title">{APP_NAME}</h1>
            <p class="vt-home-copy">
                Real-time multi-object detection, tracking, and spatial analytics powered by
                YOLOv8n, OpenCV, and SORT (Kalman Filter with Hungarian assignment). Monitor
                live webcam feeds or analyze recorded video with persistent IDs, movement
                trails, restricted zone alerts, line crossing counts, and export tools.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Model Status",
            "Ready" if model_ready else "Missing",
            settings["model_name"],
            "vt-text-forest" if model_ready else "vt-text-warn",
        )
    with k2:
        render_kpi_card(
            "System Status",
            sys_status_text,
            f"Source: {summary['source_label']}",
            "vt-text-forest" if sys_status_style == "live" else "vt-text-warn",
        )
    with k3:
        render_kpi_card(
            "Tracked Objects",
            str(summary["total_unique_objects"]),
            "Unique SORT IDs",
        )
    with k4:
        render_kpi_card(
            "Processing FPS",
            f"{summary['current_fps']:.1f}",
            f"Avg: {summary['average_fps']:.1f} FPS",
        )
    with k5:
        render_kpi_card(
            "Total Detections",
            str(summary["total_detections"]),
            f"{summary['frames_processed']} frames processed",
        )

    # Quick Navigation Row
    st.markdown('<div class="vt-section-title">Quick Access</div>', unsafe_allow_html=True)
    q1, q2, q3 = st.columns([1.15, 1.15, 1])
    with q1:
        if st.button(
            "Open Live Detection",
            icon=":material/videocam:",
            type="primary",
            width="stretch",
        ):
            st.session_state.page = "Live Detection"
            st.rerun()
    with q2:
        if st.button(
            "Open Video Analysis",
            icon=":material/video_file:",
            width="stretch",
        ):
            st.session_state.page = "Video Analysis"
            st.rerun()
    with q3:
        if st.button(
            "View Analytics",
            icon=":material/bar_chart:",
            width="stretch",
        ):
            st.session_state.page = "Analytics Dashboard"
            st.rerun()

    # Concise Capabilities Overview (single balanced 2-column grid)
    st.markdown('<div class="vt-section-title">System Overview</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="vt-card">
                <div class="vt-card-title">Detection &amp; Tracking Pipeline</div>
                <div class="vt-stat-list">
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Object Detector</span>
                        <span class="vt-stat-val">YOLOv8 (80 COCO Classes)</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Tracking Algorithm</span>
                        <span class="vt-stat-val">SORT (Kalman + Hungarian)</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Visual Overlays</span>
                        <span class="vt-stat-val">Boxes, IDs, Confidence, Trails</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Input Sources</span>
                        <span class="vt-stat-val">Webcam, MP4, AVI, MOV</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        shots = len(list_saved_files(SCREENSHOTS_DIR, (".png", ".jpg")))
        vids = len(list_saved_files(PROCESSED_VIDEOS_DIR, SUPPORTED_VIDEO_EXTENSIONS))
        zone_state = "Enabled" if settings.get("zone_enabled", False) else "Disabled"
        line_state = "Enabled" if settings.get("line_enabled", False) else "Disabled"
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-card-title">Current Configuration</div>
                <div class="vt-stat-list">
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Compute Device</span>
                        <span class="vt-stat-val">{hw['device']}</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Confidence / NMS IoU</span>
                        <span class="vt-stat-val">{int(settings['confidence']*100)}% / {settings['nms_iou']:.2f}</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Zone ROI / Line Counter</span>
                        <span class="vt-stat-val">{zone_state} / {line_state}</span>
                    </div>
                    <div class="vt-stat-row">
                        <span class="vt-stat-key">Saved Screenshots / Videos</span>
                        <span class="vt-stat-val">{shots} / {vids}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: Live Detection (Webcam)
# ---------------------------------------------------------------------------
def render_live_detection_page() -> None:
    """Video-first real-time webcam detection and tracking workspace."""
    is_live = st.session_state.webcam_active
    badge = status_badge("Live", "live") if is_live else status_badge("Standby", "idle")
    render_page_header(
        "Live Detection",
        "Real-time webcam stream processed frame by frame with YOLOv8 and SORT tracking.",
        badge,
    )

    settings = st.session_state.settings

    # Primary Control Bar (2 compact rows so buttons and toggles never truncate at smaller widths)
    with st.container(border=False):
        b_col1, b_col2, sl_col = st.columns([1.05, 1.05, 1.9], gap="small")
        with b_col1:
            if st.button(
                "Start Webcam",
                icon=":material/play_arrow:",
                type="primary",
                disabled=is_live,
                width="stretch",
            ):
                st.session_state.webcam_active = True
                st.session_state.video_state = "idle"
                st.session_state.webcam_session_id = generate_session_id()
                st.session_state.webcam_started_at = datetime.now().isoformat(timespec="seconds")
                st.session_state.webcam_start_ts = time.perf_counter()
                st.rerun()
        with b_col2:
            if st.button(
                "Stop Webcam",
                icon=":material/stop:",
                disabled=not is_live,
                width="stretch",
            ):
                st.session_state.webcam_active = False
                _finalize_webcam_session(status="stopped")
                st.rerun()
        with sl_col:
            settings["confidence"] = float(
                st.slider(
                    "Confidence Threshold",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(settings["confidence"]),
                    step=0.05,
                    key="live_conf_slider",
                )
            )
        tg_col1, tg_col2, tg_col3, _ = st.columns([1.0, 1.0, 1.0, 1.8], gap="small")
        with tg_col1:
            settings["show_trails"] = st.toggle(
                "Trails",
                value=bool(settings["show_trails"]),
                key="live_trails_toggle",
                help="Show or hide object movement trails",
            )
        with tg_col2:
            settings["show_boxes"] = st.toggle(
                "Boxes",
                value=bool(settings["show_boxes"]),
                key="live_boxes_toggle",
                help="Show or hide bounding boxes",
            )
        with tg_col3:
            settings["show_labels"] = st.toggle(
                "Labels",
                value=bool(settings["show_labels"]),
                key="live_labels_toggle",
                help="Show or hide class labels",
            )

    # Prioritized Video Stage + Clean Side Telemetry Panel
    vid_col, side_col = st.columns([2.85, 1.05], gap="medium")
    with vid_col:
        frame_slot = st.empty()
        alert_slot = st.empty()
    with side_col:
        stats_slot = st.empty()
        st.markdown('<div class="vt-section-title" style="margin-top:0.5rem;">Actions</div>', unsafe_allow_html=True)
        render_screenshot_action(
            "webcam",
            "live",
            session_id=st.session_state.get("webcam_session_id"),
        )
        if st.button(
            "Reset Counters & IDs",
            icon=":material/restart_alt:",
            width="stretch",
            key="live_reset_btn",
        ):
            if st.session_state.processor is not None:
                st.session_state.processor.reset(reset_analytics=True)
            else:
                st.session_state.analytics.reset()
            st.rerun()

    def _render_live_stats(summary: Dict, active_flag: bool) -> None:
        zone = summary["zone_summary"]
        line = summary["line_summary"]
        det_status = "Active" if active_flag else "Standby"
        det_color = PALETTE_FOREST if active_flag else PALETTE_GREY_GREEN
        with stats_slot.container():
            st.markdown(
                f"""
                <div class="vt-card">
                    <div class="vt-card-title">Session Telemetry</div>
                    <div class="vt-stat-list">
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Detection Status</span>
                            <span class="vt-stat-val" style="color:{det_color};">{det_status}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Processing FPS</span>
                            <span class="vt-stat-val">{summary['current_fps']:.1f}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Frames Processed</span>
                            <span class="vt-stat-val">{summary['frames_processed']}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Unique Tracked IDs</span>
                            <span class="vt-stat-val">{summary['total_unique_objects']}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Total Detections</span>
                            <span class="vt-stat-val">{summary['total_detections']}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Resolution</span>
                            <span class="vt-stat-val">{summary['resolution']}</span>
                        </div>
                    </div>
                </div>
                <div class="vt-card">
                    <div class="vt-card-title">Currently Visible ({summary['current_active_count']})</div>
                    {render_category_chips_html(summary['current_counts_by_class'], 'No active objects')}
                </div>
                <div class="vt-card">
                    <div class="vt-card-title">Spatial Monitors</div>
                    <div class="vt-stat-list">
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Zone In / Out</span>
                            <span class="vt-stat-val">{zone['entry_count']} / {zone['exit_count']}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Line Crossings</span>
                            <span class="vt-stat-val">{line['total']}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if not is_live:
        summary = st.session_state.analytics.get_summary()
        _render_live_stats(summary, active_flag=False)
        if st.session_state.last_annotated_frame is not None:
            frame_slot.image(
                bgr_to_rgb(st.session_state.last_annotated_frame),
                channels="RGB",
                width="stretch",
                caption="Last processed frame. Click Start Webcam to resume live detection.",
            )
        else:
            frame_slot.markdown(
                f"""
                <div class="vt-empty-stage">
                    <div class="vt-empty-icon">{_SVG_CAMERA}</div>
                    <h4>Webcam Preview Ready</h4>
                    <p>Click <strong>Start Webcam</strong> to begin real-time YOLOv8 object detection and SORT tracking.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return

    # Live Capture Loop (never automatically records webcam footage)
    processor = ensure_processor()
    if processor is None:
        st.session_state.webcam_active = False
        _finalize_webcam_session(status="error", error_message=st.session_state.last_error or "Model load failed.")
        return

    if not st.session_state.get("webcam_session_id"):
        st.session_state.webcam_session_id = generate_session_id()
        st.session_state.webcam_started_at = datetime.now().isoformat(timespec="seconds")
        st.session_state.webcam_start_ts = time.perf_counter()

    cap = None
    session_status = "stopped"
    session_error: Optional[str] = None
    try:
        cap = open_webcam_capture(int(settings.get("camera_index", 0)))
        processor.reset(reset_analytics=True)
        _persist_active_webcam_session(status="running")
        loop_frames = 0

        while st.session_state.webcam_active:
            ok, frame = cap.read()
            if not ok or frame is None:
                st.error("Lost connection to the webcam stream. Stopping capture.")
                session_status = "error"
                session_error = "Lost connection to the webcam stream."
                st.session_state.webcam_active = False
                break

            processor.apply_settings(st.session_state.settings)
            result = processor.process_frame(frame, source_label="Webcam")
            st.session_state.last_annotated_frame = result.annotated_frame
            loop_frames += 1

            frame_slot.image(
                bgr_to_rgb(result.annotated_frame),
                channels="RGB",
                width="stretch",
            )

            if processor.zone_monitor.alert_active:
                ids_str = ", ".join(str(i) for i in sorted(processor.zone_monitor.active_inside_ids))
                alert_slot.markdown(
                    f'<div class="vt-alert-banner">'
                    f'Restricted Zone Alert — Track ID(s) inside zone: {ids_str}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                alert_slot.empty()

            summary = processor.analytics.get_summary()
            _render_live_stats(summary, active_flag=True)

            # Periodically persist so Streamlit stop/rerun interruptions keep real stats
            if loop_frames == 1 or loop_frames % 10 == 0:
                _persist_active_webcam_session(status="running")
            time.sleep(0.005)

    except RuntimeError as exc:
        st.error(f"Webcam Error: {exc}")
        session_status = "error"
        session_error = str(exc)
        st.session_state.webcam_active = False
    except Exception as exc:
        st.error(f"Unexpected Error: {exc}")
        session_status = "error"
        session_error = str(exc)
        st.session_state.webcam_active = False
    finally:
        if cap is not None:
            cap.release()
        _finalize_webcam_session(status=session_status, error_message=session_error)


# ---------------------------------------------------------------------------
# Page 3: Video Analysis (Upload, Control, Preview, Export)
# ---------------------------------------------------------------------------
def _save_uploaded_video(uploaded_file) -> Tuple[Path, VideoMetadata]:
    """Persist an uploaded video inside videos/ and validate it with OpenCV."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    if not is_valid_video_extension(safe_name):
        raise ValueError(
            f"Unsupported format '{Path(safe_name).suffix}'. "
            f"Supported formats: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    dest = VIDEOS_DIR / safe_name
    dest.write_bytes(uploaded_file.getbuffer())

    try:
        meta = get_video_metadata(dest)
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise

    return dest, meta


def render_video_analysis_page() -> None:
    """Video upload, playback controls, frame processing, screenshot & video export."""
    vstate = st.session_state.video_state
    badge_map = {
        "running": ("Processing", "live"),
        "paused": ("Paused", "paused"),
        "finished": ("Completed", "live"),
        "stopped": ("Stopped", "idle"),
        "idle": ("Ready", "idle"),
    }
    b_label, b_style = badge_map.get(vstate, ("Ready", "idle"))
    render_page_header(
        "Video Analysis",
        "Upload MP4, AVI, or MOV footage for frame-by-frame detection, tracking, and export.",
        status_badge(b_label, b_style),
    )

    settings = st.session_state.settings

    # Drag-and-drop Upload
    uploaded = st.file_uploader(
        "Upload video file (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
        help="Original videos are automatically deleted after processing unless 'Keep Original Video' is enabled.",
    )

    if uploaded is not None and uploaded.name != st.session_state.uploaded_video_name:
        release_video_writer()
        _cleanup_original_upload_if_unneeded()
        try:
            saved_path, meta = _save_uploaded_video(uploaded)
            st.session_state.uploaded_video_path = str(saved_path)
            st.session_state.uploaded_video_name = uploaded.name
            st.session_state.video_metadata = meta
            st.session_state.video_state = "idle"
            st.session_state.video_frame_pos = 0
            st.session_state.video_frames_written = 0
            st.session_state.video_session_id = None
            st.session_state.processed_video_path = None
            st.session_state.last_annotated_frame = None
            st.session_state.last_cleanup_notice = None
            st.success(
                f"Loaded {uploaded.name} ({meta.width}x{meta.height}, "
                f"{meta.fps:.1f} FPS, {meta.frame_count} frames, {meta.duration_seconds:.1f}s)."
            )
        except ValueError as exc:
            st.error(f"Invalid Video: {exc}")
        except Exception as exc:
            st.error(f"Upload Error: {exc}")

    if st.session_state.get("last_cleanup_notice"):
        st.caption(st.session_state.last_cleanup_notice)

    video_path_str = st.session_state.uploaded_video_path
    meta: Optional[VideoMetadata] = st.session_state.video_metadata
    has_source_file = bool(video_path_str and Path(video_path_str).exists())
    has_post_run_result = (
        vstate in ("finished", "stopped")
        and st.session_state.last_annotated_frame is not None
        and meta is not None
    )

    if (not has_source_file and not has_post_run_result) or meta is None:
        st.markdown(
            f"""
            <div class="vt-empty-stage">
                <div class="vt-empty-icon">{_SVG_VIDEO}</div>
                <h4>No Video Selected</h4>
                <p>Drag and drop an MP4, AVI, or MOV file above to preview and process it with YOLOv8 and SORT.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_recent_exports_section()
        return

    # Opt-in Playback, Export & Retention Controls
    opt_c1, opt_c2 = st.columns(2)
    with opt_c1:
        export_enabled = st.checkbox(
            "Export processed video to output/processed_videos/",
            value=bool(settings.get("export_video", False)),
            key="vid_export_toggle",
            help="Off by default for privacy and disk savings. Enable to save an annotated copy.",
        )
        settings["export_video"] = export_enabled
    with opt_c2:
        keep_original = st.checkbox(
            "Keep Original Video",
            value=bool(settings.get("keep_original_video", False)),
            key="vid_keep_original_toggle",
            help="When unchecked, the temporary uploaded original is deleted automatically after processing finishes or stops.",
        )
        settings["keep_original_video"] = keep_original

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button(
            "Start Processing",
            icon=":material/play_arrow:",
            type="primary",
            disabled=(vstate == "running" or not has_source_file),
            width="stretch",
        ):
            release_video_writer()
            processor = ensure_processor()
            if processor is not None:
                processor.reset(reset_analytics=True)
                st.session_state.video_frame_pos = 0
                st.session_state.video_frames_written = 0
                st.session_state.processed_video_path = None
                st.session_state.last_cleanup_notice = None
                st.session_state.video_session_id = generate_session_id()
                st.session_state.video_started_at = datetime.now().isoformat(timespec="seconds")
                st.session_state.video_start_ts = time.perf_counter()
                if export_enabled:
                    writer, out_path = create_video_writer(
                        meta.width, meta.height, meta.fps, prefix="visiontrack"
                    )
                    st.session_state.video_writer = writer
                    st.session_state.processed_video_path = str(out_path) if out_path else None
                    if writer is None:
                        st.warning("Could not initialize VideoWriter; preview will continue without saving.")
                _persist_active_video_session(status="running")
                st.session_state.video_state = "running"
                st.rerun()

    with c2:
        if st.button(
            "Pause",
            icon=":material/pause:",
            disabled=vstate != "running",
            width="stretch",
        ):
            st.session_state.video_state = "paused"
            _persist_active_video_session(status="running")
            st.rerun()

    with c3:
        if st.button(
            "Resume",
            icon=":material/play_circle:",
            disabled=(vstate != "paused" or not has_source_file),
            width="stretch",
        ):
            st.session_state.video_state = "running"
            st.rerun()

    with c4:
        if st.button(
            "Stop",
            icon=":material/stop:",
            disabled=vstate not in ("running", "paused"),
            width="stretch",
        ):
            release_video_writer()
            exported_path = st.session_state.processed_video_path
            if exported_path and st.session_state.video_frames_written == 0:
                safe_delete_file(exported_path, allowed_dirs=(PROCESSED_VIDEOS_DIR,))
                st.session_state.processed_video_path = None
                exported_path = None
            _persist_active_video_session(status="stopped", exported_video_override=exported_path)
            _cleanup_original_upload_if_unneeded()
            st.session_state.video_state = "stopped"
            st.rerun()

    progress_bar = st.progress(
        min(1.0, st.session_state.video_frame_pos / max(1, meta.frame_count))
        if meta.frame_count > 0
        else 0.0
    )

    # Preview Stage + Telemetry Panel
    vid_col, info_col = st.columns([2.7, 1.05], gap="medium")
    with vid_col:
        frame_slot = st.empty()
        alert_slot = st.empty()
    with info_col:
        stats_slot = st.empty()
        st.markdown('<div class="vt-section-title" style="margin-top:0.5rem;">Capture &amp; Export</div>', unsafe_allow_html=True)
        render_screenshot_action(
            "video",
            "video",
            session_id=st.session_state.get("video_session_id"),
        )

        out_path_str = st.session_state.processed_video_path
        if out_path_str and Path(out_path_str).exists() and st.session_state.video_writer is None:
            out_file = Path(out_path_str)
            mime_type = "video/mp4" if out_file.suffix.lower() == ".mp4" else "video/x-msvideo"
            st.download_button(
                "Download Processed Video",
                icon=":material/download:",
                data=out_file.read_bytes(),
                file_name=out_file.name,
                mime=mime_type,
                width="stretch",
            )

    def _render_video_stats(summary: Dict, frame_pos: int) -> None:
        zone = summary["zone_summary"]
        line = summary["line_summary"]
        total_txt = str(meta.frame_count) if meta.frame_count > 0 else "?"
        with stats_slot.container():
            st.markdown(
                f"""
                <div class="vt-card">
                    <div class="vt-card-title">Video Telemetry</div>
                    <div class="vt-stat-list">
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Frame Progress</span>
                            <span class="vt-stat-val">{frame_pos} / {total_txt}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Resolution</span>
                            <span class="vt-stat-val">{meta.width}x{meta.height}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Source FPS</span>
                            <span class="vt-stat-val">{meta.fps:.1f}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Processing FPS</span>
                            <span class="vt-stat-val">{summary['current_fps']:.1f}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Unique Tracked IDs</span>
                            <span class="vt-stat-val">{summary['total_unique_objects']}</span>
                        </div>
                    </div>
                </div>
                <div class="vt-card">
                    <div class="vt-card-title">Currently Visible ({summary['current_active_count']})</div>
                    {render_category_chips_html(summary['current_counts_by_class'], 'No active objects')}
                </div>
                <div class="vt-card">
                    <div class="vt-card-title">Zone &amp; Line Events</div>
                    <div class="vt-stat-list">
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Zone In / Out</span>
                            <span class="vt-stat-val">{zone['entry_count']} / {zone['exit_count']}</span>
                        </div>
                        <div class="vt-stat-row">
                            <span class="vt-stat-key">Line Crossings</span>
                            <span class="vt-stat-val">{line['total']} (A→B: {line['a_to_b']}, B→A: {line['b_to_a']})</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.video_state != "running":
        _render_video_stats(st.session_state.analytics.get_summary(), st.session_state.video_frame_pos)
        if st.session_state.last_annotated_frame is not None:
            frame_slot.image(
                bgr_to_rgb(st.session_state.last_annotated_frame),
                channels="RGB",
                width="stretch",
                caption=f"Frame {st.session_state.video_frame_pos} ({st.session_state.video_state.capitalize()})",
            )
        else:
            if has_source_file:
                cap_preview = cv2.VideoCapture(video_path_str)
                ok, preview = cap_preview.read()
                cap_preview.release()
                if ok and preview is not None:
                    frame_slot.image(
                        bgr_to_rgb(preview),
                        channels="RGB",
                        width="stretch",
                        caption=f"Source Preview: {st.session_state.uploaded_video_name}",
                    )
        if has_source_file:
            with st.expander("Original Video Player", expanded=False):
                st.video(video_path_str)
        _render_recent_exports_section()
        return

    # Frame-by-frame processing loop
    processor = ensure_processor()
    if processor is None:
        release_video_writer()
        _persist_active_video_session(
            status="error",
            error_message=st.session_state.last_error or "Model load failed.",
            exported_video_override=None,
        )
        st.session_state.video_state = "stopped"
        return

    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        st.error(f"Could not reopen video '{st.session_state.uploaded_video_name}'.")
        release_video_writer()
        _persist_active_video_session(
            status="error",
            error_message="Could not reopen uploaded video file.",
            exported_video_override=None,
        )
        _cleanup_original_upload_if_unneeded()
        st.session_state.video_state = "stopped"
        return

    try:
        if st.session_state.video_frame_pos > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.video_frame_pos)

        while st.session_state.video_state == "running":
            ok, frame = cap.read()
            if not ok or frame is None:
                release_video_writer()
                exported_path = st.session_state.processed_video_path
                if exported_path and st.session_state.video_frames_written == 0:
                    safe_delete_file(exported_path, allowed_dirs=(PROCESSED_VIDEOS_DIR,))
                    st.session_state.processed_video_path = None
                    exported_path = None
                _persist_active_video_session(
                    status="completed",
                    exported_video_override=exported_path,
                )
                st.session_state.video_state = "finished"
                progress_bar.progress(1.0)
                break

            processor.apply_settings(st.session_state.settings)
            result = processor.process_frame(
                frame, source_label=st.session_state.uploaded_video_name or "Video"
            )
            st.session_state.video_frame_pos += 1
            st.session_state.last_annotated_frame = result.annotated_frame

            writer = st.session_state.video_writer
            if writer is not None:
                out_frame = result.annotated_frame
                if out_frame.shape[1] != meta.width or out_frame.shape[0] != meta.height:
                    out_frame = cv2.resize(out_frame, (meta.width, meta.height))
                writer.write(out_frame)
                st.session_state.video_frames_written += 1

            frame_slot.image(
                bgr_to_rgb(result.annotated_frame),
                channels="RGB",
                width="stretch",
            )

            if processor.zone_monitor.alert_active:
                ids_str = ", ".join(str(i) for i in sorted(processor.zone_monitor.active_inside_ids))
                alert_slot.markdown(
                    f'<div class="vt-alert-banner">'
                    f'Restricted Zone Alert — Track ID(s) inside zone: {ids_str}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                alert_slot.empty()

            if meta.frame_count > 0:
                progress_bar.progress(
                    min(1.0, st.session_state.video_frame_pos / meta.frame_count)
                )

            _render_video_stats(
                processor.analytics.get_summary(), st.session_state.video_frame_pos
            )
            if st.session_state.video_frame_pos % 15 == 0:
                _persist_active_video_session(status="running")
    except Exception as exc:
        st.error(f"Processing Error: {exc}")
        release_video_writer()
        exported_path = st.session_state.processed_video_path
        if exported_path and st.session_state.video_frames_written == 0:
            safe_delete_file(exported_path, allowed_dirs=(PROCESSED_VIDEOS_DIR,))
            st.session_state.processed_video_path = None
            exported_path = None
        _persist_active_video_session(
            status="error",
            error_message=str(exc),
            exported_video_override=exported_path,
        )
        st.session_state.video_state = "stopped"
    finally:
        cap.release()
        if st.session_state.video_state in ("finished", "stopped"):
            _cleanup_original_upload_if_unneeded()

    if st.session_state.video_state == "finished":
        st.rerun()


def _render_recent_exports_section() -> None:
    """Display saved screenshots and exported videos in a clean expandable panel."""
    with st.expander("Saved Exports", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Processed Videos** (`output/processed_videos/`)")
            vids = list_saved_files(PROCESSED_VIDEOS_DIR, SUPPORTED_VIDEO_EXTENSIONS)[:8]
            if not vids:
                st.caption("No processed videos exported yet.")
            for vp in vids:
                size_mb = vp.stat().st_size / (1024 * 1024)
                st.markdown(f"- `{vp.name}` ({size_mb:.2f} MB)")
        with col_b:
            st.markdown("**Screenshots** (`output/screenshots/`)")
            shots = list_saved_files(SCREENSHOTS_DIR, (".png", ".jpg"))[:8]
            if not shots:
                st.caption("No screenshots captured yet.")
            for sp in shots:
                size_kb = sp.stat().st_size / 1024
                st.markdown(f"- `{sp.name}` ({size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# Page 4: Analytics Dashboard
# ---------------------------------------------------------------------------
def render_analytics_page() -> None:
    """Green-themed analytics dashboard with a clean empty state before processing."""
    analytics: AnalyticsEngine = st.session_state.analytics
    summary = analytics.get_summary()
    zone = summary["zone_summary"]
    line = summary["line_summary"]
    has_data = summary["frames_processed"] > 0

    render_page_header(
        "Analytics Dashboard",
        "Metrics, category distributions, and spatial event logs generated strictly from processed frames.",
        status_badge(summary["source_label"], "live" if has_data else "idle"),
    )

    # Clean empty state when no session has processed frames yet
    if not has_data:
        st.markdown(
            f"""
            <div class="vt-empty-analytics">
                <div class="vt-empty-icon">{_SVG_CHART}</div>
                <h4>No analytics data yet</h4>
                <p>
                    Start a live webcam session or process an uploaded video file to populate
                    tracking counts, category distributions, FPS telemetry, and spatial event logs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, b1, b2, _ = st.columns([1.4, 1.1, 1.1, 1.4])
        with b1:
            if st.button("Go to Live Detection", icon=":material/videocam:", type="primary", width="stretch"):
                st.session_state.page = "Live Detection"
                st.rerun()
        with b2:
            if st.button("Go to Video Analysis", icon=":material/video_file:", width="stretch"):
                st.session_state.page = "Video Analysis"
                st.rerun()
        return

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Unique Objects", str(summary["total_unique_objects"]), "Distinct SORT IDs", "vt-text-forest")
    with k2:
        render_kpi_card("Currently Visible", str(summary["current_active_count"]), "Last frame snapshot")
    with k3:
        render_kpi_card("Total Detections", str(summary["total_detections"]), "All frames combined")
    with k4:
        render_kpi_card("Processing FPS", f"{summary['current_fps']:.1f}", f"Avg: {summary['average_fps']:.1f} FPS")
    with k5:
        render_kpi_card("Frames Processed", str(summary["frames_processed"]), f"Res: {summary['resolution']}")

    st.write("")

    # Action Toolbar
    history_df = analytics.get_history_dataframe()
    track_df = analytics.get_track_history_dataframe()
    a1, a2, _ = st.columns([1.25, 1.25, 3.5])
    with a1:
        if not track_df.empty:
            st.download_button(
                "Export Tracks CSV",
                icon=":material/download:",
                data=track_df.to_csv(index=False).encode("utf-8"),
                file_name="visiontrack_track_history.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.button("Export Tracks CSV", icon=":material/download:", disabled=True, width="stretch")
    with a2:
        if st.button("Reset Analytics", icon=":material/restart_alt:", width="stretch"):
            if st.session_state.processor is not None:
                st.session_state.processor.reset(reset_analytics=True)
            else:
                analytics.reset()
            st.rerun()

    # Current vs Cumulative Category Counts
    b1, b2 = st.columns(2)
    with b1:
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-card-title">Current Frame Counts</div>
                {render_category_chips_html(summary['current_counts_by_class'], 'No detections on last frame')}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-card-title">Cumulative Unique Counts (By Track ID)</div>
                {render_category_chips_html(summary['unique_counts_by_class'], 'No unique tracked objects yet')}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Interactive Plotly Charts (restyled to Forest Green / Sage Green / Grey-Green)
    ch1, ch2 = st.columns([1.4, 1.0])
    with ch1:
        fig_dist = _style_chart_sage(build_category_distribution_chart(summary["unique_counts_by_class"]))
        st.plotly_chart(fig_dist, width="stretch")
    with ch2:
        fig_donut = _style_chart_sage(build_category_donut_chart(summary["unique_counts_by_class"]))
        st.plotly_chart(fig_donut, width="stretch")

    fig_activity = _style_chart_sage(
        build_activity_timeline_chart(history_df),
        trace_colors=[PALETTE_MUTED, PALETTE_FOREST],
    )
    st.plotly_chart(fig_activity, width="stretch")

    r3a, r3b = st.columns(2)
    with r3a:
        fig_fps = _style_chart_sage(
            build_fps_chart(history_df),
            height=290,
            trace_colors=[PALETTE_FOREST],
        )
        st.plotly_chart(fig_fps, width="stretch")
    with r3b:
        fig_events = _style_chart_sage(
            build_zone_line_comparison_chart(zone, line),
            height=290,
            trace_colors=[PALETTE_FOREST, PALETTE_MUTED, PALETTE_SAGE, PALETTE_GREY_GREEN],
        )
        st.plotly_chart(fig_events, width="stretch")

    # Event Tables & Tracking History
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(
            f'<div class="vt-section-title">Restricted Zone Events (In: {zone["entry_count"]} &middot; Out: {zone["exit_count"]})</div>',
            unsafe_allow_html=True,
        )
        if zone["recent_events"]:
            st.dataframe(zone["recent_events"], width="stretch", hide_index=True)
        else:
            st.caption("No restricted zone events recorded in this session.")

    with t2:
        st.markdown(
            f'<div class="vt-section-title">Line Crossing Events (Total: {line["total"]} &middot; A→B: {line["a_to_b"]} &middot; B→A: {line["b_to_a"]})</div>',
            unsafe_allow_html=True,
        )
        if line["recent_events"]:
            st.dataframe(line["recent_events"], width="stretch", hide_index=True)
        else:
            st.caption("No line crossing events recorded in this session.")

    st.markdown('<div class="vt-section-title">Tracking History</div>', unsafe_allow_html=True)
    if not track_df.empty:
        st.dataframe(track_df, width="stretch", hide_index=True)
    else:
        st.caption("No tracked object history recorded yet.")


# ---------------------------------------------------------------------------
# Page 5: Processing History & Storage Manager
# ---------------------------------------------------------------------------
def _status_style_for_history(status: str) -> str:
    return {
        "completed": "live",
        "running": "paused",
        "stopped": "idle",
        "error": "alert",
    }.get((status or "").lower(), "idle")


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60:
        return f"{sec:.1f}s"
    mins = int(sec // 60)
    rem = int(round(sec % 60))
    return f"{mins}m {rem:02d}s"


def render_processing_history_page() -> None:
    """Persistent SQLite session history and safe, allowlisted storage manager."""
    db = _get_history_db()
    totals = db.get_totals()
    usage = get_storage_usage()

    render_page_header(
        "Processing History",
        "Persistent session records stored in SQLite alongside safe storage inspection and cleanup controls.",
        status_badge(f"{totals['session_count']} Sessions", "live" if totals["session_count"] > 0 else "idle"),
    )

    tab_hist, tab_storage = st.tabs(["Session History", "Storage Manager"])

    # ---- TAB 1: SESSION HISTORY ----
    with tab_hist:
        f_col1, f_col2, f_col3 = st.columns([1.2, 2.1, 1.1])
        with f_col1:
            filter_choice = st.selectbox(
                "Input Type",
                ["All", "Video", "Webcam"],
                key="hist_filter_type",
            )
        with f_col2:
            search_q = st.text_input(
                "Search by Session ID or filename",
                placeholder="e.g. VT-2026 or traffic.mp4",
                key="hist_search_q",
            )
        with f_col3:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            clear_pop = st.popover(
                "Clear All History",
                icon=":material/delete_sweep:",
                disabled=totals["session_count"] == 0,
                width="stretch",
            )
            with clear_pop:
                st.markdown("**Confirm clearing all session records?**")
                st.caption("By default, only database records are deleted. Exported videos and screenshots stay untouched.")
                also_delete_all_files = st.checkbox(
                    "Also delete all associated exported videos and screenshots",
                    value=False,
                    key="hist_clear_all_files",
                )
                if st.button(
                    "Confirm Clear All",
                    type="primary",
                    key="hist_confirm_clear_all",
                    width="stretch",
                ):
                    removed_n, vid_paths, shot_paths = db.clear_all_sessions()
                    msg = f"Removed {removed_n} history record(s)."
                    if also_delete_all_files:
                        del_n, errs = delete_files_bulk(vid_paths + shot_paths)
                        msg += f" Deleted {del_n} associated file(s)."
                        if errs:
                            st.warning("; ".join(errs))
                    st.success(msg)
                    st.rerun()

        input_filter = None if filter_choice == "All" else filter_choice.lower()
        sessions = db.list_sessions(input_type=input_filter, search_query=search_q)

        if not sessions:
            st.markdown(
                f"""
                <div class="vt-empty-analytics">
                    <div class="vt-empty-icon">{_SVG_HISTORY}</div>
                    <h4>No matching processing history</h4>
                    <p>
                        Completed, stopped, and failed webcam or video sessions are saved here
                        automatically and remain available after restarting the application.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for sess in sessions:
                sid = sess["session_id"]
                s_status = sess["status"]
                when_str = (sess["started_at"] or "").replace("T", " ")
                inp_label = "Webcam" if sess["input_type"] == "webcam" else "Video"
                exp_title = (
                    f"{sid}  ·  {inp_label}: {sess['source_name']}  ·  "
                    f"{when_str}  ·  {s_status.capitalize()}"
                )
                with st.expander(exp_title, expanded=False):
                    st.markdown(
                        f"""
                        <div class="vt-stat-list" style="margin-bottom:0.75rem;">
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Session ID</span>
                                <span class="vt-stat-val">{sid}</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Status / Input</span>
                                <span class="vt-stat-val">{s_status.capitalize()} / {inp_label}</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Started / Ended</span>
                                <span class="vt-stat-val">{when_str} &rarr; {(sess.get('ended_at') or '—').replace('T', ' ')}</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Duration / Avg FPS</span>
                                <span class="vt-stat-val">{_format_duration(sess['duration_seconds'])} / {sess['avg_fps']:.1f} FPS</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Frames / Detections / Unique IDs</span>
                                <span class="vt-stat-val">{sess['frames_processed']} / {sess['total_detections']} / {sess['unique_objects']}</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Model / Resolution</span>
                                <span class="vt-stat-val">{sess.get('model_name') or '—'} / {sess.get('resolution') or 'N/A'}</span>
                            </div>
                            <div class="vt-stat-row">
                                <span class="vt-stat-key">Zone In / Out &amp; Line Crossings</span>
                                <span class="vt-stat-val">{sess['zone_entries']} / {sess['zone_exits']} &middot; {sess['line_total']} (A&rarr;B: {sess['line_a_to_b']}, B&rarr;A: {sess['line_b_to_a']})</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if sess.get("error_message"):
                        st.error(f"Session error: {sess['error_message']}")

                    if sess.get("category_counts"):
                        st.caption("Unique Objects by Category")
                        st.markdown(
                            render_category_chips_html(sess["category_counts"]),
                            unsafe_allow_html=True,
                        )
                    if sess.get("detection_counts"):
                        st.caption("Total Detections by Category")
                        st.markdown(
                            render_category_chips_html(sess["detection_counts"]),
                            unsafe_allow_html=True,
                        )

                    # Associated Exported Video
                    exp_rel = sess.get("exported_video_path")
                    if exp_rel:
                        exp_abs = resolve_relative_path(exp_rel)
                        st.markdown(f"**Exported Video:** `{exp_rel}`")
                        if exp_abs and exp_abs.exists():
                            mime = "video/mp4" if exp_abs.suffix.lower() == ".mp4" else "video/x-msvideo"
                            st.download_button(
                                f"Download {exp_abs.name}",
                                icon=":material/download:",
                                data=exp_abs.read_bytes(),
                                file_name=exp_abs.name,
                                mime=mime,
                                key=f"dl_sess_vid_{sid}",
                            )
                        else:
                            st.caption("Exported file is no longer on disk (removed or moved).")

                    # Associated Screenshots
                    shots = sess.get("screenshots", [])
                    if shots:
                        st.markdown(f"**Screenshots ({len(shots)})**")
                        scols = st.columns(min(3, len(shots)))
                        for idx_s, srec in enumerate(shots):
                            s_rel = srec["file_path"]
                            s_abs = resolve_relative_path(s_rel)
                            with scols[idx_s % len(scols)]:
                                if s_abs and s_abs.exists():
                                    st.image(str(s_abs), caption=s_abs.name, width="stretch")
                                    st.download_button(
                                        "Download PNG",
                                        icon=":material/download:",
                                        data=s_abs.read_bytes(),
                                        file_name=s_abs.name,
                                        mime="image/png",
                                        key=f"dl_sess_shot_{sid}_{srec['id']}",
                                        width="stretch",
                                    )
                                else:
                                    st.caption(f"Missing: `{Path(s_rel).name}`")

                    st.markdown("---")
                    del_pop = st.popover(
                        "Delete Session",
                        icon=":material/delete:",
                        key=f"pop_del_{sid}",
                    )
                    with del_pop:
                        st.markdown(f"Delete record **{sid}**?")
                        st.caption("Exported files are kept unless you check the box below.")
                        del_files_opt = st.checkbox(
                            "Also delete associated video and screenshots",
                            value=False,
                            key=f"chk_del_files_{sid}",
                        )
                        if st.button(
                            "Confirm Delete",
                            type="primary",
                            key=f"btn_confirm_del_{sid}",
                            width="stretch",
                        ):
                            deleted, vid_p, shot_ps = db.delete_session(sid)
                            if deleted:
                                info_msg = f"Deleted session {sid}."
                                if del_files_opt:
                                    to_del = ([vid_p] if vid_p else []) + shot_ps
                                    del_n, errs = delete_files_bulk(to_del)
                                    info_msg += f" Deleted {del_n} associated file(s)."
                                    if errs:
                                        st.warning("; ".join(errs))
                                st.success(info_msg)
                                st.rerun()

    # ---- TAB 2: STORAGE MANAGER ----
    with tab_storage:
        st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Disk Usage Overview</div>', unsafe_allow_html=True)
        u1, u2, u3, u4, u5 = st.columns(5)
        with u1:
            render_kpi_card("Uploaded Videos", usage["videos"]["formatted"], f"{usage['videos']['count']} temp file(s)")
        with u2:
            render_kpi_card("Processed Videos", usage["processed_videos"]["formatted"], f"{usage['processed_videos']['count']} export(s)")
        with u3:
            render_kpi_card("Screenshots", usage["screenshots"]["formatted"], f"{usage['screenshots']['count']} image(s)")
        with u4:
            render_kpi_card("History Database", usage["database"]["formatted"], "SQLite metadata")
        with u5:
            render_kpi_card("Models (Protected)", usage["models"]["formatted"], f"{usage['models']['count']} weight file(s)", "vt-text-forest")

        st.caption(
            "Protected files (YOLO models in `models/`, Python source files, README, configuration files, and the SQLite database) "
            "are strictly blocked from all storage cleanup actions."
        )

        # Quick temp upload cleanup
        st.markdown("---")
        act_c1, act_c2 = st.columns([1.4, 3])
        with act_c1:
            active_upload = st.session_state.get("uploaded_video_path") if st.session_state.get("video_state") in ("running", "paused") else None
            clean_pop = st.popover(
                "Clean Temporary Uploads",
                icon=":material/cleaning_services:",
                disabled=usage["videos"]["count"] == 0,
                width="stretch",
            )
            with clean_pop:
                st.markdown("Delete unused original videos in `videos/`?")
                if st.button("Confirm Cleanup", type="primary", key="btn_confirm_clean_uploads", width="stretch"):
                    excl = [active_upload] if active_upload else []
                    del_n, errs = cleanup_temp_uploads(exclude_paths=excl)
                    if not active_upload:
                        st.session_state.uploaded_video_path = None
                    if errs:
                        st.warning("; ".join(errs))
                    st.success(f"Removed {del_n} temporary upload(s).")
                    st.rerun()

        # Managed Processed Videos
        st.markdown('<div class="vt-section-title">Exported Processed Videos</div>', unsafe_allow_html=True)
        proc_files = list_managed_files(PROCESSED_VIDEOS_DIR, SUPPORTED_VIDEO_EXTENSIONS)
        if not proc_files:
            st.caption("No exported processed videos stored.")
        else:
            for pf in proc_files:
                fc1, fc2, fc3, fc4 = st.columns([2.6, 0.9, 1.0, 0.9])
                fc1.markdown(f"`{pf['name']}`")
                fc2.caption(f"{pf['size_formatted']}")
                mime = "video/mp4" if pf["path"].suffix.lower() == ".mp4" else "video/x-msvideo"
                fc3.download_button(
                    "Download",
                    icon=":material/download:",
                    data=pf["path"].read_bytes(),
                    file_name=pf["name"],
                    mime=mime,
                    key=f"sm_dl_vid_{pf['name']}",
                    width="stretch",
                )
                with fc4:
                    dp = st.popover("Delete", icon=":material/delete:", key=f"sm_pop_vid_{pf['name']}", width="stretch")
                    with dp:
                        st.caption(f"Permanently delete `{pf['name']}`?")
                        if st.button("Confirm", type="primary", key=f"sm_del_vid_{pf['name']}", width="stretch"):
                            ok, msg = safe_delete_file(pf["path"], allowed_dirs=(PROCESSED_VIDEOS_DIR,))
                            if ok:
                                db.clear_exported_video_reference(pf["relative_path"])
                                if st.session_state.get("processed_video_path") == str(pf["path"]):
                                    st.session_state.processed_video_path = None
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

        # Managed Screenshots
        st.markdown('<div class="vt-section-title">Saved Screenshots</div>', unsafe_allow_html=True)
        shot_files = list_managed_files(SCREENSHOTS_DIR, (".png", ".jpg", ".jpeg"))
        if not shot_files:
            st.caption("No screenshots saved.")
        else:
            for sf in shot_files:
                sc1, sc2, sc3, sc4 = st.columns([2.6, 0.9, 1.0, 0.9])
                sc1.markdown(f"`{sf['name']}`")
                sc2.caption(f"{sf['size_formatted']}")
                sc3.download_button(
                    "Download",
                    icon=":material/download:",
                    data=sf["path"].read_bytes(),
                    file_name=sf["name"],
                    mime="image/png",
                    key=f"sm_dl_shot_{sf['name']}",
                    width="stretch",
                )
                with sc4:
                    sp = st.popover("Delete", icon=":material/delete:", key=f"sm_pop_shot_{sf['name']}", width="stretch")
                    with sp:
                        st.caption(f"Permanently delete `{sf['name']}`?")
                        if st.button("Confirm", type="primary", key=f"sm_del_shot_{sf['name']}", width="stretch"):
                            ok, msg = safe_delete_file(sf["path"], allowed_dirs=(SCREENSHOTS_DIR,))
                            if ok:
                                db.remove_screenshot_reference(sf["relative_path"])
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

        # Managed Original Uploaded Videos
        st.markdown('<div class="vt-section-title">Temporary Uploaded Original Videos</div>', unsafe_allow_html=True)
        up_files = list_managed_files(VIDEOS_DIR, SUPPORTED_VIDEO_EXTENSIONS)
        if not up_files:
            st.caption("No original uploaded videos retained.")
        else:
            for uf in up_files:
                uc1, uc2, uc3 = st.columns([3.5, 0.9, 0.9])
                uc1.markdown(f"`{uf['name']}`")
                uc2.caption(f"{uf['size_formatted']}")
                with uc3:
                    up = st.popover("Delete", icon=":material/delete:", key=f"sm_pop_up_{uf['name']}", width="stretch")
                    with up:
                        st.caption(f"Permanently delete `{uf['name']}`?")
                        if st.button("Confirm", type="primary", key=f"sm_del_up_{uf['name']}", width="stretch"):
                            ok, msg = safe_delete_file(uf["path"], allowed_dirs=(VIDEOS_DIR,))
                            if ok:
                                if st.session_state.get("uploaded_video_path") == str(uf["path"]):
                                    st.session_state.uploaded_video_path = None
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)


# ---------------------------------------------------------------------------
# Page 6: Settings
# ---------------------------------------------------------------------------
def _build_geometry_preview(
    zone_points: List[Tuple[float, float]],
    show_zone: bool,
    line_start: Tuple[float, float],
    line_end: Tuple[float, float],
    show_line: bool,
) -> np.ndarray:
    """Render a light warm-ivory/sage preview canvas for zone and line geometry."""
    w, h = 640, 360
    # BGR for warm ivory #F4F6F0
    canvas = np.full((h, w, 3), (240, 246, 244), dtype=np.uint8)

    # Subtle green-grey reference grid (#DCE4D9 -> BGR 217, 228, 220)
    for gx in range(0, w, 64):
        cv2.line(canvas, (gx, 0), (gx, h), (217, 228, 220), 1)
    for gy in range(0, h, 45):
        cv2.line(canvas, (0, gy), (w, gy), (217, 228, 220), 1)

    # Restricted Zone polygon (#648568 fill, #365B43 border)
    if show_zone and len(zone_points) >= 3:
        px_pts = np.array(normalized_to_pixel_points(zone_points, w, h), dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [px_pts], (163, 190, 168))  # Sage green #A8BEA3
        cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0, canvas)
        cv2.polylines(canvas, [px_pts], True, (67, 91, 54), 2, cv2.LINE_AA)  # Forest #365B43
        x0, y0 = int(px_pts[0][0]), max(22, int(px_pts[0][1]) - 8)
        cv2.putText(canvas, "RESTRICTED ZONE", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (46, 55, 40), 1, cv2.LINE_AA)

    # Virtual Line (#365B43 forest green)
    if show_line:
        pts = normalized_to_pixel_points([line_start, line_end], w, h)
        cv2.line(canvas, pts[0], pts[1], (67, 91, 54), 3, cv2.LINE_AA)
        cv2.circle(canvas, pts[0], 6, (67, 91, 54), -1, cv2.LINE_AA)
        cv2.circle(canvas, pts[1], 6, (67, 91, 54), -1, cv2.LINE_AA)
        mx = (pts[0][0] + pts[1][0]) // 2
        my = max(22, (pts[0][1] + pts[1][1]) // 2 - 10)
        cv2.putText(canvas, "VIRTUAL LINE", (max(12, mx - 50), my), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (46, 55, 40), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "Normalized preview — scales automatically to any webcam or video resolution",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (116, 129, 116),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_settings_page() -> None:
    """Clean, grouped configuration interface synced live with the processor."""
    render_page_header(
        "Settings",
        "Configure detection thresholds, SORT tracking parameters, display overlays, and spatial monitoring.",
        status_badge("Live Sync", "live"),
    )

    s = st.session_state.settings
    hw = get_system_hardware_info()
    tab_det, tab_trk, tab_vis, tab_geo = st.tabs(
        ["Detection", "Tracking", "Display", "Spatial Monitoring"]
    )

    with tab_det:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Model &amp; Hardware</div>', unsafe_allow_html=True)
            model_options = list(AVAILABLE_MODELS)
            if MODELS_DIR.exists():
                for pt in MODELS_DIR.glob("*.pt"):
                    if pt.name not in model_options:
                        model_options.append(pt.name)

            idx = model_options.index(s["model_name"]) if s["model_name"] in model_options else 0
            s["model_name"] = st.selectbox("YOLO Model Weights", model_options, index=idx)
            model_exists = (MODELS_DIR / s["model_name"]).exists()
            if model_exists:
                st.caption(f"Local weights verified: `models/{s['model_name']}`")
            else:
                st.warning(f"Weight file `models/{s['model_name']}` was not found in `models/`.")

            s["device"] = st.selectbox(
                "Compute Device",
                ["auto", "cpu", "cuda"],
                index=["auto", "cpu", "cuda"].index(s.get("device", "auto")),
                help=f"Detected runtime: {hw['device']}. 'auto' selects CUDA when available and falls back to CPU.",
            )
            s["camera_index"] = int(
                st.number_input("Webcam Device Index", min_value=0, max_value=10, value=int(s.get("camera_index", 0)))
            )

        with c2:
            st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Inference Thresholds</div>', unsafe_allow_html=True)
            s["confidence"] = float(
                st.slider(
                    "Confidence Threshold",
                    0.10,
                    0.95,
                    float(s["confidence"]),
                    0.05,
                    help="Minimum score required for a detection to be accepted.",
                )
            )
            s["nms_iou"] = float(
                st.slider(
                    "NMS IoU Threshold",
                    0.10,
                    0.90,
                    float(s["nms_iou"]),
                    0.05,
                    help="Suppress overlapping detections of the same object.",
                )
            )

            ordered_classes = PRIORITY_CLASSES + [c for c in COCO_CLASSES if c not in PRIORITY_CLASSES]
            s["selected_classes"] = st.multiselect(
                "Filter Object Categories (empty = all 80 COCO classes)",
                options=ordered_classes,
                default=[c for c in s.get("selected_classes", []) if c in ordered_classes],
            )

    with tab_trk:
        st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">SORT Parameters</div>', unsafe_allow_html=True)
        st.caption("Adjust Kalman Filter lifecycle and Hungarian IoU association thresholds.")
        t1, t2, t3 = st.columns(3, gap="medium")
        with t1:
            s["sort_max_age"] = int(
                st.slider(
                    "Max Age (frames)",
                    min_value=1,
                    max_value=90,
                    value=int(s["sort_max_age"]),
                    help="Frames to keep a lost track alive before expiring its ID.",
                )
            )
        with t2:
            s["sort_min_hits"] = int(
                st.slider(
                    "Min Hits (frames)",
                    min_value=1,
                    max_value=15,
                    value=int(s["sort_min_hits"]),
                    help="Consecutive detections required before confirming a new ID.",
                )
            )
        with t3:
            s["sort_iou_threshold"] = float(
                st.slider(
                    "Association IoU Threshold",
                    min_value=0.05,
                    max_value=0.80,
                    value=float(s["sort_iou_threshold"]),
                    step=0.05,
                    help="Minimum overlap required to associate a detection with a predicted track.",
                )
            )

        st.markdown("---")
        st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Movement Trails</div>', unsafe_allow_html=True)
        tr1, tr2 = st.columns([1, 2], gap="medium")
        with tr1:
            s["show_trails"] = st.toggle(
                "Enable Movement Trails",
                value=bool(s["show_trails"]),
                help="Draw center-point motion trails behind tracked objects.",
            )
        with tr2:
            s["trail_length"] = int(
                st.slider(
                    "Max Trail Length (frames)",
                    5,
                    100,
                    int(s["trail_length"]),
                    5,
                    help="Number of recent frames retained in each object's trail.",
                )
            )

    with tab_vis:
        st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Overlay Visibility</div>', unsafe_allow_html=True)
        st.caption("Choose which annotations are rendered on live webcam frames and exported videos.")
        v1, v2 = st.columns(2, gap="large")
        with v1:
            s["show_boxes"] = st.toggle("Bounding Boxes", value=bool(s["show_boxes"]))
            s["show_labels"] = st.toggle("Object Class Labels", value=bool(s["show_labels"]))
            s["show_ids"] = st.toggle("Tracking IDs", value=bool(s["show_ids"]))
        with v2:
            s["show_confidence"] = st.toggle("Confidence Scores (%)", value=bool(s["show_confidence"]))
            s["show_hud"] = st.toggle("On-Frame FPS / Telemetry HUD", value=bool(s["show_hud"]))

    with tab_geo:
        g_left, g_right = st.columns([1.2, 1.0], gap="large")
        with g_left:
            st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Restricted Zone (Polygon ROI)</div>', unsafe_allow_html=True)
            s["zone_enabled"] = st.toggle(
                "Enable Restricted Zone Monitoring",
                value=bool(s.get("zone_enabled", False)),
            )
            s["show_zone"] = s["zone_enabled"]

            preset_names = list(ZONE_PRESETS.keys()) + ["Custom"]
            cur_preset = s.get("zone_preset", DEFAULT_ZONE_PRESET)
            if cur_preset not in preset_names:
                cur_preset = DEFAULT_ZONE_PRESET
            chosen_preset = st.selectbox("Zone Preset Shape", preset_names, index=preset_names.index(cur_preset))
            s["zone_preset"] = chosen_preset

            if chosen_preset != "Custom":
                s["zone_points"] = list(ZONE_PRESETS[chosen_preset])
            else:
                st.caption("Specify 4 polygon vertices in normalized coordinates (0.0 to 1.0):")
                pts = list(s.get("zone_points", ZONE_PRESETS[DEFAULT_ZONE_PRESET]))
                while len(pts) < 4:
                    pts.append((0.5, 0.5))
                new_pts: List[Tuple[float, float]] = []
                for idx_pt in range(4):
                    px_col, py_col = st.columns(2)
                    nx = px_col.number_input(f"P{idx_pt + 1} X", 0.0, 1.0, float(pts[idx_pt][0]), 0.05, key=f"zpx_{idx_pt}")
                    ny = py_col.number_input(f"P{idx_pt + 1} Y", 0.0, 1.0, float(pts[idx_pt][1]), 0.05, key=f"zpy_{idx_pt}")
                    new_pts.append((nx, ny))
                s["zone_points"] = new_pts

            st.markdown("---")
            st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Virtual Line Crossing Counter</div>', unsafe_allow_html=True)
            s["line_enabled"] = st.toggle(
                "Enable Virtual Line Crossing Detection",
                value=bool(s.get("line_enabled", False)),
            )
            s["show_line"] = s["line_enabled"]

            orient = st.radio(
                "Line Orientation",
                ["Horizontal", "Vertical", "Custom"],
                index=["Horizontal", "Vertical", "Custom"].index(s.get("line_orientation", "Horizontal")),
                horizontal=True,
            )
            s["line_orientation"] = orient
            if orient == "Horizontal":
                pos = st.slider("Vertical Position (Y)", 0.05, 0.95, float(s.get("line_position", 0.50)), 0.02)
                s["line_position"] = pos
                s["line_start"] = (0.05, pos)
                s["line_end"] = (0.95, pos)
            elif orient == "Vertical":
                pos = st.slider("Horizontal Position (X)", 0.05, 0.95, float(s.get("line_position", 0.50)), 0.02)
                s["line_position"] = pos
                s["line_start"] = (pos, 0.05)
                s["line_end"] = (pos, 0.95)
            else:
                lc1, lc2, lc3, lc4 = st.columns(4)
                sx = lc1.number_input("Start X", 0.0, 1.0, float(s["line_start"][0]), 0.05)
                sy = lc2.number_input("Start Y", 0.0, 1.0, float(s["line_start"][1]), 0.05)
                ex = lc3.number_input("End X", 0.0, 1.0, float(s["line_end"][0]), 0.05)
                ey = lc4.number_input("End Y", 0.0, 1.0, float(s["line_end"][1]), 0.05)
                s["line_start"] = (sx, sy)
                s["line_end"] = (ex, ey)

        with g_right:
            st.markdown('<div class="vt-section-title" style="margin-top:0.25rem;">Geometry Preview</div>', unsafe_allow_html=True)
            preview_bgr = _build_geometry_preview(
                zone_points=s["zone_points"],
                show_zone=bool(s["zone_enabled"]),
                line_start=tuple(s["line_start"]),
                line_end=tuple(s["line_end"]),
                show_line=bool(s["line_enabled"]),
            )
            st.image(bgr_to_rgb(preview_bgr), channels="RGB", width="stretch")

    # Apply immediately to active processor if loaded
    if st.session_state.processor is not None:
        st.session_state.processor.apply_settings(s)

    st.markdown("---")
    b1, _ = st.columns([1.25, 4])
    with b1:
        if st.button("Reset to Defaults", icon=":material/restart_alt:", width="stretch"):
            st.session_state.settings = get_default_settings()
            if st.session_state.processor is not None:
                st.session_state.processor.apply_settings(st.session_state.settings)
            st.success("Settings restored to defaults.")
            st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    load_custom_css()
    init_session_state()
    page = render_sidebar()

    if page == "Home Dashboard":
        render_home_page()
    elif page == "Live Detection":
        render_live_detection_page()
    elif page == "Video Analysis":
        render_video_analysis_page()
    elif page == "Analytics Dashboard":
        render_analytics_page()
    elif page == "Processing History":
        render_processing_history_page()
    elif page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
