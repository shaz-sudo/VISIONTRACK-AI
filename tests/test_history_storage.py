"""
tests/test_history_storage.py
Unit tests for SQLite Processing History (history_db.py) and Safe Storage
Manager (storage_manager.py).

Verifies:
- Persistence across separate HistoryDB instances (simulates app restart)
- Unique session ID upsert behavior (no duplicate session records)
- Completed, stopped, and error status recording
- Screenshot association + foreign-key cascade
- Delete session record ONLY (default) vs explicit file deletion
- Clear all history (records only vs with files)
- Strict path-validation security (blocks models/, source code, README,
  config files, .gitkeep, database files, and path traversal)
- Missing file graceful handling
- Storage usage calculations & temp upload cleanup
"""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_default_settings
from history_db import HistoryDB, generate_session_id, to_relative_storage_path
from storage_manager import (
    cleanup_temp_uploads,
    delete_files_bulk,
    format_bytes,
    get_storage_usage,
    is_safe_deletable_path,
    list_managed_files,
    resolve_relative_path,
    safe_delete_file,
)


def test_default_privacy_settings():
    settings = get_default_settings()
    assert settings["export_video"] is False
    assert settings["keep_original_video"] is False


def test_history_persists_across_instances_and_prevents_duplicates(tmp_path):
    db_file = tmp_path / "data" / "history.db"
    db1 = HistoryDB(db_file)
    sid = generate_session_id()

    # Initial running record
    db1.upsert_session(
        session_id=sid,
        input_type="video",
        source_name="traffic.mp4",
        started_at="2026-12-27T16:10:00",
        status="running",
        model_name="yolov8n.pt",
        frames_processed=10,
    )

    # Update same session ID to completed (must NOT duplicate!)
    db1.upsert_session(
        session_id=sid,
        input_type="video",
        source_name="traffic.mp4",
        started_at="2026-12-27T16:10:00",
        ended_at="2026-12-27T16:10:15",
        duration_seconds=15.0,
        status="completed",
        model_name="yolov8n.pt",
        resolution="1280x720",
        frames_processed=150,
        total_detections=420,
        unique_objects=12,
        avg_fps=10.0,
        zone_entries=3,
        zone_exits=2,
        line_total=5,
        line_a_to_b=3,
        line_b_to_a=2,
        category_counts={"person": 8, "car": 4},
        detection_counts={"person": 280, "car": 140},
        exported_video_path="output/processed_videos/visiontrack_test.mp4",
    )
    db1.add_screenshot(sid, "output/screenshots/video_shot1.png")

    # Simulate Streamlit restart by opening a fresh HistoryDB instance
    db2 = HistoryDB(db_file)
    sessions = db2.list_sessions()
    assert len(sessions) == 1
    rec = sessions[0]
    assert rec["session_id"] == sid
    assert rec["status"] == "completed"
    assert rec["frames_processed"] == 150
    assert rec["unique_objects"] == 12
    assert rec["category_counts"] == {"person": 8, "car": 4}
    assert rec["detection_counts"] == {"person": 280, "car": 140}
    assert rec["exported_video_path"] == "output/processed_videos/visiontrack_test.mp4"
    assert len(rec["screenshots"]) == 1


def test_history_records_stopped_and_error_sessions_and_filters(tmp_path):
    db = HistoryDB(tmp_path / "history.db")
    db.upsert_session(
        session_id="VT-WEBCAM-1",
        input_type="webcam",
        source_name="Webcam #0",
        started_at="2026-12-27T16:11:00",
        status="stopped",
        frames_processed=42,
    )
    db.upsert_session(
        session_id="VT-VIDEO-ERR",
        input_type="video",
        source_name="broken_clip.mp4",
        started_at="2026-12-27T16:12:00",
        status="error",
        error_message="Codec decode failure",
    )

    assert len(db.list_sessions(input_type="webcam")) == 1
    assert len(db.list_sessions(input_type="video")) == 1
    found = db.list_sessions(search_query="broken_clip")
    assert len(found) == 1
    assert found[0]["status"] == "error"
    assert found[0]["error_message"] == "Codec decode failure"


def test_delete_session_keeps_files_by_default_and_deletes_when_requested(tmp_path):
    base = tmp_path
    proc_dir = base / "output" / "processed_videos"
    shot_dir = base / "output" / "screenshots"
    models_dir = base / "models"
    proc_dir.mkdir(parents=True)
    shot_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    vid1 = proc_dir / "v1.mp4"
    shot1 = shot_dir / "s1.png"
    vid2 = proc_dir / "v2.mp4"
    shot2 = shot_dir / "s2.png"
    for f in (vid1, shot1, vid2, shot2):
        f.write_bytes(b"data")

    db = HistoryDB(base / "data" / "h.db")
    db.upsert_session(
        "S1", "video", "clip1.mp4", "2026-12-27T10:00:00", "completed",
        exported_video_path="output/processed_videos/v1.mp4",
    )
    db.add_screenshot("S1", "output/screenshots/s1.png")

    db.upsert_session(
        "S2", "video", "clip2.mp4", "2026-12-27T11:00:00", "completed",
        exported_video_path="output/processed_videos/v2.mp4",
    )
    db.add_screenshot("S2", "output/screenshots/s2.png")

    # Delete S1 record ONLY — files must remain intact on disk
    deleted, vpath, spaths = db.delete_session("S1")
    assert deleted is True
    assert vpath == "output/processed_videos/v1.mp4"
    assert spaths == ["output/screenshots/s1.png"]
    assert vid1.exists() and shot1.exists()
    assert db.get_session("S1") is None

    # Delete S2 record AND explicitly delete associated files
    deleted2, vpath2, spaths2 = db.delete_session("S2")
    assert deleted2 is True
    del_n, errs = delete_files_bulk(
        [vpath2] + spaths2 + ["output/screenshots/already_missing.png"],
        base_dir=base,
        allowed_dirs=(proc_dir, shot_dir),
        protected_dirs=(models_dir,),
    )
    assert del_n == 2
    assert errs == []
    assert not vid2.exists() and not shot2.exists()


def test_clear_all_history(tmp_path):
    db = HistoryDB(tmp_path / "h.db")
    for i in range(3):
        db.upsert_session(f"S{i}", "webcam", "Webcam #0", f"2026-12-27T12:0{i}:00", "stopped")
    db.add_screenshot("S0", "output/screenshots/a.png")

    count, vids, shots = db.clear_all_sessions()
    assert count == 3
    assert vids == []
    assert shots == ["output/screenshots/a.png"]
    assert db.get_totals()["session_count"] == 0


def test_safe_delete_blocks_protected_files_and_traversal(tmp_path):
    base = tmp_path
    videos_dir = base / "videos"
    proc_dir = base / "output" / "processed_videos"
    shot_dir = base / "output" / "screenshots"
    models_dir = base / "models"
    data_dir = base / "data"
    for d in (videos_dir, proc_dir, shot_dir, models_dir, data_dir):
        d.mkdir(parents=True)

    model_file = models_dir / "yolov8n.pt"
    source_file = base / "app.py"
    readme_file = base / "README.md"
    cfg_file = base / "config.py"
    db_file = data_dir / "visiontrack_history.db"
    gitkeep_file = videos_dir / ".gitkeep"
    sneaky_py = videos_dir / "script.py"
    valid_vid = proc_dir / "ok.mp4"

    for f in (model_file, source_file, readme_file, cfg_file, db_file, gitkeep_file, sneaky_py, valid_vid):
        f.write_bytes(b"content")

    allowed = (videos_dir, proc_dir, shot_dir)
    protected = (models_dir,)

    for bad in (model_file, source_file, readme_file, cfg_file, db_file, gitkeep_file, sneaky_py):
        ok, _ = safe_delete_file(bad, allowed_dirs=allowed, protected_dirs=protected)
        assert ok is False, f"Should have blocked deletion of {bad}"
        assert bad.exists()

    # Path traversal outside allowed storage must be blocked
    traversal = proc_dir / ".." / ".." / "app.py"
    assert is_safe_deletable_path(traversal, allowed_dirs=allowed, protected_dirs=protected)[0] is False
    assert resolve_relative_path("../outside.mp4", base_dir=base) is None

    # Valid exported video inside allowed directory succeeds
    ok, _ = safe_delete_file(valid_vid, allowed_dirs=allowed, protected_dirs=protected)
    assert ok is True
    assert not valid_vid.exists()

    # Deleting missing file fails gracefully without exception
    ok_missing, msg_missing = safe_delete_file(proc_dir / "missing.mp4", allowed_dirs=allowed, protected_dirs=protected)
    assert ok_missing is False
    assert "does not exist" in msg_missing.lower()


def test_storage_usage_and_temp_upload_cleanup(tmp_path):
    videos_dir = tmp_path / "videos"
    proc_dir = tmp_path / "output" / "processed_videos"
    shot_dir = tmp_path / "output" / "screenshots"
    models_dir = tmp_path / "models"
    db_file = tmp_path / "data" / "history.db"
    for d in (videos_dir, proc_dir, shot_dir, models_dir, db_file.parent):
        d.mkdir(parents=True)

    active_up = videos_dir / "active.mp4"
    old_up = videos_dir / "old.mp4"
    exp_vid = proc_dir / "out.mp4"
    shot = shot_dir / "cap.png"
    model = models_dir / "yolov8n.pt"
    (videos_dir / ".gitkeep").write_bytes(b"")

    active_up.write_bytes(b"a" * 100)
    old_up.write_bytes(b"b" * 200)
    exp_vid.write_bytes(b"c" * 300)
    shot.write_bytes(b"d" * 50)
    model.write_bytes(b"m" * 500)
    db_file.write_bytes(b"x" * 64)

    usage = get_storage_usage(videos_dir, proc_dir, shot_dir, models_dir, db_file)
    assert usage["videos"]["count"] == 2
    assert usage["videos"]["bytes"] == 300
    assert usage["processed_videos"]["bytes"] == 300
    assert usage["screenshots"]["bytes"] == 50
    assert usage["models"]["bytes"] == 500
    assert usage["database"]["bytes"] == 64
    assert format_bytes(1024) == "1.00 KB"

    listed = list_managed_files(proc_dir, (".mp4",), base_dir=tmp_path)
    assert len(listed) == 1
    assert listed[0]["relative_path"] == "output/processed_videos/out.mp4"
    assert to_relative_storage_path(exp_vid, base_dir=tmp_path) == "output/processed_videos/out.mp4"

    # Cleanup removes only old.mp4 and preserves active.mp4 and .gitkeep
    del_n, errs = cleanup_temp_uploads(
        videos_dir=videos_dir,
        exclude_paths=[active_up],
        allowed_dirs=(videos_dir,),
        protected_dirs=(models_dir,),
    )
    assert del_n == 1
    assert errs == []
    assert active_up.exists()
    assert not old_up.exists()
    assert (videos_dir / ".gitkeep").exists()
