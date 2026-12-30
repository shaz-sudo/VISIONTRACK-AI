"""
history_db.py
Persistent SQLite Processing History store for VISIONTRACK AI.

Stores privacy-conscious session metadata across Streamlit restarts using
Python's standard-library sqlite3 module (zero external dependencies):
- processing_sessions: unique session ID, input type, source filename,
  timestamps, duration, status, frame/object/detection statistics,
  zone/line counters, and optional relative path to an exported video.
- session_screenshots: relative paths to screenshots captured during a
  session, linked by foreign key with ON DELETE CASCADE.

Design guarantees:
- Upsert semantics on session_id prevent duplicate session records.
- Deleting a history record never deletes media files automatically; the
  caller explicitly requests associated file paths and deletes them via
  storage_manager only when the user opts in.
- Stores relative paths under BASE_DIR so records remain portable.
"""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Dict, Iterator, List, Optional, Tuple
import uuid

from config import BASE_DIR, HISTORY_DB_PATH


def generate_session_id() -> str:
    """Generate a unique, readable session identifier (e.g., VT-20261227-160512-A3F1)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"VT-{stamp}-{suffix}"


def to_relative_storage_path(file_path: Optional[Path | str], base_dir: Path = BASE_DIR) -> Optional[str]:
    """Convert an absolute path inside base_dir into a portable POSIX relative string."""
    if not file_path:
        return None
    p = Path(file_path)
    try:
        rel = p.resolve().relative_to(base_dir.resolve())
        return rel.as_posix()
    except ValueError:
        return p.name


class HistoryDB:
    """SQLite persistence layer for VISIONTRACK AI processing sessions."""

    def __init__(self, db_path: Path = HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create history tables and indexes if they do not already exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processing_sessions (
                    session_id TEXT PRIMARY KEY,
                    input_type TEXT NOT NULL CHECK(input_type IN ('webcam', 'video')),
                    source_name TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'stopped', 'error')),
                    error_message TEXT,
                    model_name TEXT,
                    resolution TEXT,
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    total_detections INTEGER NOT NULL DEFAULT 0,
                    unique_objects INTEGER NOT NULL DEFAULT 0,
                    avg_fps REAL NOT NULL DEFAULT 0.0,
                    zone_entries INTEGER NOT NULL DEFAULT 0,
                    zone_exits INTEGER NOT NULL DEFAULT 0,
                    line_total INTEGER NOT NULL DEFAULT 0,
                    line_a_to_b INTEGER NOT NULL DEFAULT 0,
                    line_b_to_a INTEGER NOT NULL DEFAULT 0,
                    category_counts_json TEXT NOT NULL DEFAULT '{}',
                    detection_counts_json TEXT NOT NULL DEFAULT '{}',
                    exported_video_path TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_screenshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, file_path),
                    FOREIGN KEY (session_id)
                        REFERENCES processing_sessions(session_id)
                        ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_started_at
                ON processing_sessions(started_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_screenshots_session
                ON session_screenshots(session_id)
                """
            )

    def upsert_session(
        self,
        session_id: str,
        input_type: str,
        source_name: str,
        started_at: str,
        status: str,
        ended_at: Optional[str] = None,
        duration_seconds: float = 0.0,
        error_message: Optional[str] = None,
        model_name: Optional[str] = None,
        resolution: str = "N/A",
        frames_processed: int = 0,
        total_detections: int = 0,
        unique_objects: int = 0,
        avg_fps: float = 0.0,
        zone_entries: int = 0,
        zone_exits: int = 0,
        line_total: int = 0,
        line_a_to_b: int = 0,
        line_b_to_a: int = 0,
        category_counts: Optional[Dict[str, int]] = None,
        detection_counts: Optional[Dict[str, int]] = None,
        exported_video_path: Optional[str] = None,
    ) -> None:
        """
        Insert or update a processing session record keyed by session_id.
        Prevents duplicate records when sessions update mid-run or finalize.
        """
        norm_type = input_type.lower()
        if norm_type not in ("webcam", "video"):
            raise ValueError(f"Unsupported input_type: {input_type}")

        norm_status = status.lower()
        if norm_status not in ("running", "completed", "stopped", "error"):
            raise ValueError(f"Unsupported status: {status}")

        cat_json = json.dumps(category_counts or {}, ensure_ascii=False)
        det_json = json.dumps(detection_counts or {}, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_sessions (
                    session_id, input_type, source_name, started_at, ended_at,
                    duration_seconds, status, error_message, model_name, resolution,
                    frames_processed, total_detections, unique_objects, avg_fps,
                    zone_entries, zone_exits, line_total, line_a_to_b, line_b_to_a,
                    category_counts_json, detection_counts_json, exported_video_path
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(session_id) DO UPDATE SET
                    ended_at = excluded.ended_at,
                    duration_seconds = excluded.duration_seconds,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    model_name = COALESCE(excluded.model_name, processing_sessions.model_name),
                    resolution = excluded.resolution,
                    frames_processed = excluded.frames_processed,
                    total_detections = excluded.total_detections,
                    unique_objects = excluded.unique_objects,
                    avg_fps = excluded.avg_fps,
                    zone_entries = excluded.zone_entries,
                    zone_exits = excluded.zone_exits,
                    line_total = excluded.line_total,
                    line_a_to_b = excluded.line_a_to_b,
                    line_b_to_a = excluded.line_b_to_a,
                    category_counts_json = excluded.category_counts_json,
                    detection_counts_json = excluded.detection_counts_json,
                    exported_video_path = COALESCE(
                        excluded.exported_video_path,
                        processing_sessions.exported_video_path
                    )
                """,
                (
                    session_id,
                    norm_type,
                    source_name,
                    started_at,
                    ended_at,
                    max(0.0, float(duration_seconds)),
                    norm_status,
                    error_message,
                    model_name,
                    resolution,
                    max(0, int(frames_processed)),
                    max(0, int(total_detections)),
                    max(0, int(unique_objects)),
                    max(0.0, float(avg_fps)),
                    max(0, int(zone_entries)),
                    max(0, int(zone_exits)),
                    max(0, int(line_total)),
                    max(0, int(line_a_to_b)),
                    max(0, int(line_b_to_a)),
                    cat_json,
                    det_json,
                    exported_video_path,
                ),
            )

    def record_session_from_summary(
        self,
        session_id: str,
        input_type: str,
        source_name: str,
        started_at: str,
        duration_seconds: float,
        status: str,
        summary: Dict,
        model_name: Optional[str] = None,
        exported_video_path: Optional[str] = None,
        error_message: Optional[str] = None,
        ended_at: Optional[str] = None,
    ) -> None:
        """Convenience wrapper persisting a session directly from AnalyticsEngine.get_summary()."""
        zone = summary.get("zone_summary", {})
        line = summary.get("line_summary", {})
        end_iso = ended_at or datetime.now().isoformat(timespec="seconds")

        self.upsert_session(
            session_id=session_id,
            input_type=input_type,
            source_name=source_name,
            started_at=started_at,
            ended_at=end_iso,
            duration_seconds=duration_seconds,
            status=status,
            error_message=error_message,
            model_name=model_name,
            resolution=str(summary.get("resolution", "N/A")),
            frames_processed=int(summary.get("frames_processed", 0)),
            total_detections=int(summary.get("total_detections", 0)),
            unique_objects=int(summary.get("total_unique_objects", 0)),
            avg_fps=float(summary.get("average_fps", 0.0)),
            zone_entries=int(zone.get("entry_count", 0)),
            zone_exits=int(zone.get("exit_count", 0)),
            line_total=int(line.get("total", 0)),
            line_a_to_b=int(line.get("a_to_b", 0)),
            line_b_to_a=int(line.get("b_to_a", 0)),
            category_counts=summary.get("unique_counts_by_class", {}),
            detection_counts=summary.get("total_detections_by_class", {}),
            exported_video_path=exported_video_path,
        )

    def add_screenshot(
        self,
        session_id: str,
        relative_file_path: str,
        created_at: Optional[str] = None,
    ) -> None:
        """Associate a saved screenshot path with an existing processing session."""
        stamp = created_at or datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO session_screenshots (session_id, file_path, created_at)
                VALUES (?, ?, ?)
                """,
                (session_id, relative_file_path, stamp),
            )

    def _row_to_dict(
        self,
        row: sqlite3.Row,
        screenshots_map: Optional[Dict[str, List[Dict]]] = None,
    ) -> Dict:
        """Convert a SQLite Row into a rich dictionary with parsed JSON fields."""
        data = dict(row)
        try:
            data["category_counts"] = json.loads(data.get("category_counts_json") or "{}")
        except json.JSONDecodeError:
            data["category_counts"] = {}
        try:
            data["detection_counts"] = json.loads(data.get("detection_counts_json") or "{}")
        except json.JSONDecodeError:
            data["detection_counts"] = {}

        sid = data["session_id"]
        data["screenshots"] = screenshots_map.get(sid, []) if screenshots_map is not None else []
        return data

    def list_sessions(
        self,
        input_type: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict]:
        """Return processing sessions newest-first with linked screenshot records."""
        clauses: List[str] = []
        params: List = []

        if input_type and input_type.lower() in ("webcam", "video"):
            clauses.append("input_type = ?")
            params.append(input_type.lower())

        if search_query and search_query.strip():
            like = f"%{search_query.strip()}%"
            clauses.append("(session_id LIKE ? OR source_name LIKE ?)")
            params.extend([like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM processing_sessions
                {where_sql}
                ORDER BY started_at DESC, rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

            if not rows:
                return []

            sids = [r["session_id"] for r in rows]
            placeholders = ",".join("?" for _ in sids)
            shot_rows = conn.execute(
                f"""
                SELECT id, session_id, file_path, created_at
                FROM session_screenshots
                WHERE session_id IN ({placeholders})
                ORDER BY created_at DESC, id DESC
                """,
                sids,
            ).fetchall()

        screenshots_map: Dict[str, List[Dict]] = {}
        for srow in shot_rows:
            screenshots_map.setdefault(srow["session_id"], []).append(dict(srow))

        return [self._row_to_dict(r, screenshots_map) for r in rows]

    def get_session(self, session_id: str) -> Optional[Dict]:
        """Fetch a single session record with its associated screenshots."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM processing_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            shot_rows = conn.execute(
                """
                SELECT id, session_id, file_path, created_at
                FROM session_screenshots
                WHERE session_id = ?
                ORDER BY created_at DESC, id DESC
                """,
                (session_id,),
            ).fetchall()

        smap = {session_id: [dict(sr) for sr in shot_rows]}
        return self._row_to_dict(row, smap)

    def get_session_media_paths(self, session_id: str) -> Tuple[Optional[str], List[str]]:
        """Return (exported_video_rel_path, [screenshot_rel_paths]) for a session."""
        session = self.get_session(session_id)
        if not session:
            return None, []
        video_path = session.get("exported_video_path")
        shot_paths = [s["file_path"] for s in session.get("screenshots", []) if s.get("file_path")]
        return video_path, shot_paths

    def delete_session(self, session_id: str) -> Tuple[bool, Optional[str], List[str]]:
        """
        Delete a single history record (and cascade screenshot link rows).
        Returns (deleted_flag, exported_video_path, screenshot_paths) so the
        caller can optionally delete media files ONLY when explicitly chosen.
        """
        video_path, shot_paths = self.get_session_media_paths(session_id)
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM processing_sessions WHERE session_id = ?",
                (session_id,),
            )
            deleted = cur.rowcount > 0
        return deleted, video_path, shot_paths

    def clear_all_sessions(self) -> Tuple[int, List[str], List[str]]:
        """
        Delete all session and screenshot link records from SQLite.
        Returns (sessions_deleted, video_paths, screenshot_paths) so callers
        can delete linked media files ONLY when explicitly requested.
        """
        with self._connect() as conn:
            vid_rows = conn.execute(
                "SELECT exported_video_path FROM processing_sessions WHERE exported_video_path IS NOT NULL"
            ).fetchall()
            shot_rows = conn.execute(
                "SELECT file_path FROM session_screenshots"
            ).fetchall()
            cur = conn.execute("DELETE FROM processing_sessions")
            deleted_count = cur.rowcount

        videos = [r["exported_video_path"] for r in vid_rows if r["exported_video_path"]]
        shots = [r["file_path"] for r in shot_rows if r["file_path"]]
        return deleted_count, videos, shots

    def clear_exported_video_reference(self, relative_video_path: str) -> None:
        """Set exported_video_path to NULL for records referencing a deleted file."""
        if not relative_video_path:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE processing_sessions
                SET exported_video_path = NULL
                WHERE exported_video_path = ?
                """,
                (relative_video_path,),
            )

    def remove_screenshot_reference(self, relative_screenshot_path: str) -> None:
        """Remove screenshot link rows referencing a deleted PNG file."""
        if not relative_screenshot_path:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_screenshots WHERE file_path = ?",
                (relative_screenshot_path,),
            )

    def get_totals(self) -> Dict[str, int]:
        """Return aggregate counts across all stored sessions."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS session_count,
                    COALESCE(SUM(frames_processed), 0) AS total_frames,
                    COALESCE(SUM(total_detections), 0) AS total_detections,
                    COALESCE(SUM(unique_objects), 0) AS total_unique_objects
                FROM processing_sessions
                """
            ).fetchone()
        return {
            "session_count": int(row["session_count"]) if row else 0,
            "total_frames": int(row["total_frames"]) if row else 0,
            "total_detections": int(row["total_detections"]) if row else 0,
            "total_unique_objects": int(row["total_unique_objects"]) if row else 0,
        }
