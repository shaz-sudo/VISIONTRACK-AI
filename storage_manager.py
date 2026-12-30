"""
storage_manager.py
Safe Storage Usage Reporting & Path-Validated Cleanup for VISIONTRACK AI.

Security guarantees:
- Strict directory allowlist: deletion is permitted ONLY for regular files
  strictly inside `videos/`, `output/processed_videos/`, or `output/screenshots/`.
- Explicitly protects YOLO model weights (`models/`), Python source code,
  README, configuration files, `.gitkeep`, and the SQLite history database.
- Rejects path traversal (`..`), symlinks, and missing paths gracefully.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import (
    BASE_DIR,
    HISTORY_DB_PATH,
    MODELS_DIR,
    PROCESSED_VIDEOS_DIR,
    SCREENSHOTS_DIR,
    SUPPORTED_VIDEO_EXTENSIONS,
    VIDEOS_DIR,
)

# Directories where explicit user-triggered file deletion is permitted
ALLOWED_DELETION_DIRS: Tuple[Path, ...] = (
    VIDEOS_DIR,
    PROCESSED_VIDEOS_DIR,
    SCREENSHOTS_DIR,
)

# Filenames that must never be deleted by any cleanup routine
PROTECTED_FILENAMES = frozenset({".gitkeep", "README.md", "requirements.txt", ".gitignore"})

# Code/config/model/database suffixes that must never be deleted by storage cleanup
PROTECTED_EXTENSIONS = frozenset(
    {".py", ".pt", ".onnx", ".engine", ".css", ".toml", ".md", ".db", ".db-wal", ".db-shm", ".db-journal"}
)


def format_bytes(num_bytes: int) -> str:
    """Format byte count into a clean human-readable string (e.g., 6.2 MB)."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} GB"


def resolve_relative_path(rel_path: Optional[str], base_dir: Path = BASE_DIR) -> Optional[Path]:
    """
    Resolve a stored relative POSIX path safely under base_dir.
    Returns None if empty or if resolution escapes base_dir.
    """
    if not rel_path:
        return None
    try:
        base_resolved = base_dir.resolve()
        candidate = (base_dir / rel_path).resolve()
        candidate.relative_to(base_resolved)
        return candidate
    except (ValueError, OSError):
        return None


def _is_strictly_inside(path: Path, allowed_dir: Path) -> bool:
    """Return True if resolved `path` is strictly nested under resolved `allowed_dir`."""
    try:
        resolved_path = path.resolve()
        resolved_dir = allowed_dir.resolve()
        return resolved_path != resolved_dir and resolved_dir in resolved_path.parents
    except (ValueError, OSError):
        return False


def is_safe_deletable_path(
    file_path: Path | str,
    allowed_dirs: Sequence[Path] = ALLOWED_DELETION_DIRS,
    protected_dirs: Sequence[Path] = (MODELS_DIR,),
) -> Tuple[bool, str]:
    """
    Validate whether `file_path` is strictly eligible for safe deletion.
    Returns (is_safe, reason).
    """
    if not file_path:
        return False, "Empty file path."

    target = Path(file_path)

    # Refuse symlinks explicitly to avoid following links out of allowed storage
    if target.is_symlink():
        return False, "Refused to delete a symbolic link."

    if target.name in PROTECTED_FILENAMES:
        return False, f"Protected file '{target.name}' cannot be deleted."

    if target.suffix.lower() in PROTECTED_EXTENSIONS:
        return False, f"Protected file type '{target.suffix}' cannot be deleted."

    try:
        resolved = target.resolve()
    except OSError as exc:
        return False, f"Invalid file path: {exc}"

    # Hard deny any path inside protected directories (e.g., models/)
    for pdir in protected_dirs:
        if _is_strictly_inside(resolved, pdir) or resolved == pdir.resolve():
            return False, f"Path is inside protected directory '{pdir.name}'."

    # Must reside strictly inside one of the allowed storage directories
    inside_allowed = any(_is_strictly_inside(resolved, adir) for adir in allowed_dirs)
    if not inside_allowed:
        return False, "Path is outside the permitted storage directories."

    return True, "OK"


def safe_delete_file(
    file_path: Path | str,
    allowed_dirs: Sequence[Path] = ALLOWED_DELETION_DIRS,
    protected_dirs: Sequence[Path] = (MODELS_DIR,),
) -> Tuple[bool, str]:
    """
    Safely delete a single file after strict path validation.
    Handles missing files gracefully without crashing.

    Returns:
        (deleted_or_cleaned, message)
    """
    is_safe, reason = is_safe_deletable_path(
        file_path, allowed_dirs=allowed_dirs, protected_dirs=protected_dirs
    )
    if not is_safe:
        return False, reason

    target = Path(file_path)
    if not target.exists():
        return False, "File does not exist (already removed)."
    if not target.is_file():
        return False, "Target is not a regular file."

    try:
        target.unlink()
        return True, f"Deleted {target.name}"
    except PermissionError:
        return False, f"Cannot delete '{target.name}' because it is currently in use."
    except OSError as exc:
        return False, f"Failed to delete '{target.name}': {exc}"


def delete_files_bulk(
    relative_or_abs_paths: Iterable[str | Path],
    base_dir: Path = BASE_DIR,
    allowed_dirs: Sequence[Path] = ALLOWED_DELETION_DIRS,
    protected_dirs: Sequence[Path] = (MODELS_DIR,),
) -> Tuple[int, List[str]]:
    """
    Delete multiple files safely (accepts relative paths under base_dir or
    absolute paths). Missing files are silently skipped rather than raising.
    """
    deleted = 0
    errors: List[str] = []
    seen = set()

    for raw in relative_or_abs_paths:
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            resolved = resolve_relative_path(str(raw), base_dir=base_dir)
            if resolved is None:
                errors.append(f"Blocked unsafe relative path: {raw}")
                continue
            p = resolved

        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)

        if not p.exists():
            continue

        ok, msg = safe_delete_file(p, allowed_dirs=allowed_dirs, protected_dirs=protected_dirs)
        if ok:
            deleted += 1
        else:
            errors.append(msg)

    return deleted, errors


def _dir_usage(directory: Path, extensions: Optional[Iterable[str]] = None) -> Dict:
    """Measure file count and total bytes inside a directory (excluding .gitkeep)."""
    if not directory.exists():
        return {"bytes": 0, "count": 0, "formatted": "0 B"}

    ext_set = {e.lower() for e in extensions} if extensions else None
    total_bytes = 0
    count = 0
    for item in directory.iterdir():
        if not item.is_file() or item.name in PROTECTED_FILENAMES:
            continue
        if ext_set is not None and item.suffix.lower() not in ext_set:
            continue
        try:
            total_bytes += item.stat().st_size
            count += 1
        except OSError:
            continue

    return {"bytes": total_bytes, "count": count, "formatted": format_bytes(total_bytes)}


def get_storage_usage(
    videos_dir: Path = VIDEOS_DIR,
    processed_dir: Path = PROCESSED_VIDEOS_DIR,
    screenshots_dir: Path = SCREENSHOTS_DIR,
    models_dir: Path = MODELS_DIR,
    db_path: Path = HISTORY_DB_PATH,
) -> Dict[str, Dict]:
    """Return byte sizes and file counts across all managed and protected locations."""
    db_bytes = 0
    db_count = 0
    if db_path.exists() and db_path.is_file():
        try:
            db_bytes = db_path.stat().st_size
            db_count = 1
        except OSError:
            pass

    videos = _dir_usage(videos_dir, SUPPORTED_VIDEO_EXTENSIONS)
    processed = _dir_usage(processed_dir, SUPPORTED_VIDEO_EXTENSIONS)
    screenshots = _dir_usage(screenshots_dir, (".png", ".jpg", ".jpeg"))
    models = _dir_usage(models_dir, (".pt", ".onnx", ".engine"))
    database = {"bytes": db_bytes, "count": db_count, "formatted": format_bytes(db_bytes)}

    manageable_bytes = videos["bytes"] + processed["bytes"] + screenshots["bytes"]
    return {
        "videos": videos,
        "processed_videos": processed,
        "screenshots": screenshots,
        "database": database,
        "models": models,
        "manageable_total": {
            "bytes": manageable_bytes,
            "count": videos["count"] + processed["count"] + screenshots["count"],
            "formatted": format_bytes(manageable_bytes),
        },
    }


def list_managed_files(
    directory: Path,
    extensions: Iterable[str],
    base_dir: Path = BASE_DIR,
) -> List[Dict]:
    """Return sorted file metadata dicts (newest first) for the Storage Manager UI."""
    if not directory.exists():
        return []

    ext_set = {e.lower() for e in extensions}
    items: List[Dict] = []
    for p in directory.iterdir():
        if not p.is_file() or p.name in PROTECTED_FILENAMES:
            continue
        if p.suffix.lower() not in ext_set:
            continue
        try:
            stat = p.stat()
            rel = p.resolve().relative_to(base_dir.resolve()).as_posix()
        except (ValueError, OSError):
            continue
        items.append(
            {
                "name": p.name,
                "path": p,
                "relative_path": rel,
                "size_bytes": stat.st_size,
                "size_formatted": format_bytes(stat.st_size),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "mtime": stat.st_mtime,
            }
        )
    return sorted(items, key=lambda x: x["mtime"], reverse=True)


def cleanup_temp_uploads(
    videos_dir: Path = VIDEOS_DIR,
    exclude_paths: Optional[Iterable[Path | str]] = None,
    allowed_dirs: Sequence[Path] = ALLOWED_DELETION_DIRS,
    protected_dirs: Sequence[Path] = (MODELS_DIR,),
) -> Tuple[int, List[str]]:
    """
    Delete temporary uploaded original videos from `videos/`, skipping any
    file explicitly listed in `exclude_paths` (e.g., an active upload).
    """
    if not videos_dir.exists():
        return 0, []

    excluded = set()
    for ep in exclude_paths or ():
        if ep:
            try:
                excluded.add(Path(ep).resolve())
            except OSError:
                pass

    deleted = 0
    errors: List[str] = []
    for item in videos_dir.iterdir():
        if not item.is_file() or item.name in PROTECTED_FILENAMES:
            continue
        try:
            if item.resolve() in excluded:
                continue
        except OSError:
            continue
        ok, msg = safe_delete_file(item, allowed_dirs=allowed_dirs, protected_dirs=protected_dirs)
        if ok:
            deleted += 1
        else:
            errors.append(msg)

    return deleted, errors
