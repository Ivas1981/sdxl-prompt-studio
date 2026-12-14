"""Versioned history of edited system prompts and rules snapshots."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1
HISTORY_PATH = Path("outputs/prompt_history.json")
MAX_HISTORY = 50


def _load(path: Path) -> dict:
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    data.setdefault("schema_version", SCHEMA_VERSION)
    return data


def list_snapshots(
    kind: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> list[dict]:
    """Return history entries, newest first, optionally filtered by kind."""
    file_path = Path(path) if path is not None else HISTORY_PATH
    entries = list(_load(file_path)["entries"])
    if kind is not None:
        entries = [entry for entry in entries if entry.get("kind") == kind]
    return list(reversed(entries))


def record_snapshot(
    kind: str,
    text: str,
    *,
    metadata: Optional[dict] = None,
    path: Optional[str | Path] = None,
    max_entries: int = MAX_HISTORY,
) -> Optional[dict]:
    """Record a prompt text snapshot; identical consecutive snapshots are skipped."""
    from .writer import _atomic_write_text

    file_path = Path(path) if path is not None else HISTORY_PATH
    data = _load(file_path)
    digest = hashlib.sha256((text or "").encode("utf-8")).hexdigest()
    entries = data["entries"]
    if entries and entries[-1].get("kind") == kind and entries[-1].get("sha256") == digest:
        return None
    entry = {
        "id": f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{digest[:8]}",
        "kind": kind,
        "sha256": digest,
        "chars": len(text or ""),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metadata": metadata or {},
        "text": text or "",
    }
    entries.append(entry)
    data["entries"] = entries[-max_entries:]
    _atomic_write_text(
        file_path,
        json.dumps(data, indent=2, ensure_ascii=False),
    )
    return entry
