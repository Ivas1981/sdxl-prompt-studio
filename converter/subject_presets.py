"""Versioned library of subject presets (the concrete text for `{prompt}`)."""

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1
SUBJECT_PRESETS_PATH = Path("config/subject_presets.json")

DEFAULT_PRESETS = {
    "schema_version": SCHEMA_VERSION,
    "revision": 1,
    "updated_at": "",
    "presets": [
        {
            "id": "woman_generic",
            "name": "Woman (generic)",
            "subject": "a woman",
            "tags": ["generic"],
        },
        {
            "id": "woman_athletic",
            "name": "Athletic woman",
            "subject": "an athletic woman",
            "tags": ["fitness"],
        },
        {
            "id": "woman_business",
            "name": "Businesswoman",
            "subject": "a businesswoman in a tailored suit",
            "tags": ["office"],
        },
        {
            "id": "man_generic",
            "name": "Man (generic)",
            "subject": "a man",
            "tags": ["generic"],
        },
    ],
    "history": [],
}


def load_presets(path: Optional[str | Path] = None) -> dict:
    file_path = Path(path) if path is not None else SUBJECT_PRESETS_PATH
    if not file_path.exists():
        return copy.deepcopy(DEFAULT_PRESETS)
    try:
        data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return copy.deepcopy(DEFAULT_PRESETS)
    if not isinstance(data, dict) or not isinstance(data.get("presets"), list):
        return copy.deepcopy(DEFAULT_PRESETS)
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("revision", 1)
    data.setdefault("updated_at", "")
    data.setdefault("history", [])
    return data


def save_presets(data: dict, path: Optional[str | Path] = None, keep_history: int = 20) -> dict:
    """Atomically save presets, bumping revision and storing the previous list."""
    from .writer import _atomic_write_text

    file_path = Path(path) if path is not None else SUBJECT_PRESETS_PATH
    file_path.parent.mkdir(parents=True, exist_ok=True)
    previous = load_presets(file_path) if file_path.exists() else None
    revision = int((previous or {}).get("revision", 0)) + 1
    history = list((previous or {}).get("history") or [])
    if previous and previous.get("presets") is not None:
        history.append(
            {
                "revision": previous.get("revision", 1),
                "updated_at": previous.get("updated_at", ""),
                "presets": previous.get("presets", []),
            }
        )
    history = history[-keep_history:]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "revision": revision,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "presets": list(data.get("presets") or []),
        "history": history,
    }
    _atomic_write_text(file_path, json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def get_preset(preset_id: str, path: Optional[str | Path] = None) -> Optional[dict]:
    for preset in load_presets(path)["presets"]:
        if preset.get("id") == preset_id:
            return preset
    return None


def add_preset(
    preset_id: str,
    name: str,
    subject: str,
    tags: Optional[list[str]] = None,
    path: Optional[str | Path] = None,
) -> dict:
    data = load_presets(path)
    entry = {
        "id": preset_id,
        "name": name,
        "subject": subject,
        "tags": list(tags or []),
    }
    presets = [p for p in data["presets"] if p.get("id") != preset_id]
    presets.append(entry)
    data["presets"] = presets
    save_presets(data, path)
    return entry


def remove_preset(preset_id: str, path: Optional[str | Path] = None) -> bool:
    data = load_presets(path)
    before = len(data["presets"])
    data["presets"] = [p for p in data["presets"] if p.get("id") != preset_id]
    if len(data["presets"]) == before:
        return False
    save_presets(data, path)
    return True
