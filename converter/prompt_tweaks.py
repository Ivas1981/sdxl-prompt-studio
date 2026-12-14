"""Prompt experiments: flags read at runtime, each one reversible.

`config/prompt_tweaks.json` holds the flags; every default keeps the current
behaviour, so reverting an experiment means restoring its default value.
"""
import json
from pathlib import Path
from typing import Any, Optional

TWEAKS_PATH = Path(__file__).resolve().parent.parent / "config" / "prompt_tweaks.json"

DEFAULTS: dict[str, Any] = {
    "temperature": None,
    "repeat_penalty": None,
    "overlay_position": "start",
    "profile_contract_line": True,
    "layer_template": False,
    "self_check_line": False,
    "static_dynamic_split": False,
}


_LOAD_CACHE: dict = {"sig": None, "data": None}


def _load() -> dict:
    """Read prompt_tweaks.json, cached by (mtime_ns, size).

    `get()` runs several times per scene; without the cache that is several
    disk reads per scene. A write bumps the mtime, so edits apply immediately.
    """
    sig = None
    try:
        stat = TWEAKS_PATH.stat()
        sig = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        sig = None

    if sig is not None and _LOAD_CACHE["sig"] == sig and _LOAD_CACHE["data"] is not None:
        return _LOAD_CACHE["data"]

    try:
        data = json.loads(TWEAKS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    data = data if isinstance(data, dict) else {}

    _LOAD_CACHE["sig"] = sig
    _LOAD_CACHE["data"] = data
    return data


def get(key: str, default: Any = None) -> Any:
    value = _load().get(key, DEFAULTS.get(key, default))
    if value is None and key in DEFAULTS:
        return DEFAULTS[key]
    return default if value is None and key not in DEFAULTS else value


def snapshot() -> dict:
    """Effective settings, for attribution in the eval report."""
    loaded = _load()
    return {key: loaded.get(key, fallback) for key, fallback in DEFAULTS.items()}


def float_setting(key: str, default: Optional[float] = None) -> Optional[float]:
    """Numeric flag, or None when unset."""
    value = get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def reset() -> dict:
    """Restore the defaults (rollback of every experiment)."""
    TWEAKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TWEAKS_PATH.write_text(
        json.dumps(DEFAULTS, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return snapshot()
