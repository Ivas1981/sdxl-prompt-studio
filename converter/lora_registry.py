"""LoRA / trigger-word registry.

Keeps a small JSON library of LoRA files, their trigger words and weights so
triggers can be re-inserted into prompts on demand. Existing prompts keep
stripping `<lora:...>` tags; this registry is opt-in.
"""

import json
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1
REGISTRY_PATH = Path("config/lora_registry.json")


def _default() -> dict:
    return {"schema_version": SCHEMA_VERSION, "loras": []}


def load_registry(path: Optional[str | Path] = None) -> dict:
    file_path = Path(path) if path is not None else REGISTRY_PATH
    if not file_path.exists():
        return _default()
    try:
        data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return _default()
    if not isinstance(data, dict):
        return _default()
    data.setdefault("schema_version", SCHEMA_VERSION)
    if not isinstance(data.get("loras"), list):
        data["loras"] = []
    return data


def save_registry(registry: dict, path: Optional[str | Path] = None) -> Path:
    file_path = Path(path) if path is not None else REGISTRY_PATH
    from .writer import _atomic_write_text

    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "loras": registry.get("loras", []),
    }
    _atomic_write_text(file_path, json.dumps(payload, indent=2, ensure_ascii=False))
    return file_path


def add_lora(
    name: str,
    triggers: Optional[list[str]] = None,
    *,
    path: str = "",
    weight: float = 0.8,
    notes: str = "",
    registry_path: Optional[str | Path] = None,
) -> dict:
    """Add or update a LoRA entry by name."""
    registry = load_registry(registry_path)
    entry = {
        "name": name,
        "path": path,
        "triggers": [t.strip() for t in (triggers or []) if t and t.strip()],
        "weight": float(weight),
        "notes": notes,
    }
    loras = [item for item in registry["loras"] if item.get("name") != name]
    loras.append(entry)
    registry["loras"] = loras
    save_registry(registry, registry_path)
    return entry


def remove_lora(name: str, registry_path: Optional[str | Path] = None) -> bool:
    registry = load_registry(registry_path)
    before = len(registry["loras"])
    registry["loras"] = [item for item in registry["loras"] if item.get("name") != name]
    if len(registry["loras"]) == before:
        return False
    save_registry(registry, registry_path)
    return True


def get_lora(name: str, registry_path: Optional[str | Path] = None) -> Optional[dict]:
    for item in load_registry(registry_path)["loras"]:
        if item.get("name") == name:
            return item
    return None


def apply_triggers(positive: str, triggers: list[str]) -> str:
    """Append missing trigger words to a positive prompt (no duplicates)."""
    text = positive or ""
    low = text.lower()
    missing = [t.strip() for t in triggers if t and t.strip() and t.strip().lower() not in low]
    if not missing:
        return text
    return f"{text.rstrip(', ')}, {', '.join(missing)}"
