"""Tiny process-wide busy gate shared by the UI tabs and the LLM client.

The Streamlit session is single-user, but four features can run an LLM job at
the same time (converter/generator worker, editor reprocess thread, chat
stream). Previously nothing stopped two jobs from running in parallel, and one
tab's model load/unload could evict the model another job was using. This module
tracks which owner is active and which model it runs, so:

* a second start is rejected instead of racing the active run;
* `unload_all_models` / `ensure_model_loaded` never evict a model that an
  active run is using.

It is intentionally minimal: full per-session isolation is a separate task.
"""

import threading
from typing import Optional

_lock = threading.Lock()
_active: dict[str, dict] = {}


def acquire(owner: str, label: str = "", model: str = "") -> bool:
    """Claim the gate for `owner`. Returns False when another owner is active."""
    with _lock:
        if _active and owner not in _active:
            return False
        _active[owner] = {"label": label or owner, "model": model or ""}
        return True


def release(owner: str) -> None:
    """Release the gate for `owner` (no-op when it was not held)."""
    with _lock:
        _active.pop(owner, None)


def is_busy(owner: Optional[str] = None) -> bool:
    """True when any job is active, or when a *different* owner holds the gate."""
    with _lock:
        if owner is None:
            return bool(_active)
        return any(key != owner for key in _active)


def active_owner() -> Optional[str]:
    with _lock:
        return next(iter(_active), None)


def active_label() -> str:
    with _lock:
        return next((entry.get("label", key) for key, entry in _active.items()), "")


def active_models() -> set[str]:
    """Models currently used by active jobs."""
    with _lock:
        return {entry.get("model", "") for entry in _active.values() if entry.get("model")}


def describe() -> str:
    label = active_label()
    return f"выполняется: {label}" if label else ""


def reset() -> None:
    """Clear all owners. For tests and process-wide recovery only."""
    with _lock:
        _active.clear()
