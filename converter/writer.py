import contextlib
import hashlib
import json
import os
import re
import tempfile
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from .schema import InputScene, OutputScene, scene_to_dict

OUTPUTS_DIR = Path("outputs")
PROGRESS_FILE = ".progress.json"
LEGACY_PROGRESS_FILE = "progress.json"
# Completed runs beyond this count are pruned from .progress.json.
MAX_DONE_PROGRESS_RECORDS = 20


class OutputCorruptionError(RuntimeError):
    """Raised when an output file exists but cannot be parsed as a scene list."""


def _safe_stem(name: str) -> str:
    """A file stem that cannot escape OUTPUTS_DIR.

    Case-insensitive on the extension ('Result.JSON' must not become
    'Result.JSON.json') and strips the trailing extension only, unlike the
    old `str.replace('.json', '')` that also mangled interior matches.
    """
    path = Path(str(name).strip())
    if path.is_absolute() or ".." in path.parts:
        path = Path(path.name)
    stem = path.stem if path.suffix.lower() == ".json" else path.name
    return stem or "output"


def get_output_path(base_name: str) -> Path:
    return OUTPUTS_DIR / f"{_safe_stem(base_name)}.json"


def get_output_filename(base_name: str) -> str:
    return str(get_output_path(base_name))


def max_scene_number(names: list[str]) -> int:
    numbers = []
    for name in names:
        match = re.match(r"^(\d{3,4})_", name or "")
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers) if numbers else 0


def calculate_input_hash(scenes: list[InputScene]) -> str:
    payload = [
        {
            "name": s.name,
            "prompt": s.prompt,
            "negative_prompt": s.negative_prompt,
        }
        for s in scenes
    ]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(encoded.encode("utf-8")).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    """Write complete JSON through a sibling temp file, then replace atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _read_output(path: Path, strict: bool = False) -> list:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, list):
            return data
        if strict:
            raise OutputCorruptionError(f"{path} does not contain a JSON array")
        return []
    except OutputCorruptionError:
        raise
    except Exception as exc:
        if strict:
            raise OutputCorruptionError(f"{path} is not valid JSON: {exc}") from exc
        return []


def read_output(path: str | Path, strict: bool = False) -> list:
    """Public wrapper around the tolerant/strict output reader."""
    return _read_output(Path(path), strict=strict)


def _progress_path() -> Path:
    return OUTPUTS_DIR / PROGRESS_FILE


def _legacy_progress_path() -> Path:
    return OUTPUTS_DIR / LEGACY_PROGRESS_FILE


def _read_progress_document() -> dict:
    path = _progress_path()
    if not path.exists():
        return {"version": 2, "runs": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        logger.warning(f"Progress file {path} is unreadable: {exc}")
        return {"version": 2, "runs": {}}
    if isinstance(data, dict) and isinstance(data.get("runs"), dict):
        return data
    return {"version": 2, "runs": {}}


def _run_key(input_hash: str, output_name: Optional[str]) -> str:
    return f"{input_hash}:{_safe_stem(output_name or '')}"


def _legacy_record(input_hash: str) -> Optional[dict]:
    path = _legacy_progress_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if isinstance(data, dict) and data.get("input_hash") == input_hash:
        return data
    return None


def save_progress(
    input_hash: str,
    processed: list[int],
    done: bool,
    output_name: str,
    force: bool = False,
) -> None:
    """Persist progress for one (input, output) pair atomically.

    The old implementation used a single global record, so starting another
    input or writing the same input into a different output silently broke
    resume. Runs are now stored by hash + output stem.

    Completed runs are pruned to the newest MAX_DONE_PROGRESS_RECORDS: the
    file otherwise grows unboundedly (a record keeps the full processed-index
    list, which for a 300-scene run is a few KB per write).

    Intermediate writes are throttled to every PROGRESS_WRITE_EVERY scenes
    (small runs always write) to avoid O(n^2) I/O. A crash then redoes at most
    a few scenes (progress is a resume hint, not the source of truth), while
    done=True always flushes.
    """
    doc = _read_progress_document()
    runs = doc.setdefault("runs", {})
    key = _run_key(input_hash, output_name)
    processed_clean = sorted({i for i in processed if isinstance(i, int)})
    runs[key] = {
        "input_hash": input_hash,
        "output_name": output_name,
        "output_stem": _safe_stem(output_name),
        "processed": processed_clean,
        "done": bool(done),
        "timestamp": datetime.now().isoformat(),
    }

    done_keys = [
        k for k, r in runs.items()
        if isinstance(r, dict) and r.get("done") and k != key
    ]
    if len(done_keys) > MAX_DONE_PROGRESS_RECORDS:
        done_keys.sort(key=lambda k: runs[k].get("timestamp", ""))
        for stale_key in done_keys[:-MAX_DONE_PROGRESS_RECORDS]:
            runs.pop(stale_key, None)

    if not (
        force
        or done
        or len(processed_clean) < 10
        or len(processed_clean) % _PROGRESS_WRITE_EVERY == 0
    ):
        return

    _atomic_write_text(
        _progress_path(),
        json.dumps(doc, indent=2, ensure_ascii=False),
    )


def load_progress(input_hash: str, output_name: Optional[str] = None) -> Optional[dict]:
    """Return the progress record for this input (and output, when given)."""
    doc = _read_progress_document()
    runs = doc.get("runs") or {}

    if output_name is not None:
        key = _run_key(input_hash, output_name)
        record = runs.get(key)
        if isinstance(record, dict) and record.get("input_hash") == input_hash:
            return record
        # Backward compatibility: an old global record for the same output.
        legacy = _legacy_record(input_hash)
        if legacy and _safe_stem(legacy.get("output_name", "")) == _safe_stem(output_name):
            return legacy
        return None

    matches = [
        record
        for record in runs.values()
        if isinstance(record, dict) and record.get("input_hash") == input_hash
    ]
    if matches:
        return max(matches, key=lambda r: r.get("timestamp", ""))
    return _legacy_record(input_hash)


def resume_index_from_progress(
    scenes: list[InputScene], output_name: Optional[str] = None
) -> int:
    """First scene index not covered by an incomplete progress record.

    0 means "start from the beginning". Uses the first gap rather than
    max(processed)+1 so a sparse processed list cannot skip a scene.
    """
    progress = load_progress(calculate_input_hash(scenes), output_name=output_name)
    if not progress or progress.get("done"):
        return 0

    processed = [
        i for i in (progress.get("processed") or []) if isinstance(i, int) and i >= 0
    ]
    if not processed:
        return 0

    processed_set = set(processed)
    for index in range(len(scenes)):
        if index not in processed_set:
            return index
    return len(scenes)


def reset_output(output_name: str) -> str:
    """Create or truncate an output file atomically. Returns its path."""
    path = get_output_path(output_name)
    _atomic_write_text(path, json.dumps([], indent=2, ensure_ascii=False))
    return str(path)


def write_output(
    scenes: list[OutputScene] | list[dict],
    output_name: str,
    collision_suffix: bool = True,
    append: bool = False,
) -> str:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    base_path = get_output_path(output_name)
    if base_path.exists() and collision_suffix:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_path = OUTPUTS_DIR / f"{_safe_stem(output_name)}_{timestamp}.json"

    data = _read_output(base_path, strict=append) if append else []
    for scene in scenes:
        data.append(scene_to_dict(scene))

    _atomic_write_text(
        base_path,
        json.dumps(data, indent=2, ensure_ascii=False),
    )
    return str(base_path)


_APPEND_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_APPEND_CACHE_MAX = 16
_PROGRESS_WRITE_EVERY = 10


def _cache_put(key: str, value: tuple) -> None:
    _APPEND_CACHE[key] = value
    _APPEND_CACHE.move_to_end(key)
    while len(_APPEND_CACHE) > _APPEND_CACHE_MAX:
        _APPEND_CACHE.popitem(last=False)


def append_scene_to_output(scene: OutputScene | dict, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    key = str(path.resolve())
    signature = (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
    cached = _APPEND_CACHE.get(key)

    if cached is not None and cached[0] == signature:
        data = list(cached[1])
    else:
        data = _read_output(path, strict=True)

    data.append(scene_to_dict(scene))
    _atomic_write_text(
        path,
        json.dumps(data, indent=2, ensure_ascii=False),
    )

    _cache_put(key, ((path.stat().st_mtime_ns, path.stat().st_size), data))
