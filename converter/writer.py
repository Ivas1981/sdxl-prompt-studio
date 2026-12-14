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
        match = re.match(r"^(\d+)_", name or "")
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


JOURNAL_COMPACT_EVERY = 20
META_SCHEMA_VERSION = 1


def _journal_path(path: Path) -> Path:
    return path.with_name(path.name + ".journal.jsonl")


def _meta_path(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def _read_base(path: Path, strict: bool = False) -> list:
    """Read only the compacted JSON base file (without the journal)."""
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


def _read_journal(path: Path, strict: bool = False) -> list:
    journal = _journal_path(path)
    if not journal.exists():
        return []
    try:
        if path.exists() and path.stat().st_mtime_ns > journal.stat().st_mtime_ns:
            # The base was replaced/edited after the journal was written
            # (e.g. manual edit or write_output); stale entries are ignored.
            return []
        raw = journal.read_text(encoding="utf-8")
    except OSError:
        return []
    entries: list = []
    lines = [line for line in raw.splitlines() if line.strip()]
    for i, line in enumerate(lines):
        try:
            obj = json.loads(line)
        except Exception as exc:
            is_last_partial = i == len(lines) - 1 and not raw.endswith("\n")
            if is_last_partial:
                break
            if strict:
                raise OutputCorruptionError(
                    f"{journal} has an invalid JSONL line: {exc}"
                ) from exc
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def _read_output(path: Path, strict: bool = False) -> list:
    if not path.exists():
        return []
    base = _read_base(path, strict=strict)
    return base + _read_journal(path, strict=strict)


def read_output(path: str | Path, strict: bool = False) -> list:
    """Public wrapper around the tolerant/strict output reader."""
    return _read_output(Path(path), strict=strict)


def _meta_entry(scene: OutputScene | dict) -> dict:
    if isinstance(scene, OutputScene):
        name = scene.name
        source = scene._source
        failed = bool(scene.failed_checks)
    elif isinstance(scene, dict):
        name = scene.get("name", "")
        source = scene.get("_source") or scene.get("source")
        failed = bool(scene.get("failed_checks", False))
    else:
        name, source, failed = "", None, False
    return {
        "name": name,
        "_source": source if isinstance(source, dict) else {},
        "failed_checks": failed,
    }


def _write_meta(path: Path, entries: list[dict]) -> None:
    payload = {
        "schema_version": META_SCHEMA_VERSION,
        "output": path.name,
        "count": len(entries),
        "scenes": entries,
    }
    _atomic_write_text(
        _meta_path(path),
        json.dumps(payload, indent=2, ensure_ascii=False),
    )


def read_scene_meta(path: str | Path) -> dict:
    """Read the sidecar that preserves `_source`/`failed_checks` across restarts."""
    meta = _meta_path(Path(path))
    if not meta.exists():
        return {}
    try:
        data = json.loads(meta.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(data, dict):
        data.setdefault("schema_version", 0)
        data.setdefault("scenes", [])
        return data
    return {}


def _append_meta(path: Path, scene: OutputScene | dict) -> None:
    if not (
        (isinstance(scene, OutputScene) and (scene._source or scene.failed_checks))
        or (isinstance(scene, dict) and (scene.get("_source") or scene.get("failed_checks")))
    ):
        return
    data = read_scene_meta(path)
    entries = list(data.get("scenes") or [])
    entries.append(_meta_entry(scene))
    _write_meta(path, entries)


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
    _journal_path(path).unlink(missing_ok=True)
    _meta_path(path).unlink(missing_ok=True)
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
    _journal_path(base_path).unlink(missing_ok=True)
    entries = list(read_scene_meta(base_path).get("scenes") or []) if append else []
    entries.extend(_meta_entry(scene) for scene in scenes)
    _write_meta(base_path, entries)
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
    """Append one scene using a JSONL journal plus periodic compaction.

    Rewriting the whole JSON file per scene was O(n^2) I/O (and re-serialized
    every prior prompt). Now the base JSON is compacted only at creation and
    every JOURNAL_COMPACT_EVERY appended lines; readers merge the journal.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = _journal_path(path)
    key = str(path.resolve())

    if not path.exists():
        # Fresh (or externally deleted) output: a stale journal from the old
        # file must not be merged into the new one.
        journal.unlink(missing_ok=True)
        data = [scene_to_dict(scene)]
        _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False))
        _cache_put(key, ((path.stat().st_mtime_ns, path.stat().st_size), data))
        _append_meta(path, scene)
        return

    # Validate the base first: corrupted JSON must never be silently replaced.
    base = _read_base(path, strict=True)
    if journal.exists():
        try:
            if path.stat().st_mtime_ns > journal.stat().st_mtime_ns:
                journal.unlink(missing_ok=True)
        except OSError:
            pass

    line = json.dumps(scene_to_dict(scene), ensure_ascii=False) + "\n"
    with open(journal, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())

    try:
        lines = [
            line for line in journal.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError:
        lines = []
    if len(lines) >= JOURNAL_COMPACT_EVERY:
        full = list(base)
        for raw_line in lines:
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                full.append(obj)
        _atomic_write_text(path, json.dumps(full, indent=2, ensure_ascii=False))
        journal.unlink(missing_ok=True)
        data = full
    else:
        data = list(base)
    _cache_put(key, ((path.stat().st_mtime_ns, path.stat().st_size), data))
    _append_meta(path, scene)
