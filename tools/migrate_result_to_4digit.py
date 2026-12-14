"""One-time migration: dedupe by positive prompt, then renumber to 4 digits.

Usage:
    python tools/migrate_result_to_4digit.py --apply

The original result is copied to outputs/result.backup-<timestamp>.json before
anything is replaced. Removed duplicates are written to
outputs/result.dedupe_removed.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
RESULT = OUTPUTS / "result.json"


def normalized_prompt(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def normalize_suffix(name: str) -> str:
    suffix = re.sub(r"^\d{3,4}_", "", name or "")
    suffix = re.sub(r"[^a-z0-9_]+", "_", suffix.lower()).strip("_")
    return suffix or "scene"


def atomic_write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, default=RESULT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    result_path = args.result
    if not result_path.exists():
        raise SystemExit(f"Missing result file: {result_path}")

    scenes = json.loads(result_path.read_text(encoding="utf-8-sig"))
    if not isinstance(scenes, list):
        raise SystemExit("result.json must contain a JSON array")

    kept: list[dict] = []
    removed: list[dict] = []
    seen: dict[str, dict] = {}

    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            removed.append({"index": index, "reason": "not-an-object"})
            continue
        prompt = scene.get("prompt") or ""
        key = normalized_prompt(prompt)
        if key and key in seen:
            removed.append(
                {
                    "index": index,
                    "name": scene.get("name"),
                    "duplicate_of": seen[key].get("name"),
                    "prompt_key": key,
                    "reason": "duplicate-positive-prompt",
                }
            )
            continue
        if key:
            seen[key] = scene
        kept.append(scene)

    for new_number, scene in enumerate(kept, 1):
        scene["name"] = f"{new_number:04d}_{normalize_suffix(str(scene.get('name') or ''))}"

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    backup = result_path.with_name(f"{result_path.stem}.backup-{timestamp}.json")
    removed_path = result_path.with_name("result.dedupe_removed.json")

    print(f"source: {result_path}")
    print(f"before: {len(scenes)}")
    print(f"after:  {len(kept)}")
    print(f"removed duplicates: {len(removed)}")
    print(f"backup: {backup}")
    print(f"first: {kept[0]['name'] if kept else '-'}")
    print(f"last:  {kept[-1]['name'] if kept else '-'}")

    if not args.apply:
        print("dry run: pass --apply to write files")
        return 0

    shutil.copy2(result_path, backup)
    atomic_write(result_path, kept)
    atomic_write(removed_path, removed)
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
