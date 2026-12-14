import json
from pathlib import Path
from typing import Iterator, Optional
import traceback

from .schema import InputScene, OutputScene


def _read_text(path: Path) -> str:
    """utf-8-sig first, cp1251 fallback for Windows-exported text files."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1251", errors="replace")


def load_json_file(file_path: str) -> list[InputScene]:
    with open(file_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    # A single scene object is a valid input, same as in the UI loader.
    if isinstance(data, dict):
        data = [data]

    scenes = []
    for idx, item in enumerate(data):
        try:
            if "prompt" in item:
                scene = InputScene(
                    name=item.get("name", f"scene_{idx:03d}"),
                    prompt=item.get("prompt", ""),
                    negative_prompt=item.get("negative_prompt", "")
                )
            elif "positive" in item:
                scene = InputScene(
                    name=item.get("name", f"scene_{idx:03d}"),
                    prompt=item.get("positive", ""),
                    negative_prompt=item.get("negative", "")
                )
            else:
                continue
            scenes.append(scene)
        except Exception:
            raise ValueError(f"Element #{idx + 1}: Invalid structure - {traceback.format_exc()}")
    
    return scenes


def load_txt_files(dir_path: str) -> list[InputScene]:
    path = Path(dir_path)
    # A single .txt file is also accepted; a directory globs its *.txt.
    txt_files = [path] if path.is_file() else sorted(path.glob("*.txt"))

    scenes = []
    for txt_file in txt_files:
        if not txt_file.is_file():
            continue
        content = _read_text(txt_file).strip()
        if not content:
            continue

        name = txt_file.stem
        scenes.append(InputScene(
            name=name,
            prompt=content,
            negative_prompt=""
        ))

    return scenes
