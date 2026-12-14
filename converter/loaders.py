import json
from pathlib import Path
import traceback

from .schema import InputScene


def decode_text_bytes(raw: bytes) -> str:
    """Decode bytes the same way for uploads and files: UTF-8 (with optional
    BOM) first, cp1251 fallback for Windows-exported text."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1251", errors="replace")


def read_text_file(path) -> str:
    """Read a text file with BOM tolerance and cp1251 fallback."""
    return decode_text_bytes(Path(path).read_bytes())


def decode_json_bytes(raw: bytes):
    """Parse JSON from raw bytes, tolerating a UTF-8 BOM."""
    return json.loads(decode_text_bytes(raw))


def _read_text(path: Path) -> str:
    """utf-8-sig first, cp1251 fallback for Windows-exported text files."""
    return read_text_file(path)


def load_json_file(file_path: str) -> list[InputScene]:
    data = decode_json_bytes(Path(file_path).read_bytes())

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
