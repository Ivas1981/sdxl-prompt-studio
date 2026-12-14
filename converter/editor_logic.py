import hashlib
import re
from typing import Optional
from .schema import OutputScene, InputScene, ViolationType, RuleViolations
from .rules import LIMITS, NAME_PATTERN, verify_scene
from .preprocessing import (
    ensure_placeholder_start,
    fold_emphasis_weights,
    remove_lora_tags,
    sanitize_negative,
    sanitize_positive,
)

MAX_UNDO = 50
_CHECK_CACHE: dict[str, list[RuleViolations]] = {}
_CHECK_CACHE_MAX = 4


def check_file(scenes: list[OutputScene]) -> list[RuleViolations]:
    """Validate editor scenes with the same rules the pipeline runs.

    Delegating to `rules.verify_scene` keeps the editor and the converter in
    agreement: the editor must not pass a scene the converter would reject.
    Results are cached by content: re-rendering a 1000-scene editor must not
    re-verify every scene on every keystroke.
    """
    signature = hashlib.md5(
        repr([(s.name, s.positive, s.negative) for s in scenes]).encode("utf-8")
    ).hexdigest()
    cached = _CHECK_CACHE.get(signature)
    if cached is not None:
        return cached

    result = [
        verify_scene(
            {"name": scene.name, "positive": scene.positive, "negative": scene.negative},
            positive=scene.positive,
            negative=scene.negative,
        )
        for scene in scenes
    ]
    _CHECK_CACHE[signature] = result
    while len(_CHECK_CACHE) > _CHECK_CACHE_MAX:
        _CHECK_CACHE.pop(next(iter(_CHECK_CACHE)))
    return result


def apply_safe_fixes(scene: OutputScene) -> OutputScene:
    positive = scene.positive
    negative = scene.negative
    name = scene.name
    
    positive = ensure_placeholder_start(positive)
    positive = fold_emphasis_weights(positive)

    positive, lora_count = remove_lora_tags(positive)
    positive, _ = sanitize_positive(positive)
    negative, _ = sanitize_negative(negative)
    
    if scene._source is None:
        scene._source = {"index": 0, "original_name": name, "dropped_lora_count": 0}
    scene._source["dropped_lora_count"] = scene._source.get("dropped_lora_count", 0) + lora_count
    
    return OutputScene(
        name=name,
        positive=positive.strip(),
        negative=negative.strip(),
        _source=scene._source,
        failed_checks=scene.failed_checks
    )


def build_diff(scene: OutputScene, new_scene: OutputScene) -> dict:
    return {
        "name": {"old": scene.name, "new": new_scene.name, "changed": scene.name != new_scene.name},
        "positive": {"old": scene.positive, "new": new_scene.positive, "changed": scene.positive != new_scene.positive},
        "negative": {"old": scene.negative, "new": new_scene.negative, "changed": scene.negative != new_scene.negative}
    }


def accept_pending(scenes: list[OutputScene], pending: list[dict]) -> list[OutputScene]:
    result = []
    pending_idx = {p["index"]: p for p in pending}
    
    for idx, scene in enumerate(scenes):
        if idx in pending_idx:
            p = pending_idx[idx]
            result.append(OutputScene(
                name=p["new_name"],
                positive=p["new_positive"],
                negative=p["new_negative"]
            ))
        else:
            result.append(scene)
    
    return result


def renumber_scenes(scenes: list[OutputScene]) -> list[OutputScene]:
    from .preprocessing import normalize_name

    result = []
    for idx, scene in enumerate(scenes):
        raw = scene.name or "scene"
        raw = re.sub(r"^\d{3,4}_", "", raw)
        theme = normalize_name(raw)
        words = [word for word in theme.split("_") if word][:5]
        if not words:
            words = ["scene"]
        new_name = f"{idx + 1:04d}_" + "_".join(words)
        if not NAME_PATTERN.match(new_name):
            new_name = f"{idx + 1:04d}_scene"

        result.append(OutputScene(
            name=new_name,
            positive=scene.positive,
            negative=scene.negative,
            _source=scene._source,
            failed_checks=scene.failed_checks
        ))
    
    return result


def export_subset(scenes: list[OutputScene], output_path: str, format_type: str = "json") -> str:
    import json
    
    if format_type == "txt":
        lines = []
        for scene in scenes:
            lines.append(scene.positive)
            lines.append("")
            lines.append(f"NEGATIVE: {scene.negative}")
            lines.append("")
        content = "\n".join(lines)
    else:
        from .schema import scene_to_dict
        content = json.dumps([scene_to_dict(s) for s in scenes], indent=2, ensure_ascii=False)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    
    return output_path


def to_raw_json(scenes: list[OutputScene]) -> str:
    import json
    from .schema import scene_to_dict
    return json.dumps([scene_to_dict(s) for s in scenes], indent=2, ensure_ascii=False)