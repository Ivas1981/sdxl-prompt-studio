import hashlib
import re
from collections import OrderedDict
from pathlib import Path
from .schema import OutputScene, RuleViolations
from .rules import NAME_PATTERN, verify_scene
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
_SCENE_CACHE: "OrderedDict[tuple, RuleViolations]" = OrderedDict()
_SCENE_CACHE_MAX = 4096


def clear_check_cache() -> None:
    _CHECK_CACHE.clear()
    _SCENE_CACHE.clear()


def _rules_version() -> tuple:
    """Signature of every rules input that can change verify_scene output."""
    from . import rules as rules_module

    def _pattern_list(name: str) -> tuple:
        value = getattr(rules_module, name, ())
        return tuple(
            p.pattern if hasattr(p, "pattern") else str(p) for p in value
        )

    return (
        tuple(sorted(rules_module.BANNED_WORDS)),
        tuple(sorted(rules_module.BANNED_ABSTRACTIONS)),
        tuple(rules_module.BASE_NEGATIVE),
        tuple(sorted(rules_module.LIMITS.items())),
        tuple(sorted(rules_module.QUALITY_FILLER)),
        rules_module.LAYER_CHECK_MODE,
        _pattern_list("EYE_CONTACT_PATTERNS"),
        _pattern_list("SPATIAL_PATTERNS"),
        _pattern_list("SHOT_PATTERNS"),
        _pattern_list("STYLE_PATTERNS"),
        _pattern_list("ENVIRONMENT_PATTERNS"),
        _pattern_list("LIGHT_PATTERNS"),
        rules_module.NAME_PATTERN.pattern,
    )


def check_file(scenes: list[OutputScene]) -> list[RuleViolations]:
    """Validate editor scenes with the same rules the pipeline runs.

    Delegating to `rules.verify_scene` keeps the editor and the converter in
    agreement: the editor must not pass a scene the converter would reject.
    Two cache layers: the whole file by content, and each scene by
    `(name, positive, negative, rules version)` so editing one scene only
    re-verifies that scene.
    """
    signature = hashlib.md5(
        repr([(s.name, s.positive, s.negative) for s in scenes]).encode("utf-8")
    ).hexdigest()
    cached = _CHECK_CACHE.get(signature)
    if cached is not None:
        return cached

    version = _rules_version()
    result: list[RuleViolations] = []
    for scene in scenes:
        key = (scene.name, scene.positive, scene.negative, version)
        entry = _SCENE_CACHE.get(key)
        if entry is None:
            entry = verify_scene(
                {"name": scene.name, "positive": scene.positive, "negative": scene.negative},
                positive=scene.positive,
                negative=scene.negative,
            )
            _SCENE_CACHE[key] = entry
            _SCENE_CACHE.move_to_end(key)
            while len(_SCENE_CACHE) > _SCENE_CACHE_MAX:
                _SCENE_CACHE.popitem(last=False)
        else:
            _SCENE_CACHE.move_to_end(key)
        result.append(entry)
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


def dry_run_scenes(scenes: list[OutputScene]) -> list[dict]:
    """Validate scenes without any LLM call (deterministic rule checks)."""
    from .rules import build_violations_message, verify_scene

    rows: list[dict] = []
    for index, scene in enumerate(scenes):
        violations = verify_scene(
            {"name": scene.name, "positive": scene.positive, "negative": scene.negative},
            positive=scene.positive,
            negative=scene.negative,
        )
        rows.append(
            {
                "index": index,
                "name": scene.name,
                "blocking": [v.value for v in violations.violations],
                "soft": [v.value for v in violations.soft_violations],
                "message": build_violations_message(violations, include_soft=True),
            }
        )
    return rows


def renumber_scenes(scenes: list[OutputScene]) -> list[OutputScene]:
    from .preprocessing import normalize_name

    result = []
    for idx, scene in enumerate(scenes):
        raw = scene.name or "scene"
        raw = re.sub(r"^\d+_", "", raw)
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
            lines.append(f"NAME: {scene.name}")
            lines.append(scene.positive)
            lines.append("")
            lines.append(f"NEGATIVE: {scene.negative}")
            lines.append("")
        content = "\n".join(lines)
    elif format_type == "csv":
        import csv
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["name", "positive", "negative"])
        for scene in scenes:
            writer.writerow([scene.name, scene.positive, scene.negative])
        content = buffer.getvalue()
    elif format_type == "positive":
        content = "\n".join(scene.positive for scene in scenes) + ("\n" if scenes else "")
    else:
        from .schema import scene_to_dict
        content = json.dumps([scene_to_dict(s) for s in scenes], indent=2, ensure_ascii=False)

    from .writer import _atomic_write_text

    _atomic_write_text(Path(output_path), content)
    return output_path


def to_raw_json(scenes: list[OutputScene]) -> str:
    import json
    from .schema import scene_to_dict
    return json.dumps([scene_to_dict(s) for s in scenes], indent=2, ensure_ascii=False)