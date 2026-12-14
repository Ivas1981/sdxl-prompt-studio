from typing import Optional

from enum import Enum
from pydantic import BaseModel, Field, ConfigDict


class InputScene(BaseModel):
    name: str
    prompt: str
    negative_prompt: Optional[str] = ""


class OutputScene(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    name: str
    positive: str
    negative: str
    source: Optional[dict] = Field(default=None, alias="_source", exclude=True)
    failed_checks: bool = Field(default=False, exclude=True)
    
    def __init__(self, **data):
        if "_source" in data:
            data["source"] = data.pop("_source")
        super().__init__(**data)
    
    @property
    def _source(self) -> Optional[dict]:
        return self.source

    @_source.setter
    def _source(self, value: Optional[dict]) -> None:
        self.source = value


def scene_to_dict(scene: "OutputScene") -> dict:
    """Serialise a scene using the on-disk field names: name/prompt/negative_prompt.

    Internal attribute names stay positive/negative; only the file contract
    matches the canonical result schema.
    """
    if isinstance(scene, dict):
        name = scene.get("name", "")
        positive = scene.get("positive", scene.get("prompt", ""))
        negative = scene.get("negative", scene.get("negative_prompt", ""))
    else:
        name = scene.name
        positive = scene.positive
        negative = scene.negative

    return {"name": name, "prompt": positive, "negative_prompt": negative}


class ViolationType(str, Enum):
    PLACEHOLDER_START = "placeholder_start"
    BANNED_WORDS = "banned_words"
    ABSTRACTIONS = "abstractions"
    PROMPT_LENGTH = "prompt_length"
    NEGATIVE_LENGTH = "negative_length"
    NO_EYE_CONTACT = "no_eye_contact"
    NAME_PATTERN = "name_pattern"
    MISSING_SPATIAL_LAYER = "missing_spatial_layer"
    MISSING_SHOT_LAYER = "missing_shot_layer"
    MISSING_STYLE_LAYER = "missing_style_layer"
    MISSING_ENVIRONMENT = "missing_environment"
    MISSING_LIGHT = "missing_light"
    NAME_CONTENT_MISMATCH = "name_content_mismatch"
    ROLE_MISSING = "role_missing"
    SCENE_INCOHERENT = "scene_incoherent"
    NAME_WORLD_CONFLICT = "name_world_conflict"
    NEGATIVE_TEMPLATE = "negative_template"
    OUTFIT_REPEAT = "outfit_repeat"
    EXPOSURE_REPEAT = "exposure_repeat"
    EXPOSURE_MISSING = "exposure_missing"


class RuleViolation(BaseModel):
    violation_type: ViolationType
    details: str


class RuleViolations(BaseModel):
    violations: list[ViolationType] = Field(default_factory=list)
    details: dict[str, str] = Field(default_factory=dict)
    soft_violations: list[ViolationType] = Field(default_factory=list)
    soft_details: dict[str, str] = Field(default_factory=dict)

    def add(self, violation_type: ViolationType, message: str) -> None:
        if violation_type not in self.violations:
            self.violations.append(violation_type)
        self.details[violation_type.value] = message

    def add_soft(self, violation_type: ViolationType, message: str) -> None:
        """Record a violation that is reported but never blocks a scene.

        Used for the layer checks: they are advisory (the UI shows them, the log
        keeps them) but a small model that cannot write a style layer must not
        lose three attempts over it.
        """
        if violation_type not in self.soft_violations:
            self.soft_violations.append(violation_type)
        self.soft_details[violation_type.value] = message

    def all_types(self) -> list[ViolationType]:
        """Every violation, blocking first, then soft."""
        return list(self.violations) + list(self.soft_violations)

    def all_messages(self) -> str:
        lines = []
        for v, d in list(self.details.items()) + list(self.soft_details.items()):
            lines.append(f"  - {v}: {d}")
        return "\n".join(lines)

    @property
    def has_violations(self) -> bool:
        return len(self.violations) > 0

    @property
    def has_soft_violations(self) -> bool:
        return len(self.soft_violations) > 0

    @property
    def has_any_violations(self) -> bool:
        return self.has_violations or self.has_soft_violations


JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "positive": {"type": "string"},
        "negative": {"type": "string"}
    },
    "required": ["name", "positive", "negative"]
}