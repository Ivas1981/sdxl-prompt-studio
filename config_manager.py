import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"

DEFAULT_CONFIG = {
    "lmstudio_url": "http://localhost:1234",
    "api_key": "",
    "model": "",
    "profile": "photoreal",
    "max_concurrency": 1,
    "ui_redesign": True,
    "reask_environment": True,
    "reask_light": True,
    "reask_exposure_area": True,
    "reask_outfit": True,
}


class LMStudioConfig(BaseModel):
    lmstudio_url: str = Field(default="http://localhost:1234")
    api_key: str = Field(default="")
    model: str = Field(default="")
    profile: str = Field(default="photoreal")
    max_concurrency: int = Field(default=1, ge=1, le=8)
    ui_redesign: bool = Field(default=True)
    reask_environment: bool = Field(default=True)
    reask_light: bool = Field(default=True)
    reask_exposure_area: bool = Field(default=True)
    reask_outfit: bool = Field(default=True)


def load_config() -> LMStudioConfig:
    data: dict = {}
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8-sig") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}

    # Environment wins over the file so a live key never has to be committed.
    for field, env_name in (
        ("lmstudio_url", "LMSTUDIO_URL"),
        ("api_key", "LMSTUDIO_API_KEY"),
        ("model", "LMSTUDIO_MODEL"),
        ("profile", "LMSTUDIO_PROFILE"),
        ("max_concurrency", "LMSTUDIO_MAX_CONCURRENCY"),
    ):
        value = os.environ.get(env_name)
        if value:
            data[field] = value
    return LMStudioConfig(**{k: v for k, v in data.items() if k in LMStudioConfig.model_fields})


def save_config(config: LMStudioConfig) -> None:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_FILE.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(config.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if os.name == "posix":
        # The config contains the LM Studio API key in plaintext.
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, CONFIG_FILE)
