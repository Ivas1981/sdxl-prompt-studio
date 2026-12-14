"""
SDXL Prompt Studio
"""

from .schema import InputScene, OutputScene, RuleViolations
from .rules import (
    BANNED_WORDS,
    BANNED_ABSTRACTIONS,
    BASE_NEGATIVE,
    check_placeholder_start,
    check_banned_words,
    check_abstractions,
    check_prompt_length,
    check_negative_length,
    check_eye_contact,
    check_name_pattern,
    normalize_tokens,
)
from .preprocessing import (
    remove_lora_tags,
    fold_emphasis_weights,
    clean_artifacts,
    preprocess_scene,
)
from .loaders import load_json_file, load_txt_files
from .verification import verify_scene, build_reasoning_for_recheck
from .llm_client import LMStudioClient
from .preset_manager import PresetManager, PRESETS
from .profiles import PROFILES, build_system_prompt
from .writer import write_output, save_progress, load_progress, resume_index_from_progress
from .editor_logic import (
    apply_safe_fixes,
    build_diff,
    accept_pending,
    export_subset,
    check_file,
    renumber_scenes,
)

__all__ = [
    "InputScene",
    "OutputScene",
    "RuleViolations",
    "BANNED_WORDS",
    "BANNED_ABSTRACTIONS",
    "BASE_NEGATIVE",
    "check_placeholder_start",
    "check_banned_words",
    "check_abstractions",
    "check_prompt_length",
    "check_negative_length",
    "check_eye_contact",
    "check_name_pattern",
    "normalize_tokens",
    "remove_lora_tags",
    "fold_emphasis_weights",
    "clean_artifacts",
    "preprocess_scene",
    "load_json_file",
    "load_txt_files",
    "verify_scene",
    "build_reasoning_for_recheck",

    "LMStudioClient",
    "PresetManager",
    "PRESETS",
    "PROFILES",
    "build_system_prompt",
    "write_output",
    "save_progress",
    "load_progress",
    "resume_index_from_progress",
    "apply_safe_fixes",
    "build_diff",
    "accept_pending",
    "export_subset",
    "check_file",
    "renumber_scenes",
]
