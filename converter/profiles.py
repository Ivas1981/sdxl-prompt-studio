import json
from pathlib import Path

PROFILES_FILE = Path(__file__).parent.parent / "profiles.json"
BASE_SYSTEM_FILE = (
    Path(__file__).parent.parent / "config" / "prompts" / "base_system.txt"
)
GENERATOR_SYSTEM_FILE = (
    Path(__file__).parent.parent / "config" / "prompts" / "generator.txt"
)
DEFAULT_BASE_SYSTEM_FILE = (
    Path(__file__).parent.parent
    / "config"
    / "prompts"
    / "defaults"
    / "base_system.txt"
)
DEFAULT_GENERATOR_SYSTEM_FILE = (
    Path(__file__).parent.parent
    / "config"
    / "prompts"
    / "defaults"
    / "generator.txt"
)

if PROFILES_FILE.exists():
    with open(PROFILES_FILE, "r", encoding="utf-8") as f:
        PROFILES = json.load(f)
else:
    PROFILES = []

DEFAULT_BASE_SYSTEM = """You are a Professional SDXL prompt corrector. You receive ONE messy scene and return one
improved, logically coherent SDXL prompt. The subject is supplied later through
the literal token {prompt}; never describe the subject's appearance.

OUTPUT: exactly seven labelled lines, labels at line start, no JSON, no
introduction, no commentary, no analysis:
NAME: NNNN_theme_location_action
ROLE: profession or role
WORLD: fantasy / cyberpunk / modern / historical / post-apocalyptic / anime / hybrid
ACTION: one concrete action or pose
PLACE: location and time of day
POSITIVE: {prompt}, <ROLE/profession>, <clothing and state including exposure>, <action/pose>, <environment/location>, <light source and direction>, direct eye contact with viewer, in the foreground, medium shot, {{STYLE}}
NEGATIVE: <base negative>, <2-4 tags opposite to this scene>

HARD RULES:
1. Positive MUST start with exactly "{prompt}, ".
2. NEVER use banned words or banned abstractions from the lists.
3. Keep the input NAME and ROLE authoritative; repair with minimal changes.
4. The description part of the positive (everything AFTER "{prompt}, ") must be {{POSITIVE_MIN_CHARS}}-{{POSITIVE_MAX_CHARS}} characters. The negative must be {{NEGATIVE_MIN_TAGS}}-{{NEGATIVE_MAX_TAGS}} comma-separated tags. Count both.
5. Always name concrete light sources with direction; include gaze, spatial relation, shot and one style. Never drop environment, light, gaze, shot or style when shortening.
6. Negative must NOT contain any banned word and must add scene-opposite tags to the base list.

"""


def _read_default(path: Path, fallback: str) -> str:
    """Read a canonical default prompt, falling back to the inline constant."""
    try:
        if path.exists():
            content = path.read_text(encoding="utf-8")
            if content.strip():
                return content
    except Exception:
        pass
    return fallback


DEFAULT_BASE_SYSTEM = _read_default(DEFAULT_BASE_SYSTEM_FILE, DEFAULT_BASE_SYSTEM)


def _style_for_profile(profile: dict) -> str:
    """Skeleton style for a profile (anime_booru must not get photorealistic)."""
    from .layer_repair import DEFAULT_STYLE

    return DEFAULT_STYLE.get((profile or {}).get("id", ""), "photorealistic")


def _apply_limits(text: str) -> str:
    """Substitute length placeholders with the live limits from rules.json.

    The prompt files must not carry their own numbers: the Rules tab is the
    single source of truth, so a limit saved there reaches the model too,
    not only the validator and the truncator.
    """
    from .rules import LIMITS

    replacements = {
        "{{POSITIVE_MIN_CHARS}}": str(LIMITS["positive_min_chars"]),
        "{{POSITIVE_MAX_CHARS}}": str(LIMITS["positive_max_chars"]),
        "{{NEGATIVE_MIN_TAGS}}": str(LIMITS["negative_min_tags"]),
        "{{NEGATIVE_MAX_TAGS}}": str(LIMITS["negative_max_tags"]),
    }
    for token, value in replacements.items():
        text = text.replace(token, value)
    return text


def load_base_system() -> str:
    """Read the base system prompt from config/prompts/base_system.txt if present.

    The raw text keeps the {{POSITIVE_MIN_CHARS}}-style placeholders: limits are
    substituted per call in `build_system_prompt`, so a limit saved in the Rules
    tab reaches the model without reloading anything.
    """
    if not BASE_SYSTEM_FILE.exists():
        return DEFAULT_BASE_SYSTEM
    try:
        content = BASE_SYSTEM_FILE.read_text(encoding="utf-8")
        return content if content.strip() else DEFAULT_BASE_SYSTEM
    except Exception:
        return DEFAULT_BASE_SYSTEM


DEFAULT_GENERATOR_SYSTEM = """You are an SDXL scene generator. Invent original scenes and write them as SDXL prompts.

## OUTPUT FORMAT
NAME: NNNN_theme_location_action
ROLE: who the character is
ACTION: the concrete action or pose
PLACE: the location with time of day
POSITIVE: the positive prompt, starting with "{prompt}, "
NEGATIVE: the negative prompt

## HARD RULES
1. positive MUST start with exactly "{prompt}, "
2. NEVER use banned words or banned abstractions
3. NEVER describe the subject's identity (age, body, skin/hair/eye colour, hairstyle, ethnicity)
4. No quality filler: masterpiece, best quality, 8k, HDR, beautiful, stunning
5. Exactly ONE visual style. Never mix styles
6. Concrete light sources with direction, always
7. Always an explicit gaze directive
8. ROLE, ACTION and PLACE must differ from the ALREADY USED list
9. The description part of the positive (everything AFTER "{prompt}, ") must be {{POSITIVE_MIN_CHARS}}-{{POSITIVE_MAX_CHARS}}
   characters; the negative must be {{NEGATIVE_MIN_TAGS}}-{{NEGATIVE_MAX_TAGS}} comma-separated tags. Count both.
"""

DEFAULT_GENERATOR_SYSTEM = _read_default(
    DEFAULT_GENERATOR_SYSTEM_FILE, DEFAULT_GENERATOR_SYSTEM
)


def load_generator_system() -> str:
    """Read the generator prompt from config/prompts/generator.txt if present.

    Raw text with placeholders — limits are substituted per call in
    `build_generator_prompt` (see `load_base_system`).
    """
    if not GENERATOR_SYSTEM_FILE.exists():
        return DEFAULT_GENERATOR_SYSTEM
    try:
        content = GENERATOR_SYSTEM_FILE.read_text(encoding="utf-8")
        return content if content.strip() else DEFAULT_GENERATOR_SYSTEM
    except Exception:
        return DEFAULT_GENERATOR_SYSTEM


GENERATOR_SYSTEM = load_generator_system()
BASE_SYSTEM = load_base_system()

# The Rules-tab "reset" button writes the canonical defaults from
# config/prompts/defaults/*.txt back to disk. GENERATOR_SYSTEM / BASE_SYSTEM
# above are the active (possibly edited) prompts.


def _structure_block(profile: dict) -> str:
    structure = (profile or {}).get("positive_structure", "layered")
    if structure == "booru_tags":
        return (
            "STRUCTURE: booru tag stream. Use comma-separated tags, not sentences. "
            "Required tag groups: role/profession, clothing/state, action, "
            "environment (indoors/outdoors, room/street/forest), light "
            "(day/night/sunlight/window light), gaze (looking_at_viewer), "
            "spatial (in_foreground/in_background), shot (upper_body/full_body/"
            "close-up), one anime style. Optional: camera angle, color palette, "
            "mood. Keep all required groups.\n"
        )
    if structure == "hybrid":
        return (
            "STRUCTURE: hybrid. Natural-language positive plus one stylised treatment; "
            "keep ROLE/profession, clothing, action, environment, light, gaze, "
            "position, shot and style; optional camera angle, color palette and "
            "mood.\n"
        )
    return (
        "STRUCTURE: layered natural language. Start POSITIVE with ROLE/profession, "
        "then clothing/state, action, environment, light (source + direction), "
        "gaze, spatial relation, shot and one style. Optional: camera angle, color "
        "palette, mood. Environment and light are mandatory, never the first "
        "layers shortened.\n"
    )


def build_generator_prompt(
    profile_id: str = "nsfw",
    comment: str = "",
    used_slots: str = "",
    place_summary: str = "",
    used_outfits: str = "",
    used_exposure_areas: str = "",
    used_exposure_methods: str = "",
    theme_override: bool = False,
) -> str:
    """Assemble the generator system prompt for one scene."""
    from .rules import (
        BANNED_WORDS,
        BANNED_ABSTRACTIONS,
        BASE_NEGATIVE,
        QUALITY_FILLER,
        clean_comment,
    )

    ban_list = ", ".join(sorted(BANNED_WORDS))
    abstraction_list = ", ".join(sorted(BANNED_ABSTRACTIONS))
    quality_filler = ", ".join(sorted(QUALITY_FILLER))

    profile = _resolve_profile(profile_id)
    base = _apply_limits(GENERATOR_SYSTEM).replace(
        "{{STYLE}}", _style_for_profile(profile)
    )
    base = base.replace("{{BAN_LIST}}", f"BANNED WORDS: {ban_list}")
    base = base.replace("{{ABSTRACTION_LIST}}", f"BANNED ABSTRACTIONS: {abstraction_list}")
    base = base.replace("{{QUALITY_FILLER_LIST}}", f"QUALITY FILLER (never use): {quality_filler}")
    base = base.replace("{{BASE_NEGATIVE}}", ", ".join(BASE_NEGATIVE))

    overlay = (profile.get("compact_overlay") or profile.get("system_overlay", "")) if profile else ""
    overlay_block = f"STYLE OVERLAY:\n{overlay}\n" if overlay else ""

    from .prompt_tweaks import get

    overlay_first = get("overlay_position") == "start"
    if overlay_first and overlay_block:
        parts = [overlay_block, base]
    else:
        parts = [base] + ([overlay_block] if overlay_block else [])

    comment_text = clean_comment(comment)
    if comment_text:
        parts.append(f"USER COMMENT:\n{comment_text}\n")

    if theme_override:
        parts.append(
            "PRIORITY NOTE: the ALREADY USED / LOCATIONS ALREADY USED / OUTFITS ALREADY USED "
            "lists below are anti-repeat guards, not constraints on the theme. When the THEME "
            "from the user message requires a location, role or outfit appearing in them, "
            "follow the THEME.\n"
        )

    # The contract is static and must survive the static/dynamic split: it is
    # the compact list small models actually follow. Run context moves to the
    # user message when the split is on, keeping the system prefix stable.
    if get("profile_contract_line"):
        parts.insert(0, _contract_line(profile) + "\n")
    parts.insert(1, _structure_block(profile))

    if get("static_dynamic_split"):
        if get("layer_template"):
            parts.append(_TEMPLATE_BLOCK)
        if get("self_check_line"):
            parts.append(_SELF_CHECK_BLOCK)
        return "".join(parts)

    if used_slots:
        lines = [l for l in used_slots.splitlines() if l.strip()]
        trimmed = lines[-60:]
        parts.append(
            "ALREADY USED (do not repeat role + action + place):\n"
            + "\n".join(trimmed)
            + "\n"
        )
    if place_summary:
        parts.append(f"LOCATIONS ALREADY USED (avoid repeating): {place_summary}\n")
    if used_outfits:
        parts.append(
            "OUTFITS ALREADY USED (each scene must use a different outfit — repeating one is a rejection):\n"
            f"{used_outfits}\n"
        )
    if used_exposure_areas:
        parts.append(
            "EXPOSURE AREAS ALREADY USED (do not repeat):\n"
            f"{used_exposure_areas}\n"
        )
    if used_exposure_methods:
        parts.append(
            "EXPOSURE METHODS ALREADY USED (do not repeat):\n"
            f"{used_exposure_methods}\n"
        )

    from .prompt_tweaks import get as _get

    if _get("layer_template"):
        parts.append(_TEMPLATE_BLOCK)
    if _get("self_check_line"):
        parts.append(_SELF_CHECK_BLOCK)

    return "".join(parts)


_TEMPLATE_BLOCK = (
    "FILL-IN TEMPLATE (answer the POSITIVE marker by filling every slot, in this order):\n"
    "{prompt}, <CLOTHING and its state>, <ACTION>, <GAZE>, <WHERE the subject is>, "
    "<ENVIRONMENT foreground/background>, <SHOT TYPE and LENS>, <LIGHT sources>, <STYLE>\n"
    "Do not skip a slot and do not reorder them. If a slot is missing the answer is rejected.\n"
)

_SELF_CHECK_BLOCK = (
    "Before answering, list each layer with 1 (present) or 0 (missing): "
    "CHECK: clothing=<0|1> action=<0|1> gaze=<0|1> position=<0|1> environment=<0|1> "
    "shot=<0|1> light=<0|1> style=<0|1>. Replace every 0 with 1, then answer.\n"
)


def _contract_line(profile: dict) -> str:
    """One line the model can hold on to, repeated where it is easy to see.

    Small models lose a 16-rule list and a 6 KB overlay; a single line that
    names the profile, its must-have and the layer order is the shape of thing
    they do follow (same as the NAME:/POSITIVE:/NEGATIVE: markers).
    """
    from .rules import LIMITS

    min_chars = int(LIMITS.get("positive_min_chars", 180))
    max_chars = int(LIMITS.get("positive_max_chars", 300))
    min_tags = int(LIMITS.get("negative_min_tags", 10))
    max_tags = int(LIMITS.get("negative_max_tags", 20))

    must = "visible, context-motivated exposure" if profile and profile.get("id") == "nsfw" else "-"
    avoid = profile.get("camera_terms_to_avoid") or []
    structure = profile.get("positive_structure", "layered") if profile else "layered"
    avoid_text = f" | avoid: {', '.join(avoid)}" if avoid else ""

    return (
        f"PROFILE={profile.get('id', 'photoreal') if profile else 'photoreal'} | MUST HAVE: {must}"
        f"{avoid_text} | structure: {structure} | POSITIVE starts exactly '{{prompt}}, ' | "
        f"layers: ROLE, clothing/exposure, action, environment, light, gaze, position, shot, style | "
        f"description {min_chars}-{max_chars} chars | negative {min_tags}-{max_tags} tags"
    )


def _resolve_profile(profile_id: str) -> dict:
    """Resolve a profile by id, falling back to the default profile, then the first one."""
    if not PROFILES:
        return {}

    profile = next((p for p in PROFILES if p["id"] == profile_id), None)
    if profile is not None:
        return profile

    default_profile = next((p for p in PROFILES if p.get("default")), None)
    return default_profile or PROFILES[0]


def get_profile(profile_id: str) -> dict:
    """Public profile lookup: id -> profile, never empty for a known id."""
    profile = _resolve_profile(profile_id)
    return profile if profile else {}


def build_system_prompt(profile_id: str = "photoreal", user_comment: str = "", violations: str = "") -> str:
    from .rules import (
        BANNED_WORDS,
        BANNED_ABSTRACTIONS,
        BASE_NEGATIVE,
        QUALITY_FILLER,
        clean_comment,
    )
    from .prompt_tweaks import get

    ban_list = ", ".join(sorted(BANNED_WORDS))
    abstraction_list = ", ".join(sorted(BANNED_ABSTRACTIONS))
    quality_filler = ", ".join(sorted(QUALITY_FILLER))
    base_negative = ", ".join(BASE_NEGATIVE)

    base_system = _apply_limits(BASE_SYSTEM)
    base_system = (
        base_system
        .replace("{{BAN_LIST}}", f"BANNED WORDS: {ban_list}")
        .replace("{{ABSTRACTION_LIST}}", f"BANNED ABSTRACTIONS: {abstraction_list}")
        .replace("{{QUALITY_FILLER_LIST}}", f"QUALITY FILLER (never use): {quality_filler}")
        .replace("{{BASE_NEGATIVE}}", base_negative)
    )

    profile = _resolve_profile(profile_id)
    base_system = base_system.replace("{{STYLE}}", _style_for_profile(profile))

    overlay = (profile.get("compact_overlay") or profile.get("system_overlay", "")) if profile else ""

    prompt_parts = [base_system]
    if get("profile_contract_line"):
        prompt_parts.insert(0, _contract_line(profile) + "\n")
    prompt_parts.insert(1, _structure_block(profile))
    if overlay:
        prompt_parts.append(f"STYLE OVERLAY:\n{overlay}\n")

    comment_text = clean_comment(user_comment)
    if comment_text:
        prompt_parts.append(f"USER COMMENT:\n{comment_text}\n")

    if violations:
        prompt_parts.append(f"VIOLATIONS TO FIX:\n{violations}\n")

    return "".join(prompt_parts)


__all__ = [
    "PROFILES",
    "BASE_SYSTEM",
    "build_system_prompt",
    "build_generator_prompt",
    "get_profile",
    "load_base_system",
]