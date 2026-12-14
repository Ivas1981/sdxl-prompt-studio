import re
from typing import Optional, Tuple

PLACEHOLDER_START = "{prompt}, "
PLACEHOLDERS = [
    "{prompt}",
    "{subject}",
    "{Prompt}",
    "{scene}",
    "{concept}",
    "{subject description}",
    "{промпт}",
]
_EXTRA_PLACEHOLDER_RE = re.compile(
    r"\{\s*(?:subject(?:\s+description)?|scene|concept|промпт)\s*\}",
    re.IGNORECASE,
)
LORA_PATTERN = re.compile(r"<(?:lora|lyco):[^>]+>", re.IGNORECASE)


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r",+,", ",", text)
    return text.strip(", ").strip()


def find_and_normalize_placeholder(text: str) -> Tuple[str, bool]:
    text_lower = text.lower()
    for placeholder in PLACEHOLDERS:
        if placeholder.lower() in text_lower:
            return text, True
    return text, False


def ensure_placeholder_start(text: str) -> str:
    text = normalize_text(text)
    if text.lower().startswith(PLACEHOLDER_START.lower()):
        return force_placeholder_start(text)

    _, found = find_and_normalize_placeholder(text)
    if not found:
        return f"{PLACEHOLDER_START}{text}"

    return force_placeholder_start(text)


PLACEHOLDER_TOKEN_RE = re.compile(r"^\s*\{.*?\}\s*,?\s*", re.IGNORECASE | re.DOTALL)


def _strip_extra_placeholders(text: str) -> str:
    """Drop non-canonical placeholder tokens (`{subject}`, `{scene}`, ...)."""
    cleaned = _EXTRA_PLACEHOLDER_RE.sub("", text or "")
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    return cleaned.strip(" ,")


def force_placeholder_start(text: str, placeholder: str = "prompt") -> str:
    """Force the prompt to start with exactly `{placeholder}, `.

    LLMs often fabricate their own leading `{...}` construct, e.g. the input file
    name or the raw prompt body. This rewrites it to the canonical placeholder.
    Case is canonicalised as well: ``{PROMPT}`` must not reach the validator as
    a different token. Non-canonical placeholders anywhere in the text
    (`{subject}`, `{scene}`, `{concept}`, ...) are removed.
    """
    text = text.strip()
    target = f"{{{placeholder}}}, "

    leading = re.match(
        r"^\s*\{" + re.escape(placeholder) + r"\}\s*,?\s*",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if leading:
        rest = text[leading.end():].lstrip()
        return f"{target}{_strip_extra_placeholders(rest)}"

    marker = re.search(r"\{" + re.escape(placeholder) + r"\}", text, re.IGNORECASE)
    if marker:
        rest = text[marker.end():].lstrip().lstrip(",").lstrip()
        return f"{target}{_strip_extra_placeholders(rest)}"

    alt_leading = re.match(
        r"^\s*\{\s*(?:subject(?:\s+description)?|scene|concept|промпт)\s*\}\s*,?\s*",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if alt_leading:
        rest = text[alt_leading.end():].lstrip(" ,")
        return f"{target}{_strip_extra_placeholders(rest)}"

    stripped = PLACEHOLDER_TOKEN_RE.sub("", text, count=1).strip()
    stripped = _strip_extra_placeholders(stripped)
    return f"{target}{stripped}"


def _strip_subject_words(text: str) -> Tuple[str, int]:
    """Clean the subject zone: identity + appearance words the placeholder owns.

    `{prompt}` supplies the MAIN subject ("A beautiful woman"), so the subject
    description must not be duplicated in the converted text. Two rules:

    - identity nouns ("man", "woman", "1girl"...) — only in the FIRST segment;
    - appearance words ("blonde", "slim", "old"...) — in every segment BEFORE
      the first secondary-zone marker, because the subject description spans
      several segments ("woman in a red dress, blonde hair, slim figure").

    Everything after a marker ("...standing on background", "behind her",
    "in the distance") describes secondary characters and is left untouched.
    """
    match = re.match(r"^(\{prompt\},\s*)(.*)$", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return text, 0

    from .rules import (
        SUBJECT_IDENTITY_RE,
        SECONDARY_ZONE_RE,
        strip_subject_appearance,
    )

    prefix, tail = match.groups()
    segments = [s.strip() for s in tail.split(",")]
    if not segments or not segments[0]:
        return text, 0

    removed = 0

    boundary = next(
        (i for i, s in enumerate(segments) if SECONDARY_ZONE_RE.search(s)),
        len(segments),
    )

    # Identity nouns: the subject is named in the first segment only.
    cleaned, hits = SUBJECT_IDENTITY_RE.subn(" ", segments[0])
    if hits:
        removed += hits
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")
        if not cleaned:
            # The whole first segment WAS the subject; drop the segment.
            segments = segments[1:]
            boundary = max(0, boundary - 1)
        else:
            # "a man in torn clothing" -> "a in torn clothing" -> drop the
            # article dangling before the preposition.
            cleaned = re.sub(
                r"^(the|an?)\s+(?=(?:in|on|at|with|wearing|against|by|near|over|under|behind|beside|from)\b)",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
            segments[0] = cleaned

    # Appearance: every pre-marker segment can carry subject looks, but
    # object descriptions ("short skirt", "tall windows") keep their words.
    for i in range(min(boundary, len(segments))):
        cleaned, hits = strip_subject_appearance(segments[i])
        if hits:
            removed += hits
            segments[i] = re.sub(r"\s+", " ", cleaned).strip(" ,")

    return prefix + ", ".join(s for s in segments if s), removed


def _truncate_chars(text: str, max_chars: int) -> str:
    """Cut on a layer boundary (comma, then space) instead of mid-word."""
    if len(text) <= max_chars:
        return text

    cut = text[:max_chars]
    comma = cut.rfind(",")
    if comma >= int(max_chars * 0.4):
        return cut[:comma].rstrip(" ,")

    space = cut.rfind(" ")
    if space > 0:
        return cut[:space].rstrip(" ,")

    return cut


def sanitize_positive(text: str, max_chars: Optional[int] = None) -> tuple[str, int]:
    """Remove banned words from a positive prompt and truncate the description part.

    The length limit applies to the description only (without `{prompt}, `) and
    defaults to `rules.LIMITS["positive_max_chars"]`.
    """
    from .rules import (
        BANNED_WORDS,
        BANNED_ABSTRACTIONS,
        LIMITS,
        PLACEHOLDER_START,
        is_banned_token,
    )

    if max_chars is None:
        max_chars = LIMITS["positive_max_chars"]

    text = text.strip()
    # Models sometimes copy the skeleton's <...> placeholders verbatim.
    text = re.sub(r"<([^<>]+)>", r"\1", text)
    text = re.sub(r"[<>]", "", text)
    removed = 0

    text, subject_removed = _strip_subject_words(text)
    removed += subject_removed

    for phrase in sorted(BANNED_ABSTRACTIONS, key=len, reverse=True):
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        hits = len(pattern.findall(text))
        if hits:
            text = pattern.sub("", text)
            removed += hits

    def _token_replacer(match: "re.Match") -> str:
        nonlocal removed
        token = match.group(0)
        if is_banned_token(token):
            removed += 1
            return ""
        return token

    # Token-based removal catches digit-glued forms like `1girl` that a plain
    # `\bword\b` pattern would leave behind.
    if any(" " not in w for w in BANNED_WORDS):
        text = re.sub(r"[A-Za-z0-9']+", _token_replacer, text, flags=re.IGNORECASE)

    multi = [w for w in BANNED_WORDS if " " in w]
    if multi:
        pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in multi) + r")\b", re.IGNORECASE)
        hits = len(pattern.findall(text))
        if hits:
            text = pattern.sub("", text)
            removed += hits

    prefix = ""
    if text.lower().startswith(PLACEHOLDER_START.lower()):
        prefix = PLACEHOLDER_START
        text = text[len(PLACEHOLDER_START):]

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r",\s*$", "", text).strip().strip(",").strip()

    text = _truncate_chars(text, max_chars)

    if prefix and not text:
        return prefix, removed
    return prefix + text, removed


def remove_lora_tags(text: str) -> Tuple[str, int]:
    matches = LORA_PATTERN.findall(text)
    cleaned = LORA_PATTERN.sub("", text)
    cleaned = normalize_text(cleaned)
    return cleaned, len(matches)


def fold_emphasis_weights(text: str) -> str:
    result = text
    
    result = re.sub(r"\(\{\{([^}]+)\}\}\)", r"\1", result)
    result = re.sub(r"\(\(([^)]+)\)\)", r"\1", result)
    result = re.sub(r"\(([^:)]+):[\d.]+\)", r"\1", result)
    result = re.sub(r"\(([^)]+):[\d.]+\)", r"\1", result)
    result = re.sub(r"\[([^:\]]+)(?::[\d.]+)?\]", r"\1", result)
    result = re.sub(r"\{([^}]*):[\d.]+\}", r"\1", result)
    
    return result


def normalize_name(original: str) -> str:
    """Normalize a scene name to the NNNN_theme pattern."""
    safe = original.lower()
    safe = re.sub(r"^\d+_?", "", safe)
    safe = re.sub(r"^(?:nnn|name|scene_name)[_\-\s]+", "", safe)
    safe = re.sub(r"[^a-z0-9_]+", "_", safe)
    safe = re.sub(r"_+", "_", safe).strip("_")
    if len(safe) > 48:
        safe = safe[:48]
        if "_" in safe[20:]:
            safe = safe.rsplit("_", 1)[0]
    for generic in (
        "prompt", "wearing", "around", "through", "against", "very",
        "onto", "into", "with", "of", "a", "an", "the", "and", "this",
        "that", "from", "while", "under", "over", "at", "in", "on",
        "to", "by", "for", "as", "near",
    ):
        safe = re.sub(rf"(^|_){generic}(_|$)", "_", safe)
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe or "scene"


def clean_artifacts(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"[-–]tag:[\d.]+.*$", "", text, flags=re.IGNORECASE)
    return text


def sanitize_negative(negative: str, max_tags: Optional[int] = None) -> Tuple[str, int]:
    """Clean a negative prompt: drop ban-listed/filler tags, top up to the minimum.

    The model often dumps the ban lists and filler into the negative, leaving it
    too short, so the base quality list is used to reach `negative_min_tags`.
    """
    from .rules import LIMITS, BASE_NEGATIVE, is_forbidden_tag

    if max_tags is None:
        max_tags = LIMITS["negative_max_tags"]

    kept: list[str] = []
    seen: set[str] = set()
    dropped = 0

    for tag in (t.strip() for t in negative.split(",")):
        if not tag:
            continue
        if is_forbidden_tag(tag):
            dropped += 1
            continue
        key = tag.lower()
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(tag)

    min_tags = LIMITS["negative_min_tags"]
    for base_tag in BASE_NEGATIVE:
        if len(kept) >= min_tags:
            break
        key = base_tag.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(base_tag)

    if len(kept) > max_tags:
        # Preserve scene-specific tags while keeping the base quality floor:
        # the old `kept[:max_tags]` cut scene tags that the model put after the
        # base list, leaving only the generic base tags.
        base_set = {tag.lower() for tag in BASE_NEGATIVE}
        base_idx = [i for i, tag in enumerate(kept) if tag.lower() in base_set]
        scene_idx = [i for i, tag in enumerate(kept) if tag.lower() not in base_set]
        base_keep = base_idx[:min(min_tags, max_tags)]
        room = max(0, max_tags - len(base_keep))
        chosen = sorted(base_keep + scene_idx[:room])
        truncated = len(kept) - len(chosen)
        kept = [kept[i] for i in chosen]
    else:
        truncated = 0
    return ", ".join(kept[:max_tags]), dropped + truncated


def preprocess_scene(scene) -> Tuple[object, int]:
    from .schema import InputScene as ISC
    
    prompt = scene.prompt
    negative = scene.negative_prompt or ""
    
    prompt, lora_count = remove_lora_tags(prompt)
    negative, _ = remove_lora_tags(negative)
    
    prompt = fold_emphasis_weights(prompt)
    negative = fold_emphasis_weights(negative)
    
    prompt = clean_artifacts(prompt)
    negative = clean_artifacts(negative)
    
    prompt = ensure_placeholder_start(prompt)
    
    return ISC(name=scene.name, prompt=prompt, negative_prompt=negative), lora_count