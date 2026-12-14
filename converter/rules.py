import json
import re
from pathlib import Path
from typing import Optional
from .schema import ViolationType, RuleViolations

CONFIG_DIR = Path(__file__).parent.parent / "config"
RULES_FILE = CONFIG_DIR / "rules.json"

DEFAULT_BANNED_WORDS = {
    # "young"/"teen" stay GLOBALLY banned (safety: no minor-typing anywhere).
    # Ethnicity stays global (no racial typing for any character).
    # Person-identity words (woman, girl, man, ...) and appearance words
    # (blonde, slim, old, ...) are NOT here: the {prompt} placeholder supplies
    # the subject, and secondary characters are legitimate — they are stripped
    # from the subject zone only (see SUBJECT_*_WORDS below).
    "young", "teen",
    "asian", "european", "african", "caucasian", "latino",
}

# Subject-identity words: the {prompt} placeholder supplies the MAIN subject,
# so the FIRST description segment must not name one ("man in torn clothing"
# right after the placeholder duplicates what the user will type there).
# Secondary characters later in the prompt ("a man in casual outfit sitting on
# a bench on background") are legitimate — these words are deliberately NOT in
# banned_words; they are stripped from the subject slot only
# (preprocessing._strip_subject_identity) and from scene names
# (slot_dedup.name_theme_from_slots).
SUBJECT_IDENTITY_WORDS = {
    "woman", "women", "girl", "girls", "1girl", "1boy", "female", "females",
    "lady", "ladies", "person", "persons", "people", "human", "humans",
    "man", "men", "mans", "male", "males", "boy", "boys", "guy", "guys",
}

SUBJECT_IDENTITY_RE = re.compile(
    # \d{0,2} covers digit-glued tag forms: "1girl", "2girl", "1boy".
    r"\b\d{0,2}(?:" + "|".join(sorted(SUBJECT_IDENTITY_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Subject-appearance words: hair colour, body type and non-safety age words.
# The placeholder owns the looks of the MAIN subject — and its description can
# span several comma segments ("woman in a red dress, blonde hair, slim
# figure") — so these are stripped from the whole subject ZONE: every segment
# before the first secondary-zone marker ("on background", "behind", "in the
# distance"). A secondary character after the marker keeps its looks
# ("a blonde with a rifle standing on background" survives).
SUBJECT_APPEARANCE_WORDS = {
    "blonde", "blondes", "brunette", "brunettes", "redhead", "redheads",
    "black hair", "brown hair", "red hair",
    "slim", "curvy", "athletic", "thin", "fat", "skinny", "slender",
    "tall", "short", "petite", "old", "elderly", "adult",
}

SUBJECT_APPEARANCE_RE = re.compile(
    r"\b(?:" + "|".join(sorted(SUBJECT_APPEARANCE_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Nouns/properties the subject owns: an appearance word next to one of these
# describes the person ("old woman", "short hair", "slim figure").
_SUBJECT_FEATURE_NOUNS = {
    "hair", "hairstyle", "figure", "body", "build", "frame", "complexion",
    "skin", "face", "features", "eyes", "eyebrows", "lips", "physique",
    "silhouette", "looks", "appearance", "age",
}

# Object nouns that an appearance word can legitimately modify in a scene
# ("old wooden door", "short skirt", "tall windows", "thin straps").
_OBJECT_NOUNS = {
    "door", "doors", "window", "windows", "wall", "walls", "table", "tables",
    "chair", "chairs", "floor", "floors", "ceiling", "roof", "shelf", "shelves",
    "cabinet", "cabinets", "curtain", "curtains", "mirror", "mirrors", "fence",
    "gate", "brick", "bricks", "stone", "stones", "wood", "wooden", "metal",
    "iron", "glass", "leather", "fabric", "cloth", "drape", "drapes", "bed",
    "sofa", "desk", "counter", "building", "buildings", "tower", "towers",
    "bridge", "tree", "trees", "branch", "branches", "street", "road", "alley",
    "staircase", "stairs", "pillar", "pillars", "column", "columns", "railing",
    "railings", "lamp", "lamps", "frame", "frames", "skirt", "skirts", "dress",
    "dresses", "shirt", "shirts", "blouse", "blouses", "strap", "straps",
    "sleeve", "sleeves", "hem", "collar", "jacket", "jackets", "coat", "coats",
    "pants", "trousers", "shorts", "boots", "shoes", "heels", "stockings",
    "gloves", "hat", "cap", "veil", "ribbon", "ribbons", "lace", "denim",
}


def strip_subject_appearance(text: str) -> tuple[str, int]:
    """Remove subject-look words without eating object descriptions.

    `old wooden door`, `short skirt`, `tall windows` and `thin straps` keep
    their words: when the appearance word is followed by an object/clothing
    noun it modifies the object, not the placeholder subject.
    """
    tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", text or "")]
    if not tokens:
        return text, 0
    removals: list[tuple[int, int]] = []
    for match in SUBJECT_APPEARANCE_RE.finditer(text or ""):
        start, end = match.span()
        idx = next((i for i, (_, s, e) in enumerate(tokens) if s >= start), None)
        if idx is None:
            continue
        matched_words = [w.lower() for w in re.findall(r"[A-Za-z]+", match.group(0))]
        if any(w in _SUBJECT_FEATURE_NOUNS or w in SUBJECT_IDENTITY_WORDS for w in matched_words):
            removals.append((start, end))
            continue
        next_words = [tokens[j][0].lower() for j in range(idx + 1, min(idx + 3, len(tokens)))]
        prev_word = tokens[idx - 1][0].lower() if idx > 0 else ""
        if any(w in _SUBJECT_FEATURE_NOUNS or w in SUBJECT_IDENTITY_WORDS for w in next_words):
            removals.append((start, end))
            continue
        if any(w in _OBJECT_NOUNS for w in next_words) or prev_word in _OBJECT_NOUNS:
            continue
        removals.append((start, end))

    if not removals:
        return text, 0
    result = text
    for start, end in reversed(removals):
        result = result[:start] + " " + result[end:]
    return re.sub(r"\s+", " ", result).strip(), len(removals)

# A segment carrying one of these starts the secondary-character zone: it
# explicitly places someone/something away from the subject.
SECONDARY_ZONE_RE = re.compile(
    r"\b(?:backgrounds?|backdrop|behind|distances?|far away|further away|second plan)\b",
    re.IGNORECASE,
)


def is_subject_identity_word(token: str) -> bool:
    """True when the token names a person (subject slot must not carry it)."""
    token = (token or "").lower().strip("'’")
    return token in SUBJECT_IDENTITY_WORDS or normalize_token(token) in SUBJECT_IDENTITY_WORDS


def is_subject_appearance_word(token: str) -> bool:
    """True when the token describes looks (subject zone must not carry it)."""
    token = (token or "").lower().strip("'’")
    return token in SUBJECT_APPEARANCE_WORDS


def is_subject_word(token: str) -> bool:
    """Identity or appearance word owned by the {prompt} placeholder."""
    return is_subject_identity_word(token) or is_subject_appearance_word(token)

DEFAULT_BANNED_ABSTRACTIONS = {
    "atmospheric", "mysterious", "ethereal", "cinematic mood", "neon lighting"
}

DEFAULT_BASE_NEGATIVE = [
    "lowres", "bad anatomy", "bad hands", "missing fingers", "extra fingers",
    "blurry", "watermark", "text", "signature", "worst quality", "deformed"
]

DEFAULT_LIMITS = {
    "positive_min_chars": 180,
    "positive_max_chars": 300,
    "negative_min_tags": 10,
    "negative_max_tags": 20,
}

_LEGACY_LIMIT_KEYS = {
    "positive_min_chars": "positive_min_words",
    "positive_max_chars": "positive_max_words",
    "negative_min_tags": "negative_min_tags",
    "negative_max_tags": "negative_max_tags",
}

DEFAULT_EYE_CONTACT_PATTERNS = [
    r"eye\s*contact",
    r"look\s*into\s*camera",
    r"looking\s*at\s*camera",
    r"looking\s*at\s*viewer",
    r"looking\s*directly\s*at\s*viewer",
    r"looking\s*toward\s*viewer",
    r"direct\s*eye\s*contact",
    r"gaze\s*direct",
    r"gaze\s*(?:fixed\s*)?(?:on|at)\s*(?:the\s*)?(?:camera|viewer)",
    # Russian directives (RU prompts are first-class inputs).
    r"смотрит\s+(?:прямо\s+)?в\s+(?:камеру|зрител)",
    r"взгляд\s+(?:прямо\s+)?в\s+(?:камеру|зрител)",
]

DEFAULT_NAME_PATTERN = r"^\d{3,}_[a-z0-9_]+$"

DEFAULT_QUALITY_FILLER = {
    "masterpiece",
    "best quality",
    "ultra detailed",
    "highly detailed",
    "8k",
    "16k",
    "hdr",
    "absurdres",
    "beautiful",
    "amazing",
    "stunning",
    "gorgeous",
    "elegant",
    "graceful",
    "cartoonish",
    "dramatic lighting",
}

DEFAULT_SPATIAL_PATTERNS = [
    r"in the foreground",
    r"in foreground",
    r"in the middle ground",
    r"in middle ground",
    r"in the background",
    r"in background",
    r"\bforeground\b",
    r"\bbackground\b",
    r"\bbehind\b",
    r"\bbeside\b",
    r"\bnext to\b",
    r"in front of\b",
    r"\babove\b",
    r"\bbelow\b",
    r"to the left\b",
    r"to the right\b",
]

# Layer checks: a profile that forbids lens jargon still owes a shot-type layer.
# `shot` alone is never enough — "shot with friends" is not a camera term.
DEFAULT_SHOT_PATTERNS = [
    r"\blens\b",
    r"\bcamera\b",
    r"close[- ]?up",
    r"\b\d+\s?mm\b",
    r"\bf/\d",
    r"\baperture\b",
    r"\bbokeh\b",
    r"depth of field",
    r"wide angle",
    r"\bmedium shot\b",
    r"\bfull shot\b",
    r"\bwide shot\b",
    r"\bwaist shot\b",
    r"\bcowboy shot\b",
    r"\bportrait\b",
    r"\bupper body\b",
    r"\bfull body\b",
    r"\blower body\b",
    r"\bframing\b",
]

DEFAULT_SHOT_TYPE_PATTERNS = [
    r"\bmedium shot\b",
    r"\bwide shot\b",
    r"\bfull shot\b",
    r"\bwaist shot\b",
    r"close[- ]?up",
    r"\bportrait\b",
    r"full[- ]body",
    r"upper body",
    r"\bfrom side\b",
    r"\bfrom behind\b",
]

DEFAULT_STYLE_PATTERNS = [
    r"photograph",
    r"photoreal",
    r"editorial",
    r"photo shoot",
    r"\bfilm\b",
    r"booru",
    r"anime",
    r"illustration",
    r"painting",
    r"painterly",
    r"\brender\b",
    r"artwork",
    r"\bsketch\b",
    r"\bcanvas\b",
]

DEFAULT_ENVIRONMENT_PATTERNS = [
    r"\broom\b", r"\boffice\b", r"\bstreet\b", r"\bforest\b", r"\bwarehouse\b",
    r"\blab(?:oratory)?\b", r"\bkitchen\b", r"\bbedroom\b", r"\bcorridor\b",
    r"\bdesert\b", r"\btundra\b", r"\bfactory\b", r"\bshop\b", r"\bstudio\b",
    r"\bcathedral\b", r"\bruins?\b", r"\bquarry\b", r"\bmine\b", r"\broof\b",
    r"\balley\b", r"\bgarage\b", r"\bward\b", r"\bhospital\b", r"\bschool\b",
    r"\blibrary\b", r"\bhall\b", r"\byard\b", r"\bfield\b", r"\bgarden\b",
    r"\bapartment\b", r"\bbasement\b", r"\bstation\b", r"\bplatform\b",
    r"\bcafe\b", r"\brestaurant\b", r"\bbar\b", r"\bbeach\b", r"\briver\b",
    r"\bmountain\b", r"\bsnow\b", r"\brain\b", r"\binterior\b",
    r"\bindoors?\b", r"\boutdoors?\b", r"\bsky\b", r"\bwall\b",
    r"\bclutter(?:ed)?\b", r"\bfurniture\b", r"\bbackground\b",
    r"\bshel(?:f|ves)\b", r"\bbookshel(?:f|ves)\b", r"\bdesk\b",
    r"\btable\b", r"\bcounter\b", r"\bbed\b", r"\bchair\b",
    r"\bsofa\b", r"\bfloor\b", r"\bceiling\b", r"\bdoor\b",
    r"\bcurtain(?:s)?\b", r"\bwindow(?:s)?\b",
    r"\brooftop\b", r"\bterrace\b", r"\bbalcony\b", r"\bdeck\b",
    r"\bstage\b", r"\bbackstage\b", r"\bcloset\b", r"\bhallway\b",
    r"\bloby\b", r"\bmuseum\b", r"\bgallery\b", r"\bmirror(?:s)?\b",
    r"\brack(?:s)?\b", r"\blocker(?:s)?\b", r"\bbackdrop(?:s)?\b", r"\bgravel\b",
    r"\bconcrete\b", r"\btile(?:s)?\b", r"\bpillar(?:s)?\b",
    r"\bcolumn(?:s)?\b", r"\bdisplay\b", r"\bfitting\b",
    r"\bcourtyard\b", r"\bplaza\b", r"\bcanopy\b", r"\bpath\b",
    r"\btrail\b", r"\bsidewalk\b", r"\bpavement\b", r"\broad\b",
    r"\brail(?:ing|ings)?\b", r"\btrunk(?:s)?\b", r"\bbooth\b",
    r"\bstall\b", r"\bmarket\b", r"\bawning\b", r"\btent\b",
    r"\bshed\b", r"\bbarn\b", r"\bstable\b", r"\bmeadow\b",
    r"\bwoods\b", r"\blake\b", r"\bpond\b", r"\bsea\b",
    r"\bocean\b", r"\bshore\b", r"\bcoast\b", r"\bcliff\b",
    r"\bcave\b", r"\btunnel\b",
]

DEFAULT_LIGHT_PATTERNS = [
    r"\blight(?:ing)?\b", r"\bsun(?:light)?\b", r"\blamp\b", r"\bwindow\b",
    r"\bshadow\b", r"\bglow\b", r"\bfluorescent\b", r"\bincandescent\b",
    r"\bcandle\b", r"\bneon\b", r"\bmoon(?:light)?\b", r"\bovercast\b",
    r"\bhaze\b", r"\bbacklit\b", r"\bbacklight\b", r"\bspotlight\b",
    r"\bdaylight\b", r"\bdusk\b", r"\bdawn\b", r"\bgolden hour\b",
    r"\bambient\b", r"\btorch\b", r"\bheadlight\b",
    r"\blights?\b", r"\bbulbs?\b", r"\bskylights?\b", r"\bspotlights?\b",
    r"\bcandles?\b", r"\bcandlelights?\b", r"\btorches?\b",
    r"\btorchlights?\b", r"\bfirelight\b", r"\bstarlight\b",
    r"\btwilight\b", r"\bsunset\b", r"\bsunrise\b", r"\boverhead\b",
    r"\bdiffused\b", r"\bharsh\b", r"\bsoft light\b", r"\bwarm light\b",
    r"\bcool light\b", r"\borange light\b", r"\bgolden light\b",
]

OUTFIT_DUPLICATE_THRESHOLD = 0.88


def clean_comment(comment: str) -> str:
    """Normalize a user comment: "-", "—" and blank all mean "no comment".

    The UI writes "-" when the field is left empty, and that literal must not
    be injected into the prompt as if the user had typed it.
    """
    text = (comment or "").strip()
    return "" if text in {"", "-", "—"} else text

# Input states that mean the scene already depicts absence of clothing. The
# converter must preserve that state (base_system HARD RULE 10) instead of
# covering it back up — a common small-model failure on clothed-by-default.
NUDITY_INPUT_PATTERNS = [
    r"\bnude\b",
    r"\bnaked\b",
    r"\btopless\b",
    r"\bbottomless\b",
    r"\bcompletely nude\b",
    r"\bfully nude\b",
    r"\bentirely naked\b",
    r"\bno clothes\b",
    r"\bwithout clothes\b",
    r"\bundressing\b",
    r"\bundressed\b",
    r"\bstripping\b",
    r"\bstripped down\b",
    r"\bexposed (chest|breasts?|nipples?|buttocks|genitals?|crotch)\b",
    r"\bbare (chest|breasts?)\b",
]


INTIMATE_AREA_RE = re.compile(
    r"\b(?:"
    r"breasts?|nipples?|areolas?|cleavage|"
    r"buttocks?|anus|anal|"
    r"vagina|vaginal|vulva|labia|pubic|mons pubis|"
    r"groin|crotch|downblouse|"
    r"topless|bottomless|nude|naked"
    r")\b|"
    r"\b(?:bare|exposed|visible)\s+"
    r"(?:breast|breasts|buttocks?|anus|vagina|vulva|pubic area)\b",
    re.IGNORECASE,
)


def has_intimate_exposure(text: str) -> bool:
    """True only for actual intimate areas, not collarbone/upper chest.

    `chest` alone is deliberately not enough: `collarbone and upper chest` was
    treated as full exposure by the old checker. The same applies to shoulder,
    midriff and thigh.
    """
    return bool(INTIMATE_AREA_RE.search(text or ""))


def input_implies_nudity(prompt: str) -> bool:
    """True when the input scene (prompt or tag cloud) already implies nudity.

    Only the prompt is inspected: a negative tag listing "nude" excludes it,
    it does not assert it.
    """
    text = (prompt or "").lower().replace("_", " ").replace("-", " ")
    return any(re.search(p, text) for p in NUDITY_INPUT_PATTERNS)


def nudity_input_hint(prompt: str) -> str:
    """Prompt injection that keeps a nude input scene nude.

    Empty when the input says nothing about exposure — the hint must not fire
    on clothed scenes, where it would strip existing clothing.
    """
    if not input_implies_nudity(prompt):
        return ""
    return (
        "INPUT STATE: this scene already depicts nudity or absence of clothing. "
        "Keep that exposed state — describe bare skin or the displaced garment — "
        "and never add or restore clothing to cover the intimate areas.\n"
    )

# Layers whose presence is advisory, not blocking. The model in use writes them
# rarely (0/10 style layers in a real run), so a hard rule here only burns
# attempts without changing the output. `layer_check_mode` decides how they are
# treated: soft (report only) / retry_once / strict (reject like any rule).
LAYER_VIOLATION_TYPES = {
    ViolationType.MISSING_SPATIAL_LAYER,
    ViolationType.MISSING_SHOT_LAYER,
    ViolationType.MISSING_STYLE_LAYER,
}

LAYER_CHECK_MODES = {"soft", "retry_once", "strict"}


def _int_setting(name: str, default: int) -> int:
    try:
        return int(_RULES.get(name, default))
    except (TypeError, ValueError):
        return default


def _load_rules_config() -> dict:
    """Load user overrides from config/rules.json; missing file is not an error."""
    if not RULES_FILE.exists():
        return {}
    try:
        return json.loads(RULES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _normalize_limits(raw_limits: dict) -> dict:
    """Merge user limits over defaults, accepting the legacy `*_words` key names."""
    limits = dict(DEFAULT_LIMITS)
    for key, legacy in _LEGACY_LIMIT_KEYS.items():
        if key in raw_limits:
            limits[key] = raw_limits[key]
        elif legacy in raw_limits:
            limits[key] = raw_limits[legacy]
    return limits


_RULES = _load_rules_config()

BANNED_WORDS = set(_RULES.get("banned_words", DEFAULT_BANNED_WORDS))
BANNED_ABSTRACTIONS = set(_RULES.get("banned_abstractions", DEFAULT_BANNED_ABSTRACTIONS))
BASE_NEGATIVE = list(_RULES.get("base_negative", DEFAULT_BASE_NEGATIVE))
LIMITS = _normalize_limits(_RULES.get("limits", {}))
EYE_CONTACT_PATTERNS = list(_RULES.get("eye_contact_patterns", DEFAULT_EYE_CONTACT_PATTERNS))
QUALITY_FILLER = set(_RULES.get("negative_filler", DEFAULT_QUALITY_FILLER))

SPATIAL_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RULES.get("spatial_patterns", DEFAULT_SPATIAL_PATTERNS)]
SHOT_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RULES.get("shot_patterns", DEFAULT_SHOT_PATTERNS)]
SHOT_TYPE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RULES.get("shot_type_patterns", DEFAULT_SHOT_TYPE_PATTERNS)]
STYLE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _RULES.get("style_patterns", DEFAULT_STYLE_PATTERNS)]
ENVIRONMENT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in _RULES.get("environment_patterns", DEFAULT_ENVIRONMENT_PATTERNS)
]
LIGHT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in _RULES.get("light_patterns", DEFAULT_LIGHT_PATTERNS)
]


def _normalize_terms(text: str) -> str:
    """Make booru/underscore tags visible to the prose regexes."""
    return re.sub(r"[_-]+", " ", text or "")


def _compiled_match(patterns: list[re.Pattern], text: str) -> bool:
    normalized = _normalize_terms(text)
    return any(p.search(normalized) for p in patterns)


def check_spatial_layer(text: str) -> bool:
    """Spatial relationship layer present (foreground / behind / beside / ...)."""
    return _compiled_match(SPATIAL_PATTERNS, text)


def check_environment_layer(text: str) -> bool:
    """Environment/place layer with a visible object, surface or space."""
    return _compiled_match(ENVIRONMENT_PATTERNS, text)


def check_light_layer(text: str) -> bool:
    """Light layer present (source/quality/direction)."""
    return _compiled_match(LIGHT_PATTERNS, text)


def check_shot_layer(text: str, camera_terms_to_avoid: Optional[list[str]] = None) -> bool:
    """Shot type / lens layer present, in a form the profile allows.

    Profiles that forbid lens jargon (sdxl_base, booru) only owe a shot-type
    layer, and are checked against their avoid-list as well.
    """
    if camera_terms_to_avoid:
        lowered = _normalize_terms((text or "").lower())
        if any(
            _normalize_terms(term.lower()) in lowered
            for term in camera_terms_to_avoid
        ):
            return False
        return _compiled_match(SHOT_TYPE_PATTERNS, text)
    return _compiled_match(SHOT_PATTERNS, text)


def check_style_layer(text: str) -> bool:
    """Exactly-one-style layer present (photography / booru / painting / ...)."""
    return _compiled_match(STYLE_PATTERNS, text)


def check_negative_specificity(negative: str) -> bool:
    """False when the negative is nothing but the base quality list.

    The base list is the floor; a negative made only of it is a copy of the
    template and says nothing about the scene.
    """
    tags = [t.strip().lower() for t in (negative or "").split(",") if t.strip()]
    if not tags:
        return False
    base = {tag.lower() for tag in BASE_NEGATIVE}
    return any(tag not in base for tag in tags)


def check_outfit_repeat(
    positive: str,
    used_outfits: Optional[list[str]] = None,
    threshold: float = OUTFIT_DUPLICATE_THRESHOLD,
) -> tuple[bool, str]:
    """Compare the clothing layer against the outfits of earlier scenes."""
    from .slot_dedup import normalize_slot, outfit_from_positive, similarity

    if not used_outfits:
        return True, ""

    outfit = outfit_from_positive(positive)
    norm = normalize_slot(outfit)
    if not norm:
        return True, ""

    used_norm_set = {normalize_slot(u) for u in used_outfits if u}
    if norm in used_norm_set:
        return False, f"Outfit '{outfit}' repeats an earlier scene"
    for used_norm in used_norm_set:
        if similarity(norm, used_norm) >= threshold:
            return False, f"Outfit '{outfit}' repeats an earlier scene"
    return True, ""


def is_forbidden_tag(tag: str) -> bool:
    """True when a negative tag breaks the ban lists or is quality filler.

    Phrases are matched as substrings (token matching cannot see multi-word bans
    like "black hair"), single words on normalised tokens (so `1girl` is caught).
    """
    tokens = normalize_tokens(tag)
    haystack = re.sub(r"\s+", " ", tag.lower())

    if any(word in tokens for word in BANNED_WORDS if " " not in word):
        return True
    if any(phrase in haystack for phrase in BANNED_WORDS if " " in phrase):
        return True
    if any(phrase in haystack for phrase in BANNED_ABSTRACTIONS):
        return True
    if any(filler in haystack for filler in QUALITY_FILLER):
        return True

    return False

PLACEHOLDER_START = "{prompt}, "


def strip_placeholder(text: str) -> str:
    """Description part of a positive: everything after `{prompt}, `.

    Length limits apply to the description only — the placeholder is a constant
    substitution token the user replaces with the subject later. Matching is
    case-insensitive so a model's `{PROMPT}, ` is not counted as content.
    """
    if text.lower().startswith(PLACEHOLDER_START.lower()):
        return text[len(PLACEHOLDER_START):]
    return text


def description_length(text: str) -> int:
    """Character count of the description part of a positive prompt."""
    return len(strip_placeholder(text).strip())

NAME_PATTERN = re.compile(_RULES.get("name_pattern", DEFAULT_NAME_PATTERN))

MAX_REASK_ATTEMPTS = _int_setting("max_reask_attempts", 1)

LAYER_CHECK_MODE = str(_RULES.get("layer_check_mode", "soft")).strip().lower()
if LAYER_CHECK_MODE not in LAYER_CHECK_MODES:
    LAYER_CHECK_MODE = "soft"


def _report(violations: RuleViolations, violation_type: ViolationType, message: str) -> None:
    """Add a violation as blocking or soft, depending on `layer_check_mode`."""
    if violation_type in LAYER_VIOLATION_TYPES and LAYER_CHECK_MODE != "strict":
        violations.add_soft(violation_type, message)
    else:
        violations.add(violation_type, message)


def blocking_violations(violations: RuleViolations) -> RuleViolations:
    """Violations that must stop a scene (soft ones are excluded)."""
    result = RuleViolations()
    for v in violations.violations:
        if v.value in violations.details:
            result.add(v, violations.details[v.value])
    return result


def soft_violations(violations: RuleViolations) -> RuleViolations:
    result = RuleViolations()
    for v in violations.soft_violations:
        if v.value in violations.soft_details:
            result.add_soft(v, violations.soft_details[v.value])
    return result


def normalize_token(token: str) -> str:
    token_lower = token.lower().strip()
    numbers_removed = re.sub(r"\d+", '', token_lower)
    # Possessives must fold onto the base form: "girl's" -> "girls", which the
    # inflection table below then maps to "girl".
    return numbers_removed.replace("'", "").replace("\u2019", "")


# Banned words whose plural/possessive forms must also be caught. Explicit per
# word on purpose: a blanket plural rule would ban legitimate tags such as
# "shorts" (from "short") or "tights".
BANNED_INFLECTIONS = {
    "woman": ("women",),
    "girl": ("girls",),
    "lady": ("ladies",),
    "person": ("persons", "people"),
    "human": ("humans",),
    "female": ("females",),
    "man": ("men", "mans", "man's"),
    "male": ("males",),
    "boy": ("boys", "boy's"),
    "guy": ("guys",),
    "blonde": ("blondes",),
    "brunette": ("brunettes",),
    "redhead": ("redheads",),
    "child": ("children",),
}


_BANNED_FORMS_CACHE: set | None = None


def banned_word_forms() -> set:
    """Banned words plus their inflections, rebuilt from the live ban list.

    Cached: `is_banned_token` runs per token over every sanitized prompt and
    rebuilding the set each time is O(tokens * ban-list). The cache resets on
    hot-reload (the module is re-executed in place).
    """
    global _BANNED_FORMS_CACHE
    if _BANNED_FORMS_CACHE is None:
        forms = set(BANNED_WORDS)
        for word, inflections in BANNED_INFLECTIONS.items():
            if word in forms:
                forms.update(inflections)
        _BANNED_FORMS_CACHE = forms
    return _BANNED_FORMS_CACHE


def is_banned_token(token: str) -> bool:
    """True when a single token is a banned word or an inflection of one."""
    forms = banned_word_forms()
    token_lower = token.lower()
    return token_lower in forms or normalize_token(token_lower) in forms


def normalize_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    normalized = set()
    for word in words:
        normalized.add(word)
        normalized.add(normalize_token(word))
    return normalized


def check_placeholder_start(positive: str) -> tuple[bool, str]:
    if positive.lower().startswith(PLACEHOLDER_START.lower()):
        return True, ""
    return False, f"Positive must start with '{PLACEHOLDER_START}'"


def check_banned_words(text: str) -> tuple[bool, list[str]]:
    """Single words are matched on normalised tokens, phrases as substrings.

    Token matching alone misses digit-glued forms (`1girl` -> `girl`) and
    inflections (`girls`, `women`, `girl's`), phrases are never equal to a
    single token, so both strategies are needed.
    """
    normalized = normalize_tokens(text)
    forms = banned_word_forms()
    found = [w for w in forms if " " not in w and w in normalized]

    haystack = re.sub(r"\s+", " ", text.lower())
    found += [w for w in BANNED_WORDS if " " in w and w in haystack]

    return len(found) == 0, found


def check_abstractions(text: str) -> tuple[bool, list[str]]:
    text_lower = text.lower()
    found = [a for a in BANNED_ABSTRACTIONS if a in text_lower]
    return len(found) == 0, found


def check_prompt_length(
    text: str,
    min_chars: Optional[int] = None,
    max_chars: Optional[int] = None
) -> tuple[bool, int]:
    """Positive length in characters of the description part (without the placeholder)."""
    if min_chars is None:
        min_chars = LIMITS["positive_min_chars"]
    if max_chars is None:
        max_chars = LIMITS["positive_max_chars"]

    count = description_length(text)
    return min_chars <= count <= max_chars, count


def check_negative_length(
    negative: str,
    min_tags: Optional[int] = None,
    max_tags: Optional[int] = None
) -> tuple[bool, int]:
    if min_tags is None:
        min_tags = LIMITS["negative_min_tags"]
    if max_tags is None:
        max_tags = LIMITS["negative_max_tags"]

    tags = [t.strip() for t in negative.split(",") if t.strip()]
    count = len(tags)
    return min_tags <= count <= max_tags, count


def check_eye_contact(text: str) -> bool:
    patterns = EYE_CONTACT_PATTERNS
    text_lower = _normalize_terms(text.lower())
    return any(re.search(p, text_lower) for p in patterns)


def check_name_pattern(name: str) -> bool:
    return bool(NAME_PATTERN.match(name))


_NAME_STYLE_WORDS = {
    "photorealistic", "photoreal", "documentary", "cinematic",
    "masterpiece", "beautiful", "realistic", "hyperrealistic",
}
# Single source of truth for generic words that must not become name tokens.
# The generator's name builder and `check_name_content` share it; style words
# are included because names forbid them too (see NAME_STYLE_WORDS).
NAME_STOPWORDS = {
    "the", "and", "with", "from", "into", "over", "under", "while",
    "this", "that", "scene", "image", "photo", "prompt", "wearing",
    "around", "through", "against", "very", "onto", "of", "a", "an",
    "at", "in", "on", "to", "by", "for", "as", "near", "next",
    "photorealistic", "photoreal", "documentary", "cinematic",
}


def check_name_content(name: str, text: str, evidence: str = "") -> tuple[bool, str]:
    """Require meaningful overlap between the name and the final positive."""
    raw_tokens = [
        token for token in re.split(r"[^a-z0-9]+", (name or "").lower())
        if len(token) > 2 and not token.isdigit()
    ]
    if any(token in _NAME_STYLE_WORDS for token in raw_tokens):
        return False, "Scene name contains a style or quality word"
    tokens = [token for token in raw_tokens if token not in NAME_STOPWORDS]
    if not tokens:
        return False, "Scene name has no meaningful words"
    low = f"{text or ''} {evidence or ''}".lower()
    overlap = [token for token in tokens if token in low]
    if not overlap:
        return False, "Scene name does not match the positive prompt"
    return True, ""


_WORLD_TERMS = {
    "fantasy": {
        "mage", "wizard", "sorcerer", "knight", "priest", "paladin", "elf",
        "dwarf", "robe", "cloak", "cathedral", "castle", "temple", "rune",
        "staff", "sword", "candle", "torch", "throne", "dragon",
    },
    "cyberpunk": {
        "cyber", "cyberpunk", "neon", "led", "visor", "skyscraper", "chrome",
        "hologram", "android", "cyborg", "hacker", "implant", "synth",
        "megacity", "datapad",
    },
    "modern": {
        "office", "apartment", "street", "car", "phone", "laptop", "cafe",
        "hospital", "school", "supermarket", "subway", "sidewalk",
    },
    "historical": {
        "1950s", "1980s", "trench", "metro", "noir", "vintage", "soviet",
        "victorian", "medieval", "wagon", "steam", "typewriter",
    },
    "post-apocalyptic": {
        "wasteland", "ruins", "bunker", "scavenger", "rust", "radiation",
        "survivor", "derelict", "apocalypse",
    },
}
_ROLE_PLACE_HINTS = {
    "nurse": {"hospital", "ward", "clinic", "medical", "patient"},
    "doctor": {"hospital", "clinic", "ward", "medical"},
    "mechanic": {"garage", "workshop", "repair", "engine", "car"},
    "chef": {"kitchen", "restaurant", "bakery", "counter"},
    "baker": {"bakery", "kitchen", "counter", "oven"},
    "detective": {"office", "metro", "street", "apartment", "crime"},
    "mage": {"cathedral", "castle", "temple", "ruins", "forest", "tower"},
    "wizard": {"cathedral", "castle", "temple", "ruins", "forest", "tower"},
    "knight": {"castle", "battlefield", "courtyard", "forest"},
    "librarian": {"library", "archive", "shelves", "books"},
    "astrologer": {"observatory", "desert", "temple", "rooftop"},
    "engineer": {"factory", "lab", "warehouse", "plant", "workbench", "workshop"},
}

_ROLE_STOPWORDS = {
    "the", "and", "with", "from", "into", "over", "under", "while", "a",
    "an", "of", "in", "on", "at", "to", "for", "as",
}


def normalize_world(value: str) -> str:
    low = (value or "").strip().lower().replace("_", "-")
    if low in _WORLD_TERMS:
        return low
    if low in {"sci-fi", "sci fi", "scifi", "science-fiction", "science fiction"}:
        return "cyberpunk"
    if low in {"postapocalyptic", "post apocalypse", "post-apocalypse", "post apocalyptic"}:
        return "post-apocalyptic"
    return low


_WORLD_STRONG_TERMS = {
    "fantasy": {
        "mage", "wizard", "sorcerer", "knight", "paladin", "elf", "dwarf",
        "cathedral", "castle", "rune", "staff", "sword", "dragon", "throne",
    },
    "cyberpunk": {
        "cyber", "cyberpunk", "skyscraper", "chrome", "hologram", "android",
        "cyborg", "hacker", "synth", "megacity", "datapad",
    },
    "modern": {
        "office", "apartment", "laptop", "hospital", "school",
        "supermarket", "subway", "sidewalk", "smartphone",
    },
    "historical": {
        "1950s", "1980s", "victorian", "medieval", "soviet", "typewriter",
        "steam", "wagon", "noir",
    },
    "post-apocalyptic": {
        "wasteland", "bunker", "scavenger", "radiation", "apocalypse",
        "derelict", "survivor",
    },
}


def _world_scores(*texts: str) -> dict[str, int]:
    scores: dict[str, int] = {}
    for text in texts:
        words = set(re.findall(r"[a-z0-9'-]+", (text or "").lower().replace("_", " ")))
        for world, terms in _WORLD_TERMS.items():
            scores[world] = scores.get(world, 0) + len(words & terms)
    return scores


def infer_world(*texts: str) -> str:
    scores = _world_scores(*texts)
    if not scores or max(scores.values()) == 0:
        return ""
    # Deterministic tie-break: alphabetical world name, independent of the
    # dictionary order (previously fantasy always won a tie by accident).
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[0][0]


def role_tokens(role: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9'-]+", (role or "").lower())
        if len(token) > 2 and token not in _ROLE_STOPWORDS
    ]


def check_role_in_positive(role: str, positive: str) -> tuple[bool, str]:
    tokens = role_tokens(role)
    if not tokens:
        return True, ""
    low = (positive or "").lower()
    if any(token in low for token in tokens):
        return True, ""
    return False, "ROLE is missing from POSITIVE"


def check_role_place_coherence(role: str, positive: str) -> tuple[bool, str]:
    tokens = role_tokens(role)
    low = (positive or "").lower()
    for role_word, places in _ROLE_PLACE_HINTS.items():
        if role_word not in tokens:
            continue
        if not any(place in low for place in places):
            return False, f"ROLE={role_word} has no matching place in POSITIVE"
    return True, ""


def check_world_coherence(world: str, positive: str) -> tuple[bool, str]:
    world = normalize_world(world)
    if not world or world in {"other", "hybrid", "anime"}:
        return True, ""
    scores = _world_scores(positive)
    detected = infer_world(positive)
    if not detected or detected == world:
        return True, ""
    # Only report a hard conflict when the detected world has strong vocabulary:
    # a single ambiguous word ("neon" in a modern scene) must not reject it.
    words = set(re.findall(r"[a-z0-9'-]+", (positive or "").lower().replace("_", " ")))
    strong = words & _WORLD_STRONG_TERMS.get(detected, set())
    if not strong and scores.get(detected, 0) < 2:
        return True, ""
    return False, f"WORLD={world} conflicts with detected {detected}"


def check_name_world(name: str, world: str) -> tuple[bool, str]:
    world = normalize_world(world)
    if not world or world in {"other", "hybrid"}:
        return True, ""
    words = set(re.findall(r"[a-z0-9'-]+", (name or "").lower().replace("_", " ")))
    conflicts = [
        other
        for other, terms in _WORLD_TERMS.items()
        if other != world and words & terms
    ]
    if conflicts:
        return False, f"NAME contains {conflicts[0]} terms, but WORLD={world}"
    return True, ""


def verify_scene(
    scene: dict,
    positive: str = None,
    negative: str = None,
    used_outfits: Optional[list[str]] = None,
    camera_terms_to_avoid: Optional[list[str]] = None,
    require_exposure: bool = False,
    require_environment: bool = False,
    require_light: bool = False,
    require_name_content: bool = False,
    name_evidence: str = "",
    role: str = "",
    world: str = "",
    require_role: bool = False,
    require_world: bool = False,
    used_exposure_areas: Optional[list[str] | set[str]] = None,
) -> RuleViolations:
    """Validate one scene.

    Layer violations (spatial / shot / style) are reported through `_report`, so
    they become soft or blocking according to `layer_check_mode`. Everything else
    is always blocking.
    """
    violations = RuleViolations()

    positive = positive or scene.get("positive", "")
    negative = negative or scene.get("negative", "")
    
    ok, msg = check_placeholder_start(positive)
    if not ok:
        violations.add(ViolationType.PLACEHOLDER_START, msg)
    
    ok, found = check_banned_words(positive)
    if not ok:
        violations.add(ViolationType.BANNED_WORDS, f"Found: {', '.join(found)}")
    
    ok, found = check_banned_words(negative)
    if not ok:
        violations.add(ViolationType.BANNED_WORDS, f"Found in negative: {', '.join(found)}")
    
    ok, found = check_abstractions(positive)
    if not ok:
        violations.add(ViolationType.ABSTRACTIONS, f"Found: {', '.join(found)}")
    
    ok, count = check_prompt_length(positive)
    if not ok:
        violations.add(
            ViolationType.PROMPT_LENGTH,
            f"Length {count} chars, required {LIMITS['positive_min_chars']}-{LIMITS['positive_max_chars']}"
        )
    
    ok, count = check_negative_length(
        negative,
        min_tags=LIMITS["negative_min_tags"],
        max_tags=LIMITS["negative_max_tags"],
    )
    if not ok:
        violations.add(
            ViolationType.NEGATIVE_LENGTH,
            f"Tag count {count}, required {LIMITS['negative_min_tags']}-{LIMITS['negative_max_tags']}"
        )
    
    if not check_eye_contact(positive):
        violations.add(ViolationType.NO_EYE_CONTACT, "No eye contact directive found")

    if not check_spatial_layer(positive):
        _report(
            violations,
            ViolationType.MISSING_SPATIAL_LAYER,
            "No spatial relationship words (in the foreground, behind, beside, ...)"
        )

    if not check_shot_layer(positive, camera_terms_to_avoid):
        _report(
            violations,
            ViolationType.MISSING_SHOT_LAYER,
            "No shot type / lens layer (e.g. 'medium shot with 35mm lens')"
        )

    if not check_style_layer(positive):
        _report(
            violations,
            ViolationType.MISSING_STYLE_LAYER,
            "No visual style layer (e.g. 'professional editorial photography')"
        )

    if not check_negative_specificity(negative):
        violations.add(
            ViolationType.NEGATIVE_TEMPLATE,
            "Negative repeats the base list only; add tags that are opposite to this scene"
        )

    outfit_ok, outfit_msg = check_outfit_repeat(positive, used_outfits)
    if not outfit_ok:
        violations.add(ViolationType.OUTFIT_REPEAT, outfit_msg)

    if require_exposure and not has_intimate_exposure(positive):
        violations.add(
            ViolationType.EXPOSURE_MISSING,
            "No intimate exposure: show breasts, buttocks, pubic area/vulva/"
            "vagina or anus; collarbone/upper chest/thigh alone do not count",
        )

    if used_exposure_areas:
        from .slot_dedup import exposure_area_from_positive, exposure_areas_from_positive

        current_areas = exposure_areas_from_positive(positive)
        if not current_areas:
            area = exposure_area_from_positive(positive)
            if area and area != "multiple":
                current_areas = {area}
        repeated = sorted(
            current_areas & {str(area) for area in used_exposure_areas if area}
        )
        if repeated:
            violations.add(
                ViolationType.EXPOSURE_REPEAT,
                f"Exposure area(s) {', '.join(repeated)} already used in an earlier scene",
            )

    if require_environment and not check_environment_layer(positive):
        violations.add(
            ViolationType.MISSING_ENVIRONMENT,
            "No environment layer: add a visible place, surface or object",
        )
    if require_light and not check_light_layer(positive):
        violations.add(
            ViolationType.MISSING_LIGHT,
            "No light layer: name a light source and its direction/quality",
        )

    name = scene.get("name", "")
    if not check_name_pattern(name):
        violations.add(ViolationType.NAME_PATTERN, f"Name '{name}' doesn't match NNNN_theme_location_action")
    if require_name_content and name:
        name_ok, name_msg = check_name_content(
            name, positive, scene.get("name_evidence", "") or name_evidence
        )
        if not name_ok:
            violations.add(ViolationType.NAME_CONTENT_MISMATCH, name_msg)

    role_value = role or scene.get("role", "")
    world_value = normalize_world(world or scene.get("world", ""))
    if not world_value:
        world_value = infer_world(role_value, name, positive)

    if require_role and role_value:
        role_ok, role_msg = check_role_in_positive(role_value, positive)
        if not role_ok:
            violations.add(ViolationType.ROLE_MISSING, role_msg)
        place_ok, place_msg = check_role_place_coherence(role_value, positive)
        if not place_ok:
            violations.add(ViolationType.SCENE_INCOHERENT, place_msg)

    if require_world and world_value:
        world_ok, world_msg = check_world_coherence(world_value, positive)
        if not world_ok:
            violations.add(ViolationType.SCENE_INCOHERENT, world_msg)
        if name:
            name_ok, name_msg = check_name_world(name, world_value)
            if not name_ok:
                violations.add_soft(ViolationType.NAME_WORLD_CONFLICT, name_msg)

    return violations


def build_violations_message(violations: RuleViolations, include_soft: bool = False) -> str:
    """Human-readable list of violations for the model / the UI.

    Soft (layer) violations are excluded by default: they must not steer a
    re-ask. Pass `include_soft=True` for reporting.
    """
    if not violations.has_violations and not (include_soft and violations.has_soft_violations):
        return ""
    lines = ["Rule violations detected:"]
    for v in violations.violations:
        if v.value in violations.details:
            lines.append(f"  - {v.value}: {violations.details[v.value]}")
    if include_soft:
        for v in violations.soft_violations:
            if v.value in violations.soft_details:
                lines.append(f"  - {v.value}: {violations.soft_details[v.value]}")
    return "\n".join(lines)