"""Deterministic repair of cheap, mandatory SDXL layers.

Small local models routinely write a good scene but drop `medium shot`,
`photorealistic`, a spatial phrase or a gaze clause. Asking again costs one
full local inference and often produces the same omission. This module adds
only cheap structural tokens and trims scene-specific prose so the mandatory
tail survives the length limit.
"""

import re
from typing import Optional

from .preprocessing import sanitize_negative, sanitize_positive
from .rules import (
    BASE_NEGATIVE,
    check_environment_layer,
    check_eye_contact,
    check_light_layer,
    check_shot_layer,
    check_spatial_layer,
    check_style_layer,
    strip_placeholder,
)

DEFAULT_STYLE = {
    "photoreal": "photorealistic",
    "sdxl_base": "photorealistic",
    "anime_booru": "anime",
    "hybrid": "digital painting",
    "nsfw": "photorealistic",
}


def _is_mandatory_segment(segment: str) -> bool:
    """True for a layer that must survive length trimming."""
    low = (segment or "").strip()
    if not low:
        return True
    return bool(
        check_environment_layer(low)
        or check_light_layer(low)
        or check_eye_contact(low)
        or check_shot_layer(low)
        or check_spatial_layer(low)
        or check_style_layer(low)
    )


def _char_trim(text: str, limit: int) -> str:
    """Last-resort cut on a comma/word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    comma = cut.rfind(", ")
    if comma >= int(limit * 0.6):
        cut = cut[:comma]
    else:
        space = cut.rfind(" ")
        if space > 0:
            cut = cut[:space]
    return cut.strip(" ,")


def _trim_description(text: str, limit: int) -> str:
    """Fit the description into `limit`, decorative details first.

    The old cut removed from the tail, which dropped environment, light, gaze,
    shot and style before decorative clothing prose. Mandatory segments (and
    the first two core segments: ROLE and clothing) are kept; the remaining
    descriptive segments are dropped from the end until the text fits.
    """
    if len(text) <= limit:
        return text
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) <= 1:
        return _char_trim(text, limit)

    protected = [
        i < 2 or _is_mandatory_segment(part) for i, part in enumerate(parts)
    ]
    kept = list(parts)
    flags = list(protected)
    while len(", ".join(kept)) > limit:
        idx = next(
            (i for i in range(len(kept) - 1, -1, -1) if not flags[i]),
            None,
        )
        if idx is None:
            break
        kept.pop(idx)
        flags.pop(idx)
    result = ", ".join(kept)
    if len(result) <= limit:
        return result
    return _char_trim(result, limit)


def _remove_negative_leaks(description: str) -> str:
    for tag in BASE_NEGATIVE:
        if " " in tag:
            description = re.sub(re.escape(tag), "", description, flags=re.IGNORECASE)
        else:
            description = re.sub(
                rf"\b{re.escape(tag)}\b", "", description, flags=re.IGNORECASE
            )
    return re.sub(r",\s*,+", ",", description).strip(" ,")


def _insert_gaze(text: str, gaze: str = "direct eye contact with viewer") -> str:
    """Insert a missing gaze after clothing/action, never before the clothing layer.

    Putting the gaze first used to hide the outfit from `outfit_from_positive`
    and made outfit de-duplication silently impossible for those scenes.
    """
    parts = [segment.strip() for segment in text.split(",") if segment.strip()]
    if not parts:
        return gaze
    parts.insert(min(2, len(parts)), gaze)
    return ", ".join(parts)


_AREA_WORDS = {
    "breasts": "one breast",
    "buttocks": "the buttocks",
    "pubic": "the pubic area",
    "vagina": "the vagina",
    "anus": "the anus",
    "full_nudity": "the body",
}

_METHOD_TEMPLATES = {
    "breasts": {
        "fastening_open": [
            "with the garment unbuttoned to expose one breast",
            "with the buttons undone and the shirt falling open, one breast bare",
        ],
        "neckline_lowered": [
            "with the neckline pulled down to expose one breast",
            "with the collar tugged low, one breast slipping free",
        ],
        "strap_slip": [
            "with a strap slipped off the shoulder to expose one breast",
            "with one shoulder bare and the strap hanging loose, a breast exposed",
        ],
        "pulled_aside": [
            "with the garment pulled aside to expose one breast",
            "with the fabric held aside, one breast uncovered",
        ],
        "wet_fabric": [
            "with the wet fabric clinging to expose one breast",
            "with the soaked cloth translucent and one breast visible",
        ],
        "torn_seam": [
            "with a torn seam exposing one breast",
            "with the ripped side seam gaping, one breast exposed",
        ],
        "other": [
            "with one breast exposed",
            "with a breast bare in the open",
        ],
    },
    "buttocks": {
        "fastening_open": [
            "with the garment unbuttoned to expose the buttocks",
            "with the back seam open and the buttocks bare",
        ],
        "neckline_lowered": [
            "with the garment pulled down to expose the buttocks",
            "with the waistband rolled low, the buttocks exposed",
        ],
        "pulled_aside": [
            "with the garment pulled aside to expose the buttocks",
            "with the fabric held aside, the buttocks uncovered",
        ],
        "wet_fabric": [
            "with the wet fabric clinging to expose the buttocks",
            "with the soaked cloth translucent and the buttocks visible",
        ],
        "torn_seam": [
            "with a torn seam exposing the buttocks",
            "with the ripped back seam gaping, the buttocks exposed",
        ],
        "other": [
            "with the buttocks exposed",
            "with the buttocks bare in the open",
        ],
    },
    "pubic": {
        "fastening_open": [
            "with the garment unbuttoned to expose the pubic area",
            "with the front open and the pubic area bare",
        ],
        "neckline_lowered": [
            "with the garment pulled down to expose the pubic area",
            "with the waistband rolled low, the pubic area exposed",
        ],
        "pulled_aside": [
            "with the garment pulled aside to expose the pubic area",
            "with the fabric held aside, the pubic area uncovered",
        ],
        "torn_seam": [
            "with a torn seam exposing the pubic area",
            "with the ripped front seam gaping, the pubic area exposed",
        ],
        "other": [
            "with the pubic area exposed",
            "with the pubic area bare in the open",
        ],
    },
    "vagina": {
        "pulled_aside": [
            "with the garment pulled aside to expose the vagina",
            "with the fabric held aside, the vulva exposed",
        ],
        "torn_seam": [
            "with a torn seam exposing the vagina",
            "with the ripped seam gaping, the vulva visible",
        ],
        "other": [
            "with the vagina exposed",
            "with the vulva bare in the open",
        ],
    },
    "anus": {
        "pulled_aside": [
            "with the garment pulled aside to expose the anus",
            "with the fabric held aside, the anus uncovered",
        ],
        "torn_seam": [
            "with a torn seam exposing the anus",
            "with the ripped seam gaping, the anus visible",
        ],
        "other": [
            "with the anus exposed",
            "with the anus bare in the open",
        ],
    },
    "full_nudity": {
        "other": [
            "fully nude",
            "completely naked",
            "bare from head to toe",
            "without a stitch of clothing",
        ],
    },
}


def _choose_exposure(
    positive: str,
    used_areas: set[str],
    used_methods: set[str],
) -> str:
    """Pick an unused intimate area/method phrase for the NSFW profile.

    This is not a synonym for "always breasts": the old fallback produced the
    same `with one breast exposed` tail in five scenes. The choice follows the
    garment/action and is constrained by the ledger of accepted scenes.
    """
    text = (positive or "").lower()
    if any(word in text for word in ("skirt", "dress", "apron", "gown", "robe")):
        area_order = ["buttocks", "pubic", "breasts", "vagina", "anus"]
        method_order = ["pulled_aside", "neckline_lowered", "torn_seam", "other"]
    elif any(word in text for word in ("pants", "jeans", "shorts", "trousers", "leggings", "overalls", "overall")):
        area_order = ["pubic", "buttocks", "breasts", "vagina", "anus"]
        method_order = ["pulled_aside", "fastening_open", "torn_seam", "other"]
    elif any(word in text for word in ("bikini", "lingerie", "underwear", "swimsuit", "tankini")):
        area_order = ["breasts", "buttocks", "pubic", "vagina", "anus"]
        method_order = ["strap_slip", "pulled_aside", "wet_fabric", "other"]
    else:
        area_order = ["breasts", "buttocks", "pubic", "vagina", "anus"]
        method_order = [
            "fastening_open", "neckline_lowered", "strap_slip",
            "pulled_aside", "wet_fabric", "torn_seam", "other",
        ]

    area = next(
        (candidate for candidate in area_order if candidate not in used_areas),
        "full_nudity" if "full_nudity" not in used_areas else area_order[0],
    )
    methods = _METHOD_TEMPLATES.get(area, _METHOD_TEMPLATES["breasts"])
    method = next(
        (candidate for candidate in method_order if candidate not in used_methods and candidate in methods),
        next(iter(methods)),
    )
    phrases = methods.get(method, methods[next(iter(methods))])
    if isinstance(phrases, str):
        return phrases
    import hashlib

    digest = hashlib.md5(positive.encode("utf-8")).hexdigest()
    return phrases[int(digest, 16) % len(phrases)]


def normalize_positive_phrases(positive: str) -> str:
    """Collapse duplicate segments and accidental doubled words."""
    segments = [s.strip() for s in (positive or "").split(",")]
    seen: set[str] = set()
    kept: list[str] = []
    for seg in segments:
        key = re.sub(r"\s+", " ", seg.lower())
        if not key or key in {"from", "with", "and"} or key in seen:
            continue
        seen.add(key)
        kept.append(seg)
    result = ", ".join(kept)
    result = re.sub(r"\b(\w+)\s+\1\b", r"\1", result, flags=re.I)
    result = re.sub(
        r"\bfrom,\s*(?=(?:warm|soft|bright|cool|cold|orange|neon|candle|sun|moon)\b)",
        "",
        result,
        flags=re.I,
    )
    return result


def _insert_exposure(description: str, phrase: str) -> str:
    """Insert an exposure phrase after the first clothing segment."""
    from .slot_dedup import GARMENT_WORDS

    segments = [s.strip() for s in description.split(",") if s.strip()]
    insert_at = 1
    for i, seg in enumerate(segments[1:], start=1):
        tokens = set(re.findall(r"[a-z]+", seg.lower()))
        if tokens & GARMENT_WORDS:
            insert_at = i + 1
            break
    segments.insert(insert_at, phrase)
    return ", ".join(segments)


def repair_positive_layers(
    positive: str,
    profile: dict | None,
    max_chars: int | None = None,
    used_exposure_areas: Optional[list[str] | set[str]] = None,
    used_exposure_methods: Optional[list[str] | set[str]] = None,
) -> str:
    """Return a valid, length-bounded positive with mandatory cheap layers."""
    profile = profile or {}
    avoid = profile.get("camera_terms_to_avoid") or None
    description = _remove_negative_leaks(strip_placeholder(positive or ""))
    if not description.strip() or description.strip().lower() in {"{prompt}", "{prompt},"}:
        # An empty answer must stay empty: fabricating gaze/spatial/shot/style
        # layers here turned a failed LLM call into a synthetic valid scene.
        return ""
    for term in avoid or []:
        if term.strip():
            description = re.sub(
                re.escape(term), "", description, flags=re.IGNORECASE
            )
    description = re.sub(r",\s*,+", ",", description).strip(" ,")
    description = normalize_positive_phrases(description)
    if not description.strip():
        return ""

    if not check_eye_contact(description):
        description = _insert_gaze(description)

    additions: list[str] = []
    # Exposure is scene content, but a small model often ignores the mandatory
    # area rule. Repair it only when no intimate area is present at all; a
    # repeated area must be fixed by the re-ask/AREA FOCUS, not by appending a
    # second exposure phrase.
    exposure_addition = ""
    if profile.get("id") == "nsfw":
        from .slot_dedup import exposure_area_from_positive

        existing_area = exposure_area_from_positive(description)
        used_areas = set(used_exposure_areas or [])
        used_methods = set(used_exposure_methods or [])
        if not existing_area:
            exposure_addition = _choose_exposure(
                description, used_areas, used_methods
            )

    if exposure_addition:
        description = _insert_exposure(description, exposure_addition)

    if not check_spatial_layer(description):
        additions.append("in the foreground")
    if not check_shot_layer(description, avoid):
        additions.append("medium shot")
    if not check_style_layer(description):
        additions.append(DEFAULT_STYLE.get(profile.get("id", ""), "photorealistic"))

    from . import rules as rules_module

    if max_chars is None:
        max_chars = int(rules_module.LIMITS["positive_max_chars"])
    min_chars = int(rules_module.LIMITS["positive_min_chars"])

    if additions:
        suffix = ", " + ", ".join(additions)
        room = max(0, int(max_chars) - len(suffix))
        description = _trim_description(description, room)
        description = description.rstrip(" ,") + suffix
    else:
        description = _trim_description(description, int(max_chars))

    # Gemma often lands just under the minimum (166-178 chars). Pad with
    # concrete visual texture rather than a quality adjective.
    for detail in (
        "natural fabric folds and visible material texture",
        "subtle contact shadows and edge highlights",
        "small scuffs and worn edges on nearby surfaces",
        "a few loose strands and fine dust catching the light",
    ):
        if len(description) >= min_chars:
            break
        addition = ", " + detail
        if len(description) + len(addition) <= int(max_chars):
            description += addition

    repaired, _ = sanitize_positive("{prompt}, " + description)
    return repaired


def _has_word(text: str, *words: str) -> bool:
    """Whole-word search: 'day' must not match inside 'birthday'."""
    return any(re.search(rf"\b{re.escape(word)}\b", text) for word in words)


_INDOOR_WORDS = (
    "indoor",
    "indoors",
    "inside",
    "interior",
    "room",
    "office",
    "warehouse",
    "lab",
    "corridor",
    "hall",
    "kitchen",
    "bedroom",
    "studio",
    "clinic",
    "hospital",
    "classroom",
    "library",
    "cafe",
    "restaurant",
    "bar",
)
_OUTDOOR_WORDS = (
    "outdoor",
    "outdoors",
    "outside",
    "street",
    "forest",
    "field",
    "garden",
    "beach",
    "river",
    "mountain",
    "park",
    "road",
    "bridge",
    "rooftop",
)
_DAYTIME_WORDS = (
    "day",
    "daytime",
    "daylight",
    "sunlight",
    "sunny",
    "morning",
    "noon",
    "midday",
    "afternoon",
    "dawn",
    "dusk",
    "evening",
    "sunset",
    "twilight",
)
_NIGHTTIME_WORDS = (
    "night",
    "midnight",
    "nighttime",
    "darkness",
    "moonlight",
    "moonlit",
)


def is_indoor(text: str) -> bool:
    return _has_word((text or "").lower(), *_INDOOR_WORDS)


def is_outdoor(text: str) -> bool:
    return _has_word((text or "").lower(), *_OUTDOOR_WORDS)


def is_daytime(text: str) -> bool:
    return _has_word((text or "").lower(), *_DAYTIME_WORDS)


def is_nighttime(text: str) -> bool:
    return _has_word((text or "").lower(), *_NIGHTTIME_WORDS)


def remove_negative_contradictions(negative: str, positive: str) -> str:
    """Drop negative tags that exclude the scene already shown in POSITIVE."""
    low = (positive or "").lower()
    indoor = is_indoor(low)
    outdoor = is_outdoor(low)
    daytime = is_daytime(low)
    nighttime = is_nighttime(low)

    tags = [tag.strip() for tag in (negative or "").split(",") if tag.strip()]
    kept = []
    for tag in tags:
        low_tag = tag.lower()
        if indoor and low_tag in {"indoors", "indoor", "inside"}:
            continue
        if outdoor and low_tag in {"outdoors", "outdoor", "outside"}:
            continue
        if daytime and low_tag in {"daylight", "daytime", "sunlight", "bright daylight", "bright sunlight"}:
            continue
        if nighttime and low_tag in {"night", "nighttime", "darkness"}:
            continue
        kept.append(tag)

    from .slot_dedup import exposure_area_from_positive

    if exposure_area_from_positive(positive):
        nudity_tags = {"nudity", "naked", "full nudity", "exposed", "exposure"}
        kept = [t for t in kept if t.lower() not in nudity_tags]

    pos_low = (positive or "").lower()
    base_low = {tag.lower() for tag in BASE_NEGATIVE}
    # Scene-opposite tags added by ensure_negative_specificity. They are not
    # contradictions even when the word also appears in the scene description
    # ("fabric folds"): keeping them makes finalize_scene idempotent.
    specificity_low = {"clothed", "fabric"}
    filtered = []
    for tag in kept:
        # The base quality list is the floor: never drop `text` because the
        # positive happens to contain `texture`.
        if tag.lower() in base_low or tag.lower() in specificity_low:
            filtered.append(tag)
            continue
        words = [w for w in re.findall(r"[a-z]+", tag.lower()) if len(w) > 3]
        # Match whole words, not substrings: `clothed` must survive an
        # `unclothed` positive and `text` must survive `texture`.
        if words and all(
            re.search(rf"\b{re.escape(w)}\b", pos_low) for w in words
        ):
            continue
        filtered.append(tag)
    repaired, _ = sanitize_negative(", ".join(filtered))
    return repaired


_WORLD_TEMPLATES = {
    "fantasy": [
        {
            "clothing": "wearing a dark hooded robe with a leather harness, ritual charms and worn cloth layers, one shoulder slipping loose",
            "location": "in a ruined gothic cathedral",
            "light": "candlelight from iron sconces and moonlight through broken stained-glass windows",
            "style": "dark fantasy illustration",
        },
        {
            "clothing": "wearing a leather corset over a linen blouse, a fur-lined cloak and worn boots",
            "location": "in a torch-lit stone castle hall",
            "light": "warm torchlight and pale daylight through narrow windows",
            "style": "dark fantasy illustration",
        },
        {
            "clothing": "wearing a rough-spun tunic with a rope belt, leather bracers and a torn cloak",
            "location": "in an ancient forest clearing",
            "light": "dappled sunlight through the canopy and a soft campfire glow",
            "style": "dark fantasy illustration",
        },
    ],
    "cyberpunk": [
        {
            "clothing": "wearing a black techwear jacket with LED seams, a transparent visor and reinforced fabric panels",
            "location": "on a neon-lit megacity street",
            "light": "cold neon light from signs and a hard rim light from a passing vehicle",
            "style": "cyberpunk photography",
        },
        {
            "clothing": "wearing a matte-black armored coat with holographic trim, a high collar and utility straps",
            "location": "inside a rain-soaked transit station",
            "light": "flickering fluorescent strips and blue hologram reflections",
            "style": "cyberpunk photography",
        },
        {
            "clothing": "wearing a translucent rain poncho over a fitted bodysuit, with a slim headset and fingerless gloves",
            "location": "on a rooftop above a crowded night market",
            "light": "warm paper lanterns and cold drone searchlights",
            "style": "cyberpunk photography",
        },
    ],
    "modern": [
        {
            "clothing": "wearing a dark blazer over a white blouse with a lanyard and tailored trousers",
            "location": "in a modern glass office lobby",
            "light": "cool ceiling panels and soft daylight from tall windows",
            "style": "editorial photography",
        },
        {
            "clothing": "wearing a fitted denim jacket over a cotton shirt and jeans",
            "location": "on a busy city sidewalk",
            "light": "overcast daylight from above and warm shop-window glow",
            "style": "editorial photography",
        },
        {
            "clothing": "wearing a scrub top under a white coat with an ID badge",
            "location": "in a bright hospital corridor",
            "light": "cool overhead fluorescent light and daylight from side windows",
            "style": "editorial photography",
        },
    ],
    "historical": [
        {
            "clothing": "wearing a tailored wool coat over a brass-buttoned vest and leather boots",
            "location": "on a cobblestone street in the early 1900s",
            "light": "soft overcast daylight from above and warm gaslight from street lamps",
            "style": "vintage photograph",
        },
        {
            "clothing": "wearing a linen shirt under a leather vest and worn wool trousers",
            "location": "inside a timber-framed tavern with a stone hearth",
            "light": "warm firelight from the hearth and dim daylight through leaded windows",
            "style": "vintage photograph",
        },
        {
            "clothing": "wearing a high-collared dress uniform with brass buttons and a wool cap",
            "location": "on a steam train platform beside iron railings",
            "light": "cool morning daylight and steam backlit by the low sun",
            "style": "vintage photograph",
        },
    ],
    "post-apocalyptic": [
        {
            "clothing": "wearing a patched canvas jacket with a rope belt, fingerless gloves and dusty boots",
            "location": "in a rusted wasteland ruins site",
            "light": "harsh dust-filtered sunlight from the side and deep shadows",
            "style": "gritty documentary photography",
        },
        {
            "clothing": "wearing a faded hooded poncho over layered rags and salvaged boots",
            "location": "inside a derelict concrete bunker",
            "light": "a single shaft of daylight through a broken ceiling vent",
            "style": "gritty documentary photography",
        },
        {
            "clothing": "wearing a scavenged leather coat with metal scraps and a canvas satchel",
            "location": "on an abandoned city street overgrown with dry weeds",
            "light": "low orange sunlight from the horizon and lingering dust haze",
            "style": "gritty documentary photography",
        },
    ],
}


def rewrite_world_conflict(
    positive: str,
    role: str,
    world: str,
    action: str = "",
    name: str = "",
    exposure_area: str = "",
    used_outfits: Optional[list[str]] = None,
) -> str:
    """Deterministically repair a role/world conflict.

    This is a first-pass repair, not a retry-only last resort: it runs on the
    first answer in both the converter (`process_scene`) and the generator
    (`_generate_one_scene`) when the model mixes a role/world with another
    world's clothing/location/light. NAME/ROLE stay authoritative; conflicting
    clothing, location and light are replaced with a coherent world template
    (fantasy, cyberpunk, modern, historical, post-apocalyptic). The template is
    picked from a pool, preferring one whose outfit is not in `used_outfits`.
    """
    import hashlib

    from .rules import check_world_coherence, infer_world, normalize_world
    from .slot_dedup import normalize_slot

    world = normalize_world(world)
    variants = _WORLD_TEMPLATES.get(world) or []
    if not variants:
        return positive
    detected = infer_world(positive)
    if not detected or detected == world:
        return positive
    coherent, _ = check_world_coherence(world, positive)
    if coherent:
        return positive

    used = {normalize_slot(item) for item in (used_outfits or []) if item}
    template = next(
        (
            variant
            for variant in variants
            if normalize_slot(variant["clothing"]) not in used
        ),
        None,
    )
    if template is None:
        seed = f"{name}|{role}|{action}|{positive}"
        digest = hashlib.md5(seed.encode("utf-8")).hexdigest()
        template = variants[int(digest, 16) % len(variants)]

    role_text = (role or "the subject").strip()
    action_text = (action or "standing").strip()
    location = template["location"]
    name_low = (name or "").lower()
    if world == "fantasy":
        if "cathedral" in name_low:
            location = "in a ruined gothic cathedral"
        elif "castle" in name_low:
            location = "in a torch-lit stone castle"
    elif world == "cyberpunk":
        if "skyscraper" in name_low:
            location = "beneath a neon-lit glass skyscraper"

    clothing = template["clothing"]
    if exposure_area:
        if exposure_area == "full_nudity":
            exposure = "fully nude"
        elif exposure_area == "multiple":
            exposure = "with multiple intimate areas exposed"
        else:
            exposure = f"with {_AREA_WORDS.get(exposure_area, 'the body')} exposed"
        clothing += f", {exposure}"

    return (
        f"{{prompt}}, {role_text}, {clothing}, {action_text}, "
        f"{location}, {template['light']}, direct eye contact with viewer, "
        f"in the foreground, medium shot, {template['style']}"
    )


def ensure_role_in_positive(positive: str, role: str) -> str:
    """Put the authoritative role immediately after the placeholder."""
    from .rules import role_tokens

    tokens = role_tokens(role)
    if not tokens:
        return positive
    low = (positive or "").lower()
    if any(token in low for token in tokens):
        return positive
    from .rules import strip_placeholder

    description = strip_placeholder(positive or "")
    role_text = role.strip()
    repaired = f"{{prompt}}, {role_text}"
    if description:
        repaired += f", {description}"
    from .preprocessing import sanitize_positive

    repaired, _ = sanitize_positive(repaired)
    return repaired


def ensure_negative_specificity(negative: str, positive: str) -> str:
    """Add scene-opposite tags when a small model returns only the base list."""
    tags = [tag.strip() for tag in (negative or "").split(",") if tag.strip()]
    base = {tag.lower() for tag in BASE_NEGATIVE}
    if any(tag.lower() not in base for tag in tags):
        return negative

    text = (positive or "").lower()
    additions: list[str] = []
    if is_nighttime(text):
        additions += ["daylight", "sunlight"]
    elif is_daytime(text):
        additions += ["night", "darkness"]
    if is_indoor(text):
        additions += ["outdoor", "nature"]
    if any(word in text for word in ("close-up", "close up", "upper body")):
        additions += ["full body"]
    if any(
        word in text
        for word in (
            "nude", "naked", "topless", "bottomless", "exposed", "bare skin",
            "cleavage", "breast", "breasts", "buttock", "buttocks", "pubic",
            "vulva", "vagina", "anus",
        )
    ):
        additions += ["clothed", "fabric"]
    if not additions:
        additions = ["low detail background", "empty space"]

    repaired, _ = sanitize_negative(", ".join(tags + additions[:4]))
    return repaired


def fix_exposure_anatomy(positive: str) -> str:
    """Replace anatomically impossible exposure mechanisms.

    A neckline/collar cannot expose the anus/vagina/buttocks; a waistband/hem
    cannot expose the breasts. The model often ignores this, so repair it
    deterministically.
    """
    from .slot_dedup import exposure_area_from_positive

    area = exposure_area_from_positive(positive)
    if area in ("anus", "vagina", "pubic", "buttocks"):
        return re.sub(
            r"\b(neckline|collar|collarbone|shoulder strap|spaghetti strap|strap)\b",
            "waistband",
            positive,
            flags=re.I,
        )
    if area == "breasts":
        return re.sub(
            r"\b(waistband|hem)\b",
            "neckline",
            positive,
            flags=re.I,
        )
    if area == "full_nudity":
        return re.sub(
            r"\b(neckline|collar|waistband|hem|strap)\b",
            "garment",
            positive,
            flags=re.I,
        )
    return positive


def finalize_scene(
    positive: str,
    negative: str,
    profile: dict,
    *,
    used_exposure_areas: Optional[set[str]] = None,
    used_exposure_methods: Optional[set[str]] = None,
) -> tuple[str, str]:
    """Deterministic post-processing after the last re-ask.

    Repairs missing layers, adds scene-specific negative tags, removes
    contradictions, and sanitizes both fields. This is the last line of
    defence before a result is written, so it must not depend on the model.
    """
    positive, _ = sanitize_positive(positive)
    negative, _ = sanitize_negative(negative)
    if not positive.strip() or not strip_placeholder(positive).strip():
        # A failed/empty answer must not be padded into a synthetic scene.
        return "", ""
    positive = fix_exposure_anatomy(positive)
    positive = repair_positive_layers(
        positive,
        profile,
        used_exposure_areas=used_exposure_areas,
        used_exposure_methods=used_exposure_methods,
    )
    if not positive.strip():
        return "", ""
    negative = remove_negative_contradictions(negative, positive)
    negative = ensure_negative_specificity(negative, positive)
    return positive, negative
