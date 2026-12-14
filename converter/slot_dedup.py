"""Slot-based uniqueness check for generated scenes.

The generator asks the model for ROLE / ACTION / PLACE alongside the prompt.
A scene is a duplicate when all three slots are similar to an existing scene,
which is what "same profession + pose + location" means in practice.
"""

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

DUPLICATE_THRESHOLD = 0.85
RECENT_SLOTS_IN_CONTEXT = 10
EXPOSURE_RECENT_WINDOW = 5


def normalize_slot(text: Optional[str]) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def similarity(a: str, b: str) -> float:
    """Hybrid similarity: sequence ratio plus hashed-embedding cosine.

    The embedding component catches reordered/rephrased slots while difflib
    keeps the old sensitivity to shared substrings.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    from .semantic_dedup import semantic_similarity

    return max(ratio, semantic_similarity(a, b))


def _short(value: str, limit: int = 60) -> str:
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0]


@dataclass
class SceneSlots:
    name: str = ""
    role: str = ""
    world: str = ""
    action: str = ""
    place: str = ""
    outfit: str = ""
    exposure_area: str = ""
    exposure_method: str = ""
    exposure_areas: set[str] = field(default_factory=set)

    def __post_init__(self):
        if isinstance(self.exposure_areas, list):
            self.exposure_areas = set(self.exposure_areas)

    def normalized(self) -> "SceneSlots":
        return SceneSlots(
            name=self.name,
            role=normalize_slot(self.role),
            world=normalize_slot(self.world),
            action=normalize_slot(self.action),
            place=normalize_slot(self.place),
            outfit=normalize_slot(self.outfit),
            exposure_area=normalize_slot(self.exposure_area),
            exposure_method=normalize_slot(self.exposure_method),
            exposure_areas=set(self.exposure_areas),
        )

    def is_complete(self) -> bool:
        return bool(self.role.strip() and self.action.strip() and self.place.strip())

    def one_line(self) -> str:
        return (
            f"{_short(self.role, 40) or '?'} / "
            f"{_short(self.action, 60) or '?'} / "
            f"{_short(self.place, 60) or '?'}"
        )


def slots_from_name(name: str) -> SceneSlots:
    """Best-effort slot recovery from a NNNN_theme_location_action name.

    Used when continuing an existing file that has no sidecar. Ambiguous by
    nature: the first token becomes the role, the second the place, the rest
    the action. Both the legacy 3-digit and the current 4-digit prefixes are
    stripped — a 4-digit-only regex here used to leave a digit inside the role.
    """
    stem = re.sub(r"^\d{3,}[_-]?", "", name or "").strip("_")

    parts = [p for p in stem.split("_") if p]
    if not parts:
        return SceneSlots(name=name)
    role = parts[0].replace("-", " ")
    if len(parts) == 1:
        return SceneSlots(name=name, role=role)
    place = parts[1].replace("-", " ")
    if len(parts) == 2:
        # A two-word name (NNNN_theme_location) still has a usable place; the
        # action is recovered from the same word so the slots count as complete
        # and continue-mode deduplication can see the scene.
        action = parts[1].replace("-", " ")
    else:
        action = " ".join(p.replace("-", " ") for p in parts[2:])
    return SceneSlots(name=name, role=role, action=action, place=place)


def name_theme_from_slots(slots: SceneSlots, positive: str) -> str:
    """Build a short name theme from role/place/action words that are in POSITIVE.

    The old NAME label was generated independently and often contradicted the
    final prompt. Selecting only words present in POSITIVE guarantees the
    metadata and the image description agree. Shared by the generator and the
    converter (which needs it for junk input names like TXT file stems).
    """
    from .rules import NAME_STOPWORDS, is_subject_word

    words: list[str] = []
    for source, limit in ((slots.role, 1), (slots.place, 2), (slots.action, 2)):
        added = 0
        for word in normalize_slot(source).split(" "):
            if (
                len(word) > 2
                and word not in NAME_STOPWORDS
                and not is_subject_word(word)
                and word not in words
            ):
                words.append(word)
                added += 1
            if added >= limit or len(words) >= 5:
                break
        if len(words) >= 5:
            break

    if not words:
        # Final positive is authoritative. If no slot word survived, derive a
        # short label from the positive itself instead of emitting a name that
        # contradicts the final scene.
        fallback = normalize_slot(positive)
        words = [
            w for w in fallback.split(" ")
            if len(w) > 2 and w not in NAME_STOPWORDS and not w.isdigit()
            and not is_subject_word(w)
        ][:5]
    return "_".join(words) or "scene"


_AREA_PATTERNS = [
    ("breasts", re.compile(r"\b(?:breasts?|nipples?|areolas?|cleavage)\b", re.I)),
    ("buttocks", re.compile(r"\b(?<!butt)buttocks?\b", re.I)),
    ("pubic", re.compile(r"\b(?:pubic|vulva|labia|mons pubis)\b", re.I)),
    ("vagina", re.compile(r"\b(?:vagina|vaginal)\b", re.I)),
    ("anus", re.compile(r"\b(?:anus|anal)\b", re.I)),
]
_FULL_NUDITY_RE = re.compile(
    r"\b(?:full nudity|nude|naked|topless|bottomless)\b", re.I
)


def exposure_area_from_positive(positive: str) -> str:
    """Return the intimate area actually named in the scene.

    `upper chest`, `collarbone`, `midriff`, `thigh` and `shoulder` are not
    intimate areas. Several named areas yield `multiple`.
    """
    text = positive or ""
    areas = [name for name, pattern in _AREA_PATTERNS if pattern.search(text)]
    if len(areas) > 1:
        return "multiple"
    if areas:
        return areas[0]
    if _FULL_NUDITY_RE.search(text):
        return "full_nudity"
    return ""


def exposure_areas_from_positive(positive: str) -> set[str]:
    """Return every intimate area named in the scene (for the ledger)."""
    text = positive or ""
    found = {name for name, pattern in _AREA_PATTERNS if pattern.search(text)}
    if not found and _FULL_NUDITY_RE.search(text):
        return {"full_nudity"}
    return found


_GARMENT_NOUNS = (
    r"fabric|cloth(?:ing|es)?|garment|shirt|blouse|dress|skirt|top|towel|"
    r"sheets?|underwear|panties|bikini|swimsuit|stockings|lingerie|jeans|"
    r"pants|trousers|leggings|uniform"
)

_METHOD_PATTERNS = [
    ("no_underwear", re.compile(r"\b(?:no underwear|commando|without underwear)\b", re.I)),
    ("torn_seam", re.compile(r"\b(?:torn|ripped|burst seam|split seam)\b", re.I)),
    # "wet" alone used to match "wet asphalt" and lock the wet_fabric method
    # for the whole run; the fabric word is required now (either order).
    (
        "wet_fabric",
        re.compile(
            rf"\b(?:(?:wet|soaked|soaking|clinging|clingy)\s+(?:{_GARMENT_NOUNS})"
            rf"|(?:{_GARMENT_NOUNS})\s+(?:is|are|was|were|looks?)?\s*(?:wet|soaked|soaking|clinging|clingy))\b",
            re.I,
        ),
    ),
    # A bare "button" matched fully buttoned-up coats; only an undone
    # fastening counts.
    (
        "fastening_open",
        re.compile(
            r"\b(?:unbutton\w*|unfasten\w*|unzipped?|zipper|half-open|open front|undone (?:buttons?|zip))\b",
            re.I,
        ),
    ),
    ("strap_slip", re.compile(r"\b(?:strap|sleeve|shoulder|hood)\b.*\b(?:slip|slipped|slipping|slid|off|down)\b", re.I)),
    (
        "neckline_lowered",
        re.compile(
            r"\b(?:neckline|collar|waistband|hemline|hem)\s+(?:pulled|slipped|slid|lowered|rode|riding)\b"
            r"|\b(?:pulled down|lowered|riding up|riding-up)\b",
            re.I,
        ),
    ),
    ("pulled_aside", re.compile(r"\b(?:pulled|pushed|held|moved)\s+(?:up|aside|down|open)|removed\b", re.I)),
    ("sheer_fabric", re.compile(r"\b(?:sheer|see[- ]through|transparent|translucent|mesh|fishnet|netting)\b", re.I)),
    ("lace_fabric", re.compile(r"\b(?:lace|lace[- ]front|lace trim)\b", re.I)),
    ("cutout", re.compile(r"\b(?:cutout|cut[- ]out|keyhole|open[- ]back|side[- ]slit|slit skirt|high slit)\b", re.I)),
    ("low_top", re.compile(r"\b(?:crop top|halter|tube top|bandeau|bikini top|bralette|camisole|off[- ]shoulder|one[- ]shoulder|cold shoulder|spaghetti strap)\b", re.I)),
    ("short_bottoms", re.compile(r"\b(?:miniskirt|mini skirt|shorts|hot pants|short skirt|micro skirt|boyshorts|thong|g[- ]string|hipster panties)\b", re.I)),
    ("bodysuit_open", re.compile(r"\b(?:bodysuit|leotard|catsuit|unitard|romper|playsuit)\b", re.I)),
    ("corset_loose", re.compile(r"\b(?:corset|basque|waspie|stays)\b", re.I)),
]


def exposure_method_from_positive(positive: str) -> str:
    """Coarse mechanism category used to prevent repeated exposure tricks."""
    text = positive or ""
    for name, pattern in _METHOD_PATTERNS:
        if pattern.search(text):
            return name
    return "other" if exposure_area_from_positive(text) else ""


def is_repeat_exposure_method(method: str, used_methods: set[str]) -> bool:
    """True only for a concrete method already used; 'other' is a wildcard."""
    return bool(method) and method != "other" and method in used_methods


def _name_key(name: str) -> str:
    """Descriptive part of a scene name: everything after the NNNN_ prefix."""
    return re.sub(r"^\d{3,}[_-]?", "", name or "").strip("_").lower()


def is_duplicate(
    candidate: SceneSlots,
    existing: SceneSlots,
    threshold: float = DUPLICATE_THRESHOLD,
    min_matches: int = 2,
) -> bool:
    """True when the candidate repeats an existing scene.

    A repeat is `min_matches` of the three slots (role, action, place) above
    `threshold`. For non-themed runs an identical descriptive name alone also
    counts as a repeat; for themed runs (`min_matches=3`) the name alone is not
    enough — the model legitimately reuses role/action, so the slots must also
    match. This prevents a reused label from rejecting an otherwise new scene.
    """
    a = candidate.normalized()
    b = existing.normalized()

    if not (a.role and a.action and a.place):
        return False
    if not (b.role and b.action and b.place):
        return False

    name_a, name_b = _name_key(candidate.name), _name_key(existing.name)
    same_name = bool(name_a and name_b and name_a == name_b)

    matches = sum(
        1
        for pair in ((a.role, b.role), (a.action, b.action), (a.place, b.place))
        if similarity(*pair) >= threshold
    )
    # A reused descriptive name is a duplicate only when the slots also match.
    # Themed runs (min_matches=3) legitimately repeat role/action, so a
    # name-only match must not reject an otherwise new scene.
    if same_name and (min_matches <= 2 or matches >= min_matches):
        return True
    return matches >= min_matches


@dataclass
class SlotLedger:
    """All slots known for a target output file."""

    output_name: str = ""
    slots: list[SceneSlots] = field(default_factory=list)

    def __post_init__(self):
        self._known: list[SceneSlots] = []

    @property
    def slots_path(self) -> Path:
        from .writer import OUTPUTS_DIR, _safe_stem

        return OUTPUTS_DIR / f"{_safe_stem(self.output_name)}.slots.json"

    def output_path(self) -> Path:
        from .writer import OUTPUTS_DIR, _safe_stem

        return OUTPUTS_DIR / f"{_safe_stem(self.output_name)}.json"

    def load(self, fallback_names: Optional[Iterable[str]] = None) -> None:
        """Load slots from the sidecar, or reconstruct them from scene names."""
        path = self.slots_path
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.slots = [SceneSlots(**s) for s in data.get("slots", [])]
                self._known = [s for s in self.slots if s.is_complete()]
                return
            except Exception:
                pass

        self.slots = [slots_from_name(n) for n in (fallback_names or [])]
        self._known = [s for s in self.slots if s.is_complete()]

    def find_duplicate(self, candidate: SceneSlots, min_matches: int = 2) -> Optional[str]:
        for existing in self._known:
            if is_duplicate(candidate, existing, min_matches=min_matches):
                return existing.name or existing.one_line()
        return None

    def add(self, slots: SceneSlots) -> None:
        self.slots.append(slots)
        if slots.is_complete():
            self._known.append(slots)

    def save(self) -> None:
        path = self.slots_path
        path.parent.mkdir(parents=True, exist_ok=True)
        from .writer import _safe_stem

        payload = {
            "schema_version": 1,
            "output": f"{_safe_stem(self.output_name)}.json",
            "count": len(self.slots),
            "slots": [
                {
                    "name": s.name,
                    "role": s.role,
                    "world": s.world,
                    "action": s.action,
                    "place": s.place,
                    "outfit": s.outfit,
                    "exposure_area": s.exposure_area,
                    "exposure_method": s.exposure_method,
                    "exposure_areas": sorted(s.exposure_areas),
                }
                for s in self.slots
            ],
        }
        from .writer import _atomic_write_text

        _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))

    def recent(self, count: int = RECENT_SLOTS_IN_CONTEXT) -> list[SceneSlots]:
        return self._known[-count:]

    def place_summary(self, limit: int = 40) -> str:
        """Compact comma-separated summary of every known place."""
        seen: list[str] = []
        for s in self._known:
            norm = normalize_slot(s.place)
            if norm and norm not in seen:
                seen.append(norm)
        return ", ".join(seen[:limit])

    def outfit_summary(self, limit: int = 10) -> str:
        """Compact list of every outfit already used, most recent last."""
        seen: list[str] = []
        for s in self._known:
            norm = normalize_slot(s.outfit)
            if norm and norm not in seen:
                seen.append(norm)
        return "; ".join(seen[-limit:])

    def exposure_area_summary(self, limit: int = 20) -> str:
        seen: list[str] = []
        for s in self.recent(limit):
            values = s.exposure_areas or (
                {s.exposure_area}
                if s.exposure_area and s.exposure_area != "multiple"
                else set()
            )
            for value in values:
                norm = normalize_slot(value)
                if norm and norm not in seen:
                    seen.append(norm)
        return ", ".join(seen)

    def exposure_method_summary(self, limit: int = 20) -> str:
        seen: list[str] = []
        for s in self.recent(limit):
            value = normalize_slot(s.exposure_method)
            if value and value not in seen:
                seen.append(value)
        return ", ".join(seen)

    def exposure_area_counts(self, limit: int = 200) -> Counter:
        counts = Counter()
        for s in self.recent(limit):
            if s.exposure_areas:
                counts.update(s.exposure_areas)
            elif s.exposure_area and s.exposure_area != "multiple":
                counts[s.exposure_area] += 1
        return counts

    def least_used_exposure_area(self, limit: int = 200) -> str:
        counts = self.exposure_area_counts(limit)
        areas = ("breasts", "buttocks", "pubic", "vagina", "anus", "full_nudity")
        return min(areas, key=lambda area: counts.get(area, 0))

    def exposure_method_counts(self, limit: int = 200) -> Counter:
        return Counter(
            s.exposure_method
            for s in self.recent(limit)
            if s.exposure_method
        )

    def least_used_exposure_method(self, limit: int = 200) -> str:
        counts = self.exposure_method_counts(limit)
        methods = (
            "fastening_open",
            "strap_slip",
            "neckline_lowered",
            "pulled_aside",
            "torn_seam",
            "wet_fabric",
            "other",
        )
        return min(methods, key=lambda method: counts.get(method, 0))

    def __len__(self) -> int:
        return len(self._known)


# Words that mark the first description layer as clothing. Without this gate the
# "outfit" of a scene that opens with a gaze directive becomes
# "direct eye contact with viewer", which then collides with every other scene.
GARMENT_WORDS = {
    "shirt", "blouse", "uniform", "dress", "skirt", "pants", "trousers", "jeans",
    "jacket", "coat", "apron", "scrubs", "gown", "sweater", "cardigan", "hoodie",
    "shorts", "overalls", "vest", "waistcoat", "suit", "robe", "kimono", "jumpsuit",
    "bikini", "lingerie", "towel", "sleeves", "sleeve", "collar", "lapel", "hem",
    "hemline", "waistband", "zip", "zipper", "buttons", "button", "strap", "straps",
    "boots", "heels", "stockings", "tights", "leggings", "gloves", "bra", "top",
    "bodice", "tunic", "polo", "flannel", "denim", "tweed", "labcoat", "overcoat",
    "bodysuit", "corset", "leotard", "catsuit", "unitard", "romper", "playsuit",
    "camisole", "bralette", "thong", "gstring", "boyshorts", "miniskirt",
    "panties", "underwear", "swimsuit", "yukata", "sari", "poncho", "cape",
    "cloak", "harness", "garter", "suspenders", "turtleneck", "tee",
}


def is_clothing_layer(text: str) -> bool:
    """True when the layer reads like clothing and its state."""
    tokens = normalize_slot(text).split()
    return any(token in GARMENT_WORDS for token in tokens)


_GAZE_HINTS = (
    "eye contact",
    "looking at",
    "looking into",
    "gaze",
    "viewer",
    "camera",
)


def outfit_from_positive(positive: str) -> str:
    """First actual clothing layer of a positive prompt.

    The base rules put `[clothing and its current state]` right after the
    `{prompt}, ` placeholder, but the model often leads with the gaze directive
    or the action instead. Scanning the first few layers finds the garment in
    those cases, while gaze/shot layers still cannot become a false outfit.
    """
    from .rules import strip_placeholder

    description = strip_placeholder(positive or "")
    if not description:
        return ""

    for segment in (part.strip() for part in description.split(",")[:5]):
        if not segment or any(hint in segment.lower() for hint in _GAZE_HINTS):
            continue
        if is_clothing_layer(segment):
            return segment
    return ""
