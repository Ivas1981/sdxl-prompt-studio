"""Response parser for marker-based LLM output.

Local models are asked for a human-readable reply marked up with
NAME / ROLE / WORLD / ACTION / PLACE / POSITIVE / NEGATIVE instead of strict JSON. Strict JSON forces small
models into degenerate replies such as a bare `{prompt}` and makes the whole
`{prompt}` value collide with JSON braces — this contract avoids both.

Format requested from the model (case-insensitive, extra prose tolerated):

    NAME: 001_office_overtime_worker

    POSITIVE: {prompt}, description...

    NEGATIVE: lowres, bad anatomy, ...
"""

import re
from typing import Optional

from .rules import BASE_NEGATIVE, PLACEHOLDER_START

MARKER_NAME = "NAME:"
MARKER_POSITIVE = "POSITIVE:"
MARKER_NEGATIVE = "NEGATIVE:"
MARKER_ROLE = "ROLE:"
MARKER_ACTION = "ACTION:"
MARKER_PLACE = "PLACE:"
MARKER_WORLD = "WORLD:"

# Markers may start mid-line ("NAME: x POSITIVE: y") and at line start; the
# lookbehind prevents matching a marker name glued into a word.
_MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(NAME|ROLE|WORLD|ACTION|PLACE|POSITIVE|NEGATIVE|CHECK)[ \t]*:[ \t]*",
    re.IGNORECASE,
)

# Markers whose value is a single line. Everything else (POSITIVE, NEGATIVE)
# may span lines: truncating a multi-line NEGATIVE to its first line lost tags
# and caused unnecessary re-asks.
_SINGLE_LINE = {"NAME", "ROLE", "WORLD", "ACTION", "PLACE", "CHECK"}


class ParsedResponse:
    def __init__(
        self,
        positive: str = "",
        name: str = "",
        negative: str = "",
        has_markers: bool = False,
        role: str = "",
        world: str = "",
        action: str = "",
        place: str = "",
        self_check: str = "",
    ):
        self.positive = positive
        self.name = name
        self.negative = negative
        self.has_markers = has_markers
        self.role = role
        self.world = world
        self.action = action
        self.place = place
        self.self_check = self_check

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ParsedResponse(name={self.name!r}, role={self.role!r}, world={self.world!r}, "
            f"action={self.action!r}, place={self.place!r}, "
            f"positive={self.positive[:40]!r}, has_markers={self.has_markers})"
        )


def _clean_block(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip().strip("`").strip()


def _clean_single_line(text: str) -> str:
    """Single-line marker value without trailing model annotations."""
    value = _clean_block(text.split("\n", 1)[0])
    # models often annotate their own output: "hotel maid   <- the role"
    value = re.split(r"\s+(?:<--|<-|#|\|)", value)[0]
    return value.strip().strip(",")


def parse_marked_response(raw: str, fallback_negative: Optional[str] = None) -> ParsedResponse:
    """Split a marked reply into its parts.

    Tolerant by design: prose before/after the markers, different marker
    casing, and single missing markers are all accepted. With no markers at
    all the whole reply is treated as the positive prompt.

    Expected format:
        NAME: ...
        ROLE: ...
        ACTION: ...
        PLACE: ...
        POSITIVE: ...
        NEGATIVE: ...
    """
    if not raw or not raw.strip():
        return ParsedResponse()

    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_MARKER_RE.finditer(text))

    if not matches:
        body = _clean_block(text)
        if not body.lower().startswith("{prompt}"):
            body = PLACEHOLDER_START + body.lstrip(", ")
        return ParsedResponse(positive=body, has_markers=False)

    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        key = match.group(1).upper()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]

        # Single-line markers: trailing commentary must not leak into them.
        if key in _SINGLE_LINE:
            sections[key] = _clean_single_line(body)
        elif key == "NEGATIVE":
            # Multi-line negative is allowed, but a blank line ends the section:
            # trailing assistant prose after it is not a tag.
            lines = []
            for line in body.split("\n"):
                if not line.strip():
                    if lines:
                        break
                    continue
                lines.append(line.strip())
            sections[key] = _clean_block(" ".join(lines))
        else:
            sections[key] = _clean_block(body)

    negative = sections.get("NEGATIVE", "").strip().strip(",")
    if not negative:
        negative = fallback_negative if fallback_negative is not None else ", ".join(BASE_NEGATIVE)

    positive = sections.get("POSITIVE", "").strip()
    if not positive.lower().startswith("{prompt}"):
        positive = PLACEHOLDER_START + positive.lstrip(", ")

    return ParsedResponse(
        positive=positive,
        name=sections.get("NAME", "").strip(),
        negative=negative,
        has_markers=True,
        role=sections.get("ROLE", "").strip(),
        world=sections.get("WORLD", "").strip(),
        action=sections.get("ACTION", "").strip(),
        place=sections.get("PLACE", "").strip(),
        self_check=sections.get("CHECK", "").strip(),
    )
