from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_KNOWN_TAG_EVENT_RE = re.compile(r"</?(?P<kind>prev_obj|obj|target)>")
_ANGLE_MARKUP_RE = re.compile(r"<[^>\r\n]*>")
_TAG_PAYLOAD_RE = re.compile(
    r"[ \t]*(?P<label>[^<>|\r\n]*?)[ \t]*\|[ \t]*"
    r"\[[ \t]*(?P<x>[^,\]\r\n]+?)[ \t]*,[ \t]*"
    r"(?P<y>[^\]\r\n]+?)[ \t]*\][ \t]*"
)
_INTEGER_RE = re.compile(r"-?\d+")
_TRAILING_PUNCTUATION = frozenset(".,;:!?。，；：！？")


@dataclass(frozen=True)
class GroundingTag:
    """One valid grounding tag extracted from the think block."""

    kind: str
    label: str
    point_2d: tuple[int, int]
    start: int
    end: int


def _parse_tag_coordinate(token: str) -> tuple[Optional[int], Optional[str]]:
    token = token.strip()
    if not _INTEGER_RE.fullmatch(token):
        return None, "invalid_coordinate_type"
    value = int(token)
    if value < 0 or value > 1000:
        return None, "coordinate_out_of_range"
    return value, None


def _parse_grounding_tags(
    think: str,
) -> tuple[tuple[GroundingTag, ...], Optional[str]]:
    """Parse tags with a small state machine so malformed/nested are distinct."""

    events = list(_KNOWN_TAG_EVENT_RE.finditer(think))
    stack: Optional[tuple[str, int, int]] = None
    tags: list[GroundingTag] = []
    known_markup_spans: list[tuple[int, int]] = []

    for event in events:
        token = event.group(0)
        known_markup_spans.append(event.span())
        is_close = token.startswith("</")
        kind = str(event.group("kind") or "").lower()
        if not is_close:
            if stack is not None:
                return (), "nested_tag"
            stack = (kind, event.start(), event.end())
            continue

        if stack is None or stack[0] != kind:
            return (), "malformed_tag"
        open_kind, tag_start, payload_start = stack
        payload = think[payload_start : event.start()]
        match = _TAG_PAYLOAD_RE.fullmatch(payload)
        if match is None:
            return (), "malformed_tag"
        label = match.group("label").strip()
        if not label:
            return (), "malformed_tag"
        x, error = _parse_tag_coordinate(match.group("x"))
        if error is not None:
            return (), error
        y, error = _parse_tag_coordinate(match.group("y"))
        if error is not None:
            return (), error
        assert x is not None and y is not None
        tags.append(
            GroundingTag(
                kind=open_kind,
                label=label,
                point_2d=(x, y),
                start=tag_start,
                end=event.end(),
            )
        )
        stack = None

    if stack is not None:
        return (), "malformed_tag"

    # Any angle-bracket markup other than the known tag event tokens is a
    # malformed tag. Bare '<' or '>' is rejected too; labels explicitly forbid
    # them and the output protocol reserves them for tags.
    for markup in _ANGLE_MARKUP_RE.finditer(think):
        if markup.span() not in known_markup_spans:
            return (), "malformed_tag"
    covered_positions = {pos for start, end in known_markup_spans for pos in range(start, end)}
    if any(char in "<>" and idx not in covered_positions for idx, char in enumerate(think)):
        return (), "malformed_tag"

    return tuple(tags), None


def parse_grounding_tags(
    think: str,
) -> tuple[tuple[GroundingTag, ...], Optional[str]]:
    """Validate and parse coordinate-bearing navigation grounding tags.

    This public wrapper lets dataset builders apply the exact same strict tag
    grammar as GRPO without constructing a complete action JSON payload.
    ``think`` must contain only the reasoning body (without ``<think>``), and
    may use ``<obj>``, ``<prev_obj>``, and ``<target>`` tags.
    """

    if not isinstance(think, str):
        return (), "malformed_tag"
    return _parse_grounding_tags(think)
