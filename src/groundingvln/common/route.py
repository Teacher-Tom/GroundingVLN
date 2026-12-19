"""Recover explicit text cues without changing the ordered subtask boundaries."""

import re
from typing import Any, Dict

_DIRECTION = r"(?:left|right|around|round|back)"

_TURN = (
    rf"(?:turn\s+(?:(?:slightly|sharply|a little)\s+)?"
    rf"(?:(?:to|toward|towards)\s+(?:(?:the|your)\s+)?)?{_DIRECTION}"
    r"|(?:take|make|hang)\s+(?:a\s+)?(?:(?:slight|sharp|hard)\s+)?(?:left|right)"
    r"|(?:veer|bear)\s+(?:to\s+(?:(?:the|your)\s+)?)?(?:left|right)"
    r"|(?:take|make)\s+(?:(?:the|your)\s+)?(?:first|second|third|next|another)\s+"
    r"(?:turn\s+on\s+(?:the|your)\s+)?(?:left|right))"
)

_VERTICAL = (
    r"(?:climb\b|descend\b|(?:go|walk|head|continue|take)\s+(?:all the way\s+)?"
    r"(?:upstairs\b|downstairs\b|(?:up|down)\s+(?:(?:the|a|one)\s+)?"
    r"(?:(?:full\s+)?flight of\s+)?(?:stairs|steps|staircase)\b))"
)

_ACTION = (
    rf"(?:{_TURN}\b|{_VERTICAL}|turn\s+(?:the|a)\s+corner\b"
    r"|(?:go|walk|head|proceed|veer|leave|enter|exit|cross|pass|move|continue|follow|stop|wait)\b)"
)

_TURN_CUE = re.compile(r"^turn\s+(?:left|right|around)$", re.IGNORECASE)

_CONDITIONAL_TURN = re.compile(
    rf"\b{_TURN}\s+"
    r"(?:at|when|once|after|as soon as)\s+",
    re.IGNORECASE,
)

_TURN_ANCHOR_END = re.compile(
    rf"[,.!?;\r\n]|\s+(?:and\s+then|and|then)\s+(?={_ACTION}|(?:travel|approach)\b)",
    re.IGNORECASE,
)

_LANDMARK_SIDE = (
    r"(?:on|to) (?:the |your )?(?:left|right)(?: hand side| side)?"
    r"\b(?! (?:of|hand|side)\b)"
)

_SIDE_WORD = re.compile(r"\b(?:left|right)\b")

_SIDE_TURN_CUE = re.compile(r"^turn (?:left|right)$")

_TURN_MOTION_VERB = re.compile(r"\b(?:turn|turning|twist|rotate|veer|bear|swing|take|make)\b")

_LANDMARK_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth|last|next)"

_LANDMARK_SIDE_SUFFIX = re.compile(rf" {_LANDMARK_SIDE}$")

_LANDMARK_ENDPOINT_REFERENCE = (
    r"(?:(?:on|at) the (?:far|opposite) (?:side|end) of|at the (?:top|bottom|end) of)"
)

_LANDMARK_REFERENCE_RELATION = (
    r"(?:(?:directly |immediately |just )?(?:across from|opposite|beside|next to|"
    r"in front of|behind|to the (?:left|right) of)|"
    rf"{_LANDMARK_ENDPOINT_REFERENCE})"
)

_LANDMARK_LOCAL_RELATION = (
    r"(?:(?:on|at) the (?:far|opposite) (?:side|end)|at the (?:top|bottom|end))\b(?! of\b)"
)

_STAIR_COMMAND = re.compile(
    r"\b(?:go|walk|climb|head|continue|proceed)\s+(up|down)\s+(?:the\s+)?(?:stairs|stairway|staircase)\b",
    re.IGNORECASE,
)

_COUNTED_STEPS = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|few|couple of)\s+(?:stairs?|steps?)\b", re.IGNORECASE
)

_FLIGHT_COMMAND = re.compile(
    r"\b(?:(?:go|walk|climb|head|continue|proceed)\s+(?:all the way\s+)?"
    r"(?P<direction>up|down)(?:\s+(?:the\s+)?(?:(?:other|next|second)\s+)?(?:stairs|stairway|staircase)|stairs)"
    r"|(?P<verb>ascend|descend)\s+(?:the\s+)?(?:stairs|stairway|staircase))\b",
    re.IGNORECASE,
)

_PARTIAL_FLIGHT = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|few|couple of|first|second|third|"
    r"fourth|fifth|sixth|last)\s+(?:stairs?|steps?)\b|\b(?:halfway|partway|a bit|a little)\b",
    re.IGNORECASE,
)

_FLIGHT_ENDPOINT = re.compile(
    r"\b(?:stop|wait|stand)\s+(?:(?:just|right)\s+)?at\s+(?:the\s+)?(top|bottom)\b",
    re.IGNORECASE,
)


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def initial_stair_direction(instruction: str) -> int:
    """Find an explicit initial staircase command with one vertical direction."""
    text = instruction.strip()
    first = _STAIR_COMMAND.match(text)
    if first is None or _COUNTED_STEPS.search(text):
        return 0
    direction = first[1].lower()
    if any(match[1].lower() != direction for match in _STAIR_COMMAND.finditer(text)):
        return 0
    return 1 if direction == "up" else -1


def terminal_stair_direction(subtask: str) -> int:
    """Return a single explicit full-flight direction in a terminal subtask."""
    if _PARTIAL_FLIGHT.search(subtask):
        return 0
    directions = {
        1 if (match["direction"] or match["verb"]).lower() in {"up", "ascend"} else -1
        for match in _FLIGHT_COMMAND.finditer(subtask)
    }
    if len(directions) != 1:
        return 0
    (direction,) = directions
    endpoint = _FLIGHT_ENDPOINT.search(subtask)
    if endpoint and (endpoint[1].lower() == "top") != (direction > 0):
        return 0
    return direction


def order_conditional_turn_cues(instruction: str, decomposition: Dict[str, Any]) -> Dict[str, Any]:
    """List a turn's explicit landmark condition before the turn cue."""
    source = f" {_normal(instruction)} "
    subtasks = decomposition["subtasks"]
    updated = []
    for item in subtasks:
        updated.append(item)
        text = item["subtask"].strip()
        if f" {_normal(text)} " not in source:
            continue
        turns = list(_CONDITIONAL_TURN.finditer(text))
        if len(turns) != 1:
            continue
        (turn,) = turns
        directions = re.findall(rf"\b{_DIRECTION}\b", turn[0], re.IGNORECASE)
        direction = directions[-1].lower()
        cue = "turn " + ("around" if direction in {"back", "round"} else direction)
        cues = item["key_objects_or_locations"]
        normalized = [_normal(value) for value in cues]
        if normalized.count(cue) != 1:
            continue
        turn_index = normalized.index(cue)
        anchor = f" {_normal(_TURN_ANCHOR_END.split(text[turn.end() :], maxsplit=1)[0])} "
        anchor_index = max(
            (
                index
                for index in range(turn_index + 1, len(cues))
                if normalized[index]
                and not _TURN_CUE.fullmatch(normalized[index])
                and f" {normalized[index]} " in anchor
            ),
            default=turn_index,
        )
        if anchor_index != turn_index:
            updated[-1] = {
                **item,
                "key_objects_or_locations": [
                    *cues[:turn_index],
                    *cues[turn_index + 1 : anchor_index + 1],
                    cues[turn_index],
                    *cues[anchor_index + 1 :],
                ],
            }
    return decomposition if updated == subtasks else {**decomposition, "subtasks": updated}


def replace_landmark_side_turn_cues(
    instruction: str, decomposition: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep a literal landmark-side qualifier when the cache inferred a turn."""
    source = f" {_normal(instruction)} "
    subtasks = decomposition["subtasks"]
    revised = []
    for item in subtasks:
        revised.append(item)
        subtask = item["subtask"]
        text = _normal(subtask)
        sides = _SIDE_WORD.findall(text)
        if len(sides) != 1 or f" {text} " not in source or _TURN_MOTION_VERB.search(text):
            continue
        cues = item["key_objects_or_locations"]
        turns = [i for i, cue in enumerate(cues) if _SIDE_TURN_CUE.fullmatch(_normal(cue))]
        if len(turns) != 1 or _normal(cues[turns[0]]) != f"turn {sides[0]}":
            continue

        clauses = [_normal(clause) for clause in re.split(r"[,.!?;\r\n]", subtask)]
        markers = []
        for i, cue in enumerate(cues):
            name = re.sub(r"^(?:a|an|the) ", "", _normal(cue))
            if i in turns or len(name) < 3:
                continue
            noun = _LANDMARK_SIDE_SUFFIX.sub("", name)
            pattern = re.compile(
                rf"\b(?P<marker>(?:{_LANDMARK_ORDINAL} )?{re.escape(noun)} {_LANDMARK_SIDE})"
            )
            for clause in clauses:
                markers.extend((i, match["marker"]) for match in pattern.finditer(clause))
        if len(markers) != 1:
            continue
        landmark_index, marker = markers[0]
        revised[-1] = {
            **item,
            "key_objects_or_locations": [
                marker if i == landmark_index else cue
                for i, cue in enumerate(cues)
                if i not in turns
            ],
        }
    return decomposition if revised == subtasks else {**decomposition, "subtasks": revised}


def preserve_landmark_reference_cues(
    instruction: str,
    decomposition: Dict[str, Any],
    *,
    endpoints_only: bool = False,
) -> Dict[str, Any]:
    """Keep literal relative locations that distinguish separate landmark instances."""
    return _preserve_landmark_qualifiers(
        instruction, decomposition, relative=True, endpoints_only=endpoints_only
    )


def _preserve_landmark_qualifiers(
    instruction: str,
    decomposition: Dict[str, Any],
    *,
    relative: bool,
    endpoints_only: bool = False,
) -> Dict[str, Any]:
    source = f" {_normal(instruction)} "
    subtasks = decomposition["subtasks"]
    revised = []
    for item in subtasks:
        revised.append(item)
        subtask = item["subtask"]
        text = _normal(subtask)
        if f" {text} " not in source:
            continue
        clauses = [_normal(clause) for clause in re.split(r"[,.!?;\r\n]", subtask)]
        cues = item["key_objects_or_locations"]
        enriched = list(cues)
        names = [re.sub(r"^(?:a|an|the) ", "", _normal(cue)) for cue in cues]
        for index, name in enumerate(names):
            if (
                len(name) < 3
                or _TURN_CUE.fullmatch(name)
                or (not relative and _SIDE_WORD.search(name))
            ):
                continue
            noun = rf"\b{re.escape(name)}\b"
            if len(re.findall(noun, text)) != 1:
                continue
            qualifier = _LANDMARK_SIDE
            if relative:
                reference_names = sorted(
                    {
                        other
                        for other in names
                        if other != name and len(other) >= 3 and not _TURN_CUE.fullmatch(other)
                    },
                    key=lambda other: (-len(other), other),
                )
                qualifier = _LANDMARK_LOCAL_RELATION
                if reference_names:
                    alternatives = "|".join(re.escape(other) for other in reference_names)
                    relation = (
                        _LANDMARK_ENDPOINT_REFERENCE
                        if endpoints_only
                        else _LANDMARK_REFERENCE_RELATION
                    )
                    reference = rf"{relation} (?:the |a |an |your )?(?:{alternatives})\b"
                    qualifier = rf"{reference}|{qualifier}"
            phrase = re.compile(rf"{noun} (?P<qualifier>{qualifier})")
            for clause in clauses:
                match = phrase.search(clause)
                if match:
                    enriched[index] = f"{cues[index]} {match['qualifier']}"
                    break
        if enriched != cues:
            revised[-1] = {**item, "key_objects_or_locations": enriched}
    return decomposition if revised == subtasks else {**decomposition, "subtasks": revised}
