"""Text-only repairs for new annotations. Never reprocess a reviewed cache on read."""

from __future__ import annotations

import re

from .cache import TURNS, validate, words
from .route import order_conditional_turn_cues, replace_landmark_side_turn_cues


def _restore_connectors(instruction, items):
    """Restore dropped link words only when every source span is unambiguous and ordered."""
    tokens = list(re.finditer(r"\w+", instruction))
    source = [m.group().casefold() for m in tokens]
    connectors = ([], ["and"], ["then"], ["and", "then"], ["you", "should"], ["you", "need", "to"])
    cursor = 0
    boundaries = [0]
    for item in items:
        seq = words(item["subtask"])
        if not seq:
            raise ValueError("Empty subtask")
        start = next(
            (
                i
                for i in range(cursor, min(cursor + 4, len(tokens)))
                if source[i : i + len(seq)] == seq and source[cursor:i] in connectors
            ),
            None,
        )
        if start is None:
            raise ValueError("Nonliteral, missing or reordered instruction words")
        if cursor:
            boundaries.append(tokens[cursor].start())
        cursor = start + len(seq)
    if cursor != len(tokens):
        raise ValueError("Missing end of instruction")
    boundaries.append(len(instruction))
    return [
        dict(item, subtask=instruction[a:b].strip())
        for item, a, b in zip(items, boundaries, boundaries[1:])
    ]


def repair(instruction, target):
    """Repair ordering, directional cues and plural nouns, retaining repeated landmarks."""
    items = target["subtasks"]
    if words(" ".join(t["subtask"] for t in items)) != words(instruction):
        items = _restore_connectors(instruction, items)
    target = order_conditional_turn_cues(instruction, dict(target, subtasks=items))
    target = replace_landmark_side_turn_cues(instruction, target)
    revised = []
    for item in target["subtasks"]:
        text = " " + " ".join(words(item["subtask"])) + " "
        cues = []
        for cue in item["key_objects_or_locations"]:
            name = " ".join(words(cue))
            if cue not in TURNS and f" {name} " not in text:
                plurals = [name + s for s in ("s", "es") if f" {name + s} " in text]
                if len(plurals) != 1:
                    raise ValueError("A landmark is absent from its subtask")
                cue = plurals[0]
            cues.append(cue)
        revised.append(dict(item, key_objects_or_locations=cues))
    return validate(instruction, dict(target, subtasks=revised))
