"""Validate raw instruction annotations and retry with specific checklist feedback."""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .decompose import decomposition_prompt
from .repair import repair


class DecompositionAnnotator:
    """Text-only cache generation. Persisted annotations bypass this normalizer."""

    def __init__(self, instruction: str, complete: Callable[[str], str]):
        self.instruction = instruction
        self.complete = complete

    def annotate(self, max_attempts: int = 3) -> Dict[str, Any]:
        """Retry invalid text with feedback. Only the checklist length can be relaxed."""
        feedback = previous = None
        for attempt in range(1, max_attempts + 1):
            prompt = decomposition_prompt(
                self.instruction, feedback=feedback, previous_decomposition=previous
            )
            raw = self.complete(prompt)
            parsed = self._normalize_decomposition(self._parse_json(raw), self.instruction)
            issues = self._validate_subtasks(parsed["subtasks"] if parsed else [], self.instruction)
            if parsed and issues and attempt == max_attempts:
                result = {
                    "status": "success",
                    "instruction": self.instruction,
                    "parsed": parsed,
                    "validation": {"attempt": attempt, "issues": issues},
                }
                accepted = self._sanitize_decomposition_after_retry(
                    result
                ) or self._accept_decomposition_after_retry(result)
                if accepted:
                    parsed = accepted["parsed"]
                    issues = []
            if parsed and not issues:
                try:
                    return repair(self.instruction, parsed)
                except ValueError as exc:
                    issues.append(str(exc))
            feedback = "; ".join(issues)
            previous = parsed
        raise ValueError(
            f"Instruction decomposition failed validation after {max_attempts} attempts: {feedback}"
        )

    @staticmethod
    def _parse_json(text: Any) -> Any:
        if not isinstance(text, str):
            return None
        for candidate in DecompositionAnnotator._extract_json_candidates(text):
            try:
                return json.loads(candidate)
            except Exception:
                continue
        return None

    @staticmethod
    def _extract_json_candidates(text: str) -> List[str]:
        candidates: List[str] = []
        stripped = text.strip()
        candidates.extend(
            match.group(1).strip()
            for match in re.finditer(r"```(?:json|json5)?\s*(.*?)```", text, flags=re.I | re.S)
            if match.group(1).strip()
        )

        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            stack = 0
            start = None
            for idx, ch in enumerate(text):
                if ch == open_ch:
                    if stack == 0:
                        start = idx
                    stack += 1
                elif ch == close_ch and stack:
                    stack -= 1
                    if stack == 0 and start is not None:
                        candidate = text[start : idx + 1].strip()
                        if candidate:
                            candidates.append(candidate)
                        start = None

        if stripped.startswith(("```", "{", "[")):
            candidates.append(stripped)

        unique_candidates: List[str] = []
        seen = set()
        for candidate in candidates:
            if candidate and candidate not in seen:
                unique_candidates.append(candidate)
                seen.add(candidate)
        return unique_candidates

    @staticmethod
    def _normalize_decomposition(
        data: Any,
        instruction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if isinstance(data, dict):
            draft = data.get("draft", [])
            self_check = data.get("self-check", data.get("self_check", ""))
            items = data.get("subtasks", [])
        elif isinstance(data, list):
            draft = []
            self_check = ""
            items = data
        else:
            return None

        if not isinstance(items, list):
            return None

        subtasks: List[Dict[str, Any]] = []
        for item in items:
            if isinstance(item, str):
                subtask = item
                key_objects = []
            elif isinstance(item, dict):
                subtask = item.get("subtask", "")
                key_objects = item.get("key_objects_or_locations", [])
                if not key_objects:
                    key_objects = item.get(
                        "key_objects", item.get("objects", item.get("locations", []))
                    )
            else:
                continue

            subtask_clean = re.sub(r"^\s*\d+\s*[\)\.\-:]*\s*", "", str(subtask)).strip()
            if not subtask_clean:
                continue
            key_objects_clean: List[str] = []
            if isinstance(key_objects, list):
                key_objects_clean = [str(obj).strip() for obj in key_objects if str(obj).strip()]
            subtasks.append(
                {
                    "subtask": subtask_clean,
                    "key_objects_or_locations": key_objects_clean,
                }
            )

        if not subtasks:
            return None

        if not isinstance(draft, list):
            draft = [str(draft)] if str(draft).strip() else []
        draft_clean = [str(item).strip() for item in draft if str(item).strip()]
        normalized = {
            "draft": draft_clean,
            "self-check": str(self_check).strip(),
            "subtasks": subtasks,
        }
        normalized["subtasks"] = DecompositionAnnotator._append_omitted_terminal_instruction(
            normalized["subtasks"],
            instruction=instruction,
        )
        normalized["subtasks"] = DecompositionAnnotator._postprocess_decomposition_objects(
            normalized["subtasks"],
            instruction=instruction,
        )
        for st in normalized["subtasks"]:
            if not isinstance(st, dict):
                continue
            checklist = DecompositionAnnotator._normalize_checklist_items(
                st.get("key_objects_or_locations", []),
                subtask_text=st.get("subtask", ""),
            )
            st["key_objects_or_locations"] = checklist
            turns, objects = DecompositionAnnotator._split_checklist_items(checklist)
            st["turn_actions"] = turns
            st["objects"] = objects
        return normalized

    # --- turn / object checklist helpers (new cot_grounding flow) ---------

    TURN_KEYWORDS = ("turn", "veer", "bear", "pivot", "swing", "spin", "face")
    BARE_SPATIAL_LABELS = {
        "left",
        "right",
        "front",
        "back",
        "ahead",
        "forward",
        "backward",
        "behind",
        "straight",
        "up",
        "down",
        "top",
        "bottom",
        "middle",
        "center",
        "centre",
        "side",
        "end",
        "start",
        "beginning",
        "inside",
        "outside",
        "upstairs",
        "downstairs",
    }
    # These tokens may describe a relative location, but are not independently
    # pointable objects.  A spatial head is retained only when the original
    # subtask contains a complete phrase that binds it to the following object
    # item(s), e.g. ``corner`` + ``bar`` -> ``corner of the bar``.
    STANDALONE_SPATIAL_OBJECT_LABELS = BARE_SPATIAL_LABELS | {
        "between",
        "corner",
        "where",
        "there",
    }
    NON_OBJECT_LABELS = {
        "will",
        "where",
        "there",
        "that's where",
        "that is where",
    }

    @staticmethod
    def _normalize_turn_phrase(phrase: Any, subtask_text: Any = None) -> Optional[str]:
        """Return a normalized turn phrase ("turn left" / "turn right" /
        "turn around" / "turn") when `phrase` denotes a turning action, else
        None. Used to split a flat checklist into turn vs object items.

        If a text model invents a left/right/around direction that is not explicitly
        present in the subtask text, downgrade it to direction-agnostic "turn".
        Instructions like "turn the corner" require turning, but the direction
        is intentionally unknown at decomposition time.
        """
        text = str(phrase).strip().lower()
        if not text:
            return None
        if not any(k in text for k in DecompositionAnnotator.TURN_KEYWORDS):
            return None
        subtask = str(subtask_text or "").strip().lower()
        explicit_turn_round = bool(re.search(r"\bturn(?:s|ed|ing)?\s+round\b", text))
        if (
            "around" in text
            or "180" in text
            or "about-face" in text
            or "about face" in text
            or explicit_turn_round
        ):
            if subtask and not DecompositionAnnotator._subtask_explicitly_allows_turn_direction(
                subtask, "around"
            ):
                return "turn"
            return "turn around"
        if "left" in text:
            if subtask and not DecompositionAnnotator._subtask_explicitly_allows_turn_direction(
                subtask, "left"
            ):
                return "turn"
            return "turn left"
        if "right" in text:
            if subtask and not DecompositionAnnotator._subtask_explicitly_allows_turn_direction(
                subtask, "right"
            ):
                return "turn"
            return "turn right"
        return "turn"

    @staticmethod
    def _subtask_explicitly_allows_turn_direction(subtask_text: str, direction: str) -> bool:
        text = str(subtask_text or "").lower()
        if direction == "left":
            return bool(re.search(r"\b(?:left|leftward|left-hand|leftmost)\b", text))
        if direction == "right":
            return bool(re.search(r"\b(?:right|rightward|right-hand|rightmost)\b", text))
        if direction == "around":
            return bool(
                re.search(
                    r"\b(?:around|back|backward|backwards|u[- ]?turn|180|opposite)\b"
                    r"|\bturn(?:s|ed|ing)?\s+round\b",
                    text,
                )
            )
        return False

    @staticmethod
    def _normalize_checklist_items(items: Any, subtask_text: Any = None) -> List[str]:
        """Normalize checklist turn items while preserving object/place items.

        The text model sometimes guesses "turn left/right" for generic phrases such as
        "turn the corner". Keep the checklist itself clean so persisted
        annotation JSON does not contain invented directions.
        """
        normalized: List[str] = []
        if not isinstance(items, (list, tuple)):
            return normalized
        for item in items:
            expanded = DecompositionAnnotator._expand_counted_checklist_item(item)
            for phrase in expanded:
                normalized_turn = DecompositionAnnotator._normalize_turn_phrase(
                    phrase,
                    subtask_text=subtask_text,
                )
                out = normalized_turn if normalized_turn is not None else phrase
                # The checklist describes occurrences. Do not collapse equal
                # strings: they may be separate turns or explicitly counted
                # instances of the same object type.
                normalized.append(out)
        if subtask_text:
            return DecompositionAnnotator._restore_explicit_turns_in_source_order(
                subtask_text,
                normalized,
            )
        return normalized

    @classmethod
    def _explicit_directional_turn_mentions(
        cls,
        subtask_text: Any,
    ) -> List[Tuple[int, int, str]]:
        """Extract every explicit left/right/around turn from source text."""
        source = str(subtask_text or "")
        if not source.strip():
            return []
        action = r"turn(?:s|ed|ing)?"
        modifier = r"(?:(?:hard|sharp|tight|slight|slightly|directly)\s+)*"
        patterns = (
            (
                "turn around",
                rf"\b(?:{action}\s+{modifier}(?:back\s+around|around|round|back)|"
                rf"{action}\s+{modifier}180(?:[- ]?degree(?:s)?)?|"
                r"(?:make|take)\s+(?:an?\s+)?u[- ]?turn|u[- ]?turn|about[- ]face)\b",
            ),
            (
                "turn left",
                rf"\b(?:{action}\s+{modifier}(?:to\s+the\s+)?left|"
                r"(?:make|take)\s+(?:a\s+)?left(?:\s+turn)?)\b",
            ),
            (
                "turn right",
                rf"\b(?:{action}\s+{modifier}(?:to\s+the\s+)?right|"
                r"(?:make|take)\s+(?:a\s+)?right(?:\s+turn)?)\b",
            ),
        )
        mentions: List[Tuple[int, int, str]] = []
        occupied: List[Tuple[int, int]] = []
        for normalized, pattern in patterns:
            for match in re.finditer(pattern, source, flags=re.I):
                span = (int(match.start()), int(match.end()))
                if any(span[0] < end and start < span[1] for start, end in occupied):
                    continue
                mentions.append((span[0], span[1], normalized))
                occupied.append(span)
        mentions.sort(key=lambda item: (item[0], item[1]))
        return mentions

    @classmethod
    def _restore_explicit_turns_in_source_order(
        cls,
        subtask_text: Any,
        checklist: Sequence[Any],
    ) -> List[str]:
        """Insert omitted explicit turns and order the checklist by source span.

        Directional turn entries are rebuilt from the source text, making the
        source authoritative and preserving repeated turns. Other checklist
        entries are retained and positioned by their first unused occurrence.
        """
        source = str(subtask_text or "")
        turns = cls._explicit_directional_turn_mentions(source)
        if not turns:
            return [str(item).strip() for item in checklist if str(item).strip()]

        events: List[Tuple[int, int, int, str]] = [
            (start, 0, index, normalized) for index, (start, _end, normalized) in enumerate(turns)
        ]
        explicit_spans = [(start, end) for start, end, _normalized in turns]
        occurrence_cursor: Dict[str, int] = {}
        unmatched_base = len(source) + 1
        stable_index = len(events)
        for raw in checklist:
            item = str(raw or "").strip()
            if not item:
                continue
            normalized_turn = cls._normalize_turn_phrase(item, subtask_text=source)
            if normalized_turn in {"turn left", "turn right", "turn around"}:
                # Every explicit directional turn is already represented by
                # the authoritative source-derived events above.
                continue
            if normalized_turn == "turn":
                action_matches = list(
                    re.finditer(
                        r"\bturn(?:s|ed|ing)?\b",
                        source,
                        flags=re.I,
                    )
                )
                generic_matches = [
                    match
                    for match in action_matches
                    if not any(
                        int(match.start()) < end and start < int(match.end())
                        for start, end in explicit_spans
                    )
                ]
                used = occurrence_cursor.get("__generic_turn__", 0)
                if used >= len(generic_matches):
                    # A generic checklist entry that corresponds to an
                    # explicit source turn is replaced by that source-derived
                    # directional event instead of being duplicated.
                    continue
                position = int(generic_matches[used].start())
                occurrence_cursor["__generic_turn__"] = used + 1
                events.append((position, 0, stable_index, "turn"))
                stable_index += 1
                continue

            pattern = cls._literal_phrase_pattern(item)
            matches = (
                list(re.finditer(rf"(?<!\w){pattern}(?!\w)", source, flags=re.I)) if pattern else []
            )
            key = cls._normalized_object_label(item)
            used = occurrence_cursor.get(key, 0)
            if used < len(matches):
                position = int(matches[used].start())
                occurrence_cursor[key] = used + 1
            else:
                position = unmatched_base + stable_index
            events.append((position, 1, stable_index, item))
            stable_index += 1

        events.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in events]

    _COUNT_WORDS = {
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }

    @classmethod
    def _expand_counted_checklist_item(cls, item: Any) -> List[str]:
        phrase = str(item).strip()
        if not phrase:
            return []
        match = re.match(
            r"^(?P<count>\d+|two|three|four|five|six|seven|eight|nine|ten)\s+"
            r"(?P<label>[A-Za-z][A-Za-z' -]*?)\s*$",
            phrase,
            flags=re.I,
        )
        if not match:
            return [phrase]
        raw_count = match.group("count").lower()
        try:
            count = int(raw_count)
        except ValueError:
            count = int(cls._COUNT_WORDS.get(raw_count, 1))
        if count <= 1:
            return [phrase]
        label = cls._singularize_counted_label(match.group("label").strip())
        return [label for _ in range(count)]

    @staticmethod
    def _singularize_counted_label(label: str) -> str:
        words = str(label).strip().split()
        if not words:
            return str(label).strip()
        last = words[-1]
        lower = last.lower()
        if lower.endswith("ies") and len(last) > 3:
            words[-1] = last[:-3] + "y"
        elif (
            lower.endswith("ches")
            or lower.endswith("shes")
            or lower.endswith("xes")
            or lower.endswith("zes")
        ):
            words[-1] = last[:-2]
        elif lower.endswith("ses") and not lower.endswith("sses"):
            words[-1] = last[:-2]
        elif lower.endswith("s") and not lower.endswith("ss"):
            words[-1] = last[:-1]
        return " ".join(words)

    @staticmethod
    def _is_bare_spatial_label(label: Any) -> bool:
        text = re.sub(r"<[^>]+>", "", str(label or ""))
        text = re.sub(r"[_/\\-]+", " ", text)
        text = re.sub(r"[^\w\s]", " ", text.lower())
        text = re.sub(r"\s+", " ", text).strip()
        return text in DecompositionAnnotator.BARE_SPATIAL_LABELS

    @staticmethod
    def _invalid_bare_spatial_labels(labels: Sequence[Any]) -> List[str]:
        invalid: List[str] = []
        for raw in labels or []:
            label = str(raw or "").strip()
            if (
                label
                and DecompositionAnnotator._is_bare_spatial_label(label)
                and label not in invalid
            ):
                invalid.append(label)
        return invalid

    @staticmethod
    def _normalized_object_label(label: Any) -> str:
        text = re.sub(r"<[^>]+>", "", str(label or ""))
        text = re.sub(r"[_/\\-]+", " ", text)
        text = re.sub(r"[^\w\s']", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _is_standalone_spatial_object_label(cls, label: Any) -> bool:
        return cls._normalized_object_label(label) in cls.STANDALONE_SPATIAL_OBJECT_LABELS

    @classmethod
    def _is_non_object_label(cls, label: Any) -> bool:
        return cls._normalized_object_label(label) in cls.NON_OBJECT_LABELS

    @staticmethod
    def _literal_phrase_pattern(phrase: Any) -> str:
        words = re.findall(r"[A-Za-z0-9']+", str(phrase or ""))
        if not words:
            return ""
        return r"\s+".join(re.escape(word) for word in words)

    @staticmethod
    def _whitespace_flexible_source_pattern(phrase: Any) -> str:
        parts = re.split(r"\s+", str(phrase or "").strip())
        return r"\s+".join(re.escape(part) for part in parts if part)

    @classmethod
    def _match_complete_spatial_phrase(
        cls,
        spatial_label: Any,
        following_items: Sequence[Any],
        subtask_text: Any,
    ) -> Tuple[Optional[str], int]:
        """Recover a complete relative-place phrase from the source text.

        The return value is ``(matched_source_phrase, consumed_item_count)``.
        Only checklist items *following* the spatial head may be consumed, so
        the deterministic repair preserves the text model's source ordering.
        """
        head = cls._normalized_object_label(spatial_label)
        source = str(subtask_text or "")
        if not head or not source:
            return None, 0

        concrete: List[Tuple[int, str]] = []
        for offset, raw in enumerate(following_items, start=1):
            phrase = str(raw or "").strip()
            if not phrase:
                continue
            if cls._normalize_turn_phrase(phrase, subtask_text=source) is not None:
                continue
            if cls._is_standalone_spatial_object_label(phrase) or cls._is_non_object_label(phrase):
                continue
            concrete.append((offset, phrase))

        head_pattern = cls._literal_phrase_pattern(head)
        if not head_pattern:
            return None, 0

        def source_match(pattern: str) -> Optional[str]:
            match = re.search(rf"(?<!\w)({pattern})(?!\w)", source, flags=re.I)
            return match.group(1).strip() if match else None

        # ``between`` describes the relation between two independently
        # pointable landmarks. Drop the relation word and keep those landmarks
        # separate (e.g. between + bar + chairs -> bar, chairs).
        if head == "between":
            return None, 0

        # Single-object relations consume only the immediately following
        # object. Never jump over another checklist item merely because a
        # later noun happens to complete a phrase in the source text.
        for offset, concrete_label in concrete[:1]:
            if offset != 1:
                break
            object_pattern = cls._literal_phrase_pattern(concrete_label)
            if not object_pattern:
                continue
            patterns: List[str] = []
            if head == "corner":
                patterns.append(rf"{head_pattern}\s+of\s+(?:the\s+)?{object_pattern}")
            elif head in {
                "left",
                "right",
                "front",
                "back",
                "ahead",
                "behind",
                "top",
                "bottom",
                "middle",
                "center",
                "centre",
                "side",
                "end",
                "start",
                "beginning",
            }:
                patterns.append(rf"{head_pattern}\s+of\s+(?:the\s+)?{object_pattern}")
            elif head in {"inside", "outside"}:
                patterns.append(rf"{head_pattern}\s+(?:of\s+)?(?:the\s+)?{object_pattern}")
            for pattern in patterns:
                matched = source_match(pattern)
                if matched:
                    return matched, offset
        return None, 0

    @classmethod
    def _postprocess_subtask_objects(cls, subtask: Dict[str, Any]) -> Dict[str, Any]:
        fixed = copy.deepcopy(subtask)
        subtask_text = str(fixed.get("subtask", ""))
        checklist = cls._normalize_checklist_items(
            fixed.get("key_objects_or_locations", []),
            subtask_text=subtask_text,
        )
        processed: List[str] = []
        index = 0
        while index < len(checklist):
            item = str(checklist[index] or "").strip()
            if not item:
                index += 1
                continue
            normalized_turn = cls._normalize_turn_phrase(item, subtask_text=subtask_text)
            if normalized_turn is not None:
                processed.append(normalized_turn)
                index += 1
                continue
            if cls._is_standalone_spatial_object_label(item):
                matched, consumed = cls._match_complete_spatial_phrase(
                    item,
                    checklist[index + 1 :],
                    subtask_text,
                )
                if matched:
                    processed.append(matched)
                    index += 1 + int(consumed)
                    continue
                # A relative/directional token with no complete source phrase
                # is not a pointable object or place.
                index += 1
                continue
            if cls._is_non_object_label(item):
                index += 1
                continue
            processed.append(item)
            index += 1

        fixed["key_objects_or_locations"] = cls._restore_explicit_turns_in_source_order(
            subtask_text,
            processed,
        )
        return fixed

    @classmethod
    def _merge_adjacent_subtask_text(
        cls,
        previous_text: Any,
        last_text: Any,
        instruction: Optional[str],
    ) -> str:
        previous = str(previous_text or "").strip()
        last = str(last_text or "").strip()
        source = str(instruction or "")
        if source and previous and last:
            # Preserve punctuation in the matched span: merged subtasks must
            # remain exact source substrings, including the final full stop.
            previous_pattern = cls._whitespace_flexible_source_pattern(previous)
            last_pattern = cls._whitespace_flexible_source_pattern(last)
            if previous_pattern and last_pattern:
                previous_match = re.search(previous_pattern, source, flags=re.I)
                if previous_match:
                    last_match = re.search(
                        last_pattern,
                        source[previous_match.end() :],
                        flags=re.I,
                    )
                    if last_match:
                        last_end = previous_match.end() + last_match.end()
                        return source[previous_match.start() : last_end].strip()
        return " ".join(part for part in (previous, last) if part).strip()

    @staticmethod
    def _is_terminal_instruction_suffix(value: Any) -> bool:
        """Return whether an uncovered instruction suffix is only a stop cue.

        This intentionally recognizes terminal imperatives and common R2R
        paraphrases, but not a suffix that starts with another navigation
        command.  For example, ``Enter the room. Stop there.`` must not be
        silently reduced to only ``Stop there.``.
        """
        text = str(value or "")
        if not text.strip():
            return False
        # Separators and sentence connectors may sit between the last covered
        # subtask and the omitted terminal clause.
        text = re.sub(
            r"^[\s,;:—–-]*(?:(?:and\s+then|and|then)\b[\s,;:—–-]*)?",
            "",
            text,
            count=1,
            flags=re.I,
        ).lstrip()
        if not text:
            return False
        if not re.match(
            r"(?:"
            r"stop\b|wait\b|stay\b|remain\b|stand\b|"
            r"(?:that(?:'s|\s+is)|this\s+is)\s+where\b|"
            r"you(?:'ll|\s+will|\s+should|\s+can)\s+(?:stop|wait|stay|remain)\b"
            r")",
            text,
            flags=re.I,
        ):
            return False
        # A real terminal suffix cannot resume navigation after the stop cue.
        # Keep subordinate wording such as "Stop after walking past the sofa",
        # but reject a later imperative sentence/clause such as
        # "Stop by the rug. Then enter the bedroom.".
        resumed_navigation = re.search(
            r"(?:[.!?;]\s*|,\s*(?:and\s+then|then)\s+)"
            r"(?:(?:and\s+then|and|then)\s+)?"
            r"(?:walk|move|go|head|proceed|continue|enter|exit|turn|cross|"
            r"pass|climb|follow)\b",
            text,
            flags=re.I,
        )
        return resumed_navigation is None

    @classmethod
    def _append_omitted_terminal_instruction(
        cls,
        subtasks: Sequence[Dict[str, Any]],
        instruction: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Append an omitted final STOP/WAIT clause to the last subtask.

        The text model occasionally covers the final destination but drops a short
        trailing sentence such as ``Stop there.`` or ``Stop and wait just
        inside that room.``.  Recover that source suffix deterministically so
        progress annotation retains the explicit terminal condition.  The
        repair is source-faithful and idempotent; unrelated omitted movement
        instructions remain validation failures instead of being hidden.
        """
        processed = [copy.deepcopy(subtask) for subtask in subtasks if isinstance(subtask, dict)]
        source = str(instruction or "")
        if not processed or not source.strip():
            return processed

        last_text = str(processed[-1].get("subtask", "") or "").strip()
        last_pattern = cls._whitespace_flexible_source_pattern(last_text)
        if not last_pattern:
            return processed
        matches = list(re.finditer(last_pattern, source, flags=re.I))
        for match in reversed(matches):
            suffix = source[match.end() :]
            if not cls._is_terminal_instruction_suffix(suffix):
                continue
            # Slice from the source instead of concatenating so punctuation,
            # CRLFs, repeated spaces, and original casing remain authoritative.
            processed[-1]["subtask"] = source[match.start() :].strip()
            break
        return processed

    @classmethod
    def _postprocess_decomposition_objects(
        cls,
        subtasks: Sequence[Dict[str, Any]],
        instruction: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Sanitize object lists, then merge a terminal under-specified task.

        A zero-object terminal fragment is handled as well: it has even less
        grounding information than the requested one-object case and commonly
        represents text such as "That's where you will wait.".  Repeating the
        check after a merge makes the result stable when it is normalized or
        loaded again later.
        """
        processed = [
            cls._postprocess_subtask_objects(st) for st in subtasks if isinstance(st, dict)
        ]
        while len(processed) > 1:
            last = processed[-1]
            _, last_objects = cls._split_checklist_items(
                last.get("key_objects_or_locations", []),
                subtask_text=last.get("subtask", ""),
            )
            if len(last_objects) > 1:
                break
            previous = processed[-2]
            merged = {
                "subtask": cls._merge_adjacent_subtask_text(
                    previous.get("subtask", ""),
                    last.get("subtask", ""),
                    instruction,
                ),
                "key_objects_or_locations": [
                    *(previous.get("key_objects_or_locations", []) or []),
                    *(last.get("key_objects_or_locations", []) or []),
                ],
            }
            processed[-2:] = [cls._postprocess_subtask_objects(merged)]
        return processed

    @staticmethod
    def _is_weak_room_area_label(label: Any) -> bool:
        low = re.sub(r"\s+", " ", str(label or "").strip().lower())
        if not low:
            return False
        if re.search(
            r"\b(?:room|area|hallway|corridor|lounge|lobby|foyer|entry|entryway|"
            r"kitchen|bedroom|bathroom|living|dining|office|laundry|garage|landing)\b",
            low,
        ):
            if re.search(
                r"\b(?:door|doorway|opening|stair|stairs|staircase|railing|closet|"
                r"bed|sofa|couch|table|desk|chair|counter|island|cabinet|wardrobe)\b",
                low,
            ):
                return False
            return True
        return False

    @classmethod
    def _sanitize_checklist_items(
        cls,
        items: Any,
        subtask_text: Any = None,
    ) -> Tuple[List[str], Dict[str, Any]]:
        checklist = cls._normalize_checklist_items(items, subtask_text=subtask_text)
        turns, objects = cls._split_checklist_items(checklist, subtask_text=subtask_text)
        removed_invalid = cls._invalid_bare_spatial_labels(objects)
        objects = [obj for obj in objects if obj not in removed_invalid]

        sanitized: List[str] = []
        for item in checklist:
            normalized_turn = cls._normalize_turn_phrase(item, subtask_text=subtask_text)
            if normalized_turn is not None:
                if normalized_turn in turns:
                    sanitized.append(normalized_turn)
                continue
            if item in objects:
                sanitized.append(item)

        meta = {
            "removed_invalid": removed_invalid,
        }
        return sanitized, meta

    @classmethod
    def _sanitize_decomposition_after_retry(
        cls, result: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        parsed = result.get("parsed") if isinstance(result, dict) else None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("subtasks"), list):
            return None
        sanitized_parsed = copy.deepcopy(parsed)
        changes: List[Dict[str, Any]] = []
        for idx, st in enumerate(sanitized_parsed.get("subtasks", []), start=1):
            if not isinstance(st, dict):
                continue
            before = [
                str(item).strip()
                for item in (st.get("key_objects_or_locations") or [])
                if str(item).strip()
            ]
            after, meta = cls._sanitize_checklist_items(
                before,
                subtask_text=st.get("subtask", ""),
            )
            if after != before or meta.get("removed_invalid"):
                changes.append(
                    {
                        "subtask_index": int(idx),
                        "before": before,
                        "after": after,
                        **meta,
                    }
                )
            st["key_objects_or_locations"] = after
            turns, objects = cls._split_checklist_items(after, subtask_text=st.get("subtask", ""))
            st["turn_actions"] = turns
            st["objects"] = objects

        if not changes:
            return None

        hard_issues = cls._validate_subtasks(
            sanitized_parsed.get("subtasks", []),
            result.get("instruction"),
            enforce_count=True,
            allow_single_key_after_sanitize=True,
        )
        if hard_issues:
            return None

        sanitized_result = dict(result)
        sanitized_result["status"] = "success"
        sanitized_result.pop("reason", None)
        sanitized_result["parsed"] = sanitized_parsed
        validation = dict(sanitized_result.get("validation") or {})
        validation["original_issues"] = list(validation.get("issues") or [])
        validation["issues"] = []
        validation["sanitized_after_retry"] = True
        sanitized_result["validation"] = validation
        sanitized_result["sanitization"] = {
            "reason": "validation_failed_after_retry",
            "changes": changes,
        }
        return sanitized_result

    @classmethod
    def _accept_decomposition_after_retry(cls, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Accept the final revised decomposition even if soft validation fails.

        The progress/COT pipeline can still use a parsed, ordered subtask list
        when a checklist-count rule remains imperfect. Subtask fidelity and
        checklist semantics remain hard requirements: a non-source subtask or
        an invalid standalone spatial label must never be downgraded to a
        non-blocking issue.
        """
        parsed = result.get("parsed") if isinstance(result, dict) else None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("subtasks"), list):
            return None
        if not parsed.get("subtasks"):
            return None

        accepted_parsed = copy.deepcopy(parsed)
        changes: List[Dict[str, Any]] = []
        for idx, st in enumerate(accepted_parsed.get("subtasks", []), start=1):
            if not isinstance(st, dict):
                continue
            before = [
                str(item).strip()
                for item in (st.get("key_objects_or_locations") or [])
                if str(item).strip()
            ]
            after, meta = cls._sanitize_checklist_items(
                before,
                subtask_text=st.get("subtask", ""),
            )
            if after != before or meta.get("removed_invalid"):
                changes.append(
                    {
                        "subtask_index": int(idx),
                        "before": before,
                        "after": after,
                        **meta,
                    }
                )
            st["key_objects_or_locations"] = after
            turns, objects = cls._split_checklist_items(after, subtask_text=st.get("subtask", ""))
            st["turn_actions"] = turns
            st["objects"] = objects

        # Retry exhaustion is allowed to relax only the 2--3 item count.  Run
        # the validator with count checks disabled so source-substring and
        # invalid-label failures remain blocking.  Previously every remaining
        # issue was accepted here, which could persist hallucinated/duplicated
        # route text as a supposedly successful decomposition.
        hard_issues = cls._validate_subtasks(
            accepted_parsed.get("subtasks", []),
            result.get("instruction"),
            enforce_count=False,
        )
        if hard_issues:
            return None

        accepted_result = dict(result)
        accepted_result["status"] = "success"
        accepted_result["reason"] = "validation_failed_after_retry_accepted"
        accepted_result["parsed"] = accepted_parsed

        validation = dict(accepted_result.get("validation") or {})
        original_issues = list(validation.get("issues") or [])
        validation["original_issues"] = list(validation.get("original_issues") or original_issues)
        validation["non_blocking_issues"] = original_issues
        validation["issues"] = []
        validation["accepted_after_retry"] = True
        accepted_result["validation"] = validation
        accepted_result["acceptance"] = {
            "reason": "validation_failed_after_retry",
            "non_blocking_issues": original_issues,
            "sanitization_changes": changes,
        }
        return accepted_result

    @staticmethod
    def _split_checklist_items(items: Any, subtask_text: Any = None) -> Tuple[List[str], List[str]]:
        """Split a flat checklist into (turn_actions, objects). Turn actions
        are normalized; object/place phrases keep their original wording."""
        turns: List[str] = []
        objects: List[str] = []
        if isinstance(items, (list, tuple)):
            for item in items:
                phrase = str(item).strip()
                if not phrase:
                    continue
                normalized_turn = DecompositionAnnotator._normalize_turn_phrase(
                    phrase,
                    subtask_text=subtask_text,
                )
                if normalized_turn is not None:
                    turns.append(normalized_turn)
                else:
                    objects.append(phrase)
        return turns, objects

    @staticmethod
    def _normalize_for_substring(text: Any) -> str:
        return re.sub(r"\s+", " ", str(text).strip().lower())

    @staticmethod
    def _validate_subtasks(
        subtasks: Any,
        instruction: Optional[str],
        enforce_count: bool = True,
        allow_single_key_after_sanitize: bool = False,
    ) -> List[str]:
        """Programmatic post-check: substring fidelity + checklist item count.

        Returns a list of human-readable issue strings (empty == valid). Fed
        back into the decomposition prompt on retry.
        """
        issues: List[str] = []
        if not isinstance(subtasks, list) or not subtasks:
            return ["no subtasks were produced"]
        norm_instruction = (
            DecompositionAnnotator._normalize_for_substring(instruction) if instruction else ""
        )
        for idx, st in enumerate(subtasks, start=1):
            if not isinstance(st, dict):
                issues.append(f"subtask {idx} is not a JSON object")
                continue
            subtask_text = str(st.get("subtask", "")).strip()
            if not subtask_text:
                issues.append(f"subtask {idx} has an empty `subtask` string")
                continue
            if norm_instruction:
                norm_sub = DecompositionAnnotator._normalize_for_substring(subtask_text)
                if norm_sub and norm_sub not in norm_instruction:
                    issues.append(
                        f'subtask {idx} "{subtask_text}" is not an exact substring of the instruction'
                    )
            turns, objects = DecompositionAnnotator._split_checklist_items(
                st.get("key_objects_or_locations", []),
                subtask_text=st.get("subtask", ""),
            )
            invalid_objects = DecompositionAnnotator._invalid_bare_spatial_labels(objects)
            if invalid_objects:
                issues.append(
                    f"subtask {idx} checklist has invalid standalone spatial/directional item(s): "
                    f"{', '.join(invalid_objects)}; use complete landmark phrases or merge with adjacent subtasks"
                )
            count = len(turns) + len(objects)
            if enforce_count and count < 2 and not (allow_single_key_after_sanitize and count == 1):
                issues.append(
                    f"subtask {idx} checklist has only {count} key element(s); "
                    "revise by merging with an adjacent subtask or adding another explicit "
                    "turning action/object/place from the same subtask so the count is 2 to 3"
                )
            explicit_turns = [
                normalized
                for _start, _end, normalized in DecompositionAnnotator._explicit_directional_turn_mentions(
                    subtask_text
                )
            ]
            complete_explicit_turns = bool(explicit_turns) and turns == explicit_turns
            explicit_turn_overflow = complete_explicit_turns and len(objects) <= 3
            if enforce_count and count > 3 and not explicit_turn_overflow:
                issues.append(
                    f"subtask {idx} checklist has {count} key elements; "
                    "revise by splitting the subtask into smaller exact-substring subtasks "
                    "with clear completion conditions. Never remove an explicit turn "
                    "left/right/around merely to satisfy the count limit"
                )
        return issues
