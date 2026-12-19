from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REQUIRED_TARGET_KEYS = {
    "last_step",
    "completed",
    "current_task",
    "key_markings",
    "reasoning",
    "action",
    "target_point",
}
TARGET_POINT_OPTIONAL_KEYS = REQUIRED_TARGET_KEYS - {"target_point"}
# Inference-only JSON recovery is deliberately narrower than JSON5.  These are
# the only keys in the public navigation decision contracts, and only the four
# fields below are known to carry string values.  Keeping the allow-list here
# prevents a malformed coordinate, object, or list from being reinterpreted as
# prose merely because quoting it would make ``json.loads`` succeed.
_JSON_REPAIR_KNOWN_KEYS = (
    "current_task",
    "action",
    "type",
    "direction",
    "target_point",
    "label",
    "point_2d",
    "last_step",
    "completed",
    "key_markings",
    "reasoning",
)
_JSON_REPAIR_KNOWN_KEY_SET = frozenset(_JSON_REPAIR_KNOWN_KEYS)
_JSON_REPAIR_STRING_FIELDS = frozenset(
    {
        "current_task",
        "type",
        "direction",
        "label",
    }
)
_JSON_REPAIR_KEY_RE = re.compile(
    r'(?P<prefix>[{,]\s*)(?P<left>"?)(?P<key>'
    + "|".join(re.escape(key) for key in _JSON_REPAIR_KNOWN_KEYS)
    + r')(?P<right>"?)(?P<suffix>\s*:)',
)
_JSON_REPAIR_STRAY_KEY_QUOTE_RE = re.compile(
    r'(?P<prefix>[{,]\s*)"\s*"(?P<key>'
    + "|".join(re.escape(key) for key in _JSON_REPAIR_KNOWN_KEYS)
    + r')"(?P<suffix>\s*:)',
)
_JSON_REPAIR_STRING_FIELD_RE = re.compile(
    r'"(?P<field>' + "|".join(sorted(_JSON_REPAIR_STRING_FIELDS)) + r')"\s*:\s*',
)
_JSON_REPAIR_VALUE_BOUNDARY_RE = re.compile(
    r',\s*"(?:\\.|[^"\\])*"\s*:|[}\]]',
)
_JSON_REPAIR_ACTION_VALUES = frozenset({"move", "turn", "stop", "backtrack"})
_JSON_REPAIR_DIRECTION_VALUES = frozenset({"left", "right", "around"})
_JSON_REPAIR_MAX_COUNT = 12
_JSON_REPAIR_MAX_STRING_CHARS = 2048


def _json_unescaped_quote_positions(value: str) -> List[int]:
    """Return double-quote offsets that are not escaped by a backslash."""

    positions: List[int] = []
    for index, char in enumerate(value):
        if char != '"':
            continue
        backslashes = 0
        cursor = index - 1
        while cursor >= 0 and value[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2 == 0:
            positions.append(index)
    return positions


def _json_repair_string_content(
    field: str,
    raw_value: str,
) -> Optional[Tuple[str, str]]:
    """Return ``(content, repair_mode)`` for one missing-quote value.

    A repair is accepted only when the value has zero boundary quotes, one
    opening quote, or one closing quote.  Any interior/ambiguous quote is left
    untouched.  Action and direction values additionally use closed vocabularies.
    """

    core = str(raw_value).strip()
    if not core or len(core) > _JSON_REPAIR_MAX_STRING_CHARS:
        return None
    quote_positions = _json_unescaped_quote_positions(core)
    if not quote_positions:
        content = core
        mode = "missing_both_value_quotes"
    elif len(quote_positions) == 1 and quote_positions[0] == 0:
        content = core[1:].strip()
        mode = "missing_closing_value_quote"
    elif len(quote_positions) == 1 and quote_positions[0] == len(core) - 1:
        content = core[:-1].strip()
        mode = "missing_opening_value_quote"
    else:
        return None

    if not content or '"' in content:
        return None
    # Do not reinterpret JSON containers/literals or broken coordinate syntax
    # as a string.  Natural task and label prose may contain punctuation, but
    # not decision-structure braces or brackets.
    if any(char in content for char in "{}[]"):
        return None
    if content.casefold() in {"true", "false", "null", "nan", "infinity"}:
        return None
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", content):
        return None

    normalized = content.strip().casefold()
    if field == "type" and normalized not in _JSON_REPAIR_ACTION_VALUES:
        return None
    if field == "direction" and normalized not in _JSON_REPAIR_DIRECTION_VALUES:
        return None
    return content, mode


def _repair_navigation_json_syntax(
    candidate: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Conservatively repair known quote errors in one JSON candidate.

    This covers missing key/value quotes and one observed stray quote before
    an allow-listed key.  It does not parse JSON5 or repair commas, colons,
    brackets, coordinates, unknown fields, or enum spelling.  The caller must
    still parse the result with ``json.loads`` and validate the navigation
    schema before using it.
    """

    repaired = str(candidate)
    repairs: List[Dict[str, Any]] = []

    # Repair the observed ``," "action":`` failure mode.  This is not a
    # leading space inside the action key: it is an extra quoted whitespace
    # fragment immediately before an otherwise exact allow-listed key.
    search_from = 0
    while len(repairs) < _JSON_REPAIR_MAX_COUNT:
        match = _JSON_REPAIR_STRAY_KEY_QUOTE_RE.search(repaired, search_from)
        if match is None:
            break
        key = match.group("key")
        replacement = f"{match.group('prefix')}{json.dumps(key)}{match.group('suffix')}"
        repaired = f"{repaired[: match.start()]}{replacement}{repaired[match.end() :]}"
        repairs.append(
            {
                "field": key,
                "mode": "remove_stray_key_quote",
                "kind": "key",
            }
        )
        search_from = match.start() + len(replacement)

    # First quote missing known keys.  Requiring an object/field delimiter and
    # an allow-listed exact key avoids changing arbitrary prose.
    search_from = 0
    while len(repairs) < _JSON_REPAIR_MAX_COUNT:
        match = _JSON_REPAIR_KEY_RE.search(repaired, search_from)
        if match is None:
            break
        left = match.group("left")
        right = match.group("right")
        if left == '"' and right == '"':
            search_from = match.end()
            continue
        if left and not right:
            mode = "missing_closing_key_quote"
        elif right and not left:
            mode = "missing_opening_key_quote"
        else:
            mode = "missing_both_key_quotes"
        key = match.group("key")
        replacement = f"{match.group('prefix')}{json.dumps(key)}{match.group('suffix')}"
        repaired = f"{repaired[: match.start()]}{replacement}{repaired[match.end() :]}"
        repairs.append({"field": key, "mode": mode, "kind": "key"})
        search_from = match.start() + len(replacement)

    # Then quote only fields whose schema type is unconditionally string.
    search_from = 0
    while len(repairs) < _JSON_REPAIR_MAX_COUNT:
        match = _JSON_REPAIR_STRING_FIELD_RE.search(repaired, search_from)
        if match is None:
            break
        value_start = match.end()
        boundary = _JSON_REPAIR_VALUE_BOUNDARY_RE.search(repaired, value_start)
        if boundary is None:
            search_from = value_start
            continue
        raw_segment = repaired[value_start : boundary.start()]
        trailing_space = raw_segment[len(raw_segment.rstrip()) :]
        parsed = _json_repair_string_content(match.group("field"), raw_segment)
        if parsed is None:
            search_from = value_start
            continue
        content, mode = parsed
        replacement = json.dumps(content, ensure_ascii=False) + trailing_space
        repaired = f"{repaired[:value_start]}{replacement}{repaired[boundary.start() :]}"
        repairs.append(
            {
                "field": match.group("field"),
                "mode": mode,
                "kind": "value",
            }
        )
        search_from = value_start + len(replacement)

    return repaired, repairs


def _json_repair_audit(
    repairs: Sequence[Dict[str, Any]],
    *,
    source_offset: int,
) -> Dict[str, Any]:
    modes = {str(item.get("mode") or "") for item in repairs}
    if modes and modes == {"trim_key_whitespace"}:
        status = "json_key_whitespace_repaired"
    elif modes and modes == {"remove_stray_key_quote"}:
        status = "stray_json_key_quote_repaired"
    elif modes and all(mode.startswith("missing_") for mode in modes):
        status = "missing_json_quotes_repaired"
    else:
        status = "navigation_json_repaired"
    return {
        "status": status,
        "repair_count": len(repairs),
        "repaired_fields": [str(item.get("field") or "") for item in repairs],
        "repairs": [dict(item) for item in repairs],
        "source_offset": int(source_offset),
    }


def _repair_navigation_json_key_whitespace(
    obj: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Trim whitespace from allow-listed navigation JSON keys.

    Some checkpoints occasionally emit a syntactically valid key such as
    ``" action"``.  JSON decoding succeeds in that case, so missing-quote
    recovery never runs, but the navigation schema cannot find ``action``.
    Repair only keys in the public navigation contracts and reject an object
    if normalization would collide with another key in the same dictionary.
    """

    repairs: List[Dict[str, Any]] = []

    def visit(value: Any, path: str) -> Tuple[bool, Any]:
        if isinstance(value, dict):
            normalized: Dict[Any, Any] = {}
            for original_key, child in value.items():
                normalized_key = original_key
                should_repair = False
                if isinstance(original_key, str):
                    stripped_key = original_key.strip()
                    should_repair = bool(
                        stripped_key != original_key and stripped_key in _JSON_REPAIR_KNOWN_KEY_SET
                    )
                    if should_repair:
                        normalized_key = stripped_key
                if normalized_key in normalized:
                    return False, None
                child_path = (
                    f"{path}.{normalized_key}"
                    if isinstance(normalized_key, str)
                    else f"{path}[{normalized_key!r}]"
                )
                valid, normalized_child = visit(child, child_path)
                if not valid:
                    return False, None
                normalized[normalized_key] = normalized_child
                if should_repair:
                    repairs.append(
                        {
                            "field": str(normalized_key),
                            "original_field": str(original_key),
                            "mode": "trim_key_whitespace",
                            "kind": "key",
                            "path": child_path,
                        }
                    )
            return True, normalized
        if isinstance(value, list):
            normalized_items: List[Any] = []
            for index, child in enumerate(value):
                valid, normalized_child = visit(child, f"{path}[{index}]")
                if not valid:
                    return False, None
                normalized_items.append(normalized_child)
            return True, normalized_items
        return True, value

    valid, normalized_obj = visit(obj, "$")
    if not valid or not isinstance(normalized_obj, dict):
        return None, []
    return normalized_obj, repairs


def _iter_repaired_navigation_json_objects(
    text: str,
) -> Iterable[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Yield repaired objects while retaining the raw-output source offset."""

    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        repaired, repairs = _repair_navigation_json_syntax(cleaned[index:])
        if not repairs:
            continue
        try:
            obj, _ = decoder.raw_decode(repaired)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj, _json_repair_audit(repairs, source_offset=index)


def has_required_target_keys(
    obj: Dict[str, Any],
    *,
    allow_backtrack: bool = False,
) -> bool:
    if not isinstance(obj, dict):
        return False
    action = obj.get("action")
    action_type = str(action.get("type", "")).strip().lower() if isinstance(action, dict) else ""
    if allow_backtrack:
        if (
            not isinstance(obj.get("current_task"), str)
            or not str(obj.get("current_task")).strip()
            or not isinstance(action, dict)
        ):
            return False
        # Action Contract v2 is case-sensitive in the published SFT schema.
        # Do not execute values that training/eval would reject.
        if action.get("type") != action_type:
            return False
        base_keys = {"current_task", "action"}
        target = obj.get("target_point")

        def valid_target() -> bool:
            if not isinstance(target, dict) or set(target) != {"label", "point_2d"}:
                return False
            point = target.get("point_2d")
            return bool(
                isinstance(target.get("label"), str)
                and str(target.get("label")).strip()
                and isinstance(point, (list, tuple))
                and len(point) == 2
                and all(
                    isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 1000
                    for value in point
                )
            )

        if action_type == "backtrack":
            return set(obj) == base_keys and set(action) == {"type"}
        if action_type == "stop":
            return set(obj) == base_keys and set(action) == {"type"}
        if action_type == "move":
            return bool(
                set(obj) == base_keys | {"target_point"}
                and set(action) == {"type"}
                and valid_target()
            )
        if action_type == "turn":
            direction = str(action.get("direction", "")).strip().lower()
            return bool(
                set(action) == {"type", "direction"}
                and action.get("direction") == direction
                and direction in {"left", "right", "around"}
                and (
                    (set(obj) == base_keys)
                    or (set(obj) == base_keys | {"target_point"} and valid_target())
                )
            )
        return False
    # cot_grounding schema: trailing JSON carries current_task/action (+
    # target_point for move); reasoning lives in the surrounding <think>. Legacy
    # flat targets also satisfy {current_task, action}, so this covers both.
    if "current_task" in obj and isinstance(action, dict):
        if action_type in {"stop", "turn"}:
            return True
        return "target_point" in obj
    if not TARGET_POINT_OPTIONAL_KEYS.issubset(obj.keys()):
        return False
    if action_type in {"stop", "turn"}:
        return True
    return "target_point" in obj


def parse_json_object_with_audit(
    text: str,
    *,
    allow_backtrack: bool = False,
    require_cot_contract: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Parse a navigation decision and report any inference-only quote repair.

    Valid JSON always wins.  Conservative quote recovery is attempted only
    after all existing strict/extracted-object paths fail, and the repaired
    object must still pass the original navigation schema and Action Contract
    checks.
    """

    def normalize_candidate(
        obj: Dict[str, Any],
        *,
        source_offset: int,
        prior_audit: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        normalized, key_repairs = _repair_navigation_json_key_whitespace(obj)
        if normalized is None:
            return None, None
        if not key_repairs:
            return normalized, prior_audit
        prior_repairs = (
            list(prior_audit.get("repairs") or []) if isinstance(prior_audit, dict) else []
        )
        audit_offset = (
            int(prior_audit.get("source_offset", source_offset))
            if isinstance(prior_audit, dict)
            else int(source_offset)
        )
        return normalized, _json_repair_audit(
            prior_repairs + key_repairs,
            source_offset=audit_offset,
        )

    def v2_tags_match(obj: Dict[str, Any]) -> bool:
        """Enforce the textual half of Action Contract v2 at inference."""

        action = obj.get("action")
        action_type = (
            str(action.get("type", "")).strip().lower() if isinstance(action, dict) else ""
        )
        source = str(text)
        target_token_count = len(re.findall(r"<\s*/?\s*target\b", source, flags=re.I))
        exact_matches = list(
            re.finditer(
                r"<target>\s*([^<|]+?)\s*\|\s*\[\s*"
                r"(-?\d+)\s*,\s*(-?\d+)\s*\]\s*</target>",
                source,
            )
        )
        target = obj.get("target_point")
        if action_type in {"stop", "backtrack"} or target is None:
            return target_token_count == 0 and not exact_matches
        if target_token_count == 0 and not exact_matches:
            # JSON-only decoding remains supported when CoT grounding is off.
            return not require_cot_contract
        if target_token_count != 2 or len(exact_matches) != 1:
            return False
        match = exact_matches[0]
        if not isinstance(target, dict):
            return False
        label = " ".join(str(target.get("label") or "").casefold().split())
        tagged_label = " ".join(match.group(1).casefold().split())
        point = target.get("point_2d")
        return bool(
            label == tagged_label
            and isinstance(point, (list, tuple))
            and len(point) == 2
            and [int(match.group(2)), int(match.group(3))] == [int(point[0]), int(point[1])]
        )

    def v2_cot_suffix() -> Optional[str]:
        source = str(text).strip()
        if source.count("<think>") != 1 or source.count("</think>") != 1:
            return None
        if not source.startswith("<think>"):
            return None
        closing = source.find("</think>")
        if closing <= len("<think>") or not source[len("<think>") : closing].strip():
            return None
        return source[closing + len("</think>") :].strip()

    def v2_cot_matches(obj: Dict[str, Any]) -> bool:
        if not require_cot_contract:
            return True
        suffix = v2_cot_suffix()
        if suffix is None:
            return False
        try:
            trailing = json.loads(suffix)
        except json.JSONDecodeError:
            return False
        if not isinstance(trailing, dict):
            return False
        normalized_trailing, _ = normalize_candidate(
            trailing,
            source_offset=max(0, str(text).find(suffix)),
        )
        return normalized_trailing == obj

    strict = parse_strict_json_object(text)
    strict_audit = None
    if isinstance(strict, dict):
        strict, strict_audit = normalize_candidate(strict, source_offset=0)
    if isinstance(strict, dict) and not allow_backtrack:
        # Preserve the legacy v1 parser exactly when recovery is disabled; the
        # caller performs the historical required-key check afterwards.
        return strict, strict_audit
    if (
        isinstance(strict, dict)
        and has_required_target_keys(strict, allow_backtrack=allow_backtrack)
        and (not allow_backtrack or (v2_tags_match(strict) and v2_cot_matches(strict)))
    ):
        return strict, strict_audit
    for obj in iter_json_objects(text):
        source_offset = max(0, str(text).find("{"))
        obj, obj_audit = normalize_candidate(
            obj,
            source_offset=source_offset,
        )
        if (
            isinstance(obj, dict)
            and has_required_target_keys(obj, allow_backtrack=allow_backtrack)
            and (not allow_backtrack or (v2_tags_match(obj) and v2_cot_matches(obj)))
        ):
            return obj, obj_audit

    # A strict v2 CoT response must still consist of exactly one <think> block
    # followed by exactly one decision object.  Repair only that complete suffix
    # instead of scanning arbitrary braces from the reasoning text.
    if require_cot_contract:
        suffix = v2_cot_suffix()
        if suffix is None:
            return None, None
        repaired_suffix, repairs = _repair_navigation_json_syntax(suffix)
        if not repairs:
            return None, None
        try:
            repaired_obj = json.loads(repaired_suffix)
        except json.JSONDecodeError:
            return None, None
        quote_audit = _json_repair_audit(
            repairs,
            source_offset=max(0, str(text).find(suffix)),
        )
        repaired_obj, repair_audit = normalize_candidate(
            repaired_obj,
            source_offset=max(0, str(text).find(suffix)),
            prior_audit=quote_audit,
        )
        if (
            isinstance(repaired_obj, dict)
            and has_required_target_keys(
                repaired_obj,
                allow_backtrack=allow_backtrack,
            )
            and v2_tags_match(repaired_obj)
        ):
            return repaired_obj, repair_audit
        return None, None

    for repaired_obj, audit in _iter_repaired_navigation_json_objects(text):
        repaired_obj, audit = normalize_candidate(
            repaired_obj,
            source_offset=int(audit.get("source_offset", 0)),
            prior_audit=audit,
        )
        if (
            isinstance(repaired_obj, dict)
            and has_required_target_keys(
                repaired_obj,
                allow_backtrack=allow_backtrack,
            )
            and (not allow_backtrack or v2_tags_match(repaired_obj))
        ):
            return repaired_obj, audit
    return None, None


def parse_json_object(
    text: str,
    *,
    allow_backtrack: bool = False,
    require_cot_contract: bool = False,
) -> Optional[Dict[str, Any]]:
    parsed, _ = parse_json_object_with_audit(
        text,
        allow_backtrack=allow_backtrack,
        require_cot_contract=require_cot_contract,
    )
    return parsed


def parse_strict_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def iter_json_objects(text: str) -> Iterable[Dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    strict = parse_strict_json_object(cleaned)
    if isinstance(strict, dict):
        yield strict
        return

    decoder = json.JSONDecoder()
    for idx, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def _normalize_decomposition_target(data: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    subtasks = data.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        return None
    normalized_subtasks: List[Dict[str, Any]] = []
    for item in subtasks:
        if not isinstance(item, dict):
            continue
        subtask = str(item.get("subtask", "")).strip()
        if not subtask:
            continue
        checkpoints = [
            str(value).strip()
            for value in (item.get("key_objects_or_locations") or [])
            if str(value).strip()
        ]
        normalized_subtasks.append(
            {
                "subtask": subtask,
                "key_objects_or_locations": checkpoints,
            }
        )
    if not normalized_subtasks:
        return None
    draft = data.get("draft")
    if not isinstance(draft, list):
        draft = [draft] if str(draft or "").strip() else []
    return {
        "draft": [str(value).strip() for value in draft if str(value).strip()],
        "self-check": str(data.get("self-check", data.get("self_check", ""))).strip(),
        "subtasks": normalized_subtasks,
    }


def _format_decomposed_subtasks_for_prompt(decomposition: Optional[Dict[str, Any]]) -> str:
    if not isinstance(decomposition, dict):
        return ""
    subtasks = decomposition.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        return ""
    lines = ["Decomposed subtasks:"]
    for idx, item in enumerate(subtasks, start=1):
        if not isinstance(item, dict):
            continue
        subtask = str(item.get("subtask", "")).strip()
        if not subtask:
            continue
        checkpoints = [
            str(value).strip()
            for value in (item.get("key_objects_or_locations") or [])
            if str(value).strip()
        ]
        checkpoint_text = ", ".join(checkpoints) if checkpoints else "(none)"
        lines.append(f"{idx}. {subtask} | checkpoints: {checkpoint_text}")
    return "\n".join(lines) if len(lines) > 1 else ""
