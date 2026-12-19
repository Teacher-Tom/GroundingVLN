from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, Optional, Tuple

CONTROL_FLOW_HARD_FAILURE_REASONS = frozenset(
    {
        "path_planning_failed",
        "target_projection_failed",
        "target_too_close_after_projection",
        "path_exhausted_without_motion",
    }
)
CONTROL_FLOW_EVENT_REASONS = CONTROL_FLOW_HARD_FAILURE_REASONS | {
    "move_target_is_in_side_view",
}
_EXPLICIT_COT_TURN_INTENT_RE = re.compile(
    r"\bi\s+(?:will|should)\s+turn\s+(left|right|around)\b",
    flags=re.IGNORECASE,
)
_COT_TURN_OVERRIDE_COOLDOWN_DECISIONS = 1
_EXPLICIT_COT_STOP_INTENT_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:will|should|must|can|need\s+to|am\s+going\s+to|am\s+ready\s+to)"
    r"\s+stop(?:\s+(?:here(?:\s+now)?|now))?"
    r"|it(?:'s|\s+is)\s+time\s+(?:for\s+me\s+)?to\s+stop"
    r"|the\s+(?:correct|next)\s+action\s+is\s+(?:to\s+)?stop"
    r")\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_COT_REACHED_DESTINATION_RE = re.compile(
    r"\bi\s+(?:have\s+reached|am(?:\s+now)?\s+at)\s+"
    r"(?:the\s+)?(?:specified\s+)?destination\b",
    flags=re.IGNORECASE,
)
_TERMINAL_TURN_RE = re.compile(r"\bturn\s+(left|right)\b", re.IGNORECASE)
_COT_PENDING_TURN_RE = re.compile(
    r"\b(?:have|has)\s+not\s+(?:yet\s+)?(?:made|taken|completed|performed)\s+[^.!?;]{0,70}\bturn\b"
    r"|\b(?:required|necessary)\s+(?:(?:left|right)\s+)?turn\s+[^.!?;]{0,30}"
    r"\b(?:not done|not complete|still needed)\b",
    re.IGNORECASE,
)
_ROUTE_REQUIRED_TURN_RE = re.compile(
    r"\b(?:turn(?: to the)?|(?:take|make) (?:a|the))\s+(left|right)\b",
    re.IGNORECASE,
)
_COT_PENDING_EARLIER_TURN_RE = re.compile(
    _COT_PENDING_TURN_RE.pattern + r"|\b(?:have|has)\s+not\s+(?:yet\s+)?"
    r"(?:exited|entered|left|reached|crossed)\b[^.!?;]{0,75}\bor\s+"
    r"(?:made|taken|completed|performed)\s+[^.!?;]{0,45}\bturn\b",
    re.IGNORECASE,
)
_COT_STOP_CONFLICT_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:still\s+)?(?:need|will|should|must|have)\s+(?:to\s+)?"
    r"(?:move|continue|walk|go|proceed|turn)"
    r"|(?:subtask|task|instruction|route|navigation)\s+is\s+not\s+"
    r"(?:yet\s+)?complete"
    r"|i\s+(?:have\s+not|haven't)\s+(?:yet\s+)?"
    r"(?:reached|arrived|completed)"
    r"|i\s+(?:am\s+)?not\s+(?:yet\s+)?(?:at|near)\s+"
    r"(?:the\s+)?(?:destination|goal)"
    r"|i\s+(?:should|must|will|can)\s+not\s+stop"
    r"|i\s+(?:cannot|can't|am\s+not\s+ready\s+to)\s+stop"
    r"|before\s+(?:i\s+can\s+)?stopp?(?:ing)?"
    r"|continue\s+(?:moving|walking)"
    r"|(?:move|walk|get)\s+(?:slightly\s+)?closer"
    r")\b",
    flags=re.IGNORECASE,
)
_COT_INCOMPLETE_ROUTE_RE = re.compile(
    r"\b(?:the |this )?(?:final |current )?(?:subtask|instruction|task|route) is "
    r"(?:not (?:yet )?complete|incomplete)\b"
    r"|\b(?:i|we) (?:(?:still|now) (?:need|have) to|(?:need|have) to still|must still|"
    r"have not yet|haven't yet|am not yet) (?:[a-z-]+ ){0,3}"
    r"(?:enter|cross|pass|reach|arrive|turn|continue|walk|go|move|descend|climb|proceed|approach)\b"
    r"[^.!?\n]{0,120}",
    re.IGNORECASE,
)
_STOP_BY_LANDMARK_RE = re.compile(
    r"\b(?:stop|wait)\s+(?:right\s+)?(?:next\s+to|beside|near|by)\s+"
    r"(?P<landmark>[^.,!?;\n]+?)(?:\s+and\s+(?:wait|stop))?[.!?\s]*$",
    flags=re.IGNORECASE,
)
_STOP_LANDMARK_RECHECK_DISTANCE_M = 3.5
_COT_TERMINAL_DISTANCE_CLAIM_RE = re.compile(
    r"\bwithin\s+([0-9]+(?:\.[0-9]+)?)\s*(?:m|metres?|meters?)\s+of\s+"
    r"(?:the\s+)?(?:final\s+)?(?:destination|goal|stopping (?:point|place))\b",
    re.IGNORECASE,
)
_STOP_IN_PASSAGE_RE = re.compile(
    r"\b(?:stop|wait|stand)\s+(?:(?:just|right)\s+)?(?:in|at|inside)\s+"
    r"(?:(?:the|a|an|this|that)\s+)?"
    r"(?:(?:first|second|third|next|last|open|front|small|wide|arched|wooden|bedroom|bathroom)\s+){0,2}"
    r"(?:doorway|archway|threshold|entrance)\b",
    flags=re.IGNORECASE,
)
_STOP_IN_NEXT_DOORWAY_RE = re.compile(
    r"\b(?:stop|wait)\s+in\s+(?:the\s+)?(?P<order>first|next)\s+doorway\b"
    r"(?!\s+(?:on|to)\s+(?:your|the)\s+(?:left|right)\b)",
    flags=re.IGNORECASE,
)
_TERMINAL_LOCATIVE_RE = re.compile(
    r"\b(?:stop|wait|stand)\s+(?:(?:just|right)\s+)?"
    r"(?P<relation>in front of|inside|next to|on|at|in|under|near|beside|by|between|past)\s+(?P<where>[^.!?;\n]+)",
    flags=re.IGNORECASE,
)
_COT_LANDMARK_DIRECTION_RE = re.compile(
    r"\s+(?:is|stands|sits|appears|lies)\s+"
    r"(?:(?:still|visible|clearly|directly|straight|right|just|further|farther|slightly|immediately)\s+)*"
    r"(?:ahead|(?:further|farther) down|in the distance|(?:on|to) (?:my|the) (?:left|right))\b",
    re.IGNORECASE,
)
_STAIR_ENDPOINT_RE = re.compile(
    r"\b(?:top|bottom) of (?:the )?(?:stairs|staircase|stairway|steps)\b"
)
_FLOOR_SURFACE_LABEL_RE = re.compile(r"\b(?:floor(?:ing)?|ground|carpet|rug)\b", re.IGNORECASE)
_ORDINAL_LANDMARK_RE = re.compile(r"\b(?:first|second|third|fourth|fifth|sixth|last|next)\b")
_SUBTASK_MOTION_CUE_RE = re.compile(
    r"\b(?:turn|through|past|across|until|stairs|stairway|first|second|third|fourth)\b", re.I
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _mapper_sensor_depth_range(
    camera_params: Dict[str, Any],
    path_planner_backend: str,
    *,
    slam_backend: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """Use the registered sensor depth range unless mapping has a shorter range."""
    noise = camera_params.get("depth_noise")
    if noise:
        return (float(noise["min_depth"]), float(noise["max_depth"]))
    if path_planner_backend == "habitat_spf" or slam_backend == "rtabmap_rgbd":
        minimum = float(camera_params.get("min_depth", 0.5))
        maximum = float(camera_params.get("max_depth", 10.0))
        cap = os.environ.get("GROUNDINGVLN_RTABMAP_MAP_DEPTH_CAP_M", "").strip()
        if slam_backend == "rtabmap_rgbd" and cap:
            depth = float(cap)
            if not math.isfinite(depth) or depth <= minimum:
                raise ValueError(
                    "GROUNDINGVLN_RTABMAP_MAP_DEPTH_CAP_M must exceed the sensor minimum depth"
                )
            maximum = min(maximum, depth)
        return minimum, maximum
    return None


def _cot_turn_intent_override_enabled(config: Dict[str, Any]) -> bool:
    """Return whether CoT MOVE-to-TURN action repair is explicitly enabled.

    This postprocessor can change the executed navigation action, so it is
    intentionally opt-in. Direct agent construction may enable it through the
    config key or canonical environment variable; experiment CLI values are
    propagated through the same config key.
    """

    value = config.get("qwen35_nav_sft_cot_turn_intent_override")
    if value is None:
        value = os.environ.get("GROUNDINGVLN_NAV_SFT_COT_TURN_INTENT_OVERRIDE")
    return _as_bool(value, default=False)


def _cot_turn_override_is_allowed(
    query_index: int,
    last_override_query_index: Optional[int],
) -> bool:
    """Require one complete navigation decision between CoT turn overrides."""

    return bool(
        last_override_query_index is None
        or int(query_index) > int(last_override_query_index) + _COT_TURN_OVERRIDE_COOLDOWN_DECISIONS
    )


def _reparse_move_action_from_cot(
    text: str,
    prediction: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Prefer one unambiguous explicit CoT turn intent over a MOVE JSON.

    The model occasionally reasons "I will/should turn left/right/around" but
    emits ``{"action":{"type":"move"}}`` in the trailing JSON.  Only that
    exact first-person future/modal wording in the final two CoT sentences is
    authoritative here.  Earlier route discussion, ``where I will/should
    turn ...`` future-route clauses, past-tense motion summaries, third-person
    advice, negated turns, and final sentence windows containing conflicting
    turn directions do not trigger an override.

    The raw response is intentionally left untouched for provenance.  The
    returned prediction is the postprocessed action used for execution and an
    audit payload records the original JSON action and matched CoT phrases.
    """

    if not isinstance(prediction, dict):
        return prediction, None
    original_action = prediction.get("action")
    action_type = (
        str(original_action.get("type") or "").strip().casefold()
        if isinstance(original_action, dict)
        else ""
    )
    if action_type != "move":
        return prediction, None

    source = str(text or "")
    think_matches = re.findall(
        r"<think\b[^>]*>(.*?)</think\s*>",
        source,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if think_matches:
        cot_text = "\n".join(think_matches)
        cot_source = "think_tag"
    else:
        reasoning_parts = [
            str(prediction.get(key) or "").strip()
            for key in ("think", "reasoning")
            if str(prediction.get(key) or "").strip()
        ]
        cot_text = "\n".join(reasoning_parts)
        cot_source = "prediction_reasoning"
    if not cot_text:
        return prediction, None

    cot_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", cot_text)
        if sentence.strip()
    ]
    cot_tail = " ".join(cot_sentences[-2:])
    matches = [
        match
        for match in _EXPLICIT_COT_TURN_INTENT_RE.finditer(cot_tail)
        if not re.search(
            r"\bwhere\s*,?\s*$",
            cot_tail[: match.start()],
            flags=re.IGNORECASE,
        )
    ]
    directions = {match.group(1).casefold() for match in matches}
    if not matches or len(directions) != 1:
        return prediction, None

    direction = next(iter(directions))
    corrected_action = {"type": "turn", "direction": direction}
    corrected_prediction = dict(prediction)
    corrected_prediction["action"] = corrected_action
    audit = {
        "status": "cot_turn_intent_override",
        "reason": "explicit_cot_turn_intent_conflicts_with_move_json",
        "cot_source": cot_source,
        "sentence_window": 2,
        "matched_phrases": [match.group(0) for match in matches],
        "direction": direction,
        "original_action": dict(original_action),
        "corrected_action": dict(corrected_action),
        "target_point_preserved": "target_point" in corrected_prediction,
    }
    return corrected_prediction, audit


def _detect_strong_stop_intent_from_cot(
    text: str,
    prediction: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return audited STOP evidence from only the final two CoT sentences.

    ``current_task`` often contains a verbatim final instruction such as
    ``"... Stop here"``.  It describes the whole active subtask, not
    necessarily the action to execute now, so it must never trigger an action
    override.  Prefer the raw ``<think>`` text and use a legacy prediction's
    explicit reasoning field only when no think tag is available.
    """

    if not isinstance(prediction, dict):
        return None
    source = str(text or "")
    think_matches = re.findall(
        r"<think\b[^>]*>(.*?)</think\s*>",
        source,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if think_matches:
        cot_text = "\n".join(think_matches)
        cot_source = "think_tag"
    else:
        reasoning_parts = [
            str(prediction.get(key) or "").strip()
            for key in ("think", "reasoning")
            if str(prediction.get(key) or "").strip()
        ]
        cot_text = "\n".join(reasoning_parts)
        cot_source = "prediction_reasoning"
    if not cot_text:
        return None

    cot_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", cot_text)
        if sentence.strip()
    ]
    cot_tail = " ".join(cot_sentences[-2:])
    if not cot_tail or _COT_STOP_CONFLICT_RE.search(cot_tail):
        return None

    matches = list(_EXPLICIT_COT_STOP_INTENT_RE.finditer(cot_tail))
    reached_matches = list(_EXPLICIT_COT_REACHED_DESTINATION_RE.finditer(cot_tail))
    if not matches and not reached_matches:
        return None
    return {
        "status": "stop_intent_override",
        "reason": "reasoning_explicitly_requests_stop",
        "cot_source": cot_source,
        "sentence_window": 2,
        "matched_phrases": [match.group(0) for match in (*matches, *reached_matches)],
    }
