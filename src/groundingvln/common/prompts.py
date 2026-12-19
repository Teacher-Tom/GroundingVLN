"""Shared prompt contract for Qwen Nav SFT training and inference."""

from __future__ import annotations

import math
import re
from typing import Any, Optional

NAV_SFT_MAX_HISTORY_TURNS = 3
NAV_SFT_MAX_PATH_CONTEXT_IMAGES = 3
NAV_SFT_COMPACT_HISTORY_VIEW_PROMPT = (
    "The image shows your current stitched first-person view in the order "
    "left | front | right. Numbered yellow circles connected by arrows mark "
    "your recent decision-position path history; use them as motion history, "
    "not as future targets. Use the instruction, decomposed subtasks, this image, "
    "and the recent executed motion below to produce the grounded navigation "
    "decision for this view. Respond with a <think>...</think> paragraph followed "
    "by one compact action JSON object."
)
_NAV_SFT_VIEW_SECTION_MARKER = (
    "\nThe image shows your current stitched first-person view in the order "
)
NAV_SFT_RECENT_MOTION_HEADER = "Recent executed motion since the previous VLM decision:"
NAV_SFT_LEGACY_RECENT_MOTION_GUIDANCE = (
    "The first sentence inside <think> MUST restate this recent executed "
    "motion before describing the current view. Treat it as what already "
    "happened, not as the next action."
)
NAV_SFT_VERBOSE_RECENT_MOTION_GUIDANCE = (
    "Use the line above only as compact distance/turn telemetry. At the start "
    "of <think>, use the path-context images when available and the current "
    "image to describe what changed during that executed motion, while "
    "remaining consistent with the stated distance and turn; do not merely "
    "copy the telemetry sentence. For the first view, state that no prior "
    "motion has occurred before describing the current scene. Treat the "
    "telemetry as past motion, not as the next action."
)
NAV_SFT_RECENT_MOTION_GUIDANCE = (
    "Use this line only as past-motion telemetry: at the start of <think>, "
    "preserve its distance/turn facts, add visually grounded changes from "
    "available path-context/current images instead of copying it, and for the "
    "first view state that no prior motion occurred."
)

# Action Contract v2 is opt-in.  Keep the complete rule in one shared suffix so
# training, offline recovery-data construction, and the online agent cannot
# drift.  The marker makes ``append_nav_action_contract_v2`` safely idempotent
# when a persisted v2 row already contains the suffix.
NAV_ACTION_CONTRACT_V2_MARKER = "[Nav Action Contract v2]"
NAV_ACTION_CONTRACT_V2_SUFFIX = (
    f"{NAV_ACTION_CONTRACT_V2_MARKER}\n"
    "In addition to move, turn, and stop, you may output backtrack only as the "
    'exact action object {"type":"backtrack"}. Backtrack must not include '
    "a direction, target_point, <target> tag, checkpoint identifier, or any "
    "other action field. For recovery decisions, reason in this order: executed "
    "motion, current observation, instruction-progress analysis that discovers "
    "the navigation mistake, and only then the correction action. Use only the "
    "instruction, visible environment, and legal recent history to diagnose the "
    "mistake; never claim to see a correction route or cite a private label. Use "
    "an ordinary move or turn when current public evidence supports how to resume "
    "the original current task; use backtrack when the diagnosed recent mistake "
    "requires retracing recent movements or when legal recent history shows repeated "
    "decisions have made essentially no positional progress. Red crosses, when present, mark confirmed "
    "wrong locations from recent-motion history and must not be revisited. Move still "
    "requires target_point and "
    "one matching <target> tag. Turn may omit both; if turn includes "
    "target_point, it must include exactly one matching <target> tag. Stop and "
    "backtrack forbid both. The trailing "
    "JSON still contains only current_task, action, and the conditionally "
    "allowed target_point."
)


def has_canonical_nav_action_contract_v2(prompt: str) -> bool:
    """Return whether ``prompt`` has exactly one complete canonical v2 tail."""

    text = str(prompt or "")
    return (
        text.count(NAV_ACTION_CONTRACT_V2_MARKER) == 1
        and text.count(NAV_ACTION_CONTRACT_V2_SUFFIX) == 1
        and text.endswith(NAV_ACTION_CONTRACT_V2_SUFFIX)
    )


def append_nav_action_contract_v2(prompt: str) -> str:
    """Idempotently append the exact shared Action Contract v2 suffix.

    A marker without the complete canonical tail is treated as corrupted or
    stale persisted data.  Silently accepting it would make SFT and runtime
    action schemas diverge.
    """

    text = str(prompt or "")
    if NAV_ACTION_CONTRACT_V2_MARKER in text:
        if has_canonical_nav_action_contract_v2(text):
            return text
        raise ValueError("prompt contains a non-canonical Nav Action Contract v2 suffix")
    separator = "\n" if text and not text.endswith("\n") else ""
    return f"{text}{separator}{NAV_ACTION_CONTRACT_V2_SUFFIX}"


_RECENT_MOVE_RE = re.compile(
    r"\bmoved about\s+([0-9]+(?:\.[0-9]+)?)\s*m(?:eters?)?\s+forward\b",
    re.IGNORECASE,
)
_RECENT_TURN_RE = re.compile(
    r"\bturn(?:ed|ing)\s+(?:about\s+)?([0-9]+(?:\.[0-9]+)?)\s*"
    r"degrees?\s+(left|right)\b",
    re.IGNORECASE,
)
_RECENT_TURN_ALT_RE = re.compile(
    r"\bturn(?:ed|ing)\s+(left|right)\s+(?:about\s+)?"
    r"([0-9]+(?:\.[0-9]+)?)\s*degrees?\b",
    re.IGNORECASE,
)
_RECENT_AROUND_RE = re.compile(r"\bturned around\b", re.IGNORECASE)
_RECENT_STATIONARY_RE = re.compile(
    r"\b(?:stayed|remained)\b[^.]*\b(?:place|position|stationary)\b",
    re.IGNORECASE,
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _compose_recent_motion_summary(
    distance_m: Optional[float],
    turn_deg: Optional[float],
    *,
    turned_around: bool = False,
) -> str:
    """Render only mechanical motion facts, without visual/route semantics."""
    parts = []
    if distance_m is not None:
        parts.append(f"moved about {max(0.0, float(distance_m)):.1f} m forward")
    if turned_around:
        parts.append("turned around")
    elif turn_deg is not None:
        signed_turn = float(turn_deg)
        direction = "left" if signed_turn > 0 else "right"
        parts.append(f"turned about {abs(signed_turn):.0f} degrees {direction}")
    if not parts:
        return "I stayed in roughly the same place."
    return "I " + " and ".join(parts) + "."


def format_recent_motion_summary(
    distance_m: Any,
    turn_deg: Any,
    *,
    first_view: bool = False,
) -> str:
    """Format authoritative motion metrics for the navigation prompt.

    The prompt is deliberately restricted to translation distance and yaw
    change. Scene objects, route progress, and semantic descriptions belong in
    the supervised ``<think>`` target, never in the user input.
    """
    if first_view:
        return "I am seeing the first view."
    distance = max(0.0, _finite_float(distance_m))
    signed_turn = _finite_float(turn_deg)
    abs_turn = abs(signed_turn)
    reported_distance = distance if distance >= 0.05 else None
    if abs_turn < 30.0:
        reported_turn = None
        turned_around = False
    else:
        reported_turn = signed_turn
        turned_around = abs_turn >= 150.0
    return _compose_recent_motion_summary(
        reported_distance,
        reported_turn,
        turned_around=turned_around,
    )


def coarsen_recent_motion_summary(recent_motion_summary: Optional[str]) -> str:
    """Strip a legacy rich last-motion sentence down to mechanical facts.

    This accepts the historical annotation wording so existing datasets can be
    migrated safely. Unknown non-empty formats raise instead of silently
    preserving text that may leak labels or visual descriptions.
    """
    summary = str(recent_motion_summary or "").strip()
    if not summary:
        return ""
    if re.search(r"\bfirst view\b", summary, flags=re.IGNORECASE):
        return "I am seeing the first view."

    move_match = _RECENT_MOVE_RE.search(summary)
    distance = float(move_match.group(1)) if move_match else None

    turn_match = _RECENT_TURN_RE.search(summary)
    if turn_match:
        magnitude = float(turn_match.group(1))
        direction = turn_match.group(2).lower()
        turn_deg = magnitude if direction == "left" else -magnitude
    else:
        turn_alt_match = _RECENT_TURN_ALT_RE.search(summary)
        if turn_alt_match:
            direction = turn_alt_match.group(1).lower()
            magnitude = float(turn_alt_match.group(2))
            turn_deg = magnitude if direction == "left" else -magnitude
        else:
            turn_deg = None

    turned_around = bool(_RECENT_AROUND_RE.search(summary))
    if distance is not None or turn_deg is not None or turned_around:
        return _compose_recent_motion_summary(
            distance,
            turn_deg,
            turned_around=turned_around,
        )
    if _RECENT_STATIONARY_RE.search(summary):
        return "I stayed in roughly the same place."
    raise ValueError(f"Unsupported recent-motion summary: {summary!r}")


# The stock Qwen chat template strips <think> from every assistant message
# except the one currently being generated (guarded by
# ``loop.index0 > ns.last_query_index``). We want the model to see the reasoning
# of the previous navigation steps too, and the training/inference token streams
# must match. This patch keeps <think> for any history assistant turn that has
# reasoning content, while preserving the original behaviour for the current
# turn (so plain-JSON decomposition targets stay aligned with their
# enable_thinking=False prompt).
_HISTORY_THINK_GUARD_SRC = "if loop.index0 > ns.last_query_index %}"
_HISTORY_THINK_GUARD_DST = "if loop.index0 > ns.last_query_index or reasoning_content %}"

_PATCHED_TEMPLATE_CACHE: dict = {}


def _base_chat_template(processor: Any) -> Optional[str]:
    template = getattr(processor, "chat_template", None)
    if not isinstance(template, str) or not template:
        tokenizer = getattr(processor, "tokenizer", None)
        template = getattr(tokenizer, "chat_template", None) if tokenizer is not None else None
    return template if isinstance(template, str) and template else None


def keep_history_think_template(processor: Any) -> Optional[str]:
    """Return a chat template that preserves ``<think>`` in history assistant turns.

    Returns ``None`` when the processor exposes no usable template (callers then
    fall back to the processor default). The result is cached per base template.
    """
    base = _base_chat_template(processor)
    if base is None:
        return None
    cached = _PATCHED_TEMPLATE_CACHE.get(base)
    if cached is not None:
        return cached
    if _HISTORY_THINK_GUARD_DST in base:
        patched = base
    elif _HISTORY_THINK_GUARD_SRC in base:
        patched = base.replace(_HISTORY_THINK_GUARD_SRC, _HISTORY_THINK_GUARD_DST)
    else:
        patched = base
    _PATCHED_TEMPLATE_CACHE[base] = patched
    return patched


NAV_SFT_USER_PROMPT_TEMPLATE = (
    "Instruction: {instruction}\n"
    "The image shows your current stitched first-person view in the order "
    "left | front | right. Numbered yellow circles connected by arrows mark "
    "your recent decision-position path history; use them as motion history, "
    "not as future targets. Produce a grounded navigation decision in exactly "
    "two parts: first a <think>...</think> paragraph, then one compact JSON "
    "object on the next line. In <think>, describe the last executed motion, "
    "what you observe, which instruction progress/checklist conditions are "
    "satisfied or still missing, and why the next action is appropriate. Within "
    "each current subtask, execute the stated actions/checkpoints in order: "
    "explain which earlier ordered steps are already done, identify the earliest "
    "unfinished step, and make the next action serve that step rather than "
    "jumping directly to a later landmark. Treat checklist items as ordered cues "
    "inside one current subtask, not as separate newly invented subtasks. Mark "
    "a newly grounded visible landmark as <obj>label|[x, y]</obj>; when reusing "
    "a previously grounded object that is still visible now, use "
    "<prev_obj>label|[x, y]</prev_obj>. Both coordinates refer to the current "
    "image. For a "
    "move action, always mention the intended destination as "
    "<target>label|[x, y]</target>. A turn action may also carry a target when "
    "the next intended movement position is visible in the current stitched "
    "view (left, front, or right); in that case mention the same position once "
    "as <target>label|[x, y]</target>. A turn target is the navigable position "
    "to move toward after turning, not an object/landmark center, and the "
    "current action still executes only the turn. When using a turn target, "
    "ground the reasoning in a visible object, place, or structural cue from "
    "the active instruction step and explain how the target position leads "
    "toward, through, past, or near that cue. If multiple images are provided in this "
    "user turn, the earlier "
    "images are path-context images from the recent navigation process, and the "
    "last image is the current main image. Use context images only for motion "
    "history. Every coordinate in <obj>, <prev_obj>, <target>, and target_point must refer "
    "only to the last/current main stitched image, normalized from 0 to 1000 "
    "as integers with no decimals. Never output coordinates from a context "
    "image. The trailing JSON must contain only the decision fields: "
    "current_task and action, plus target_point for every move action and "
    "optionally for a turn action whose next movement position is visible. Use "
    '{{"type":"turn","direction":"left|right|around"}} for turn actions, '
    '{{"type":"move"}} plus target_point for move actions, and '
    '{{"type":"stop"}} for stop actions. Whenever target_point is present, '
    'use {{"label":"...","point_2d":[x,y]}} and include exactly one '
    "matching <target> tag in <think>. Never include target_point or a <target> "
    "tag for stop. The trailing "
    "JSON must not include the reasoning paragraph or any extra fields."
)

NAV_SFT_SYSTEM_PROMPT = (
    "You are a navigation VLM. At every step you receive a stitched "
    "left | front | right first-person image with numbered circles/arrows "
    "showing your recent decision-position path history. Respond with exactly "
    "two parts: a <think>...</think> grounded reasoning paragraph followed by "
    "one compact JSON object on the next line. Use <obj>label|[x, y]</obj> "
    "for a newly grounded visible landmark, "
    "<prev_obj>label|[x, y]</prev_obj> for a previously grounded object still "
    "visible at its current-image coordinate, and <target>label|[x, y]</target> "
    "for a navigable movement destination. MOVE always has a target. TURN may "
    "have a target when the next movement position is visible in the left, "
    "front, or right view; that target describes where to move after the fixed "
    "turn and is not executed during the current turn. A target must be a "
    "navigable position rather than an object or landmark center. A target-bearing "
    "TURN must identify a visible cue described by the active instruction step "
    "and explain the navigational relation between that cue and the target. In <think>, "
    "follow the current subtask's "
    "actions/checkpoints in order: state completed earlier steps, the earliest "
    "unfinished step, and why the next action advances that step instead of "
    "skipping to a later landmark. Treat checklist items as cues within the "
    "current subtask, not separate micro-subtasks. The trailing JSON contains only "
    "current_task, action, target_point for every move, and optional target_point "
    "for a turn with a visible next movement position. Whenever target_point is "
    "present, include exactly one matching <target> tag in <think>. Omit both "
    "target_point and <target> for stop, and omit both when a turn has no visible "
    "next movement position. When a user turn contains "
    "multiple images, earlier images are path-context only and every point_2d "
    "must refer to the last/current main stitched image. Output point_2d as "
    "integers only, with no decimals. You cannot pass through or open closed "
    "doors."
)

# Direct-JSON protocol used by the JSON-only SFT ablation.  Keep this beside
# the normal navigation prompt so training and deployed closed-loop inference
# cannot silently drift to the legacy prompt that still asks for <think>.
JSON_ONLY_SYSTEM_PROMPT = (
    "You are a navigation VLM. At every step you receive a stitched left | front | right "
    "first-person image with numbered circles/arrows showing your recent decision-position "
    "path history. Respond with exactly one compact JSON object and no other text. The JSON "
    "must contain only current_task and action, plus target_point for every move action and "
    "optionally for a turn action whose next movement position is visible. Use "
    '{"type":"turn","direction":"left|right|around"} for turn actions, '
    '{"type":"move"} plus target_point for move actions, and {"type":"stop"} for stop '
    "actions. A target must be a navigable position rather than an object or landmark center. "
    "A turn target describes where to move after the fixed turn and is not executed during the "
    "current turn. Whenever target_point is present, use "
    '{"label":"...","point_2d":[x,y]} with integer coordinates normalized from 0 to 1000 '
    "on the last/current stitched image. Omit target_point for stop and when a turn has no "
    "visible next movement position. You cannot pass through or open closed doors."
)

JSON_ONLY_USER_DECISION_RULE = (
    "Output exactly one compact navigation decision JSON object and no other text. The JSON "
    "must contain only current_task and action, plus target_point for every move action and "
    "optionally for a turn action whose next movement position is visible. Use "
    '{"type":"turn","direction":"left|right|around"}, {"type":"move"}, or '
    '{"type":"stop"}. A target must be a navigable position, not an object center. When '
    "target_point is present, use "
    '{"label":"...","point_2d":[x,y]} with integer coordinates normalized from 0 to 1000 '
    "on the last/current main stitched image. Earlier images are path context only."
)


def json_only_user_prompt(text: Any) -> str:
    """Remove CoT output instructions while preserving navigation context."""

    source = str(text or "")
    decision_marker = "Produce a grounded navigation decision"
    telemetry_marker = "\nRecent executed motion since the previous VLM decision:"
    decision_index = source.find(decision_marker)
    telemetry_index = source.find(telemetry_marker)
    prefix = source[:decision_index].rstrip() if decision_index >= 0 else source.rstrip()

    telemetry = ""
    if telemetry_index >= 0:
        telemetry = source[telemetry_index:]
        usage_marker = "\nUse this line only as past-motion telemetry:"
        usage_index = telemetry.find(usage_marker)
        if usage_index >= 0:
            telemetry = telemetry[:usage_index].rstrip()
        telemetry += (
            "\nUse this line only as past-motion telemetry when selecting the current JSON "
            "decision."
        )

    return f"{prefix} {JSON_ONLY_USER_DECISION_RULE}{telemetry}".strip()


def build_recent_motion_prompt_block(recent_motion_summary: Optional[str]) -> str:
    summary = coarsen_recent_motion_summary(recent_motion_summary)
    if not summary:
        return ""
    return f"{NAV_SFT_RECENT_MOTION_HEADER}\n{summary}\n{NAV_SFT_RECENT_MOTION_GUIDANCE}"


def inject_decomposed_subtasks_block(user_text: str, block: Optional[str]) -> str:
    """Insert decomposition after the complete (possibly multiline) instruction."""
    decomposition = str(block or "").strip()
    text = str(user_text)
    if not decomposition or "Decomposed subtasks:" in text:
        return text
    head, marker, tail = text.partition(_NAV_SFT_VIEW_SECTION_MARKER)
    if not marker:
        raise ValueError("Nav SFT prompt is missing the view-section marker")
    return f"{head}\n{decomposition}{marker}{tail}"


def build_nav_sft_user_prompt(
    instruction: str,
    navigation_feedback: Optional[str] = None,
    recent_motion_summary: Optional[str] = None,
    decomposed_subtasks_block: Optional[str] = None,
) -> str:
    prompt = NAV_SFT_USER_PROMPT_TEMPLATE.format(instruction=instruction)
    prompt = inject_decomposed_subtasks_block(prompt, decomposed_subtasks_block)
    motion_block = build_recent_motion_prompt_block(recent_motion_summary)
    if motion_block:
        prompt = f"{prompt}\n{motion_block}"
    feedback = str(navigation_feedback or "").strip()
    if feedback:
        prompt = f"{prompt}\nNavigation feedback: {feedback}"
    return prompt


def expand_nav_sft_history_user_prompt(user_text: str) -> str:
    """Expand a legacy compact history prompt to the full navigation contract.

    New exports and training inputs use the same full user prompt for current
    and historical turns.  This helper exists only to migrate older persisted
    rows that contain ``NAV_SFT_COMPACT_HISTORY_VIEW_PROMPT``; it is idempotent
    for prompts that are already full.
    """

    text = str(user_text or "")
    compact_section = f"\n{NAV_SFT_COMPACT_HISTORY_VIEW_PROMPT}"
    if compact_section not in text:
        return text

    _, marker, full_tail = NAV_SFT_USER_PROMPT_TEMPLATE.format(instruction="").partition(
        _NAV_SFT_VIEW_SECTION_MARKER
    )
    if not marker:
        raise RuntimeError("Nav SFT full prompt is missing the view-section marker")
    full_view_section = f"{marker}{full_tail}"
    return text.replace(compact_section, full_view_section, 1)
