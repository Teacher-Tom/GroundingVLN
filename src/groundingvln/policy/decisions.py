from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image
from PIL import Image

from groundingvln.common.prompts import (
    JSON_ONLY_SYSTEM_PROMPT,
    NAV_SFT_SYSTEM_PROMPT,
    append_nav_action_contract_v2,
    build_nav_sft_user_prompt,
    format_recent_motion_summary,
    json_only_user_prompt,
)
from groundingvln.habitatsim.simulator import PolarAction
from groundingvln.policy.client import encode_image, generate

from .parsing import (
    _format_decomposed_subtasks_for_prompt,
    has_required_target_keys,
    parse_json_object_with_audit,
)
from .rules import (
    _COT_TURN_OVERRIDE_COOLDOWN_DECISIONS,
    _SUBTASK_MOTION_CUE_RE,
    CONTROL_FLOW_EVENT_REASONS,
    CONTROL_FLOW_HARD_FAILURE_REASONS,
    _cot_turn_override_is_allowed,
    _reparse_move_action_from_cot,
)


class DecisionMixin:
    """Generate grounded decisions and maintain the dialogue history."""

    def _initial_turn_target_side(self, prediction: Dict[str, Any]) -> Optional[str]:
        target = prediction.get("target_point") or {}
        point = target.get("point_2d") if isinstance(target, dict) else None
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or not all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in point)
        ):
            return None
        side = self._side_view_turn_for_move_target(point)
        return side[0] if side is not None else None

    def _rotated_start_image(self, yaw_deg: int) -> Image.Image:
        """Rotate just the panorama rig and reproduce the main camera's aspect ratio."""
        pano = self.sim_wrapper.get_panorama_observations(rig_yaw_rad=math.radians(yaw_deg))
        left, center, right = (
            np.asarray(pano[f"panorama_{name}"]["color_sensor"])[:, :, :3]
            for name in ("left", "front", "right")
        )
        h, w = self.curr_obs["color_sensor"].shape[:2]
        # The square middle panel and rectangular main camera have the same HFOV.
        y0 = (w - h) // 2
        front = cv2.resize(center, (w, w), interpolation=cv2.INTER_LINEAR)[y0 : y0 + h]
        return Image.fromarray(np.concatenate((left, front, right), axis=1))

    def _initial_heading_probes(self, primary: Dict[str, Any]) -> Tuple[Tuple[int, str], ...]:
        action = primary.get("action") or {}
        lateral = ((90, "left"), (-90, "right"))
        if action.get("type") == "move":
            return ((180, "move"),) + lateral
        if action.get("type") != "turn" or action.get("direction") not in ("left", "right"):
            return ()
        point = (primary.get("target_point") or {}).get("point_2d")
        if point is None or re.match(
            r"^\s*(?:turn|make a|take a|bear|go|move|head|veer|walk)\s+"
            r"(?:to (?:your |the )?)?(?:left|right)\b",
            self.instruction,
            re.I,
        ):
            return ()
        # A point near the centre of a side panel can still correspond to a
        # rear landmark. Skip targets in the outer third of that panel.
        resolved = self._resolve_stitched_point(point)
        if resolved is None:
            return ()
        panel, x, _ = resolved
        if (panel["view_name"] == "left" and x < panel["width"] / 3) or (
            panel["view_name"] == "right" and x > 2 * panel["width"] / 3
        ):
            return ()
        return lateral if action["direction"] == "left" else lateral[::-1]

    def _supports_side_target(self, prediction: Dict[str, Any], side: str) -> bool:
        """At a 135-degree yaw, a lateral target will lie back toward the original view."""
        action = prediction["action"]
        opposite = "right" if side == "left" else "left"
        if action.get("type") == "turn" and action.get("direction") != opposite:
            return False
        if action.get("type") not in ("move", "turn"):
            return False
        point = (prediction.get("target_point") or {}).get("point_2d")
        resolved = self._resolve_stitched_point(point)
        if resolved is None:
            return False
        panel, x, _ = resolved
        if panel["view_name"] != "front":
            return False
        # Horizontal pinhole projection in the front panel. Require the target
        # to be at least 20 degrees away from the diagonal camera's centre.
        offset = 2 * x / panel["width"] - 1
        slope = offset * math.tan(math.radians(self.sim_wrapper.fov / 2))
        return (slope if side == "left" else -slope) >= math.tan(math.radians(20))

    def _review_initial_heading(self, record: Dict[str, Any]) -> None:
        """Resolve conflicting bearings with live RGB probes at the same position."""
        primary = record.get("prediction_json") or {}
        probes = self._initial_heading_probes(primary)
        if not probes:
            return
        # If a forward decision conflicts with an explicit orientation cue
        # or is aimed obliquely, require the rear view plus one flank.
        reorient = len(probes) == 3 and bool(
            re.match(
                r"^\s*(?:turn (?:so|towards?|around|back|and)|position yourself|"
                r"stand (?:so|with)|face|rotate|orient yourself)\b",
                getattr(self, "instruction", ""),
                re.I,
            )
        )
        oblique = False
        if len(probes) == 3 and getattr(self, "_current_panels", None):
            point = (primary.get("target_point") or {}).get("point_2d")
            resolved = self._resolve_stitched_point(point)
            if resolved is not None:
                panel, x, _ = resolved
                oblique = panel["view_name"] == "front" and abs(x / panel["width"] - 0.5) > 0.125
        rig = self.sim_wrapper
        if not math.isclose(rig.fov, rig.panorama_front_fov) or not math.isclose(
            rig.panorama_yaw_step_deg, 90.0
        ):
            return
        saved = (
            self._last_vlm_input_text,
            self._last_vlm_input_text_source,
            self._last_remote_input_image_bytes,
            self._last_rendered_wrong_event_ids,
        )
        audit = {
            "original_prediction": primary,
            "probes": [],
            "reversed": False,
            "explicit_reorientation": reorient,
            "oblique_target": oblique,
        }
        record["initial_view_consensus"] = audit

        def observe(yaw: int) -> Optional[Dict[str, Any]]:
            text = self._generate_json_response(
                images=[self._rotated_start_image(yaw)],
                prompt=record["user_prompt"],
                system_prompt=self._navigation_system_prompt(),
                history_turns=[],
            )
            prediction, _ = parse_json_object_with_audit(
                text,
                allow_backtrack=self.multistep_recovery,
                require_cot_contract=bool(self.multistep_recovery and self.cot_grounding),
            )
            audit["probes"].append({"yaw_deg": yaw, "prediction": prediction})
            if isinstance(prediction, dict) and has_required_target_keys(
                prediction, allow_backtrack=self.multistep_recovery
            ):
                return prediction
            return None

        try:
            # The probe images and targets stay out of odometry, planning and history.
            for yaw, expected in probes:
                prediction = observe(yaw)
                if prediction is None:
                    return
                action = prediction["action"]
                vote = (
                    action.get("direction") if action.get("type") == "turn" else action.get("type")
                )
                if (reorient or oblique) and yaw == 90:
                    if vote == expected:
                        break
                    continue
                if vote != expected:
                    return
            # Two side cameras can both point at a rear distractor. Retain a
            # lateral turn when the rear and diagonal views recover its bearing.
            side = primary["action"].get("direction")
            if side in ("left", "right") and self._initial_turn_target_side(primary) == side:
                rear = observe(180)
                if rear is None:
                    return
                opposite = "right" if side == "left" else "left"
                if (
                    rear["action"].get("direction") == opposite
                    and self._initial_turn_target_side(rear) == opposite
                ):
                    diagonal = observe(135 if side == "left" else -135)
                    if diagonal is None:
                        return
                    if self._supports_side_target(diagonal, side):
                        audit["confirmed_side"] = side
                        return
        except Exception as exc:
            audit["error"] = f"{type(exc).__name__}: {exc}"
            logging.warning("Initial view review failed", exc_info=True)
            return
        finally:
            (
                self._last_vlm_input_text,
                self._last_vlm_input_text_source,
                self._last_remote_input_image_bytes,
                self._last_rendered_wrong_event_ids,
            ) = saved

        # Commit a normal, counted turn. Discard the superseded decision's target
        # and rationale so neither can bias the next decision after rotation.
        corrected = {
            "current_task": primary["current_task"],
            "action": {"type": "turn", "direction": "around"},
        }
        audit["reversed"] = True
        record["prediction_json"] = corrected
        self._last_vlm_prediction_json = corrected
        self.last_vlm_response = json.dumps(corrected, ensure_ascii=False)
        pending = self._pending_history_turns.get(id(record))
        if pending is not None:
            pending["assistant"] = self.last_vlm_response
            record["history_action_rewrite"] = {
                "status": "rewritten",
                "original_action": primary["action"],
                "corrected_action": corrected["action"],
            }

    def _review_initial_around(
        self,
        primary: Dict[str, Any],
        text: str,
        prompt: str,
        history_turns: Sequence[Dict[str, Any]],
    ):
        """Use a second side view when the first half-turn already has a side target."""
        action = primary.get("action") or {}
        if action.get("type") != "turn" or action.get("direction") != "around":
            return None, None
        first_task = str(primary.get("current_task") or "")
        if not first_task or re.search(
            r"\b(?:turn\s+(?:all\s+the\s+way\s+)?(?:around|back|round)|about[- ]face|face\s+the\s+opposite)\b",
            first_task,
            re.IGNORECASE,
        ):
            return None, None
        side = self._initial_turn_target_side(primary)
        if side is None:
            return None, None

        probe_panels = self._capture_panels(require_depth=False, initial_view=True)
        if len(probe_panels) != 3 or not all(
            p.get("panorama_calibration") for p in (probe_panels[0], probe_panels[2])
        ):
            return None, None
        saved_input = (
            self._last_vlm_input_text,
            self._last_vlm_input_text_source,
            self._last_remote_input_image_bytes,
            self._last_rendered_wrong_event_ids,
        )
        audit = {
            "standard_prediction": primary,
            "standard_response": text,
            "expected_side": side,
            "selected_wide_view": False,
        }
        try:
            probe_frame = self._frame_from_panels(probe_panels, 0)
            probe_image = self._render_path_history_image(probe_frame)
            result = self._generate_json_response(
                images=[probe_image],
                prompt=prompt,
                system_prompt=self._navigation_system_prompt(),
                history_turns=history_turns,
            )
            alternative, repair = parse_json_object_with_audit(
                result,
                allow_backtrack=self.multistep_recovery,
                require_cot_contract=bool(self.multistep_recovery and self.cot_grounding),
            )
            audit["wide_response"] = result
            audit["wide_prediction"] = alternative
            if not isinstance(alternative, dict) or not has_required_target_keys(
                alternative, allow_backtrack=self.multistep_recovery
            ):
                return audit, None
            action = alternative["action"]
            if (
                action.get("type") != "turn"
                or action.get("direction") != side
                or self._initial_turn_target_side(alternative) != side
                or self._normalize_task_text(alternative.get("current_task"))
                != self._normalize_task_text(first_task)
            ):
                return audit, None

            panels = self._capture_panels(initial_view=True)
            if len(panels) != len(probe_panels) or not all(
                np.array_equal(panel["rgb"], probe_panel["rgb"])
                and panel.get("panorama_calibration") == probe_panel.get("panorama_calibration")
                for panel, probe_panel in zip(panels, probe_panels)
            ):
                audit["rejection"] = "wide_view_changed_during_review"
                return audit, None
            audit["selected_wide_view"] = True
            return audit, (panels, probe_image, result, alternative, repair)
        except Exception as exc:
            audit["error"] = f"{type(exc).__name__}: {exc}"
            logging.warning("initial turn review failed", exc_info=True)
            return audit, None
        finally:
            if not audit["selected_wide_view"]:
                (
                    self._last_vlm_input_text,
                    self._last_vlm_input_text_source,
                    self._last_remote_input_image_bytes,
                    self._last_rendered_wrong_event_ids,
                ) = saved_input

    def _cache_vlm_observation(
        self,
        input_images: Sequence[PIL.Image.Image],
        panels: Sequence[Dict[str, Any]],
        step: int,
    ) -> None:
        self._last_vlm_input_images = [
            np.asarray(img.convert("RGB"))[:, :, :3].copy() for img in input_images
        ]
        self._last_vlm_current_input_image = self._last_vlm_input_images[-1].copy()
        self._last_vlm_visual_panels = [
            {
                "view_name": str(panel.get("view_name", "")),
                "rgb": np.asarray(panel["rgb"])[:, :, :3].copy(),
                "width": int(panel.get("width", np.asarray(panel["rgb"]).shape[1])),
                "height": int(panel.get("height", np.asarray(panel["rgb"]).shape[0])),
                "x_start": int(panel.get("x_start", 0)),
                "x_end": int(panel.get("x_end", np.asarray(panel["rgb"]).shape[1])),
            }
            for panel in panels
        ]
        self._last_vlm_input_step = int(step)

    def _decide_with_vlm(
        self,
        step: int,
        recent_motion_summary_override: Optional[str] = None,
        reset_motion_summary: bool = True,
        source: str = "vlm",
    ) -> Dict[str, Any]:
        self._cot_turn_override_query_index += 1
        cot_turn_override_query_index = self._cot_turn_override_query_index
        last_cot_turn_override_query_index = self._last_cot_turn_override_query_index
        cot_turn_override_allowed = bool(
            self.cot_turn_intent_override
            and _cot_turn_override_is_allowed(
                cot_turn_override_query_index,
                last_cot_turn_override_query_index,
            )
        )
        decision_id = None
        query_attempts: List[Dict[str, Any]] = []
        wide_initial = step == 0 and getattr(self.sim_wrapper, "wide_initial_panorama", False)
        panels = self._capture_panels(initial_view=True) if wide_initial else self._capture_panels()
        self._current_panels = panels
        self._stitched_size = (
            int(sum(int(p["width"]) for p in panels)),
            int(max(int(p["height"]) for p in panels)),
        )
        current_frame = self._frame_from_panels(panels, step)
        context_frames = self._take_path_context_for_query(step, source)
        context_images, image, query_wrong_event_ids = self._render_query_history_images(
            context_frames, current_frame
        )
        input_images = context_images + [image]
        self._cache_vlm_observation(input_images, panels, step)
        self._ensure_instruction_decomposition(step)
        self._bind_runtime_decomposition()
        recent_motion_summary = (
            recent_motion_summary_override
            if recent_motion_summary_override is not None
            else self._recent_motion_summary()
        )
        history_prompt = self._build_user_prompt(recent_motion_summary=recent_motion_summary)
        prompt, backtrack_last_step_rule = self._consume_backtrack_last_step_rule(history_prompt)
        history_turns = self._visible_history_turns()
        approach_distance = getattr(self, "_motion_since_last_vlm_distance_m", 0.0)
        if reset_motion_summary:
            self._reset_recent_motion_summary()
        text = ""
        pred_json = None
        json_repair = None
        cot_action_override = None
        error = None
        self._last_vlm_input_text = ""
        self._last_vlm_input_text_source = ""

        for attempt in range(2):
            attempt_decision_id = None
            if self._runtime_extensions_enabled:
                attempt_decision_id = int(self._next_decision_id)
                self._next_decision_id += 1
            valid_prediction = False
            text = ""
            pred_json = None
            attempt_json_repair = None
            attempt_cot_action_override = None
            error = None
            self._last_vlm_input_text = ""
            self._last_vlm_input_text_source = ""
            self._last_remote_input_image_bytes = []
            try:
                text = self._generate_json_response(
                    images=input_images,
                    prompt=prompt,
                    system_prompt=self._navigation_system_prompt(),
                    history_turns=history_turns,
                )
                pred_json, attempt_json_repair = parse_json_object_with_audit(
                    text,
                    allow_backtrack=self.multistep_recovery,
                    require_cot_contract=bool(self.multistep_recovery and self.cot_grounding),
                )
                if isinstance(pred_json, dict) and cot_turn_override_allowed:
                    pred_json, attempt_cot_action_override = _reparse_move_action_from_cot(
                        text, pred_json
                    )
                if isinstance(pred_json, dict) and has_required_target_keys(
                    pred_json,
                    allow_backtrack=self.multistep_recovery,
                ):
                    self._consecutive_parse_failures = 0
                    json_repair = attempt_json_repair
                    cot_action_override = attempt_cot_action_override
                    if isinstance(cot_action_override, dict):
                        cot_action_override.update(
                            {
                                "query_index": int(cot_turn_override_query_index),
                                "cooldown_decisions": int(_COT_TURN_OVERRIDE_COOLDOWN_DECISIONS),
                            }
                        )
                        self._last_cot_turn_override_query_index = int(
                            cot_turn_override_query_index
                        )
                    valid_prediction = True
                else:
                    error = "missing_required_keys"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                logging.exception("GroundingVLNAgent VLM generation failed")
                pred_json = None
            if self._runtime_extensions_enabled:
                query_attempts.append(
                    {
                        "decision_id": attempt_decision_id,
                        "prediction_text": text,
                        "prediction_json": pred_json if valid_prediction else None,
                        "json_repair": (attempt_json_repair if valid_prediction else None),
                        "cot_action_override": (
                            attempt_cot_action_override if valid_prediction else None
                        ),
                        "parse_error": None if valid_prediction else error,
                        "input_text": self._last_vlm_input_text,
                        "input_text_source": self._last_vlm_input_text_source,
                        "exact_remote_image_bytes": list(self._last_remote_input_image_bytes),
                    }
                )
            if valid_prediction:
                break
            pred_json = None

        initial_turn_review = None
        if (
            step == 0
            and source == "vlm"
            and attempt == 0
            and pred_json is not None
            and not wide_initial
            and cot_action_override is None
            and not context_images
            and getattr(self.sim_wrapper, "review_initial_around", False)
            and getattr(self._geometry_backend, "current_frame_tracked", False)
        ):
            initial_turn_review, selected = self._review_initial_around(
                pred_json, text, prompt, history_turns
            )
            if selected is not None:
                panels, image, text, pred_json, json_repair = selected
                wide_initial = True
                self._current_panels = panels
                current_frame = self._frame_from_panels(panels, step)
                query_wrong_event_ids = self._last_rendered_wrong_event_ids
                input_images = [image]
                self._cache_vlm_observation(input_images, panels, step)
                if query_attempts:
                    query_attempts[-1]["exact_remote_image_bytes"] = list(
                        self._last_remote_input_image_bytes
                    )

        if query_attempts:
            decision_id = int(query_attempts[-1]["decision_id"])

        if pred_json is None:
            self._consecutive_parse_failures += 1
        self._last_vlm_prediction_text = text
        self._last_vlm_prediction_json = pred_json if isinstance(pred_json, dict) else None

        initial_planning_status = None
        if isinstance(cot_action_override, dict):
            initial_planning_status = dict(cot_action_override)
        record = {
            "step": int(step),
            "source": source,
            "user_prompt": prompt,
            "input_text": self._last_vlm_input_text,
            "input_text_source": self._last_vlm_input_text_source,
            "prediction_text": text,
            "prediction_json": pred_json,
            "json_repair": json_repair,
            "parse_error": error if pred_json is None else None,
            "target_world_position": None,
            "planning_status": initial_planning_status,
            "executed_action": None,
            "cot_action_override": cot_action_override,
            "history_action_rewrite": None,
            "history_json_rewrite": None,
            "path_context_images_count": len(context_images),
            "path_context_frame_step": context_frames[0].get("step_index")
            if context_frames
            else None,
            "input_images_count": len(input_images),
            "recent_motion_summary": recent_motion_summary,
            "backtrack_last_step_rule": (
                dict(backtrack_last_step_rule)
                if isinstance(backtrack_last_step_rule, dict)
                else None
            ),
        }
        if getattr(self, "_finish_short_approach", False):
            record["approach_distance_m"] = float(approach_distance)
        if initial_turn_review is not None:
            record["initial_turn_view_review"] = initial_turn_review
        if wide_initial:
            record["initial_panorama_calibration"] = {}
            for panel in panels:
                calibration = panel.get("panorama_calibration")
                if calibration is not None:
                    yaw, fov = calibration
                    record["initial_panorama_calibration"][panel["view_name"]] = {
                        "yaw_deg": math.degrees(yaw),
                        "fov_deg": float(fov),
                    }
        if decision_id is not None:
            record.update(
                {
                    "decision_id": decision_id,
                    "plan_id": f"plan_{decision_id:06d}",
                    "committed": False,
                    "history_decision_ids": [
                        int(turn["decision_id"])
                        for turn in history_turns
                        if turn.get("decision_id") is not None
                    ],
                }
            )
        # A parse retry is a real VLM query and therefore receives its own
        # monotonic decision ID.  Only the last query is eligible to own the
        # primitive eventually submitted by this navigation decision.
        for prior_attempt in query_attempts[:-1]:
            discarded = dict(record)
            prior_id = int(prior_attempt["decision_id"])
            prior_override = prior_attempt["cot_action_override"]
            discarded.update(
                {
                    "source": "vlm_parse_retry",
                    "decision_id": prior_id,
                    "plan_id": f"plan_{prior_id:06d}",
                    "committed": False,
                    "prediction_text": prior_attempt["prediction_text"],
                    "prediction_json": prior_attempt["prediction_json"],
                    "json_repair": prior_attempt["json_repair"],
                    "cot_action_override": prior_override,
                    "history_action_rewrite": None,
                    "history_json_rewrite": None,
                    "planning_status": (
                        dict(prior_override) if isinstance(prior_override, dict) else None
                    ),
                    "parse_error": prior_attempt["parse_error"],
                    "input_text": prior_attempt["input_text"],
                    "input_text_source": prior_attempt["input_text_source"],
                }
            )
            self.vlm_responses.append(discarded)
            self._last_remote_input_image_bytes = list(prior_attempt["exact_remote_image_bytes"])
            self._stage_rollout_decision(
                discarded,
                input_images=input_images,
                panels=panels,
                history_turns=history_turns,
            )
            self._finalize_rollout_decision(discarded, committed=False)
        if query_attempts:
            self._last_remote_input_image_bytes = list(
                query_attempts[-1]["exact_remote_image_bytes"]
            )
        self.vlm_responses.append(record)
        self.last_vlm_response = text or json.dumps(record, ensure_ascii=False)

        if pred_json is not None:
            assistant_history = (
                text if self.cot_grounding else json.dumps(pred_json, ensure_ascii=False)
            )
            if isinstance(json_repair, dict):
                if self.cot_grounding:
                    repaired_history = self._replace_prediction_json_in_history(
                        assistant_history,
                        pred_json,
                    )
                    if repaired_history is not None:
                        assistant_history = repaired_history
                        repair_rewrite_status = "rewritten"
                    else:
                        # Do not feed malformed JSON back into later history.
                        # Falling back to the validated compact decision loses
                        # only this turn's optional reasoning, never its action.
                        assistant_history = json.dumps(pred_json, ensure_ascii=False)
                        repair_rewrite_status = "json_only_fallback"
                else:
                    repair_rewrite_status = "normalized_json"
                record["history_json_rewrite"] = {
                    "status": repair_rewrite_status,
                    "repair_status": json_repair.get("status"),
                }
                # ``prediction_text`` remains raw for audit, while feedback,
                # previews, and later history receive the executable JSON.
                self.last_vlm_response = assistant_history
            if isinstance(cot_action_override, dict):
                if self.cot_grounding:
                    rewritten_history = self._replace_prediction_json_in_history(
                        assistant_history,
                        pred_json,
                    )
                    if rewritten_history is not None:
                        assistant_history = rewritten_history
                        rewrite_status = "rewritten"
                    else:
                        rewrite_status = "assistant_json_unavailable"
                else:
                    rewrite_status = "rewritten"
                record["history_action_rewrite"] = {
                    "status": rewrite_status,
                    "original_action": dict(cot_action_override["original_action"]),
                    "corrected_action": dict(cot_action_override["corrected_action"]),
                }
                if rewrite_status == "rewritten":
                    # Visual feedback and callers of ``step`` should see the
                    # executable decision, while ``prediction_text`` remains
                    # the untouched model response in episode results.
                    self.last_vlm_response = assistant_history
            pending_turn = {
                "image": image.copy(),
                # The post-backtrack Last step fact is deliberately one-shot.
                # Keep the exact input in this decision/trace record, but do
                # not preserve it in later multimodal history turns.
                "prompt": history_prompt,
                "assistant": assistant_history,
            }
            if getattr(self, "_trim_backtrack_history", False):
                pending_turn["runtime_trace_index"] = int(self._runtime_env_step_id)
            if decision_id is not None:
                pending_turn.update(
                    {
                        "decision_id": decision_id,
                        "input_subtask_occurrence_id": self._active_subtask_occurrence_id(),
                        "wrong_event_ids": list(query_wrong_event_ids),
                    }
                )
            self._pending_history_turns[id(record)] = pending_turn
        if decision_id is not None:
            self._stage_rollout_decision(
                record,
                input_images=input_images,
                panels=panels,
                history_turns=history_turns,
            )
        self._append_vlm_path_point(current_frame)
        return record

    def _commit_pending_history_turn(self, record: Dict[str, Any]) -> None:
        turn = self._pending_history_turns.pop(id(record), None)
        if turn is None:
            return
        if getattr(self, "_exclude_blocked_moves_from_history", False):
            rejection = record.get("failed_path_edge_direct_fallback_rejection") or {}
            if rejection.get("reason") == "runtime_failed_edge_blocked":
                # Keep the attempted decision in the rollout audit. It was
                # physically rejected, so do not present it as a history move.
                record["history_omitted_reason"] = "runtime_failed_edge_blocked"
                return
        self.history_turns.append(turn)
        self.history_turns = self.history_turns[-self.max_history_turns :]

    def _discard_pending_history_turn(self, record: Dict[str, Any]) -> None:
        self._pending_history_turns.pop(id(record), None)

    @staticmethod
    def _replace_grounded_target_point2d(
        assistant: str,
        original_point: Any,
        repaired_point: Sequence[int],
    ) -> str:
        """Keep the CoT <target> grounding consistent with trailing JSON."""
        if not isinstance(assistant, str):
            return assistant
        pattern = re.compile(
            r"(<target>[^<]*?\|\s*\[)\s*"
            r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*"
            r"(\]\s*</target>)",
            flags=re.IGNORECASE,
        )
        matches = list(pattern.finditer(assistant))
        if not matches:
            return assistant

        selected = matches[-1]
        try:
            original = np.asarray(original_point, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            original = np.asarray([], dtype=np.float32)
        if original.size >= 2 and np.all(np.isfinite(original[:2])):
            for match in reversed(matches):
                tagged = np.asarray(
                    [float(match.group(2)), float(match.group(3))],
                    dtype=np.float32,
                )
                if float(np.linalg.norm(tagged - original[:2])) <= 1.0:
                    selected = match
                    break

        replacement = (
            f"{selected.group(1)}{int(repaired_point[0])}, "
            f"{int(repaired_point[1])}{selected.group(4)}"
        )
        return f"{assistant[: selected.start()]}{replacement}{assistant[selected.end() :]}"

    @staticmethod
    def _replace_prediction_json_in_history(
        assistant: str,
        prediction_json: Dict[str, Any],
        original_point: Any = None,
        repaired_point: Optional[Sequence[int]] = None,
    ) -> Optional[str]:
        """Replace only the actionable JSON while preserving any CoT prefix."""
        if not isinstance(assistant, str) or not isinstance(prediction_json, dict):
            return None
        if repaired_point is not None:
            assistant = DecisionMixin._replace_grounded_target_point2d(
                assistant,
                original_point,
                repaired_point,
            )
        replacement = json.dumps(prediction_json, ensure_ascii=False)
        think_end = assistant.rfind("</think>")
        if think_end >= 0:
            prefix_end = think_end + len("</think>")
            return f"{assistant[:prefix_end]}\n{replacement}"

        # Non-CoT responses are normally a single JSON object.  This span
        # search also handles a malformed/missing </think> without deleting
        # the useful reasoning prefix.
        decoder = json.JSONDecoder()
        matched_span = None
        for start, char in enumerate(assistant):
            if char != "{":
                continue
            try:
                candidate, length = decoder.raw_decode(assistant[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and has_required_target_keys(candidate):
                matched_span = (start, start + length)
        if matched_span is None:
            return None
        start, end = matched_span
        return f"{assistant[:start]}{replacement}{assistant[end:]}"

    def _rewrite_projection_fallback_history_point2d(
        self,
        record: Dict[str, Any],
        target_world: np.ndarray,
    ) -> None:
        """Teach the next VLM turn the repaired click instead of the bad one."""
        fallback = record.get("projection_fallback")
        if not isinstance(fallback, dict):
            return
        if (
            getattr(self, "_projection_fallback_intent_feedback_enabled", False)
            and fallback.get("type") != "explicit_bottom_center_safe_navigable_ground"
        ):
            prediction = record.get("prediction_json") or {}
            point = (prediction.get("target_point") or {}).get("point_2d")
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                return
            original_point = np.asarray(point, dtype=np.float64)
            if (
                not np.all(np.isfinite(original_point))
                or np.any(original_point < 0.0)
                or np.any(original_point > 1000.0)
            ):
                return
            # Keep the requested click in history. A safe substitute is a
            # different execution target; completing it cannot establish that
            # the original destination was reached.
            original_point = [int(value) for value in original_point]
            self._pending_projection_fallback_feedback = {
                "original_point_2d": original_point,
                "fallback_reason": str(fallback.get("reason") or "unusable_projection"),
            }
            self._projection_fallback_preserved_targets = (
                int(
                    getattr(
                        self,
                        "_projection_fallback_preserved_targets",
                        0,
                    )
                )
                + 1
            )
            fallback["history_reprojection_status"] = "original_intent_preserved"
            fallback["original_point_2d"] = original_point
            record["projection_fallback_intent_feedback"] = dict(
                self._pending_projection_fallback_feedback,
            )
            return
        turn = self._pending_history_turns.get(id(record))
        prediction = record.get("prediction_json")
        if turn is None or not isinstance(prediction, dict):
            fallback["history_reprojection_status"] = "pending_history_unavailable"
            return

        frame = {"panels": list(self._current_panels or [])}
        width, height = self._stitched_image_size(frame)
        # Prefer a depth-checked visible reprojection.  For the exact failure
        # this recovery handles, depth may itself be absent/invalid, so retain
        # a geometric fallback rather than leaving the known-bad click in the
        # model's history.
        projected = self._project_world_to_stitched(
            np.asarray(target_world, dtype=np.float32),
            frame,
        )
        visibility = "depth_checked"
        if projected is None:
            projected = self._project_world_to_stitched(
                np.asarray(target_world, dtype=np.float32),
                frame,
                check_occlusion=False,
            )
            visibility = "geometric_depth_unavailable_or_occluded"
        if projected is None or width <= 0 or height <= 0:
            fallback["history_reprojection_status"] = "outside_previous_view"
            return

        pixel = projected.get("pixel")
        if not isinstance(pixel, (list, tuple)) or len(pixel) < 2:
            fallback["history_reprojection_status"] = "invalid_projected_pixel"
            return
        repaired_point = self._pixel_to_norm(pixel[0], pixel[1], width, height)
        target_point = prediction.get("target_point")
        if not isinstance(target_point, dict):
            fallback["history_reprojection_status"] = "target_point_unavailable"
            return

        original_point = target_point.get("point_2d")
        adjusted_prediction = json.loads(json.dumps(prediction, ensure_ascii=False))
        adjusted_prediction["target_point"]["point_2d"] = list(repaired_point)
        adjusted_assistant = self._replace_prediction_json_in_history(
            turn.get("assistant"),
            adjusted_prediction,
            original_point=original_point,
            repaired_point=repaired_point,
        )
        if adjusted_assistant is None:
            fallback["history_reprojection_status"] = "assistant_json_unavailable"
            return

        turn["assistant"] = adjusted_assistant
        rewrite = {
            "status": "rewritten",
            "original_point_2d": original_point,
            "reprojected_point_2d": list(repaired_point),
            "reprojected_pixel": [int(pixel[0]), int(pixel[1])],
            "reprojected_view": projected.get("view_name"),
            "reprojection_visibility": visibility,
            "target_world_position": [
                float(value) for value in np.asarray(target_world, dtype=np.float32).reshape(-1)[:3]
            ],
        }
        fallback["history_reprojection_status"] = "rewritten"
        fallback["original_point_2d"] = original_point
        fallback["reprojected_point_2d"] = list(repaired_point)
        record["history_point2d_rewrite"] = rewrite

    @staticmethod
    def _record_requests_vlm_reselect(record: Dict[str, Any]) -> bool:
        status = record.get("planning_status")
        return isinstance(status, dict) and bool(status.get("reselect_vlm"))

    def _record_control_flow_failure(self, record: Dict[str, Any], reason: str) -> None:
        """Remember one controlled failure for the current environment step."""
        reason = str(reason)
        if reason not in CONTROL_FLOW_EVENT_REASONS:
            return
        try:
            step = int(record.get("step"))
        except (TypeError, ValueError):
            return
        self._pending_control_flow_failures.setdefault(step, set()).add(reason)

    def _mark_control_flow_error(
        self,
        reason: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> bool:
        payload: Dict[str, Any] = {
            "type": "control_flow_loop",
            "reason": str(reason),
        }
        if details:
            payload.update(details)
        if self._queue_error_backtrack(
            terminal_error_reason="control_flow_loop",
            error_details=payload,
        ):
            return True
        self.error = True
        self.error_reason = "control_flow_loop"
        self.error_details = payload
        self.first_stop = True
        self.second_stop = True
        return False

    def _update_control_flow_watchdog(
        self,
        step: Optional[int],
        actual_step_distance: float,
    ) -> None:
        """Terminate repeated failure/turn/null loops with no real movement."""
        if step is None:
            step_key = (
                int(self._control_flow_watchdog_history[-1]["step"]) + 1
                if self._control_flow_watchdog_history
                else 0
            )
        else:
            step_key = int(step)
        reasons = sorted(self._pending_control_flow_failures.pop(step_key, set()))

        if self.error:
            return
        if self.second_stop and getattr(getattr(self, "last_action", None), "type", None) == "stop":
            # A deliberate model stop resolved the control flow; preserve its
            # normal success/fp semantics instead of reclassifying it as a loop.
            self._control_flow_watchdog_history = []
            return

        progress = max(0.0, float(actual_step_distance))
        progress_threshold = self._control_flow_loop_progress_threshold_m
        if progress >= progress_threshold:
            self._control_flow_watchdog_history = []
            return

        self._control_flow_watchdog_history.append(
            {
                "step": step_key,
                "actual_step_distance": progress,
                "failure_reasons": reasons,
            }
        )
        window_steps = self._control_flow_loop_window_steps
        self._control_flow_watchdog_history = self._control_flow_watchdog_history[-window_steps:]
        if len(self._control_flow_watchdog_history) < window_steps:
            return

        failure_rows = [
            row for row in self._control_flow_watchdog_history if row["failure_reasons"]
        ]
        if len(failure_rows) < self._control_flow_loop_min_failure_steps:
            return

        hard_failure_rows = [
            row
            for row in failure_rows
            if any(reason in CONTROL_FLOW_HARD_FAILURE_REASONS for reason in row["failure_reasons"])
        ]
        if len(hard_failure_rows) < self._control_flow_loop_min_hard_failure_steps:
            return

        window_progress = float(
            sum(row["actual_step_distance"] for row in self._control_flow_watchdog_history)
        )
        if window_progress >= progress_threshold:
            return

        reason_counts: Dict[str, int] = {}
        for row in failure_rows:
            for failure_reason in row["failure_reasons"]:
                reason_counts[failure_reason] = reason_counts.get(failure_reason, 0) + 1
        first_step = int(self._control_flow_watchdog_history[0]["step"])
        last_step = int(self._control_flow_watchdog_history[-1]["step"])
        details = {
            "step": last_step,
            "window_start_step": first_step,
            "window_steps": window_steps,
            "control_event_steps": len(failure_rows),
            "min_control_event_steps": self._control_flow_loop_min_failure_steps,
            "hard_failure_steps": len(hard_failure_rows),
            "min_hard_failure_steps": self._control_flow_loop_min_hard_failure_steps,
            "failure_reason_counts": reason_counts,
            "actual_distance_m": window_progress,
            "progress_threshold_m": progress_threshold,
        }
        recovery_queued = self._mark_control_flow_error("no_progress_failure_window", details)

        record = {
            "step": last_step,
            "source": "control_flow_watchdog",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "planning_status": {
                "status": ("error_backtrack_queued" if recovery_queued else "control_flow_loop"),
                "reason": "no_progress_failure_window",
                "terminal_reason": None if recovery_queued else "control_flow_loop",
                "recovery": ("automatic_backtrack" if recovery_queued else "terminate_episode"),
                **details,
            },
            "executed_action": {
                "type": "null" if recovery_queued else "stop",
                "reason": ("error_backtrack_queued" if recovery_queued else "control_flow_loop"),
                "applied_after_step": True,
            },
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(record, ensure_ascii=False)

    @staticmethod
    def _debug_vector(value: Any) -> Any:
        if value is None:
            return None
        try:
            return np.asarray(value).tolist()
        except Exception:
            return repr(value)

    @staticmethod
    def _debug_rotation(value: Any) -> Any:
        if value is None:
            return None
        try:
            real = getattr(value, "real", None)
            imag = getattr(value, "imag", None)
            if real is not None and imag is not None:
                return {
                    "real": float(real),
                    "imag": np.asarray(imag, dtype=np.float64).tolist(),
                }
        except Exception:
            pass
        return DecisionMixin._debug_vector(value)

    def _debug_mapper_state(self, include_path_debug: bool = False) -> Dict[str, Any]:
        try:
            state = dict(self._mapper_planning_debug())
        except Exception as exc:
            return {"collection_error": f"{type(exc).__name__}: {exc}"}
        records = state.get("path_debug_records")
        if not include_path_debug:
            state.pop("path_debug_records", None)
            state["path_debug_record_count"] = len(records) if isinstance(records, list) else 0
            if isinstance(records, list) and records:
                state["last_path_debug_record"] = records[-1]
        try:
            object_entities = getattr(self.mapper, "object_entities", None)
            state["object_entity_count"] = 0 if object_entities is None else len(object_entities)
        except Exception:
            state["object_entity_count"] = None
        instances = getattr(self, "instances", None)
        state["instance_count"] = 0 if instances is None else len(instances)
        return state

    def _debug_decision_events_for_step(self, step: int) -> List[Dict[str, Any]]:
        events = []
        for index, record in enumerate(self.vlm_responses):
            try:
                record_step = int(record.get("step"))
            except (AttributeError, TypeError, ValueError):
                continue
            if record_step != int(step):
                continue
            prediction = record.get("prediction_json")
            events.append(
                {
                    "vlm_response_index": index,
                    "source": record.get("source"),
                    "parse_error": record.get("parse_error"),
                    "json_repair": record.get("json_repair"),
                    "prediction_json": prediction if isinstance(prediction, dict) else None,
                    "target_world_position": record.get("target_world_position"),
                    "target_distance": record.get("target_distance"),
                    "target_height_diff": record.get("target_height_diff"),
                    "planning_status": record.get("planning_status"),
                    "executed_action": record.get("executed_action"),
                    "reselect_attempt": record.get("reselect_attempt"),
                }
            )
        return events

    def _debug_observation_summary(self, include_depth_stats: bool = False) -> Dict[str, Any]:
        obs = self.curr_obs if isinstance(self.curr_obs, dict) else {}
        summary: Dict[str, Any] = {}
        for key in ("color_sensor", "depth_sensor"):
            value = obs.get(key)
            if value is None:
                continue
            try:
                array = np.asarray(value)
                item = {"shape": list(array.shape), "dtype": str(array.dtype)}
                if include_depth_stats and key == "depth_sensor" and array.size:
                    finite = np.isfinite(array)
                    item["finite_fraction"] = float(np.count_nonzero(finite) / array.size)
                    if np.any(finite):
                        finite_values = array[finite]
                        item.update(
                            {
                                "min": float(np.min(finite_values)),
                                "max": float(np.max(finite_values)),
                                "mean": float(np.mean(finite_values)),
                            }
                        )
                summary[key] = item
            except Exception as exc:
                summary[key] = {"collection_error": f"{type(exc).__name__}: {exc}"}
        return summary

    def _build_debug_state(
        self,
        step: Optional[int],
        action: Optional[PolarAction] = None,
        include_path_debug: bool = False,
        include_depth_stats: bool = False,
    ) -> Dict[str, Any]:
        obs = self.curr_obs if isinstance(self.curr_obs, dict) else {}
        agent_state = obs.get("agent_state")
        sim_position = getattr(agent_state, "position", None)
        sim_rotation = getattr(agent_state, "rotation", None)
        if action is None:
            action = getattr(self, "last_action", None)
        action_payload = None
        if action is not None:
            try:
                action_payload = self._polar_action_to_dict(action)
            except Exception:
                action_payload = {
                    "type": getattr(action, "type", None),
                    "r": getattr(action, "r", None),
                    "theta": getattr(action, "theta", None),
                }

        path = list(getattr(self, "current_path", []) or [])
        path_preview = [self._debug_vector(point) for point in path[:32]]
        state = {
            "step": None if step is None else int(step),
            "last_action": action_payload,
            "sim_pose": {
                "position": self._debug_vector(sim_position),
                "rotation": self._debug_rotation(sim_rotation),
            },
            "mapper_pose": {
                "position": self._debug_vector(getattr(self.mapper, "current_position", None)),
                "rotation_matrix": self._debug_vector(
                    getattr(self.mapper, "current_rotation", None)
                ),
            },
            "target_world_position": self._debug_vector(self.target_world_position),
            "current_path": {
                "remaining_count": len(path),
                "preview": path_preview,
                "preview_truncated": len(path) > len(path_preview),
            },
            "flags": {
                "error": bool(self.error),
                "error_reason": self.error_reason,
                "error_details": self.error_details,
                "first_stop": bool(self.first_stop),
                "second_stop": bool(self.second_stop),
                "need_restore_heading": bool(self._need_restore_heading),
                "recovering_from_stuck": bool(self._recovering_from_stuck),
            },
            "counters": {
                "consecutive_parse_failures": int(self._consecutive_parse_failures),
                "consecutive_plan_failures": int(self._consecutive_plan_failures),
                "consecutive_direct_moves": int(self._consecutive_direct_moves),
                "repeated_unproductive_targets": int(self._repeated_unproductive_targets),
                "stuck_event_count": int(self._stuck_event_count),
                "stuck_recovery_steps": int(self._stuck_recovery_steps),
                "control_flow_watchdog_rows": len(self._control_flow_watchdog_history),
                "pending_control_flow_failure_steps": len(self._pending_control_flow_failures),
                "error_backtrack_recoveries": int(self._error_backtrack_recovery_count),
                "error_backtrack_pending": bool(self._pending_error_backtrack_trigger),
                "vlm_response_count": len(self.vlm_responses),
                "history_turn_count": len(self.history_turns),
                "path_context_frame_count": len(self._path_context_frames),
            },
            "traveled_distance": float(self.traveled_distance),
            "navigation_feedback": self._navigation_feedback,
            "observation": self._debug_observation_summary(include_depth_stats),
            "mapper": self._debug_mapper_state(include_path_debug),
            "path_planner": self.get_path_planner_summary(),
            "estimated_geometry": self.get_estimated_geometry_summary(),
        }
        if step is not None:
            state["decision_events"] = self._debug_decision_events_for_step(int(step))
        return state

    def _capture_error_debug_step_state(
        self,
        step: Optional[int],
        action: PolarAction,
        previous_position: np.ndarray,
        current_position: np.ndarray,
        actual_3d_step_distance: float,
        actual_horizontal_step_distance: float,
    ) -> None:
        state = self._build_debug_state(step, action=action)
        state["motion"] = {
            "position_before": self._debug_vector(previous_position),
            "position_after": self._debug_vector(current_position),
            "actual_3d_distance": float(actual_3d_step_distance),
            "actual_horizontal_distance": float(actual_horizontal_step_distance),
        }
        self._error_debug_step_history.append(state)
        self._error_debug_total_steps += 1
        self._error_debug_step_history = self._error_debug_step_history[
            -self._max_error_debug_step_history :
        ]

    def _ensure_instruction_decomposition(self, step: int) -> None:
        """Bind the cached checklist without consuming a navigation decision ID."""
        parsed = self.instruction_decomposition
        if parsed is None or self.decomposed_subtasks_prompt_block:
            return
        self.instruction_decomposition_text = json.dumps(
            parsed, ensure_ascii=False, separators=(",", ":")
        )
        self.decomposed_subtasks_prompt_block = _format_decomposed_subtasks_for_prompt(parsed)
        self.vlm_responses.append(
            {
                "step": int(step),
                "source": "instruction_decomposition_cache",
                "prediction_text": self.instruction_decomposition_text,
                "prediction_json": parsed,
                "parse_error": None,
                "decomposed_subtasks_prompt_block": self.decomposed_subtasks_prompt_block,
            }
        )

    def _record_path_follow_action(self, step: int, action: PolarAction) -> None:
        planning_status: Dict[str, Any] = {
            "status": "following_path",
            "remaining_waypoints": len(self.current_path),
            "path_planner_backend": getattr(
                self,
                "path_planner_backend",
                "mapper",
            ),
        }
        habitat_spf_action_audit = getattr(
            self,
            "_habitat_spf_last_action_audit",
            None,
        )
        if habitat_spf_action_audit is not None:
            planning_status["habitat_spf_action"] = dict(habitat_spf_action_audit)
        path_follow_override = getattr(self, "_path_follow_override", None)
        if isinstance(path_follow_override, dict):
            planning_status.update(
                {
                    "status": "vertical_mismatch_unsnapped_projection_fallback",
                    "fallback": dict(path_follow_override),
                }
            )
        stale_path_replan = getattr(self, "_pending_stale_vertical_path_replan", None)
        if stale_path_replan is not None:
            planning_status.update(
                {
                    "status": "stale_vertical_path_cancelled",
                    "replan": dict(stale_path_replan),
                    "destination_verified": False,
                }
            )
            self._pending_stale_vertical_path_replan = None
        projection_review = getattr(self, "_pending_ambiguous_vertical_projection_review", None)
        if projection_review is not None:
            planning_status.update(
                {
                    "status": "ambiguous_vertical_projection_review",
                    "projection_review": projection_review,
                    "destination_verified": False,
                }
            )
            self._pending_ambiguous_vertical_projection_review = None
        record = {
            "step": int(step),
            "source": "path_follow",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": (
                [float(x) for x in np.asarray(self.target_world_position).tolist()]
                if self.target_world_position is not None
                else None
            ),
            "planning_status": planning_status,
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(
            {
                "source": "path_follow",
                "planning_status": record["planning_status"],
                "executed_action": record["executed_action"],
            },
            ensure_ascii=False,
        )

    def _record_restore_heading_action(self, step: int, action: PolarAction) -> None:
        curr_yaw = self._get_agent_yaw()
        delta = self._normalize_angle(curr_yaw - self._heading_before_nav)
        record = {
            "step": int(step),
            "source": "restore_heading",
            "prediction_text": None,
            "prediction_json": None,
            "parse_error": None,
            "target_world_position": (
                [float(x) for x in np.asarray(self.target_world_position).tolist()]
                if self.target_world_position is not None
                else None
            ),
            "planning_status": {
                "status": "restoring_heading_after_path",
                "heading_before_nav": float(self._heading_before_nav),
                "current_yaw": float(curr_yaw),
                "yaw_delta": float(delta),
                "threshold_rad": float(self._restore_heading_threshold_rad),
            },
            "executed_action": self._polar_action_to_dict(action),
        }
        self.vlm_responses.append(record)
        self.last_vlm_response = json.dumps(
            {
                "source": "restore_heading",
                "planning_status": record["planning_status"],
                "executed_action": record["executed_action"],
            },
            ensure_ascii=False,
        )

    def _recent_motion_summary(self) -> str:
        distance = max(0.0, float(self._motion_since_last_vlm_distance_m))
        turn_rad = float(self._motion_since_last_vlm_turn_rad)
        summary = format_recent_motion_summary(
            distance,
            float(np.rad2deg(turn_rad)),
            first_view=self._motion_since_last_vlm_steps <= 0,
        )
        pending = getattr(self, "_pending_projection_fallback_feedback", None)
        if (
            getattr(self, "_projection_fallback_intent_feedback_enabled", False)
            and pending is not None
        ):
            point = pending["original_point_2d"]
            notice = (
                f"The last MOVE's requested image point [{point[0]}, {point[1]}] "
                "had no reliable navigable-ground projection. The executor used "
                "a substitute local waypoint. Arrival at the original requested "
                "destination was not verified."
            )
            summary += "\n" + notice
            # The shared prompt deliberately coarsens motion to distance and
            # turn facts. Route execution status through its existing feedback
            # input so that coarsening cannot silently drop this notice.
            feedback = str(getattr(self, "_navigation_feedback", "") or "")
            if notice not in feedback:
                self._navigation_feedback = (feedback + "\n" + notice).strip()
            self._active_projection_fallback_notice = notice
        return summary

    def _reset_recent_motion_summary(self) -> None:
        self._motion_since_last_vlm_distance_m = 0.0
        self._motion_since_last_vlm_turn_rad = 0.0
        self._motion_since_last_vlm_steps = 0
        self._pending_projection_fallback_feedback = None
        notice = getattr(self, "_active_projection_fallback_notice", None)
        if notice:
            feedback = str(getattr(self, "_navigation_feedback", "") or "")
            self._navigation_feedback = (
                feedback.replace("\n" + notice, "").replace(notice, "").strip()
            )
            self._active_projection_fallback_notice = None

    def _accumulate_recent_motion(self, action: PolarAction, actual_step_distance: float) -> None:
        if action is None or getattr(action, "type", None) == "stop":
            return
        self._motion_since_last_vlm_steps += 1
        if getattr(action, "type", None) == "move_forward":
            self._motion_since_last_vlm_distance_m += max(0.0, float(actual_step_distance))
        theta = float(getattr(action, "theta", 0.0) or 0.0)
        if getattr(action, "type", None) == "turn" and np.isfinite(theta):
            self._motion_since_last_vlm_turn_rad += theta

    def _consume_backtrack_last_step_rule(
        self,
        prompt: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        pending = self._pending_backtrack_last_step_rule
        if not isinstance(pending, dict):
            return str(prompt), None
        rule = dict(pending)
        self._pending_backtrack_last_step_rule = None
        sentence = str(rule.get("last_step_sentence") or "").strip()
        if not sentence:
            return str(prompt), None
        block = (
            "Last step after backtrack (authoritative input):\n"
            f"{sentence}\n"
            "Treat this as the fixed past-action fact for this decision and keep "
            "your Last step semantically consistent with it. Continue the current "
            "observation, progress analysis, and decision naturally; your <think> "
            "does not need to copy this sentence verbatim."
        )
        return f"{str(prompt).rstrip()}\n{block}", rule

    def _build_user_prompt(self, recent_motion_summary: Optional[str] = None) -> str:
        feedback = "\n".join(
            filter(
                None,
                (
                    self._navigation_feedback,
                    self._stair_progress_feedback(),
                    self._repeated_visual_target_feedback(),
                    self._terminal_doorway_feedback(),
                    self._subtask_motion_feedback(),
                ),
            )
        )
        prompt = build_nav_sft_user_prompt(
            self.instruction,
            navigation_feedback=feedback,
            recent_motion_summary=recent_motion_summary,
            decomposed_subtasks_block=self.decomposed_subtasks_prompt_block,
        )
        if self.multistep_recovery:
            prompt = append_nav_action_contract_v2(prompt)
        if self.json_only_targets:
            prompt = json_only_user_prompt(prompt)
        return prompt

    def _subtask_motion_feedback(self) -> str:
        """Summarize measured motions that can outlast the image history."""
        if (
            not getattr(self, "_subtask_motion_feedback_enabled", False)
            or self._runtime_recovery is None
            or not self._geometry_backend.current_frame_tracked
        ):
            return ""
        runtime = self._runtime_recovery
        occurrence = runtime.active_occurrence_index
        task = self._active_subtask_text()
        if task is None or not _SUBTASK_MOTION_CUE_RE.search(task):
            return ""
        checkpoint = next(
            (item for item in runtime.checkpoints if item.occurrence_index == occurrence), None
        )
        if checkpoint is None:
            return ""

        distance = 0.0
        turns = []
        previous = checkpoint.pose
        start = checkpoint.pose
        for point in runtime.trace:
            if point.trace_index <= checkpoint.pose.trace_index:
                continue
            source = point.action_source
            if "backtrack" in source or source in {"stuck_recovery", "tracking_recovery"}:
                distance = 0.0
                turns.clear()
                start = point
            elif point.action_type == "move_forward":
                x0, _, z0 = previous.habitat_position
                x1, _, z1 = point.habitat_position
                distance += math.hypot(x1 - x0, z1 - z0)
            elif point.action_type == "turn" and source.startswith("vlm"):
                degrees = math.degrees(
                    (point.yaw - previous.yaw + math.pi) % (2 * math.pi) - math.pi
                )
                if abs(degrees) >= 150:
                    turns.append("around")
                elif abs(degrees) >= 55:
                    turns.append("left" if degrees > 0 else "right")
            previous = point

        if distance < 3.0 and not turns:
            return ""
        motion = [
            f"You traveled {distance:.1f} m."
            if distance >= 0.05
            else "You stayed near the checkpoint."
        ]
        if turns:
            ordered_turns = ", then ".join(turns[-3:])
            motion.append(f"Your most recent deliberate turns were {ordered_turns}.")
            heading_change = math.degrees(
                (previous.yaw - start.yaw + math.pi) % (2 * math.pi) - math.pi
            )
            if abs(heading_change) < 15:
                motion.append("Your current heading is close to the starting heading.")
            elif abs(heading_change) >= 150:
                motion.append("You now face approximately opposite the starting heading.")
            else:
                direction = "left" if heading_change > 0 else "right"
                motion.append(
                    f"You now face about {abs(heading_change):.0f} degrees {direction} of the starting heading."
                )
        elevation = previous.habitat_position[1] - start.habitat_position[1]
        if re.search(r"\bstair(?:s|way|case)\b", task, re.I) and abs(elevation) >= 0.30:
            motion.append(f"You {'rose' if elevation > 0 else 'descended'} {abs(elevation):.1f} m.")
        return (
            f"The following motion was measured since the checkpoint or latest recovery for subtask {occurrence + 1}. "
            + " ".join(motion)
            + " Use the motion and the current view to check which landmarks remain."
        )

    def _navigation_system_prompt(self) -> str:
        if self.json_only_targets:
            return JSON_ONLY_SYSTEM_PROMPT
        if not self.multistep_recovery:
            return NAV_SFT_SYSTEM_PROMPT
        return append_nav_action_contract_v2(NAV_SFT_SYSTEM_PROMPT)

    def _visible_history_turns(self) -> List[Dict[str, Any]]:
        """Hide immutable history images containing expired wrong-memory overlays."""
        if not self.multistep_recovery or self._runtime_recovery is None:
            return list(self.history_turns)
        active_ids = set(self._visible_wrong_event_ids())
        visible: List[Dict[str, Any]] = []
        for turn in self.history_turns:
            drawn_ids = {str(value) for value in (turn.get("wrong_event_ids") or []) if str(value)}
            if drawn_ids and not drawn_ids.issubset(active_ids):
                continue
            visible.append(turn)
        return visible

    def _generate_json_response(
        self,
        images: Sequence[PIL.Image.Image],
        prompt: str,
        system_prompt: str = NAV_SFT_SYSTEM_PROMPT,
        cot_grounding: Optional[bool] = None,
        history_turns: Optional[Sequence[Dict[str, Any]]] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        image_list = list(images)
        turns = self.history_turns if history_turns is None else list(history_turns)
        images_b64 = [self._image_to_b64(img) for img in image_list]
        self._last_remote_input_image_bytes = []
        return generate(
            self.inference_url,
            self.model_name_or_path,
            prompt,
            images_b64,
            [(turn["prompt"], turn["assistant"], self._history_image_b64(turn)) for turn in turns],
            system_prompt=system_prompt,
            thinking=self.cot_grounding if cot_grounding is None else cot_grounding,
            max_tokens=int(max_new_tokens or self.max_new_tokens),
            seed=self.config.get("seed", 0),
        )

    @staticmethod
    def _image_to_b64(image: PIL.Image.Image) -> str:
        return encode_image(image)

    def _history_image_b64(self, turn: Dict[str, Any]) -> str:
        """Encode each immutable history image once instead of once per request."""
        cached = turn.get("image_b64")
        if isinstance(cached, str) and cached:
            return cached
        encoded = self._image_to_b64(turn["image"])
        turn["image_b64"] = encoded
        return encoded
