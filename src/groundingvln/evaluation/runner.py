"""Habitat episode loop. Keep all benchmark annotations on the scoring side."""

import logging
import math
import traceback

import habitat_sim
import numpy as np

from groundingvln.execution.recovery.runtime_state import NavigationStepBudget
from groundingvln.habitatsim.simulator import SimWrapper
from groundingvln.policy.agent import GroundingVLNAgent

from .config import simulation_config
from .metrics import score


def observe(sim, goals):
    position = sim.get_agent(0).get_state().position
    if len(goals) == 1:
        query = habitat_sim.ShortestPath()
        query.requested_end = np.asarray(goals[0], dtype=np.float32)
    else:
        query = habitat_sim.MultiGoalShortestPath()
        query.requested_ends = np.asarray(goals, dtype=np.float32)
    query.requested_start = position
    if not sim.pathfinder.find_path(query) or not math.isfinite(query.geodesic_distance):
        raise ValueError("No geodesic path from the current position to the benchmark goal")
    return dict(position=position.tolist(), distance_m=float(query.geodesic_distance))


def evaluate_one(job):
    args, index, episode, scene, url, endpoint = job
    result = dict(
        index=index,
        episode_id=episode["episode_id"],
        scene=scene.stem,
        executor=args.executor,
        termination="error",
        trajectory=[],
        decisions=[],
    )
    sim = agent = None
    try:
        config = simulation_config(args, scene, endpoint)
        sim = SimWrapper(config)
        instruction = episode["instruction"]["instruction_text"]
        goals = [goal["position"] for goal in episode["goals"]]
        if not goals:
            raise ValueError("Episode has no navigation goals")
        agent = GroundingVLNAgent(
            sim,
            config,
            instruction,
            initial_position=np.asarray(episode["start_position"]),
            initial_rotation=np.asarray(episode["start_rotation"]),
            inference_url=url,
            instruction_decomposition=episode["_decomposition"],
            model_name_or_path=args.model_name,
            max_new_tokens=2048,
        )
        start = observe(sim.sim, goals)
        result.update(
            instruction=instruction,
            threshold_m=3.0,
            shortest_m=float(episode.get("info", {}).get("geodesic_distance", start["distance_m"])),
            reference_path=episode.get("reference_path"),
            trajectory=[start],
        )
        budget = NavigationStepBudget(args.max_steps)
        while not budget.exhausted:
            action = agent.step(budget.total_env_steps)
            budget.record(backtrack=agent.last_step_was_backtrack)
            state = observe(sim.sim, goals)
            state.update(
                action=action.type,
                forward_m=float(action.r),
                turn_rad=float(action.theta),
                backtrack=agent.last_step_was_backtrack,
            )
            result["trajectory"].append(state)
            if agent.error:
                raise RuntimeError(getattr(agent, "error_reason", None) or "Agent failure")
            if agent.second_stop:
                result["termination"] = "stop" if action.type == "stop" else "interrupted"
                break
        else:
            result["termination"] = "max_steps"
        result.update(budget.to_metrics())
        result["planner"] = agent.get_path_planner_summary()
        if args.executor == "rtabmap":
            result["odometry"] = agent.get_estimated_geometry_summary()
        result["metrics"] = score(result)
    except Exception as exc:
        logging.error("Episode %s failed\n%s", index, traceback.format_exc())
        result.update(termination="error", error=str(exc))
    finally:
        if agent is not None:
            for response in agent.vlm_responses:
                keys = (
                    "step",
                    "source",
                    "prediction_text",
                    "prediction_json",
                    "executed_action",
                    "planning_status",
                    "parse_error",
                    "decomposed_subtasks_prompt_block",
                    "decision_id",
                )
                if isinstance(response, dict) and response.get("prediction_text"):
                    result["decisions"].append({k: response[k] for k in keys if k in response})
            agent.close()
        if sim is not None:
            sim.close()
    return result
