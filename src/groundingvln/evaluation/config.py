"""Resolve executor options without coupling policy inputs to benchmark labels."""

import math
from pathlib import Path

import yaml


def profile(executor, path=None):
    if path is None:
        path = Path(__file__).parents[1] / "configs" / "executors" / f"{executor}.yaml"
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if values["executor"] != executor:
        raise ValueError("The executor and profile do not match")
    return values


def simulation_config(args, scene, endpoint):
    opts = args.profile
    rgbd = args.executor == "rtabmap"
    sensor = dict(
        pitch=-30.0,
        fov=120.0,
        height=1.2,
        res_factor=2,
        resolution_width=960,
        resolution_height=540,
    )
    focal = sensor["resolution_width"] / (2 * math.tan(math.radians(sensor["fov"] / 2)))
    depth = float(opts["max_depth_m"])
    if not 0.5 < depth < math.inf:
        raise ValueError("max_depth_m must be finite and above the minimum depth")
    cfg = dict(
        scene_id=scene.stem,
        scene_path=str(scene),
        allow_slide=True,
        map={},
        agent_radius=0.04,
        agent_height=0.6,
        use_goal_image_agent=False,
        agent={"radius": 0.04, "height": 0.6},
        navmesh={"recompute": False},
        panorama_front_fov=120.0,
        panorama_side_fov=75.0,
        panorama_yaw_step_deg=90.0,
        sensor_cfg=sensor,
        camera=dict(
            min_depth=0.5,
            max_depth=depth,
            fx=focal,
            fy=focal,
            fov=sensor["fov"],
            width=960,
            height=540,
        ),
        seed=args.seed,
        qwen35_nav_sft_path_planner="mapper" if rgbd else "habitat_spf",
        qwen35_nav_sft_estimated_geometry=rgbd,
        qwen35_nav_sft_cot_grounding=True,
        qwen35_nav_sft_decompose_instruction=not args.no_decompose,
        qwen35_nav_sft_max_decision_move_distance=3.5,
    )
    if rgbd:
        if not endpoint:
            raise ValueError("RTAB-Map requires an odometry endpoint")
        cfg.update(
            qwen35_slam_backend="rtabmap_rgbd",
            qwen35_depth_min_m=0.05,
            qwen35_depth_max_m=depth,
            qwen35_rtabmap_endpoint=endpoint,
            qwen35_rtabmap_visual_sample_step_m=opts["visual_sample_m"],
            qwen35_slam_max_visual_turn_deg=opts["visual_turn_deg"],
            qwen35_slam_control_step_m=opts["control_step_m"],
            qwen35_rtabmap_reg_strategy=opts["registration"],
            qwen35_rtabmap_min_inliers=opts["min_inliers"],
            qwen35_rtabmap_max_features=opts["max_features"],
            qwen35_rtabmap_max_local_map_size=opts["max_local_map_size"],
        )
    else:
        cfg.update(
            qwen35_habitat_spf_goal_radius_m=opts["goal_radius_m"],
            qwen35_habitat_spf_aggregate_actions=opts["aggregate_actions"] and not args.primitive,
            qwen35_habitat_spf_max_forward_m=opts["max_forward_m"],
            qwen35_habitat_spf_max_turn_deg=opts["max_turn_deg"],
        )
    return cfg
