import logging
import os

import habitat_sim
import magnum as mn
import numpy as np
import quaternion
from habitat_sim.utils.common import quat_from_angle_axis, quat_to_angle_axis


def local_to_global(position, orientation, local_point):
    """
    Transforms a local coordinate point to global coordinates based on position and quaternion orientation.

    Args:
        position (np.ndarray): The global position.
        orientation (quaternion.quaternion): The quaternion representing the rotation.
        local_point (np.ndarray): The point in local coordinates.

    Returns:
        np.ndarray: Transformed global coordinates.
    """
    rotated_point = quaternion.rotate_vectors(orientation, local_point)
    global_point = rotated_point + position
    return global_point


class PolarAction:
    def __init__(self, r, theta, type=None):
        self.theta = theta
        self.r = r
        self.type = type

    @classmethod
    def null(cls):
        return cls(0, 0, type="null")

    @classmethod
    def stop(cls):
        return cls(0, 0, type="stop")

    @classmethod
    def error(cls):
        return cls(0, 0, type="error")

    @classmethod
    def pause(cls):
        return cls(0, 0, type="pause")

    @classmethod
    def default(cls):
        return cls(0, 0, type="default")

    def is_stop(self):
        return self.type == "stop"

    def is_turn(self):
        return self.type in ["turn left", "turn right", "turn around"]

    def __repr__(self):
        return f"PolarAction(r={self.r}, theta={self.theta}, type={self.type})"


PolarAction.stop = PolarAction(0, 0, "stop")
PolarAction.null = PolarAction(0, 0, "null")


class SimWrapper:
    """
    A wrapper for Habitat-Sim that initializes agents, sensors, and manages movement and sensor observations.
    """

    def __init__(self, cfg):
        """
        Initialize the simulator with the specified configurations.

        :param cfg: Dictionary with configurations for the simulator, agents, and sensors.
        """
        self.scene_id = cfg["scene_id"]
        self.use_goal_image_agent = cfg["use_goal_image_agent"]
        self.allow_slide = cfg["allow_slide"]
        self.sensor_pitch = cfg["sensor_cfg"]["pitch"]

        self.sensor_pitch = np.deg2rad(self.sensor_pitch) if self.sensor_pitch is not None else 0.0
        self.fov = cfg["sensor_cfg"]["fov"]
        self.sensor_height = cfg["sensor_cfg"]["height"]
        camera_cfg = cfg.get("camera", {})
        self.min_depth = float(camera_cfg.get("min_depth", 0.5))
        self.max_depth = float(camera_cfg.get("max_depth", 50.0))
        self.depth_noise = None
        self.agent_radius = cfg["agent_radius"]
        self.agent_height = cfg["agent_height"]
        self.navmesh_cfg = cfg.get("navmesh", {}) or {}
        self.recompute_navmesh = bool(self.navmesh_cfg.get("recompute", False))
        self.resolution = (
            int(
                cfg["sensor_cfg"].get(
                    "resolution_height",
                    1080 // cfg["sensor_cfg"]["res_factor"],
                )
            ),
            int(
                cfg["sensor_cfg"].get(
                    "resolution_width",
                    1920 // cfg["sensor_cfg"]["res_factor"],
                )
            ),
        )

        # Simulator configuration
        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.scene_id = cfg["scene_path"]
        backend_cfg.gpu_device_id = int(cfg.get("gpu_device_id", 0))
        if "scene_config" in cfg:
            backend_cfg.scene_dataset_config_file = cfg["scene_config"]
        backend_cfg.enable_physics = True

        # Agent configuration
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.radius = self.agent_radius
        agent_cfg.height = self.agent_height
        agent_cfg.sensor_specifications = self._create_sensor_specs()

        agents = [agent_cfg]
        if self.use_goal_image_agent:
            goal_cfg = self._create_goal_agent_config(fov=cfg["goal_image_agent_fov"])
            agents.append(goal_cfg)
        self.panorama_front_fov = float(
            cfg.get("panorama_front_fov", cfg.get("panorama_sensor_fov", 90.0))
        )
        self.panorama_side_fov = float(
            cfg.get("panorama_side_fov", cfg.get("panorama_sensor_fov", 60.0))
        )
        self.panorama_yaw_step_deg = float(
            cfg.get(
                "panorama_yaw_step_deg",
                (self.panorama_front_fov + self.panorama_side_fov) / 2.0,
            )
        )
        self.panorama_sensor_fov = self.panorama_front_fov
        self.panorama_resolution = (540, 540)
        self.panorama_view_specs = [
            ("panorama_left", np.deg2rad(self.panorama_yaw_step_deg), self.panorama_side_fov),
            ("panorama_front", 0.0, self.panorama_front_fov),
            ("panorama_right", -np.deg2rad(self.panorama_yaw_step_deg), self.panorama_side_fov),
        ]
        self.panorama_agent_ids = {}
        for view_name, _, view_fov in self.panorama_view_specs:
            self.panorama_agent_ids[view_name] = len(agents)
            agents.append(self._create_panorama_agent_config(fov=view_fov))
        self.wide_initial_panorama = os.environ.get(
            "GROUNDINGVLN_WIDE_INITIAL_PANORAMA",
            "0",
        ).strip().lower() in ("1", "true", "yes", "on")
        self.review_initial_around = os.environ.get(
            "GROUNDINGVLN_REVIEW_INITIAL_AROUND",
            "0",
        ).strip().lower() in ("1", "true", "yes", "on")
        self._wide_initial_side_cameras = {}
        if self.wide_initial_panorama or self.review_initial_around:
            wide_side_fov = 105.0
            wide_side_yaw = np.deg2rad(105.0)
            for name, yaw in (("panorama_left", wide_side_yaw), ("panorama_right", -wide_side_yaw)):
                self._wide_initial_side_cameras[name] = (len(agents), yaw, wide_side_fov)
                agents.append(self._create_panorama_agent_config(fov=wide_side_fov))
        self.panorama_agent_id = self.panorama_agent_ids.get("panorama_front")

        self.sim_cfg = habitat_sim.Configuration(backend_cfg, agents)

        try:
            self.sim = habitat_sim.Simulator(self.sim_cfg)
            logging.info("Simulator initialized!")
            self._maybe_recompute_navmesh()
        except Exception as e:
            logging.error(f"Error initializing simulator: {e}")
            raise RuntimeError(f"Could not initialize simulator: {e}")

    def _maybe_recompute_navmesh(self):
        """
        Optionally rebuild the NavMesh with a custom agent cylinder.

        `pathfinder.try_step` is constrained by the NavMesh, so changing only
        AgentConfiguration.radius/height is not enough when we want a smaller
        collision envelope for reference-path replay.
        """
        if not self.recompute_navmesh:
            return

        settings_cls = getattr(habitat_sim, "NavMeshSettings", None)
        if settings_cls is None:
            logging.warning(
                "NavMesh recompute requested, but habitat_sim.NavMeshSettings is unavailable."
            )
            return

        settings = settings_cls()
        if hasattr(settings, "set_defaults"):
            settings.set_defaults()

        navmesh_values = {
            "agent_radius": self.navmesh_cfg.get("agent_radius", self.agent_radius),
            "agent_height": self.navmesh_cfg.get("agent_height", self.agent_height),
            "agent_max_climb": self.navmesh_cfg.get("agent_max_climb"),
            "agent_max_slope": self.navmesh_cfg.get("agent_max_slope"),
            "cell_size": self.navmesh_cfg.get("cell_size"),
            "cell_height": self.navmesh_cfg.get("cell_height"),
            "filter_low_hanging_obstacles": self.navmesh_cfg.get("filter_low_hanging_obstacles"),
            "filter_ledge_spans": self.navmesh_cfg.get("filter_ledge_spans"),
            "filter_walkable_low_height_spans": self.navmesh_cfg.get(
                "filter_walkable_low_height_spans"
            ),
            "region_min_size": self.navmesh_cfg.get("region_min_size"),
            "region_merge_size": self.navmesh_cfg.get("region_merge_size"),
            "edge_max_len": self.navmesh_cfg.get("edge_max_len"),
            "edge_max_error": self.navmesh_cfg.get("edge_max_error"),
            "verts_per_poly": self.navmesh_cfg.get("verts_per_poly"),
            "detail_sample_dist": self.navmesh_cfg.get("detail_sample_dist"),
            "detail_sample_max_error": self.navmesh_cfg.get("detail_sample_max_error"),
            "include_static_objects": self.navmesh_cfg.get("include_static_objects"),
        }
        applied = {}
        for attr, value in navmesh_values.items():
            if value is None or not hasattr(settings, attr):
                continue
            if isinstance(value, bool):
                cast_value = bool(value)
            elif attr.startswith("filter_") or attr == "include_static_objects":
                cast_value = bool(value)
            elif attr in ("region_min_size", "region_merge_size", "verts_per_poly"):
                cast_value = int(value)
            else:
                cast_value = float(value)
            setattr(settings, attr, cast_value)
            applied[attr] = cast_value

        try:
            success = bool(self.sim.recompute_navmesh(self.sim.pathfinder, settings))
        except Exception:
            logging.exception("NavMesh recompute failed with settings: %s", applied)
            return

        if success:
            logging.info("Recomputed NavMesh with settings: %s", applied)
        else:
            logging.warning("NavMesh recompute returned False with settings: %s", applied)

    def _create_sensor_specs(self):
        """
        Create sensor specifications for the agent.

        :return: List of sensor specifications.
        """
        sensor_specs = []
        sensor_specs.append(self._create_rgb_sensor_spec())
        sensor_specs.append(self._create_depth_sensor_spec())
        return sensor_specs

    def _create_rgb_sensor_spec(self):
        """
        Create an RGB camera sensor specification.

        :return: RGB sensor specification.
        """
        rgb_sensor_spec = habitat_sim.CameraSensorSpec()
        rgb_sensor_spec.uuid = "color_sensor"
        rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_sensor_spec.resolution = self.resolution
        rgb_sensor_spec.hfov = self.fov
        rgb_sensor_spec.position = mn.Vector3([0, self.sensor_height, 0])
        rgb_sensor_spec.orientation = mn.Vector3([self.sensor_pitch, 0, 0])
        return rgb_sensor_spec

    def _create_depth_sensor_spec(self):
        """
        Create a depth camera sensor specification.

        :return: Depth sensor specification.
        """
        depth_sensor_spec = habitat_sim.CameraSensorSpec()
        depth_sensor_spec.uuid = "depth_sensor"
        depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_sensor_spec.resolution = self.resolution
        depth_sensor_spec.hfov = self.fov
        depth_sensor_spec.position = mn.Vector3([0, self.sensor_height, 0])
        depth_sensor_spec.orientation = mn.Vector3([self.sensor_pitch, 0, 0])
        self._apply_depth_range(depth_sensor_spec)
        return depth_sensor_spec

    def _create_panorama_agent_config(self, fov):
        """
        Create an auxiliary agent with a square RGB/depth sensor.
        The main agent sensors keep their original FOV; this agent is only used
        to capture one multi-view observation panel.
        """
        pano_cfg = habitat_sim.agent.AgentConfiguration()
        pano_cfg.radius = self.agent_radius
        pano_cfg.height = self.agent_height

        rgb_sensor_spec = habitat_sim.CameraSensorSpec()
        rgb_sensor_spec.uuid = "color_sensor"
        rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_sensor_spec.resolution = self.panorama_resolution
        rgb_sensor_spec.hfov = fov
        rgb_sensor_spec.position = mn.Vector3([0, self.sensor_height, 0])
        rgb_sensor_spec.orientation = mn.Vector3([self.sensor_pitch, 0, 0])

        depth_sensor_spec = habitat_sim.CameraSensorSpec()
        depth_sensor_spec.uuid = "depth_sensor"
        depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_sensor_spec.resolution = self.panorama_resolution
        depth_sensor_spec.hfov = fov
        depth_sensor_spec.position = mn.Vector3([0, self.sensor_height, 0])
        depth_sensor_spec.orientation = mn.Vector3([self.sensor_pitch, 0, 0])
        self._apply_depth_range(depth_sensor_spec)

        pano_cfg.sensor_specifications = [rgb_sensor_spec, depth_sensor_spec]
        return pano_cfg

    def _apply_depth_range(self, depth_sensor_spec):
        # A measurement's minimum valid distance must not clip foreground
        # geometry out of the depth render while it remains visible in RGB.
        # Keep both cameras' near planes identical to preserve occlusion.
        render_near = float(self._create_rgb_sensor_spec().near)
        for attr, value in (
            ("min_depth", self.min_depth),
            ("max_depth", self.max_depth),
            ("near", render_near),
            ("far", self.max_depth),
        ):
            try:
                setattr(depth_sensor_spec, attr, value)
            except Exception:
                pass
        depth_cfg = getattr(depth_sensor_spec, "depth_sensor", None)
        if depth_cfg is not None:
            for attr, value in (
                ("min_depth", self.min_depth),
                ("max_depth", self.max_depth),
                ("near", render_near),
                ("far", self.max_depth),
            ):
                try:
                    setattr(depth_cfg, attr, value)
                except Exception:
                    pass

    def _create_goal_agent_config(self, fov):
        """
        Create a configuration for the goal image capture agent.

        :param fov: Field of view for the goal agent.
        :return: Agent configuration for the goal agent.
        """
        goal_cfg = habitat_sim.agent.AgentConfiguration()
        goal_sensor_spec = habitat_sim.CameraSensorSpec()
        goal_sensor_spec.uuid = "goal_sensor"
        goal_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
        goal_sensor_spec.resolution = self.resolution
        goal_sensor_spec.hfov = fov
        goal_sensor_spec.orientation = mn.Vector3([0, 0, 0])
        goal_sensor_spec.position = mn.Vector3([0, 0, 0])
        goal_cfg.sensor_specifications = [goal_sensor_spec]
        return goal_cfg

    @staticmethod
    def camera_intrinsic_for_hfov(width, height, hfov_deg):
        """
        Build a pinhole intrinsic matrix for a Habitat camera sensor.

        width/height are image dimensions in pixels. Habitat sensor specs store
        horizontal FOV, so fx and fy share the same focal length here.
        """
        safe_hfov = min(float(hfov_deg), 179.0)
        f = (float(width) / 2.0) / np.tan(np.deg2rad(safe_hfov / 2.0))
        return np.array(
            [
                [f, 0, float(width) / 2.0],
                [0, f, float(height) / 2.0],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )

    def get_main_camera_intrinsic(self):
        height, width = self.resolution
        return self.camera_intrinsic_for_hfov(width, height, self.fov)

    def get_panorama_camera_intrinsic(self, view_name=None):
        height, width = self.panorama_resolution
        if view_name in ("left", "panorama_left", "right", "panorama_right"):
            fov = self.panorama_side_fov
        else:
            fov = self.panorama_front_fov
        return self.camera_intrinsic_for_hfov(width, height, fov)

    def _sensor_observations(self, agent_id=0, sensor_id="main", hfov=None):
        observation = self.sim.get_sensor_observations(agent_id)
        stream = getattr(self, "depth_noise", None)
        if stream is None or "depth_sensor" not in observation:
            return observation
        state = self.sim.get_agent(agent_id).get_state()
        rotation = state.rotation
        pose_key = (
            np.asarray(
                [
                    *state.position,
                    float(rotation.real),
                    *rotation.imag,
                ],
                dtype=np.float64,
            )
            .tobytes()
            .hex()
        )
        depth = observation["depth_sensor"]
        height, width = depth.shape[:2]
        intrinsic = self.camera_intrinsic_for_hfov(
            width,
            height,
            self.fov if hfov is None else hfov,
        )
        # Never return a raw-depth side channel to the agent/mapper.
        observation["depth_sensor"] = stream.apply(
            depth,
            float(intrinsic[0, 0]),
            sensor_id,
            pose_key,
        )
        return observation

    def step(self, action: PolarAction, include_side_views: bool = True):
        """
        Move the agent based on the specified action and magnitude.

        :param action: The action to perform.
        :return: Dictionary containing observations from front, left, right, and back perspectives.
        """
        agent = self.sim.get_agent(0)
        curr_state = agent.get_state()

        if action is PolarAction.null:
            new_agent_state = curr_state
        else:
            new_agent_state = habitat_sim.AgentState()
            new_agent_state.position = np.copy(curr_state.position)
            new_agent_state.rotation = curr_state.rotation
            self._rotate_yaw(new_agent_state, new_agent_state.rotation, action.theta)
            self._move_forward(
                new_agent_state, new_agent_state.position, new_agent_state.rotation, action.r
            )
            agent.set_state(new_agent_state)
            if getattr(self, "depth_noise", None) is not None:
                self.depth_noise.advance()

        observation = self._sensor_observations()
        observation["agent_state"] = agent.get_state()

        if not include_side_views:
            return observation

        current_state = agent.get_state()

        left_state = habitat_sim.AgentState()
        left_state.position = np.copy(current_state.position)
        left_state.rotation = current_state.rotation
        self._rotate_yaw(left_state, current_state.rotation, np.pi / 2)
        agent.set_state(left_state)
        observation["left"] = self._sensor_observations(sensor_id="legacy_left")
        observation["left"]["agent_state"] = agent.get_state()

        right_state = habitat_sim.AgentState()
        right_state.position = np.copy(current_state.position)
        right_state.rotation = current_state.rotation
        self._rotate_yaw(right_state, current_state.rotation, -np.pi / 2)
        agent.set_state(right_state)
        observation["right"] = self._sensor_observations(sensor_id="legacy_right")
        observation["right"]["agent_state"] = agent.get_state()

        back_state = habitat_sim.AgentState()
        back_state.position = np.copy(current_state.position)
        back_state.rotation = current_state.rotation
        self._rotate_yaw(back_state, current_state.rotation, np.pi)
        agent.set_state(back_state)
        observation["back"] = self._sensor_observations(sensor_id="legacy_back")
        observation["back"]["agent_state"] = agent.get_state()

        agent.set_state(current_state)

        return observation

    def _move_forward(self, agent_state, curr_position, curr_rotation, magnitude):
        """
        Move the agent_state forward by a specified magnitude.

        :param agent_state: The state of the agent to be updated.
        :param curr_position: Current position of the agent.
        :param curr_rotation: Current rotation of the agent.
        :param magnitude: Distance to move forward.
        """
        local_point = np.array([0, 0, -magnitude])
        global_point = local_to_global(curr_position, curr_rotation, local_point)
        delta = (global_point - curr_position) / 10
        new_position = np.copy(curr_position)

        for _ in range(10):
            if self.allow_slide:
                new_position = self.sim.pathfinder.try_step(new_position, new_position + delta)
            else:
                new_position = self.sim.pathfinder.try_step_no_sliding(
                    new_position, new_position + delta
                )

        agent_state.position = new_position

    def _rotate_yaw(self, agent_state, curr_rotation, magnitude):
        """
        Rotate the agent_state by a specified angle.

        :param agent_state: The state of the agent to be updated.
        :param curr_rotation: Current rotation of the agent.
        :param magnitude: Angle in radians to rotate counterclockwise.
        """
        theta, axis = quat_to_angle_axis(curr_rotation)
        if axis[1] < 0:  # Ensure consistent rotation direction
            theta = 2 * np.pi - theta
        new_theta = theta + magnitude
        agent_state.rotation = quat_from_angle_axis(new_theta, np.array([0, 1, 0]))

    def get_obs(self):
        """
        Get the current sensor observations for agent 0.
        """
        return self._sensor_observations()

    def get_panorama_observations(self, *, initial_view=False, rig_yaw_rad=0.0):
        main_agent = self.sim.get_agent(0)
        current_state = main_agent.get_state()

        observations = {}
        for view_name, yaw_offset, view_fov in self.panorama_view_specs:
            panorama_agent_id = self.panorama_agent_ids[view_name]
            alternate = self._wide_initial_side_cameras.get(view_name) if initial_view else None
            if alternate is not None:
                panorama_agent_id, yaw_offset, view_fov = alternate
            yaw_offset += rig_yaw_rad
            panorama_agent = self.sim.get_agent(panorama_agent_id)
            pano_state = habitat_sim.AgentState()
            pano_state.position = np.copy(current_state.position)
            pano_state.rotation = current_state.rotation
            self._rotate_yaw(pano_state, current_state.rotation, yaw_offset)
            panorama_agent.set_state(pano_state)

            pano_obs = self._sensor_observations(
                panorama_agent_id,
                sensor_id=view_name,
                hfov=view_fov,
            )
            pano_obs["agent_state"] = panorama_agent.get_state()
            if alternate is not None or rig_yaw_rad:
                pano_obs["panorama_calibration"] = (yaw_offset, view_fov)
            observations[view_name] = pano_obs

        return observations

    def reset(self):
        """
        Reset the simulator.
        """
        self.sim.reset()
        if getattr(self, "depth_noise", None) is not None:
            self.depth_noise.reset()

    def close(self):
        sim = getattr(self, "sim", None)
        if sim is None:
            return
        try:
            sim.close()
        except Exception:
            logging.exception("Error while closing Habitat simulator")
        finally:
            self.sim = None

    def set_initial_state(self, position, rotation=None):
        agent = self.sim.get_agent(0)
        agent_state = agent.get_state()
        agent_state.position = np.array(position)
        if rotation is not None:
            agent_state.rotation = rotation
        agent.set_state(agent_state)
        if getattr(self, "depth_noise", None) is not None:
            self.depth_noise.reset()
        logging.info(f"Initial agent position: {position}")
