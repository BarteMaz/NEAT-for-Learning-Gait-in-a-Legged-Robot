from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pybullet as p

from neat_walking_robot.environments import BaseEnvironment
from neat_walking_robot.robot import Robot
from neat_walking_robot.training.episode_mechanics.clock import (
    ClockParams,
    clock_observation,
)
from neat_walking_robot.training.episode_mechanics.goals import (
    GoalParams,
    create_goal_tracker,
)
from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions
from neat_walking_robot.training.episode_mechanics.leg_module import LegModuleParams
from neat_walking_robot.training.episode_mechanics.low_trunk import (
    LowTrunkDetector,
    LowTrunkParams,
)
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
)


class EndReason(Enum):
    WALL = "wall contact detected"
    FALL = "fall detected"
    TIME_LIMIT = "time limit reached"
    BODY_CONTACT = "body-ground contact detected"
    LOW_TRUNK = "trunk too low for too long"  # (2026-12-27)


@dataclass(frozen=True, kw_only=True)
class EpisodeParams:
    episode_time: float
    k: int
    goal: GoalParams | None = None
    clock: ClockParams | None = None  # None = no clock inputs (observation without the 2 clock values)
    kick: KickParams | None = None  # random actions at the start instead of the policy's (2026-12-18)
    symmetry: SymmetryParams | None = None  # the policy drives FR only, the other legs copy it (2026-12-18)
    end_on_body_contact: bool = True
    low_trunk: LowTrunkParams | None = None  # None = a low trunk does not end the episode (2026-12-27)
    leg_module: LegModuleParams | None = None  # one network called once per leg, see make_policy (2026-12-27)
    def __post_init__(self):
        if self.episode_time <= 0:
            raise ValueError("Episode time must be greater than 0")
        if self.k <= 0:
            raise ValueError("k must be greater than 0")


@dataclass(frozen=True, kw_only=True)
class EpisodeMetrics:
    max_distance: float
    toes_path_lengths: dict[str, float]
    duty_factor: dict[str, float]
    touchdowns: dict[str, int]
    end_reason: EndReason
    episode_length: float
    duration: float
    number_of_steps: int
    body_contact_detection_list: list[bool]
    body_height_list: list[float]
    forward_velocity_list: list[float]
    radial_velocity_list: list[float]
    goal_progress_list: list[float]
    goals_reached: int
    goals: list[tuple[float, float]]
    # (2026-12-18) sum over the joints of (angle - standing angle)^2 after every action [rad^2], and the
    # number of actions taken by the kick at the start (the policy's actions come after them)
    posture_error_list: list[float] = field(default_factory=list)
    kick_actions: int = 0
    # (2026-12-21) phase of every executed action with a hold at the goals: WALKING, HOLD_INSIDE or HOLD_OUTSIDE
    # (episode_mechanics/goals.py); all WALKING without a hold
    hold_phase_list: list[int] = field(default_factory=list)

    def __str__(self) -> str:
        if len(self.body_contact_detection_list) > 0:
            contact_rate = sum(self.body_contact_detection_list) / len(self.body_contact_detection_list)
        else:
            contact_rate = float("nan")

        if len(self.body_height_list) > 0:
            mean_height = float(np.mean(self.body_height_list))
        else:
            mean_height = float("nan")

        if len(self.forward_velocity_list) > 0:
            mean_velocity = float(np.mean(self.forward_velocity_list))
        else:
            mean_velocity = float("nan")

        if len(self.radial_velocity_list) > 0:
            mean_radial_velocity = float(np.mean(self.radial_velocity_list))
        else:
            mean_radial_velocity = float("nan")

        duty_factor = ""
        for k, v in self.duty_factor.items():
            duty_factor += f"{k}: {v:.2f}; "
        touchdowns = ""
        for k, v in self.touchdowns.items():
            touchdowns += f"{k}: {v}; "
        toes_path_lengths = ""
        for k, v in self.toes_path_lengths.items():
            toes_path_lengths += f"{k}: {v:.2f}; "

        return (f"EpisodeMetrics(\n"
                f"  max_distance: {self.max_distance:.2f}\n"
                f"  toes_path_length: {toes_path_lengths}\n"
                f"  duty_factor: {duty_factor}\n"
                f"  touchdowns: {touchdowns}\n"
                f"  end_reason: {self.end_reason.name}\n"
                f"  episode_length: {self.episode_length:.2f}\n"
                f"  duration: {self.duration:.2f}\n"
                f"  number_of_steps: {self.number_of_steps}\n"
                f"  body_contact_rate: {contact_rate:.2f}\n"
                f"  mean_height: {mean_height:.2f}\n"
                f"  mean_forward_velocity: {mean_velocity:.2f}\n"
                f"  mean_radial_velocity: {mean_radial_velocity:.2f}\n"
                f")")


def run_episode(robot: Robot, env: BaseEnvironment, policy, dt: float, params: EpisodeParams, goal_seed: int = 0,
                recorder: Callable[[], None] | None = None) -> EpisodeMetrics:
    # recorder (analysis only, 2026-12-17): called after every physics step; None in training
    # PREP EPISODE VARIABLES
    action_number = round(params.episode_time / (params.k * dt))
    client_id = robot.client_id
    flag_wall_contact = False
    flag_ground_contact = False
    reason = None
    walls_id = [env.wall_back, env.wall_left, env.wall_right, env.wall_front]

    # RESET ROBOT STATE AND PREP ITS FEATURES
    robot.reset()
    start_x, start_y = robot.start_base_position[0:2]
    start_yaw = p.getEulerFromQuaternion(robot.start_base_orientation)[2]
    previous_x, previous_y = start_x, start_y
    current_x, current_y, yaw = start_x, start_y, start_yaw
    previous_distance = 0.0
    toes_links_id = robot.toes_links_id.values()

    # GOAL SETTINGS
    goal_tracker = create_goal_tracker(params.goal, (env.params.track_length, env.params.track_width), params.k * dt)
    goal_tracker.reset((start_x, start_y), start_yaw, goal_seed)
    goal_progress_list = []
    hold_phase_list = []

    # KICK AND SYMMETRY
    kick = kick_actions(params.kick, params.k * dt, len(robot.moving_joints), goal_seed)
    expander = None if params.symmetry is None else SymmetryExpander(params.symmetry, params.clock, params.k * dt)
    rest = np.array([robot.rest_position[name] for name in robot.moving_joints])
    posture_error_list = []
    standing_height = 0.0 if params.low_trunk is None else (
        robot.start_base_position[2] - env.get_ground_level(start_x, start_y))
    low_trunk = LowTrunkDetector(params.low_trunk, standing_height, params.k * dt)

    # METRICS VARIABLES
    max_distance = 0.0
    episode_duration = 0.0
    body_contact_detection_list = []
    body_height_list = []
    forward_velocity_list = []
    radial_velocity_list = []

    # TOES METRICS
    toes_position = robot.get_toes_world_position()
    stance = {}
    toes_states = {}
    touchdowns = {}
    toes_path_lengths = {}
    for toe_name, contact in robot.get_toes_contact_points().items():
        toes_path_lengths[toe_name] = 0.0

        stance[toe_name] = 0.0
        toes_states[toe_name] = {}
        toes_states[toe_name]["buffer"] = [contact]
        toes_states[toe_name]["state"] = contact
        touchdowns[toe_name] = 0
    samples = 0

    for n in range(action_number):
        holding = goal_tracker.holding  # the action is taken during a hold at a reached goal
        observation = np.concatenate([robot.get_observation(), goal_tracker.observation(current_x, current_y, yaw),
                                      clock_observation(params.clock, n * params.k * dt)])
        if n < len(kick):
            action = kick[n]
        else:
            action = policy(observation)
            if expander is not None:
                action = expander(action)
        robot.apply_action(action)

        # step simulation
        for _ in range(params.k):
            p.stepSimulation(physicsClientId=client_id)
            if recorder is not None:
                recorder()

        new_toes_position = robot.get_toes_world_position()
        for link_name, pos in new_toes_position.items():
            toes_path_lengths[link_name] += np.linalg.norm(np.array(pos) - np.array(toes_position[link_name]))
        toes_position = new_toes_position

        info = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=client_id)
        current_x, current_y, current_z = info[0]
        roll, pitch, yaw = p.getEulerFromQuaternion(info[1])

        # progress towards current goal
        progress, _ = goal_tracker.update(current_x, current_y)
        goal_progress_list.append(progress / (params.k * dt))
        hold_phase_list.append(goal_tracker.phase(holding, current_x, current_y))

        # calculate distance from starting point
        current_distance = np.sqrt((current_x - start_x) ** 2 + (current_y - start_y) ** 2)
        max_distance = max(max_distance, current_distance)

        # deviation of the joints from the standing pose
        angles = np.array([state[0] for state in robot.get_joints_state().values()])
        posture_error_list.append(float(((angles - rest) ** 2).sum()))

        # register body height in current step
        body_height_list.append(current_z - env.get_ground_level(current_x, current_y))

        # forward velocity: mean over the action (change of position, not a sample of getBaseVelocity),
        # projected on the body's heading (yaw)
        forward_velocity_list.append(
            ((current_x - previous_x) * np.cos(yaw) + (current_y - previous_y) * np.sin(yaw)) / (params.k * dt)
        )
        previous_x, previous_y = current_x, current_y

        # radial velocity: how fast the base moves away from the start during the action, in any direction
        radial_velocity_list.append((current_distance - previous_distance) / (params.k * dt))
        previous_distance = current_distance

        for toe_name, value in robot.get_toes_contact_points().items():
            stance[toe_name] += value
            # detect if toe state changed
            toes_states[toe_name]["buffer"].append(value)
            if sum(toes_states[toe_name]["buffer"]) == 0 and toes_states[toe_name]["state"] == 1:
                toes_states[toe_name]["state"] = 0
            if sum(toes_states[toe_name]["buffer"]) == 2 and toes_states[toe_name]["state"] == 0:
                toes_states[toe_name]["state"] = 1
                touchdowns[toe_name] += 1
            toes_states[toe_name]["buffer"].pop(0)
        samples += 1

        ground_contacts = p.getContactPoints(bodyA=robot.robot_id, bodyB=env.ground, physicsClientId=client_id)
        for contact_point in ground_contacts:
            if contact_point[3] not in toes_links_id:
                flag_ground_contact = True
                break

        if flag_ground_contact:
            body_contact_detection_list.append(True)
            flag_ground_contact = False
            if params.end_on_body_contact:
                reason = EndReason.BODY_CONTACT
                episode_duration = (n + 1) * params.k * dt
                break
        else:
            body_contact_detection_list.append(False)

        # check end conditions
        for wall in walls_id:
            if len(p.getContactPoints(bodyA=wall, bodyB=robot.robot_id, physicsClientId=client_id)):
                reason = EndReason.WALL
                episode_duration = (n + 1) * params.k * dt
                flag_wall_contact = True
                break

        if flag_wall_contact:
            break

        if np.abs(roll) > robot.fall_threshold or np.abs(pitch) > robot.fall_threshold:
            reason = EndReason.FALL
            episode_duration = (n + 1) * params.k * dt
            break

        if low_trunk.update(body_height_list[-1]):
            reason = EndReason.LOW_TRUNK
            episode_duration = (n + 1) * params.k * dt
            break


    if reason is None:
        reason = EndReason.TIME_LIMIT
        episode_duration = params.episode_time

    for k, v in stance.items():
        stance[k] = v / samples

    measurements = EpisodeMetrics(
        max_distance=max_distance,
        toes_path_lengths=toes_path_lengths,
        duty_factor=stance,
        touchdowns=touchdowns,
        end_reason=reason,
        episode_length=params.episode_time,
        duration=episode_duration,
        number_of_steps=action_number,
        body_contact_detection_list=body_contact_detection_list,
        body_height_list=body_height_list,
        forward_velocity_list=forward_velocity_list,
        radial_velocity_list=radial_velocity_list,
        goal_progress_list=goal_progress_list,
        goals_reached=goal_tracker.goals_reached,
        goals=goal_tracker.goals,
        posture_error_list=posture_error_list,
        kick_actions=len(kick),
        hold_phase_list=hold_phase_list,
    )

    return measurements
