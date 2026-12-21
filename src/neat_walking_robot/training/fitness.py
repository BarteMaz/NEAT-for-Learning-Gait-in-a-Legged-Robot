from dataclasses import dataclass
from enum import Enum

import numpy as np

from neat_walking_robot.training.episode import EpisodeMetrics
from neat_walking_robot.training.episode_mechanics.goals import HOLD_INSIDE, WALKING


@dataclass(frozen=True, kw_only=True)
class FitnessParams:
    goal_bonus: float = 0.0
    height_low: float= 0.13
    height_high: float= 0.25
    posture_sigma: float = 0.5  # [rad] width of the pose kernel of posture_x_height (2026-12-18)
    hold_weight: float = 1.0  # weight of the standing score during a hold in goal_hold_x_height (2026-12-21)
    def __post_init__(self):
        if self.goal_bonus < 0 or self.goal_bonus > 1:
            raise ValueError("Goal bonus must be between 0 and 1")
        if not (0.0 <= self.height_low < self.height_high):
            raise ValueError("Height parameters must satisfy 0 <= height_low < height_high")
        if self.posture_sigma <= 0:
            raise ValueError("posture_sigma must be greater than 0")
        if self.hold_weight < 0:
            raise ValueError("hold_weight must be >= 0")

def distance(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.max_distance


# TOES FITNESS FUNCTIONS
def fr_toe_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["FR_toe"]

def fl_toe_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["FL_toe"]

def rr_toe_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["RR_toe"]

def rl_toe_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["RL_toe"]

def front_toes_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["FR_toe"] + metrics.toes_path_lengths["FL_toe"]

def rear_toes_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_lengths["RR_toe"] + metrics.toes_path_lengths["RL_toe"]

def toes_total_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    total_path_length = 0.0
    for v in metrics.toes_path_lengths.values():
        total_path_length += v
    return total_path_length

# HEIGHT AND VELOCITY BASED FITNESS FUNCTIONS
def distance_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    height_sum = 0.0
    low = fitness_params.height_low
    high = fitness_params.height_high
    for height, contact in zip(metrics.body_height_list, metrics.body_contact_detection_list):
        height_sum += np.clip((height - low) / (high - low), 0.0, 1.0) * (not contact)
    height_factor = height_sum / metrics.number_of_steps
    return metrics.max_distance * height_factor

def velocity_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    velocity_sum = _posture_score(
        metrics.forward_velocity_list,
        metrics.body_height_list,
        metrics.body_contact_detection_list,
        fitness_params
    )
    return velocity_sum / metrics.number_of_steps

def radial_velocity_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    velocity_sum = _posture_score(
        metrics.radial_velocity_list,
        metrics.body_height_list,
        metrics.body_contact_detection_list,
        fitness_params
    )
    return velocity_sum / metrics.number_of_steps

def goal_progress_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    progress_sum = _posture_score(
        metrics.goal_progress_list,
        metrics.body_height_list,
        metrics.body_contact_detection_list,
        fitness_params
    )
    return progress_sum / metrics.number_of_steps + fitness_params.goal_bonus * metrics.goals_reached

def posture_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    """Standing (2026-12-18): mean over the actions after the kick of exp(-|q - q_rest|^2 / sigma^2), 1 in the
    standing pose, times the height gate; divided by the planned actions after the kick, so a fall scores less."""
    start = metrics.kick_actions
    closeness = [float(np.exp(-e / fitness_params.posture_sigma ** 2)) for e in metrics.posture_error_list[start:]]
    score = _posture_score(closeness, metrics.body_height_list[start:], metrics.body_contact_detection_list[start:],
                           fitness_params)
    return score / (metrics.number_of_steps - start)

def goal_hold_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    """Walking to the goals and standing at each of them (2026-12-21): per action, the goal progress while walking,
    hold_weight * exp(-|q - q_rest|^2 / sigma^2) while holding inside hold_radius of the reached goal, 0 while holding
    outside it; each times the height gate, averaged over the planned actions, plus goal_bonus per reached goal.
    Without a hold every action is walking and this is goal_progress_x_height."""
    sigma2 = fitness_params.posture_sigma ** 2
    per_action = []
    for phase, progress, error in zip(metrics.hold_phase_list, metrics.goal_progress_list, metrics.posture_error_list,
                                      strict=True):
        if phase == WALKING:
            per_action.append(progress)
        elif phase == HOLD_INSIDE:
            per_action.append(fitness_params.hold_weight * float(np.exp(-error / sigma2)))
        else:
            per_action.append(0.0)
    score = _posture_score(per_action, metrics.body_height_list, metrics.body_contact_detection_list, fitness_params)
    return score / metrics.number_of_steps + fitness_params.goal_bonus * metrics.goals_reached

def _posture_score(metric: list[float], height: list[float], contact: list[bool], params: FitnessParams):
    score = 0.0
    low = params.height_low
    high = params.height_high
    for s, h, c in zip(metric, height, contact, strict=True):
        score += s * np.clip((h - low) / (high - low), 0.0, 1.0) * (not c)
    return score

class FitnessFunction(Enum):
    DISTANCE = "distance"
    TOES_PATH = "toes_path"
    FR_TOE = "FR_toe_path"
    FL_TOE = "FL_toe_path"
    RR_TOE = "RR_toe_path"
    RL_TOE = "RL_toe_path"
    FRONT_TOES = "front_toes_path"
    REAR_TOES = "rear_toes_path"
    DH = "distance_x_height"
    VH = "velocity_x_height"
    VR = "radial_velocity_x_height"
    GP = "goal_progress_x_height"
    POSTURE = "posture_x_height"
    GOAL_HOLD = "goal_hold_x_height"


FITNESS = {
    FitnessFunction.DISTANCE: distance,
    FitnessFunction.TOES_PATH: toes_total_path,
    FitnessFunction.FR_TOE: fr_toe_path,
    FitnessFunction.FL_TOE: fl_toe_path,
    FitnessFunction.RR_TOE: rr_toe_path,
    FitnessFunction.RL_TOE: rl_toe_path,
    FitnessFunction.FRONT_TOES: front_toes_path,
    FitnessFunction.REAR_TOES: rear_toes_path,
    FitnessFunction.DH: distance_x_height,
    FitnessFunction.VH: velocity_x_height,
    FitnessFunction.VR: radial_velocity_x_height,
    FitnessFunction.GP: goal_progress_x_height,
    FitnessFunction.POSTURE: posture_x_height,
    FitnessFunction.GOAL_HOLD: goal_hold_x_height,
}

# fitness functions that need the goal task (episode.goal in the training config)
GOAL_FITNESS = {FitnessFunction.GP, FitnessFunction.GOAL_HOLD}

