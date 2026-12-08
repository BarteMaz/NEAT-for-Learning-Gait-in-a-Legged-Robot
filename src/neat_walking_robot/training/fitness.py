from dataclasses import dataclass
from enum import Enum
import numpy as np

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics


@dataclass(frozen=True, kw_only=True)
class FitnessParams:
    time_weight: float
    height_low: float= 0.13
    height_high: float= 0.25
    def __post_init__(self):
        if self.time_weight < 0:
            raise ValueError("Time weight must be greater or equal 0")
        if not (0.0 <= self.height_low < self.height_high):
            raise ValueError("Height parameters must satisfy 0 <= height_low < height_high")

def distance(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.max_distance

def toes_total_path(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.toes_path_length

def episode_time(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    return metrics.duration

def distance_and_time(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    return metrics.max_distance + metrics.duration

def distance_x_survival(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    return metrics.max_distance * metrics.duration / metrics.episode_length

def distance_plus_time(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    return metrics.max_distance +  fitness_params.time_weight * metrics.duration

def distance_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    height_sum = 0.0
    low = fitness_params.height_low
    high = fitness_params.height_high
    for height, contact in zip(metrics.body_height_list, metrics.body_contact_detection_list):
        height_sum += np.clip((height - low) / (high - low), 0.0, 1.0) * (not contact)
    height_factor = height_sum / metrics.number_of_steps
    return metrics.max_distance * height_factor

def velocity_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    velocity_sum = 0.0
    low = fitness_params.height_low
    high = fitness_params.height_high
    for velocity, height, contact in zip(metrics.forward_velocity_list, metrics.body_height_list,
                                         metrics.body_contact_detection_list, strict=True):
        velocity_sum += velocity * np.clip((height - low) / (high - low), 0.0, 1.0) * (not contact)
    return velocity_sum / metrics.number_of_steps

def radial_velocity_x_height(metrics: EpisodeMetrics, fitness_params: FitnessParams)-> float:
    velocity_sum = 0.0
    low = fitness_params.height_low
    high = fitness_params.height_high
    for velocity, height, contact in zip(metrics.radial_velocity_list, metrics.body_height_list,
                                         metrics.body_contact_detection_list, strict=True):
        velocity_sum += velocity * np.clip((height - low) / (high - low), 0.0, 1.0) * (not contact)
    return velocity_sum / metrics.number_of_steps

class FitnessFunction(Enum):
    DISTANCE = "distance"
    TOES_PATH = "toes_path"
    TIME = "time"
    DISTANCE_AND_TIME = "distance_and_time"
    F1 = "distance_x_survival"
    F2 = "distance_plus_time"
    DH = "distance_x_height"
    VH = "velocity_x_height"
    VR = "radial_velocity_x_height"


FITNESS = {
    FitnessFunction.DISTANCE: distance,
    FitnessFunction.TOES_PATH: toes_total_path,
    FitnessFunction.TIME: episode_time,
    FitnessFunction.DISTANCE_AND_TIME: distance_and_time,
    FitnessFunction.F1: distance_x_survival,
    FitnessFunction.F2: distance_plus_time,
    FitnessFunction.DH: distance_x_height,
    FitnessFunction.VH: velocity_x_height,
    FitnessFunction.VR: radial_velocity_x_height,
}

