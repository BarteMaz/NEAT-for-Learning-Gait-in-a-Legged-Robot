from dataclasses import dataclass
from enum import Enum

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics


@dataclass(frozen=True, kw_only=True)
class FitnessParams:
    time_weight: float
    def __post_init__(self):
        if self.time_weight < 0:
            raise ValueError("Time weight must be greater or equal 0")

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

class FitnessFunction(Enum):
    DISTANCE = "distance"
    TOES_PATH = "toes_path"
    TIME = "time"
    DISTANCE_AND_TIME = "distance_and_time"
    F1 = "distance_x_survival"
    F2 = "distance_plus_time"

FITNESS = {
    FitnessFunction.DISTANCE: distance,
    FitnessFunction.TOES_PATH: toes_total_path,
    FitnessFunction.TIME: episode_time,
    FitnessFunction.DISTANCE_AND_TIME: distance_and_time,
    FitnessFunction.F1: distance_x_survival,
    FitnessFunction.F2: distance_plus_time
}

