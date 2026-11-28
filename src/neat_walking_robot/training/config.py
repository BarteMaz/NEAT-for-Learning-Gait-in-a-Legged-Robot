import json
import pickle
import neat
import numpy as np
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path

import yaml

from neat_walking_robot.environments import (
    BaseEnvironmentData,
    EnvironmentType,
    get_environment_data_type
)
from neat_walking_robot.robot import A1_ROBOT_SPEC, RobotSpec
from neat_walking_robot.simulation import SimulationData
from neat_walking_robot.training.episode import EpisodeParams
from neat_walking_robot.training.fitness import FitnessParams, FitnessFunction


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    simulation_data: SimulationData
    env_type: EnvironmentType
    env_data: BaseEnvironmentData
    robot_spec: RobotSpec
    episode_params: EpisodeParams
    fitness_params: FitnessParams
    fitness_function: FitnessFunction
    neat_config_path: Path
    seed: int


def calculate_stride_params(height: float, velocity: float, gravity: float) -> tuple[float, float]:
    stride_length = 2.3 * height * np.pow((np.pow(velocity, 2) / (gravity * height)), 0.3)
    stride_duration = stride_length / velocity
    return stride_duration, stride_length

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROBOT_SPECS: dict[str, RobotSpec] = {"a1": A1_ROBOT_SPEC}
SECTIONS = {"simulation", "environment", "gait_scale", "robot", "episode", "fitness"}

def _check_keys(name: str, section: dict, allowed: set[str]) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{name}': {sorted(unknown)}; allowed: {sorted(allowed)}")

def _lists_to_tuples(section: dict) -> dict:
    return {key: tuple(value) if isinstance(value, list) else value for key, value in section.items()}

def load_training_config(path: Path, seed: int) -> TrainingConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    _check_keys("top level", raw, SECTIONS)
    missing = SECTIONS - set(raw)
    if missing:
        raise ValueError(f"Missing sections: {sorted(missing)}")

    # physics
    sim = dict(raw["simulation"])
    _check_keys("simulation", sim, {"physics_frequency", "gravity", "num_solver_iterations"})
    simulation_data = SimulationData(
        dt=1.0 / sim["physics_frequency"],
        gravity=tuple(sim["gravity"]),
        num_solver_iterations=sim["num_solver_iterations"],
    )

    # episode length and arena size from the gait scale
    gait = raw["gait_scale"]
    _check_keys("gait_scale", gait, {"hip_height", "target_speed", "n_cycles", "arena_margin"})
    stride_duration, stride_length = calculate_stride_params(
        gait["hip_height"], gait["target_speed"], -simulation_data.gravity[2])
    half = gait["arena_margin"] * gait["n_cycles"] * stride_length

    # environment: the parameter class follows from the environment type
    env = _lists_to_tuples(raw["environment"])
    env_type = EnvironmentType(env.pop("type"))
    env_data = get_environment_data_type(env_type)(
        **env,
        track_length=2 * half,
        track_width=2 * half,
        start_distance=half,
        end_distance=1.0,
    )

    # robot: base spec by name plus experiment overrides
    robot = raw["robot"]
    _check_keys("robot", robot, {"spec", "overrides"})
    robot_spec = replace(ROBOT_SPECS[robot["spec"]], **_lists_to_tuples(robot.get("overrides") or {}))

    episode = raw["episode"]
    _check_keys("episode", episode, {"k"})
    episode_params = EpisodeParams(episode_time=gait["n_cycles"] * stride_duration, k=episode["k"])

    fitness = raw["fitness"]
    _check_keys("fitness", fitness, {"function", "params"})

    return TrainingConfig(
        simulation_data=simulation_data,
        env_type=env_type,
        env_data=env_data,
        robot_spec=robot_spec,
        episode_params=episode_params,
        fitness_params=FitnessParams(**fitness["params"]),
        fitness_function=FitnessFunction(fitness["function"]),
        neat_config_path=PROJECT_ROOT,
        seed=seed,
    )


def save_training_config_to_pickle(training_config: TrainingConfig, path: Path):
    file_path = path / "training_config.pkl"
    with open(file_path, 'wb') as f:
        pickle.dump(training_config, f)


def to_json(o):
    if isinstance(o, Enum):
        return o.name
    return str(o)


def save_training_config_to_json(training_config: TrainingConfig, path: Path):
    file_path = path / "training_config.json"
    data = {
        "simulation_data": asdict(training_config.simulation_data),
        "environment_type": training_config.env_type,
        "environment_data": asdict(training_config.env_data),
        "robot_specification": asdict(training_config.robot_spec),
        "episode_params": asdict(training_config.episode_params),
        "fitness_params": asdict(training_config.fitness_params),
        "fitness_function": training_config.fitness_function,
        "neat_config_path": str(training_config.neat_config_path),
        "seed": training_config.seed,
    }
    with open(file_path, 'w', encoding="utf-8") as f:
        json.dump(data, f, default=to_json, ensure_ascii=False, indent=2)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)

def load_run_config(run_dir: Path):
    training_config: TrainingConfig = load_pickle(run_dir / "training_config.pkl")
    winner = load_pickle(run_dir / "winner.pkl")
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        run_dir / Path(training_config.neat_config_path).name
    )
    return training_config, winner, neat_config
