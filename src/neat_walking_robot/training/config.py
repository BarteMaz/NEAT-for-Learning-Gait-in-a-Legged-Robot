import json
import pickle
from dataclasses import MISSING, asdict, dataclass, fields, replace
from enum import Enum
from pathlib import Path

import numpy as np
import yaml

from neat_walking_robot.environments import (
    BaseEnvironmentData,
    EnvironmentType,
    get_environment_data_type,
)
from neat_walking_robot.robot import A1_ROBOT_SPEC, RobotSpec
from neat_walking_robot.simulation import SimulationData
from neat_walking_robot.training.episode import EpisodeParams
from neat_walking_robot.training.episode_mechanics.clock import ClockParams, ClockSignal
from neat_walking_robot.training.episode_mechanics.goals import GoalParams, GoalTracker
from neat_walking_robot.training.episode_mechanics.kick import KickParams
from neat_walking_robot.training.episode_mechanics.leg_module import LegModuleParams
from neat_walking_robot.training.episode_mechanics.low_trunk import LowTrunkParams
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
)
from neat_walking_robot.training.fitness import (
    GOAL_FITNESS,
    FitnessFunction,
    FitnessParams,
)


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
SECTIONS = {"simulation", "environment", "robot", "episode", "fitness"}


def _check_keys(name: str, section: dict, allowed: set[str]) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in '{name}': {sorted(unknown)}; allowed: {sorted(allowed)}")


def _check_required(name: str, section: dict, required: set[str]) -> None:
    missing = required - set(section)
    if missing:
        raise ValueError(f"Missing keys in '{name}': {sorted(missing)}")


def _lists_to_tuples(section: dict) -> dict:
    return {key: tuple(value) if isinstance(value, list) else value for key, value in section.items()}


def _required_fields(data_type) -> set[str]:
    """Fields of a dataclass without a default value."""
    return {f.name for f in fields(data_type) if f.default is MISSING and f.default_factory is MISSING}


def _load_environment(section: dict) -> tuple[EnvironmentType, BaseEnvironmentData]:
    """Environment type and its parameters, all given directly in the file.

    Keys of other environment types are ignored (e.g. terrain keys left in the file of a flat run);
    a key that belongs to no environment type is a typo and fails; every field of the chosen type
    without a default value must be present.
    """
    env = _lists_to_tuples(section)
    _check_required("environment", env, {"type"})
    env_type = EnvironmentType(env.pop("type"))
    data_type = get_environment_data_type(env_type)

    own_fields = {f.name for f in fields(data_type)}
    any_type_fields = set().union(*({f.name for f in fields(get_environment_data_type(t))} for t in EnvironmentType))
    _check_keys("environment", env, any_type_fields)
    _check_required(f"environment ({env_type.value})", env, _required_fields(data_type))

    env_data = data_type(**{key: value for key, value in env.items() if key in own_fields})
    return env_type, env_data

def _load_goal(episode: dict, env_data: BaseEnvironmentData, action_time: float) -> GoalParams | None:
    """Goal task from 'episode.goal'; None when the key is absent (task switched off).

    The section must be a mapping with the fields of GoalParams (a typo or a missing required field
    fails naming it). A GoalTracker is built once here, so a goal distance too large for the arena or
    a start outside the area allowed for goals fails before the run starts, not in the first episode
    of every worker.
    """
    if "goal" not in episode:
        return None
    section = episode["goal"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.goal' must be a mapping of goal parameters, got {section!r}")
    _check_keys("episode.goal", section, {f.name for f in fields(GoalParams)})
    _check_required("episode.goal", section, _required_fields(GoalParams))
    goal_params = GoalParams(**section)
    tracker = GoalTracker(goal_params, (env_data.track_length, env_data.track_width), action_time)
    tracker.reset(env_data.start_pos, 0.0, seed=0)
    return goal_params


def _load_clock(episode: dict) -> ClockParams | None:
    """Clock inputs from 'episode.clock'; None when the key is absent (no clock inputs).

    The section must be a mapping with `signal` (a ClockSignal value) and `frequency` [Hz].
    """
    if "clock" not in episode:
        return None
    section = episode["clock"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.clock' must be a mapping of clock parameters, got {section!r}")
    _check_keys("episode.clock", section, {f.name for f in fields(ClockParams)})
    _check_required("episode.clock", section, _required_fields(ClockParams))
    return ClockParams(signal=ClockSignal(section["signal"]), frequency=float(section["frequency"]))


def _load_kick(episode: dict) -> KickParams | None:
    """Random kick at the start from 'episode.kick' (duration [s], velocity [fraction of the maximum]);
    None when the key is absent."""
    if "kick" not in episode:
        return None
    section = episode["kick"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.kick' must be a mapping of kick parameters, got {section!r}")
    _check_keys("episode.kick", section, {f.name for f in fields(KickParams)})
    _check_required("episode.kick", section, _required_fields(KickParams))
    return KickParams(duration=float(section["duration"]), velocity=float(section["velocity"]))


def _load_symmetry(episode: dict) -> SymmetryParams | None:
    """Symmetry imposed by the controller from 'episode.symmetry' (pattern: a SymmetryPattern value); None
    when the key is absent."""
    if "symmetry" not in episode:
        return None
    section = episode["symmetry"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.symmetry' must be a mapping of symmetry parameters, got {section!r}")
    _check_keys("episode.symmetry", section, {f.name for f in fields(SymmetryParams)})
    _check_required("episode.symmetry", section, _required_fields(SymmetryParams))
    return SymmetryParams(pattern=SymmetryPattern(section["pattern"]))


def _load_low_trunk(episode: dict) -> LowTrunkParams | None:
    """End of the episode when the trunk stays low, from 'episode.low_trunk' (fraction of the standing height,
    time [s]); None when the key is absent."""
    if "low_trunk" not in episode:
        return None
    section = episode["low_trunk"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.low_trunk' must be a mapping of low trunk parameters, got {section!r}")
    _check_keys("episode.low_trunk", section, {f.name for f in fields(LowTrunkParams)})
    _check_required("episode.low_trunk", section, _required_fields(LowTrunkParams))
    return LowTrunkParams(fraction=float(section["fraction"]), time=float(section["time"]))


def _load_leg_module(episode: dict) -> LegModuleParams | None:
    """One network called once per leg, from 'episode.leg_module' (pattern: a SymmetryPattern value); None when the
    key is absent. It needs the clock (the phases of the legs) and replaces 'episode.symmetry'."""
    if "leg_module" not in episode:
        return None
    section = episode["leg_module"]
    if not isinstance(section, dict):
        raise TypeError(f"'episode.leg_module' must be a mapping of leg module parameters, got {section!r}")
    _check_keys("episode.leg_module", section, {f.name for f in fields(LegModuleParams)})
    _check_required("episode.leg_module", section, _required_fields(LegModuleParams))
    if "clock" not in episode:
        raise ValueError("'episode.leg_module' needs 'episode.clock': the phases of the legs are fractions of its period")
    if ClockSignal(episode["clock"]["signal"]) is not ClockSignal.SIN_COS:
        raise ValueError("'episode.leg_module' needs the clock signal sin_cos: only it can be shifted in phase")
    if "symmetry" in episode:
        raise ValueError("'episode.leg_module' and 'episode.symmetry' exclude each other")
    return LegModuleParams(pattern=SymmetryPattern(section["pattern"]))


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

    # environment: the parameter class follows from the environment type
    env_type, env_data = _load_environment(raw["environment"])

    # robot: base spec by name plus experiment overrides
    robot = raw["robot"]
    _check_keys("robot", robot, {"spec", "overrides"})
    robot_spec = replace(ROBOT_SPECS[robot["spec"]], **_lists_to_tuples(robot.get("overrides") or {}))

    episode = raw["episode"]
    _check_keys("episode", episode, {"episode_time", "k", "end_on_body_contact", "goal", "clock", "kick", "symmetry",
                                       "low_trunk", "leg_module"})
    _check_required("episode", episode, {"episode_time", "k"})
    # optional; a quoted "false" would be a non-empty string, i.e. true, so only a YAML bool is accepted
    if "end_on_body_contact" in episode and not isinstance(episode["end_on_body_contact"], bool):
        raise ValueError(f"'episode.end_on_body_contact' must be true or false, got {episode['end_on_body_contact']!r}")

    # optional goal task: absent = switched off; checked against the arena before the run starts
    goal_params = _load_goal(episode, env_data, episode["k"] * simulation_data.dt)
    # optional clock inputs: absent = switched off
    clock_params = _load_clock(episode)
    # optional kick at the start and symmetry of the controller (2026-12-18): absent = switched off
    kick_params = _load_kick(episode)
    symmetry_params = _load_symmetry(episode)
    # optional end on a low trunk and one network per leg (2026-12-27): absent = switched off
    low_trunk_params = _load_low_trunk(episode)
    leg_module_params = _load_leg_module(episode)
    sections = ("goal", "clock", "kick", "symmetry", "low_trunk", "leg_module")
    episode_params = EpisodeParams(**{key: value for key, value in episode.items() if key not in sections},
                                   goal=goal_params, clock=clock_params, kick=kick_params, symmetry=symmetry_params,
                                   low_trunk=low_trunk_params, leg_module=leg_module_params)
    # the policy must get some actions after the kick, otherwise posture_x_height divides by zero
    if kick_params is not None and kick_params.duration >= episode_params.episode_time:
        raise ValueError(f"episode.kick.duration ({kick_params.duration} s) must be shorter than episode_time")
    # symmetry needs the clock and a whole number of actions per clock period: checked before the run starts
    if symmetry_params is not None:
        SymmetryExpander(symmetry_params, clock_params, episode_params.k * simulation_data.dt)

    fitness = raw["fitness"]
    _check_keys("fitness", fitness, {"function", "params"})
    fitness_function = FitnessFunction(fitness["function"])
    # a goal-based fitness without the goal task scores 0 for every genome: evolution without a signal
    if fitness_function in GOAL_FITNESS and episode_params.goal is None:
        raise ValueError(f"Fitness function '{fitness_function.value}' needs the goal task: add 'episode.goal'")

    return TrainingConfig(
        simulation_data=simulation_data,
        env_type=env_type,
        env_data=env_data,
        robot_spec=robot_spec,
        episode_params=episode_params,
        fitness_params=FitnessParams(**fitness["params"]),
        fitness_function=fitness_function,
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
    neat_conf_path = run_dir / Path(training_config.neat_config_path).name
    return training_config, winner, neat_conf_path
