"""Tests for the training configuration (training/config.py): loading from YAML, episode length,
arena size.

Contract (agreed 2026-11-28; default_training_config removed, configs/train_config.yaml is the default):
- load_training_config(path, seed) builds TrainingConfig from a YAML file with the sections
  simulation, environment, gait_scale, robot, episode, fitness (and whatever else the file in
  configs/ carries); an unknown or missing section, an unknown key and an invalid enum value fail
  with an error instead of being ignored,
- simulation: dt = 1 / physics_frequency, gravity as a tuple,
- calculate_stride_params(h, v, g) returns (stride_duration, stride_length) from dynamic similarity
  (Alexander 1976): stride_length = 2.3 * h * Fr**0.3, Fr = v**2 / (g * h), stride_duration = stride_length / v,
- episode = n_cycles strides; square arena with the start in its centre; start -> inner face of
  every wall = arena_margin * (distance of n_cycles strides); g comes from the loaded gravity,
- environment: the params class follows from the type (get_environment_data_type),
- robot: a base spec by name plus overrides (lists become tuples),
- configs/train_config.yaml holds the agreed values: h = 0.312 m, v = 0.5 m/s, 100 cycles, margin 3,
  240 Hz physics, k = 4, flat arena, A1 without overrides, fitness `distance`.
Expected values: stride 0.3385 m, 0.6769 s; episode 67.69 s; start -> wall 101.54 m; side 203.08 m.
"""

from pathlib import Path

import pybullet as p
import pytest
import yaml

from neat_walking_robot.environments import BaseEnvironmentData, EnvironmentType, create_environment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import config as cfg
from neat_walking_robot.training.fitness import FitnessFunction

G = 9.81
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = REPO_ROOT / "configs" / "train_config.yaml"


def default_raw() -> dict:
    with open(DEFAULT_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def default():
    return cfg.load_training_config(DEFAULT_YAML, seed=0)


@pytest.fixture
def load_modified(tmp_path):
    """Loads the default YAML after `change(raw)` has edited its dictionary."""
    def factory(change):
        raw = default_raw()
        change(raw)
        path = tmp_path / "modified.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return cfg.load_training_config(path, seed=0)
    return factory


# --- stride formula ------------------------------------------------------------

def test_stride_params_for_a1_at_half_a_metre_per_second():
    duration, length = cfg.calculate_stride_params(0.312, 0.5, G)
    assert length == pytest.approx(0.3385, abs=5e-4)
    assert duration == pytest.approx(0.6769, abs=5e-4)


@pytest.mark.parametrize("h, v", [(0.312, 0.25), (0.312, 1.0), (0.5, 0.5), (0.2, 0.8)])
def test_stride_params_follow_dynamic_similarity(h, v):
    """Independent check of the formula: relative stride length = 2.3 * Froude**0.3, and T * v = lambda."""
    duration, length = cfg.calculate_stride_params(h, v, G)
    froude = v ** 2 / (G * h)
    assert length / h == pytest.approx(2.3 * froude ** 0.3, rel=1e-12)
    assert duration * v == pytest.approx(length, rel=1e-12)


def test_faster_gait_has_longer_and_quicker_strides():
    slow_t, slow_l = cfg.calculate_stride_params(0.312, 0.25, G)
    fast_t, fast_l = cfg.calculate_stride_params(0.312, 1.0, G)
    assert fast_l > slow_l and fast_t < slow_t


# --- the default file ------------------------------------------------------------

def test_default_file_holds_the_agreed_values():
    raw = default_raw()
    assert raw["gait_scale"] == {"hip_height": 0.312, "target_speed": 0.5, "n_cycles": 100, "arena_margin": 3.0}
    assert raw["simulation"]["physics_frequency"] == 240
    assert raw["episode"]["k"] == 4
    assert raw["environment"]["type"] == EnvironmentType.FLAT.value
    assert raw["robot"]["spec"] == "a1" and not raw["robot"].get("overrides")
    assert raw["fitness"]["function"] == FitnessFunction.DISTANCE.value


def test_default_config_builds_the_agreed_training(default):
    assert default.simulation_data.dt == pytest.approx(1 / 240)
    assert default.simulation_data.gravity == (0.0, 0.0, -9.81)
    assert default.env_type == EnvironmentType.FLAT
    assert type(default.env_data) is BaseEnvironmentData
    assert default.robot_spec == A1_ROBOT_SPEC
    assert default.episode_params.k == 4
    assert default.fitness_function == FitnessFunction.DISTANCE
    assert default.seed == 0


def test_episode_holds_n_cycles(default):
    duration, _ = cfg.calculate_stride_params(0.312, 0.5, -default.simulation_data.gravity[2])
    assert default.episode_params.episode_time == pytest.approx(100 * duration)
    assert default.episode_params.episode_time == pytest.approx(67.69, abs=0.01)


def test_arena_is_square_with_the_start_in_the_centre(default):
    env = default.env_data
    assert env.track_length == pytest.approx(env.track_width)
    assert -(env.track_length / 2 - env.start_distance) == pytest.approx(0.0, abs=1e-9)


def test_start_to_wall_is_margin_times_the_distance_of_n_cycles(default):
    _, length = cfg.calculate_stride_params(0.312, 0.5, -default.simulation_data.gravity[2])
    half = default.env_data.track_length / 2
    assert half == pytest.approx(3.0 * 100 * length)
    assert half == pytest.approx(101.54, abs=0.01)


def test_built_arena_puts_the_robot_in_the_centre_and_every_wall_at_the_margin(client, default):
    """Built for real: the robot stands at (0, 0) and the inner face of each wall is 101.54 m away."""
    prepare_simulation(default.simulation_data, client)
    env = create_environment(default.env_type, default.env_data, client, default.seed)
    robot = Robot(default.robot_spec, env.get_starting_pos(), client)
    x, y = robot.start_base_position[0:2]
    assert abs(x) < 0.05 and abs(y) < 0.05
    assert robot.get_toes_contact_points() == dict.fromkeys(A1_ROBOT_SPEC.toes_links_names, 1)

    half = default.env_data.track_length / 2
    faces = {
        "front": p.getAABB(env.wall_front, physicsClientId=client)[0][0],
        "back": -p.getAABB(env.wall_back, physicsClientId=client)[1][0],
        "left": -p.getAABB(env.wall_left, physicsClientId=client)[1][1],
        "right": p.getAABB(env.wall_right, physicsClientId=client)[0][1],
    }
    for name, distance in faces.items():
        assert distance == pytest.approx(half, abs=0.01), name


# --- values from the file reach the config ------------------------------------------

def test_gravity_comes_from_the_file(load_modified):
    """The arena and the episode use the same g as the physics: with g = 9.0 m/s^2 in the file
    the episode and the arena change accordingly (a hard-coded 9.81 would not notice)."""
    def change(raw):
        raw["simulation"]["gravity"] = [0.0, 0.0, -9.0]
    config = load_modified(change)
    duration, length = cfg.calculate_stride_params(0.312, 0.5, 9.0)
    assert config.simulation_data.gravity == (0.0, 0.0, -9.0)
    assert config.episode_params.episode_time == pytest.approx(100 * duration)
    assert config.env_data.track_length / 2 == pytest.approx(3.0 * 100 * length)


def test_physics_frequency_and_solver_iterations(load_modified):
    def change(raw):
        raw["simulation"]["physics_frequency"] = 480
        raw["simulation"]["num_solver_iterations"] = 80
        raw["episode"]["k"] = 8
    config = load_modified(change)
    assert config.simulation_data.dt == pytest.approx(1 / 480)
    assert config.simulation_data.num_solver_iterations == 80
    assert config.episode_params.k == 8


def test_gait_scale_sets_episode_and_arena(load_modified):
    def change(raw):
        raw["gait_scale"].update(hip_height=0.3, target_speed=1.0, n_cycles=10, arena_margin=2.0)
    config = load_modified(change)
    duration, length = cfg.calculate_stride_params(0.3, 1.0, 9.81)
    assert config.episode_params.episode_time == pytest.approx(10 * duration)
    assert config.env_data.track_length / 2 == pytest.approx(2.0 * 10 * length)
    assert config.env_data.start_distance == pytest.approx(2.0 * 10 * length)


def test_environment_fields_come_from_the_file(load_modified):
    def change(raw):
        raw["environment"].update(friction=0.7, wall_height=2.0)
    config = load_modified(change)
    assert config.env_data.friction == pytest.approx(0.7)
    assert config.env_data.wall_height == pytest.approx(2.0)


def test_robot_overrides_are_applied_on_the_named_spec(load_modified):
    """The fixed-base experiment as a file: overrides change only the named fields."""
    def change(raw):
        raw["robot"]["overrides"] = {"use_fixed_base": True, "start_height": 1.0}
        raw["fitness"]["function"] = "toes_path"
    config = load_modified(change)
    assert config.robot_spec.use_fixed_base is True
    assert config.robot_spec.start_height == pytest.approx(1.0)
    assert config.robot_spec.rest_position == A1_ROBOT_SPEC.rest_position
    assert config.fitness_function == FitnessFunction.TOES_PATH


def test_list_overrides_become_tuples(load_modified):
    """YAML has no tuples, RobotSpec keeps sequences as tuples (frozen, comparable)."""
    def change(raw):
        raw["robot"]["overrides"] = {"toes_links_names": ["FR_toe", "FL_toe", "RR_toe", "RL_toe"]}
    config = load_modified(change)
    assert config.robot_spec.toes_links_names == ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
    assert config.robot_spec == A1_ROBOT_SPEC


def test_fitness_params_come_from_the_file(load_modified):
    def change(raw):
        raw["fitness"]["params"] = {"goal_bonus": 0.5, "penalty": 3.0}
    config = load_modified(change)
    assert (config.fitness_params.goal_bonus, config.fitness_params.penalty) == (0.5, 3.0)


# --- errors instead of silent mistakes ---------------------------------------------

@pytest.mark.parametrize("section", ["simulation", "environment", "gait_scale", "robot", "episode", "fitness"])
def test_unknown_key_in_a_section_fails(load_modified, section):
    """A typo such as `fricton` must not be ignored (the default value would be used silently)."""
    def change(raw):
        raw[section]["a_misspelled_key"] = 1
    with pytest.raises((ValueError, TypeError)):
        load_modified(change)


def test_unknown_section_fails(load_modified):
    def change(raw):
        raw["enviroment"] = {}
    with pytest.raises(ValueError):
        load_modified(change)


@pytest.mark.parametrize("section", ["simulation", "environment", "gait_scale", "robot", "episode", "fitness"])
def test_missing_section_fails(load_modified, section):
    def change(raw):
        del raw[section]
    with pytest.raises((ValueError, KeyError)):
        load_modified(change)


@pytest.mark.parametrize("where, value", [("environment", "maze_environment"), ("fitness", "speed")])
def test_invalid_enum_value_fails(load_modified, where, value):
    def change(raw):
        raw[where]["type" if where == "environment" else "function"] = value
    with pytest.raises(ValueError):
        load_modified(change)


def test_unknown_robot_spec_fails(load_modified):
    def change(raw):
        raw["robot"]["spec"] = "go1"
    with pytest.raises((KeyError, ValueError)):
        load_modified(change)


def test_invalid_value_is_still_rejected_by_the_dataclass(load_modified):
    """Validation in __post_init__ still runs for values read from a file."""
    def change(raw):
        raw["environment"]["friction"] = -1.0
    with pytest.raises(ValueError):
        load_modified(change)
