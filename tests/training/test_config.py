"""Tests for the training configuration (training/config.py): episode length and arena size.

Contract (agreed 2026-11-28 with the supervisor):
- calculate_stride_params(h, v, g) returns (stride_duration, stride_length) from dynamic similarity
  (Alexander & Jayes 1983): stride_length = 2.3 * h * Fr**0.3 with Fr = v**2 / (g * h),
  stride_duration = stride_length / v,
- HIP_HEIGHT = 0.312 m (thigh axis height of A1 standing, measured in the simulation),
  TARGET_SPEED = 0.5 m/s, N_CYCLES = 100, ARENA_MARGIN = 3,
- default_training_config: episode = N_CYCLES strides; square arena with the start in its centre;
  start -> inner face of every wall = ARENA_MARGIN * (distance of N_CYCLES strides); g comes from
  SimulationData.
Expected values: stride 0.3385 m, 0.6769 s; episode 67.69 s; start -> wall 101.54 m; side 203.08 m.
"""

from pathlib import Path

import pybullet as p
import pytest

from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import SimulationData, prepare_simulation
from neat_walking_robot.training import config as cfg

G = 9.81


@pytest.fixture
def default():
    return cfg.default_training_config(Path("configs/a1.ini"), seed=0)


def test_agreed_constants():
    assert cfg.HIP_HEIGHT == pytest.approx(0.312)
    assert cfg.TARGET_SPEED == pytest.approx(0.5)
    assert cfg.N_CYCLES == 100
    assert cfg.ARENA_MARGIN == pytest.approx(3.0)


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


def test_episode_holds_n_cycles(default):
    duration, _ = cfg.calculate_stride_params(cfg.HIP_HEIGHT, cfg.TARGET_SPEED, -default.simulation_data.gravity[2])
    assert default.episode_params.episode_time == pytest.approx(cfg.N_CYCLES * duration)
    assert default.episode_params.episode_time == pytest.approx(67.69, abs=0.01)


def test_arena_is_square_with_the_start_in_the_centre(default):
    env = default.env_data
    assert env.track_length == pytest.approx(env.track_width)
    assert -(env.track_length / 2 - env.start_distance) == pytest.approx(0.0, abs=1e-9)


def test_start_to_wall_is_margin_times_the_distance_of_n_cycles(default):
    _, length = cfg.calculate_stride_params(cfg.HIP_HEIGHT, cfg.TARGET_SPEED, -default.simulation_data.gravity[2])
    half = default.env_data.track_length / 2
    assert half == pytest.approx(cfg.ARENA_MARGIN * cfg.N_CYCLES * length)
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


def test_gravity_comes_from_the_simulation_data(monkeypatch):
    """The arena and the episode use the same g as the physics: with g = 9.0 m/s^2 in SimulationData
    the episode and the arena change accordingly (a hard-coded 9.81 would not notice)."""
    monkeypatch.setattr(cfg, "SimulationData", lambda: SimulationData(gravity=(0.0, 0.0, -9.0)))
    config = cfg.default_training_config(Path("configs/a1.ini"), seed=0)
    duration, length = cfg.calculate_stride_params(cfg.HIP_HEIGHT, cfg.TARGET_SPEED, 9.0)
    assert config.episode_params.episode_time == pytest.approx(cfg.N_CYCLES * duration)
    assert config.env_data.track_length / 2 == pytest.approx(cfg.ARENA_MARGIN * cfg.N_CYCLES * length)
    assert config.episode_params.episode_time != pytest.approx(67.69, abs=0.01)
