"""Tests for the final series (2026-12-27; the supervisor's recommendations 1-7).

Contract:
- RobotSpec.control_mode "position_offset": joint angle target = rest position + action_amplitude * output (output
  clipped to [-1, 1], target clipped to the joint limits), with max_joint_effort and max_joint_velocity; outputs 0 keep
  the robot standing for the whole episode. The default "velocity" and specs pickled before the field are unchanged,
- soft_tanh(z) = tanh(0.5 z), available in every NEAT config,
- episode.low_trunk {fraction, time}: the episode ends (LOW_TRUNK) once the trunk has been below fraction * standing
  height for `time` s WITHOUT a break; absent = off,
- episode.leg_module {pattern}: a network with 13 inputs and 3 outputs called once per leg with the leg's own state and
  the clock shifted by its phase; the mirror image of a state gives the mirror image of the actions,
- the files of the series differ from tconfig_goal_clock_sc30_c.yaml only in their changes,
- control_quality: saturation, limits, reversals, spectrum and filter on signals with a known answer.
"""
import dataclasses
import math
import pickle
from pathlib import Path

import neat
import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.analysis import control_quality as cq
from neat_walking_robot.environments import BaseEnvironmentData, FlatEnvironment
from neat_walking_robot.neat_setup import load_neat_config
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import SimulationData, prepare_simulation
from neat_walking_robot.training import (
    EndReason,
    EpisodeParams,
    load_training_config,
    make_policy,
    run_episode,
)
from neat_walking_robot.training.episode_mechanics.leg_module import (
    LegModuleParams,
    leg_observation,
)
from neat_walking_robot.training.episode_mechanics.low_trunk import (
    LowTrunkDetector,
    LowTrunkParams,
)
from neat_walking_robot.training.episode_mechanics.symmetry import SymmetryPattern

ROOT = Path(__file__).resolve().parents[2]
TRAIN, NEAT = ROOT / "configs" / "train", ROOT / "configs" / "neat"
DT, K = 1 / 480, 8
OFFSET_SPEC = dataclasses.replace(A1_ROBOT_SPEC, control_mode="position_offset", center_joint_positions=True)
LOW = LowTrunkParams(fraction=0.8, time=0.5)
TROT = LegModuleParams(pattern=SymmetryPattern.TROT)


def world(client, spec):
    prepare_simulation(SimulationData(dt=DT), client)
    env = FlatEnvironment(BaseEnvironmentData(track_length=20.0, track_width=20.0, wall_height=1.0, wall_thickness=0.2,
                                              ground_thickness=0.2, friction=1.0), client, 0)
    return env, Robot(spec, env.get_starting_pos(), client)


# --- outputs as angles around the rest pose ---------------------------------------------

def test_target_is_the_rest_position_plus_amplitude_times_output(client):
    _, robot = world(client, OFFSET_SPEC)
    rest = [robot.rest_position[n] for n in robot.moving_joints]
    assert robot.joint_targets([0.0] * 12) == pytest.approx(rest)
    outputs = np.linspace(-0.9, 0.9, 12)
    assert robot.joint_targets(outputs) == pytest.approx(rest + 0.6 * outputs)
    assert robot.joint_targets([-5.0] * 12) == pytest.approx(np.array(rest) - 0.6)


def test_target_stays_inside_the_joint_limits(client):
    _, robot = world(client, OFFSET_SPEC)
    calf = robot.moving_joints.index("FR_lower_joint")
    upper_limit = robot.moving_joints_position_limits["FR_lower_joint"][1]
    assert -1.5 + 0.6 > upper_limit  # the only joint whose limit is closer than the amplitude
    assert robot.joint_targets([1.0] * 12)[calf] == pytest.approx(upper_limit)


def test_position_command_carries_the_motor_limits(client, monkeypatch):
    _, robot = world(client, OFFSET_SPEC)
    calls = []
    monkeypatch.setattr(p, "setJointMotorControl2", lambda **kwargs: calls.append(kwargs))
    robot.apply_action([0.5] * 12)
    assert [c["jointIndex"] for c in calls] == list(robot.moving_joints_id.values())
    for call in calls:
        assert call["controlMode"] == p.POSITION_CONTROL and call["physicsClientId"] == client
        assert (call["force"], call["maxVelocity"], call["positionGain"]) == (33.5, 21.0, 0.05)


def test_zero_outputs_stand_for_the_whole_strict_episode(client):
    """The supervisor's test of point 2."""
    env, robot = world(client, OFFSET_SPEC)
    params = EpisodeParams(episode_time=30, k=K, low_trunk=LOW)
    metrics = run_episode(robot, env, lambda obs: [0.0] * 12, DT, params)
    assert metrics.end_reason is EndReason.TIME_LIMIT
    assert min(metrics.body_height_list) > 0.99 * robot.start_base_position[2]


@pytest.mark.parametrize("change", [{"control_mode": "torque"}, {"action_amplitude": 0.0}, {"position_gain": 0.0}])
def test_invalid_control_fails(change):
    with pytest.raises(ValueError):
        dataclasses.replace(A1_ROBOT_SPEC, **change)


def test_old_spec_and_episode_params_keep_the_old_behaviour():
    spec, params = dict(A1_ROBOT_SPEC.__dict__), dict(EpisodeParams(episode_time=1, k=K).__dict__)
    for key in ("control_mode", "action_amplitude", "position_gain"):
        del spec[key]
    for key in ("low_trunk", "leg_module"):
        del params[key]
    old_spec, old_params = object.__new__(type(A1_ROBOT_SPEC)), object.__new__(EpisodeParams)
    object.__setattr__(old_spec, "__dict__", spec)
    object.__setattr__(old_params, "__dict__", params)
    assert pickle.loads(pickle.dumps(old_spec)).control_mode == "velocity"
    loaded = pickle.loads(pickle.dumps(old_params))
    assert loaded.low_trunk is None and loaded.leg_module is None


# --- low trunk ----------------------------------------------------------------------------

def test_low_trunk_needs_the_whole_time_without_a_break():
    detector = LowTrunkDetector(LOW, standing_height=0.3, action_time=1 / 60)  # below 0.24 m for 30 actions
    assert not any(detector.update(0.23) for _ in range(29))
    assert not detector.update(0.25)  # the break starts the count again
    assert not any(detector.update(0.23) for _ in range(29))
    assert detector.update(0.23)


def test_low_trunk_off_never_ends():
    detector = LowTrunkDetector(None, 0.3, 1 / 60)
    assert not any(detector.update(0.0) for _ in range(1000))


def test_crouching_ends_the_episode_and_only_with_the_rule(client):
    env, robot = world(client, OFFSET_SPEC)
    crouch = [0.0, 0.9, -0.9] * 4  # thighs and calves folded: a stable crouch on the toes
    free = run_episode(robot, env, lambda obs: crouch, DT, EpisodeParams(episode_time=2, k=K))
    assert free.end_reason is EndReason.TIME_LIMIT
    assert free.body_height_list[-1] < 0.8 * robot.start_base_position[2]
    ended = run_episode(robot, env, lambda obs: crouch, DT, EpisodeParams(episode_time=2, k=K, low_trunk=LOW))
    assert ended.end_reason is EndReason.LOW_TRUNK
    assert 0.5 <= ended.duration < 1.0
    assert len(ended.body_height_list) == round(ended.duration / (K * DT))


# --- leg module -----------------------------------------------------------------------------

def observation(seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, 34)


def test_every_leg_gets_its_own_state():
    obs = np.arange(34, dtype=float)
    obs[32:] = [0.0, 1.0]  # phase 0
    left = leg_observation(obs, "FL", SymmetryPattern.TROT)
    assert left[:11] == [3, 4, 5, 15, 16, 17, 24, 25, 27, 30, 31]
    right = leg_observation(obs, "RR", SymmetryPattern.TROT)
    assert right[:11] == [-6, 7, 8, -18, 19, 20, -24, 25, 28, 30, -31]


@pytest.mark.parametrize("pattern", list(SymmetryPattern))
def test_clock_is_shifted_by_the_phase_of_the_leg(pattern):
    from neat_walking_robot.training.episode_mechanics.symmetry import PHASES
    obs, phase = observation(), 1.234
    obs[32:] = [math.sin(phase), math.cos(phase)]
    for leg, delay in PHASES[pattern].items():
        expected = [math.sin(phase - 2 * math.pi * delay), math.cos(phase - 2 * math.pi * delay)]
        assert leg_observation(obs, leg, pattern)[11:] == pytest.approx(expected)


class RandomNet:
    def __init__(self):
        self.weights = np.random.default_rng(3).normal(size=(13, 3))

    def activate(self, inputs):
        assert len(inputs) == 13
        return list(np.tanh(np.array(inputs) @ self.weights))


def test_mirrored_state_gives_mirrored_actions():
    """Swap left and right in the state and move the clock by half a period (the trot is its own mirror image then)."""
    swap = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    hip_sign = np.array([-1, 1, 1] * 4)
    obs = observation()
    mirrored = np.concatenate([obs[:12][swap] * hip_sign, obs[12:24][swap] * hip_sign, [-obs[24], obs[25]],
                               obs[26:30][[1, 0, 3, 2]], [obs[30], -obs[31]], -obs[32:]])
    policy = make_policy(RandomNet(), EpisodeParams(episode_time=1, k=K, leg_module=TROT))
    actions, other = np.array(policy(obs)), np.array(policy(mirrored))
    assert actions.shape == (12,)
    assert other == pytest.approx(actions[swap] * hip_sign)


def test_leg_module_refuses_an_observation_without_the_clock():
    with pytest.raises(ValueError, match="34"):
        leg_observation(np.zeros(32), "FR", SymmetryPattern.TROT)


# --- configuration --------------------------------------------------------------------------

def load(name):
    return load_training_config(TRAIN / name, seed=1)


def test_series_files_differ_from_the_setup_before_only_in_their_changes():
    before = load("tconfig_goal_clock_sc30_c.yaml")
    ends = dataclasses.replace(before.episode_params, end_on_body_contact=True, low_trunk=LOW)
    spec = dataclasses.replace(before.robot_spec, control_mode="position_offset", action_amplitude=0.6, position_gain=0.05)
    after = dataclasses.replace(before, robot_spec=spec, episode_params=ends)
    assert load("tconfig_final_vel_strict.yaml") == dataclasses.replace(before, episode_params=ends)
    assert load("tconfig_final_pos.yaml") == after
    assert load("tconfig_final_pos_noclock.yaml") == dataclasses.replace(
        after, episode_params=dataclasses.replace(ends, clock=None))
    assert load("tconfig_final_pos_leg.yaml") == dataclasses.replace(
        after, episode_params=dataclasses.replace(ends, leg_module=TROT))


@pytest.mark.parametrize("ini, changes", [
    ("PD25_t18_clock_mid_p100.ini", {"pop_size": "100"}),
    ("S05_t18_clock.ini", {"pop_size": "100", "activation_default": "soft_tanh", "activation_options": "soft_tanh"}),
    ("S05_t18.ini", {"pop_size": "100", "activation_default": "soft_tanh", "activation_options": "soft_tanh",
                     "num_inputs": "32"}),
    ("S05_t18_leg.ini", {"pop_size": "100", "activation_default": "soft_tanh", "activation_options": "soft_tanh",
                         "num_inputs": "13", "num_outputs": "3"}),
])
def test_ini_files_differ_only_in_their_changes(ini, changes):
    old, new = ((NEAT / f).read_text().splitlines() for f in ("PD25_t18_clock_mid.ini", ini))
    assert {b.split("=")[0].strip(): b.split("=")[1].strip() for a, b in zip(old, new, strict=True) if a != b} == changes


@pytest.mark.parametrize("section, error, match", [
    ("low_trunk: {fraction: 80, time: 0.5}", ValueError, "fraction"),
    ("low_trunk: {fraction: 0.8}", ValueError, "time"),
    ("low_trunk:", TypeError, "low_trunk"),
    ("leg_module: {pattern: gallop}", ValueError, "gallop"),
    ("leg_module: {pattern: trot}\n  symmetry: {pattern: trot}", ValueError, "exclude"),
])
def test_invalid_sections_fail_while_loading(tmp_path, section, error, match):
    text = (TRAIN / "tconfig_goal_clock_sc30_c.yaml").read_text().replace("  k: 8\n", f"  k: 8\n  {section}\n")
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(error, match=match):
        load_training_config(tmp_path / "c.yaml", seed=1)


def test_leg_module_needs_the_clock(tmp_path):
    text = (TRAIN / "tconfig_final_pos_noclock.yaml").read_text().replace("  k: 8\n", "  k: 8\n  leg_module: {pattern: trot}\n")
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ValueError, match="clock"):
        load_training_config(tmp_path / "c.yaml", seed=1)


def test_soft_tanh_of_the_ini_is_tanh_of_half():
    config = load_neat_config(NEAT / "S05_t18_clock.ini")
    function = config.genome_config.activation_defs.get("soft_tanh")
    assert [function(z) for z in (-2.0, 0.0, 3.0)] == pytest.approx([math.tanh(-1), 0.0, math.tanh(1.5)])
    pickle.dumps(function)  # sent to the worker processes


# --- control quality -------------------------------------------------------------------------

def test_saturation_and_limits_on_known_values():
    assert cq.saturated_share(np.array([[0.95, -0.95, 0.9, 0.0]])) == 0.5
    limits = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    assert cq.at_limit_share(np.array([[0.96, 0.0], [-1.02, 0.94]]), limits) == 0.5


def test_vibration_measures_tell_switching_from_a_smooth_rhythm():
    t = np.arange(600) / 60
    switching = np.where(np.arange(600) % 2 == 0, 1.0, -1.0)[:, None]
    smooth = np.sin(2 * np.pi * 3 * t)[:, None]
    assert cq.reversal_share(switching) == 1.0
    assert cq.reversal_share(smooth) < 0.05
    assert cq.high_frequency_share(switching, 1 / 60) == pytest.approx(1.0)
    assert cq.high_frequency_share(smooth, 1 / 60) < 0.01
    assert math.isnan(cq.high_frequency_share(np.ones((100, 1)), 1 / 60))


def test_low_pass_passes_a_constant_and_damps_switching():
    slow = cq.LowPass(lambda obs: [1.0] * 12, cutoff=5.0, action_time=1 / 60)
    assert [slow(None)[0] for _ in range(60)][-1] == pytest.approx(1.0)
    sign = iter([1.0, -1.0] * 100)
    fast = cq.LowPass(lambda obs: [next(sign)] * 12, cutoff=5.0, action_time=1 / 60)
    assert max(abs(fast(None)[0]) for _ in range(200)) < 0.45


def test_first_generation_is_the_population_of_the_training():
    config = load_neat_config(NEAT / "S05_t18_leg.ini")
    genomes = cq.first_generation(config, seed=2)
    reference = neat.Population(load_neat_config(NEAT / "S05_t18_leg.ini"), seed=2).population
    assert len(genomes) == 100
    for genome in genomes:
        assert {k: c.weight for k, c in genome.connections.items()} == {
            k: c.weight for k, c in reference[genome.key].connections.items()}
