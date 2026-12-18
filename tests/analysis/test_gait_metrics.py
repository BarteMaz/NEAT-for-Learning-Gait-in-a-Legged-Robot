"""Tests for the official gait metrics (analysis/gait_metrics.py), the baselines (analysis/baselines.py)
and their evaluation on the validation routes (analysis/gait_evaluation.py); 2026-12-17.

Contract (definitions: project doc claude/metryki_chodu_i_literatura_1712.md, section 2):
- rhythm(): a joint is active when the std of its angle in network input units, after removing the
  1 s moving mean, is at least ACTIVE_AMPLITUDE (slow drift of the posture does not count); the stride
  frequency is the lower median of the dominant frequencies (0.5-10 Hz) of the active joints (a real
  peak, also for an even count); regularity is
  their mean autocorrelation at one stride period (about 1 for a sine, about 0 for noise),
- foot_phases(): phase of FL, RR, RL behind FR in periods, from the contacts; NaN for a foot whose
  contact never changes; classify_gait(): nearest footfall pattern within PHASE_TOLERANCE,
  "mixed:<nearest>/<second>" up to MIXED_TOLERANCE, otherwise irregular, not_all_legs with a NaN phase,
- cost_of_transport = sum |torque * velocity| dt / (m g d); lift_work_per_distance = sum of the rises
  of the height / d; both NaN below MIN_DISTANCE; symmetry_index = |L - R| / mean(L, R),
- GaitRecorder samples once per physics step (actions * k rows), the mass is the sum of all links,
- the hand-made trot walks forward without falling, standing stays in place,
- gait_metrics of the trot: stride frequency of the trot, 8 active joints (thighs and calves), regularity
  close to 1,
- evaluate(): one row per candidate and route, in the order of candidates and routes; names unique.
- gait_metrics(): foot phases use the stepping period of the FR contacts (the joints' rhythm only when
  FR never lifts); "no_rhythm" when no period is found (e.g. under 2 s after the transient); roll,
  pitch and mean power skip the transient like the rhythm metrics.
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.analysis.baselines import TROT, standing_policy, trot_policy
from neat_walking_robot.analysis.gait_evaluation import Candidate, evaluate, summarize
from neat_walking_robot.analysis.gait_metrics import (
    ACTIVE_AMPLITUDE,
    MIN_DISTANCE,
    TRANSIENT,
    G,
    GaitRecorder,
    GaitRecording,
    autocorrelation,
    classify_gait,
    cost_of_transport,
    diagonal_dissociation,
    foot_phases,
    gait_metrics,
    horizontal_path,
    lateral_phase,
    lift_work_per_distance,
    rhythm,
    symmetry_index,
)
from neat_walking_robot.environments import BaseEnvironmentData, FlatEnvironment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import SimulationData, prepare_simulation
from neat_walking_robot.training import (
    EndReason,
    EpisodeMetrics,
    EpisodeParams,
    load_training_config,
    run_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DT, K = 1 / 480, 8  # as in the training configs (the trot was tuned there)
FS = 1 / DT
LIMITS = np.tile([-1.0, 1.0], (12, 1))  # input units = radians with these limits
ARENA = BaseEnvironmentData(track_length=30.0, track_width=30.0, wall_height=1.0, wall_thickness=0.25,
                            ground_thickness=0.2, friction=1.0)


# --- rhythm -----------------------------------------------------------------------------------------

def joint_signals(seconds: float = 10.0) -> np.ndarray:
    t = np.arange(round(seconds * FS)) / FS
    angles = np.zeros((len(t), 12))
    angles[:, 1] = 0.2 * np.sin(2 * math.pi * 2.0 * t)  # active, 2 Hz
    angles[:, 2] = 0.2 * np.sin(2 * math.pi * 2.0 * t + 1.0)  # active, 2 Hz
    angles[:, 4] = 0.5 * np.sin(2 * math.pi * 0.05 * t)  # slow drift of the posture: not active
    angles[:, 7] = 0.3 * ACTIVE_AMPLITUDE * np.sin(2 * math.pi * 3.0 * t)  # too small
    angles[:, 9] = 0.2 * np.sin(2 * math.pi * 4.0 * t)  # active, 4 Hz: the median of 2, 2, 4 is 2
    return angles


def test_rhythm_finds_the_active_joints_their_frequency_and_regularity():
    active, frequency, regularity = rhythm(joint_signals(), LIMITS, FS)
    assert np.flatnonzero(active).tolist() == [1, 2, 9]
    assert frequency == pytest.approx(2.0, abs=0.1)
    assert regularity > 0.95


def test_stride_frequency_is_a_real_peak_also_for_an_even_count():
    t = np.arange(4800) / FS
    angles = np.zeros((len(t), 12))
    angles[:, 1] = 0.2 * np.sin(2 * math.pi * 1.5 * t)
    angles[:, 2] = 0.2 * np.sin(2 * math.pi * 3.0 * t)
    _, frequency, _ = rhythm(angles, LIMITS, FS)
    assert frequency == pytest.approx(1.5, abs=0.1)  # not 2.25, the mean of the two peaks


def test_noise_is_not_regular():
    noise = np.random.default_rng(0).normal(0.0, 1.0, 5000)
    assert abs(autocorrelation(noise, 100)) < 0.1


def test_no_active_joint_gives_no_frequency():
    active, frequency, regularity = rhythm(np.zeros((4800, 12)), LIMITS, FS)
    assert not active.any() and math.isnan(frequency) and math.isnan(regularity)


# --- foot phases and gaits ----------------------------------------------------------------------------

def contacts_with(delays: tuple[float, float, float], period: int = 100, periods: int = 12) -> np.ndarray:
    """Square contact signals (half a period on the ground), FL, RR, RL delayed behind FR."""
    n = np.arange(period * periods)
    columns = [((n - round(d * period)) % period) < period // 2 for d in (0.0, *delays)]
    return np.array(columns, dtype=float).T


@pytest.mark.parametrize("gait, delays", [
    ("trot", (0.5, 0.5, 0.0)), ("pace", (0.5, 0.0, 0.5)), ("bound", (0.0, 0.5, 0.5)),
    ("pronk", (0.0, 0.0, 0.0)), ("walk_ls", (0.5, 0.75, 0.25)), ("walk_ds", (0.5, 0.25, 0.75)),
])
def test_footfall_patterns_are_recognised(gait, delays):
    phases = foot_phases(contacts_with(delays), 100)
    assert phases == pytest.approx(delays, abs=0.011)
    assert classify_gait(phases) == gait


def test_intermediate_and_unclear_gaits():
    # the hand-made trot of 2026-12-17: hind feet land 0.13 of a period early
    assert classify_gait(np.array([0.49, 0.36, 0.87])) == "mixed:walk_ds/trot"
    assert classify_gait(np.array([0.5, 0.1, 0.35])) == "mixed:pace/walk_ls"  # 0.15 from pace
    assert classify_gait(np.array([0.25, 0.0, 0.0])) == "irregular"  # more than 0.2 from every pattern
    assert classify_gait(np.array([0.5, math.nan, 0.0])) == "not_all_legs"


def test_a_foot_that_never_moves_has_no_phase():
    contacts = contacts_with((0.5, 0.5, 0.0))
    contacts[:, 2] = 1.0  # RR always on the ground
    phases = foot_phases(contacts, 100)
    assert math.isnan(phases[1]) and not math.isnan(phases[0]) and not math.isnan(phases[2])


def test_lateral_phase_and_diagonal_dissociation():
    assert lateral_phase(np.array([0.5, 0.5, 0.0])) == pytest.approx(0.5)  # trot
    assert diagonal_dissociation(np.array([0.5, 0.5, 0.0])) == pytest.approx(0.0)
    assert lateral_phase(np.array([0.5, 0.75, 0.25])) == pytest.approx(0.75)  # lateral-sequence walk
    assert diagonal_dissociation(np.array([0.5, 0.75, 0.25])) == pytest.approx(0.25)


# --- energy and symmetry ------------------------------------------------------------------------------

def test_cost_of_transport_is_motor_work_over_weight_and_path():
    n = 1000
    torques, velocities = np.full((n, 12), 2.0), np.full((n, 12), -3.0)  # |torque * velocity| = 6 per joint
    assert cost_of_transport(torques, velocities, DT, 12.0, 5.0) == pytest.approx(72 * n * DT / (12.0 * G * 5.0))
    assert math.isnan(cost_of_transport(torques, velocities, DT, 12.0, 0.5 * MIN_DISTANCE))


def test_lift_work_counts_only_the_rises():
    t = np.arange(4800) / FS
    height = 0.3 + 0.01 * np.sin(2 * math.pi * 2.0 * t)  # 20 periods, each rising by 0.02 m
    assert lift_work_per_distance(height, 4.0) == pytest.approx(20 * 0.02 / 4.0, rel=0.01)


def test_horizontal_path_and_symmetry_index():
    com = np.column_stack([np.linspace(0, 3, 301), np.linspace(0, 4, 301), np.full(301, 0.3)])
    assert horizontal_path(com, 8) == pytest.approx(5.0 * 296 / 300)  # rows 0, 8, ..., 296
    assert symmetry_index(1.0, 1.0) == 0.0
    assert symmetry_index(1.0, 3.0) == pytest.approx(1.0)
    assert math.isnan(symmetry_index(0.0, 0.0))


# --- recorder, baselines and the whole chain -------------------------------------------------------

def build(client_id: int):
    prepare_simulation(SimulationData(dt=DT), client_id)
    env = FlatEnvironment(ARENA, client_id, seed=0)
    return env, Robot(A1_ROBOT_SPEC, env.get_starting_pos(), client_id)


def test_recorder_samples_every_physics_step(client):
    env, robot = build(client)
    recorder = GaitRecorder(robot)
    metrics = run_episode(robot, env, standing_policy(), DT, EpisodeParams(episode_time=1.0, k=K), recorder=recorder)
    recording = recorder.recording(DT, K)
    assert len(recording.angles) == len(recording.com) == len(recording.contacts) == metrics.number_of_steps * K
    assert recorder.mass == pytest.approx(12.458, abs=0.01)
    assert 0.2 < recording.com[-1, 2] < 0.35
    assert recording.contacts[-1].tolist() == [1, 1, 1, 1]
    # the centre of mass is the mass-weighted mean of the centres of mass of all links
    links = range(p.getNumJoints(robot.robot_id, physicsClientId=client))
    masses = [p.getDynamicsInfo(robot.robot_id, i, physicsClientId=client)[0] for i in [-1, *links]]
    positions = [p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=client)[0],
                 *[p.getLinkState(robot.robot_id, i, computeForwardKinematics=True, physicsClientId=client)[0]
                   for i in links]]
    expected = np.average(np.array(positions), axis=0, weights=masses)
    assert recording.com[-1] == pytest.approx(expected, abs=1e-9)


def test_trot_walks_forward_and_has_the_rhythm_of_a_trot(client):
    env, robot = build(client)
    recorder = GaitRecorder(robot)
    metrics = run_episode(robot, env, trot_policy(robot, DT, K, **TROT), DT,
                          EpisodeParams(episode_time=8.0, k=K), recorder=recorder)
    assert metrics.end_reason == EndReason.TIME_LIMIT
    assert metrics.max_distance > 0.8
    gait = gait_metrics(recorder.recording(DT, K), metrics)
    assert gait.stride_frequency == pytest.approx(TROT["frequency"], abs=0.15)
    assert gait.active_joints == 8
    assert gait.regularity > 0.9
    # diagonal pairs together (the hind feet land a little early, 2026-12-17: about 0.13 of a period)
    assert gait.diagonal_dissociation < 0.2
    assert gait.phase_fl == pytest.approx(0.5, abs=0.1)


def test_standing_stays_in_place(client):
    env, robot = build(client)
    metrics = run_episode(robot, env, standing_policy(), DT, EpisodeParams(episode_time=3.0, k=K))
    assert metrics.end_reason == EndReason.TIME_LIMIT and metrics.max_distance < 0.2


def test_evaluate_gives_one_row_per_candidate_and_route_in_order():
    config = load_training_config(REPO_ROOT / "configs" / "train" / "tconfig_goal.yaml", seed=1)
    config = dataclasses.replace(config, episode_params=dataclasses.replace(config.episode_params, episode_time=4.5))
    candidates = [Candidate(name="trot", config=config, baseline="trot"),
                  Candidate(name="stand", config=config, baseline="stand")]
    rows = evaluate(candidates, paths=2)
    assert [(name, seed % 10) for name, seed, _, _ in rows] == [("trot", 0), ("trot", 1), ("stand", 0), ("stand", 1)]
    summary = summarize(rows)
    assert [record["candidate"] for record in summary] == ["trot", "stand"]
    assert summary[0]["early_end_share"] == 0.0 and summary[1]["active_joints_mean"] == 0.0
    with pytest.raises(ValueError, match="unique"):
        evaluate([candidates[0], candidates[0]], paths=1)


# --- gait_metrics on a synthetic recording ----------------------------------------------------------

def synthetic(seconds: float, joint_hz: float, contacts: np.ndarray, roll: np.ndarray | None = None):
    """A recording of `seconds` with 8 joints swinging at joint_hz, the given contacts (FR, FL, RR, RL)
    and the matching EpisodeMetrics (standing still otherwise)."""
    n = round(seconds * FS)
    t = np.arange(n) / FS
    angles = np.zeros((n, 12))
    angles[:, [1, 2, 4, 5, 7, 8, 10, 11]] = 0.2 * np.sin(2 * math.pi * joint_hz * t)[:, None]
    recording = GaitRecording(
        dt=DT, k=K, mass=12.0, joint_names=tuple(f"j{i}" for i in range(12)), joint_limits=LIMITS,
        toe_names=("FR_toe", "FL_toe", "RR_toe", "RL_toe"), angles=angles, velocities=np.zeros((n, 12)),
        torques=np.zeros((n, 12)), com=np.tile([0.0, 0.0, 0.3], (n, 1)),
        roll_pitch=np.zeros((n, 2)) if roll is None else np.column_stack([roll, np.zeros(n)]),
        contacts=contacts[:n],
    )
    actions = n // K
    names = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
    metrics = EpisodeMetrics(
        max_distance=0.0, toes_path_lengths=dict.fromkeys(names, 0.0), duty_factor=dict.fromkeys(names, 0.5),
        touchdowns=dict.fromkeys(names, 10), end_reason=EndReason.TIME_LIMIT, episode_length=seconds,
        duration=seconds, number_of_steps=actions, body_contact_detection_list=[False] * actions,
        body_height_list=[0.3] * actions, forward_velocity_list=[0.0] * actions,
        radial_velocity_list=[0.0] * actions, goal_progress_list=[0.0] * actions, goals_reached=0, goals=[],
    )
    return recording, metrics


def test_foot_phases_use_the_stepping_period_not_the_joints():
    # joints at 4 Hz, feet stepping a trot at 2 Hz (240 samples): with the joints' period (120 samples)
    # FL, half a stepping period behind FR, would look in phase with it
    contacts = contacts_with((0.5, 0.5, 0.0), period=240, periods=40)
    gait = gait_metrics(*synthetic(10.0, 4.0, contacts))
    assert gait.stride_frequency == pytest.approx(4.0, abs=0.1)
    assert gait.gait == "trot"
    assert gait.phase_fl == pytest.approx(0.5, abs=0.01)


def test_no_rhythm_without_a_period():
    contacts = np.ones((round(3.0 * FS), 4))  # 3 s: under 2 s after the transient
    assert gait_metrics(*synthetic(3.0, 2.0, contacts)).gait == "no_rhythm"


def test_roll_and_pitch_skip_the_transient():
    n = round(10.0 * FS)
    roll = np.where(np.arange(n) < TRANSIENT * FS, 0.5, 0.1)  # leaning only while starting
    gait = gait_metrics(*synthetic(10.0, 2.0, contacts_with((0.5, 0.5, 0.0), period=240, periods=40), roll))
    assert gait.roll_std == pytest.approx(0.0)
