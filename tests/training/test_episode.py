"""Tests for the shared episode loop (training/episode.py) with A1 on the flat track.

End reasons and distances are produced on purpose: the test policy teleports the robot at chosen
action indices, so every branch is checked deterministically. Contract (agreed 2026-11-27):
- the policy is called once per action with the observation only (no time argument),
- max_distance = the LARGEST horizontal (x, y) distance of the base from its position after reset,
  in any direction; height changes do not count,
- toes_path_lengths = path of every toe in the world frame, by toe name (one value per toe since
  2026-12-10): the sum over actions of |toe position after the action - before it|, sampled once per
  action (k physics steps); the last action before an end condition counts too (2026-11-28),
- duty_factor (2026-11-28): for every toe, by name, the fraction of executed actions after which the
  raw contact was 1 (denominator = actions actually run, not planned),
- touchdowns (2026-11-28): for every toe, by name, the number of debounced lift-off -> stance changes.
  The state changes only after 2 consecutive samples that contradict it; the initial state is the
  contact right after reset. Only the last 2 samples matter, however long the history,
- the episode ends on a fall or on contact with any of the four walls, otherwise at the time limit,
- a fall is a tilt past fall_threshold OR a contact of any robot part other than the toes with the
  ground (trunk, hips, shoulders, thighs, calves; agreed 2026-11-28); it ends the episode right after
  that action and reports its duration like every other end,
- the body-contact part is switched by EpisodeParams.end_on_body_contact (default True; 2026-12-02):
  with False only the tilt is a fall, and a trunk lying flat on the ground no longer ends the episode,
- duration is the simulated time actually run: (actions executed) * k * dt,
- (2026-12-07) per executed action, after its k physics steps: body_height_list holds the height of
  the base above the ground under it (base z - env.get_ground_level(x, y) at the base's own x, y)
  and body_contact_detection_list whether any part other than the toes touches the ground. Both
  have exactly one entry per executed action, also when the episode ends on a wall, a tilt or a body
  contact (the last action is included); number_of_steps is the PLANNED number of actions,
- (2026-12-08) forward_velocity_list: one entry per executed action, like the height (also the last
  action before an end). Entry t = (change of the base's x, y during action t, from its position after
  the previous action, or after reset for t = 0) projected on the body's heading (yaw after the action),
  divided by k * dt: the mean velocity over the action, not a sample of getBaseVelocity. Forward is +x
  of the body (yaw 0 right after reset); backward is negative, sideways 0,
- (2026-12-08) radial_velocity_list: one entry per executed action. Entry t = (horizontal distance of
  the base from the start after action t - the same distance after the previous action, 0 before the
  first) / (k * dt): how fast the base moves away from the start, in any direction; the entries add up
  to the final distance / (k * dt),
- the body contact is detected whatever end_on_body_contact says; the flag decides only whether
  the contact ends the episode, and a wall ends it also while the body lies on the ground,
- the same policy gives identical metrics twice,
- all PyBullet calls go to the robot's own server.
- (2026-12-10) the policy gets the robot's 30 values followed by the unit vector to the current goal in
  the body's horizontal frame, from the pose before the action ([0, 0] without the goal task); goals from
  training/goals.py with the environment's arena, the pose after reset and goal_seed (default 0).
  goal_progress_list: one entry per executed action (as the height): decrease of the distance to the active
  goal / (k * dt); goals_reached and goals (all goals, [] without the task). Reaching a goal ends nothing.
- (2026-12-17) EpisodeParams.clock (default None): with a clock the policy gets 2 more values at the end of
  the observation, clock_observation(clock, n * k * dt) for action n (phase 0 at the first action); the
  rest of the observation is the same as without the clock. Without it the observation keeps 32 values.
  EpisodeParams pickled before the clock field existed load with clock None.
- (2026-12-17) run_episode(..., recorder=None): a recorder is called with no arguments after every physics
  step (actions executed * k times, also when the episode ends early) and changes nothing in the metrics.
"""

import dataclasses
import math
import pickle

import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.environments import BaseEnvironmentData, FlatEnvironment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import SimulationData, prepare_simulation
from neat_walking_robot.training.episode import EndReason, EpisodeParams, run_episode
from neat_walking_robot.training.episode_mechanics.clock import (
    CLOCK_OBSERVATION_SIZE,
    ClockParams,
    ClockSignal,
    clock_observation,
)
from neat_walking_robot.training.episode_mechanics.goals import GoalParams
from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
)

DT = 1 / 240
EPISODE = EpisodeParams(episode_time=2.0, k=4)  # 120 actions; short, so the tests stay fast
ACTION_TIME = EPISODE.k * DT
N_ACTIONS = round(EPISODE.episode_time / ACTION_TIME)
OBS_LEN = 32  # 30 from the robot + 2 of the goal task
# Start at x = -2, walls: back at x = -3, front at x = +3, sides at y = +-1.5.
TRACK = BaseEnvironmentData(
    track_length=6.0, track_width=3.0, wall_height=1.0, wall_thickness=0.25,
    ground_thickness=0.2, friction=1.0, start_pos=(-2.0, 0.0),
)


def build(client_id: int, spec=A1_ROBOT_SPEC):
    prepare_simulation(SimulationData(), client_id)
    env = FlatEnvironment(TRACK, client_id, seed=0)
    return env, Robot(spec, env.get_starting_pos(), client_id)


@pytest.fixture
def world(client):
    return build(client)


def stand(obs):
    return np.zeros(12)


def make_wave():
    """Deterministic open-loop velocity pattern; the legs move, so the robot does not stand still."""
    state = {"n": 0}
    phases = np.linspace(0, math.pi, 12)

    def policy(obs):
        a = 0.6 * np.sin(2 * math.pi * state["n"] / 20 + phases)
        state["n"] += 1
        return a

    return policy


def teleports(robot, moves: dict):
    """Policy that stands and, right before action i, moves the robot as given by moves[i].

    moves[i] = (position_fn, euler): position_fn gets the start position after reset.
    """
    state = {"n": 0}

    def policy(obs):
        if state["n"] in moves:
            position_fn, euler = moves[state["n"]]
            p.resetBasePositionAndOrientation(
                robot.robot_id, position_fn(np.array(robot.start_base_position)),
                p.getQuaternionFromEuler(euler), physicsClientId=robot.client_id)
        state["n"] += 1
        return np.zeros(12)

    return policy


def shifted(dx: float, dy: float, dz: float = 0.0):
    return lambda start: (start[0] + dx, start[1] + dy, start[2] + dz)


LEVEL = (0, 0, 0)


def total_path(m) -> float:
    return sum(m.toes_path_lengths.values())


# --- policy interface -------------------------------------------------------

def test_policy_gets_only_the_observation_once_per_action(world):
    env, robot = world
    calls = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return np.zeros(12)

    run_episode(robot, env, spy, DT, EPISODE)
    assert len(calls) == N_ACTIONS
    for args, kwargs in calls:
        assert kwargs == {} and len(args) == 1
        assert np.shape(args[0]) == (OBS_LEN,)


# --- progress ---------------------------------------------------------------

def test_standing_reaches_the_time_limit(world):
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert m.end_reason == EndReason.TIME_LIMIT
    assert m.duration == pytest.approx(EPISODE.episode_time)
    assert m.episode_length == pytest.approx(EPISODE.episode_time)
    assert m.max_distance < 0.05


def test_max_distance_is_the_horizontal_distance_from_the_start(world):
    """Moved by (0.3, 0.4): max_distance = 0.5 m (Pythagoras), not 0.3 m along x."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0.3, 0.4), LEVEL)}), DT, EPISODE)
    assert m.max_distance == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("dx, dy", [(0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)],
                         ids=["forward", "backward", "left", "right"])
def test_every_direction_counts_the_same(world, dx, dy):
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(dx, dy), LEVEL)}), DT, EPISODE)
    assert m.end_reason == EndReason.TIME_LIMIT
    assert m.max_distance == pytest.approx(0.5, abs=0.03)


def test_max_distance_is_the_largest_distance_not_the_final_one(world):
    """Out 0.5 m at action 30, back to the start at action 60: max_distance stays 0.5 m."""
    env, robot = world
    moves = {30: (shifted(0.5, 0), LEVEL), 60: (shifted(0, 0), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    assert m.max_distance == pytest.approx(0.5, abs=0.03)


def test_height_does_not_count_as_distance(world):
    """Lifted 0.3 m and dropped on the same spot: no horizontal distance."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0, 0.3), LEVEL)}), DT, EPISODE)
    assert m.max_distance < 0.05


# --- toes path --------------------------------------------------------------

def test_standing_toes_path_is_about_zero(world):
    """Planted feet barely move: the slow sag of a velocity-controlled robot is millimetres."""
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert total_path(m) < 0.02
    assert set(m.toes_path_lengths) == set(A1_ROBOT_SPEC.toes_links_names)


def test_toes_path_sums_the_four_toes_in_the_world_frame(world):
    """The whole robot moved by (0.3, 0.4) m: every toe goes 0.5 m, together 2.0 m."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0.3, 0.4), LEVEL)}), DT, EPISODE)
    assert total_path(m) == pytest.approx(4 * 0.5, abs=0.05)
    for toe, path in m.toes_path_lengths.items():
        assert path == pytest.approx(0.5, abs=0.02), toe


def test_toes_path_adds_up_back_and_forth(world):
    """Out 0.5 m and back: the path is 2 * 4 * 0.5 = 4 m, while max_distance stays 0.5 m."""
    env, robot = world
    moves = {30: (shifted(0.5, 0), LEVEL), 60: (shifted(0, 0), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    assert total_path(m) == pytest.approx(2 * 4 * 0.5, abs=0.1)


def test_last_action_before_the_end_counts(world):
    """Moved into the front wall before action 30: the episode ends after that action, and the
    jump of about 4.85 m per toe must already be in the path."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (wall_positions()["front"], LEVEL)}), DT, EPISODE)
    assert m.end_reason == EndReason.WALL
    jump = (TRACK.track_length / 2 - 0.15) - TRACK.start_pos[0]
    assert total_path(m) == pytest.approx(4 * jump, abs=0.1)


def test_toes_path_of_one_swinging_joint_matches_the_geometry(client):
    """Fixed trunk, legs in the air, only FR_hip turns at 0.5 * 21 rad/s for 4 actions (0.7 rad).

    The FR toe moves on a circle around the hip axis, so its path is r * |delta q|, where r is the
    distance of the toe from the axis. Per-action sampling measures chords of 0.175 rad arcs,
    0.13 % shorter than the arc, so 1 % tolerance.
    """
    spec = dataclasses.replace(A1_ROBOT_SPEC, use_fixed_base=True, start_height=1.0)
    env, robot = build(client, spec)
    hip = robot.moving_joints.index("FR_hip_joint")
    action = np.zeros(12)
    action[hip] = 0.5

    joint_id = robot.moving_joints_id["FR_hip_joint"]
    info = p.getJointInfo(robot.robot_id, joint_id, physicsClientId=client)
    episode = EpisodeParams(episode_time=4 * ACTION_TIME, k=EPISODE.k)
    m = run_episode(robot, env, lambda obs: action, DT, episode)

    # geometry after the episode: hip axis (world) through the joint, toe position, joint angle
    state = p.getLinkState(robot.robot_id, joint_id, computeForwardKinematics=True, physicsClientId=client)
    axis_point = np.array(state[4])  # link frame origin lies on the joint axis
    axis = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3) @ np.array(info[13])
    toe = np.array(robot.get_toes_world_position()["FR_toe"])
    r = np.linalg.norm(np.cross(toe - axis_point, axis))
    swept = abs(p.getJointState(robot.robot_id, joint_id, physicsClientId=client)[0]
                - A1_ROBOT_SPEC.rest_position["FR_hip_joint"])

    assert swept == pytest.approx(4 * ACTION_TIME * 0.5 * A1_ROBOT_SPEC.max_joint_velocity, rel=0.05)
    assert m.toes_path_lengths["FR_toe"] == pytest.approx(r * swept, rel=0.01)
    # the other legs do not move: their toes' paths stay about zero, each toe is counted separately
    for toe in ("FL_toe", "RR_toe", "RL_toe"):
        assert m.toes_path_lengths[toe] < 0.005, toe


# --- duty factor and touchdowns -------------------------------------------------

TOES = A1_ROBOT_SPEC.toes_links_names


def scripted_contacts(robot, initial: dict, per_action: list[dict], policy_state: dict):
    """Replaces the robot's contact reading: `initial` right after reset, then per_action[i] during
    action i. The test policy sets policy_state["i"], so the extra reading inside get_observation
    (before the policy) does not shift the script."""
    def read():
        i = policy_state["i"]
        return dict(initial) if i < 0 else dict(per_action[i])
    robot.get_toes_contact_points = read


def run_scripted(world, fr_initial: int, fr_sequence: list[int]):
    """FR follows fr_sequence, the other toes stay on the ground; one action per sample."""
    env, robot = world
    state = {"i": -1}
    initial = {**dict.fromkeys(TOES, 1), "FR_toe": fr_initial}
    script = [{**dict.fromkeys(TOES, 1), "FR_toe": c} for c in fr_sequence]
    scripted_contacts(robot, initial, script, state)

    def policy(obs):
        state["i"] += 1
        return np.zeros(12)

    episode = EpisodeParams(episode_time=len(fr_sequence) * ACTION_TIME, k=EPISODE.k)
    return run_episode(robot, env, policy, DT, episode)


def test_metrics_cover_every_toe_by_name(world):
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert set(m.duty_factor) == set(TOES)
    assert set(m.touchdowns) == set(TOES)


def test_standing_robot_has_full_stance_and_no_touchdowns(world):
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert m.duty_factor == dict.fromkeys(TOES, 1.0)
    assert m.touchdowns == dict.fromkeys(TOES, 0)


def test_hanging_robot_has_no_stance_and_no_touchdowns(client):
    spec = dataclasses.replace(A1_ROBOT_SPEC, use_fixed_base=True, start_height=1.0)
    env, robot = build(client, spec)
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert m.duty_factor == dict.fromkeys(TOES, 0.0)
    assert m.touchdowns == dict.fromkeys(TOES, 0)


def test_a_drop_gives_touchdowns_and_less_stance(world):
    """Lifted 0.2 m at action 30 and dropped: every toe lands at least once. A landing can bounce,
    so 1 or 2 touchdowns (measured 2026-11-28: 1 per toe from 0.2 m, a front toe bounces at 0.1 m)."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0, 0.2), LEVEL)}), DT, EPISODE)
    for toe in TOES:
        assert m.touchdowns[toe] in (1, 2), toe
        assert 0.7 < m.duty_factor[toe] < 1.0, toe


def test_duty_factor_counts_only_the_actions_actually_run(world):
    """Moved into the front wall before action 30: 31 actions with the feet on the ground give 1.0
    (the planned 120 actions as denominator would give about 0.26)."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (wall_positions()["front"], LEVEL)}), DT, EPISODE)
    assert m.end_reason == EndReason.WALL
    for toe in TOES:
        assert m.duty_factor[toe] == pytest.approx(1.0, abs=0.05), toe


def test_duty_factor_is_the_fraction_of_samples_in_contact(world):
    m = run_scripted(world, 1, [1] * 30 + [0] * 90)
    assert m.duty_factor["FR_toe"] == pytest.approx(30 / 120)
    assert m.duty_factor["FL_toe"] == pytest.approx(1.0)


def test_single_sample_flicker_is_not_a_touchdown(world):
    """Stance, lift-off, a one-sample contact, swing, a real landing, lift-off, a real landing: 2."""
    m = run_scripted(world, 1, [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1])
    assert m.touchdowns["FR_toe"] == 2
    assert m.touchdowns["FL_toe"] == 0


def test_contact_every_other_sample_never_counts(world):
    m = run_scripted(world, 0, [0, 1, 0, 1, 0, 1, 0, 1, 0])
    assert m.touchdowns["FR_toe"] == 0


def test_a_long_stance_does_not_block_later_touchdowns(world):
    """50 samples of standing, then 3 regular cycles (16 in the air, 24 on the ground): 3 touchdowns.
    Only the last 2 samples may decide; a history that keeps growing would never sum to 0 again."""
    m = run_scripted(world, 1, [1] * 50 + ([0] * 16 + [1] * 24) * 3)
    assert m.touchdowns["FR_toe"] == 3


def test_a_toe_in_the_air_at_reset_counts_its_landing(world):
    """The initial state comes from the contact after reset: a toe in the air that lands is a touchdown."""
    m = run_scripted(world, 0, [1, 1, 1, 1])
    assert m.touchdowns["FR_toe"] == 1


# --- end reasons ------------------------------------------------------------

def fold_legs_at(robot, index: int, tilt_log: list):
    """Before action `index` the legs are folded up (thighs up, calves folded): the level trunk drops
    about 0.3 m flat onto the ground. Logs the largest |roll|, |pitch| seen by the policy."""
    state = {"n": 0}

    def policy(obs):
        if state["n"] == index:
            for name, joint_id in robot.moving_joints_id.items():
                angle = 3.9 if "upper" in name else (-2.6 if "lower" in name else 0.0)
                p.resetJointState(robot.robot_id, joint_id, angle, physicsClientId=robot.client_id)
        state["n"] += 1
        orientation = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=robot.client_id)[1]
        tilt_log.append(max(abs(a) for a in p.getEulerFromQuaternion(orientation)[0:2]))
        return np.zeros(12)

    return policy, state


def test_level_trunk_on_the_ground_is_a_fall(world):
    """The trunk lands flat (tilt about 0.01 rad, far below fall_threshold): only the body-contact
    criterion can end this episode."""
    env, robot = world
    tilt = []
    policy, state = fold_legs_at(robot, 30, tilt)
    m = run_episode(robot, env, policy, DT, EPISODE)
    assert m.end_reason == EndReason.BODY_CONTACT
    assert max(tilt) < 0.1
    assert 31 * ACTION_TIME <= m.duration < EPISODE.episode_time


def test_body_contact_fall_reports_the_time_actually_run(world):
    """Like every other end: duration = actions executed * k * dt (not 0, not the full episode)."""
    env, robot = world
    policy, state = fold_legs_at(robot, 30, [])
    m = run_episode(robot, env, policy, DT, EPISODE)
    assert m.duration == pytest.approx(state["n"] * ACTION_TIME)

def test_body_contact_criterion_is_on_by_default():
    assert EpisodeParams(episode_time=2.0, k=4).end_on_body_contact is True


def test_without_body_contact_a_flat_trunk_on_the_ground_runs_to_the_time_limit(world):
    """Same scene as test_level_trunk_on_the_ground_is_a_fall, flag off: the tilt stays small, so nothing
    ends the episode and it runs the full time."""
    env, robot = world
    tilt = []
    policy, _ = fold_legs_at(robot, 30, tilt)
    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, policy, DT, params)
    assert m.end_reason == EndReason.TIME_LIMIT
    assert m.duration == pytest.approx(EPISODE.episode_time)
    assert max(tilt) < 0.1


def test_without_body_contact_the_tilt_still_ends_the_episode(world):
    env, robot = world
    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0), (1.2, 0, 0))}), DT, params)
    assert m.end_reason == EndReason.FALL
    assert m.duration <= 32 * ACTION_TIME + 1e-9


def test_without_body_contact_a_wall_still_ends_the_episode(world):
    env, robot = world
    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, teleports(robot, {30: (wall_positions()["front"], LEVEL)}), DT, params)
    assert m.end_reason == EndReason.WALL


def test_fall_uses_fall_threshold_not_the_observation_scale(client):
    """Roll 1.0 rad is past fall_threshold 0.8: the episode ends right after the tilt,
    even though roll_and_pitch_scale (2.0) is larger than the tilt.
    The tilted robot is lifted 1 m, so no part touches the ground: only the tilt criterion acts."""
    spec = dataclasses.replace(A1_ROBOT_SPEC, fall_threshold=0.8, roll_and_pitch_scale=2.0)
    env, robot = build(client, spec)
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0, 1.0), (1.0, 0, 0))}), DT, EPISODE)
    assert m.end_reason == EndReason.FALL
    assert m.duration <= 32 * ACTION_TIME + 1e-9


def test_no_tilt_fall_when_threshold_is_above_any_angle(client):
    """|roll| and |pitch| never exceed pi, so with fall_threshold = pi the tilt alone never ends the
    episode, even with a small roll_and_pitch_scale (0.3) that a mixed-up field would use as threshold.
    Lifted 1 m, the tilted robot is in the air for about 0.45 s: the episode must outlive the tilt
    (it may end later, when a shoulder hits the ground: that is the body-contact criterion)."""
    spec = dataclasses.replace(A1_ROBOT_SPEC, fall_threshold=math.pi, roll_and_pitch_scale=0.3)
    env, robot = build(client, spec)
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0, 1.0), (1.0, 0, 0))}), DT, EPISODE)
    assert m.duration > 40 * ACTION_TIME


# --- height and body contact per action (2026-12-07) ------------------------------

def test_one_height_and_contact_entry_per_action_and_planned_steps(world):
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert m.number_of_steps == N_ACTIONS
    assert len(m.body_height_list) == len(m.body_contact_detection_list) == len(m.forward_velocity_list) == len(m.radial_velocity_list) == len(m.goal_progress_list) == N_ACTIONS


def test_standing_robot_is_high_and_touches_only_with_the_toes(world):
    """Rest pose: base about 0.3 m above the ground (0.313 m measured at 480 Hz), no body contact."""
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert 0.25 < min(m.body_height_list) and max(m.body_height_list) < 0.35
    assert not any(m.body_contact_detection_list)


def test_height_is_measured_after_the_action(world):
    """Lifted 0.4 m right before action 30: entry 30 already shows it (heights after the k steps)."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0, 0.4), LEVEL)}), DT, EPISODE)
    assert m.body_height_list[30] > m.body_height_list[29] + 0.3


def test_height_is_taken_above_the_ground_under_the_base(world, monkeypatch):
    """The ground level is asked at the base's own (x, y) and subtracted from the base z."""
    env, robot = world
    asked = []

    def ground_level(x, y):
        asked.append((x, y))
        return 0.1

    monkeypatch.setattr(env, "get_ground_level", ground_level)
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0.5, 0.2), LEVEL)}), DT, EPISODE)
    assert len(asked) == N_ACTIONS
    start = robot.start_base_position
    assert asked[0] == pytest.approx(start[0:2], abs=0.02)
    assert asked[40] == pytest.approx((start[0] + 0.5, start[1] + 0.2), abs=0.05)
    assert 0.15 < m.body_height_list[0] < 0.25   # about 0.3 m minus 0.1 m


def test_flat_trunk_on_the_ground_is_low_and_in_contact_without_ending(world):
    """Legs folded before action 30, contact end off: the episode runs to the end, the body touches
    the ground and the trunk is far below the 0.13 m threshold of the DH fitness."""
    env, robot = world
    policy, _ = fold_legs_at(robot, 30, [])
    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, policy, DT, params)
    assert m.end_reason == EndReason.TIME_LIMIT
    assert not any(m.body_contact_detection_list[:29])
    assert all(m.body_contact_detection_list[60:])
    assert max(m.body_height_list[60:]) < 0.10


def test_body_contact_is_read_anew_in_every_action(world):
    """Contact end off: lying from action 30, lifted 1 m into the air before action 60. While it falls
    (about 0.45 s, more than 20 actions) nothing touches the ground: the entries go back to False."""
    env, robot = world
    fold, _ = fold_legs_at(robot, 30, [])
    lift = teleports(robot, {60: (shifted(0, 0, 1.0), LEVEL)})

    def policy(obs):
        fold(obs)
        return lift(obs)

    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, policy, DT, params)
    assert all(m.body_contact_detection_list[45:60])
    assert not any(m.body_contact_detection_list[60:70])
    assert min(m.body_height_list[60:70]) > 0.5


def test_body_contact_end_records_its_last_action(world):
    """With the contact end on, the last entry is the contact that ended the episode."""
    env, robot = world
    policy, state = fold_legs_at(robot, 30, [])
    m = run_episode(robot, env, policy, DT, EPISODE)
    assert m.end_reason == EndReason.BODY_CONTACT
    assert len(m.body_height_list) == len(m.body_contact_detection_list) == len(m.forward_velocity_list) == len(m.radial_velocity_list) == len(m.goal_progress_list) == state["n"]
    assert m.body_contact_detection_list[-1] is True
    assert not any(m.body_contact_detection_list[:-1])
    assert m.number_of_steps == N_ACTIONS


@pytest.mark.parametrize("end_on_body_contact", [True, False])
def test_wall_end_records_its_last_action(world, end_on_body_contact):
    env, robot = world
    params = dataclasses.replace(EPISODE, end_on_body_contact=end_on_body_contact)
    m = run_episode(robot, env, teleports(robot, {30: (wall_positions()["front"], LEVEL)}), DT, params)
    assert m.end_reason == EndReason.WALL
    assert len(m.body_height_list) == len(m.body_contact_detection_list) == len(m.forward_velocity_list) == len(m.radial_velocity_list) == len(m.goal_progress_list) == 31


def test_wall_ends_the_episode_also_while_the_body_lies_on_the_ground(world):
    """Contact end off, legs folded at action 30 (the body lies on the ground from then on), moved
    lying against the front wall at action 60: the wall must still end the episode."""
    env, robot = world
    fold, _ = fold_legs_at(robot, 30, [])
    lying_at_wall = lambda start: (TRACK.track_length / 2 - 0.15, start[1], start[2] - 0.25)  # noqa: E731
    move = teleports(robot, {60: (lying_at_wall, LEVEL)})

    def policy(obs):
        fold(obs)
        return move(obs)

    params = dataclasses.replace(EPISODE, end_on_body_contact=False)
    m = run_episode(robot, env, policy, DT, params)
    assert m.body_contact_detection_list[59] is True
    assert m.end_reason == EndReason.WALL
    assert len(m.body_contact_detection_list) == 61


def wall_positions():
    """Base positions about 0.12-0.15 m from the inner face of each wall: the robot touches it."""
    half_l, half_w = TRACK.track_length / 2, TRACK.track_width / 2
    return {
        "left": lambda start: (start[0], -(half_w - 0.12), start[2]),
        "right": lambda start: (start[0], half_w - 0.12, start[2]),
        "back": lambda start: (-(half_l - 0.15), start[1], start[2]),
        "front": lambda start: (half_l - 0.15, start[1], start[2]),
    }


@pytest.mark.parametrize("wall", ["left", "right", "back", "front"])
def test_contact_with_any_wall_ends_the_episode(world, wall):
    """No wall is special any more: without a goal line the front wall ends the episode too.
    The episode stops right after the contact: moved before action 30, so 31 actions were run."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (wall_positions()[wall], LEVEL)}), DT, EPISODE)
    assert m.end_reason == EndReason.WALL
    assert m.duration == pytest.approx(31 * ACTION_TIME)


def test_wall_contact_stops_calling_the_policy(world):
    """After a wall contact no more actions are taken (a broken loop would keep the robot going)."""
    env, robot = world
    inner = teleports(robot, {30: (wall_positions()["front"], LEVEL)})
    calls = {"n": 0}

    def counting(obs):
        calls["n"] += 1
        return inner(obs)

    run_episode(robot, env, counting, DT, EPISODE)
    assert calls["n"] == 31


def test_tilt_ends_the_episode_as_a_fall_after_that_action(world):
    """A tilt before action 30 ends the episode after it: FALL, 31 actions = 31 * k * dt."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0), (1.2, 0, 0))}), DT, EPISODE)
    assert m.end_reason == EndReason.FALL
    assert m.duration == pytest.approx(31 * ACTION_TIME)


# --- determinism and isolation ----------------------------------------------

def test_episode_is_deterministic(world):
    env, robot = world
    first = run_episode(robot, env, make_wave(), DT, EPISODE)
    run_episode(robot, env, stand, DT, EPISODE)
    again = run_episode(robot, env, make_wave(), DT, EPISODE)
    assert first == again
    assert first.max_distance > 0.0
    assert total_path(first) > 0.0


def test_episode_runs_in_the_robot_server(two_clients):
    """Server 0 holds other bodies; the result must equal a run in a server of its own."""
    first, second = two_clients
    build(first)
    env, robot = build(second)
    shared = run_episode(robot, env, make_wave(), DT, EPISODE)

    alone = p.connect(p.DIRECT)
    try:
        env_alone, robot_alone = build(alone)
        reference = run_episode(robot_alone, env_alone, make_wave(), DT, EPISODE)
    finally:
        p.disconnect(alone)
    assert shared == reference


# --- forward velocity per action (2026-12-08) ----------------------------------------------

STEP = 0.2  # m, teleport: 0.2 / ACTION_TIME = 12 m/s during that action (the slow settling of the
# standing robot, about 0.007 m/s, shifts its position before the teleport by a few mm: 0.2-0.3 m/s)
JUMP_SPEED = STEP / ACTION_TIME
QUARTER = (0, 0, math.pi / 2)  # facing +y


def _others(velocities, *skip):
    return [v for i, v in enumerate(velocities) if i not in skip]


def test_standing_robot_has_almost_no_forward_velocity(world):
    """Zero action: the robot only settles slowly (about 0.01 m/s, measured 2026-11-27)."""
    env, robot = world
    m = run_episode(robot, env, stand, DT, EPISODE)
    assert max(abs(v) for v in m.forward_velocity_list) < 0.05


@pytest.mark.parametrize("dx, dy, expected", [
    (STEP, 0.0, JUMP_SPEED),      # forward
    (-STEP, 0.0, -JUMP_SPEED),    # backward
    (0.0, STEP, 0.0),             # sideways (left)
    (0.0, -STEP, 0.0),            # sideways (right)
])
def test_velocity_is_the_change_of_position_along_the_heading(world, dx, dy, expected):
    """Teleported (with no velocity) before action 30: getBaseVelocity stays about 0, the change of
    position gives 12 m/s in that action only; the first entry is measured from the position after reset."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(dx, dy), LEVEL)}), DT, EPISODE)
    assert m.forward_velocity_list[30] == pytest.approx(expected, abs=0.5)
    assert max(abs(v) for v in _others(m.forward_velocity_list, 30)) < 0.2


@pytest.mark.parametrize("dx, dy, expected", [
    (0.0, STEP, JUMP_SPEED),      # facing +y, moved along +y: forward
    (0.0, -STEP, -JUMP_SPEED),    # backward
    (STEP, 0.0, 0.0),             # moved along +x: sideways for this heading
])
def test_velocity_follows_the_heading_of_the_body(world, dx, dy, expected):
    """Turned to face +y before action 30 (same place), moved before action 50 keeping the heading."""
    env, robot = world
    moves = {30: (shifted(0.0, 0.0), QUARTER), 50: (shifted(dx, dy), QUARTER)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    assert m.forward_velocity_list[50] == pytest.approx(expected, abs=0.5)
    assert max(abs(v) for v in _others(m.forward_velocity_list, 50)) < 0.2


def test_forward_velocities_add_up_to_the_forward_displacement(world):
    """Heading kept at 0: sum(v) * k * dt is the displacement along x (the sum telescopes)."""
    env, robot = world
    moves = {20: (shifted(0.1, 0.0), LEVEL), 50: (shifted(0.3, 0.0), LEVEL), 80: (shifted(0.25, 0.0), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    final_x = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=robot.client_id)[0][0]
    assert sum(m.forward_velocity_list) * ACTION_TIME == pytest.approx(final_x - robot.start_base_position[0], abs=1e-3)
    assert 0.23 < sum(m.forward_velocity_list) * ACTION_TIME < 0.27


# --- radial velocity per action (2026-12-08) -----------------------------------------------

@pytest.mark.parametrize("dx, dy", [(STEP, 0.0), (-STEP, 0.0), (0.0, STEP), (0.0, -STEP)])
def test_moving_away_from_the_start_in_any_direction_is_positive(world, dx, dy):
    """Forward, backward and sideways all move the base 0.2 m away from the start: +12 m/s in that action."""
    env, robot = world
    m = run_episode(robot, env, teleports(robot, {30: (shifted(dx, dy), LEVEL)}), DT, EPISODE)
    assert m.radial_velocity_list[30] == pytest.approx(JUMP_SPEED, abs=0.5)
    assert max(abs(v) for v in _others(m.radial_velocity_list, 30)) < 0.2


def test_coming_back_to_the_start_is_negative(world):
    env, robot = world
    moves = {30: (shifted(STEP, 0.0), LEVEL), 60: (shifted(0.0, 0.0), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    assert m.radial_velocity_list[30] == pytest.approx(JUMP_SPEED, abs=0.5)
    assert m.radial_velocity_list[60] == pytest.approx(-JUMP_SPEED, abs=0.5)


def test_moving_around_the_start_at_the_same_distance_is_zero(world):
    """From (0.2, 0) to (0, 0.2) relative to the start: same distance, so about 0 (the forward
    velocity of that move is not 0: it moves along -x by 0.2 m)."""
    env, robot = world
    moves = {30: (shifted(STEP, 0.0), LEVEL), 60: (shifted(0.0, STEP), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    assert abs(m.radial_velocity_list[60]) < 0.5
    assert m.forward_velocity_list[60] == pytest.approx(-JUMP_SPEED, abs=0.5)


def test_radial_velocities_add_up_to_the_final_distance(world):
    env, robot = world
    moves = {20: (shifted(0.1, 0.1), LEVEL), 50: (shifted(-0.3, 0.2), LEVEL), 80: (shifted(0.0, 0.25), QUARTER)}
    m = run_episode(robot, env, teleports(robot, moves), DT, EPISODE)
    final = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=robot.client_id)[0]
    start = robot.start_base_position
    distance = math.hypot(final[0] - start[0], final[1] - start[1])
    assert sum(m.radial_velocity_list) * ACTION_TIME == pytest.approx(distance, abs=1e-6)
    assert 0.23 < distance < 0.27



# --- goal task (2026-12-10) ---------------------------------------------------

# 10 x 10 m arena with the start in the centre: goals allowed in |x|, |y| <= 4 (margin 1 m)
GOAL_TRACK = dataclasses.replace(TRACK, track_length=10.0, track_width=10.0, start_pos=(0.0, 0.0))
GOAL = GoalParams(distance=1.0, max_turn_angle=0.0, reach_radius=0.3)
GOAL_EPISODE = dataclasses.replace(EPISODE, goal=GOAL)


@pytest.fixture
def goal_world(client):
    prepare_simulation(SimulationData(), client)
    env = FlatEnvironment(GOAL_TRACK, client, seed=0)
    return env, Robot(A1_ROBOT_SPEC, env.get_starting_pos(), client)


def recording(policy, observations: list):
    def wrapped(obs):
        observations.append(np.array(obs))
        return policy(obs)
    return wrapped


def at(x: float, y: float):
    return lambda start: (x, y, start[2])


def test_without_the_goal_task_the_goal_values_are_zero(world):
    env, robot = world
    observations = []
    m = run_episode(robot, env, recording(stand, observations), DT, EPISODE)
    assert all(np.array_equal(obs[30:], [0.0, 0.0]) for obs in observations)
    assert m.goal_progress_list == [0.0] * N_ACTIONS
    assert (m.goals_reached, m.goals) == (0, [])


def test_goal_lies_ahead_and_is_observed_in_the_body_frame(goal_world):
    """Turned to face +y before action 30, the goal ahead along +x lies on the robot's right: (0, -1)."""
    env, robot = goal_world
    observations = []
    turn = {30: (lambda start: tuple(start), (0, 0, math.pi / 2))}
    m = run_episode(robot, env, recording(teleports(robot, turn), observations), DT, GOAL_EPISODE)
    assert m.goals[0] == pytest.approx(tuple(np.array(robot.start_base_position[:2]) + [1.0, 0.0]), abs=0.01)
    assert observations[30][30:] == pytest.approx([1.0, 0.0], abs=0.02)  # still the pose before the turn
    assert observations[31][30:] == pytest.approx([0.0, -1.0], abs=0.02)


def test_progress_is_the_approach_per_second_and_adds_up(goal_world):
    env, robot = goal_world
    moves = {30: (shifted(0.5, 0.0), LEVEL), 60: (shifted(0.2, 0.4), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, GOAL_EPISODE)
    assert m.goal_progress_list[30] * ACTION_TIME == pytest.approx(0.5, abs=0.01)
    x, y = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=robot.client_id)[0][:2]
    assert sum(m.goal_progress_list) * ACTION_TIME == pytest.approx(1.0 - math.dist((x, y), m.goals[0]), abs=1e-6)


def test_reached_goals_are_counted_and_the_episode_goes_on(goal_world):
    env, robot = goal_world
    start = np.array(robot.start_base_position[:2])
    moves = {30: (at(*(start + [1.0, 0.0])), LEVEL), 60: (at(*(start + [2.0, 0.0])), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, GOAL_EPISODE)
    assert m.goals_reached == 2 and len(m.goals) == 3
    assert m.goals[2] == pytest.approx(tuple(start + [3.0, 0.0]), abs=0.01)
    assert m.end_reason == EndReason.TIME_LIMIT


def test_goal_seed_decides_the_goals_and_the_robot_does_not(goal_world):
    env, robot = goal_world
    turning = dataclasses.replace(EPISODE, goal=dataclasses.replace(GOAL, max_turn_angle=1.0))
    a = run_episode(robot, env, stand, DT, turning, goal_seed=5)
    b = run_episode(robot, env, make_wave(), DT, turning, goal_seed=5)
    c = run_episode(robot, env, stand, DT, turning, goal_seed=6)
    assert a.goals[0] == pytest.approx(b.goals[0], abs=1e-9)
    assert a.goals[0] != pytest.approx(c.goals[0], abs=1e-3)


# --- clock inputs (2026-12-17) ------------------------------------------------

@pytest.mark.parametrize("signal", list(ClockSignal))
def test_clock_adds_two_values_of_the_time_of_the_action(world, signal):
    env, robot = world
    clock = ClockParams(signal=signal, frequency=3.0)
    without, with_clock = [], []
    run_episode(robot, env, recording(stand, without), DT, EPISODE)
    run_episode(robot, env, recording(stand, with_clock), DT, dataclasses.replace(EPISODE, clock=clock))
    assert len(with_clock) == N_ACTIONS
    for n, (a, b) in enumerate(zip(without, with_clock)):
        assert a.shape == (OBS_LEN,) and b.shape == (OBS_LEN + CLOCK_OBSERVATION_SIZE,)
        assert np.array_equal(b[:OBS_LEN], a)  # the rest of the observation is untouched
        assert np.array_equal(b[OBS_LEN:], clock_observation(clock, n * EPISODE.k * DT))


def test_episode_params_pickled_before_the_clock_load_without_it():
    """training_config.pkl of the runs before 2026-12-17 hold EpisodeParams without the clock field."""
    state = dict(EPISODE.__dict__)
    del state["clock"]
    legacy = object.__new__(EpisodeParams)
    legacy.__dict__.update(state)
    assert pickle.loads(pickle.dumps(legacy)).clock is None


# --- recorder (2026-12-17) ----------------------------------------------------

def test_recorder_is_called_after_every_physics_step_and_changes_nothing(world):
    env, robot = world
    calls = []
    plain = run_episode(robot, env, make_wave(), DT, EPISODE)
    recorded = run_episode(robot, env, make_wave(), DT, EPISODE, recorder=lambda: calls.append(1))
    assert recorded == plain
    assert len(calls) == round(plain.duration / DT)
    calls.clear()
    run_episode(robot, env, stand, DT, EPISODE, recorder=lambda: calls.append(1))  # the whole episode
    assert len(calls) == N_ACTIONS * EPISODE.k


def test_recorder_stops_with_an_early_end(world):
    """A tilt before action 30 ends the episode after 31 actions: 31 * k recorder calls."""
    env, robot = world
    calls = []
    metrics = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0), (1.2, 0, 0))}), DT, EPISODE,
                          recorder=lambda: calls.append(1))
    assert metrics.end_reason == EndReason.FALL
    assert len(calls) == 31 * EPISODE.k


# --- kick at the start, posture error and symmetry (2026-12-18) -----------------
# Contract: with EpisodeParams.kick the first kick_actions(kick, k * dt, 12, goal_seed) actions are applied
# instead of the policy's (the policy is not called for them, also no symmetry); kick_actions = their number
# (0 without a kick). posture_error_list: one entry per executed action, after its k physics steps: the sum over
# the 12 joints of (angle - rest_position)^2. With EpisodeParams.symmetry the policy gives 3 actions, expanded
# by SymmetryExpander (fresh for every episode). EpisodeParams pickled before 2026-12-18 load with kick and
# symmetry None.

KICK = KickParams(duration=0.25, velocity=0.15)  # 15 actions at k = 4, 240 Hz
KICKED = dataclasses.replace(EPISODE, kick=KICK)


def applied_actions(robot, monkeypatch) -> list:
    actions = []
    original = robot.apply_action

    def spy(values):
        actions.append(np.array(values, dtype=float))
        return original(values)
    monkeypatch.setattr(robot, "apply_action", spy)
    return actions


def rest_angles(robot) -> np.ndarray:
    return np.array([robot.rest_position[name] for name in robot.moving_joints])


def test_kick_replaces_the_first_actions_and_the_policy_is_not_called(world, monkeypatch):
    env, robot = world
    applied, observations = applied_actions(robot, monkeypatch), []
    metrics = run_episode(robot, env, recording(stand, observations), DT, KICKED, goal_seed=5)
    kick = kick_actions(KICK, ACTION_TIME, 12, 5)
    assert metrics.kick_actions == len(kick) == 15
    assert len(observations) == N_ACTIONS - 15
    assert np.array_equal(np.array(applied[:15]), kick)
    assert all(np.array_equal(a, np.zeros(12)) for a in applied[15:])


def test_kick_follows_the_goal_seed(world, monkeypatch):
    env, robot = world
    applied = applied_actions(robot, monkeypatch)
    run_episode(robot, env, stand, DT, KICKED, goal_seed=5)
    run_episode(robot, env, stand, DT, KICKED, goal_seed=6)
    assert not np.allclose(applied[0], applied[N_ACTIONS])


def test_no_kick_by_default(world):
    env, robot = world
    assert EPISODE.kick is None and EPISODE.symmetry is None
    assert run_episode(robot, env, stand, DT, EPISODE).kick_actions == 0


def test_kick_moves_the_joints_away_from_the_standing_pose(world):
    env, robot = world
    still = run_episode(robot, env, stand, DT, EPISODE)
    kicked = run_episode(robot, env, stand, DT, KICKED, goal_seed=5)
    assert max(still.posture_error_list) < 0.01
    assert kicked.posture_error_list[14] > 0.05


def test_posture_error_is_the_squared_deviation_after_every_action(world):
    env, robot = world
    rest, after = rest_angles(robot), []
    wave = make_wave()

    def policy(obs):  # the pose before action n is the pose after action n - 1
        after.append(np.array([s[0] for s in robot.get_joints_state().values()]))
        return wave(obs)
    metrics = run_episode(robot, env, policy, DT, EPISODE)
    executed = len(metrics.body_height_list)
    assert len(metrics.posture_error_list) == executed
    for n in range(1, len(after)):
        assert metrics.posture_error_list[n - 1] == pytest.approx(float(((after[n] - rest) ** 2).sum()))


def test_posture_error_has_one_entry_per_executed_action_with_an_early_end(world):
    env, robot = world
    metrics = run_episode(robot, env, teleports(robot, {30: (shifted(0, 0), (1.2, 0, 0))}), DT, EPISODE)
    assert metrics.end_reason == EndReason.FALL
    assert len(metrics.posture_error_list) == 31


SYM_CLOCK = ClockParams(signal=ClockSignal.SIN_COS, frequency=3.0)  # 20 actions per period at k = 4, 240 Hz
SYMMETRIC = dataclasses.replace(EPISODE, clock=SYM_CLOCK, symmetry=SymmetryParams(pattern=SymmetryPattern.TROT))


def test_symmetry_expands_the_three_actions_of_the_policy(world, monkeypatch):
    env, robot = world
    applied = applied_actions(robot, monkeypatch)
    state = {"n": 0}

    def policy(obs):
        state["n"] += 1
        return 0.3 * np.sin(2 * math.pi * state["n"] / 20 + np.array([0.0, 1.0, 2.0]))
    metrics = run_episode(robot, env, policy, DT, SYMMETRIC)
    expected = SymmetryExpander(SYMMETRIC.symmetry, SYM_CLOCK, ACTION_TIME)
    state["n"] = 0
    for action in applied:
        assert np.array_equal(action, expected(policy(None)))
    assert len(applied) == len(metrics.body_height_list) > 10  # the robot may fall, so not always N_ACTIONS


def test_symmetry_starts_with_an_empty_history_in_every_episode(world, monkeypatch):
    env, robot = world
    applied = applied_actions(robot, monkeypatch)
    def ones(obs):
        return np.ones(3)
    first = run_episode(robot, env, ones, DT, SYMMETRIC)
    run_episode(robot, env, ones, DT, SYMMETRIC)
    second = applied[len(first.body_height_list)]
    assert np.array_equal(second[3:9], np.zeros(6))  # FL and RR still wait for their delay


def test_policy_with_twelve_actions_fails_with_symmetry(world):
    env, robot = world
    with pytest.raises(ValueError, match="3 actions"):
        run_episode(robot, env, stand, DT, SYMMETRIC)


def test_symmetry_does_not_apply_during_the_kick(world, monkeypatch):
    env, robot = world
    applied = applied_actions(robot, monkeypatch)
    run_episode(robot, env, lambda obs: np.ones(3), DT, dataclasses.replace(SYMMETRIC, kick=KICK), goal_seed=5)
    assert np.array_equal(np.array(applied[:15]), kick_actions(KICK, ACTION_TIME, 12, 5))
    assert np.array_equal(applied[15][:3], np.ones(3))


def test_episode_params_pickled_before_the_kick_load_without_it():
    legacy = EpisodeParams.__new__(EpisodeParams)
    state = dict(EPISODE.__dict__)
    del state["kick"], state["symmetry"]
    legacy.__dict__.update(state)
    loaded = pickle.loads(pickle.dumps(legacy))
    assert loaded.kick is None and loaded.symmetry is None


# --- hold at every goal (2026-12-21) -------------------------------------------------------------------
# Contract: run_episode gives the tracker k * dt as the action time; hold_phase_list has one entry per executed
# action: goal_tracker.phase(holding before the action, base after it). During a hold the goal values of the
# observation are [0, 0] and the progress is 0. Without a hold every entry is WALKING.

from neat_walking_robot.training.episode_mechanics.goals import (
    HOLD_INSIDE,
    HOLD_OUTSIDE,
    WALKING,
)

HOLD_EPISODE = dataclasses.replace(EPISODE, goal=dataclasses.replace(GOAL, hold_time=0.25, hold_radius=0.5))  # 15


def test_without_a_hold_every_action_is_walking(goal_world):
    env, robot = goal_world
    start = np.array(robot.start_base_position[:2])
    m = run_episode(robot, env, teleports(robot, {30: (at(*(start + [1.0, 0.0])), LEVEL)}), DT, GOAL_EPISODE)
    assert m.hold_phase_list == [WALKING] * N_ACTIONS


def test_reached_goal_is_held_without_direction_then_the_next_goal_appears(goal_world):
    env, robot = goal_world
    start = np.array(robot.start_base_position[:2])
    observations = []
    m = run_episode(robot, env, recording(teleports(robot, {30: (at(*(start + [1.0, 0.0])), LEVEL)}), observations),
                    DT, HOLD_EPISODE)
    assert m.hold_phase_list == [WALKING] * 31 + [HOLD_INSIDE] * 15 + [WALKING] * (N_ACTIONS - 46)
    assert all(np.array_equal(obs[30:32], [0.0, 0.0]) for obs in observations[31:46])
    assert observations[46][30:32] == pytest.approx([1.0, 0.0], abs=0.02)
    assert m.goal_progress_list[31:46] == [0.0] * 15
    assert m.goals_reached == 1 and len(m.goals) == 2
    assert m.goals[1] == pytest.approx(tuple(start + [2.0, 0.0]), abs=0.01)


def test_leaving_the_hold_radius_scores_as_outside(goal_world):
    env, robot = goal_world
    start = np.array(robot.start_base_position[:2])
    moves = {30: (at(*(start + [1.0, 0.0])), LEVEL), 40: (at(*(start + [0.2, 0.0])), LEVEL)}
    m = run_episode(robot, env, teleports(robot, moves), DT, HOLD_EPISODE)
    assert m.hold_phase_list[31:46] == [HOLD_INSIDE] * 9 + [HOLD_OUTSIDE] * 6
