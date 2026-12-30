"""Tests for the replay script (scripts/replay.py).

Contract (2026-12-05): the run is found at results/<series>/<run_name>/; --series and --run_name
are both required. The GUI episode itself is not tested: main() is stopped right after the run
directory is chosen (load_run_config is replaced by a function that records its argument).
(2026-12-10) goal task: GoalMarkers wraps the policy; on the first action it draws the first `count`
goals of the run's sequence (the same goals run_episode uses with the same seed) as visual-only markers;
every reached goal turns green and the next one becomes current (red). Checked in a DIRECT server.
(2026-12-11) FollowCamera wraps the policy: the camera follows the trunk from behind (third person,
cameraYaw = heading - 90 deg, pitch -20 deg, 1.2 m); the key F switches following on and off.
(2026-12-12) --generation N replays the best genome of generation N (most_fit_genomes.pkl) instead of the
winner; choose_genome also gives the generation of the winner (the last one whose best genome it is),
because a run with new goals every generation is replayed with the goal seed of that generation
(analysis.episode_goal_seed); a generation outside the run fails.
"""

import argparse
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.environments import BaseEnvironmentData, FlatEnvironment
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import SimulationData, prepare_simulation
from neat_walking_robot.training.episode import EpisodeParams, run_episode
from neat_walking_robot.training.episode_mechanics.goals import GoalParams

REPLAY_PATH = Path(__file__).resolve().parents[2] / "scripts" / "replay.py"


class Stop(Exception):
    pass


def load_replay_module():
    spec = importlib.util.spec_from_file_location("replay_script", REPLAY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_directory_is_inside_the_series(tmp_path, monkeypatch):
    replay = load_replay_module()
    monkeypatch.setattr(replay, "PROJECT_ROOT", tmp_path)
    seen = []

    def record(run_dir):
        seen.append(run_dir)
        raise Stop

    monkeypatch.setattr(replay, "load_run_config", record)
    with pytest.raises(Stop):
        replay.main(argparse.Namespace(series="neat_series_F1", run_name="U_t18_1_x", delay=1))
    assert seen == [tmp_path / "results" / "neat_series_F1" / "U_t18_1_x"]


@pytest.mark.parametrize("arguments", [["--run_name", "r"], ["--series", "s"]])
def test_series_and_run_name_are_required(tmp_path, arguments):
    result = subprocess.run([sys.executable, str(REPLAY_PATH), *arguments], capture_output=True, text=True,
                            cwd=tmp_path, check=False)
    assert result.returncode == 2
    assert "required" in result.stderr


def test_command_line_parses(tmp_path):
    result = subprocess.run([sys.executable, str(REPLAY_PATH), "--help"], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert result.returncode == 0, result.stderr
    assert "--series" in result.stdout and "--run_name" in result.stdout


# --- goal markers (2026-12-10) ------------------------------------------------------

GOAL_TRACK = BaseEnvironmentData(track_length=10.0, track_width=10.0, wall_height=1.0, wall_thickness=0.25,
                                 ground_thickness=0.2, friction=1.0, start_pos=(0.0, 0.0))
GOAL = GoalParams(distance=1.0, max_turn_angle=0.8)
EPISODE = EpisodeParams(episode_time=1.0, k=8, goal=GOAL)
DT = 1 / 480


@pytest.fixture
def goal_world(client):
    prepare_simulation(SimulationData(dt=DT), client)
    env = FlatEnvironment(GOAL_TRACK, client, seed=0)
    return env, Robot(A1_ROBOT_SPEC, env.get_starting_pos(), client)


def color(body: int, client: int) -> tuple:
    return tuple(round(c, 3) for c in p.getVisualShapeData(body, physicsClientId=client)[0][7])


def teleport_to_goals(robot, goals: list, every: int = 15):
    """Stands; before every `every`-th action puts the base on the next goal of `goals`."""
    state = {"n": 0, "goal": 0}

    def policy(obs):
        if state["n"] > 0 and state["n"] % every == 0 and state["goal"] < len(goals):
            position, orientation = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=robot.client_id)
            x, y = goals[state["goal"]]
            p.resetBasePositionAndOrientation(robot.robot_id, [x, y, position[2]], orientation,
                                              physicsClientId=robot.client_id)
            state["goal"] += 1
        state["n"] += 1
        return np.zeros(12)

    return policy


def test_goal_markers_draw_the_goals_of_the_episode_and_mark_the_reached_ones(goal_world, client):
    replay = load_replay_module()
    env, robot = goal_world
    # the goals do not depend on the robot, so a probe episode that reaches the first goal gives the
    # first two goals of every episode with this seed
    first = run_episode(robot, env, lambda obs: np.zeros(12), DT, EPISODE, goal_seed=3).goals[0]
    targets = run_episode(robot, env, teleport_to_goals(robot, [first]), DT, EPISODE, goal_seed=3).goals[:2]

    markers = replay.GoalMarkers(teleport_to_goals(robot, targets), robot, env, GOAL, 3, client, count=5)
    metrics = run_episode(robot, env, markers, DT, EPISODE, goal_seed=3)
    assert metrics.goals_reached == 2

    assert len(markers.markers) == 5
    for body, goal in zip(markers.markers, metrics.goals, strict=False):
        position = p.getBasePositionAndOrientation(body, physicsClientId=client)[0]
        assert position[:2] == pytest.approx(goal, abs=1e-9)
    # visual only: the robot never touches a marker
    for body in markers.markers:
        assert p.getCollisionShapeData(body, -1, physicsClientId=client) == ()
    expected = [replay.REACHED_COLOR, replay.REACHED_COLOR, replay.CURRENT_COLOR,
                replay.PENDING_COLOR, replay.PENDING_COLOR]
    for body, rgba in zip(markers.markers, expected, strict=True):
        assert color(body, client) == pytest.approx(tuple(rgba), abs=1e-3)


# --- follow camera (2026-12-11) -----------------------------------------------------

def test_third_person_camera_stands_behind_the_trunk():
    replay = load_replay_module()
    for heading, behind in [(0.0, (-1.0, 0.0)), (math.pi / 2, (0.0, -1.0)), (math.pi, (1.0, 0.0))]:
        distance, yaw, pitch, target = replay.third_person_view((2.0, 3.0, 0.3), heading)
        assert target == [2.0, 3.0, 0.3]
        view = np.array(p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2)).reshape(4, 4, order="F")
        eye = -np.linalg.inv(view[:3, :3]) @ view[:3, 3]
        offset = (eye[:2] - [2.0, 3.0]) / np.linalg.norm(eye[:2] - [2.0, 3.0])
        assert offset == pytest.approx(behind, abs=1e-6)
        assert eye[2] > 0.3  # above the trunk, looking down


def test_follow_camera_follows_and_f_switches_it(goal_world, client, monkeypatch):
    replay = load_replay_module()
    _, robot = goal_world
    views, keys = [], [{}]
    monkeypatch.setattr(replay.p, "resetDebugVisualizerCamera", lambda *args, **kw: views.append(args))
    monkeypatch.setattr(replay.p, "getKeyboardEvents", lambda **kw: keys.pop(0) if keys else {})
    camera = replay.FollowCamera(lambda obs: "action", robot, client)
    assert camera(None) == "action"
    position = p.getBasePositionAndOrientation(robot.robot_id, physicsClientId=client)[0]
    assert len(views) == 1 and views[0][3] == pytest.approx(list(position))
    keys.append({replay.FOLLOW_KEY: p.KEY_WAS_TRIGGERED})
    camera(None)
    assert len(views) == 1 and not camera.following
    keys.append({replay.FOLLOW_KEY: p.KEY_WAS_TRIGGERED})
    camera(None)
    assert len(views) == 2 and camera.following


def test_side_camera_stands_on_the_right_of_the_trunk():
    replay = load_replay_module()
    for heading, right in [(0.0, (0.0, -1.0)), (math.pi / 2, (1.0, 0.0))]:
        distance, yaw, pitch, target = replay.side_view((2.0, 3.0, 0.3), heading)
        view = np.array(p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2)).reshape(4, 4, order="F")
        eye = -np.linalg.inv(view[:3, :3]) @ view[:3, 3]
        assert (eye[:2] - [2.0, 3.0]) / np.linalg.norm(eye[:2] - [2.0, 3.0]) == pytest.approx(right, abs=1e-6)
        assert eye[2] > 0.3


def test_keys_choose_the_view_of_the_follow_camera(goal_world, client, monkeypatch):
    replay = load_replay_module()
    _, robot = goal_world
    yaws, keys = [], [{}, {ord("2"): p.KEY_WAS_TRIGGERED}, {}, {ord("1"): p.KEY_WAS_TRIGGERED}]
    monkeypatch.setattr(replay.p, "resetDebugVisualizerCamera", lambda distance, yaw, *args, **kw: yaws.append(yaw))
    monkeypatch.setattr(replay.p, "getKeyboardEvents", lambda **kw: keys.pop(0))
    camera = replay.FollowCamera(lambda obs: None, robot, client)
    for _ in range(4):
        camera(None)
    assert yaws == pytest.approx([-90.0, 0.0, 0.0, -90.0], abs=1.0)


def test_recorder_writes_one_frame_of_every_view_per_action(goal_world, client):
    """DIRECT has no OpenGL window: PyBullet falls back to its software renderer, enough to check the frames."""
    replay = load_replay_module()
    _, robot = goal_world

    class Writer(list):
        append_data = list.append

    writers = {"behind": Writer(), "side": Writer()}
    recorder = replay.VideoRecorder(lambda obs: "action", robot, writers, (64, 36), client)
    assert [recorder(None) for _ in range(3)] == ["action"] * 3
    for frames in writers.values():
        assert [f.shape for f in frames] == [(36, 64, 3)] * 3
    assert not np.array_equal(writers["behind"][0], writers["side"][0])


def test_choose_genome_takes_the_generation_or_the_winner(tmp_path):
    import pickle
    import types

    replay = load_replay_module()
    genomes = [types.SimpleNamespace(key=k) for k in (5, 8, 8, 9)]
    (tmp_path / "most_fit_genomes.pkl").write_bytes(pickle.dumps(genomes))
    winner, stranger = types.SimpleNamespace(key=8), types.SimpleNamespace(key=99)
    assert replay.choose_genome(tmp_path, winner, None) == (winner, 2)  # the last generation it led
    assert replay.choose_genome(tmp_path, stranger, None) == (stranger, 3)
    for generation in range(4):
        assert replay.choose_genome(tmp_path, winner, generation) == (genomes[generation], generation)
    for generation in (-1, 4):
        with pytest.raises(ValueError, match="outside"):
            replay.choose_genome(tmp_path, winner, generation)
