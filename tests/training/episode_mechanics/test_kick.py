"""Tests for the random kick at the start of an episode (training/kick.py, 2026-12-18).

Contract:
- KickParams(duration > 0 [s], velocity in (0, 1]); otherwise ValueError,
- kick_actions(None, ...) has no rows; otherwise round(duration / action_time) rows of `joints` values,
  each drawn from U(-velocity, velocity),
- the same seed gives the same kick, another seed another one; the kick uses a stream of its own, so it
  is not the first draws of default_rng(seed) that the goals use.
The episode-level behaviour (the policy is not called during the kick) is tested in test_episode.py.
"""
import numpy as np
import pytest

from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions

ACTION_TIME = 8 / 480  # k = 8 at 480 Hz, as in the training files
KICK = KickParams(duration=0.5, velocity=0.15)


@pytest.mark.parametrize("duration, velocity", [(0.0, 0.1), (-0.5, 0.1), (0.5, 0.0), (0.5, -0.1), (0.5, 1.01)])
def test_invalid_kick_params_fail(duration, velocity):
    with pytest.raises(ValueError):
        KickParams(duration=duration, velocity=velocity)


def test_full_velocity_is_allowed():
    KickParams(duration=0.5, velocity=1.0)


def test_no_kick_has_no_actions():
    assert kick_actions(None, ACTION_TIME, 12, seed=3).shape == (0, 12)


@pytest.mark.parametrize("duration, rows", [(0.5, 30), (0.25, 15), (1.0, 60)])
def test_one_row_of_joint_actions_per_action_of_the_kick(duration, rows):
    actions = kick_actions(KickParams(duration=duration, velocity=0.15), ACTION_TIME, 12, seed=3)
    assert actions.shape == (rows, 12)


def test_actions_lie_within_the_velocity_and_fill_the_range():
    actions = kick_actions(KickParams(duration=20.0, velocity=0.15), ACTION_TIME, 12, seed=3)
    assert np.all(np.abs(actions) <= 0.15)
    assert actions.min() < -0.14 and actions.max() > 0.14  # uniform over the whole range, not a constant
    assert abs(actions.mean()) < 0.01


def test_the_same_seed_gives_the_same_kick_and_another_seed_another_one():
    assert np.array_equal(kick_actions(KICK, ACTION_TIME, 12, 3), kick_actions(KICK, ACTION_TIME, 12, 3))
    assert not np.allclose(kick_actions(KICK, ACTION_TIME, 12, 3), kick_actions(KICK, ACTION_TIME, 12, 4))


def test_the_kick_does_not_reuse_the_random_stream_of_the_goals():
    goals_stream = np.random.default_rng(3).uniform(-0.15, 0.15, size=(30, 12))
    assert not np.allclose(kick_actions(KICK, ACTION_TIME, 12, 3), goals_stream)
