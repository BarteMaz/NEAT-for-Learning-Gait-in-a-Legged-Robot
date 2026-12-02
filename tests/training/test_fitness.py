"""Tests for the fitness functions (training/fitness.py).

Contract (agreed 2026-11-27, changed 2026-12-02 by the user: a fall costs `penalty`, two new functions):
- a FALL (trunk tilt) or a BODY_CONTACT (a part other than the toes on the ground) costs
  FitnessParams.penalty; a wall contact, the time limit or the (unused) goal cost nothing,
- `distance` = EpisodeMetrics.max_distance - penalty on a fall,
- `toes_total_path` = EpisodeMetrics.toes_path_length - penalty on a fall (fixed-trunk experiment),
- `episode_time` = EpisodeMetrics.duration - penalty on a fall (rewards staying up: learning to stand),
- `distance_and_time` = distance + episode_time, both as above; on a fall the penalty is therefore
  subtracted twice, once in each term,
- goal_bonus is not used by any function,
- FitnessFunction (enum with text values, used in the YAML) and the FITNESS registry: every
  FitnessFunction has a function in FITNESS,
- FitnessParams rejects a negative bonus or penalty.
The functions are pure, so these tests need no simulator.
"""

import pytest

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics
from neat_walking_robot.training.fitness import (
    FITNESS,
    FitnessFunction,
    FitnessParams,
    distance,
    distance_and_time,
    episode_time,
    toes_total_path,
)

T = 10.0
TOES = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
PENALTY = 1.0
PARAMS = FitnessParams(goal_bonus=2.0, penalty=PENALTY)
FALLS = [EndReason.FALL, EndReason.BODY_CONTACT]
NO_FALLS = [reason for reason in EndReason if reason not in FALLS]
ALL_FUNCTIONS = [distance, toes_total_path, episode_time, distance_and_time]


def metrics(max_distance: float, reason: EndReason, duration: float = T, toes_path_length: float = 0.0) -> EpisodeMetrics:
    return EpisodeMetrics(max_distance=max_distance, toes_path_length=toes_path_length,
                          duty_factor=dict.fromkeys(TOES, 0.6), touchdowns=dict.fromkeys(TOES, 10),
                          end_reason=reason, episode_length=T, duration=duration)


def test_every_end_reason_is_classified():
    """A new EndReason must be added on purpose to one of the two lists above."""
    assert set(FALLS) | set(NO_FALLS) == set(EndReason)
    assert {EndReason.WALL, EndReason.TIME_LIMIT} <= set(NO_FALLS)


# --- distance -------------------------------------------------------------------

@pytest.mark.parametrize("reason", NO_FALLS)
def test_distance_is_the_max_distance_without_a_fall(reason):
    assert distance(metrics(1.7, reason, duration=3.0), PARAMS) == pytest.approx(1.7)


@pytest.mark.parametrize("reason", FALLS)
def test_distance_loses_the_penalty_on_a_fall(reason):
    assert distance(metrics(1.7, reason, duration=3.0), PARAMS) == pytest.approx(1.7 - PENALTY)


def test_distance_ignores_duration_toes_path_and_bonus():
    m = metrics(1.7, EndReason.TIME_LIMIT, duration=4.0, toes_path_length=40.0)
    assert distance(m, FitnessParams(goal_bonus=50.0, penalty=PENALTY)) == pytest.approx(1.7)


def test_standing_still_scores_zero_distance():
    assert distance(metrics(0.0, EndReason.TIME_LIMIT), PARAMS) == 0.0


# --- toes path --------------------------------------------------------------------

@pytest.mark.parametrize("reason", NO_FALLS)
def test_toes_total_path_is_the_toes_path_without_a_fall(reason):
    m = metrics(0.3, reason, duration=3.0, toes_path_length=12.5)
    assert toes_total_path(m, PARAMS) == pytest.approx(12.5)


@pytest.mark.parametrize("reason", FALLS)
def test_toes_total_path_loses_the_penalty_on_a_fall(reason):
    m = metrics(0.3, reason, duration=3.0, toes_path_length=12.5)
    assert toes_total_path(m, PARAMS) == pytest.approx(12.5 - PENALTY)


def test_toes_total_path_ignores_distance_duration_and_bonus():
    m = metrics(3.0, EndReason.TIME_LIMIT, duration=4.0, toes_path_length=12.5)
    assert toes_total_path(m, FitnessParams(goal_bonus=50.0, penalty=PENALTY)) == pytest.approx(12.5)


# --- episode time -----------------------------------------------------------------

@pytest.mark.parametrize("reason", NO_FALLS)
def test_episode_time_is_the_duration_without_a_fall(reason):
    assert episode_time(metrics(1.7, reason, duration=3.0), PARAMS) == pytest.approx(3.0)


@pytest.mark.parametrize("reason", FALLS)
def test_episode_time_loses_the_penalty_on_a_fall(reason):
    assert episode_time(metrics(1.7, reason, duration=3.0), PARAMS) == pytest.approx(3.0 - PENALTY)


def test_standing_the_whole_episode_scores_the_episode_length():
    assert episode_time(metrics(0.0, EndReason.TIME_LIMIT, duration=T), PARAMS) == pytest.approx(T)


def test_staying_up_longer_scores_more():
    """The point of the function: a later fall beats an earlier one, standing to the end beats both."""
    early = episode_time(metrics(0.0, EndReason.BODY_CONTACT, duration=0.2), PARAMS)
    late = episode_time(metrics(0.0, EndReason.FALL, duration=5.0), PARAMS)
    full = episode_time(metrics(0.0, EndReason.TIME_LIMIT, duration=T), PARAMS)
    assert early < late < full


def test_episode_time_ignores_distance_toes_path_and_bonus():
    m = metrics(9.0, EndReason.TIME_LIMIT, duration=4.0, toes_path_length=40.0)
    assert episode_time(m, FitnessParams(goal_bonus=50.0, penalty=PENALTY)) == pytest.approx(4.0)


# --- distance and time ------------------------------------------------------------

@pytest.mark.parametrize("reason", list(EndReason))
def test_distance_and_time_is_the_sum_of_both_functions(reason):
    m = metrics(1.7, reason, duration=3.0, toes_path_length=40.0)
    assert distance_and_time(m, PARAMS) == pytest.approx(distance(m, PARAMS) + episode_time(m, PARAMS))


def test_distance_and_time_values():
    """Without a fall 1.7 + 3.0; on a fall the penalty is subtracted in both terms: 1.7 + 3.0 - 2 * penalty."""
    assert distance_and_time(metrics(1.7, EndReason.TIME_LIMIT, duration=3.0), PARAMS) == pytest.approx(4.7)
    assert distance_and_time(metrics(1.7, EndReason.FALL, duration=3.0), PARAMS) == pytest.approx(4.7 - 2 * PENALTY)


# --- shared --------------------------------------------------------------------------

@pytest.mark.parametrize("function", ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("reason", FALLS)
def test_zero_penalty_makes_a_fall_free(function, reason):
    free = FitnessParams(goal_bonus=2.0, penalty=0.0)
    fallen = metrics(1.7, reason, duration=3.0, toes_path_length=12.5)
    walked = metrics(1.7, EndReason.TIME_LIMIT, duration=3.0, toes_path_length=12.5)
    assert function(fallen, free) == pytest.approx(function(walked, free))


@pytest.mark.parametrize("function", ALL_FUNCTIONS, ids=lambda f: f.__name__)
def test_penalty_value_comes_from_the_params(function):
    """penalty 2.5 instead of 1.0 must change the fall score by the difference (a hard-coded 1 would not)."""
    m = metrics(1.7, EndReason.FALL, duration=3.0, toes_path_length=12.5)
    terms = 2 if function is distance_and_time else 1
    diff = function(m, PARAMS) - function(m, FitnessParams(goal_bonus=2.0, penalty=2.5))
    assert diff == pytest.approx(terms * 1.5)


def test_registry_maps_every_fitness_function():
    assert FITNESS[FitnessFunction.DISTANCE] is distance
    assert FITNESS[FitnessFunction.TOES_PATH] is toes_total_path
    assert FITNESS[FitnessFunction.TIME] is episode_time
    assert FITNESS[FitnessFunction.DISTANCE_AND_TIME] is distance_and_time
    assert set(FITNESS) == set(FitnessFunction)


@pytest.mark.parametrize(
    "value, member",
    [("distance", "DISTANCE"), ("toes_path", "TOES_PATH"), ("time", "TIME"), ("distance_and_time", "DISTANCE_AND_TIME")],
)
def test_yaml_names_of_the_fitness_functions(value, member):
    assert FitnessFunction(value) is FitnessFunction[member]


@pytest.mark.parametrize("field", ["goal_bonus", "penalty"])
def test_negative_params_are_rejected(field):
    with pytest.raises(ValueError):
        FitnessParams(**{"goal_bonus": 2.0, "penalty": 1.0, field: -0.1})


def test_zero_bonus_and_penalty_are_allowed():
    FitnessParams(goal_bonus=0.0, penalty=0.0)
