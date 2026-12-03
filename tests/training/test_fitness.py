"""Tests for the fitness functions (training/fitness.py).

Contract (agreed 2026-11-27, changed 2026-12-03: no fall penalty, F1 and F2 added, FitnessParams
holds only time_weight):
- no function depends on how the episode ended: a fall (FALL, BODY_CONTACT), a wall contact and
  the time limit are scored the same way (a fall shortens `duration`, that is its only cost),
- `distance` (F0) = EpisodeMetrics.max_distance,
- `toes_total_path` = EpisodeMetrics.toes_path_length (fixed-trunk experiment),
- `episode_time` = EpisodeMetrics.duration,
- `distance_and_time` = max_distance + duration,
- `distance_x_survival` (F1) = max_distance * duration / episode_length: the distance
  weighted by the fraction of the episode survived; equal to the distance when the robot lasts the
  whole episode, 0 when it does not move or falls at once,
- `distance_plus_time` (F2) = max_distance + time_weight * duration, time_weight read
  from FitnessParams (in the YAML of the 2026-12-03 series: 0.05 m/s),
- FitnessFunction (enum with text values, used in the YAML) and the FITNESS registry: every
  FitnessFunction has a function in FITNESS and every value is a str (a trailing comma would make
  it a tuple that the YAML name no longer matches),
- FitnessParams has the single field time_weight >= 0 (goal_bonus and penalty were removed).
The functions are pure, so these tests need no simulator.
"""

import dataclasses

import pytest

from neat_walking_robot.training.episode import EndReason, EpisodeMetrics
from neat_walking_robot.training.fitness import (
    FITNESS,
    FitnessFunction,
    FitnessParams,
    distance,
    distance_and_time,
    episode_time,
    distance_x_survival,
    distance_plus_time,
    toes_total_path,
)

T = 30.0  # episode length, as in the 2026-12-03 series
TOES = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
WEIGHT = 0.05
PARAMS = FitnessParams(time_weight=WEIGHT)
ALL_FUNCTIONS = [distance, toes_total_path, episode_time, distance_and_time, distance_x_survival, distance_plus_time]


def metrics(max_distance: float, duration: float = T, reason: EndReason = EndReason.TIME_LIMIT,
            toes_path_length: float = 0.0, episode_length: float = T) -> EpisodeMetrics:
    return EpisodeMetrics(max_distance=max_distance, toes_path_length=toes_path_length,
                          duty_factor=dict.fromkeys(TOES, 0.6), touchdowns=dict.fromkeys(TOES, 10),
                          end_reason=reason, episode_length=episode_length, duration=duration)


# --- shared: the end reason costs nothing ---------------------------------------------

@pytest.mark.parametrize("function", ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("reason", list(EndReason))
def test_no_function_depends_on_the_end_reason(function, reason):
    """Same numbers, different end reason: same score (there is no fall penalty any more)."""
    ended = metrics(1.7, duration=3.0, reason=reason, toes_path_length=12.5)
    reference = metrics(1.7, duration=3.0, reason=EndReason.TIME_LIMIT, toes_path_length=12.5)
    assert function(ended, PARAMS) == pytest.approx(function(reference, PARAMS))


# --- the older functions ----------------------------------------------------------------

def test_distance_is_the_max_distance_only():
    m = metrics(1.7, duration=4.0, toes_path_length=40.0)
    assert distance(m, PARAMS) == pytest.approx(1.7)
    assert distance(m, FitnessParams(time_weight=3.0)) == pytest.approx(1.7)


def test_toes_total_path_is_the_toes_path_only():
    m = metrics(3.0, duration=4.0, toes_path_length=12.5)
    assert toes_total_path(m, PARAMS) == pytest.approx(12.5)


def test_episode_time_is_the_duration_only():
    m = metrics(9.0, duration=4.0, toes_path_length=40.0)
    assert episode_time(m, PARAMS) == pytest.approx(4.0)


def test_distance_and_time_is_the_plain_sum():
    """1 m and 1 s weigh the same, independent of time_weight (that is F2's job)."""
    m = metrics(1.7, duration=3.0, toes_path_length=40.0)
    assert distance_and_time(m, PARAMS) == pytest.approx(4.7)
    assert distance_and_time(m, FitnessParams(time_weight=3.0)) == pytest.approx(4.7)


# --- F1: distance weighted by survival -------------------------------------------------

@pytest.mark.parametrize("d, duration, expected", [
    (6.0, 30.0, 6.0),      # whole episode: the distance itself
    (6.0, 15.0, 3.0),      # half the episode: half the distance
    (3.0, 10.0, 1.0),      # 3 m, then a fall after 10 s
    (0.8, 0.6, 0.016),     # a lunge forward and a fall
    (0.0, 30.0, 0.0),      # standing still for the whole episode
])
def test_fitness_1_values(d, duration, expected):
    assert distance_x_survival(metrics(d, duration=duration), PARAMS) == pytest.approx(expected)


def test_fitness_1_divides_by_the_episode_length_from_the_metrics():
    """Not a hard-coded 30 s: a 20 s episode lasted to the end scores the full distance."""
    assert distance_x_survival(metrics(4.0, duration=20.0, episode_length=20.0), PARAMS) == pytest.approx(4.0)
    assert distance_x_survival(metrics(4.0, duration=10.0, episode_length=20.0), PARAMS) == pytest.approx(2.0)


def test_fitness_1_ignores_toes_path_and_time_weight():
    m = metrics(2.0, duration=15.0, toes_path_length=99.0)
    assert distance_x_survival(m, PARAMS) == pytest.approx(distance_x_survival(m, FitnessParams(time_weight=7.0)))
    assert distance_x_survival(m, PARAMS) == pytest.approx(1.0)


def test_fitness_1_is_a_product_not_a_sum():
    """Doubling the distance or the duration doubles the score (relative trade-off)."""
    base = distance_x_survival(metrics(1.0, duration=5.0), PARAMS)
    assert distance_x_survival(metrics(2.0, duration=5.0), PARAMS) == pytest.approx(2 * base)
    assert distance_x_survival(metrics(1.0, duration=10.0), PARAMS) == pytest.approx(2 * base)


def test_fitness_1_ranks_the_cases_from_the_design():
    """Table of 2026-12-03: lunge < crouch < walk 3 m and fall < slow walk < walk."""
    lunge = distance_x_survival(metrics(0.8, duration=0.6), PARAMS)
    crouch = distance_x_survival(metrics(0.18, duration=30.0), PARAMS)
    short_walk = distance_x_survival(metrics(3.0, duration=10.0), PARAMS)
    slow_walk = distance_x_survival(metrics(6.0, duration=30.0), PARAMS)
    walk = distance_x_survival(metrics(15.0, duration=30.0), PARAMS)
    assert lunge < crouch < short_walk < slow_walk < walk


# --- F2: distance plus weighted time --------------------------------------------------

@pytest.mark.parametrize("d, duration, expected", [
    (0.18, 30.0, 1.68),    # crouch: 30 s are worth 1.5 m
    (0.8, 0.6, 0.83),      # lunge and fall
    (3.0, 10.0, 3.5),      # 3 m, fall after 10 s
    (15.0, 30.0, 16.5),    # walk at 0.5 m/s
])
def test_fitness_2_values(d, duration, expected):
    assert distance_plus_time(metrics(d, duration=duration), PARAMS) == pytest.approx(expected)


def test_fitness_2_time_weight_comes_from_the_params():
    """A hard-coded 0.05 would give the same score for both weights."""
    m = metrics(2.0, duration=10.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.2)) == pytest.approx(4.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.2)) - distance_plus_time(m, PARAMS) == pytest.approx(1.5)


def test_fitness_2_with_zero_weight_is_the_distance_and_with_weight_one_the_old_sum():
    m = metrics(1.7, duration=3.0, toes_path_length=40.0)
    assert distance_plus_time(m, FitnessParams(time_weight=0.0)) == pytest.approx(distance(m, PARAMS))
    assert distance_plus_time(m, FitnessParams(time_weight=1.0)) == pytest.approx(distance_and_time(m, PARAMS))


def test_fitness_2_ignores_the_toes_path_and_the_episode_length():
    """Absolute trade-off: time_weight * duration, not a fraction of the episode."""
    m1 = metrics(2.0, duration=10.0, toes_path_length=0.0, episode_length=30.0)
    m2 = metrics(2.0, duration=10.0, toes_path_length=99.0, episode_length=20.0)
    assert distance_plus_time(m1, PARAMS) == pytest.approx(distance_plus_time(m2, PARAMS)) == pytest.approx(2.5)


def test_fitness_2_ranks_the_cases_from_the_design():
    lunge = distance_plus_time(metrics(0.8, duration=0.6), PARAMS)
    crouch = distance_plus_time(metrics(0.18, duration=30.0), PARAMS)
    short_walk = distance_plus_time(metrics(3.0, duration=10.0), PARAMS)
    walk = distance_plus_time(metrics(15.0, duration=30.0), PARAMS)
    assert lunge < crouch < short_walk < walk


# --- registry, YAML names, params -----------------------------------------------------

def test_registry_maps_every_fitness_function():
    assert FITNESS[FitnessFunction.DISTANCE] is distance
    assert FITNESS[FitnessFunction.TOES_PATH] is toes_total_path
    assert FITNESS[FitnessFunction.TIME] is episode_time
    assert FITNESS[FitnessFunction.DISTANCE_AND_TIME] is distance_and_time
    assert FITNESS[FitnessFunction.F1] is distance_x_survival
    assert FITNESS[FitnessFunction.F2] is distance_plus_time
    assert set(FITNESS) == set(FitnessFunction)


@pytest.mark.parametrize("member", list(FitnessFunction), ids=lambda m: m.name)
def test_every_enum_value_is_a_string(member):
    """`NAME = "value",` (trailing comma) makes the value a tuple: the YAML name and old pickles break."""
    assert isinstance(member.value, str)


@pytest.mark.parametrize("value, member", [
    ("distance", "DISTANCE"),
    ("toes_path", "TOES_PATH"),
    ("time", "TIME"),
    ("distance_and_time", "DISTANCE_AND_TIME"),   # name used by the pickles of the 2026-12-02 runs
    ("distance_x_survival", "F1"),
    ("distance_plus_time", "F2"),
])
def test_yaml_names_of_the_fitness_functions(value, member):
    assert FitnessFunction(value) is FitnessFunction[member]


def test_fitness_params_has_only_the_time_weight():
    assert [f.name for f in dataclasses.fields(FitnessParams)] == ["time_weight"]
    with pytest.raises(TypeError):
        FitnessParams(time_weight=0.05, penalty=1.0)


def test_negative_time_weight_is_rejected():
    with pytest.raises(ValueError):
        FitnessParams(time_weight=-0.01)


def test_zero_time_weight_is_allowed():
    FitnessParams(time_weight=0.0)
