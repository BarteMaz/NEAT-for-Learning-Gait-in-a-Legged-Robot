"""Tests for the symmetry imposed by the controller (training/symmetry.py, 2026-12-18).

Contract:
- the policy gives 3 actions of the leader leg FR (hip, upper, lower); the expander returns the 12 actions
  of the robot in its joint order (FR, FL, RR, RL; hip, upper, lower each),
- every leg repeats the leader's actions delayed by round(phase * period) actions, the period being the
  clock period in actions (it must be a whole number, otherwise ValueError); before its delay has passed a
  leg gets zeros,
- trot: FL and RR half a period behind, RL in phase with FR; the hip action is negated for the left legs
  (FL, RL), upper and lower are not,
- symmetry without the clock fails (ValueError); the leader's actions must be exactly 3 values.
"""
import numpy as np
import pytest

from neat_walking_robot.robot import A1_ROBOT_SPEC
from neat_walking_robot.training.episode_mechanics.clock import ClockParams, ClockSignal
from neat_walking_robot.training.episode_mechanics.symmetry import (
    LEGS,
    PHASES,
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
    period_in_actions,
)

ACTION_TIME = 8 / 480
CLOCK = ClockParams(signal=ClockSignal.SIN_COS, frequency=3.0)  # 20 actions per period
TROT = SymmetryParams(pattern=SymmetryPattern.TROT)


def leader(n: int) -> np.ndarray:
    """Distinct actions for every call, so a delay of d actions is visible."""
    return np.array([0.01 * n + 0.001, 0.02 * n + 0.002, -0.03 * n - 0.003])


def legs(actions: np.ndarray) -> dict:
    return {leg: actions[3 * i:3 * i + 3] for i, leg in enumerate(LEGS)}


def test_legs_are_in_the_joint_order_of_the_robot():
    names = list(A1_ROBOT_SPEC.rest_position)
    hips = [name for name in names if name.endswith("_hip_joint")]
    assert [name.split("_")[0] for name in hips] == list(LEGS)


@pytest.mark.parametrize("frequency, actions", [(3.0, 20), (1.5, 40), (6.0, 10)])
def test_period_in_actions(frequency, actions):
    assert period_in_actions(ClockParams(signal=ClockSignal.SQUARE, frequency=frequency), ACTION_TIME) == actions


def test_period_that_is_not_a_whole_number_of_actions_fails():
    with pytest.raises(ValueError, match="whole number"):
        period_in_actions(ClockParams(signal=ClockSignal.SQUARE, frequency=7.0), ACTION_TIME)


def test_symmetry_needs_the_clock():
    with pytest.raises(ValueError, match="clock"):
        SymmetryExpander(TROT, None, ACTION_TIME)


def test_pattern_must_be_an_enum_member():
    with pytest.raises(TypeError):
        SymmetryParams(pattern="trot")


@pytest.mark.parametrize("shape", [(12,), (2,), (4,)])
def test_leader_takes_exactly_three_actions(shape):
    with pytest.raises(ValueError, match="3 actions"):
        SymmetryExpander(TROT, CLOCK, ACTION_TIME)(np.zeros(shape))


def test_trot_delays_are_half_a_period_for_fl_and_rr_and_none_for_rl():
    assert SymmetryExpander(TROT, CLOCK, ACTION_TIME).delays == {"FR": 0, "FL": 10, "RR": 10, "RL": 0}


@pytest.mark.parametrize("pattern", list(SymmetryPattern), ids=lambda m: m.name)
def test_every_leg_repeats_the_leader_with_its_delay_and_mirrored_hip_on_the_left(pattern):
    expander = SymmetryExpander(SymmetryParams(pattern=pattern), CLOCK, ACTION_TIME)
    mirror = {"FR": [1, 1, 1], "FL": [-1, 1, 1], "RR": [1, 1, 1], "RL": [-1, 1, 1]}
    for n in range(65):  # more than 3 periods: the history must not lose the delayed actions
        out = legs(expander(leader(n)))
        for leg in LEGS:
            delay = round(PHASES[pattern][leg] * 20) % 20
            expected = leader(n - delay) * mirror[leg] if n >= delay else np.zeros(3)
            assert np.array_equal(out[leg], expected), (pattern, leg, n)


def test_output_is_the_twelve_actions_of_the_robot():
    out = SymmetryExpander(TROT, CLOCK, ACTION_TIME)(np.array([0.5, -0.2, 0.3]))
    assert out.shape == (12,)
    assert np.array_equal(out, [0.5, -0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.2, 0.3])


def test_a_new_expander_starts_with_an_empty_history():
    first = SymmetryExpander(TROT, CLOCK, ACTION_TIME)
    for n in range(30):
        first(leader(n))
    fresh = legs(SymmetryExpander(TROT, CLOCK, ACTION_TIME)(leader(0)))
    assert np.array_equal(fresh["FL"], np.zeros(3))
