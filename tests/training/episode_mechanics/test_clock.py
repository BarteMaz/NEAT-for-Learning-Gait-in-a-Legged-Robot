"""Tests for the clock inputs of the network (training/clock.py; 2026-12-17).

Contract:
- ClockParams(signal, frequency): frequency > 0 [Hz] (ValueError) and signal a ClockSignal, not its text (TypeError),
- clock_observation(None, t) has no values: without the clock the observation keeps its size,
- SIN_COS: [sin, cos] of the phase 2*pi*f*t (phase 0 at t = 0, the start of the episode),
- SQUARE: the first value is +1 in the first half of every period and -1 in the second; the second
  value is +1 in the first and the last quarter and -1 in the middle half (the signs of sin and cos),
- at the times of the episode loop (t = n * k * dt) both signals repeat exactly (bit for bit) every
  period when the period is a whole number of actions (480 Hz physics, k = 8: 3 Hz = 20 actions,
  1.5 Hz = 40 actions).
"""

import math

import numpy as np
import pytest

from neat_walking_robot.training.episode_mechanics.clock import (
    CLOCK_OBSERVATION_SIZE,
    ClockParams,
    ClockSignal,
    clock_observation,
)

DT, K = 1 / 480, 8  # physics and actions as in the training configs


def action_times(n: int) -> list[float]:
    """Times of the first n actions as the episode loop computes them."""
    return [i * K * DT for i in range(n)]


@pytest.mark.parametrize("frequency", [0.0, -1.5])
def test_frequency_must_be_positive(frequency):
    with pytest.raises(ValueError, match="frequency"):
        ClockParams(signal=ClockSignal.SIN_COS, frequency=frequency)


def test_signal_must_be_the_enum_not_its_text():
    with pytest.raises(TypeError, match="signal"):
        ClockParams(signal="sin_cos", frequency=3.0)


def test_without_the_clock_there_are_no_values():
    assert clock_observation(None, 1.23).shape == (0,)


@pytest.mark.parametrize("t", [0.0, 0.05, 1 / 12, 0.2, 1 / 6, 0.31, 7.77])
def test_sin_cos_is_the_phase_of_the_frequency(t):
    clock = ClockParams(signal=ClockSignal.SIN_COS, frequency=3.0)
    phase = 2 * math.pi * 3.0 * t
    values = clock_observation(clock, t)
    assert values.shape == (CLOCK_OBSERVATION_SIZE,)
    assert values == pytest.approx([math.sin(phase), math.cos(phase)], abs=1e-9)


def test_square_has_the_signs_of_sin_and_cos():
    clock = ClockParams(signal=ClockSignal.SQUARE, frequency=3.0)
    values = np.array([clock_observation(clock, t) for t in action_times(20)])  # one period
    assert values[:, 0].tolist() == [1.0] * 10 + [-1.0] * 10
    assert values[:, 1].tolist() == [1.0] * 5 + [-1.0] * 10 + [1.0] * 5


@pytest.mark.parametrize("signal", list(ClockSignal))
@pytest.mark.parametrize("frequency, period", [(3.0, 20), (1.5, 40)])
def test_values_repeat_exactly_every_period(signal, frequency, period):
    clock = ClockParams(signal=signal, frequency=frequency)
    values = np.array([clock_observation(clock, t) for t in action_times(10 * period)])
    assert np.array_equal(values[period:], values[:-period])
