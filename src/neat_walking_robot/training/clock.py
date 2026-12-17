import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

# number of values the clock adds to the observation vector when it is switched on
CLOCK_OBSERVATION_SIZE = 2
# the phase within the period [cycles] is rounded to this many decimals, so that t = n * k * dt gives exactly
# the same values in every period (in floating point 3 * 21/60 % 1 is 0.050000000000000044, not 0.05)
_CYCLE_DECIMALS = 9


class ClockSignal(Enum):
    SIN_COS = "sin_cos"  # sin and cos of the phase: any phase shift is a linear combination of the two
    SQUARE = "square"  # signs of sin and cos: the same timing without the smooth shape


@dataclass(frozen=True, kw_only=True)
class ClockParams:
    signal: ClockSignal
    frequency: float  # [Hz]

    def __post_init__(self):
        if not isinstance(self.signal, ClockSignal):
            raise TypeError(f"signal must be a ClockSignal, got {self.signal!r}")
        if self.frequency <= 0:
            raise ValueError(f"frequency must be greater than 0, got {self.frequency}")


def clock_observation(params: ClockParams | None, t: float) -> np.ndarray:
    """Clock inputs of the network at time t [s] of the episode (phase 0 at the start).

    No values when the clock is switched off (params None), so the observation keeps its size.
    SIN_COS: [sin, cos] of the phase. SQUARE: +1 / -1 in the same halves of the period as the signs
    of sin and cos: the first value is +1 in the first half of the period, the second one is +1 in
    the first and the last quarter.
    """
    if params is None:
        return np.zeros(0)
    cycles = round((params.frequency * t) % 1.0, _CYCLE_DECIMALS) % 1.0
    if params.signal is ClockSignal.SQUARE:
        return np.array([
            1.0 if cycles < 0.5 else -1.0,
            1.0 if cycles < 0.25 or cycles >= 0.75 else -1.0,
        ])
    phase = 2 * math.pi * cycles
    return np.array([math.sin(phase), math.cos(phase)])
