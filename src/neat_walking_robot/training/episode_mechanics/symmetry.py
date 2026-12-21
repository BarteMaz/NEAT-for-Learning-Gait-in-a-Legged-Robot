"""Gait symmetry imposed by the structure of the controller (2026-12-18, series E2; supervisor's proposal).

The network drives only the leader leg FR (3 outputs: hip, thigh, calf). Every other leg repeats the
leader's actions with a delay of a fixed fraction of the clock period, so all four legs move with the same
pattern, shifted in phase. Joint angles are integrals of the velocity actions and all legs start from the
same pose, so delayed copies of the actions give delayed copies of the leg's motion.

The hip joints of A1 all turn about +x, so the same hip action moves a right and a left leg to opposite
sides of the body: the hip action is negated for the left legs (FL, RL) to mirror the motion.

Before a leg's delay has passed (start of the episode) it gets zero actions.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from neat_walking_robot.training.episode_mechanics.clock import ClockParams

LEGS = ("FR", "FL", "RR", "RL")  # order of the legs in the actions of Robot (3 joints each: hip, upper, lower)
LEFT_LEGS = ("FL", "RL")
MIRROR = np.array([-1.0, 1.0, 1.0])  # hip negated for a left leg
LEADER_OUTPUTS = 3


class SymmetryPattern(Enum):
    # phase of every leg behind FR, in clock periods
    TROT = "trot"  # diagonal pairs together
    PACE = "pace"  # pairs of one side together
    BOUND = "bound"  # front pair, then rear pair
    WALK = "walk"  # four-beat lateral-sequence walk


PHASES = {
    SymmetryPattern.TROT: {"FR": 0.0, "FL": 0.5, "RR": 0.5, "RL": 0.0},
    SymmetryPattern.PACE: {"FR": 0.0, "FL": 0.5, "RR": 0.0, "RL": 0.5},
    SymmetryPattern.BOUND: {"FR": 0.0, "FL": 0.0, "RR": 0.5, "RL": 0.5},
    SymmetryPattern.WALK: {"FR": 0.0, "FL": 0.5, "RR": 0.75, "RL": 0.25},
}


@dataclass(frozen=True, kw_only=True)
class SymmetryParams:
    pattern: SymmetryPattern

    def __post_init__(self):
        if not isinstance(self.pattern, SymmetryPattern):
            raise TypeError(f"pattern must be a SymmetryPattern, got {self.pattern!r}")


def period_in_actions(clock: ClockParams, action_time: float) -> int:
    """Clock period in actions; it must be a whole number, otherwise the delays would not be exact."""
    actions = 1.0 / (clock.frequency * action_time)
    if abs(actions - round(actions)) > 1e-9:
        raise ValueError(f"the clock period is {actions:g} actions, not a whole number: choose another frequency")
    return round(actions)


class SymmetryExpander:
    """Turns the 3 actions of the leader leg into the 12 actions of the robot, one call per action."""

    def __init__(self, params: SymmetryParams, clock: ClockParams | None, action_time: float):
        if clock is None:
            raise ValueError("symmetry needs the clock: the phase delays are fractions of its period")
        period = period_in_actions(clock, action_time)
        self.delays = {leg: round(phase * period) % period for leg, phase in PHASES[params.pattern].items()}
        self._history: deque = deque(maxlen=max(self.delays.values()) + 1)

    def __call__(self, leader_actions) -> np.ndarray:
        leader = np.asarray(leader_actions, dtype=float)
        if leader.shape != (LEADER_OUTPUTS,):
            raise ValueError(f"the leader leg takes {LEADER_OUTPUTS} actions, got {leader.shape}")
        self._history.appendleft(leader)
        actions = []
        for leg in LEGS:
            delay = self.delays[leg]
            action = self._history[delay] if delay < len(self._history) else np.zeros(LEADER_OUTPUTS)
            actions.append(action * MIRROR if leg in LEFT_LEGS else action)
        return np.concatenate(actions)
