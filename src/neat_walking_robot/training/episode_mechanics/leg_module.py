"""One small network for one leg, called four times per action (2026-12-27; supervisor's recommendation).

Unlike episode_mechanics/symmetry.py (the network drives FR and the other legs replay its actions later, without
feedback of their own), every leg here gets its own output computed from its own state, with shared weights:

    inputs (13): the leg's 3 joint angles and 3 joint velocities (hip, thigh, calf), roll, pitch, contact of its toe,
                 direction to the goal (forward, sideways), clock (sin, cos) shifted by the leg's phase
    outputs (3): hip, thigh, calf of that leg

Phases come from symmetry.PHASES (trot: FR and RL together, FL and RR half a period behind).

Mirroring: the hips of A1 all turn about +x, so the same hip angle moves a left and a right leg to opposite sides of
the body. The network works with the left leg as the model; for the right legs (FR, RR) the hip output is negated and
so is every input that changes sign in the mirror image: hip angle and velocity, roll and the sideways part of the
goal direction. The hip angle must therefore be relative to the rest position (center_joint_positions, rest 0).
"""

import math
from dataclasses import dataclass

import numpy as np

from neat_walking_robot.training.episode_mechanics.symmetry import (
    LEGS,
    PHASES,
    SymmetryPattern,
)

RIGHT_LEGS = ("FR", "RR")
LEG_INPUTS = 13
LEG_OUTPUTS = 3
# observation of run_episode: 12 joint angles, 12 joint velocities, roll, pitch, 4 toe contacts, goal (2), clock (2)
FULL_OBSERVATION = 34
_ROLL, _PITCH, _CONTACTS, _FORWARD, _SIDEWAYS, _SIN, _COS = 24, 25, 26, 30, 31, 32, 33


@dataclass(frozen=True, kw_only=True)
class LegModuleParams:
    pattern: SymmetryPattern

    def __post_init__(self):
        if not isinstance(self.pattern, SymmetryPattern):
            raise TypeError(f"pattern must be a SymmetryPattern, got {self.pattern!r}")


def leg_observation(observation: np.ndarray, leg: str, pattern: SymmetryPattern) -> list[float]:
    """The 13 inputs of the network for one leg, from the full observation of the episode."""
    if len(observation) != FULL_OBSERVATION:
        raise ValueError(f"the leg module takes {FULL_OBSERVATION} values (with goal and clock), got {len(observation)}")
    i = LEGS.index(leg)
    side = -1.0 if leg in RIGHT_LEGS else 1.0
    hip, thigh, calf = observation[3 * i:3 * i + 3]
    hip_velocity, thigh_velocity, calf_velocity = observation[12 + 3 * i:12 + 3 * i + 3]
    # clock of a leg `delay` behind: sin and cos of (phase - delay)
    delay = 2 * math.pi * PHASES[pattern][leg]
    sin, cos = observation[_SIN], observation[_COS]
    return [float(value) for value in (
        side * hip, thigh, calf,
        side * hip_velocity, thigh_velocity, calf_velocity,
        side * observation[_ROLL], observation[_PITCH],
        observation[_CONTACTS + i],
        observation[_FORWARD], side * observation[_SIDEWAYS],
        sin * math.cos(delay) - cos * math.sin(delay), cos * math.cos(delay) + sin * math.sin(delay),
    )]


class LegModulePolicy:
    """Policy of the whole robot (34 values -> 12 actions) made of one network for one leg."""

    def __init__(self, net, params: LegModuleParams):
        self.net = net
        self.params = params

    def __call__(self, observation: np.ndarray) -> list[float]:
        actions = []
        for leg in LEGS:
            hip, thigh, calf = self.net.activate(leg_observation(observation, leg, self.params.pattern))
            actions += [-hip if leg in RIGHT_LEGS else hip, thigh, calf]
        return actions
