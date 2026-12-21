"""Random kick at the start of an episode (2026-12-18, standing stage of series E2).

For the first `duration` seconds the robot does not get the policy's actions but random joint velocities,
drawn anew for every action and joint from U(-velocity, velocity) (fractions of the maximum joint velocity,
like the actions of the network). The joints take a random walk away from the standing pose, so a network
that only outputs a constant cannot get back: it has to feed the joint angles back into its actions.

The kick is drawn from the goal seed of the episode (a stream of its own, independent of the goals), so it
changes from generation to generation with `new_goals_every_generation` and is the same in every replay.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, kw_only=True)
class KickParams:
    duration: float  # [s]
    velocity: float  # largest random action, as a fraction of the maximum joint velocity, in (0, 1]

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError(f"duration must be greater than 0, got {self.duration}")
        if not 0 < self.velocity <= 1:
            raise ValueError(f"velocity must be in (0, 1], got {self.velocity}")


def kick_actions(params: KickParams | None, action_time: float, joints: int, seed: int) -> np.ndarray:
    """Actions of the kick, one row per action (round(duration / action_time) rows); none without a kick."""
    if params is None:
        return np.zeros((0, joints))
    rng = np.random.default_rng([seed, 1])  # a stream of its own: the goals use default_rng(seed)
    return rng.uniform(-params.velocity, params.velocity, size=(round(params.duration / action_time), joints))
