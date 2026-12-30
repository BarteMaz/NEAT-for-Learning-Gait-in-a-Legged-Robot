"""End of the episode when the trunk stays too low (2026-12-27; supervisor's recommendation).

The tilt of the trunk alone does not catch walking in a crouch or on the knees. Here the episode ends once the
trunk has been lower than `fraction` of its standing height for `time` seconds without a break. The standing
height is measured in the same episode, after the robot's reset, so it needs no constant for the robot.
"""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class LowTrunkParams:
    fraction: float  # of the standing height, in (0, 1)
    time: float  # [s] without a break below that height

    def __post_init__(self):
        if not 0 < self.fraction < 1:
            raise ValueError(f"fraction must be in (0, 1), got {self.fraction}")
        if self.time <= 0:
            raise ValueError(f"time must be greater than 0, got {self.time}")


class LowTrunkDetector:
    """One per episode: update() after every action, True once the trunk has been low for long enough."""

    def __init__(self, params: LowTrunkParams | None, standing_height: float, action_time: float):
        self.enabled = params is not None
        if self.enabled:
            self.lowest_height = params.fraction * standing_height
            self.actions = max(1, round(params.time / action_time))
        self._low_actions = 0

    def update(self, height: float) -> bool:
        if not self.enabled:
            return False
        self._low_actions = self._low_actions + 1 if height < self.lowest_height else 0
        return self._low_actions >= self.actions
