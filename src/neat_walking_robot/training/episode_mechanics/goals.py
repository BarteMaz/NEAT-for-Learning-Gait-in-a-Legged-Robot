import math
from dataclasses import dataclass

import numpy as np

# number of values the goal adds to the observation vector
GOAL_OBSERVATION_SIZE = 2

# (2026-12-21) phase of an action with a hold at every goal: walking towards a goal, or holding at a reached goal
# with the base inside hold_radius of it at the end of the action, or outside
WALKING, HOLD_INSIDE, HOLD_OUTSIDE = 0, 1, 2

# rejection sampling within the allowed turn before falling back to the smallest feasible turn
_MAX_TRIES = 100
# directions checked by the fallback (0.5 degree apart)
_FALLBACK_DIRECTIONS = 720


@dataclass(frozen=True, kw_only=True)
class GoalParams:
    distance: float  # distance between consecutive goals [m]
    max_turn_angle: float  # largest turn between consecutive segments [rad], 0 = straight line, pi = any direction
    reach_radius: float = 0.3  # a goal counts as reached when the base is this close to it [m]
    wall_margin: float = 1.0  # smallest distance between a goal and the fence [m]
    new_goals_every_generation: bool = False
    # (2026-12-21) after reaching a goal the robot gets no direction ([0, 0]) for hold_time seconds and should stand
    # within hold_radius of it; only then the next goal appears. 0 = no hold (the next goal at once, as before)
    hold_time: float = 0.0  # [s]
    hold_radius: float = 0.5  # [m]

    def __post_init__(self):
        if self.distance <= 0:
            raise ValueError(f"distance must be greater than 0, got {self.distance}")
        if not 0 < self.reach_radius < self.distance:
            raise ValueError(f"reach_radius must be in (0, distance), got {self.reach_radius}")
        if not 0 <= self.max_turn_angle <= math.pi:
            raise ValueError(f"max_turn_angle must be in [0, pi], got {self.max_turn_angle}")
        if self.wall_margin < 0:
            raise ValueError(f"wall_margin must be >= 0, got {self.wall_margin}")
        if self.hold_time < 0:
            raise ValueError(f"hold_time must be >= 0, got {self.hold_time}")
        if self.hold_radius <= 0:
            raise ValueError(f"hold_radius must be greater than 0, got {self.hold_radius}")


class GoalTracker:
    """Current goal of an episode: places the goals, gives the observation and measures progress.

    Usage in an episode: reset() once after the robot's reset, observation() before every action,
    update() after the physics steps of every action.

    With params.hold_time > 0 (2026-12-21) a reached goal stays the current goal for round(hold_time / action_time)
    more actions (the hold): the observation is [0, 0], there is no progress and phase() tells whether the base is
    within hold_radius of the goal; the next goal is placed after the last action of the hold.
    """

    def __init__(self, params: GoalParams, arena_size: tuple[float, float], action_time: float | None = None):
        track_length, track_width = arena_size
        self.params = params
        if params.hold_time > 0 and action_time is None:
            raise ValueError("a hold at the goals needs the action time")
        self.hold_actions = 0 if params.hold_time == 0 else max(1, round(params.hold_time / action_time))
        self.holding = False
        self._hold_left = 0
        # goals are allowed in |x| <= x_limit, |y| <= y_limit
        self._x_limit = track_length / 2 - params.wall_margin
        self._y_limit = track_width / 2 - params.wall_margin
        if self._x_limit <= 0 or self._y_limit <= 0:
            raise ValueError(f"wall_margin {params.wall_margin} leaves no room for goals in an arena of {arena_size}")
        # from any point of the allowed rectangle, the direction along x towards the farther side
        # leaves at least x_limit of room (y_limit along y), so a feasible goal always exists
        if params.distance > min(self._x_limit, self._y_limit):
            raise ValueError(
                f"distance {params.distance} is larger than {min(self._x_limit, self._y_limit)} "
                f"(half of the allowed area's shorter side): a feasible goal is not guaranteed"
            )
        self._rng: np.random.Generator | None = None
        self._direction = 0.0  # direction of the last segment [rad]
        self._previous_distance = 0.0
        self.goals: list[tuple[float, float]] = []  # every goal placed in the episode, the current one last
        self.goals_reached = 0

    @property
    def goal(self) -> tuple[float, float]:
        if not self.goals:
            raise RuntimeError("GoalTracker.reset() must be called before use")
        return self.goals[-1]

    def reset(self, start: tuple[float, float], heading: float, seed: int) -> None:
        """New episode: the same seed, start and heading always give the same goals."""
        if not self._inside(start[0], start[1]):
            raise ValueError(f"start {start} lies outside the area allowed for goals")
        self._rng = np.random.default_rng(seed)
        self._direction = heading
        self.goals = []
        self.goals_reached = 0
        self.holding = False
        self._hold_left = 0
        self._place_next_goal(start)
        self._previous_distance = self._distance_to_goal(start[0], start[1])

    def observation(self, x: float, y: float, yaw: float) -> np.ndarray:
        """Unit vector from the base to the goal in the body's horizontal frame (x forward, y left); [0, 0]
        during a hold."""
        if self.holding:
            return np.zeros(GOAL_OBSERVATION_SIZE)
        goal_x, goal_y = self.goal
        dx, dy = goal_x - x, goal_y - y
        # rotate the world vector by -yaw: only the heading counts, roll and pitch do not
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        left = -math.sin(yaw) * dx + math.cos(yaw) * dy
        norm = math.hypot(forward, left)
        if norm == 0.0:
            return np.zeros(GOAL_OBSERVATION_SIZE)
        return np.array([forward / norm, left / norm])

    def update(self, x: float, y: float) -> tuple[float, bool]:
        """Progress towards the goal active during the last action [m] and whether it was reached.

        Progress is the decrease of the distance to that goal (negative when moving away). A reached
        goal is replaced by the next one only after the progress is measured, so switching goals
        does not count as moving away. During a hold the progress is 0 and nothing is reached; after the last
        action of the hold the next goal is placed.
        """
        if self.holding:
            self._hold_left -= 1
            if self._hold_left == 0:
                self.holding = False
                self._place_next_goal(self.goal)
                self._previous_distance = self._distance_to_goal(x, y)
            return 0.0, False
        distance = self._distance_to_goal(x, y)
        progress = self._previous_distance - distance
        reached = distance <= self.params.reach_radius
        if reached:
            self.goals_reached += 1
            if self.hold_actions > 0:
                self.holding, self._hold_left = True, self.hold_actions
                return progress, reached
            self._place_next_goal(self.goal)
            distance = self._distance_to_goal(x, y)
        self._previous_distance = distance
        return progress, reached

    def phase(self, holding: bool, x: float, y: float) -> int:
        """Phase of an action that was taken while `holding` (holding before the action), with the base at x, y
        after it: WALKING, or HOLD_INSIDE / HOLD_OUTSIDE of hold_radius around the held goal."""
        if not holding:
            return WALKING
        held = self.goals[-2] if not self.holding else self.goal  # after the last hold action the next goal is placed
        inside = math.hypot(held[0] - x, held[1] - y) <= self.params.hold_radius
        return HOLD_INSIDE if inside else HOLD_OUTSIDE

    def _distance_to_goal(self, x: float, y: float) -> float:
        goal_x, goal_y = self.goal
        return math.hypot(goal_x - x, goal_y - y)

    def _inside(self, x: float, y: float) -> bool:
        return abs(x) <= self._x_limit and abs(y) <= self._y_limit

    def _candidate(self, origin: tuple[float, float], direction: float) -> tuple[float, float]:
        d = self.params.distance
        return origin[0] + d * math.cos(direction), origin[1] + d * math.sin(direction)

    def _place_next_goal(self, origin: tuple[float, float]) -> None:
        alpha = self.params.max_turn_angle
        tries = 1 if alpha == 0 else _MAX_TRIES
        for _ in range(tries):
            direction = self._direction + self._rng.uniform(-alpha, alpha)
            goal = self._candidate(origin, direction)
            if self._inside(*goal):
                break
        else:
            direction = self._smallest_feasible_turn(origin)
            goal = self._candidate(origin, direction)
        self._direction = direction
        self.goals.append(goal)

    def _smallest_feasible_turn(self, origin: tuple[float, float]) -> float:
        # turns ordered by size: 0, +step, -step, +2 step, ...; a tie in size goes to a random side
        step = 2 * math.pi / _FALLBACK_DIRECTIONS
        side = 1 if self._rng.random() < 0.5 else -1
        if self._inside(*self._candidate(origin, self._direction)):
            return self._direction
        for i in range(1, _FALLBACK_DIRECTIONS // 2 + 1):
            for sign in (side, -side):
                direction = self._direction + sign * i * step
                if self._inside(*self._candidate(origin, direction)):
                    return direction
        # unreachable while distance <= min(x_limit, y_limit), checked in __init__
        raise RuntimeError(f"no feasible goal from {origin}")


class NoGoal:
    """Goal task switched off: the observation is [0, 0] and there is never any progress."""

    def __init__(self):
        self.goals: list[tuple[float, float]] = []
        self.goals_reached = 0
        self.holding = False

    def reset(self, start: tuple[float, float], heading: float, seed: int) -> None:
        pass

    def observation(self, x: float, y: float, yaw: float) -> np.ndarray:
        return np.zeros(GOAL_OBSERVATION_SIZE)

    def update(self, x: float, y: float) -> tuple[float, bool]:
        return 0.0, False

    def phase(self, holding: bool, x: float, y: float) -> int:
        return WALKING


def create_goal_tracker(params: GoalParams | None, arena_size: tuple[float, float],
                        action_time: float | None = None) -> GoalTracker | NoGoal:
    """GoalTracker for the given parameters, NoGoal when the task is switched off (params None)."""
    if params is None:
        return NoGoal()
    return GoalTracker(params, arena_size, action_time)

def generation_goal_seed(run_seed: int, generation: int) -> int:
    """Goal seed of one generation: shared by all genomes of the generation, different between runs."""
    return run_seed * 100_000 + generation