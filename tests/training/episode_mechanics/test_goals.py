"""Tests for the goal-directed task (training/goals.py), no simulation.

Contract (agreed 2026-12-10, doc claude/etap5_zadanie_z_celem_1012.md):
- GoalParams: distance > 0, 0 < reach_radius < distance, 0 <= max_turn_angle <= pi, wall_margin >= 0.
- Goals lie in the arena (centred at the origin) at least wall_margin from the fence. GoalTracker refuses a
  margin without room, a distance larger than half of the allowed area's shorter side and a start outside it.
- The first goal lies `distance` ahead of the heading turned by U(-max_turn_angle, max_turn_angle), every next
  one `distance` from the PREVIOUS GOAL, turned from the previous segment; when no such goal fits, the
  smallest turn that fits (side drawn from the seed). The goals depend only on seed, start, heading, arena.
- observation: UNIT vector from the base to the goal in the body's horizontal frame (x forward, y left).
- update: (decrease of the distance to the goal active during the action [m], reached); reached at
  distance <= reach_radius; the next goal is placed after the progress is measured.
- NoGoal (params None): observation [0, 0], no progress.
"""

import math
from itertools import pairwise

import numpy as np
import pytest

from neat_walking_robot.training.episode_mechanics.goals import (
    HOLD_INSIDE,
    HOLD_OUTSIDE,
    WALKING,
    GoalParams,
    GoalTracker,
    NoGoal,
    create_goal_tracker,
)

BIG = (10_000.0, 10_000.0)
SMALL = (10.0, 10.0)  # goals allowed in |x|, |y| <= 4 with the default margin


def tracker(distance=3.0, turn=0.0, arena=BIG, start=(0.0, 0.0), heading=0.0, seed=1, **kw):
    t = GoalTracker(GoalParams(distance=distance, max_turn_angle=turn, **kw), arena)
    t.reset(start, heading, seed)
    return t


def reach(t, n, offset=(0.0, 0.0)):
    """Reaches n goals by putting the base on each goal plus `offset` (within reach_radius)."""
    for _ in range(n):
        assert t.update(t.goal[0] + offset[0], t.goal[1] + offset[1])[1]
    return list(t.goals)


def directions(points):
    return [math.atan2(q[1] - p[1], q[0] - p[0]) for p, q in pairwise(points)]


def test_invalid_params_are_rejected():
    for kwargs in [{"distance": 0.0}, {"max_turn_angle": -0.1}, {"max_turn_angle": math.pi + 0.01},
                   {"reach_radius": 0.0}, {"reach_radius": 3.0}, {"wall_margin": -0.5}]:
        with pytest.raises(ValueError):
            GoalParams(**{"distance": 3.0, "max_turn_angle": 0.0, **kwargs})


def test_arena_that_cannot_hold_the_goals_is_rejected():
    with pytest.raises(ValueError):
        GoalTracker(GoalParams(distance=1.0, max_turn_angle=0.0, wall_margin=5.0), SMALL)
    GoalTracker(GoalParams(distance=2.0, max_turn_angle=0.0), (10.0, 6.0))  # allowed |y| <= 2
    with pytest.raises(ValueError):
        GoalTracker(GoalParams(distance=2.1, max_turn_angle=0.0), (10.0, 6.0))
    with pytest.raises(ValueError):
        tracker(arena=SMALL, start=(4.5, 0.0))


def test_goals_lie_ahead_and_follow_from_the_previous_goal():
    assert tracker(heading=math.pi / 2).goal == pytest.approx((0.0, 3.0), abs=1e-12)
    t = tracker(distance=2.5, heading=0.3)
    # reached off-centre: the next goal is measured from the previous goal, not from the base
    goals = reach(t, 5, offset=(0.2, -0.1))
    for k, goal in enumerate(goals, start=1):
        assert goal == pytest.approx((2.5 * k * math.cos(0.3), 2.5 * k * math.sin(0.3)), abs=1e-9)


def test_turns_are_drawn_within_the_allowed_angle_on_both_sides():
    t = tracker(turn=0.4, heading=1.0)
    heading = [1.0] + directions([(0.0, 0.0)] + reach(t, 300))
    turns = [math.atan2(math.sin(b - a), math.cos(b - a)) for a, b in pairwise(heading)]
    assert max(abs(x) for x in turns) <= 0.4 + 1e-9
    assert min(turns) < -0.2 and max(turns) > 0.2


@pytest.mark.parametrize("turn", [0.0, math.pi])
def test_goals_stay_in_the_allowed_area_distance_apart(turn):
    points = [(0.0, 0.0)] + reach(tracker(distance=4.0, turn=turn, arena=SMALL), 300)
    assert all(abs(x) <= 4.0 + 1e-9 and abs(y) <= 4.0 + 1e-9 for x, y in points)
    assert all(math.dist(p, q) == pytest.approx(4.0) for p, q in pairwise(points))


def test_blocked_straight_line_turns_as_little_as_needed_to_a_seeded_side():
    # goal 1 at (3, 0); straight on (6, 0) is outside |x| <= 4: inside when |turn| >= acos(1/3) = 70.53 deg
    sides = set()
    for seed in range(20):
        gx, gy = reach(tracker(arena=SMALL, seed=seed), 2)[1]
        assert math.degrees(math.acos(1 / 3)) <= abs(math.degrees(math.atan2(gy, gx - 3.0))) <= 71.03
        sides.add(math.copysign(1.0, gy))
    assert sides == {-1.0, 1.0}


def test_goals_depend_only_on_the_seed():
    a, b = tracker(turn=1.0, arena=SMALL, seed=7), tracker(turn=1.0, arena=SMALL, seed=7)
    goals = reach(a, 30)
    for _ in range(30):  # b wanders and reaches every goal off-centre
        gx, gy = b.goal
        b.update(gx + 2.0, gy - 1.0)
        assert b.update(gx + 0.2, gy - 0.1)[1]
    assert b.goals == goals
    a.reset((0.0, 0.0), 0.0, seed=7)
    assert reach(a, 30) == goals and a.goals_reached == 30
    assert reach(tracker(turn=1.0, arena=SMALL, seed=8), 30) != goals


def test_observation_is_the_unit_direction_in_the_body_frame():
    t = tracker()  # goal at (3, 0)
    cases = [((0.0, 0.0, 0.0), (1.0, 0.0)), ((3.0, -2.0, 0.0), (0.0, 1.0)), ((-5.0, 0.0, math.pi / 2), (0.0, -1.0)),
             ((6.0, 0.0, 0.0), (-1.0, 0.0)), ((2.0, -1.0, math.pi / 4), (1.0, 0.0))]
    for (x, y, yaw), expected in cases:
        assert t.observation(x, y, yaw) == pytest.approx(expected, abs=1e-12)


def test_progress_is_the_decrease_of_the_distance():
    t = tracker()  # goal at (3, 0)
    assert t.update(1.0, 0.0) == (pytest.approx(1.0), False)
    assert t.update(0.5, 0.0) == (pytest.approx(-0.5), False)


def test_reaching_counts_and_switching_is_not_a_step_back():
    t = tracker(reach_radius=0.5)
    assert not t.update(2.4, 0.0)[1]
    assert t.update(2.5, 0.0) == (pytest.approx(0.1), True)  # boundary counts
    assert t.goals_reached == 1 and t.goal == pytest.approx((6.0, 0.0))
    assert t.update(2.5, 0.0) == (pytest.approx(0.0), False)


def test_no_goal_task():
    assert isinstance(create_goal_tracker(GoalParams(distance=3.0, max_turn_angle=0.0), BIG), GoalTracker)
    t = create_goal_tracker(None, BIG)
    assert isinstance(t, NoGoal)
    t.reset((0.0, 0.0), 0.0, seed=1)
    assert np.array_equal(t.observation(1.0, 2.0, 0.5), [0.0, 0.0])
    assert t.update(1.0, 0.0) == (0.0, False)
    assert (t.goals_reached, t.goals) == (0, [])


# --- hold at every goal (2026-12-21) -------------------------------------------------------------------
# Contract: GoalParams.hold_time >= 0 [s] (0 = no hold, as before), hold_radius > 0 [m]. With a hold the tracker
# needs the action time; hold_actions = round(hold_time / action_time) (at least 1). After a goal is reached it stays
# the current goal for hold_actions more updates: holding, observation [0, 0], update -> (0, False); after the last
# of them the next goal is placed from the reached goal (the same goals as without a hold). phase(holding, x, y)
# of an action: WALKING when it was not taken while holding, else HOLD_INSIDE / HOLD_OUTSIDE of hold_radius
# around the held goal. NoGoal never holds.

ACTION = 1 / 60
HOLD = 0.25  # s: 15 actions


def holding_tracker(**kw):
    t = GoalTracker(GoalParams(distance=3.0, max_turn_angle=0.5, hold_time=HOLD, **kw), BIG, ACTION)
    t.reset((0.0, 0.0), 0.0, 1)
    return t


def test_invalid_hold_params_are_rejected():
    for kwargs in [{"hold_time": -0.1}, {"hold_radius": 0.0}]:
        with pytest.raises(ValueError):
            GoalParams(distance=3.0, max_turn_angle=0.0, **kwargs)
    assert GoalParams(distance=3.0, max_turn_angle=0.0).hold_time == 0.0


def test_a_hold_needs_the_action_time():
    with pytest.raises(ValueError, match="action time"):
        GoalTracker(GoalParams(distance=3.0, max_turn_angle=0.0, hold_time=2.0), BIG)
    assert GoalTracker(GoalParams(distance=3.0, max_turn_angle=0.0, hold_time=2.0), BIG, ACTION).hold_actions == 120
    assert GoalTracker(GoalParams(distance=3.0, max_turn_angle=0.0), BIG).hold_actions == 0


def test_reached_goal_is_held_for_hold_actions_then_the_next_goal_appears():
    t = holding_tracker()
    first = t.goal
    assert t.update(*first) == (pytest.approx(3.0), True)
    for _ in range(14):
        assert t.holding and t.goal == first and t.update(*first) == (0.0, False)
        assert np.array_equal(t.observation(first[0] + 1.0, first[1], 0.0), [0.0, 0.0])
    near = (first[0] + 0.2, first[1] + 0.1)  # the base after the last action of the hold, not on the goal
    assert t.update(*near) == (0.0, False)  # the 15th action of the hold places the next goal
    assert not t.holding and len(t.goals) == 2
    assert np.linalg.norm(t.observation(*first, 0.0)) == pytest.approx(1.0)
    progress, reached = t.update(*near)
    assert (progress, reached) == (pytest.approx(0.0, abs=1e-12), False)  # from the distance to the new goal


def test_goals_are_the_same_with_and_without_a_hold():
    plain, held = tracker(turn=0.5), holding_tracker()
    for _ in range(5):
        plain.update(*plain.goal)
        goal = held.goal
        while held.goal == goal:
            held.update(*goal)
    assert np.allclose(held.goals, plain.goals)
    assert held.goals_reached == plain.goals_reached == 5


def test_phase_of_an_action_inside_or_outside_the_hold_radius():
    t = holding_tracker(hold_radius=0.5)
    goal = t.goal
    assert t.phase(False, *goal) == WALKING
    t.update(*goal)
    t.update(goal[0] + 0.4, goal[1])
    assert t.phase(True, goal[0] + 0.4, goal[1]) == HOLD_INSIDE
    assert t.phase(True, goal[0] + 0.6, goal[1]) == HOLD_OUTSIDE
    for _ in range(14):
        t.update(*goal)
    assert not t.holding  # the last action of the hold is still judged against the held goal, not the new one
    assert t.phase(True, *goal) == HOLD_INSIDE


def test_reset_ends_a_hold():
    t = holding_tracker()
    t.update(*t.goal)
    assert t.holding
    t.reset((0.0, 0.0), 0.0, 1)
    assert not t.holding and len(t.goals) == 1


def test_no_goal_never_holds():
    assert NoGoal().holding is False
    assert NoGoal().phase(True, 0.0, 0.0) == WALKING
