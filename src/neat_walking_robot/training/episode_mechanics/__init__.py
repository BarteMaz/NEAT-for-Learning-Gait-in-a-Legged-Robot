"""Mechanics used inside an episode (2026-12-21): the goal task (goals), the clock inputs (clock), the kick at the
start (kick) and the symmetry imposed by the controller (symmetry). Moved here from training/; the old module paths
stay importable through aliases in training/__init__.py, so training_config.pkl of older runs still loads."""

from neat_walking_robot.training.episode_mechanics import clock, goals, kick, symmetry
from neat_walking_robot.training.episode_mechanics.clock import (
    CLOCK_OBSERVATION_SIZE,
    ClockParams,
    ClockSignal,
    clock_observation,
)
from neat_walking_robot.training.episode_mechanics.goals import (
    GOAL_OBSERVATION_SIZE,
    GoalParams,
    GoalTracker,
    NoGoal,
    create_goal_tracker,
    generation_goal_seed,
)
from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
)

__all__ = [
    "CLOCK_OBSERVATION_SIZE",
    "GOAL_OBSERVATION_SIZE",
    "ClockParams",
    "ClockSignal",
    "GoalParams",
    "GoalTracker",
    "KickParams",
    "NoGoal",
    "SymmetryExpander",
    "SymmetryParams",
    "SymmetryPattern",
    "clock",
    "clock_observation",
    "create_goal_tracker",
    "generation_goal_seed",
    "goals",
    "kick",
    "kick_actions",
    "symmetry",
]
